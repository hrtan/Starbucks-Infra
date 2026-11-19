"""Candidate-owned CUDA kernels: source tree, build, and a ctypes launcher.

This is the second surface the overlay opens.  Python shadowing can change
what vLLM *calls*; this can change what the device *runs*.

Put ``.cu`` files in ``src/`` (they are compiled together into one library)
and call them from an overlaid Python module::

    from q38spec import kernels

    lib = kernels.try_load()          # None if this host cannot build
    if lib is not None:
        lib.add_rmsnorm_bf16(x, residual, weight, eps)

``load()`` builds on first use and caches the library by source hash.
``try_load()`` is the fallback-safe form: every candidate is required to keep
the stock path, so use it wherever the kernel is an optimisation rather than a
requirement.

Timing: the engine's construction is untimed, the first ``generate()`` is not.
Call ``load()`` (or ``try_load()``) while your overlay module is being
imported -- i.e. at module scope, during engine construction -- not inside a
forward pass.  ``kernels.report()`` says whether a library exists without
building it; the grader records that report.

Threads, streams, graphs
------------------------
Every launcher takes the current torch stream and passes it to the kernel;
none of them synchronises or allocates device memory.  That is what makes a
kernel safe to call inside a CUDA graph capture: keep it that way.  Do not
call ``torch.cuda.synchronize()``, do not allocate in the captured region, and
do not use the legacy default stream (launch on the stream you are given).
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

from . import build as _build
from .build import BuildResult, KernelBuildError

__all__ = [
    "KernelLib",
    "KernelBuildError",
    "KernelShapeError",
    "load",
    "try_load",
    "report",
    "sources",
]

_lock = threading.Lock()
_lib: "KernelLib | None" = None
_last_result: BuildResult | None = None
_error: str | None = None


class KernelShapeError(ValueError):
    """The tensors do not fit the specialised kernel; fall back to stock."""


def report() -> dict:
    """Build status for the grader: sources, arch, whether a fresh .so exists."""
    rep = _build.report()
    rep["loaded"] = _lib is not None
    rep["load_error"] = _error
    rep["build_s"] = _last_result.build_s if _last_result else None
    rep["cached"] = _last_result.cached if _last_result else None
    return rep


def sources() -> list[Path]:
    return _build.sources()


class KernelLib:
    """A loaded ``libq38kernels.so`` with one method per exported kernel."""

    def __init__(self, path: str | Path, result: BuildResult | None = None):
        self.path = Path(path)
        self.build_result = result
        self._dll = ctypes.CDLL(str(self.path))   # RTLD_LOCAL by default
        self._error_string = self._bind("q38_error_string",
                                        [ctypes.c_int], ctypes.c_char_p)

    # -- symbol plumbing ---------------------------------------------------
    def _bind(self, name: str, argtypes: list, restype):
        fn = getattr(self._dll, name, None)
        if fn is None:
            raise KernelBuildError(
                f"{self.path.name} has no symbol {name!r}; "
                "every kernel must be declared `extern \"C\"`")
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def _check(self, rc: int) -> None:
        if rc:
            detail = self._error_string(rc) if self._error_string else b"?"
            raise RuntimeError(f"kernel failed: cudaError {rc} "
                               f"({detail.decode(errors='replace')})")

    @staticmethod
    def _addr(tensor) -> int:
        return int(tensor.data_ptr())

    @staticmethod
    def _stream(tensor) -> int:
        import torch

        return int(torch.cuda.current_stream(tensor.device).cuda_stream)

    @staticmethod
    def _require(tensor, name: str) -> None:
        import torch

        if not isinstance(tensor, torch.Tensor):
            raise KernelShapeError(f"{name} is not a torch.Tensor")
        if not tensor.is_cuda:
            raise KernelShapeError(f"{name} is on {tensor.device}, not CUDA")
        if not tensor.is_contiguous():
            raise KernelShapeError(f"{name} is not contiguous; call .contiguous()")
        if tensor.dtype != torch.bfloat16:
            raise KernelShapeError(f"{name} is {tensor.dtype}, expected bfloat16")

    # -- kernels -----------------------------------------------------------
    def selftest(self) -> int:
        """Launch the build-check kernel and return 42 if the ABI works."""
        import torch

        fn = self._bind("q38_selftest", [ctypes.c_void_p, ctypes.c_void_p],
                        ctypes.c_int)
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        self._check(fn(ctypes.c_void_p(out.data_ptr()),
                       ctypes.c_void_p(self._stream(out))))
        return int(out.item())

    def add_rmsnorm_bf16(self, x, residual, weight=None, eps: float = 1e-6,
                         rows: int | None = None) -> tuple:
        """``residual += x; x = residual * rsqrt(mean(residual^2)+eps) * w``.

        vLLM's ``fused_add_rmsnorm`` semantics: both ``x`` and ``residual`` are
        updated in place.  ``weight`` may be ``None`` for a weightless norm.
        ``x`` is ``[rows, hidden]``; ``rows`` may be passed explicitly for a
        flat tensor.
        """
        import torch

        self._require(x, "x")
        self._require(residual, "residual")
        if x.shape != residual.shape:
            raise KernelShapeError(f"x {tuple(x.shape)} != residual "
                                   f"{tuple(residual.shape)}")
        if weight is not None:
            self._require(weight, "weight")
            if weight.dim() != 1:
                raise KernelShapeError("weight must be 1-D")
        hidden = int(weight.numel()) if weight is not None else (
            int(x.shape[-1]) if x.dim() >= 2 else 0)
        if hidden <= 0:
            raise KernelShapeError("cannot infer hidden size; pass a 1-D weight")
        if x.numel() % hidden:
            raise KernelShapeError(f"{x.numel()} elements not divisible by "
                                   f"hidden {hidden}")
        n_rows = int(rows) if rows is not None else x.numel() // hidden
        if n_rows * hidden != x.numel():
            raise KernelShapeError("rows * hidden != numel")
        if weight is not None and weight.device != x.device:
            raise KernelShapeError("weight is on a different device")

        fn = self._bind(
            "q38_add_rmsnorm_bf16",
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
             ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p],
            ctypes.c_int,
        )
        self._check(fn(
            ctypes.c_void_p(self._addr(x)),
            ctypes.c_void_p(self._addr(residual)),
            ctypes.c_void_p(self._addr(weight)) if weight is not None else None,
            n_rows, hidden, float(eps), ctypes.c_void_p(self._stream(x)),
        ))
        return x, residual


def load(rebuild: bool = False) -> KernelLib:
    """Build if needed, load, and cache.  Raises ``KernelBuildError``."""
    global _lib, _last_result, _error
    with _lock:
        if _lib is not None and not rebuild:
            return _lib
        result = _build.ensure_built(rebuild=rebuild)
        _last_result = result
        if result.path is None:
            _error = result.error or "kernel build failed"
            raise KernelBuildError(_error)
        _lib = KernelLib(result.path, result)
        _error = None
        return _lib


def try_load(rebuild: bool = False) -> KernelLib | None:
    """``load()`` without the exception: ``None`` means use the stock path."""
    global _error
    try:
        return load(rebuild=rebuild)
    except Exception as exc:
        _error = f"{type(exc).__name__}: {exc}"
        return None