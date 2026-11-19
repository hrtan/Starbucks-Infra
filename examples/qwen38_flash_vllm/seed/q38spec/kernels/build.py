"""Compile the candidate's CUDA sources into one shared library.

Why not ``torch.utils.cpp_extension``
-------------------------------------
This host has one CPU core.  Torch's extension helper spends minutes
pre-processing its own headers before it reaches the candidate's file
(measured on this box: more than five minutes with no object file emitted).
Calling ``nvcc`` directly on a C-ABI source tree compiles the same kernel in
about a second, needs no torch at build time, and is therefore usable before
``import torch`` -- which is what lets the grader build and report the
candidate's library while constructing the engine, outside the timed region.

The command is deliberately plain::

    nvcc -shared -Xcompiler -fPIC -O3 -std=c++17 --expt-relaxed-constexpr -arch sm_100a \
         -I <cutlass>/include -I <cutlass>/tools/util/include \
         -o libq38kernels.so src/*.cu src/*.cpp $(cat src/BUILD_FLAGS)

``sm_100a``, not ``sm_100``: the arch-specific target is what exposes
Blackwell's tcgen05 tensor-core instructions, TMEM and the block-scaled
FP4/FP8 MMA. Plain ``sm_100`` builds only the portable subset, which cannot
express the instructions the NVFP4 MoE and the BF16 GEMMs in this engine run
on. The library is built on, and only ever loaded by, the GB200 it targets.

The CUTLASS/CuTe headers are the copy FlashInfer ships in this venv
(``flashinfer/data/cutlass``); ``--expt-relaxed-constexpr`` is what they need.

``src/BUILD_FLAGS`` (optional) adds nvcc flags, one or more per line, ``#``
comments allowed -- e.g. ``-lcublasLt`` to call cuBLASLt from host code. It is
part of the fingerprint and of the diff. Flags that change floating-point
semantics are refused (see ``PRECISION_FLAGS``): the build fails, ``try_load``
returns None and the stock path runs.

``.cu`` files are CUDA (device code plus host code); ``.cpp`` files are host
C++ only, and are compiled by the same nvcc so one library can hold both.

No ``--use_fast_math``: the contract is about the engine's arithmetic, and a
build that silently changes it for every kernel would hide that decision from
the gate.  A candidate that wants fast-math for one kernel can pass
``extra_flags``; the output gate still decides.

Caching
-------
The library is cached against a hash of every ``.cu``/``.cuh``/``.cpp``/``.h``/``.hpp``
under ``src/``,
the target architecture and the compiler version.  A second engine built from
the same worktree finds the cached library and compiles nothing.  The build
directory defaults to ``q38spec/kernels/build/`` (git-ignored) and can be moved
with ``Q38_KERNEL_BUILD_DIR``, which is what the tests do.

Overrides (all optional)
------------------------
``Q38_NVCC``            path to nvcc
``Q38_CUDA_ARCH``       target arch, e.g. ``sm_100a``, ``sm_100`` or ``10.0``
``Q38_CUTLASS_DIR``     a CUTLASS checkout to use instead of FlashInfer's copy
``Q38_KERNEL_BUILD_DIR`` where the library and fingerprint live
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SRC = HERE / "src"
DEFAULT_BUILD = HERE / "build"
LIB_NAME = "libq38kernels.so"

# Bump when the build recipe or the fingerprint inputs change.
SCHEMA = "q38-kernels/2"
FLAGS_FILE = "BUILD_FLAGS"

# nvcc flags that change floating-point semantics. The contract forbids moving
# activation or accumulation precision, and a flag applies to every kernel in
# the library at once, so these are refused rather than left to the gate.
PRECISION_FLAGS = ("--use_fast_math", "-use_fast_math", "--ftz=true", "-ftz=true",
                   "--prec-div=false", "-prec-div=false", "--prec-sqrt=false",
                   "-prec-sqrt=false", "--fmad=false", "-fmad=false", "-ffast-math",
                   "-Ofast")

_COMPILER_CACHE: dict[str, str] = {}
_VERSION_CACHE: dict[str, str] = {}


class KernelBuildError(RuntimeError):
    """A kernel library could not be built; ``str(exc)`` is the compiler log."""


@dataclass
class BuildResult:
    path: Path | None
    cached: bool
    build_s: float
    error: str | None = None
    command: list[str] = field(default_factory=list)


def nvcc_path() -> str | None:
    """Locate nvcc, honouring ``Q38_NVCC`` and the usual CUDA install dirs."""
    override = os.environ.get("Q38_NVCC")
    if override:
        return override if Path(override).is_file() else None
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
        "/usr/local/cuda-12.9/bin/nvcc",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def normalize_arch(value: str, specific: bool = False) -> str:
    """``10.0`` -> ``sm_100`` (``sm_100a`` with ``specific``); ``sm_*`` stays as given."""
    value = value.strip()
    if value.startswith(("sm_", "compute_")):
        return value
    major, _, minor = value.partition(".")
    arch = f"sm_{major}{minor or '0'}"
    # Arch-specific ("a") targets exist from Hopper on; below that there is none.
    return arch + "a" if specific and major.isdigit() and int(major) >= 9 else arch


def target_arch() -> str:
    """The arch to compile for: env override as given, else the visible GPU's
    arch-specific target (``sm_100a`` on the GB200), else ``sm_100a``."""
    override = os.environ.get("Q38_CUDA_ARCH")
    if override:
        return normalize_arch(override)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        first = out.stdout.strip().splitlines()[0].strip()
        if first:
            return normalize_arch(first, specific=True)
    except Exception:
        pass
    return "sm_100a"                     # the declared GB200


def cutlass_includes() -> list[str]:
    """``-I`` flags for the CUTLASS/CuTe headers, or none if there are none here."""
    roots = []
    override = os.environ.get("Q38_CUTLASS_DIR")
    if override:
        roots.append(Path(override))
    for site in {sysconfig.get_paths().get("purelib"), sysconfig.get_paths().get("platlib")}:
        if site:
            roots.append(Path(site) / "flashinfer" / "data" / "cutlass")
    for root in roots:
        if (root / "include" / "cutlass" / "cutlass.h").is_file():
            out = ["-I", str(root / "include")]
            if (root / "tools" / "util" / "include").is_dir():
                out += ["-I", str(root / "tools" / "util" / "include")]
            return out
    return []


def build_flags(src: str | Path | None = None) -> list[str]:
    """The candidate's extra nvcc flags from ``src/BUILD_FLAGS``.

    Raises ``KernelBuildError`` for a flag that changes floating-point
    semantics; ``ensure_built`` turns that into a failed build.
    """
    root = Path(src) if src is not None else DEFAULT_SRC
    path = root / FLAGS_FILE
    if not path.is_file():
        return []
    flags: list[str] = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            flags += shlex.split(line)
    bad = [f for f in flags if f in PRECISION_FLAGS or f.startswith("--use_fast_math")]
    if bad:
        raise KernelBuildError(
            f"{FLAGS_FILE} asks for {', '.join(bad)}: these change floating-point "
            "semantics for every kernel in the library, and the contract does not "
            "allow moving activation or accumulation precision")
    return flags


def compiler_version(nvcc: str | None = None) -> str:
    """A version string that changes when the toolkit does (cached per path)."""
    nvcc = nvcc or nvcc_path()
    if not nvcc:
        return "missing"
    if nvcc not in _VERSION_CACHE:
        try:
            out = subprocess.run([nvcc, "--version"], capture_output=True,
                                 text=True, timeout=20)
            text = out.stdout or out.stderr
            # The line that names the release; keep it short but exact.
            line = next((ln.strip() for ln in text.splitlines() if "release" in ln),
                        text.strip().splitlines()[0] if text.strip() else "unknown")
            _VERSION_CACHE[nvcc] = line
        except Exception as exc:          # pragma: no cover - environment
            _VERSION_CACHE[nvcc] = f"unavailable: {exc}"
    return _VERSION_CACHE[nvcc]


SOURCE_SUFFIXES = (".cu", ".cpp")
HEADER_SUFFIXES = (".cuh", ".h", ".hpp")


def sources(src: str | Path | None = None) -> list[Path]:
    """Every translation unit, sorted, so the build is reproducible.

    ``.cu`` is CUDA, ``.cpp`` is host C++; nvcc accepts both and links the one
    library from them, so a candidate can put its device kernel and its host
    launcher in whichever file reads better.
    """
    root = Path(src) if src is not None else DEFAULT_SRC
    return sorted(
        (p for p in root.glob("*") if p.is_file() and p.suffix in SOURCE_SUFFIXES),
        key=lambda p: p.name,
    )


def _headers(src: Path) -> list[Path]:
    return sorted(
        (p for p in src.glob("*") if p.is_file() and p.suffix in HEADER_SUFFIXES),
        key=lambda p: p.name,
    )


def fingerprint(src: str | Path | None = None, arch: str | None = None,
                nvcc: str | None = None) -> str:
    """sha256 over sources, headers, arch and compiler version."""
    root = Path(src) if src is not None else DEFAULT_SRC
    arch = arch or target_arch()
    nvcc = nvcc or nvcc_path()
    h = hashlib.sha256()
    h.update(f"{SCHEMA}\0{arch}\0{compiler_version(nvcc)}\0".encode())
    flags_file = root / FLAGS_FILE
    extra = [flags_file] if flags_file.is_file() else []
    for path in sources(root) + _headers(root) + extra:
        h.update(path.name.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    h.update(" ".join(cutlass_includes()).encode())
    return h.hexdigest()


def build_dir(out: str | Path | None = None) -> Path:
    if out is not None:
        return Path(out)
    env = os.environ.get("Q38_KERNEL_BUILD_DIR")
    return Path(env) if env else DEFAULT_BUILD


def _locked(fd: int):
    """Serialise builds of one worktree across processes (best effort)."""
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)
    except Exception:                    # pragma: no cover - non-posix
        pass


def _unlocked(fd: int) -> None:
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
    except Exception:                    # pragma: no cover - non-posix
        pass


def ensure_built(src: str | Path | None = None, out: str | Path | None = None,
                 rebuild: bool = False,
                 extra_flags: list[str] | None = None) -> BuildResult:
    """Build ``src/*.cu`` and ``src/*.cpp`` into ``out/libq38kernels.so`` unless the cache is warm.

    Never raises for an ordinary build failure: the result carries ``error``
    and ``path=None`` so callers that merely *try* the kernel path can fall
    back to stock.  ``load()`` turns that into a ``KernelBuildError``.
    """
    root = Path(src) if src is not None else DEFAULT_SRC
    out = build_dir(out)
    units = sources(root)
    if not units:
        return BuildResult(None, False, 0.0,
                           error=f"no .cu/.cpp sources under {root}; nothing to build")

    nvcc = nvcc_path()
    if nvcc is None:
        return BuildResult(None, False, 0.0,
                           error="nvcc not found (set Q38_NVCC or put it on PATH)")

    arch = target_arch()
    try:
        declared = build_flags(root)
    except KernelBuildError as exc:
        return BuildResult(None, False, 0.0, error=str(exc))
    stamp = out / "fingerprint.txt"
    lib = out / LIB_NAME
    fp = fingerprint(root, arch, nvcc)

    if not rebuild and lib.is_file() and stamp.is_file() and stamp.read_text().strip() == fp:
        return BuildResult(lib, True, 0.0)

    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:               # pragma: no cover - read-only worktree
        return BuildResult(None, False, 0.0, error=f"cannot create {out}: {exc}")

    lock_fd = None
    try:
        lock_path = out / ".lock"
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        _locked(lock_fd)
        # Another process may have finished while we waited for the lock.
        if not rebuild and lib.is_file() and stamp.is_file() and stamp.read_text().strip() == fp:
            return BuildResult(lib, True, 0.0)

        tmp = out / f".{LIB_NAME}.{os.getpid()}.tmp"
        tmp.unlink(missing_ok=True)
        cmd = [
            nvcc,
            "-shared",
            "-Xcompiler", "-fPIC",
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-arch", arch,
            *cutlass_includes(),
            "-o", str(tmp),
            *(str(p) for p in units),
            *declared,
            *(extra_flags or []),
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            tmp.unlink(missing_ok=True)
            return BuildResult(None, False, time.perf_counter() - t0,
                               error="nvcc timed out after 900 s", command=cmd)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            log = (proc.stderr or proc.stdout or "").strip()
            return BuildResult(None, False, elapsed,
                               error=f"nvcc exited {proc.returncode}:\n{log[-6000:]}",
                               command=cmd)
        if not tmp.is_file():
            return BuildResult(None, False, elapsed,
                               error="nvcc reported success but wrote no library",
                               command=cmd)
        os.replace(tmp, lib)             # atomic: readers never see a partial .so
        stamp.write_text(fp + "\n")
        return BuildResult(lib, False, elapsed, command=cmd)
    finally:
        if lock_fd is not None:
            _unlocked(lock_fd)
            os.close(lock_fd)


def report(src: str | Path | None = None, out: str | Path | None = None) -> dict:
    """What the grader records about this candidate's kernel tree.  No build."""
    root = Path(src) if src is not None else DEFAULT_SRC
    out = build_dir(out)
    lib = out / LIB_NAME
    stamp = out / "fingerprint.txt"
    units = sources(root)
    nvcc = nvcc_path()
    arch = target_arch()
    fp = fingerprint(root, arch, nvcc) if units else ""
    built = False
    stale = False
    if lib.is_file() and stamp.is_file():
        try:
            built = stamp.read_text().strip() == fp
            stale = not built
        except OSError:                  # pragma: no cover - race
            built = False
    try:
        declared = build_flags(root)
    except KernelBuildError as exc:
        declared = [f"REFUSED: {exc}"]
    return {
        "sources": [p.name for p in units],
        "headers": [p.name for p in _headers(root)],
        "build_flags": declared,
        "cutlass": bool(cutlass_includes()),
        "arch": arch,
        "compiler": compiler_version(nvcc),
        "nvcc": nvcc,
        "build_dir": str(out),
        "library": str(lib) if lib.is_file() else None,
        "built": built,
        "stale": stale,
        "error": None if (units and nvcc) else (
            "no sources" if not units else "nvcc not found"),
    }


if __name__ == "__main__":                # `python -m q38spec.kernels.build`
    result = ensure_built(rebuild="--rebuild" in sys.argv)
    if result.path is None:
        print(result.error, file=sys.stderr)
        raise SystemExit(1)
    print(f"{result.path} ({'cached' if result.cached else f'built in {result.build_s:.2f}s'})")