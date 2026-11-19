"""The specialisation overlay: patch vLLM by shadowing modules, not by forking it.

vLLM 0.32.0 is installed in a private venv and is partly compiled (the
FlashInfer/TRTLLM kernels cannot be rebuilt here), and the checkpoint beside it
is 129 GiB, so a candidate cannot carry its own copy of either. A candidate
carries only the modules it *changes*, under ``q38spec/overlay/vllm/...``
mirroring the upstream layout.

The compiled extensions cannot be rebuilt, but *new* device code can: the
``q38spec.kernels`` subpackage compiles ``kernels/src/*.cu`` with the host's
nvcc into a small C-ABI library and loads it through ctypes, so an overlaid
Python module can call a kernel that did not exist in upstream vLLM. See
``q38spec/kernels/README.md``.

``install()`` puts a finder at the front of ``sys.meta_path`` that resolves any
``vllm.*`` import against the overlay first and falls through to the installed
package otherwise. Meta-path finders run before path-based ones, so a single
overlaid file is picked up even when its parent package comes from upstream.

Consequences worth knowing:

- ``install()`` must run **before** the first ``import vllm``; afterwards the
  module object already exists in ``sys.modules`` and shadowing is too late.
- The diff of ``overlay/`` against upstream is exactly the patch this
  specialisation produces, which is the artifact the compiler is supposed to
  emit.
- An overlaid module is compiled and executed normally, so it may import
  upstream siblings, subclass upstream classes, and call into the compiled
  extensions, all unchanged.

The overlay root is the candidate's working tree (the seed directory), which is
also where ``bench.py`` runs from, so both the local harness and the grader
activate the same patch by calling ``q38spec.install()``.
"""

from __future__ import annotations

import importlib.util
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path

from . import kernels  # noqa: F401  -- source tree + build loader, no torch

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT / "overlay"
TARGETS = ("vllm",)


class OverlayFinder(MetaPathFinder):
    """Resolve ``vllm.*`` against the overlay, else defer to the installed copy."""

    def __init__(self, overlay: Path, targets: tuple[str, ...] = TARGETS):
        self.overlay = Path(overlay)
        self.targets = targets
        self.overridden: list[str] = []

    def _owns(self, fullname: str) -> bool:
        return any(fullname == t or fullname.startswith(t + ".") for t in self.targets)

    def _candidate(self, fullname: str) -> tuple[Path, list[str]] | None:
        rel = fullname.split(".")
        base = self.overlay.joinpath(*rel)
        init = base / "__init__.py"
        if init.is_file():                       # an overlaid package
            return init, [str(base)]
        module = base.with_suffix(".py")
        if module.is_file():                     # an overlaid module
            return module, []
        return None

    def find_spec(self, fullname, path=None, target=None) -> ModuleSpec | None:
        if not self._owns(fullname):
            return None
        found = self._candidate(fullname)
        if found is None:
            return None                          # fall through to the real package
        file, search = found
        self.overridden.append(fullname)
        return importlib.util.spec_from_file_location(
            fullname, file, submodule_search_locations=search or None
        )


_installed: OverlayFinder | None = None


def install(overlay: str | Path = OVERLAY) -> OverlayFinder:
    """Activate the overlay. Idempotent; must precede the first ``import vllm``."""
    global _installed
    if _installed is not None:
        return _installed
    already = [m for m in sys.modules if any(m == t or m.startswith(t + ".") for t in TARGETS)]
    if already:
        raise RuntimeError(
            f"q38spec.install() ran after {len(already)} vllm modules were already "
            "imported; the overlay cannot shadow them. Call install() first."
        )
    _installed = OverlayFinder(Path(overlay))
    sys.meta_path.insert(0, _installed)
    return _installed


def overridden_modules() -> list[str]:
    """Which modules this process actually took from the overlay."""
    return list(_installed.overridden) if _installed else []


def overlay_files(overlay: str | Path = OVERLAY) -> list[str]:
    """Every file the overlay provides, as upstream-relative paths."""
    root = Path(overlay)
    if not root.is_dir():
        return []
    return sorted(
        str(p.relative_to(root)) for p in root.rglob("*.py") if "__pycache__" not in p.parts
    )


def kernel_files(root: str | Path = ROOT) -> list[str]:
    """Every kernel source the candidate ships, as paths under ``kernels/src``."""
    src = Path(root) / "kernels" / "src"
    if not src.is_dir():
        return []
    return sorted(
        str(p.relative_to(src))
        for p in src.rglob("*")
        if p.suffix in (".cu", ".cuh", ".cpp", ".h", ".hpp")
        and "__pycache__" not in p.parts
    )