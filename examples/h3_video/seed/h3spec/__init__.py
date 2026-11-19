"""The specialisation overlay: patch vLLM-Omni by shadowing modules, not by forking it.

The installed stack is large and partly compiled (vLLM 0.30.0 plus vLLM-Omni
0.30.0), and the MiniMax-H3 checkpoint beside it is 134 GiB, so a candidate
cannot carry its own copy. A candidate carries only the modules it *changes*,
under ``h3spec/overlay/<package>/...`` mirroring the upstream layout.

``install()`` puts a finder at the front of ``sys.meta_path`` that resolves any
``vllm_omni.*`` or ``vllm.*`` import against the overlay first and falls through
to the installed package otherwise. Meta-path finders run before path-based
ones, so a single overlaid file is picked up even when its parent package comes
from upstream.

Two packages are shadowed rather than one because H3 straddles them: the
diffusion pipeline, the DiT blocks, the schedulers and both VAEs live in
``vllm_omni.diffusion``, while the attention backends, distributed helpers and
platform dispatch they call into live in ``vllm``.

Consequences worth knowing:

- ``install()`` must run **before** the first ``import vllm_omni`` / ``import
  vllm``; afterwards the module object already exists in ``sys.modules`` and
  shadowing is too late.
- The diff of ``overlay/`` against upstream is exactly the patch this
  specialisation produces, which is the artifact the compiler is supposed to
  emit.
- An overlaid module is compiled and executed normally, so it may import
  upstream siblings, subclass upstream classes, and call into the compiled
  extensions, all unchanged.
"""

from __future__ import annotations

import importlib.util
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT / "overlay"
TARGETS = ("vllm_omni", "vllm")


class OverlayFinder(MetaPathFinder):
    """Resolve ``vllm_omni.*`` / ``vllm.*`` against the overlay, else defer."""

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
    """Activate the overlay. Idempotent; must precede the first target import."""
    global _installed
    if _installed is not None:
        return _installed
    already = [m for m in sys.modules if any(m == t or m.startswith(t + ".") for t in TARGETS)]
    if already:
        raise RuntimeError(
            f"h3spec.install() ran after {len(already)} target modules were already "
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
