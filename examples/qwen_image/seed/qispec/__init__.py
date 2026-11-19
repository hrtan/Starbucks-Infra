"""The specialisation overlay for Qwen-Image-2.1: patch diffusers by shadowing.

Qwen-Image-2.1 runs as a plain `diffusers` pipeline (QwenImage21Pipeline +
QwenImage21Transformer2DModel + AutoencoderKLQwenImage21), driven from the
image-task venv at `/tmp/qwenimage_venv` (diffusers 0.41, transformers 5.20,
torch 2.14). The checkpoint is 31 GB, so a candidate carries only the modules
it *changes*, under `qispec/overlay/<package>/...` mirroring the upstream
layout, and `install()` makes every matching import resolve there first.

This is the same meta-path-finder pattern as the h3_video example (q.v.), with
one target instead of two: everything worth changing lives inside `diffusers`.

Consequences worth knowing:

- ``install()`` must run **before** the first ``import diffusers...`` of a
  module that is overlaid; afterwards the module object already exists in
  ``sys.modules`` and shadowing is too late.
- The diff of ``overlay/`` against upstream is exactly the patch this
  specialisation produces — the artifact the compiler is supposed to emit.
- An overlaid module imports and executes normally, so it may import upstream
  siblings, subclass upstream classes, and call unchanged functions.
"""

from __future__ import annotations

import importlib.util
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT / "overlay"
TARGETS = ("diffusers",)


class OverlayFinder(MetaPathFinder):
    """Resolve ``diffusers.*`` against the overlay, else defer."""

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


def install() -> OverlayFinder:
    """Put the overlay finder at the front of ``sys.meta_path`` (idempotent)."""
    global _installed
    if _installed is not None:
        return _installed
    _installed = OverlayFinder(OVERLAY)
    sys.meta_path.insert(0, _installed)
    return _installed


def overlay_files() -> list[str]:
    """Relative paths of every file a candidate put in ``overlay/``."""
    if not OVERLAY.is_dir():
        return []
    return sorted(
        str(p.relative_to(OVERLAY))
        for p in OVERLAY.rglob("*.py")
        if p.name != "__init__.py" or p.parent != OVERLAY
    )


def overridden_modules() -> list[str]:
    """The full module names this overlay shadowed since ``install()``."""
    if _installed is None:
        return []
    return list(_installed.overridden)


def uninstall() -> None:
    global _installed
    if _installed is not None:
        try:
            sys.meta_path.remove(_installed)
        except ValueError:
            pass
        _installed = None