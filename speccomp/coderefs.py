"""Checking that a plan names code which exists.

A hypothesis's ``target_bottleneck`` is free text and about half of all
``operations[].symbol`` fields came back null, so nothing in the pipeline
could tell a plan about real code from a plan about remembered code. The
measured cost of that: of 46 implemented candidates in one qwen_image run,
22 regressed and 8 broke the quality gate, and the plans were written
without the parent's tree in reach at all.

So ``code_refs`` is checked rather than trusted. The check is deliberately
weak in one direction and strict in the other:

- **Weak**: a missing symbol is a repair request, then an annotation. It
  never drops a hypothesis. A plan may legitimately name the symbol it
  intends to *create*, and the implement prompt already tells the agent to
  land the closest faithful version when a name does not resolve.
- **Strict**: "found" means an AST of that file defines that name. Grepping
  would match the symbol inside a comment, a string or an import, and a plan
  anchored to a mention rather than a definition is the failure this exists
  to catch.

The search space is the parent's working tree **and** the installed engine.
On h3_video and qwen_image the candidate is a thin overlay package over an
installed vllm-omni/diffusers, so most of the code a plan touches is not in
the tree yet -- demanding that every reference resolve inside the checkout
would reject exactly the plans that reach into the engine, which is the
whole task.
"""

from __future__ import annotations

import ast
from pathlib import Path

# A tree is a checkout, not a filesystem: a reference that climbs out of it
# is a bug in the reference, not a file to go and read.
MAX_TREE_FILES = 4000


def _defined_names(path: Path) -> set[str]:
    """Every name ``path`` defines at any nesting depth, plus ``Class.method``.

    A syntax error returns nothing rather than raising: an unparseable file
    in the engine is not the plan's fault, and the caller's verdict for
    "could not confirm" is already the lenient one.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return set()
    names: set[str] = set()

    def walk(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            name = getattr(child, "name", None)
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(name)
                if prefix:
                    names.add(f"{prefix}.{name}")
                walk(child, name if isinstance(child, ast.ClassDef) else prefix)
                continue
            if isinstance(child, (ast.Assign, ast.AnnAssign)):
                # Module-level constants are legitimate targets: a step table
                # or a threshold is a thing a plan changes.
                targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                continue
            walk(child, prefix)

    walk(tree)
    return names


class SymbolIndex:
    """Where a name is defined, across one tree plus the installed engine.

    Built per brood and thrown away: the tree is reset between broods, so an
    index that outlived one would answer about the previous parent.
    """

    def __init__(self, tree: Path, extra_roots=()):
        self.tree = Path(tree)
        self.roots = [self.tree, *(Path(r) for r in extra_roots)]
        self._by_file: dict[Path, set[str]] = {}
        self._basenames: dict[str, list[Path]] = {}
        for root in self.roots:
            if not root.is_dir():
                continue
            for i, path in enumerate(sorted(root.rglob("*.py"))):
                if i >= MAX_TREE_FILES:
                    break
                self._basenames.setdefault(path.name, []).append(path)

    def _names(self, path: Path) -> set[str]:
        if path not in self._by_file:
            self._by_file[path] = _defined_names(path)
        return self._by_file[path]

    def _candidates(self, ref_file: str) -> list[Path]:
        """Which real files a reference's ``file`` could mean.

        Matched by suffix rather than exactly, because a plan writes the path
        it reads in a traceback or an overlay layout
        (``vllm_omni/.../denoise_loop.py``) while the file on disk is under a
        site-packages prefix nobody put in the prompt.
        """
        ref = Path(ref_file.strip())
        out = []
        for root in self.roots:
            direct = (root / ref) if not ref.is_absolute() else ref
            if direct.is_file():
                out.append(direct)
        for path in self._basenames.get(ref.name, []):
            if path in out:
                continue
            if str(path).endswith(str(ref)) or len(ref.parts) == 1:
                out.append(path)
        return out

    def problems(self, refs: list[dict], *, minimum: int = 1) -> list[str]:
        """Stamp each ref ``verified`` and say what did not resolve.

        Mutates the refs: the verdict belongs with the claim, so that a plan
        rendered for the implementer carries which of its anchors is real.
        """
        out = []
        if not refs:
            return [f"code_refs is empty; name at least {minimum} existing "
                    "file+symbol this plan changes, from the code in your working "
                    "directory or the installed modules it overlays"] if minimum else []
        for ref in refs:
            file = str(ref.get("file") or "").strip()
            symbol = str(ref.get("symbol") or "").strip()
            paths = self._candidates(file)
            if not paths:
                ref["verified"] = False
                out.append(f"code_refs names {file!r}, which is not a file in the parent's "
                           "tree or in the installed engine")
                continue
            hit = next((p for p in paths if symbol in self._names(p)), None)
            ref["verified"] = hit is not None
            if hit is not None:
                ref["resolved"] = str(hit)
            else:
                out.append(
                    f"{file} exists but defines no {symbol!r} "
                    f"(looked in {len(paths)} matching file(s)). Name a function, class or "
                    "Class.method that is really there, or say in `summary` that this plan "
                    "creates it.")
        found = sum(1 for r in refs if r.get("verified"))
        if minimum and found < minimum:
            out.append(f"only {found} of {len(refs)} code_refs resolved; at least {minimum} "
                       "must point at code that already exists")
        return out


def tally(hypotheses) -> dict | None:
    """How well this brood anchored itself, or ``None`` if there is no brood.

    ``None`` rather than a row of zeros: a generation whose hypothesis call
    failed outright has nothing to say about anchoring, and reporting it as
    "0% anchored" would blame the check for an outage. Counted over
    model-written hypotheses only -- the caller passes them before the
    task's sentinels are padded in, since a sentinel is a task-authored prior
    with no code to point at and would read as a plan that failed to anchor.
    """
    plans = list(hypotheses or ())
    if not plans:
        return None
    refs = [r for h in plans for r in h.code_refs]
    resolved = [r for r in refs if r.get("verified")]
    anchored = [h for h in plans if any(r.get("verified") for r in h.code_refs)]
    return {
        "plans": len(plans),
        "anchored": len(anchored),
        "refs": len(refs),
        "resolved": len(resolved),
        # The headline the acceptance criteria asked for: the share of plans
        # that named at least one piece of code which really exists.
        "fraction": len(anchored) / len(plans),
    }


def render_tally(t: dict | None) -> str:
    if not t:
        return ""
    line = (f"{t['anchored']}/{t['plans']} plan(s) named code that exists "
            f"({t['resolved']}/{t['refs']} refs resolved)")
    if t["refs"] and not t["resolved"]:
        line += " -- not one reference resolved; check that the tree reset is landing"
    return line


def _finder_targets(package_init: Path) -> list[str]:
    """``TARGETS`` from an overlay finder module, by AST.

    The finder is the authority on what the overlay shadows -- it is the code
    that does the shadowing -- so this reads the answer rather than guessing
    it, and without importing a module from the tree under optimisation.
    Both overlay tasks here declare ``TARGETS = ("vllm_omni", "vllm")`` at
    module level; a tree with no such name simply yields nothing.
    """
    try:
        tree = ast.parse(package_init.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "TARGETS" for t in node.targets):
            continue
        if isinstance(node.value, (ast.Tuple, ast.List)):
            return [e.value for e in node.value.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def engine_roots(tree: Path, engine_paths=()) -> list[Path]:
    """Installed packages a plan may legitimately reference.

    Two sources, both read from the tree rather than declared a second time
    in the task file:

    - the overlay finder's own ``TARGETS``, which is what actually shadows at
      import time. This is the one that works at generation 0, where the
      overlay directory is still empty -- as h3_video's seed is, by design.
    - the directories directly under a declared engine path, since an overlay
      mirrors the package it shadows (``h3spec/overlay/vllm_omni`` ->
      ``vllm_omni``). This one needs no naming convention and so survives a
      task that organises its overlay differently.

    A task whose engine is wholly in the tree matches neither and gets an
    empty list, which is the right answer there: everything a plan can touch
    is already in the checkout.

    Resolved by import rather than by walking site-packages, so the path that
    comes back is the one the engine will actually load.
    """
    import importlib.util

    names: list[str] = []
    for rel in engine_paths or ():
        base = Path(tree) / str(rel)
        for init in (base.parent / "__init__.py", base / "__init__.py"):
            if init.is_file():
                names += _finder_targets(init)
        if not base.is_dir():
            continue
        names += [c.name for c in sorted(base.iterdir())
                  if c.is_dir() and not c.name.startswith((".", "_"))]
    out: list[Path] = []
    for name in dict.fromkeys(names):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, ModuleNotFoundError, AttributeError):
            continue
        for location in (spec.submodule_search_locations if spec else None) or []:
            path = Path(location)
            if path.is_dir() and path not in out:
                out.append(path)
    return out
