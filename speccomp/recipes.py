"""Specialisation recipes: the compiler's growing library of transformations.

A conventional compiler ships a fixed list of passes. Here the passes are
learned: whenever a measured transition improves its parent state by a real
margin while keeping the equivalence contract, the hypothesis behind it is
distilled into a ``Recipe`` — which static facts it exploited (its
preconditions), what guard it kept, its mechanism, and the gains it produced on
which target. The library lives outside any one run, so a recipe found while
compiling for one (model, device, workload) is offered — as a transferred
candidate, clearly labelled — when compiling for another.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def as_mapping(value) -> dict:
    """``preconditions`` as a dict, whatever shape the model emitted.

    The field is declared as an object, but models emit it as a list of
    pairs, and -- often enough to have killed four consecutive attempts at
    one generation on h3-video -- as a plain sentence. ``dict("...")`` raises
    ``ValueError: dictionary update sequence element #0 has length N``, and
    the crash lands at the END of a generation that has already been
    measured, so it costs the whole generation every time it recurs (the
    supervisor restarts, the generation re-runs, the same reply crashes it
    again). The prose is kept under ``text`` rather than dropped: it is the
    static facts the hypothesis claims to exploit, and a later generation
    reading the recipe library is the audience for them.
    """
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, (list, tuple)):
        merged: dict = {}
        prose: list[str] = []
        for item in value:
            if isinstance(item, dict):
                merged.update(item)
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                merged[item[0]] = item[1]
            elif isinstance(item, str) and item.strip():
                # The shape that actually crashed h3-video gen 16: a list of
                # sentences, the first 198 characters long.
                prose.append(item.strip())
        if prose:
            merged.setdefault("text", " | ".join(prose))
        return merged
    if isinstance(value, str) and value.strip():
        return {"text": value.strip()}
    return {}


def operation_signature(hypothesis) -> str:
    """Stable identity of *what* a hypothesis does, ignoring its wording."""
    ops = sorted(
        f"{_norm(op.layer or '')}:{_norm(op.component)}:{_norm(op.action)}" for op in hypothesis.operations
    )
    return "|".join(ops)


# Markers we can look for in a delivered diff. Deliberately a short list of
# mechanisms that are either contract-relevant or structurally obvious, not a
# general classifier: the point is to catch a recipe whose PROPOSAL claims a
# mechanism the delivered code shows no trace of, not to describe the code.
MECHANISM_MARKERS: dict[str, str] = {
    "threads": r"pthread_create|std::thread|threading\.Thread|ThreadPoolExecutor|"
               r"concurrent\.futures|#pragma\s+omp|omp_set_num|sched_setaffinity",
    "reduced_precision": r"bfloat16|float16|\bbf16\b|\bfp16\b|\bint8\b|quantis|quantiz",
    "compiled_kernel": r"\bgcc\b|\bclang\b|ctypes|cffi|\.so\b|__builtin_|cdll",
    "simd": r"vld1|vst1|vmla|svld|svwhile|bfmmla|__builtin_shuffle|neon",
    "prefetch": r"__builtin_prefetch|\bprfm\b|madvise|mmap|hugepage|huge_page",
}


def delivered_markers(repo, parent_commit: str | None, candidate_commit: str | None) -> list[str]:
    """Which markers appear in the lines this candidate ADDED.

    Reads the delivered diff, not the hypothesis. The library's `mechanism`
    field is the agent's proposal, and nothing used to check that the
    proposal was what landed: nine recipes in the CPU library describe
    multi-threaded worker pools, each carrying a measured ratio, and every
    scored candidate in that run was single-threaded (verified across all 47).
    A future run reading that library is told a four-worker pool is "proven
    on this target" when no such pool was ever measured.
    """
    if not repo or not candidate_commit:
        return []
    import subprocess
    base = parent_commit or f"{candidate_commit}^"
    try:
        out = subprocess.run(["git", "diff", "--unified=0", base, candidate_commit],
                             cwd=str(repo), capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    added = "\n".join(ln[1:] for ln in out.splitlines()
                      if ln.startswith("+") and not ln.startswith("+++"))
    if not added:
        return []
    return sorted(name for name, pat in MECHANISM_MARKERS.items()
                  if re.search(pat, added, re.IGNORECASE))


# The proposal is prose and the diff is code, so they need different
# vocabularies for the same mechanism. Using the code patterns on prose was
# the first version of this check and it found nothing: a plan that says
# "a persistent spin-barrier worker pool pinned to the four cgroup CPUs"
# contains no occurrence of `pthread_create`.
PROSE_MARKERS: dict[str, str] = {
    "threads": r"\bthreads?\b|worker pool|\bworkers\b|parallelis|paralleliz|multi-?thread|"
               r"cgroup cpus|spin barrier|\baffinity\b|across the \d+ cpus|idle cores?",
    "reduced_precision": r"bfloat16|\bbf16\b|float16|\bfp16\b|\bint8\b|quantis|quantiz|"
                         r"16-bit|8-bit|reduced precision|lower precision|narrower (?:weight|type)",
    "compiled_kernel": r"\bC kernel|compiled kernel|hand-written kernel|\bgcc\b|intrinsic|"
                       r"microkernel|\bctypes\b",
    "simd": r"\bsimd\b|\bneon\b|\bsve\b|vectoris|vectoriz|\bbfmmla\b|\bfma\b",
    "prefetch": r"prefetch|huge ?page|\bmadvise\b|\bmmap\b|\barena\b",
}


# Only these two are worth a warning when claimed and not delivered. Both
# are contract-relevant: taking extra cores makes the comparison false at
# every tier, and reduced precision is the line tier 1 draws. The others
# (prefetch, simd, compiled_kernel) are implementation flavour -- a plan
# that says "arena" and ships a plain contiguous tensor has not misled
# anyone about what the contract allows, and flagging it would bury the two
# warnings that matter in noise. Measured on the live library: restricting
# to these turns 18 flagged recipes into 10, and the 10 are exactly the ones
# describing worker pools that no scored candidate ever built.
CONTRACT_RELEVANT = ("threads", "reduced_precision")


def claimed_markers(text: str, only_contract: bool = False) -> list[str]:
    """Which mechanisms the PROPOSAL's own words claim."""
    names = CONTRACT_RELEVANT if only_contract else tuple(PROSE_MARKERS)
    return sorted(name for name in names
                  if re.search(PROSE_MARKERS[name], text or "", re.IGNORECASE))


@dataclass
class Observation:
    target: str  # "<model> @ <device>"
    run: str
    case_id: str
    ratio: float  # candidate score / parent score
    score: float
    # What the delivered diff actually contains, and which of the proposal's
    # claimed mechanisms are missing from it. `None` means the diff could not
    # be read -- which is not the same as "nothing was found".
    delivered: list[str] | None = None
    claimed_not_delivered: list[str] = field(default_factory=list)


@dataclass
class Recipe:
    recipe_id: str
    title: str
    signature: str
    mechanism: str
    target_bottleneck: str
    preconditions: dict = field(default_factory=dict)
    invariants: list[str] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)

    @property
    def best_ratio(self) -> float:
        return max((o.ratio for o in self.observations), default=1.0)

    @property
    def unconfirmed(self) -> list[str]:
        """Mechanisms this recipe's wording claims that no observation's
        delivered diff contains."""
        if not any(o.delivered is not None for o in self.observations):
            return []
        got: set[str] = set()
        for o in self.observations:
            got |= set(o.delivered or [])
        claims = claimed_markers(f"{self.title} {self.mechanism}", only_contract=True)
        return sorted(set(claims) - got)

    def targets(self) -> set[str]:
        return {o.target for o in self.observations}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Recipe:
        obs = [Observation(**o) for o in d.get("observations", [])]
        return cls(**{**{k: v for k, v in d.items() if k != "observations"}, "observations": obs})


class RecipeLibrary:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.recipes: dict[str, Recipe] = {}
        if self.path.exists():
            try:
                for d in json.loads(self.path.read_text(encoding="utf-8")).get("recipes", []):
                    r = Recipe.from_dict(d)
                    self.recipes[r.recipe_id] = r
            except (OSError, ValueError, TypeError, KeyError):
                self.recipes = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".recipes.", suffix=".tmp", dir=self.path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"recipes": [r.to_dict() for r in self.recipes.values()]}, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    # --- learning -------------------------------------------------------------

    def ingest(self, cases, *, target: str, run: str, min_gain: float = 0.03,
               key: str = "speedup", repo=None) -> list[Recipe]:
        """Distil every sufficiently improving, contract-keeping case.

        A case counts only if it was measured (has an outcome) and beat its own
        parent state by ``min_gain`` — progress relative to where it started,
        not relative to the global best, so a recipe that helps from any state
        is kept. Re-ingesting the same case is a no-op.
        """
        added = []
        for c in cases:
            if not c.outcome or c.hypothesis is None:
                continue
            before = float(((c.pre_state_summary or {}).get("objectives") or {}).get(key) or 0.0)
            after = float(c.outcome.get(key) or 0.0)
            if before <= 0 or after <= before * (1 + min_gain):
                continue
            sig = operation_signature(c.hypothesis)
            rid = hashlib.sha1(sig.encode()).hexdigest()[:12]
            recipe = self.recipes.get(rid)
            if recipe is None:
                recipe = Recipe(
                    recipe_id=rid,
                    title=c.hypothesis.summary[:160],
                    signature=sig,
                    mechanism=c.hypothesis.mechanism[:600],
                    target_bottleneck=c.hypothesis.target_bottleneck,
                    preconditions=as_mapping(c.hypothesis.preconditions),
                    invariants=list(c.hypothesis.invariants or [])[:6],
                )
                self.recipes[rid] = recipe
            if any(o.case_id == c.case_id for o in recipe.observations):
                continue
            # What the candidate actually shipped, against what the plan said
            # it would ship. Both are recorded; neither is inferred from the
            # other.
            got = delivered_markers(repo, getattr(c, "parent_commit", None),
                                    getattr(c, "candidate_commit", None))
            want = claimed_markers(f"{recipe.title} {recipe.mechanism}", only_contract=True)
            recipe.observations.append(
                Observation(target=target, run=run, case_id=c.case_id,
                            ratio=after / before, score=after,
                            delivered=got if got or repo else None,
                            claimed_not_delivered=(sorted(set(want) - set(got))
                                                   if repo else []))
            )
            added.append(recipe)
        return added

    # --- retrieval --------------------------------------------------------------

    def applicable(self, facts: dict, recipe: Recipe) -> bool:
        """A recipe applies when none of its preconditions contradicts a fact.

        Compared the same way the applicability gate compares them, so a
        recipe cannot be offered here and then rejected there (or the reverse)
        over ``True`` versus ``"true"``.
        """
        from bayes.interceptor import _canon
        for k, v in recipe.preconditions.items():
            if k in facts and _canon(facts[k]) != _canon(v):
                return False
        return True

    def retrieve(self, facts: dict, target: str, limit: int = 8) -> tuple[list[Recipe], list[Recipe]]:
        """(recipes proven on this target, recipes transferred from others)."""
        ok = [r for r in self.recipes.values() if self.applicable(facts, r)]
        ok.sort(key=lambda r: r.best_ratio, reverse=True)
        local = [r for r in ok if target in r.targets()][:limit]
        transferred = [r for r in ok if target not in r.targets()][:limit]
        return local, transferred

    def render(self, facts: dict, target: str, limit: int = 8) -> str:
        local, transferred = self.retrieve(facts, target, limit)
        if not local and not transferred:
            return "(library empty)"
        lines = []
        for label, rows in (("proven on this target", local), ("transferred from other targets", transferred)):
            if not rows:
                continue
            lines.append(f"{label}:")
            for r in rows:
                where = ", ".join(sorted(r.targets()))
                lines.append(
                    f"- [{r.recipe_id}] x{r.best_ratio:.2f} vs parent ({len(r.observations)} obs; {where}): "
                    f"{r.title} | proposed mechanism: {r.mechanism[:220]}"
                )
                if r.unconfirmed:
                    # The ratio belongs to the candidate that carried this
                    # plan; it does not certify that the plan is what the
                    # candidate built. Say so, rather than letting the number
                    # vouch for the words.
                    lines.append(
                        f"    CAUTION: the measured gain above was produced by a diff showing no "
                        f"trace of {', '.join(r.unconfirmed)}. The agent proposed this mechanism "
                        f"and shipped something else; treat the wording as an idea, not as a "
                        f"proven technique."
                    )
        return "\n".join(lines)
