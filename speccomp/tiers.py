"""Equivalence tiers, defined by what each one holds invariant.

A tier used to be a sentence in a dict, and the grader never read it: all
three levels shared one hardcoded token-equality check. That made the strict
tier a misnomer (it demanded bit-identical logits, which forbids every form of
parallelism) and left the loose tier an empty name with no number, no metric
and no code.

The fix is to stop defining a tier by *which techniques it permits*. That
framing is modality-bound -- "may I reassociate a reduction" is a question
about language models with logits, and says nothing to an image model. A tier
is defined instead by **what quantity is held invariant**, and the permitted
techniques follow as a consequence:

===============  =========================  ====================  ====================
tier             invariant                  language model        image / video
===============  =========================  ====================  ====================
raw_tolerance    the raw numeric output     logits within rtol    latents within rtol
artifact_exact   the delivered artifact     token ids identical   pixels identical
quality_budget   quality                    declared distance     declared distance
===============  =========================  ====================  ====================

Nothing in a tier's own wording names a token, a logit or a vocabulary. The
middle tier is what "lossless" honestly means: the artifact handed to the
caller is identical while the arithmetic underneath is free. The strict tier
sits above it because agreeing on the numbers implies agreeing on the artifact;
the loose tier sits below because it lets the artifact change at all.

``default_rel_tol`` is 1e-4 for a measured reason. Accumulated over 24 layers,
reduction-reordering noise in fp32 reaches ~4e-6 relative, while the loosest
reduced precision (fp16 weights) reaches ~6e-3. The two are 1600x apart and
1e-4 sits in the gap: every reordering passes with margin, every quantisation
fails by a wide one. The threshold separates "the same computation, differently
scheduled" from "a different, cheaper computation" without naming either.

A tier is framework-owned and fixed. What a *task* declares is an
``EquivalenceContract``: the tier plus the numbers and -- for the loose tier --
the probe and distance function that make "quality" mean something for that
modality. The framework never guesses a quality metric; a task that asks for
the loose tier without declaring one is refused at config load.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EquivalenceTier:
    """The framework's fixed definition of one tier."""

    name: str                       # canonical
    rank: int                       # 1 strictest .. 3 loosest
    aliases: tuple[str, ...]
    invariant: str                  # what is held constant (modality-neutral)
    gate: str                       # what the grader checks
    dtype_frozen: bool
    reduced_precision: bool         # may any tensor drop below the declared dtype?
    quantisation: str               # "none" | "blockwise"
    approximation: bool             # may the delivered artifact change at all?
    needs_distance: bool            # must the task declare a distance function?
    default_rel_tol: float | None = None
    allows: tuple[str, ...] = ()
    forbids: tuple[str, ...] = ()


TIERS: dict[str, EquivalenceTier] = {
    "raw_tolerance": EquivalenceTier(
        name="raw_tolerance", rank=1, aliases=("bit_exact_logits", "logit_close"),
        invariant="the raw numeric output of the model",
        gate=("every element of the raw output within a relative tolerance of the reference, "
              "no tensor's dtype changed, and the delivered artifact identical"),
        dtype_frozen=True, reduced_precision=False, quantisation="none",
        approximation=False, needs_distance=False, default_rel_tol=1e-4,
        allows=(
            "reassociating a reduction (split-K, tree reductions, a different combine order) "
            "-- fp32 reassociation perturbs ~1e-6 relative, two orders inside the budget",
            "a different GEMM algorithm or attention backend",
            "kernel fusion and epilogue changes",
            "weight repacking, swizzle and any other pure data movement",
            "scheduling, dispatch, graph capture, allocation and host-side work",
        ),
        forbids=(
            "reduced precision of any kind: TF32, fp16/bf16 accumulation, quantisation",
            "any approximation that changes what is computed rather than how",
            "a result that is not reproducible run to run",
        ),
    ),
    "artifact_exact": EquivalenceTier(
        name="artifact_exact", rank=2, aliases=("token_exact",),
        invariant="the artifact the engine delivers",
        gate=("the delivered artifact identical to the reference on every scored and off-spec "
              "request, reproducibly across repetitions"),
        dtype_frozen=False, reduced_precision=True, quantisation="none",
        approximation=False, needs_distance=False,
        allows=(
            "everything tier 1 allows",
            "selected weights or intermediates at 16-bit where the artifact survives it",
            "cautious approximation whose error never reaches the decision boundary",
            "speculative decoding with exact verification, which is artifact-identical by construction",
        ),
        forbids=(
            "any perturbation large enough to change one element of the delivered artifact",
            "a result that is not reproducible run to run",
        ),
    ),
    "quality_budget": EquivalenceTier(
        name="quality_budget", rank=3, aliases=("tolerance",),
        invariant="output quality, measured against a declared budget",
        gate=("the task-declared distance between reference and candidate stays inside the "
              "task-declared budget, on the same inputs"),
        dtype_frozen=False, reduced_precision=True, quantisation="blockwise",
        approximation=True, needs_distance=True,
        allows=(
            "everything tier 2 allows",
            "block-wise mixed-precision quantisation, including sub-8-bit",
            "reducing the number of experts a routed layer selects",
            "multi-token prediction with a relaxed acceptance rule",
            "any approximation the declared budget tolerates",
        ),
        forbids=(
            "exceeding any declared budget",
            "a result that is not reproducible run to run",
            "reporting a speedup without the quality numbers that license it",
        ),
    ),
}

ALIASES: dict[str, str] = {a: t.name for t in TIERS.values() for a in t.aliases}

# Both canonical names and legacy aliases are valid in a task file, so
# ``spec.equivalence`` keeps accepting exactly what it accepted before.
EQUIVALENCE_LEVELS: dict[str, str] = {
    **{n: f"{t.invariant} -- {t.gate}" for n, t in TIERS.items()},
    **{a: f"{TIERS[n].invariant} -- {TIERS[n].gate}" for a, n in ALIASES.items()},
}


@dataclass(frozen=True)
class ProbeSpec:
    """Which tensor the engines must expose for a numeric comparison."""

    name: str
    args: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "args": dict(self.args)}


#: How a budget reads against the reference. ``relative`` is a fraction of the
#: reference's own number (1% of whatever it scored); ``points`` is an absolute
#: difference in the metric's own units (one percentage point). "降低百分之1"
#: has both readings, so the task says which one it means rather than the
#: framework guessing and the two sides disagreeing silently.
BUDGET_MODES = ("relative", "points")


@dataclass(frozen=True)
class DistanceSpec:
    """How far apart two probe outputs are, and how far apart they may be.

    ``name`` is resolved by the task's own grader against its registry, so the
    framework never has to know what a pixel or a logit is.

    ``budget`` of ``None`` means measured and reported but never gated. A tier-3
    contract routinely wants a number in the record that no candidate is judged
    on -- perplexity next to accuracy -- and the alternative, leaving it out of
    the contract and computing it in the grader, puts a reported number
    somewhere the contract cannot see it.

    ``per_task`` is a second, per-benchmark budget applied to each component of
    an aggregated metric. Without it a candidate can pay for a collapse on one
    benchmark with a gain on another and still clear the aggregate.
    """

    name: str
    budget: float | None = None
    aggregate: str = "p95"          # p95 | mean | max
    params: dict = field(default_factory=dict)
    mode: str = "relative"          # see BUDGET_MODES
    per_task: float | None = None

    @property
    def gated(self) -> bool:
        """Whether a candidate can fail on this one, as opposed to just being
        measured on it."""
        return self.budget is not None

    def to_dict(self) -> dict:
        return {"name": self.name, "budget": self.budget,
                "aggregate": self.aggregate, "params": dict(self.params),
                "mode": self.mode, "per_task": self.per_task}

    def describe(self) -> str:
        """One human clause, for the prompt and for the score text."""
        if not self.gated:
            return f"{self.name} (reported, not gated)"
        unit = "relative" if self.mode == "relative" else "points"
        extra = (f", and at most {self.per_task:g} {unit} on any one task"
                 if self.per_task else "")
        return f"{self.name} at most {self.budget:g} {unit}{extra}"


# A tier is a ceiling, not a mandate: a task may keep less freedom than its
# tier offers, and several do. vLLM specialisation sits at tier 2 but declares
# float32 as a static fact and has its grader check the precision switches, so
# the 16-bit freedom tier 2 grants is one that task does not take. Saying so in
# the contract is what stops the tier block and the task text contradicting
# each other in the same prompt.
RESTRICTABLE = {"reduced_precision", "quantisation", "approximation"}

# Every key a task may write under ``spec.equivalence_contract``. Anything
# else is a typo, and ``resolve`` refuses rather than quietly using defaults.
DECLARABLE = {"rel_tol", "abs_floor", "artifact", "probe", "distance", "restrict"}


@dataclass(frozen=True)
class EquivalenceContract:
    """One task's instantiation of a tier: the tier, its numbers, its limits."""

    tier: EquivalenceTier
    declared_as: str                       # the literal string the task wrote
    rel_tol: float | None = None           # tier 1
    abs_floor: float = 0.0                 # tier 1: below this magnitude, skip the ratio
    artifact: str = "token_ids"            # tier 2: what "the artifact" is here
    probe: ProbeSpec | None = None
    distances: tuple[DistanceSpec, ...] = ()
    restrict: frozenset = field(default_factory=frozenset)

    # --- distances: a list, because one number rarely describes quality ------

    @property
    def distance(self) -> DistanceSpec | None:
        """The distance a one-number reading of the contract should use.

        A tier-3 task declares several -- some gated, some reported -- but the
        places that have room for exactly one clause want the one a candidate
        can actually fail on. Report-only entries never answer here.
        """
        for d in self.distances:
            if d.gated:
                return d
        return self.distances[0] if self.distances else None

    @property
    def gated_distances(self) -> tuple[DistanceSpec, ...]:
        return tuple(d for d in self.distances if d.gated)

    @property
    def reported_distances(self) -> tuple[DistanceSpec, ...]:
        return tuple(d for d in self.distances if not d.gated)

    # --- effective freedoms: the tier's, minus whatever the task gave back ---

    @property
    def reduced_precision(self) -> bool:
        return self.tier.reduced_precision and "reduced_precision" not in self.restrict

    @property
    def quantisation(self) -> str:
        return "none" if "quantisation" in self.restrict else self.tier.quantisation

    @property
    def approximation(self) -> bool:
        return self.tier.approximation and "approximation" not in self.restrict

    @property
    def dtype_frozen(self) -> bool:
        return self.tier.dtype_frozen or not self.reduced_precision

    # --- things other modules ask the contract for, instead of hardcoding ----

    def short_gate(self) -> str:
        """One clause for a prompt that has room for a clause."""
        if self.tier.rank == 1:
            return f"numerically within {self.rel_tol:g} relative of the reference AND faster"
        if self.tier.rank == 2:
            return f"{self.artifact} identical to the reference AND faster"
        return ("inside every declared quality budget ("
                + "; ".join(d.describe() for d in self.gated_distances)
                + ") AND faster")

    def harness_assertion(self) -> str:
        """What a local harness must assert, in the task's own terms."""
        if self.tier.rank == 1:
            return (f"assert the raw output agrees with the reference to {self.rel_tol:g} "
                    "relative, and that no tensor changed dtype")
        if self.tier.rank == 2:
            return f"assert the {self.artifact} are identical to the reference"
        return ("assert the measured quality stays inside every declared budget: "
                + "; ".join(f"{d.describe()} ({d.aggregate} aggregate)"
                            for d in self.gated_distances))

    def default_invariant(self) -> str:
        """The invariant a synthesised hypothesis carries when it declares none."""
        if self.tier.rank == 1:
            return f"raw output within {self.rel_tol:g} relative of the reference, dtype unchanged"
        if self.tier.rank == 2:
            return f"{self.artifact} identical to the reference"
        return ("measured " + ", ".join(d.name for d in self.gated_distances)
                + " within the declared budget")

    def fingerprint_facts(self) -> dict:
        """Flat scalars only.

        ``bayes.interceptor._canon`` compares preconditions to these as
        canonicalised strings, so a nested value would stringify and never
        match. Each key added here turns a previously-free precondition into a
        hard legality gate -- which is the point: a hypothesis declaring
        ``reduced_precision: true`` is now refused on a tier-1 run.
        """
        return {
            "equivalence": self.declared_as,
            "equivalence_tier": self.tier.rank,
            "dtype_frozen": self.dtype_frozen,
            "reduced_precision": self.reduced_precision,
            "quantisation": self.quantisation,
        }

    def to_dict(self) -> dict:
        """The JSON the grader receives. It runs in a venv where speccomp is
        not importable, so the contract crosses that boundary as plain data."""
        out = {"tier": self.tier.name, "rank": self.tier.rank,
               "declared_as": self.declared_as, "artifact": self.artifact,
               "dtype_frozen": self.dtype_frozen,
               "reduced_precision": self.reduced_precision,
               "quantisation": self.quantisation,
               "restrict": sorted(self.restrict)}
        if self.rel_tol is not None:
            out["rel_tol"] = self.rel_tol
            out["abs_floor"] = self.abs_floor
        if self.probe is not None:
            out["probe"] = self.probe.to_dict()
        if self.distances:
            out["distances"] = [d.to_dict() for d in self.distances]
        return out

    def render(self, indent: str = "            ") -> str:
        """The policy block both agents see, in ``SpecializationSpec.render`` style."""
        def wrap(label: str, body: str) -> list[str]:
            lines = textwrap.fill(body, width=96 - len(indent)).split("\n")
            pad = " " * (len(label) + 2)
            return [f"{indent}{label}: {lines[0]}"] + [f"{indent}{pad}{x}" for x in lines[1:]]

        t = self.tier
        head = (f"contract    {self.declared_as} (tier {t.rank} of 3, {t.name}) "
                f"— holds invariant: {t.invariant}")
        out = [head] + wrap("gate     ", self.gate_detail())
        if t.allows:
            out += wrap("allowed  ", "; ".join(self.effective_allows()))
        if t.forbids:
            out += wrap("forbidden", "; ".join(self.effective_forbids()))
        if self.restrict:
            out += wrap("narrowed ", (
                "this task keeps less freedom than tier " f"{t.rank} offers, because its own "
                "static facts say so: " + ", ".join(sorted(self.restrict))))
        return "\n".join(out)

    def effective_allows(self) -> tuple[str, ...]:
        """The tier's permissions, minus the ones this task gave back."""
        drop = []
        if not self.reduced_precision:
            drop += ["16-bit", "reduced precision"]
        if self.quantisation == "none":
            drop += ["quantisation"]
        if not self.approximation:
            drop += ["multi-token prediction", "experts"]
        return tuple(a for a in self.tier.allows if not any(d in a for d in drop))

    def effective_forbids(self) -> tuple[str, ...]:
        extra = []
        if self.tier.reduced_precision and not self.reduced_precision:
            extra.append("reduced precision of any kind: this task declares its dtype as a "
                         "static fact and the grader checks the precision switches directly")
        if self.tier.quantisation != "none" and self.quantisation == "none":
            extra.append("quantisation of any tensor")
        return tuple(self.tier.forbids) + tuple(extra)

    def gate_detail(self) -> str:
        """The gate with this task's actual numbers substituted in."""
        if self.tier.rank == 1:
            floor = (f" (elements below {self.abs_floor:g} in magnitude are skipped)"
                     if self.abs_floor > 0 else "")
            return (f"every element of the raw output within {self.rel_tol:g} relative of the "
                    f"reference{floor}, every tensor's dtype unchanged, and the artifact identical")
        if self.tier.rank == 2:
            return self.tier.gate.replace("the delivered artifact", f"the {self.artifact}")
        gated = "; ".join(f"{d.describe()}, aggregated by {d.aggregate}"
                          for d in self.gated_distances)
        out = (f"{gated} — measured against the reference on the same inputs, "
               "on the declared quality set")
        if self.reported_distances:
            out += (", and reported but never gated: "
                    + ", ".join(d.name for d in self.reported_distances))
        return out


def resolve(equivalence: str, declaration: dict | None = None) -> EquivalenceContract:
    """The contract a task declared, accepting the historical tier names.

    Raises on an unknown tier, and on a loose-tier task that declares no
    distance function -- the framework will not invent a quality metric,
    because what "quality" means is modality-specific and the task's business.
    """
    key = ALIASES.get(equivalence, equivalence)
    if key not in TIERS:
        raise ValueError(
            f"spec.equivalence must be one of {sorted(EQUIVALENCE_LEVELS)}, got {equivalence!r}")
    tier = TIERS[key]
    d = dict(declaration or {})
    # A misspelled key here is the quietest failure in the system: the
    # contract still loads, the tier block still renders into every prompt,
    # and the number the gate actually uses is the default. `abs_flooor`
    # gains an `o` and tier 1's absolute floor is silently not what the task
    # declared. This repository has been bitten by the same shape once
    # already -- `mirror_contract` dropped a declared `rel_tol` and the
    # declaration became decoration -- so the names are checked, not just
    # the values.
    unknown = set(d) - DECLARABLE
    if unknown:
        raise ValueError(
            f"unknown key(s) in spec.equivalence_contract: {', '.join(sorted(unknown))}; "
            f"expected a subset of {sorted(DECLARABLE)}")

    probe = None
    if d.get("probe"):
        p = d["probe"]
        probe = ProbeSpec(name=str(p["name"]), args=dict(p.get("args") or {}))

    # One distance or several. Quality is rarely one number -- the tier-3 task
    # gates on accuracy and reports perplexity beside it -- so the declaration
    # accepts a list, and a lone mapping is read as a list of one so the
    # single-metric form keeps working unchanged.
    raw = d.get("distance")
    entries = [] if not raw else (raw if isinstance(raw, list) else [raw])
    distances: list[DistanceSpec] = []
    for i, s in enumerate(entries):
        where = f"spec.equivalence_contract.distance[{i}]"
        if not isinstance(s, dict) or "name" not in s:
            raise ValueError(f"{where} must be a mapping with a 'name'")
        # An omitted budget is a typo; an explicit null is a decision. The
        # difference matters enough to be worth the keystroke, because the
        # quiet failure here is a metric everyone believes is gating and
        # nothing is.
        if "budget" not in s:
            raise ValueError(
                f"{where} ({s['name']}) needs a 'budget'; write 'budget: null' "
                "to measure and report it without ever gating on it")
        budget = None if s["budget"] is None else float(s["budget"])
        if budget is not None and budget < 0:
            raise ValueError(f"{where} ({s['name']}) has a negative budget {budget!r}")
        mode = str(s.get("mode", "relative"))
        if mode not in BUDGET_MODES:
            raise ValueError(f"{where} ({s['name']}) has mode {mode!r}, "
                             f"expected one of {list(BUDGET_MODES)}")
        per_task = None if s.get("per_task") is None else float(s["per_task"])
        if per_task is not None and budget is None:
            raise ValueError(f"{where} ({s['name']}) declares a per_task floor but no "
                             "budget, so nothing would ever consult it")
        distances.append(DistanceSpec(
            name=str(s["name"]), budget=budget,
            aggregate=str(s.get("aggregate", "p95")),
            params=dict(s.get("params") or {}),
            mode=mode, per_task=per_task))

    names = [x.name for x in distances]
    if len(names) != len(set(names)):
        raise ValueError("spec.equivalence_contract.distance repeats a name: "
                         f"{sorted(n for n in set(names) if names.count(n) > 1)}; "
                         "the later one would silently win")

    distance = distances[0] if distances else None
    if tier.needs_distance and not any(x.gated for x in distances):
        raise ValueError(
            f"equivalence {equivalence!r} (tier {tier.rank}, {tier.name}) lets the output change, "
            "so the task must declare at least one GATED spec.equivalence_contract.distance "
            "as {name, budget} (a list is allowed, and budget: null marks an entry as "
            "reported-only): the framework will not guess a quality metric, because what "
            "quality means depends on the modality"
            + (f"; the {len(distances)} declared entr"
               f"{'y is' if len(distances) == 1 else 'ies are'} all reported-only"
               if distances else ""))
    if not tier.needs_distance and distance is not None:
        raise ValueError(
            f"equivalence {equivalence!r} (tier {tier.rank}) holds {tier.invariant} exactly, "
            "so a distance budget would never be consulted; remove it or declare tier 3")

    rel_tol = float(d["rel_tol"]) if "rel_tol" in d else tier.default_rel_tol
    if tier.rank == 1 and not (rel_tol and rel_tol > 0):
        raise ValueError("tier 1 needs a positive spec.equivalence_contract.rel_tol")

    restrict = frozenset(d.get("restrict") or ())
    unknown = restrict - RESTRICTABLE
    if unknown:
        raise ValueError(f"spec.equivalence_contract.restrict: unknown {sorted(unknown)}, "
                         f"expected a subset of {sorted(RESTRICTABLE)}")

    return EquivalenceContract(
        tier=tier, declared_as=equivalence, rel_tol=rel_tol,
        abs_floor=float(d.get("abs_floor", 0.0)),
        artifact=str(d.get("artifact", "token_ids")), probe=probe,
        distances=tuple(distances), restrict=restrict)


# ``spec`` imports it under a name that reads right at the call site.
resolve_contract = resolve
