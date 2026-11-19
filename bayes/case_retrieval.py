"""Case-based retrieval for in-context judgment — no trained embedding model.

The first version uses an explicit rule distance (numeric robust-scale L1,
categorical mismatch, Jaccard over component/bottleneck sets) plus MMR to keep
the prompt mechanically diverse. It also reports *evidence coverage*: when the
target hardware, intervention type or bottleneck combination has never been
seen, coverage drops, and the judge must not dress model common-sense up as
history.
"""

from __future__ import annotations

import math

from .infra_types import (
    InfraHypothesis,
    RetrievalSupport,
    RuntimeState,
    TransitionCase,
)

# Weights for the distance components (they sum to 1.0). Tuned so the dominant
# signal is "same runtime state + same target components + same bottleneck",
# which is what makes a case a useful in-context example for a candidate.
DEFAULT_WEIGHTS = {
    "model": 0.15,
    "hardware": 0.15,
    "workload": 0.15,
    "bottleneck": 0.25,
    "components": 0.20,
    "actions": 0.10,
}

# A case marked as coming from another codebase/model/hardware is weak evidence:
# it still helps, but it is never weighted equally with a local, matched case.
DOMAIN_MISMATCH_PENALTY = 0.5


def _match_fraction(a: dict, b: dict) -> float:
    """0.0 when the two fingerprints agree on every shared key, up to 1.0."""
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    return sum(1.0 for k in keys if a[k] != b[k]) / len(keys)


def _jaccard_distance(a: list[str], b: list[str]) -> float:
    A, B = {str(x) for x in a}, {str(x) for x in b}
    if not A and not B:
        return 0.0
    return 1.0 - len(A & B) / len(A | B)


def _action_overlap(a: list[str], b: list[str]) -> float:
    A, B = {str(x) for x in a}, {str(x) for x in b}
    if not A and not B:
        return 0.0
    return 1.0 - len(A & B) / len(A | B)


class CaseRetriever:
    def __init__(self, weights: dict | None = None, mmr_lambda: float = 0.7):
        self.weights = weights or DEFAULT_WEIGHTS
        self.mmr_lambda = mmr_lambda

    # --- profiles -----------------------------------------------------------

    def state_profile(self, state: RuntimeState, hypothesis: InfraHypothesis | None) -> dict:
        ops = hypothesis.operations if hypothesis else []
        return {
            "model": dict(state.model_fingerprint or {}),
            "hardware": dict(state.hardware_fingerprint or {}),
            "workload": dict(state.workload_fingerprint or {}),
            "bottlenecks": [b.component for b in (state.bottlenecks or [])],
            "components": [op.component for op in ops],
            "actions": [op.action for op in ops],
            "objectives": {k: m.value for k, m in (state.objectives or {}).items()},
        }

    def case_profile(self, case: TransitionCase) -> dict:
        provenance = case.provenance or {}
        pre = case.pre_state_summary or {}
        return {
            "model": dict(provenance.get("model_fingerprint") or pre.get("model_fingerprint") or {}),
            "hardware": dict(provenance.get("hardware_fingerprint") or pre.get("hardware_fingerprint") or {}),
            "workload": dict(provenance.get("workload_fingerprint") or pre.get("workload_fingerprint") or {"split": case.workload_split}),
            "bottlenecks": [str(b) for b in (pre.get("bottlenecks") or [])],
            "components": [op.component for op in case.hypothesis.operations],
            "actions": [op.action for op in case.hypothesis.operations],
            "objectives": dict(pre.get("objectives") or {}),
        }

    # --- distances ----------------------------------------------------------

    def _objective_scale(self, cases: list[TransitionCase]) -> dict[str, float]:
        """Robust scale (IQR) per objective, across the given history.

        Used to normalise the numeric L1 term so a metric in tokens/sec and a
        metric in seconds do not dominate each other by unit alone.
        """
        values: dict[str, list[float]] = {}
        for c in cases:
            for k, v in (self.case_profile(c)["objectives"]).items():
                try:
                    values.setdefault(k, []).append(float(v))
                except (TypeError, ValueError):
                    continue
        scale: dict[str, float] = {}
        for k, xs in values.items():
            xs = sorted(xs)
            q1 = xs[len(xs) // 4]
            q3 = xs[(3 * len(xs)) // 4]
            scale[k] = (q3 - q1) if (q3 - q1) > 0 else (abs(q3) or 1.0)
        return scale

    def _numeric_distance(self, q: dict, c: dict, scale: dict) -> float:
        shared = set(q.get("objectives", {})) & set(c.get("objectives", {}))
        if not shared:
            return 0.0
        total = 0.0
        for k in shared:
            try:
                diff = abs(float(q["objectives"][k]) - float(c["objectives"][k]))
            except (TypeError, ValueError):
                continue
            total += diff / max(scale.get(k, 1.0), 1e-9)
        return total / len(shared)

    def distance(self, q: dict, c: dict, scale: dict | None = None) -> float:
        w = self.weights
        d_model = _match_fraction(q["model"], c["model"]) * w.get("model", 0.0)
        d_hw = _match_fraction(q["hardware"], c["hardware"]) * w.get("hardware", 0.0)
        d_wl = _match_fraction(q["workload"], c["workload"]) * w.get("workload", 0.0)
        d_bn = _jaccard_distance(q["bottlenecks"], c["bottlenecks"]) * w.get("bottleneck", 0.0)
        d_cp = _jaccard_distance(q["components"], c["components"]) * w.get("components", 0.0)
        d_act = _action_overlap(q["actions"], c["actions"]) * w.get("actions", 0.0)
        numeric = self._numeric_distance(q, c, scale or {})
        return d_model + d_hw + d_wl + d_bn + d_cp + d_act + numeric

    # --- selection ----------------------------------------------------------

    def retrieve(
        self,
        query: dict,
        cases: list[TransitionCase],
        k: int,
        *,
        before: str | None = None,
    ) -> tuple[list[TransitionCase], RetrievalSupport]:
        """Return up to ``k`` relevant, mechanically diverse cases + support.

        ``before`` is the strict decision cutoff: only cases whose result was
        revealed strictly before it may be shown (no future leakage).
        """
        eligible = []
        for c in cases:
            if before is not None and c.result_timestamp is not None:
                if c.result_timestamp >= before:
                    continue
            eligible.append(c)

        profiles = [self.case_profile(c) for c in eligible]
        scale = self._objective_scale(eligible)
        distances = [self.distance(query, p, scale) for p in profiles]
        # Cross-project / cross-hardware cases are weak evidence: keep them in the
        # pool but shrink their similarity so they cannot outvote a local match.
        for i, c in enumerate(eligible):
            if (c.provenance or {}).get("domain_mismatch"):
                distances[i] = 1.0 - (1.0 - distances[i]) * DOMAIN_MISMATCH_PENALTY

        # MMR over similarity: reward closeness to the query, penalise mechanism
        # redundancy with already-selected cases.
        order = sorted(range(len(eligible)), key=lambda i: distances[i])
        selected: list[int] = []
        remaining = set(order)
        while remaining and len(selected) < k:
            best_i, best_score = None, -math.inf
            for i in remaining:
                sim = 1.0 - distances[i]
                diversity = 0.0
                for j in selected:
                    d = _action_overlap(profiles[i]["actions"], profiles[j]["actions"])
                    diversity = max(diversity, 1.0 - d)
                score = self.mmr_lambda * sim - (1.0 - self.mmr_lambda) * diversity
                if score > best_score:
                    best_i, best_score = i, score
            selected.append(best_i)
            remaining.discard(best_i)

        chosen = [eligible[i] for i in selected]
        chosen_distances = [distances[i] for i in selected]
        support = self.compute_support(query, chosen, chosen_distances, eligible)
        return chosen, support

    def compute_support(
        self,
        query: dict,
        chosen: list[TransitionCase],
        distances: list[float],
        all_eligible: list[TransitionCase],
    ) -> RetrievalSupport:
        profiles = [self.case_profile(c) for c in all_eligible]
        unsupported: list[str] = []

        def any_match(dim: str, predicate) -> bool:
            for p in profiles:
                if predicate(query, p):
                    return True
            return False

        checks = {
            "hardware": lambda q, p: q["hardware"] and q["hardware"] == p["hardware"],
            "model": lambda q, p: q["model"] and q["model"] == p["model"],
            "workload": lambda q, p: q["workload"] and q["workload"] == p["workload"],
            "bottleneck": lambda q, p: bool(set(q["bottlenecks"]) & set(p["bottlenecks"])),
            "components": lambda q, p: bool(set(q["components"]) & set(p["components"])),
        }
        matched = 0
        for dim, predicate in checks.items():
            if any_match(dim, predicate):
                matched += 1
            else:
                unsupported.append(dim)
        coverage = matched / len(checks) if checks else 0.0
        effective = sum(max(0.0, 1.0 - d) for d in distances)
        return RetrievalSupport(
            nearest_case_ids=[c.case_id for c in chosen],
            distances=list(distances),
            coverage=coverage,
            unsupported_dimensions=unsupported,
            effective_case_count=effective,
        )

    def retrieve_for_hypothesis(
        self,
        state: RuntimeState,
        hypothesis: InfraHypothesis,
        cases: list[TransitionCase],
        k: int,
        *,
        before: str | None = None,
    ) -> tuple[list[TransitionCase], RetrievalSupport]:
        return self.retrieve(self.state_profile(state, hypothesis), cases, k, before=before)