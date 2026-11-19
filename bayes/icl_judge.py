"""In-context judgment replacing the trained surrogate.

A commercial model is good at case-based ranking and mechanism reasoning, but a
single "success probability 0.8" it emits is *not* a probability. So the judge
is built around: pairwise ranking with order swap (the robust signal), anchored
absolute intervals (the auxiliary signal), and block-vs-block disagreement (the
uncertainty proxy). Multiple samples from one prompt are pooled only within a
block — role x prompt family x retrieval subset — and the blocks are combined by
median, never by averaging raw samples that are near-duplicates of each other.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .case_retrieval import CaseRetriever, RetrievalSupport
from .infra_types import (
    ICLJudgment,
    InfraHypothesis,
    JudgeSample,
    RuntimeState,
    TransitionCase,
)

# The judgment panel. Not every candidate needs all four roles: the judge starts
# with the first two and escalates when coverage is low, the pairwise vote is
# contested, or the potential payoff is large.
ROLES = [
    "performance_mechanism_analyst",
    "systems_risk_auditor",
    "counterfactual_skeptic",
    "evidence_auditor",
]
PROMPT_FAMILIES = ["direct", "anchored"]


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


@dataclass
class _TaggedSample:
    sample: JudgeSample
    role: str
    family: str
    subset: str

    @property
    def block(self) -> tuple[str, str, str]:
        return (self.role, self.family, self.subset)


def _block_centers(tagged: list[_TaggedSample], fn) -> dict[tuple, float]:
    groups: dict[tuple, list[float]] = {}
    for t in tagged:
        groups.setdefault(t.block, []).append(fn(t.sample))
    return {b: _median(vals) for b, vals in groups.items()}


def _mad(values: list[float], center: float) -> float:
    return _median([abs(v - center) for v in values]) if values else 0.0


def aggregate_judgment(
    tagged: list[_TaggedSample],
    support: RetrievalSupport,
    *,
    aleatoric_noise: float = 0.0,
    abstain_below_coverage: float = 0.25,
    pairwise_score: float | None = None,
    order_consistency: float = 0.0,
    calibration_status: str = "uncalibrated",
) -> ICLJudgment:
    """Combine tagged samples into one judgment, block-median first.

    Raw samples from the same prompt are correlated; only their *block centers*
    are treated as independent-ish, and the spread of those centers is the
    prompt-sensitivity proxy — not a posterior variance.
    """
    if not tagged:
        return ICLJudgment(
            expected_delta={}, elicited_intervals={}, migration_scores={},
            regression_risk_score=0.0, aleatoric_noise=aleatoric_noise,
            prompt_sensitivity=0.0, novelty_penalty=1.0 - support.coverage,
            evidence_coverage=support.coverage, pairwise_score=pairwise_score,
            order_consistency=order_consistency, calibration_status=calibration_status,
            abstain=True,
        )

    objectives = set()
    for t in tagged:
        objectives |= set(t.sample.predicted_delta) | set(t.sample.elicited_intervals)
    objectives = sorted(objectives)

    # Field extraction per block, then median across blocks. A field absent from
    # a sample contributes 0 within its block.
    def centers(fn) -> list[float]:
        return list(_block_centers(tagged, fn).values())

    expected_delta = {
        k: _median(centers(lambda s, k=k: s.predicted_delta.get(k, 0.0)))
        for k in objectives
    }

    def interval_bound(k: str, idx: int) -> float:
        return _median(centers(lambda s: s.elicited_intervals.get(k, (0.0, 0.0, 0.0))[idx]))

    elicited_intervals = {
        k: (interval_bound(k, 0), interval_bound(k, 1), interval_bound(k, 2))
        for k in objectives
    }

    risk_centers = centers(lambda s: s.regression_risk_score)
    regression_risk_score = _median(risk_centers)

    mig_keys = set()
    for t in tagged:
        mig_keys |= set(t.sample.migration_scores)
    migration_scores = {
        k: _median(centers(lambda s, k=k: s.migration_scores.get(k, 0.0)))
        for k in sorted(mig_keys)
    }

    # Prompt sensitivity = spread of block centers (median abs deviation) over
    # the primary predicted quantity.
    primary = centers(lambda s: s.predicted_delta.get("speedup", s.predicted_delta.get("score", 0.0)))
    if primary and len(primary) > 1:
        prompt_sensitivity = _mad(primary, _median(primary))
    elif risk_centers and len(risk_centers) > 1:
        prompt_sensitivity = _mad(risk_centers, _median(risk_centers))
    else:
        prompt_sensitivity = 0.0

    coverage = support.coverage
    abstain = (coverage < abstain_below_coverage) or (not tagged)

    return ICLJudgment(
        expected_delta=expected_delta,
        elicited_intervals=elicited_intervals,
        migration_scores=migration_scores,
        regression_risk_score=regression_risk_score,
        aleatoric_noise=aleatoric_noise,
        prompt_sensitivity=prompt_sensitivity,
        novelty_penalty=1.0 - coverage,
        evidence_coverage=coverage,
        pairwise_score=pairwise_score,
        order_consistency=order_consistency,
        calibration_status=calibration_status,
        abstain=abstain,
        evidence_refs=support.nearest_case_ids,
    )


def parse_sample(text: str) -> JudgeSample:
    """Parse one model judgment; tolerant of fences, wrapping and multi-line JSON."""
    from .adapters import _extract_json

    data = _extract_json(text)
    if isinstance(data, dict) and "predicted_delta" in data:
        return JudgeSample.from_dict(data)
    raise ValueError("no JudgeSample JSON in model output")


_SAMPLE_SCHEMA = (
    # Spelled out because the field name was not enough. Asked for a
    # "predicted_delta" of speedup, a model fills in 1.02 meaning "1.02x" --
    # an absolute multiplier, not a change -- and every residual then carries
    # a constant near 1.0. The bias measured that constant instead of the
    # judge's optimism, and because a constant shifts every candidate
    # equally, correcting for it could not move a ranking. Measured on a real
    # run: bias -1.09 across fifteen pairs, with a true typical error of 0.06.
    # Name the key, do not describe it. `"<metric>"` was a free placeholder
    # and the model filled it with whatever it liked -- `tokens_per_s_b1_chat`,
    # `decode_tok_s`, `overall_speedup`. `primary_delta` now resolves those
    # aliases, but the cheaper fix is to stop generating them.
    '{"predicted_delta": {"speedup": <CHANGE from the parent, not an absolute '
    'value: +0.05 means five percent better than the parent, 0 means no change, '
    '-0.02 means slightly worse. Never write 1.05 for a five percent gain. '
    'You MAY add other metric keys beside it, but "speedup" must be present '
    'and must be the headline end-to-end gain>}, '
    '"elicited_intervals": {"speedup": [<lo>, <center>, <hi>], '
    'same units: changes from the parent, not absolute values}, '
    '"migration_scores": {"<component>": <0..1>}, '
    '"regression_risk_score": <0..1>, "evidence_case_ids": [..], '
    '"unsupported_claims": [..], "rationale": ".."}'
)


class ICLJudge:
    """The default ``candidate judge``: case-based, multi-view, order-swapped."""

    def __init__(
        self,
        *,
        retriever: CaseRetriever | None = None,
        model: str = "sonnet",
        run_claude=None,
        retrieval_k: int = 6,
        initial_samples: int = 2,
        escalation_samples: int = 6,
        pairwise: bool = True,
        order_swap: bool = True,
        abstain_below_coverage: float = 0.25,
        cheap: bool = False,
        parallel: bool = False,
        cwd: Path | None = None,
    ):
        self.retriever = retriever or CaseRetriever()
        # Where the judge's `claude -p` runs. It has the same tools as every
        # other call, so this is what it can read; the driver points it at the
        # parent's checkout rather than at the framework's own directory.
        # What has been measured about the engine being judged (the compiler's
        # context: the measured time breakdown, noise, contract). Set by the
        # driver before each brood. Without it the judge estimates a gain
        # blind -- measured on qwen38_flash_vllm, it valued kernel fusions at
        # +0.5% and host-side edits at +40-70% on a GPU-bound engine.
        self.context_text = ""
        self.cwd = Path(cwd) if cwd else Path(".")
        self.model = model
        self._run = run_claude
        self.retrieval_k = retrieval_k
        self.initial_samples = initial_samples
        self.escalation_samples = escalation_samples
        self.pairwise = pairwise
        self.order_swap = order_swap
        self.abstain_below_coverage = abstain_below_coverage
        self.cheap = cheap
        self.parallel = parallel
        self._order_consistency = 1.0

    # --- elicit -------------------------------------------------------------

    def _prompt(self, role: str, family: str, hypothesis: InfraHypothesis,
                state: RuntimeState, cases: list[TransitionCase]) -> str:
        from .adapters import hypothesis_to_text

        case_block = "\n".join(
            f"- [{c.status}] target {c.hypothesis.target_bottleneck}: {c.hypothesis.summary}"
            for c in cases
        ) or "(no cases)"
        bn = ", ".join(b.component for b in state.bottlenecks) or "(none)"
        measured = (f"WHAT HAS BEEN MEASURED (estimate every gain against this; an "
                    f"intervention cannot save more time than its target takes)\n"
                    f"{self.context_text.strip()}\n\n" if self.context_text else "")
        return (
            measured +
            f"Role: {role}.\n"
            f"Current bottlenecks: {bn}.\n"
            f"Relevant past cases (your only history):\n{case_block}\n\n"
            f"Candidate intervention:\n{hypothesis_to_text(hypothesis)}\n\n"
            f"Answer as one JSON object only, this schema:\n{_SAMPLE_SCHEMA}\n"
            f"Give conservative lo / center / optimistic hi bounds and state which "
            f"parts are unsupported by the evidence."
        )

    def _samples_for(
        self,
        hypothesis: InfraHypothesis,
        state: RuntimeState,
        cases: list[TransitionCase],
        *,
        before: str | None,
    ) -> list[_TaggedSample]:
        neighbors, support = self.retriever.retrieve_for_hypothesis(
            state, hypothesis, cases, self.retrieval_k, before=before
        )

        if self.cheap:
            # Economical path for unattended runs: one role, one prompt family,
            # one retrieval subset, one sample — a single LLM call per candidate.
            return [
                _TaggedSample(
                    parse_sample(
                        self._run(
                            self._prompt(ROLES[0], PROMPT_FAMILIES[0], hypothesis, state, neighbors),
                            cwd=self.cwd, model=self.model,
                        )
                    ),
                    ROLES[0], PROMPT_FAMILIES[0], "A",
                )
            ]

        escalate = support.coverage < self.abstain_below_coverage

        # Split neighbors into at least two subsets so block grouping is not
        # degenerate (a subset change is one source of epistemic disagreement).
        mid = max(1, len(neighbors) // 2)
        subsets = [("A", neighbors[:mid]), ("B", neighbors[mid:])]

        tagged: list[_TaggedSample] = []
        roles = ROLES if escalate else ROLES[:2]
        samples_per_block = max(1, (self.escalation_samples if escalate else self.initial_samples) // 2)
        for role in roles:
            for family in PROMPT_FAMILIES:
                for subset_name, subset_cases in subsets:
                    for _ in range(samples_per_block):
                        if self._run is None:
                            continue
                        prompt = self._prompt(role, family, hypothesis, state, subset_cases)
                        out = self._run(prompt, cwd=self.cwd, model=self.model)
                        sample = parse_sample(out)
                        tagged.append(_TaggedSample(sample, role, family, subset_name))
        return tagged

    # --- judge --------------------------------------------------------------

    def judge(
        self,
        state: RuntimeState,
        hypotheses: list[InfraHypothesis],
        cases: list[TransitionCase],
        *,
        before: str | None = None,
    ) -> list[ICLJudgment]:
        judgments: list[ICLJudgment] = []
        pairwise = self._pairwise_scores(state, hypotheses, cases, before=before) \
            if (self.pairwise and self._run is not None and len(hypotheses) > 1) else {}

        # Retrieval is cheap and CPU-bound; the LLM sample is the slow part, so
        # when parallel the per-hypothesis claude calls run concurrently.
        supports = [
            self.retriever.retrieve_for_hypothesis(state, h, cases, self.retrieval_k, before=before)[1]
            for h in hypotheses
        ]

        def _samples(h: InfraHypothesis):
            try:
                return self._samples_for(h, state, cases, before=before)
            except Exception:
                # One unparseable judgment must not sink the whole batch: an
                # abstain judgment (already low coverage) is the honest answer.
                return []

        if self.parallel and self._run is not None and len(hypotheses) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(len(hypotheses), 16)) as pool:
                tagged_lists = list(pool.map(_samples, hypotheses))
        else:
            tagged_lists = [_samples(h) for h in hypotheses]

        for h, support, tagged in zip(hypotheses, supports, tagged_lists, strict=True):
            judgments.append(
                aggregate_judgment(
                    tagged,
                    support,
                    abstain_below_coverage=self.abstain_below_coverage,
                    pairwise_score=pairwise.get(h.hypothesis_id),
                    order_consistency=self._order_consistency,
                )
            )
        return judgments

    # --- pairwise -----------------------------------------------------------

    def _vote(self, a: InfraHypothesis, b: InfraHypothesis, state: RuntimeState,
              cases: list[TransitionCase]) -> str:
        """Which of two candidates is worth one benchmark: 'first'|'second'|'tie'."""
        from .adapters import hypothesis_to_text

        measured = (f"WHAT HAS BEEN MEASURED\n{self.context_text.strip()}\n\n"
                    if self.context_text else "")
        prompt = (
            measured +
            "Which of two interventions is more worth one real benchmark "
            "budget? Answer exactly 'A', 'B', or 'TIE'.\n\n"
            f"A:\n{hypothesis_to_text(a)}\n\nB:\n{hypothesis_to_text(b)}"
        )
        out = self._run(prompt, cwd=self.cwd, model=self.model)
        s = out.strip().upper()
        if "TIE" in s:
            return "tie"
        if s.startswith("B"):
            return "second"
        return "first"

    def _pairwise_scores(self, state, hypotheses, cases, *, before=None) -> dict[str, float]:
        wins: dict[str, float] = {h.hypothesis_id: 0.0 for h in hypotheses}
        matches = {h.hypothesis_id: 0 for h in hypotheses}
        consistent_pairs, n_pairs = 0, 0
        for i in range(len(hypotheses)):
            for j in range(i + 1, len(hypotheses)):
                a, b = hypotheses[i], hypotheses[j]
                first = self._vote(a, b, state, cases)
                if not self.order_swap:
                    if first != "tie":
                        winner = a if first == "first" else b
                        wins[winner.hypothesis_id] += 1.0
                    matches[a.hypothesis_id] += 1
                    matches[b.hypothesis_id] += 1
                    continue
                # Order-swapped: a win is recorded only if the verdict is the same
                # candidate both ways. Listing order bias shows up as a flip.
                second = self._vote(b, a, state, cases)
                n_pairs += 1
                w1 = a if first == "first" else (b if first == "second" else None)
                w2 = b if second == "first" else (a if second == "second" else None)
                matches[a.hypothesis_id] += 1
                matches[b.hypothesis_id] += 1
                if w1 is not None and w1 is w2:
                    consistent_pairs += 1
                    wins[w1.hypothesis_id] += 1.0
                elif w1 is not None and w2 is not None:
                    # Swapped verdicts disagree: order bias, no win for either.
                    pass
        self._order_consistency = (consistent_pairs / n_pairs) if n_pairs else 1.0
        return {hid: (wins[hid] / matches[hid]) if matches[hid] else None for hid in wins}

    def rank_pairwise(self, state, hypotheses, cases, *, before=None):
        scores = self._pairwise_scores(state, hypotheses, cases, before=before)
        return sorted(hypotheses, key=lambda h: scores.get(h.hypothesis_id) or 0.0, reverse=True)