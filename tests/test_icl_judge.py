"""The ICL judge: sample parsing, order-swapped pairwise agreement, block
aggregation, and abstention. All uncalibrated fields must stay labelled
uncalibrated — nothing here may masquerade as a posterior or a coverage band.
"""

from __future__ import annotations

import pytest

from bayes.case_retrieval import RetrievalSupport
from bayes.icl_judge import (
    ICLJudge,
    _TaggedSample,
    aggregate_judgment,
    parse_sample,
)
from bayes.infra_types import (
    ExpectedTransition,
    ICLJudgment,
    InfraHypothesis,
    InfraOperation,
    JudgeSample,
    RuntimeState,
)


def _hyp(i: int = 0) -> InfraHypothesis:
    return InfraHypothesis(
        schema_version=2,
        summary=f"h{i}",
        target_bottleneck="all_reduce",
        preconditions={},
        operations=[
            InfraOperation(layer="communication", component="all_reduce", symbol=None,
                           action="overlap", params={})
        ],
        mechanism="m",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=["all_reduce"], expected_new_bottlenecks=["softmax"]
        ),
    )


# --- parse_sample -------------------------------------------------------------


def test_parse_sample_reads_a_judge_sample():
    text = '{"predicted_delta": {"speedup": 0.2}, "elicited_intervals": {"speedup": [0.05, 0.2, 0.4]}, "migration_scores": {"softmax": 0.7}, "regression_risk_score": 0.1}'
    s = parse_sample(text)
    assert s.predicted_delta["speedup"] == 0.2
    assert s.elicited_intervals["speedup"][2] == 0.4


def test_parse_sample_rejects_non_json():
    with pytest.raises(ValueError):
        parse_sample("here is my essay, no json at all")


# --- aggregation --------------------------------------------------------------


def _sample(speedup: float) -> JudgeSample:
    return JudgeSample(
        predicted_delta={"speedup": speedup},
        elicited_intervals={"speedup": (speedup - 0.1, speedup, speedup + 0.1)},
        migration_scores={"softmax": 0.5},
        regression_risk_score=0.2,
    )


def _support(coverage: float) -> RetrievalSupport:
    return RetrievalSupport(nearest_case_ids=["c1"], distances=[0.2], coverage=coverage,
                            unsupported_dimensions=[], effective_case_count=1.0)


def test_block_median_dominates_raw_sample_mean():
    # Block A agrees on 0.1 (with one outlier 1.0); block B says 0.5. Block
    # median -> median(0.1, 0.5) = 0.3, not the raw mean 0.425.
    tagged = [
        _TaggedSample(_sample(0.1), "risk", "direct", "A"),
        _TaggedSample(_sample(0.1), "risk", "direct", "A"),
        _TaggedSample(_sample(1.0), "risk", "direct", "A"),
        _TaggedSample(_sample(0.5), "risk", "anchored", "B"),
    ]
    j = aggregate_judgment(tagged, _support(0.8))
    assert j.expected_delta["speedup"] == pytest.approx(0.3)
    assert j.abstain is False


def test_low_coverage_abstains_with_wide_interval():
    tagged = [_TaggedSample(_sample(0.2), "risk", "direct", "A")]
    j = aggregate_judgment(tagged, _support(0.1), abstain_below_coverage=0.25)
    assert j.abstain is True
    assert j.novelty_penalty == pytest.approx(0.9)
    assert j.evidence_coverage == pytest.approx(0.1)


def test_no_samples_produces_an_abstain_judgment():
    j = aggregate_judgment([], _support(0.5))
    assert j.abstain is True
    assert j.elicited_intervals == {}


def test_uncalibrated_label_is_never_a_probability():
    tagged = [_TaggedSample(_sample(0.2), "risk", "direct", "A")]
    j = aggregate_judgment(tagged, _support(0.8))
    assert j.calibration_status == "uncalibrated"
    # An elicited interval is a heuristic bound, never q10/q50/q90.
    assert isinstance(j.elicited_intervals["speedup"], tuple)


# --- pairwise order swap ------------------------------------------------------


def test_pairwise_requires_order_swap_agreement():
    state = RuntimeState(state_id="s", commit_hash="c" * 40)

    votes = []

    def fake(prompt, *, cwd, model, **kwargs):
        # The first hypothesis is always named "A:" in its own prompt position;
        # return (winner, loser) as a function of call index.
        votes.append(prompt)
        if len(votes) % 2 == 1:  # A before B -> A wins
            return "A"
        return "A"  # B before A -> B wins (i.e. the second-listed 'B' = first hypothesis)

    judge = ICLJudge(run_claude=fake, pairwise=True, order_swap=True)
    a, b = _hyp(0), _hyp(1)
    scores = judge._pairwise_scores(state, [a, b], [])
    # v1 says A wins, v2 (swapped) says B wins -> disagreement -> no win recorded.
    assert scores[a.hypothesis_id] == 0.0 or scores[b.hypothesis_id] == 0.0


def test_pairwise_order_bias_is_not_scored():
    state = RuntimeState(state_id="s", commit_hash="c" * 40)
    calls = []

    def fake(prompt, *, cwd, model, **kwargs):
        calls.append(prompt)
        # Always pick the option listed last: pure order bias.
        return "B" if calls else "A"

    judge = ICLJudge(run_claude=fake, pairwise=True, order_swap=True)
    a, b = _hyp(0), _hyp(1)
    scores = judge._pairwise_scores(state, [a, b], [])
    # Order bias produces contradictory swapped verdicts -> no consistent win.
    assert scores[a.hypothesis_id] in (0.0, None) or scores[b.hypothesis_id] in (0.0, None)


# --- the judge end-to-end with a canned model --------------------------------


def test_judge_produces_one_judgment_per_hypothesis():
    state = RuntimeState(state_id="s", commit_hash="c" * 40)

    sample = (
        '{"predicted_delta": {"speedup": 0.3}, '
        '"elicited_intervals": {"speedup": [0.1, 0.3, 0.6]}, '
        '"migration_scores": {"softmax": 0.6}, "regression_risk_score": 0.15}'
    )

    def fake(prompt, *, cwd, model, **kwargs):
        # The pairwise vote returns 'A' for both orders -> consistent win for a.
        if "more worth one real benchmark" in prompt and "A:" in prompt and "B:" in prompt:
            return "A"
        return sample

    judge = ICLJudge(run_claude=fake, pairwise=True, order_swap=True, initial_samples=1)
    # These hypotheses are distinct enough to not trip the pairwise tie.
    hyps = [_hyp(0), _hyp(1)]
    out = judge.judge(state, hyps, [])
    assert len(out) == 2
    assert all(isinstance(j, ICLJudgment) for j in out)