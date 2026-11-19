"""Search workload vs held-out workload isolation.

A held-out evaluation must never flow back into the case history that the ICL
judge retrieves from: it exists only for final, unbiased reporting.
"""

from __future__ import annotations

from bayes.infra_engine import TransitionArchive
from bayes.infra_types import (
    ExpectedTransition,
    InfraHypothesis,
    InfraOperation,
    TransitionCase,
)


def _hyp() -> InfraHypothesis:
    return InfraHypothesis(
        schema_version=2, summary="h", target_bottleneck="all_reduce",
        preconditions={},
        operations=[InfraOperation(layer="communication", component="all_reduce",
                                   symbol=None, action="overlap", params={})],
        mechanism="m",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=["all_reduce"], expected_new_bottlenecks=[]
        ),
    )


def _case(case_id):
    return TransitionCase(
        case_id=case_id,
        decision_timestamp="t",
        result_timestamp="t2",
        parent_commit="a" * 40,
        candidate_commit="b" * 40,
        workload_split="throughput",
        pre_state_summary={"bottlenecks": ["all_reduce"]},
        hypothesis=_hyp(),
        code_diff_ref="d",
        status="improved",
        outcome={"speedup": 1.2},
    )


def test_held_out_never_reaches_retrieval(tmp_path):
    archive = TransitionArchive(tmp_path / "cases")
    archive.add(_case("search-1"))
    archive.add_held_out(_case("holdout-1"))

    ids = [c.case_id for c in archive.all()]
    assert ids == ["search-1"], "held-out results must not appear in retrieval history"
    assert [c.case_id for c in archive.held_out_cases()] == ["holdout-1"]


def test_held_out_roundtrip_preserves_the_flag(tmp_path):
    archive = TransitionArchive(tmp_path / "cases")
    archive.add_held_out(_case("holdout-2"))
    restored = archive.held_out_cases()
    assert len(restored) == 1
    assert restored[0].provenance["held_out"] is True


def test_best_deployable_ignores_held_out(tmp_path):
    archive = TransitionArchive(tmp_path / "cases")
    archive.add(_case("search-slow"))
    better = _case("holdout-best")
    better.outcome = {"speedup": 99.0}
    archive.add_held_out(better)

    best = archive.best_deployable("speedup")
    assert best is not None
    # The held-out case must not win the deployable ranking either.
    assert best.case_id == "search-slow"