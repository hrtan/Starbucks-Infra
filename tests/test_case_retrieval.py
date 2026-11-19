"""Timestamp cutoff, held-out isolation, success/failure mixing, MMR diversity,
and domain-mismatch downweighting for TransitionCase retrieval.
"""

from __future__ import annotations

from bayes.case_retrieval import CaseRetriever
from bayes.infra_types import (
    ExpectedTransition,
    InfraHypothesis,
    InfraOperation,
    MetricEstimate,
    RuntimeState,
    TransitionCase,
)


def _hyp(components, actions, target="all_reduce"):
    return InfraHypothesis(
        schema_version=2,
        summary="h",
        target_bottleneck=target,
        preconditions={},
        operations=[
            InfraOperation(layer="communication", component=c, symbol=None, action=a, params={})
            for c, a in zip(components, actions)
        ],
        mechanism="m",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=[target], expected_new_bottlenecks=[]
        ),
    )


def _case(case_id, *, components, actions, bottlenecks, hardware=None, model=None,
          split="throughput", status="improved", result_ts="2026-09-29T00:00:00Z",
          domain_mismatch=False, objectives=None):
    return TransitionCase(
        case_id=case_id,
        decision_timestamp="2026-09-29T00:00:00Z",
        result_timestamp=result_ts,
        parent_commit="a" * 40,
        candidate_commit="b" * 40,
        workload_split=split,
        pre_state_summary={
            "bottlenecks": bottlenecks,
            "model_fingerprint": model or {},
            "hardware_fingerprint": hardware or {},
            "objectives": objectives or {},
        },
        hypothesis=_hyp(components, actions),
        code_diff_ref="d",
        status=status,
        outcome={"speedup": 0.2} if status == "improved" else None,
        provenance={"domain_mismatch": domain_mismatch},
    )


def _state(bottlenecks, *, hardware=None, model=None):
    from bayes.infra_types import Bottleneck

    return RuntimeState(
        state_id="s",
        commit_hash="c" * 40,
        model_fingerprint=model or {},
        hardware_fingerprint=hardware or {},
        workload_fingerprint={"split": "throughput"},
        bottlenecks=[Bottleneck(node_id=b, component=b, resource="gpu", critical_share=0.5)
                     for b in bottlenecks],
    )


def test_success_and_failure_cases_are_both_retrieved():
    r = CaseRetriever()
    cases = [
        _case("c1", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"], status="improved"),
        _case("c2", components=["all_reduce"], actions=["fuse"], bottlenecks=["all_reduce"], status="crashed"),
    ]
    h = _hyp(["all_reduce"], ["overlap"])
    chosen, support = r.retrieve_for_hypothesis(_state(["all_reduce"]), h, cases, k=2)
    assert {c.case_id for c in chosen} == {"c1", "c2"}, "a failure is negative evidence, not a miss"


def test_timestamp_cutoff_blocks_future_results():
    r = CaseRetriever()
    past = _case("past", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"],
                 result_ts="2026-09-29T00:00:00Z")
    future = _case("future", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"],
                   result_ts="2026-09-29T12:00:00Z")
    h = _hyp(["all_reduce"], ["overlap"])
    chosen, _ = r.retrieve_for_hypothesis(
        _state(["all_reduce"]), h, [past, future], k=2, before="2026-09-29T06:00:00Z"
    )
    assert [c.case_id for c in chosen] == ["past"]
    # A pending case (no result yet) is still eligible, since nothing has leaked.
    pending = _case("pend", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"],
                    result_ts=None)
    chosen, _ = r.retrieve_for_hypothesis(
        _state(["all_reduce"]), h, [past, pending], k=2, before="2026-09-29T06:00:00Z"
    )
    assert len(chosen) == 2


def test_numeric_distance_uses_robust_scale():
    r = CaseRetriever()
    near = _case("near", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"],
                 objectives={"speedup": 2.0})
    far = _case("far", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"],
                objectives={"speedup": 50.0})
    h = _hyp(["all_reduce"], ["overlap"])
    state = _state(["all_reduce"])
    state.objectives["speedup"] = MetricEstimate(value=2.0, n=1)
    d_near = r.distance(r.state_profile(state, h), r.case_profile(near), r._objective_scale([near, far]))
    d_far = r.distance(r.state_profile(state, h), r.case_profile(far), r._objective_scale([near, far]))
    assert d_near < d_far


def test_mmr_diversifies_mechanisms():
    r = CaseRetriever(mmr_lambda=0.3)  # heavily favour diversity
    cases = [
        _case(f"c{i}", components=["comp"], actions=["overlap"], bottlenecks=["bn"])
        for i in range(5)
    ]
    # A cluster of same-mechanism cases plus one different-mechanism case.
    cases.append(_case("diff", components=["comp"], actions=["fuse"], bottlenecks=["bn"]))
    h = _hyp(["comp"], ["overlap"])
    chosen, _ = r.retrieve_for_hypothesis(_state(["bn"]), h, cases, k=3)
    actions = [c.hypothesis.operations[0].action for c in chosen]
    assert "diff" in [c.case_id for c in chosen] or "fuse" in actions, "MMR should sample diverse mechanisms"


def test_domain_mismatch_downweights_a_case():
    r = CaseRetriever()
    local = _case("local", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"])
    foreign = _case("foreign", components=["all_reduce"], actions=["overlap"], bottlenecks=["all_reduce"],
                    domain_mismatch=True, model={"arch": "other"})
    h = _hyp(["all_reduce"], ["overlap"])
    chosen, support = r.retrieve_for_hypothesis(_state(["all_reduce"]), h, [local, foreign], k=2)
    # The local, matched case is strictly closer than the downweighted foreign one.
    assert chosen[0].case_id == "local"


def test_coverage_drops_for_unseen_dimensions():
    r = CaseRetriever()
    cases = [_case("c1", components=["kv_cache"], actions=["reorder"], bottlenecks=["kv_cache"],
                   hardware={"acc": "gpu"})]
    h = _hyp(["kv_cache"], ["reorder"])
    # Query asks for a hardware no case has seen -> coverage must fall.
    _, support = r.retrieve_for_hypothesis(
        _state(["kv_cache"], hardware={"acc": "tpu"}), h, cases, k=1
    )
    assert "hardware" in support.unsupported_dimensions
    assert support.coverage < 0.8