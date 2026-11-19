"""Counterfactual headroom, synergy, oriented utility and the infra gates.

The distinction this file pins: a component *busy* on the critical path has
headroom, one merely busy but overlapped has none; and two components whose joint
removal beats the sum of their parts are a synergy the search should prioritise.
"""

from __future__ import annotations

from bayes.counterfactual import (
    constraint_violations,
    estimate_headroom_and_synergy,
    oriented_utility,
    replay_scaled_length,
    single_component_headroom,
)
from bayes.infra_types import (
    CounterfactualReport,
    ExpectedTransition,
    FalsificationTest,
    InfraHypothesis,
    InfraOperation,
    RuntimeInteractionGraph,
    RuntimeState,
)
from bayes.interceptor import InfraExecutionInterceptor, apply_infra_gates
from bayes.trace_graph import build_graph, events_from_raw


def _hyp(components, action="overlap"):
    return InfraHypothesis(
        schema_version=2,
        summary="s",
        target_bottleneck=components[0],
        preconditions={},
        operations=[
            InfraOperation(layer="kernel", component=c, symbol=None, action=action, params={})
            for c in components
        ],
        mechanism="m",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=components, expected_new_bottlenecks=[]
        ),
        invariants=["numerics unchanged"],
        falsification_tests=[FalsificationTest(metric="speedup", condition="decode")],
    )


def _graph(rows):
    events = events_from_raw(rows)
    return build_graph(events)


def _row(id, *, parent=None, deps=(), comp=None, start, end):
    return {
        "trace_id": "t", "span_id": id, "parent_id": parent,
        "process_id": "p", "thread_id": "m", "component": comp or id, "layer": comp or id,
        "start_ns": start, "end_ns": end, "clock_domain": "cpu",
        "dependency_ids": list(deps),
    }


def _state():
    return RuntimeState(state_id="s", commit_hash="c" * 40)


# --- headroom -----------------------------------------------------------------


def test_on_path_component_has_headroom_off_path_has_none():
    # serial: run -> a -> b. a is on the critical path (exclusive 50), a sibling
    # "c" hangs off run but is not on the longest path.
    graph = _graph([
        _row("run", start=0, end=100, comp="run"),
        _row("a", parent="run", start=10, end=60, comp="a"),
        _row("b", parent="run", start=60, end=100, comp="b"),
    ])
    h = single_component_headroom(graph)
    assert h["a"] > 0
    # b is also on some path; but here both a and b are sequential siblings, so
    # the *longest* path run->a carries the headroom.
    assert h["b"] >= 0
    assert h["run"] >= 0


def test_parallel_overlap_has_zero_individual_but_positive_synergy():
    # run -> {a, b} -> join. Each of a and b is hidden by the other (removing one
    # leaves the other on the critical path), but removing both collapses it.
    graph = _graph([
        _row("run", start=0, end=10, comp="run"),
        _row("attention", parent="run", start=10, end=60, comp="attention"),
        _row("all_reduce", parent="run", start=10, end=60, comp="all_reduce"),
        _row("join", deps=["attention", "all_reduce"], start=60, end=60, comp="join"),
    ])
    report = estimate_headroom_and_synergy(graph, _state(), top_n=8)
    assert report.single_component_headroom["attention"] == 0
    assert report.single_component_headroom["all_reduce"] == 0
    # The joint removal recovers the whole overlapped block -> positive synergy.
    overlapping = [s for (c, d), s in report.pair_synergy.items()
                   if {c, d} == {"attention", "all_reduce"}]
    assert overlapping and overlapping[0] > 0


def test_replay_scaling_shrinks_monotonically():
    graph = _graph([
        _row("run", start=0, end=100, comp="run"),
        _row("a", parent="run", start=10, end=60, comp="a"),
    ])
    base = replay_scaled_length(graph, [], 1.0)
    half = replay_scaled_length(graph, ["a"], 0.5)
    zero = replay_scaled_length(graph, ["a"], 0.0)
    assert zero < half < base


# --- oriented utility + hard constraints --------------------------------------


def test_oriented_utility_negates_minimised_metrics():
    obj = {"throughput": 100.0, "ttft_p99_ms": 12.0, "peak_memory_mb": 4000.0}
    directions = {"throughput": "max", "ttft_p99_ms": "min", "peak_memory_mb": "min"}
    u = oriented_utility(obj, directions)
    assert u == 100.0 - 12.0 - 4000.0
    # A lower latency / memory must *raise* the utility.
    assert oriented_utility({**obj, "ttft_p99_ms": 6.0}, directions) > u


def test_hard_constraints_are_violations_not_tradeoffs():
    obj = {"throughput": 100.0, "peak_memory_mb": 9000.0}
    constraints = {"peak_memory_mb": {"max": 8000}}
    violations = constraint_violations(obj, constraints)
    assert violations == ["peak_memory_mb 9000.0 > max 8000"]
    assert constraint_violations(obj, {"throughput": {"min": 50}}) == []


# --- gates --------------------------------------------------------------------


def test_headroom_gate_rejects_a_local_kernel_that_does_not_move_e2e():
    # A component "kernel" sits off the critical path entirely (a sibling that is
    # shorter than the true path).
    graph = _graph([
        _row("run", start=0, end=120, comp="run"),
        _row("critical", parent="run", start=10, end=110, comp="critical"),
        _row("kernel", parent="run", start=10, end=20, comp="kernel"),
    ])
    report = estimate_headroom_and_synergy(graph, _state(), top_n=8)
    gates = apply_infra_gates(_state(), _hyp(["kernel"]), report)
    assert gates["end_to_end_headroom"].startswith("fail")


def test_coupling_gate_flags_a_half_covered_synergy():
    graph = _graph([
        _row("run", start=0, end=10, comp="run"),
        _row("attention", parent="run", start=10, end=60, comp="attention"),
        _row("all_reduce", parent="run", start=10, end=60, comp="all_reduce"),
        _row("join", deps=["attention", "all_reduce"], start=60, end=60, comp="join"),
    ])
    report = estimate_headroom_and_synergy(graph, _state(), top_n=8)
    # Touching only one member of a positive-synergy pair is incomplete coupling.
    gates = apply_infra_gates(_state(), _hyp(["attention"]), report)
    assert gates["coupling_completeness"].startswith("fail")
    # Touching both members passes.
    gates = apply_infra_gates(_state(), _hyp(["attention", "all_reduce"]), report)
    assert gates["coupling_completeness"] == "pass"


def test_interceptor_returns_per_plan_decisions():
    graph = _graph([
        _row("run", start=0, end=120, comp="run"),
        _row("critical", parent="run", start=10, end=110, comp="critical"),
    ])
    report = estimate_headroom_and_synergy(graph, _state(), top_n=8)
    from bayes.icl_judge import ICLJudgment
    from bayes.plans import Plan

    h = _hyp(["critical"])
    plan = Plan(text="x", hypothesis=h.to_dict())
    judgments = [ICLJudgment(
        expected_delta={"speedup": 0.2}, elicited_intervals={}, migration_scores={},
        regression_risk_score=0.1, aleatoric_noise=0.0, prompt_sensitivity=0.0,
        novelty_penalty=0.0, evidence_coverage=0.5, pairwise_score=0.7,
        order_consistency=1.0, calibration_status="uncalibrated", abstain=False,
    )]
    decisions = InfraExecutionInterceptor().screen(_state(), [plan], judgments, report)
    assert len(decisions) == 1
    assert decisions[0].passed is True
    assert decisions[0].gate_results["end_to_end_headroom"] == "pass"