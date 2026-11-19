"""Bottleneck hold / migrate / emerge classification, and the one canonical
status enum (no aliases, failed terminals have no post-state).
"""

from __future__ import annotations

import pytest

from bayes.infra_engine import compare_runtime_states
from bayes.infra_types import (
    Bottleneck,
    ExpectedTransition,
    InfraHypothesis,
    InfraOperation,
    MetricEstimate,
    RuntimeState,
)
from simpleevolve import types


def _state(state_id, components, speedup=1.0):
    return RuntimeState(
        state_id=state_id,
        commit_hash="c" * 40,
        objectives={"speedup": MetricEstimate(value=speedup, n=1)},
        bottlenecks=[
            Bottleneck(node_id=n, component=n, resource="gpu", critical_share=0.5)
            for n in components
        ],
    )


def _hyp(target="all_reduce"):
    return InfraHypothesis(
        schema_version=2, summary="h", target_bottleneck=target, preconditions={},
        operations=[InfraOperation(layer="communication", component=target, symbol=None,
                                   action="overlap", params={})],
        mechanism="m",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=[target], expected_new_bottlenecks=["softmax"]
        ),
    )


def test_bottleneck_migration_classification():
    before = _state("s0", ["all_reduce", "softmax"])
    after = _state("s1", ["softmax", "kv_cache"], speedup=1.25)
    t = compare_runtime_states(before, after, _hyp(), transition_id="t")
    assert t.relieved == ["all_reduce"]
    assert t.emerged == ["kv_cache"]
    assert t.bottleneck_moved is True


def test_bottleneck_hold_when_unchanged():
    before = _state("s0", ["all_reduce"])
    after = _state("s1", ["all_reduce"], speedup=1.1)
    t = compare_runtime_states(before, after, _hyp(), transition_id="t")
    # The heading is the same component, so the bottleneck has not *moved*.
    assert t.bottleneck_moved is False
    assert t.emerged == []
    assert t.relieved == []
    assert t.objective_delta["speedup"] == pytest.approx(0.1)


def test_objective_delta_uses_shared_keys_only():
    before = _state("s0", ["all_reduce"])
    after = _state("s1", ["all_reduce"], speedup=1.5)
    t = compare_runtime_states(before, after, _hyp(), transition_id="t")
    assert t.objective_delta["speedup"] == 0.5
    assert t.child_state_ref == "s1"
    assert t.parent_state_ref == "s0"
    assert t.hypothesis_id == _hyp().hypothesis_id


# --- the canonical status enum ------------------------------------------------


def test_terminal_statuses_are_exactly_measured_plus_failed():
    assert types.MEASURED_STATUSES == frozenset({"improved", "baseline", "regressed"})
    assert types.FAILED_STATUSES == frozenset({"crashed", "timeout", "incorrect", "no_score"})
    # No overlap: a status is either comparable or it is not.
    assert types.MEASURED_STATUSES.isdisjoint(types.FAILED_STATUSES)


def test_status_enum_has_no_aliases():
    # The old vague/alias values must not exist in the canonical set.
    for bad in ("executed", "crash", "pending", "failed"):
        assert bad not in types.TERMINAL_STATUSES
        assert bad not in types.PROPOSAL_STATUSES


def test_proposal_statuses_are_premeasurement():
    assert types.PROPOSAL_STATUSES == frozenset(
        {"proposed", "screened_out", "implementation_failed"}
    )
    assert types.PROPOSAL_STATUSES.isdisjoint(types.TERMINAL_STATUSES)