"""The structured InfraHypothesis contract and the HypothesisAgent.

Every candidate the agent proposes must answer, in machine-checkable form: the
target bottleneck, the cross-layer operations, the mechanism, the expected
bottleneck migration and a falsification test. These tests pin the schema
validator, the JSONL parser, the one-shot format repair, and the prose renderer.
"""

from __future__ import annotations

import json

import pytest

from bayes.adapters import (
    ClaudeHypothesisGenerator,
    hypothesis_to_text,
    parse_hypotheses,
    validate_hypothesis,
)
from bayes.infra_types import RuntimeState


def _good() -> dict:
    return {
        "schema_version": 2,
        "summary": "overlap the collective with attention compute",
        "target_bottleneck": "all_reduce",
        "preconditions": {"parallelism": "tp4"},
        "operations": [
            {
                "layer": "communication",
                "component": "all_reduce",
                "symbol": "all_reduce",
                "action": "overlap",
                "params": {"mode": "async"},
            },
            {
                "layer": "kernel",
                "component": "attention",
                "symbol": "attn_fwd",
                "action": "reorder",
                "params": {},
            },
        ],
        "mechanism": "hide the collective under compute",
        "expected_transition": {
            "relieved_bottlenecks": ["all_reduce"],
            "expected_new_bottlenecks": ["softmax"],
            "metric_ranges": {"speedup": [1.1, 1.4]},
        },
        "invariants": ["numerics unchanged"],
        "risks": ["bubble at low concurrency"],
        "falsification_tests": [
            {"metric": "speedup", "condition": "greedy decode reproduces reference",
             "minimum_effect": 1.05}
        ],
        "evidence_refs": ["case-1"],
    }


def test_validate_hypothesis_accepts_a_well_formed_object():
    h = validate_hypothesis(_good())
    assert h.target_bottleneck == "all_reduce"
    assert [op.layer for op in h.operations] == ["communication", "kernel"]
    assert h.expected_transition.metric_ranges["speedup"] == (1.1, 1.4)
    assert h.falsification_tests[0].minimum_effect == 1.05


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("summary"),
        lambda d: d.update({"operations": []}),
        lambda d: d["operations"][0].update({"layer": "quantum"}),
        lambda d: d.pop("expected_transition"),
    ],
)
def test_validate_hypothesis_rejects_malformed(mutate):
    d = _good()
    mutate(d)
    with pytest.raises(ValueError):
        validate_hypothesis(d)


def test_parse_hypotheses_separates_valid_from_errors():
    lines = "\n".join(
        [json.dumps(_good()), "{not json", json.dumps(_good()), ""]
    )
    valid, errors = parse_hypotheses(lines)
    assert len(valid) == 2
    assert len(errors) == 1
    assert "not JSON" in errors[0]


def test_generator_retries_once_on_schema_failure():
    good = json.dumps(_good())
    calls = []

    def fake(prompt, *, cwd, model, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return "{this is not json}"
        return good

    gen = ClaudeHypothesisGenerator(run_claude=fake)
    out = gen(RuntimeState(state_id="s", commit_hash="c" * 40), [], 1)
    assert len(out) == 1
    assert out[0].target_bottleneck == "all_reduce"
    assert len(calls) == 2  # first + one repair


def test_hypothesis_to_text_covers_the_required_answers():
    text = hypothesis_to_text(validate_hypothesis(_good()))
    assert "all_reduce" in text          # target bottleneck
    assert "communication.all_reduce" in text  # operations
    assert "softmax" in text             # expected migration
    assert "Falsify" in text             # falsification test