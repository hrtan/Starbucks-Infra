"""The role that allocates the brood, and the guardrails around it.

The feature exists because selection is downstream of generation: the judge
picks among the directions that were proposed, so a brood that crowds onto
one axis cannot be repaired later. Measured on h3_video r6, `broaden` spent
five consecutive generations on attention and `simplify` eight on the same
"code-path generality tax" -- both against briefs that tell them to move
elsewhere.

Everything here is about the guardrails rather than the idea: this hands the
search's control surface to a model, so the failure modes that matter are the
ones where it answers badly and the run believes it.
"""

from __future__ import annotations

import pytest

from speccomp.broodplan import (
    BroodPlannerPolicy,
    history_block,
    parse_mix,
    plan_mix,
)
from speccomp.mutations import MutationPolicy, brood

DECLARED = MutationPolicy.from_declaration(
    {"deepen": 1, "broaden": 1, "repair": 1, "simplify": 1, "explore": 1})


# --- configuration: off unless asked for -------------------------------------


def test_it_is_off_until_a_task_declares_it():
    assert BroodPlannerPolicy.from_declaration(None).enabled is False
    assert BroodPlannerPolicy.from_declaration({}).enabled is False
    assert BroodPlannerPolicy.from_declaration({"enabled": False}).enabled is False
    assert BroodPlannerPolicy.from_declaration({"model": "opus"}).enabled is True


def test_a_misspelled_key_refuses_to_load():
    """Same rule as the audit block: a typo that silently reverts to a default
    is worse than a config that will not load."""
    with pytest.raises(ValueError, match="unknown spec.brood_planner key"):
        BroodPlannerPolicy.from_declaration({"modle": "opus"})


# --- parsing: an allocation that does not add up is not an allocation --------


def test_a_valid_reply_becomes_a_policy_the_brood_can_use():
    got = parse_mix('{"counts": {"explore": 3, "broaden": 2}, "why": "attention is spent"}', n=5)
    assert got is not None
    policy, why = got
    assert dict(policy.counts) == {"explore": 3, "broaden": 2}
    assert "attention" in why
    keys = [m.key for m in brood(5, policy)]
    assert keys.count("explore") == 3 and keys.count("broaden") == 2


@pytest.mark.parametrize("reply, why", [
    ("not json at all",                               "no JSON object"),
    ('{"counts": {}}',                                "empty counts"),
    ('{"counts": {"deepen": 2, "broaden": 2}}',       "sums to 4, not 5"),
    ('{"counts": {"deepen": 9}}',                     "sums to 9, not 5"),
    ('{"counts": {"sideways": 5}}',                   "unknown strategy"),
    ('{"counts": {"deepen": -1, "broaden": 6}}',      "negative count"),
    ('{"counts": {"deepen": "two", "broaden": 3}}',   "non-integer"),
    ('{"why": "no counts here"}',                     "missing counts"),
])
def test_a_bad_reply_is_refused_rather_than_repaired(reply, why):
    """Not silently rescaled to fit. A mix that does not add up is a planner
    that did not understand the budget, and guessing its intent would hide
    that from the ablation this feature has to face."""
    assert parse_mix(reply, n=5) is None, why


# --- when it must not run ----------------------------------------------------


def _llm(reply):
    def run(prompt, **kw):
        run.prompt = prompt
        return reply
    return run


def test_it_does_not_run_before_there_is_history():
    """Generation 0 has no directions to avoid repeating."""
    run = _llm('{"counts": {"explore": 5}}')
    assert plan_mix(BroodPlannerPolicy(enabled=True), run, n=5, top_k=1,
                    declared=DECLARED, plans=[], best=None, recent=[],
                    generation=0, cwd=".") is None
    assert not hasattr(run, "prompt"), "it should not have called the model at all"


def test_a_failing_call_costs_the_generation_nothing():
    def boom(prompt, **kw):
        raise RuntimeError("gateway 502")
    assert plan_mix(BroodPlannerPolicy(enabled=True), boom, n=5, top_k=1,
                    declared=DECLARED, plans=[], best=1.1, recent=[1.1],
                    generation=4, cwd=".") is None


def test_disabled_means_disabled():
    run = _llm('{"counts": {"explore": 5}}')
    assert plan_mix(BroodPlannerPolicy(enabled=False), run, n=5, top_k=1,
                    declared=DECLARED, plans=[], best=1.1, recent=[1.1],
                    generation=9, cwd=".") is None
    assert not hasattr(run, "prompt")


# --- what it is shown --------------------------------------------------------


def test_the_prompt_carries_directions_not_just_scores():
    """The collapse this feature targets is invisible in a column of numbers:
    five generations of `broaden` scoring 1.18-1.22 look fine until you see
    that all five went at attention."""
    plans = [{"generation": g, "true_score": 1.2,
              "hypothesis": {"strategy": "broaden", "target_bottleneck": "attention FLOPs"}}
             for g in range(5, 10)]
    run = _llm('{"counts": {"explore": 3, "repair": 2}, "why": "attention is crowded"}')
    got = plan_mix(BroodPlannerPolicy(enabled=True), run, n=5, top_k=1,
                   declared=DECLARED, plans=plans, best=1.22, recent=[1.2] * 5,
                   generation=10, cwd=".")
    assert got is not None
    assert run.prompt.count("attention FLOPs") == 5
    assert "broaden" in run.prompt


def test_history_block_skips_the_baseline_and_keeps_the_tail():
    plans = [{"generation": -1, "hypothesis": {"strategy": "x"}}] + [
        {"generation": g, "true_score": None,
         "hypothesis": {"strategy": "deepen", "target_bottleneck": f"term{g}"}}
        for g in range(40)]
    text = history_block(plans, limit=6)
    assert "gen-1" not in text          # the baseline is not a direction
    assert "term39" in text and "term34" in text   # the last 6: gen34..gen39
    assert "term33" not in text
    assert "not executed" in text


# --- concentrating the brood must not mean repeating one plan ----------------


def _hyp(component, action="fuse", layer="kernel", summary="s"):
    from bayes.infra_types import InfraHypothesis
    return InfraHypothesis.from_dict({
        "schema_version": 2, "summary": summary, "target_bottleneck": "t",
        "operations": [{"layer": layer, "component": component, "action": action}],
        "mechanism": "m",
        "expected_transition": {"relieved_bottlenecks": [], "expected_new_bottlenecks": []},
        "invariants": [], "falsification_tests": []})


def test_an_all_one_strategy_brood_is_told_the_slots_must_differ():
    """The old header said "must not all be the same kind of move" directly
    above "5x deepen" -- it contradicted the mix it was introducing, and
    asked for the one kind of diversity that allocation had just removed."""
    from speccomp.mutations import MutationPolicy, brood, render

    text = render(brood(5, MutationPolicy.from_declaration({"deepen": 5})))
    assert "must not all be the same kind of move" not in text
    assert "SAME strategy" in text and "5 DIFFERENT proposals" in text
    assert "deepen#1" in text and "deepen#5" in text


def test_a_mixed_brood_keeps_the_original_header_but_numbers_repeats():
    from speccomp.mutations import MutationPolicy, brood, render

    text = render(brood(5, MutationPolicy.from_declaration({"deepen": 3, "explore": 2})))
    assert "must not all be the same kind of move" in text   # it is a mix
    assert "deepen#3" in text and "explore#2" in text
    assert "deepen#4" not in text


def test_a_single_slot_strategy_gets_no_distinctness_nagging():
    from speccomp.mutations import MutationPolicy, brood, render

    text = render(brood(5, MutationPolicy.from_declaration(
        {"deepen": 1, "broaden": 1, "repair": 1, "simplify": 1, "explore": 1})))
    assert "MUST DIFFER" not in text


# --- the check behind the request -------------------------------------------


def test_structural_duplicates_are_detected_whatever_the_wording():
    """Two plans that differ only in prose are one plan. The judge cannot
    see this -- it ranks what it is given -- so it has to surface at
    generation time."""
    from speccomp.broodplan import collisions

    same = [_hyp("attn", summary="fuse the attention epilogue"),
            _hyp("attn", summary="merge attention's trailing elementwise work")]
    assert collisions(same) == [("kernel:attn:fuse", 2)]


def test_a_genuinely_distinct_brood_reports_nothing():
    from speccomp.broodplan import collisions

    assert collisions([_hyp("attn"), _hyp("mlp"), _hyp("vae"),
                       _hyp("attn", action="prune")]) == []


def test_the_check_survives_a_malformed_hypothesis():
    """It annotates a generation; it must not be able to end one."""
    from speccomp.broodplan import collisions

    class _Broken:
        operations = None
    assert collisions([_Broken(), _hyp("attn")]) == []


# --- what happens when the sentinel does fire --------------------------------


def _resolve(hyps, mode, retries, replies):
    """Run the policy with a scripted sequence of reissue results."""
    from speccomp.broodplan import DuplicatePolicy, resolve_duplicates
    calls, logs = [], []

    def regenerate(note):
        calls.append(note)
        return replies.pop(0) if replies else []

    out = resolve_duplicates(hyps, DuplicatePolicy(mode=mode, retries=retries),
                             regenerate=regenerate, log=logs.append)
    return out, calls, logs


def test_report_mode_changes_nothing():
    dup = [_hyp("attn"), _hyp("attn"), _hyp("mlp")]
    out, calls, logs = _resolve(dup, "report", 1, [])
    assert out == dup and calls == []
    assert "WARNING" in logs[0]


def test_regenerate_reissues_and_takes_the_distinct_brood():
    dup = [_hyp("attn"), _hyp("attn"), _hyp("mlp")]
    good = [_hyp("attn"), _hyp("vae"), _hyp("mlp")]
    out, calls, logs = _resolve(dup, "regenerate", 2, [good])
    assert out == good
    assert len(calls) == 1, "one reissue was enough; it must not ask again"
    assert any("distinct brood" in m for m in logs)


def test_the_reissue_tells_the_model_what_collided():
    """"Produce distinct plans" is what it was already asked. The signature
    is the only new information available."""
    dup = [_hyp("attn"), _hyp("attn"), _hyp("mlp")]
    _out, calls, _ = _resolve(dup, "regenerate", 1, [[_hyp("a"), _hyp("b"), _hyp("c")]])
    note = calls[0]
    assert "kernel:attn:fuse" in note
    assert "REJECTED FOR DUPLICATES" in note


def test_persistent_duplicates_fall_back_to_dropping():
    """C, then B: a model that has returned the same move three times is not
    going to be argued out of it, and the generation still owes a brood."""
    dup = [_hyp("attn"), _hyp("attn"), _hyp("mlp")]
    out, calls, logs = _resolve(dup, "regenerate", 2, [list(dup), list(dup)])
    assert len(calls) == 2, "it should spend exactly the declared retries"
    assert [h.operations[0].component for h in out] == ["attn", "mlp"]
    assert any("dropping them" in m for m in logs)


def test_a_failing_reissue_keeps_what_was_already_there():
    from speccomp.broodplan import DuplicatePolicy, resolve_duplicates
    dup = [_hyp("attn"), _hyp("attn")]
    logs = []

    def boom(note):
        raise RuntimeError("gateway 502")

    out = resolve_duplicates(dup, DuplicatePolicy("regenerate", 2),
                             regenerate=boom, log=logs.append)
    assert out == dup
    assert any("reissue failed" in m for m in logs)


def test_drop_mode_skips_the_reissue_entirely():
    dup = [_hyp("attn"), _hyp("attn"), _hyp("mlp")]
    out, calls, _ = _resolve(dup, "drop", 3, [])
    assert calls == [] and len(out) == 2


def test_a_distinct_brood_is_never_touched():
    ok = [_hyp("attn"), _hyp("mlp")]
    for mode in ("report", "regenerate", "drop"):
        out, calls, logs = _resolve(ok, mode, 2, [])
        assert out == ok and calls == [] and logs == []


def test_the_declaration_refuses_nonsense():
    import pytest as _pytest
    from speccomp.broodplan import DuplicatePolicy
    assert DuplicatePolicy.from_declaration(None).mode == "report"
    with _pytest.raises(ValueError, match="must be 'report'"):
        DuplicatePolicy.from_declaration({"mode": "delete"})
    with _pytest.raises(ValueError, match="not be negative"):
        DuplicatePolicy.from_declaration({"mode": "regenerate", "retries": -1})
    with _pytest.raises(ValueError, match="unknown spec.brood_duplicates"):
        DuplicatePolicy.from_declaration({"mode": "drop", "retires": 2})
