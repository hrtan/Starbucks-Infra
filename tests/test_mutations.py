"""The brood: what a generation attempts, and who it attempts it from.

Both failure modes these cover were observed in run-jitter, not imagined.
Eight children from one prompt against one parent meant eight attempts at
the same kind of move; and when that parent turned out to produce wrong
tokens, three generations -- twenty-four candidates -- inherited the defect
with no mechanism able to step back over it.
"""

from __future__ import annotations

import pytest

from simpleevolve.config import load_config
from speccomp.mutations import (
    FROM_ANCESTOR,
    MUTATIONS,
    MutationPolicy,
    brood,
    parent_rank,
    render,
)
from speccomp.spec import SpecializationSpec

MIX = MutationPolicy.from_declaration(
    {"deepen": 3, "broaden": 2, "repair": 1, "simplify": 1, "backtrack": 1})


def test_a_brood_is_not_eight_of_the_same_move():
    keys = [m.key for m in brood(8, MIX)]
    assert len(keys) == 8
    assert len(set(keys)) >= 4, "a declared mix must actually diversify the brood"
    assert keys.count("deepen") == 3 and keys.count("backtrack") == 1


def test_an_undeclared_policy_changes_nothing():
    """Adopting this must not silently rewrite how an existing task searches."""
    empty = MutationPolicy.from_declaration({})
    assert brood(8, empty) == []
    assert render([]) == ""


def test_disabled_is_honoured_even_when_counts_are_declared():
    off = MutationPolicy.from_declaration({"deepen": 4, "enabled": False})
    assert brood(8, off) == []


def test_an_unknown_strategy_is_rejected_not_ignored():
    """A typo must not quietly drop a third of the brood's intent."""
    with pytest.raises(ValueError, match="unknown mutation strategy"):
        MutationPolicy.from_declaration({"deeepen": 3})
    with pytest.raises(ValueError, match="must not be negative"):
        MutationPolicy.from_declaration({"deepen": -1})


def test_a_brood_larger_than_the_declared_mix_repeats_it_in_order():
    """Padding with whichever strategy is listed first would turn a shortfall
    into a vote for it."""
    keys = [m.key for m in brood(16, MIX)]
    assert len(keys) == 16
    assert keys.count("deepen") < 16, "padding must not collapse to one strategy"
    assert len(set(keys)) >= 4


def test_a_brood_smaller_than_the_mix_is_truncated_not_expanded():
    assert len(brood(3, MIX)) == 3


# --- the barren case: the one this run actually needed -------------------

def test_barrenness_stops_the_brood_extending_the_incumbent():
    """Three barren generations in a row, every candidate descended from one
    parent that could not pass the correctness gate. Deepening that parent is
    the single move guaranteed not to help."""
    keys = [m.key for m in brood(8, MIX, barren=1)]
    assert "deepen" not in keys, "a failing incumbent must not be extended"
    assert "backtrack" in keys and "repair" in keys


def test_backtracking_steps_further_back_the_longer_nothing_lands():
    g = brood(8, MIX, barren=0)
    assert parent_rank(g, 0, available=4) == 0, "normally the incumbent"
    assert parent_rank(brood(8, MIX, barren=1), 1, available=4) == 1
    assert parent_rank(brood(8, MIX, barren=3), 3, available=4) == 3


def test_backtracking_cannot_run_off_the_end_of_the_parent_list():
    assert parent_rank(brood(8, MIX, barren=9), 9, available=2) == 1
    assert parent_rank(brood(8, MIX, barren=9), 9, available=1) == 0


def test_a_brood_with_no_ancestor_strategy_never_leaves_the_incumbent():
    only_deepen = MutationPolicy.from_declaration({"deepen": 8})
    assert parent_rank(brood(8, only_deepen), 5, available=4) == 0


# --- what the agent is actually told -------------------------------------

def test_the_prompt_states_the_mix_and_asks_for_it_back():
    text = render(brood(8, MIX))
    assert "3x deepen" in text and "1x backtrack" in text
    assert "`strategy` field" in text, "the brood must be auditable after the fact"
    for key in ("deepen", "broaden", "repair", "simplify", "backtrack"):
        assert MUTATIONS[key].brief[:40] in text


def test_the_barren_prompt_says_why_the_mix_changed():
    text = render(brood(8, MIX, barren=2), barren=2)
    assert "NO measured candidate" in text and "incumbent" in text


def test_repair_forbids_reaching_the_target_by_removing_a_guard():
    """The exact move that cost this run three generations: a candidate
    removed the speculative path's prompt-length guards to make an off-spec
    leg faster, and was wrong on inputs the guard had covered."""
    assert "removing a guard" in MUTATIONS["repair"].brief
    assert "which guard you kept" in MUTATIONS["repair"].brief


def test_only_backtrack_leaves_the_incumbent():
    off = [k for k, m in MUTATIONS.items() if m.parent == FROM_ANCESTOR]
    assert off == ["backtrack"]


def test_the_shipped_tasks_declare_a_mix_that_includes_an_escape():
    for task in ("examples/vllm_spec/task.yaml",
                 "examples/vllm_spec/task_coverage.yaml"):
        pol = SpecializationSpec.from_config(load_config(task)[0]).mutations
        keys = {m.key for m in brood(8, pol)}
        assert pol.declared == 8, f"{task}: the mix should cover the whole brood"
        assert "backtrack" in keys, f"{task}: no way out of a bad lineage"
        assert "repair" in keys, f"{task}: nothing ever fixes the off-spec legs"


def test_a_declared_mix_is_a_restriction_not_a_weighting():
    """Strategies a task leaves out must never appear, including when barren.

    `BARREN_MIX` is the measured response to an exhausted incumbent and it
    names repair/backtrack/simplify. On a task whose declared mix is only
    deepen/broaden/explore those are forbidden, and a barren generation is
    not a licence to ignore that -- so the barren path intersects with the
    declaration first.
    """
    from speccomp.mutations import MutationPolicy, brood

    import collections

    policy = MutationPolicy.from_declaration(
        {"fixed": True, "deepen": 2, "broaden": 2, "explore": 1})
    want = {"deepen": 2, "broaden": 2, "explore": 1}
    for barren in (0, 1, 3, 5):
        got = collections.Counter(m.key for m in brood(5, policy, barren=barren))
        # Not just "no forbidden key": the PROPORTIONS survive too. An earlier
        # fix intersected BARREN_MIX with the declared keys, which left only
        # `broaden` and emitted 5x broaden -- forbidden types gone, declared
        # mix destroyed.
        assert dict(got) == want, (barren, dict(got))


def test_the_declared_counts_are_honoured_when_not_barren():
    from speccomp.mutations import MutationPolicy, brood
    import collections

    policy = MutationPolicy.from_declaration(
        {"fixed": True, "deepen": 2, "broaden": 2, "explore": 1})
    got = collections.Counter(m.key for m in brood(5, policy, barren=0))
    assert got == {"deepen": 2, "broaden": 2, "explore": 1}
