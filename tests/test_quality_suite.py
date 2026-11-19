"""The tier-3 quality suite's pure logic.

No GPU and no engine: what is pinned here is the arithmetic the gate uses and
the invariants the frozen format relies on. The engine-driving half lives in
`_worker.py` and is exercised by a `--check` run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/vllm_spec/grader/src"))

from vllm_spec_grader import quality as Q  # noqa: E402


def test_accuracy_drop_on_the_stock_correct_subset_is_the_fraction_lost():
    """acc_ref is 1.0 by construction there, so a relative budget reads as
    'at most this fraction of the questions stock gets right'."""
    ref = [True] * 100
    cand = [True] * 97 + [False] * 3
    assert Q.accuracy_drop(ref, cand, "relative") == pytest.approx(0.03)
    assert Q.accuracy_drop(ref, cand, "points") == pytest.approx(0.03)


def test_the_two_modes_differ_once_the_base_is_not_one():
    ref = [True] * 50 + [False] * 50          # acc_ref = 0.5
    cand = [True] * 45 + [False] * 55         # acc_cand = 0.45
    assert Q.accuracy_drop(ref, cand, "points") == pytest.approx(0.05)
    assert Q.accuracy_drop(ref, cand, "relative") == pytest.approx(0.10)


def test_a_better_candidate_is_a_negative_drop_not_a_violation():
    ref = [True] * 9 + [False]
    cand = [True] * 10
    assert Q.accuracy_drop(ref, cand) < 0


def test_a_zero_base_does_not_divide_by_zero():
    """AIME was dropped for exactly this: nothing correct to lose. The honest
    answer is 'no drop', not a crash."""
    assert Q.accuracy_drop([False] * 10, [False] * 10) == 0.0
    assert Q.accuracy_drop([], []) == 0.0


def test_flips_are_reported_in_both_directions_and_never_netted():
    """A candidate that flips 40 each way is not the same object as one that
    flips none, and a net-only number hides exactly that."""
    ref = [True, True, False, False]
    cand = [False, True, True, False]
    assert Q.flip_counts(ref, cand) == {"b_ref_right_cand_wrong": 1,
                                        "c_ref_wrong_cand_right": 1}
    assert Q.accuracy_drop(ref, cand, "points") == pytest.approx(0.0)


def test_every_declarable_metric_name_resolves():
    """`DistanceSpec.name` is resolved by this registry, so a name the task
    can write and the grader cannot find is a run that dies at grade time."""
    for name in ("accuracy_drop", "accuracy_drop_secondary"):
        assert callable(Q.METRICS[name])


def test_the_split_is_stable_when_the_suite_grows():
    """Hashed, not shuffled: adding a question must not move the questions
    already placed, or two builds of the suite are incomparable."""
    first = [f"q-{i}" for i in range(200)]
    gate_a, hold_a = Q.split_ids(first, 0.2, seed=7)
    gate_b, hold_b = Q.split_ids(first + ["q-extra"], 0.2, seed=7)
    assert set(gate_a) <= set(gate_b)
    assert set(hold_a) <= set(hold_b)
    # and it is a partition, with roughly the requested share held out
    assert set(gate_a) | set(hold_a) == set(first)
    assert not set(gate_a) & set(hold_a)
    assert 0.1 < len(hold_a) / len(first) < 0.3


def test_the_split_moves_with_the_seed():
    ids = [f"q-{i}" for i in range(500)]
    assert Q.split_ids(ids, 0.2, seed=1)[1] != Q.split_ids(ids, 0.2, seed=2)[1]


def test_number_extraction_prefers_the_marked_answer():
    """The few-shot exemplars teach `#### N`, so a model that learned the
    format marks its own answer; the last bare number is the fallback."""
    assert Q.extract_number("blah 7 then 12\n#### 42") == "42"
    assert Q.extract_number("so the total is 1,234 dollars.") == "1234"
    assert Q.extract_number("no digits here") is None
    assert Q.numbers_equal("42", "42.0") is True
    assert Q.numbers_equal(None, "42") is False


def test_letter_grading_ignores_absent_letters():
    assert Q.grade_letter({"A": -1.0, "C": -0.5}, gold=2) == (2, True)
    assert Q.grade_letter({}, gold=0) == (-1, False)


def test_loglik_reports_raw_and_length_normalised_separately():
    conts = ["short", "a much longer answer string"]
    scores = {0: (-5.0, 2), 1: (-6.0, 6)}       # raw prefers 0, normalised 1
    raw, raw_ok, norm, norm_ok = Q.grade_loglik(scores, gold=1, conts=conts)
    assert (raw, raw_ok) == (0, False)
    assert (norm, norm_ok) == (1, True)


def test_every_benchmark_declares_a_kind_the_worker_implements():
    implemented = {"mc_letter", "mc_loglik", "gen_num"}
    for name, spec in Q.BENCHMARKS.items():
        assert spec["kind"] in implemented, name
        assert spec["source"] in Q.DATASETS, name
        if spec["kind"] == "gen_num":
            assert spec["max_tokens"] and spec["stops"], name


def test_every_pinned_dataset_has_a_content_hash():
    """The commit alone is not enough: a repo can move a tag and an LFS
    object can be re-uploaded. The hash is what makes 'the same questions' a
    checkable claim."""
    for key, d in Q.DATASETS.items():
        assert len(d["sha"]) == 40, key
        assert len(d["sha256"]) == 64, key


# --- the refusal message has to match the tier -----------------------------

def _feedback(rank: int) -> str:
    from vllm_spec_grader.grader import Grader
    g = Grader()
    g.args = {"tier_rank": rank, "equivalence_tier": "x"}
    return g._incorrect("WHY")["feedback"]


def test_a_tier_three_refusal_does_not_demand_token_equality():
    """The refusal text is read by the next generation.

    It used to be the tier-1/2 wording at every tier, so a candidate refused
    for leaving its QUALITY budget was then told that token ids must match
    the reference -- the opposite of the sentence above it, and the opposite
    of what the tier grants. An agent that believes it must stay token-exact
    will not spend the budget tier 3 exists to give it.
    """
    t3 = _feedback(3)
    assert "quality budget" in t3
    assert "token equality is NOT the gate" in t3
    assert "Lossless is a hard gate" not in t3
    # the two things that still refuse outright, whatever the budget says
    assert "reproducible run to run" in t3
    assert "off-spec" in t3


def test_the_exact_tiers_keep_their_refusal_text_unchanged():
    """Tier 1 and tier 2 runs are on record; their feedback is part of what
    produced them and must not move."""
    expected = (
        "wrong output: WHY. Lossless is a hard gate on the OUTPUT: greedy token ids must "
        "match the reference on every request. Reordering a reduction or changing the backend is "
        "allowed and is not what failed here — either a perturbation flipped a near-tied argmax, or "
        "the kernel is not reproducible run to run (fp32 is required; TF32 and reduced precision "
        "enough to flip an argmax)."
    )
    assert _feedback(1) == expected
    assert _feedback(2) == expected
