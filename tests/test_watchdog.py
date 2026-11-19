"""The watchdog must price a narrow win without outlawing specialisation.

Every run of this search has drifted toward freezing the computation into one
exact shape. The failure mode this module guards is subtle, because the
drifted candidate is not breaking any rule: specialising to the declared facts
is what the system is for. What was missing is that a win which evaporates one
request outside those facts looked, in every number the search could see,
exactly like a win that made the engine faster.

So these tests pin two things that pull against each other: the measurement is
sharp enough to separate those two cases, and switching it on changes nothing
for a task that has not asked for it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from speccomp.watchdog import Rigidity, WatchdogPolicy, from_metadata

REPORT_ONLY = WatchdogPolicy.from_declaration(None)
PRICED = WatchdogPolicy.from_declaration({"offspec_weight": 0.35, "max_rigidity": 0.8})
# What examples/vllm_spec actually ships: narrow is allowed and priced; the one
# hard refusal is being slower off-spec than not specialising at all.
SHIPPED = WatchdogPolicy.from_declaration({"offspec_weight": 0.25, "max_rigidity": 1.0})


def test_the_default_policy_cannot_change_a_score():
    """Adopting the watchdog must never silently rewrite a task's numbers."""
    cliff = Rigidity(1.670, 0.98)
    assert cliff.priced_score(1.670, REPORT_ONLY) == 1.670
    assert cliff.verdict(REPORT_ONLY) == (True, "")
    # even an explicit weight does nothing without a measurement
    assert Rigidity(1.670, None).priced_score(1.670, PRICED) == 1.670


def test_rigidity_separates_a_shape_lock_from_an_engine_improvement():
    # the fast path stops firing outside the facts: the whole win was shape
    assert Rigidity(1.670, 1.00).value == pytest.approx(1.0)
    # the win carries: this made the engine faster
    assert Rigidity(1.670, 1.52).value == pytest.approx(0.224, abs=0.01)
    # it carries entirely
    assert Rigidity(1.670, 1.670).value == pytest.approx(0.0)


def test_a_build_that_is_slower_off_spec_scores_above_one():
    """Worse than not specialising at all, for traffic it was not built for."""
    r = Rigidity(1.670, 0.88)
    assert r.value > 1.0
    assert "WARNING" in r.render() and "regression" in r.render()


def test_no_win_means_no_rigidity_rather_than_a_divided_by_noise_number():
    assert Rigidity(1.001, 0.99).value is None
    assert Rigidity(0.98, 0.97).value is None
    assert "nothing to attribute" in Rigidity(1.001, 0.99).render()


def test_pricing_costs_the_cliff_and_spares_the_improvement():
    cliff, carries = Rigidity(1.670, 0.98), Rigidity(1.670, 1.52)
    assert cliff.priced_score(1.670, PRICED) < carries.priced_score(1.670, PRICED)
    # the improvement keeps most of its score; the cliff does not
    assert carries.priced_score(1.670, PRICED) > 1.60
    assert cliff.priced_score(1.670, PRICED) < 1.45


def test_the_gate_only_bites_when_the_task_asked_for_one():
    cliff = Rigidity(1.670, 0.98)
    ok, _ = cliff.verdict(REPORT_ONLY)
    assert ok, "a task that declared no limit must never be gated"
    bad, why = cliff.verdict(PRICED)
    assert not bad and "exceeds the declared limit" in why and "1.670" in why
    assert Rigidity(1.670, 1.52).verdict(PRICED)[0]


def test_a_malformed_policy_is_refused_at_declaration_time():
    with pytest.raises(ValueError, match="between 0 and 1"):
        WatchdogPolicy.from_declaration({"offspec_weight": 1.5})


def test_reading_a_measurement_that_is_not_there_yields_nothing():
    assert from_metadata(None) is None
    assert from_metadata({"objectives": {}}) is None
    r = from_metadata({"objectives": {"speedup": 1.5}})
    assert r is not None and r.offspec_speedup is None and r.render() == ""


def test_reading_a_full_measurement():
    r = from_metadata({"objectives": {"speedup": 1.670, "offspec_speedup": 0.98},
                       "offspec_scenarios": {"off_eos": 0.95, "off_shape": 1.01}})
    assert r.scored_speedup == 1.670 and r.offspec_speedup == 0.98
    text = r.render()
    assert "off_eos 0.950x" in text and "rigidity 1.03" in text


def test_the_task_declaration_reaches_the_spec():
    from simpleevolve.config import load_config
    from speccomp.spec import SpecializationSpec

    spec = SpecializationSpec.from_config(load_config("examples/vllm_spec/task.yaml")[0])
    assert isinstance(spec.watchdog, WatchdogPolicy)
    # whatever the task declares, a score it does not price must be untouched
    if spec.watchdog.offspec_weight == 0:
        assert Rigidity(1.67, 0.9).priced_score(1.67, spec.watchdog) == 1.67


def test_the_gate_does_not_fire_on_its_own_measurement_noise():
    """The off-spec shapes are the smallest thing measured here, and across
    three smoke runs the UNMODIFIED baseline came back at 1.016, 1.000 and
    0.947. A gate held at a flat 1.0 would have charged an untouched engine
    with a regression. It must widen by what the run itself measured."""
    noisy = Rigidity(1.670, 0.96, offspec_mad=0.05)   # 5% scatter, 4% dip
    ok, why = noisy.verdict(SHIPPED)
    assert ok, f"a dip inside the measured scatter is not a finding: {why}"
    assert "WARNING" not in noisy.render()

    # the same dip, measured precisely, IS a finding
    sharp = Rigidity(1.670, 0.96, offspec_mad=0.002)
    assert not sharp.verdict(SHIPPED)[0]
    assert "WARNING" in sharp.render()


def test_a_large_shortfall_is_still_caught_however_noisy():
    assert not Rigidity(1.670, 0.70, offspec_mad=0.05).verdict(SHIPPED)[0]


def test_noise_is_read_from_the_measurement_not_assumed():
    r = from_metadata({"objectives": {"speedup": 1.5, "offspec_speedup": 0.97,
                                      "offspec_mad": 0.04}})
    assert r.offspec_mad == 0.04
    assert r.verdict(SHIPPED)[0], "0.97 +- 4% is not a regression"


def test_a_win_inside_the_noise_is_not_decomposed_at_all():
    """The unmodified baseline measured 1.025x with 3% off-spec scatter and was
    told that nearly the whole win was a property of the declared shape. There
    was no win; there was scatter."""
    r = Rigidity(1.025, 0.991, offspec_mad=0.032)
    assert r.value is None
    text = r.render()
    assert "nothing to attribute" in text
    assert "property of the declared shape" not in text
    assert r.verdict(SHIPPED)[0]


# --- the floor, and the wiring that makes any of this matter ---------------

FLOOR = WatchdogPolicy.from_declaration(
    {"offspec_weight": 0.25, "max_rigidity": 1.0, "min_offspec": 0.8})


def test_a_mean_over_scenarios_hides_a_cliff_and_the_floor_sees_it():
    """Real numbers from generation 5: one scenario at 0.627 averaged with
    another at 1.817 reads 1.084, which clears a rigidity gate comfortably."""
    r = Rigidity(1.4314, 1.0837,
                 {"off_shape": 1.116, "off_long": 0.627, "off_eos": 1.817},
                 offspec_mad=0.041)
    assert r.verdict(PRICED)[0], "the aggregate alone does not catch it"
    ok, why = r.verdict(FLOOR)
    assert not ok and "off_long" in why and "hides it" in why
    assert r.worst == 0.627
    assert "the worst of them is 0.627" in r.render()


def test_pricing_uses_the_worst_scenario_once_a_floor_is_declared():
    """Same weight on both sides, so the only difference is what it prices
    against. Pricing the mean lets a cliff be bought with a win elsewhere."""
    mean_only = WatchdogPolicy.from_declaration({"offspec_weight": 0.25})
    r = Rigidity(1.4314, 1.0837, {"off_long": 0.627, "off_eos": 1.817}, offspec_mad=0.041)
    assert r.priced_score(1.4314, mean_only) == pytest.approx(1.335, abs=0.01)
    assert r.priced_score(1.4314, FLOOR) == pytest.approx(1.165, abs=0.01)
    assert r.priced_score(1.4314, FLOOR) < r.priced_score(1.4314, mean_only)


def test_the_floor_respects_the_measured_scatter():
    """Aggregate 1.05 so only the floor is under test: an aggregate below 1
    is a regression the rigidity gate catches on its own."""
    noisy = Rigidity(1.4, 1.05, {"off_long": 0.78, "off_eos": 1.41}, offspec_mad=0.15)
    assert noisy.verdict(FLOOR)[0], "0.78 is inside the concession the floor allows"
    sharp = Rigidity(1.4, 1.05, {"off_long": 0.78, "off_eos": 1.41}, offspec_mad=0.005)
    assert not sharp.verdict(FLOOR)[0]


def test_a_noisy_measurement_cannot_buy_its_way_past_the_floor():
    """The slack was twice the measured scatter and nothing else, so the
    noisier a candidate's own measurement, the looser its gate -- the burden
    of proof ran backwards. Measured on this run: median off-spec MAD 3.3%
    turned a declared 0.80 floor into 0.734, and the worst candidate's 12.7%
    turned it into 0.545. Three real candidates at 0.715, 0.789 and 0.798
    passed a floor of 0.80."""
    real = Rigidity(1.4531, 1.1772, {"off_long": 0.7152}, offspec_mad=0.063)
    assert real.slack(FLOOR) == pytest.approx(0.05), "2*6.3% must be capped"
    ok, why = real.verdict(FLOOR)
    assert not ok, "0.715 is 8.5 points under the floor; 6.3% scatter is no excuse"
    assert "off_long" in why and "budget ran out" in why
    assert "not that the shortfall is proven" in why, (
        "refused-for-coarseness must not read as refused-for-guilt")

    # ... and the cap is what makes it a finding, so the text says so
    assert "wider than the 5%" in why

    # the cap never tightens the gate below what the floor itself declares
    assert Rigidity(1.4, 1.05, {"off_long": 0.81}, offspec_mad=0.0).verdict(FLOOR)[0]


def test_the_cap_only_binds_when_the_scatter_exceeds_it():
    """A precisely measured candidate must see exactly the old behaviour:
    the cap is a ceiling on the concession, not a new penalty."""
    precise = Rigidity(1.4, 1.05, {"off_long": 0.79}, offspec_mad=0.01)
    assert precise.slack(FLOOR) == pytest.approx(0.02)
    assert precise.verdict(FLOOR)[0], "0.79 +- 1% clears 0.80 - 0.02"
    assert precise._scatter_note(FLOOR) == "", "the cap is not binding here"


def test_the_cap_binds_the_rigidity_gate_too():
    """Deliberate, and the reason three fixtures in this file had to change:
    an off-spec aggregate of 0.90 is a 10% regression against stock, and the
    uncapped slack let a 15%-scatter measurement of it read as acceptable.
    Both gates ask "is this below a threshold", so both concede the same."""
    r = Rigidity(1.4, 0.90, {"off_long": 0.90}, offspec_mad=0.15)
    assert not r.verdict(FLOOR)[0], "a 10% off-spec regression is not excused by 15% scatter"
    assert "budget ran out" in r.verdict(FLOOR)[1]
    # measured precisely enough to be inside the gate, it still passes
    assert Rigidity(1.4, 0.99, {"off_long": 0.99}, offspec_mad=0.01).verdict(FLOOR)[0]


def test_the_cap_is_declared_by_the_task_not_hardcoded():
    loose = WatchdogPolicy.from_declaration(
        {"offspec_weight": 0.25, "min_offspec": 0.8, "max_slack": 0.30})
    r = Rigidity(1.4531, 1.1772, {"off_long": 0.7152}, offspec_mad=0.063)
    assert r.verdict(loose)[0], "a task may concede more noise if it says so"
    assert not r.verdict(FLOOR)[0]
    with pytest.raises(ValueError):
        WatchdogPolicy.from_declaration({"max_slack": -0.1})


def test_the_shipped_tasks_declare_the_cap():
    from simpleevolve.config import load_config
    from speccomp.spec import SpecializationSpec

    for task in ("examples/vllm_spec/task.yaml",):
        pol = SpecializationSpec.from_config(load_config(task)[0]).watchdog
        assert pol.max_slack == pytest.approx(0.05), task


def test_the_executor_actually_applies_the_policy(monkeypatch):
    """The gap this closes: `priced_score` and `verdict` were written, tested
    and declared in the task, and had zero callers -- so a task that asked for
    pricing got none. The wiring is the part worth a test."""
    from dataclasses import dataclass, field as dfield

    from bayes.engine import ExecutionResult
    from speccomp.executor import SpecExecutor

    @dataclass
    class FakeSpec:
        watchdog: object = None

    @dataclass
    class FakeCtx:
        spec: object = None

    @dataclass
    class FakeSpecCfg:
        # The no-op gate runs before the watchdog and would short-circuit it;
        # this test is about pricing, so the gate is off here.
        noop_gate: bool = False

    @dataclass
    class FakeConfig:
        spec: object = dfield(default_factory=FakeSpecCfg)

    measured = ExecutionResult(
        commit_hash="c", score=1.4314, status="improved", feedback="orig",
        metadata={"objectives": {"speedup": 1.4314, "offspec_speedup": 1.0837,
                                 "offspec_mad": 0.041},
                  "offspec_scenarios": {"off_long": 0.627, "off_eos": 1.817}})

    ex = SpecExecutor.__new__(SpecExecutor)          # no filesystem setup needed
    ex.context = FakeCtx(spec=FakeSpec(watchdog=FLOOR))
    ex.config = FakeConfig()
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: measured)

    out = ex.grade(None, "c")
    assert out.score <= 1.0, "a refused candidate must not register as an improvement"
    assert "REFUSED" in out.feedback and "off_long" in out.feedback
    assert out.metadata["watchdog"]["measured"] == 1.4314   # the measurement survives
    assert out.metadata["objectives"]["speedup"] == 1.4314
    assert out.metadata["objectives"]["priced_speedup"] == out.score

    # and with no policy declared the result passes through untouched
    ex.context = FakeCtx(spec=FakeSpec(watchdog=REPORT_ONLY))
    assert ex.grade(None, "c").score == 1.4314


def test_a_measurement_that_never_converged_still_says_so():
    """The hedge has to survive for the case it was written for: scatter so
    wide that even the full budget cannot pin the number down."""
    r = from_metadata({"objectives": {"speedup": 1.45, "offspec_speedup": 1.17,
                                      "offspec_mad": 0.127, "offspec_reps": 24,
                                      "offspec_precise": False},
                       "offspec_scenarios": {"off_long": 0.7152}})
    ok, why = r.verdict(FLOOR)
    assert not ok
    assert "after 24 paired repetitions" in why and "budget ran out" in why


def test_a_measurement_from_before_this_existed_is_not_called_imprecise():
    """Absent evidence is not evidence: plans recorded before the grader
    reported its repetition count must not start reading as coarse."""
    r = from_metadata({"objectives": {"speedup": 1.5, "offspec_speedup": 0.97,
                                      "offspec_mad": 0.04}})
    assert r.offspec_precise is True and r.offspec_reps == 0


def test_rescoring_cannot_restore_a_revoked_score(tmp_path):
    """Pricing re-derives from the raw measurement kept in metadata, so
    without this it hands a withdrawn score straight back. Found by doing
    exactly that: revoke, then rescore, and generation 9's winner was
    1.0000 -> 1.5042 again."""
    import subprocess
    import sys

    run = tmp_path / "run"
    (run / "shared" / "bayes_plans").mkdir(parents=True)
    (run / "config.yaml").write_text(
        Path("examples/vllm_spec/task.yaml").read_text(encoding="utf-8"),
        encoding="utf-8")
    (run / "shared" / "bayes_plans" / "p.json").write_text(json.dumps({
        "generation": 9, "true_score": 1.0, "commit_hash": "deadbeef",
        "metadata": {"revoked": {"was": 1.5042, "why": "wrong on a fresh draw"},
                     "watchdog": {"measured": 1.7078},
                     "objectives": {"speedup": 1.7078, "offspec_speedup": 1.35,
                                    "offspec_mad": 0.036},
                     "offspec_scenarios": {"off_long": 1.03, "off_shape": 1.20}},
    }), encoding="utf-8")

    subprocess.run([sys.executable, "rescore_run.py", str(run), "--apply"],
                   check=True, capture_output=True)
    after = json.loads((run / "shared" / "bayes_plans" / "p.json").read_text(encoding="utf-8"))
    assert after["true_score"] == 1.0, "a revoked plan must stay revoked"
