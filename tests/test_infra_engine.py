"""The infra engine loop with fake hypothesis/judge/execute callbacks.

What this pins: a non-comparable baseline refuses to start; exactly ``top_k``
candidates are *really* executed per generation (the fixed budget); every
generated hypothesis is saved (executed ones comparable, the rest ``screened_out``
with a gate reason); and each selected comparable result becomes a TransitionCase.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from bayes.calibration import load_batch
from bayes.engine import ExecutionResult
from bayes.infra_engine import (
    BaselineMeasurementError,
    InfraEvolutionEngine,
    TransitionArchive,
)
from bayes.infra_types import (
    Bottleneck,
    ExpectedTransition,
    FalsificationTest,
    ICLJudgment,
    InfraHypothesis,
    InfraOperation,
    MetricEstimate,
    RuntimeState,
)
from bayes.plans import PlanStore
from bayes.runtime_state import save_state
from bayes.trace_graph import build_graph, events_from_raw, save_graph
from simpleevolve.store import Paths
from simpleevolve.types import SCREENED_OUT


def _graph():
    rows = [
        {"trace_id": "t", "span_id": "run", "parent_id": None, "process_id": "p",
         "thread_id": "m", "component": "run", "layer": "run", "start_ns": 0,
         "end_ns": 1000, "clock_domain": "cpu", "dependency_ids": []},
        {"trace_id": "t", "span_id": "compute", "parent_id": "run", "process_id": "p",
         "thread_id": "m", "component": "compute", "layer": "compute", "start_ns": 0,
         "end_ns": 900, "clock_domain": "cpu", "dependency_ids": []},
    ]
    return build_graph(events_from_raw(rows))


def _state(state_id="base", speedup=1.0):
    return RuntimeState(
        state_id=state_id,
        commit_hash="c" * 40,
        objectives={"speedup": MetricEstimate(value=speedup, n=1)},
        bottlenecks=[Bottleneck(node_id="compute", component="compute",
                                resource="cpu", critical_share=0.9)],
        graph_ref="g0",
    )


def _hyp(i):
    return InfraHypothesis(
        schema_version=2,
        summary=f"h{i}",
        target_bottleneck="compute",
        preconditions={},
        operations=[InfraOperation(layer="kernel", component="compute", symbol=f"f{i}",
                                   action=f"accelerate_{i}", params={})],
        mechanism="m",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=["compute"], expected_new_bottlenecks=["softmax"]
        ),
        invariants=["numerics unchanged"],
        falsification_tests=[FalsificationTest(metric="speedup", condition="decode")],
    )


@pytest.fixture
def rig(tmp_path):
    paths = Paths(tmp_path)
    for d in (paths.traces, paths.runtime_states, paths.judgments, paths.shared):
        d.mkdir(parents=True, exist_ok=True)
    save_graph(paths.traces / "g0.json", _graph())
    save_state(paths.runtime_states / "base.json", _state())

    state_box = {"calls": 0}

    def implement_batch(plans):
        return [(plan, f"c{i:040d}") for i, plan in enumerate(plans)]

    def observe(plan, commit):
        state_box["calls"] += 1
        post = _state(state_id=f"post-{state_box['calls']}",
                      speedup=1.2 + 0.01 * state_box["calls"])
        save_state(paths.runtime_states / f"{post.state_id}.json", post)
        return ExecutionResult(
            commit_hash=commit,
            score=post.objectives["speedup"].value,
            status="improved",
            metadata={"objectives": {"speedup": post.objectives["speedup"].value}},
            runtime_state_ref=post.state_id,
            trace_ref="g0",
            correctness_passed=True,
            require_runtime_metadata=True,
        )

    def generate(state, cases, n):
        return [_hyp(i) for i in range(n)]

    def judge(state, hyps, cases):
        out = []
        for i, h in enumerate(hyps):
            out.append(ICLJudgment(
                expected_delta={"speedup": 0.1 + 0.01 * (len(hyps) - i)},
                elicited_intervals={}, migration_scores={"softmax": 0.5},
                regression_risk_score=0.1, aleatoric_noise=0.0, prompt_sensitivity=0.0,
                novelty_penalty=0.5, evidence_coverage=0.5,
                pairwise_score=(len(hyps) - i) / len(hyps), order_consistency=1.0,
                calibration_status="uncalibrated", abstain=False,
            ))
        return out

    archive = TransitionArchive(paths.transitions)
    engine = InfraEvolutionEngine(
        store=PlanStore(paths.shared / "plans"),
        paths=paths,
        archive=archive,
        generate_hypotheses=generate,
        judge_hypotheses=judge,
        implement_batch=implement_batch,
        observe=observe,
        num_parents=1,
        n_children=10,
        top_k=3,
    )
    return engine, archive, state_box, paths


def test_non_comparable_baseline_refuses_to_start(rig):
    engine, _, state_box, _ = rig

    def observe(plan, commit):
        state_box["calls"] += 1
        return ExecutionResult(commit_hash=commit, score=None, status="crashed",
                               require_runtime_metadata=True)

    engine.observe = observe
    with pytest.raises(BaselineMeasurementError):
        engine.build_baseline("baseline")


def test_fixed_budget_and_full_save(rig):
    engine, archive, state_box, paths = rig
    engine.run(generations=2, seed_text="baseline")
    # 1 baseline + 2 generations * top_k(3) = 7 real executions, no more.
    assert state_box["calls"] == 7

    plans = engine.store.all()
    # Every generation's 10 hypotheses are saved: 3 executed + 7 screened_out.
    screened = [p for p in plans if p.status == SCREENED_OUT]
    assert len(screened) == (10 - 3) * 2
    assert all("gate_reason" in p.metadata for p in screened)

    # Every selected comparable result is a TransitionCase with a transition.
    comparable = archive.comparable()
    assert len(comparable) == 6
    assert all(c.transition is not None for c in comparable)


def test_gate_reason_is_recorded(rig):
    engine, archive, state_box, _ = rig
    engine.run(generations=1, seed_text="baseline")
    screened = [p for p in engine.store.all() if p.status == SCREENED_OUT]
    assert screened, "there must be screened-out candidates"
    # The reason strings come from the gate after the fact, not a generic dump.
    assert any(p.metadata["gate_reason"] for p in screened)
    # Screened-out candidates were never executed: they have no commit.
    assert all(p.commit_hash == "" for p in screened)

def test_a_measured_plan_keeps_the_link_to_what_it_was_measured_against(rig):
    """The grader's metadata replaces the plan's, so the search's own keys are
    lost unless carried across.

    ``parent_commit`` is the only link from a measured candidate back to its
    parent, and ``speccomp.driver`` uses exactly that link to ask whether the
    attribution named the right cause. When the overwrite dropped it, the
    lookup matched only *screened-out* plans -- which are never executed and
    carry no measurement -- so intervention validation silently reported
    nothing for a whole run while every component test still passed. The
    component was tested; the wiring was not. This is the wiring.

    The rig's own fakes use a single fixed commit for every state, so this
    test supplies an ``observe`` that threads the measured commit into the
    post-state the way the real executor does -- otherwise the lookup could
    not resolve here even when the code is correct.
    """
    engine, _, _, paths = rig
    calls = {"n": 0}

    def observe(plan, commit):
        calls["n"] += 1
        post = _state(state_id=f"post-{calls['n']}", speedup=1.2 + 0.01 * calls["n"])
        post.commit_hash = commit            # what the real executor records
        save_state(paths.runtime_states / f"{post.state_id}.json", post)
        return ExecutionResult(
            commit_hash=commit,
            score=post.objectives["speedup"].value,
            status="improved",
            # exactly the shape a real grader returns: no lineage key of its own
            metadata={"objectives": {"speedup": post.objectives["speedup"].value}},
            runtime_state_ref=post.state_id,
            trace_ref="g0",
            correctness_passed=True,
            require_runtime_metadata=True,
        )

    engine.observe = observe
    engine.run(generations=2, seed_text="baseline")
    plans = engine.store.all()

    executed = [p for p in plans if p.commit_hash and p.status != SCREENED_OUT
                and p.generation >= 0]
    assert executed, "the rig must execute something for this test to mean anything"

    missing = [p.id for p in executed if not (p.metadata or {}).get("parent_commit")]
    assert not missing, f"measured plans lost their parent link: {missing}"

    # And the link resolves the way speccomp.driver resolves it.
    by_commit = {p.commit_hash: p for p in plans if p.commit_hash}
    paired = [p for p in executed if by_commit.get(p.metadata["parent_commit"])]
    assert paired, "no measured plan could be paired with its measured parent"

    # The grader's own keys still arrive intact.
    assert all("objectives" in (p.metadata or {}) for p in executed)


# --- prequential calibration is wired, not merely recorded -------------------
#
# All three of these pin a connection rather than a component. The calibrator
# itself was always correct and always tested (test_prequential_calibration);
# what was missing was that anything downstream read it, that it was measured
# in the units the judge predicts in, and that it survived a restart. Each of
# those failed silently -- a cold calibrator and a well-fed one produce the
# same shape of run, just a worse one.


def test_calibration_is_recorded_as_a_delta_not_an_absolute_score(rig):
    """The judge predicts ``expected_delta``, so that is what it is scored on.

    Recording y as the absolute speedup against mu as a predicted delta put a
    constant of about 1.0 into every residual, which made the bias a
    measurement of the unit mismatch rather than of the judge's optimism.
    """
    engine, _, _, _ = rig
    engine.run(generations=1, seed_text="baseline")

    assert engine.calibration.records, "nothing was recorded at all"
    for _ts, y, mu, _group in engine.calibration.records:
        # The rig's children score 1.2x-ish against a 1.0x parent and the judge
        # predicts ~0.1, so a delta lands near 0.2 and an absolute near 1.2.
        assert abs(y) < 0.5, f"y={y} looks like an absolute score, not a delta"
        assert abs(y - mu) < 0.5, f"residual {y - mu} carries a unit offset"

    # And the plan carries the three numbers the record was built from.
    measured = [p for p in engine.store.all()
                if p.true_score is not None and p.generation >= 0]
    assert measured
    for plan in measured:
        meta = plan.metadata
        assert {"measured_at", "predicted_delta", "parent_score"} <= set(meta)
        # The parent is stored as an ABSOLUTE score (the rig measures ~1.2x)
        # while the recorded y above is a delta. Pinning both sides is what
        # makes the unit distinction a test rather than a comment.
        assert meta["parent_score"] > 0.5
        assert plan.true_score - meta["parent_score"] == pytest.approx(
            engine._delta(plan.true_score, meta["parent_score"]))


def test_calibration_survives_a_restart(rig):
    """A resume used to start cold however long the run had been going.

    The calibrator lived in memory, so a restart dropped every residual and
    the first candidates of the new process were ranked by an uncorrected
    judge -- indistinguishable, from the outside, from a run that never had a
    track record at all.
    """
    engine, archive, _, paths = rig
    engine.run(generations=2, seed_text="baseline")
    before = list(engine.calibration.records)
    assert before, "the first process recorded nothing, so there is nothing to resume"

    # A second engine over the SAME store: what a resumed driver constructs.
    resumed = InfraEvolutionEngine(
        store=PlanStore(paths.shared / "plans"), paths=paths, archive=archive,
        generate_hypotheses=lambda *a: [], judge_hypotheses=lambda *a: [],
        implement_batch=lambda plans: [], observe=lambda plan, commit: None,
    )
    assert resumed.calibration.records == sorted(before), \
        "the resumed engine did not recover the first process's history"


def test_the_bias_actually_moves_the_ranking(rig):
    """The correction is applied to the value candidates are ranked by.

    It was computed every generation and written into the frozen batch, and
    nothing read it back: the search optimised the judge's raw number while
    the system privately knew how far off that number ran.
    """
    engine, _, _, _ = rig
    judgment = ICLJudgment(
        expected_delta={"speedup": 0.10}, elicited_intervals={}, migration_scores={},
        regression_risk_score=0.0, aleatoric_noise=0.0, prompt_sensitivity=0.0,
        novelty_penalty=0.0, evidence_coverage=1.0, pairwise_score=None,
        order_consistency=1.0, calibration_status="uncalibrated", abstain=False,
    )
    ops = _hyp(0).operations
    uncorrected = engine._acquisition(judgment, {}, ops, "2026-01-01T00:00:00Z")

    # Five revealed results, each 0.20 short of what was predicted.
    for i in range(5):
        engine.calibration.record(f"2026-01-0{i + 1}T00:00:00Z", y=-0.10, mu=0.10)
    corrected = engine._acquisition(judgment, {}, ops, "2026-02-01T00:00:00Z")
    assert corrected == pytest.approx(uncorrected - 0.20), \
        "a judge measured 0.20 optimistic was still ranked on its raw estimate"

    # A pairwise win rate is not in delta units, so it must NOT be shifted.
    paired = replace(judgment, pairwise_score=0.8)
    assert (engine._acquisition(paired, {}, ops, "2026-02-01T00:00:00Z")
            == engine._acquisition(paired, {}, ops, "2026-01-01T00:00:00Z"))


# --- the control arm, and the weight the judge's opinion carries ------------


def test_control_slots_benchmark_something_the_judge_passed_over(rig):
    """Without this every measured candidate is one the judge chose.

    That sample is censored: it shows whether the order WITHIN its picks was
    right, never whether the judge separates good from bad -- a judge picking
    at random out of a uniformly mediocre pool looks exactly like one with
    taste. It is also what stops `trust` closing a loop on itself, being a
    weight estimated from the judge's own choices and then used to make them.
    """
    engine, _, _, _ = rig
    engine.control_slots = 1
    engine.run(generations=2, seed_text="baseline")

    executed = [p for p in engine.store.all()
                if p.generation >= 0 and p.status != SCREENED_OUT and p.commit_hash]
    arms = [(p.metadata or {}).get("selected_by") for p in executed]
    assert arms.count("control") == 2, "one control pick per generation"
    assert arms.count("judge") == 4, "the rest still go to the judge"

    # Every executed candidate knows where it sat in the judge's ranking, so
    # the two arms can be compared afterwards rather than guessed at.
    for p in executed:
        assert (p.metadata or {}).get("acquisition_rank") is not None
    # And a control pick really was passed over: it ranks below every slot
    # the judge was given.
    controls = [p for p in executed if p.metadata["selected_by"] == "control"]
    assert all(p.metadata["acquisition_rank"] >= engine.top_k - 1 for p in controls)


def test_control_draw_is_reproducible(rig):
    """A control arm that reshuffled on every restart would be a different
    experiment each time, and the comparison it exists for would not survive
    a resumed run."""
    def control_hypotheses(engine):
        # The hypothesis, not the plan id: a plan id carries its parent state,
        # and the parent legitimately differs between two runs of the rig.
        # What has to be stable is WHICH candidate the draw landed on.
        return sorted(p.id.rsplit("-", 1)[-1] for p in engine.store.all()
                      if (p.metadata or {}).get("selected_by") == "control")

    engine, _, _, _ = rig
    engine.control_slots = 1
    engine.run(generations=1, seed_text="baseline")
    first = control_hypotheses(engine)
    assert first, "no control pick to compare"

    engine.store = PlanStore(engine.paths.shared / "plans2")
    engine.baseline_state = None
    engine.run(generations=1, seed_text="baseline")
    assert control_hypotheses(engine) == first


def test_zero_control_slots_keeps_the_old_behaviour(rig):
    engine, _, state_box, _ = rig
    assert engine.control_slots == 0
    engine.run(generations=1, seed_text="baseline")
    executed = [p for p in engine.store.all()
                if p.generation >= 0 and p.status != SCREENED_OUT and p.commit_hash]
    assert len(executed) == 3
    assert all((p.metadata or {}).get("selected_by") == "judge" for p in executed)


def test_a_judge_that_orders_backwards_loses_its_vote(rig):
    """The judge's term carried a hardcoded weight of 1.0 -- the one input to
    the search that was never allowed to be wrong."""
    engine, _, _, _ = rig
    judgment = ICLJudgment(
        expected_delta={"speedup": 0.5}, elicited_intervals={}, migration_scores={},
        regression_risk_score=0.0, aleatoric_noise=0.0, prompt_sensitivity=0.0,
        novelty_penalty=0.0, evidence_coverage=1.0, pairwise_score=None,
        order_consistency=1.0, calibration_status="uncalibrated", abstain=False,
    )
    ops = _hyp(0).operations
    before = engine._acquisition(judgment, {}, ops, "2026-01-01T00:00:00Z")

    # Thirty revealed results in which a higher prediction meant a worse
    # outcome, every one of them before the query.
    for i in range(30):
        engine.calibration.record(f"2026-01-{i + 1:02d}T00:00:00Z", y=float(i), mu=-float(i))
    after = engine._acquisition(judgment, {}, ops, "2026-03-01T00:00:00Z")

    assert engine.calibration.trust("2026-03-01T00:00:00Z") == 0.0
    # The judge's 0.5 estimate no longer contributes; the other terms remain.
    assert after == pytest.approx(before - 0.5)


def test_judgments_are_on_disk_before_any_candidate_is_executed(rig):
    """"Frozen" has to mean written, not merely built.

    The batch holds what the judge predicted BEFORE the measurement existed,
    which is the only thing that makes the judge's skill auditable after the
    fact. `_freeze` always built it early enough, but the `save_batch` call
    sat after implement_batch and the whole serial benchmark loop, so a death
    anywhere in execution took the generation's predictions with it. That is
    not a hypothetical window: three runs of one task died mid-generation in
    a single afternoon, and `calibration` states the contract this broke --
    "immutable once written: crash recovery must reload".

    Asserting from inside implement_batch is the point: by the time the
    engine is executing, the file must already be there.
    """
    engine, _archive, _box, paths = rig
    seen = {}
    inner = engine.implement_batch

    def implement_batch(plans):
        seen["existed"] = (paths.judgments / "batch_gen0.json").exists()
        return inner(plans)

    engine.implement_batch = implement_batch
    engine.run(generations=1, seed_text="baseline")

    assert seen.get("existed") is True, (
        "the frozen judgments were not on disk when execution began")
    batch = load_batch(paths.judgments / "batch_gen0.json")
    assert batch.snapshots, "the batch was written but carries no prediction"


def test_every_candidate_is_on_disk_before_execution_with_its_gate_reason(rig):
    """The brood must survive a death during execution.

    This module promises "every candidate -- executed or not -- is saved with
    its screening status and gate reason, so the selector's quality is
    auditable, not invisible". The save sat after implement_batch and the
    serial benchmark loop, so a crash in execution erased the whole brood and
    left a generation whose selection could not be reviewed at all -- the one
    record that says why four of five plans were passed over.

    Checked from inside implement_batch, because "before execution" is the
    property, not "eventually".
    """
    engine, _archive, _box, paths = rig
    seen = {}
    inner = engine.implement_batch

    def implement_batch(plans):
        saved = list(engine.store.all())
        seen["n"] = len(saved)
        seen["screened"] = [p for p in saved if p.status == "screened_out"]
        return inner(plans)

    engine.implement_batch = implement_batch
    engine.run(generations=1, seed_text="baseline")

    # 10 children + the baseline plan, all durable before anything ran
    assert seen.get("n", 0) >= 10, f"only {seen.get('n')} plan(s) were on disk"
    assert seen["screened"], "no screening datum was recorded"
    for p in seen["screened"]:
        assert p.metadata.get("gate_reason"), f"{p.id} screened with no reason"


def test_judge_slots_go_to_the_top_of_the_ranking_not_a_draw(rig):
    """The one expensive benchmark goes to rank 0, always.

    This was a softmax draw over acquisition value, which silently decayed
    into a uniform lottery: the value is not a logit, it lives in [0, 1] and
    compresses as the pool matures, while the replay pool grows every
    generation and never drains. On the h3_video run, generation 14 drew from
    65 candidates spanning 0.054 in value -- a 1.06x weight ratio between best
    and worst -- and six of the last nine generations burned their only slot
    on a replay ranked 13th to 48th. Ranking the pool and then not using the
    ranking is the whole bug, so this pins the ordering, not a distribution.
    """
    engine, _, _, _ = rig
    engine.control_slots = 0
    engine.top_k = 2

    from bayes.plans import Plan
    from bayes.infra_engine import ScreeningDecision

    # Deliberately tiny spread: this is exactly the regime where the softmax
    # was indistinguishable from a coin.
    values = [0.0400, 0.0399, 0.0398, 0.0100, 0.0001, -0.0140]
    scored = []
    for i, v in enumerate(values):
        plan = Plan(text=f"p{i}", generation=0, status="proposed",
                    stored_id=f"plan-{i}")
        scored.append((v, plan,
                       ScreeningDecision(plan_id=plan.id, passed=True,
                                         gate_results={}, acquisition_value=v,
                                         reason="t"),
                       True))

    selected = engine._select(scored, generation=14)

    assert [p.id for p, _ in selected] == ["plan-0", "plan-1"]
    assert [p.metadata["acquisition_rank"] for p, _ in selected] == [0, 1]
    assert all(p.metadata["selected_by"] == "judge" for p, _ in selected)
    assert all(p.metadata["acquisition_pool"] == len(values) for p, _ in selected)

    # And it is a function of the ranking alone -- not of the generation, which
    # used to seed the draw.
    again = engine._select(scored, generation=99)
    assert [p.id for p, _ in again] == ["plan-0", "plan-1"]
