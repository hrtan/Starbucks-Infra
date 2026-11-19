"""The infra evolution loop: search *runtime-state transitions*, not high scores.

This is the engine the design document describes. It keeps SimpleEvolve's barrier
and git ownership intact, but replaces "embed -> RandomForest -> UCB" with:

    retrieve relevant TransitionCases
      -> generate structured InfraHypotheses
        -> ICL-judge them (pairwise + anchored intervals + uncertainty proxies)
          -> four infra gates (applicability / headroom / coupling / robustness)
            -> select under a fixed real-benchmark budget
              -> freeze the batch's judgments atomically, *then* execute

Every candidate — executed or not — is saved with its screening status and gate
reason, so the selector's quality is auditable, not invisible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .calibration import (
    FrozenBatch,
    FrozenSnapshot,
    PrequentialCalibration,
    save_batch,
    utcnow,
)
from .counterfactual import estimate_headroom_and_synergy
from .engine import ExecutionResult, is_comparable_measurement
from .infra_types import (
    overlay_report,
    ICLJudgment,
    InfraHypothesis,
    RuntimeState,
    ScreeningDecision,
    StateTransition,
    TransitionCase,
)
from .interceptor import InfraExecutionInterceptor, apply_infra_gates
from .plans import Plan, PlanStore
from .runtime_state import load_state, save_state
from .trace_graph import load_graph
from simpleevolve.store import Paths
from simpleevolve.types import (
    FAILED_STATUSES,
    MEASURED_STATUSES,
    SCREENED_OUT,
)


class BaselineMeasurementError(RuntimeError):
    """The baseline could not be measured comparably; there is nothing to evolve
    from, so the engine refuses to start rather than fabricate a starting state."""


@dataclass
class TransitionArchive:
    """Immutable TransitionCases on disk, one JSON per case.

    Successes and failures both land here: a crash is negative evidence, not a
    line to throw away. Held-out cases are kept out by the caller.
    """

    directory: Path

    def _path(self, case_id: str) -> Path:
        return self.directory / f"{case_id}.json"

    def add(self, case: TransitionCase) -> TransitionCase:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(case.case_id).write_text(json.dumps(case.to_dict(), indent=2), encoding="utf-8")
        return case

    def add_held_out(self, case: TransitionCase) -> TransitionCase:
        """Record a held-out evaluation *without* letting it inform search.

        A held-out result is used only for final reporting; it must never appear
        in ``all()`` (the retrieval feed for the ICL judge), or a held-out
        workload would leak into the case history and flatter the search.
        """
        case.provenance = {**(case.provenance or {}), "held_out": True}
        return self.add(case)

    def all(self) -> list[TransitionCase]:
        """Search-history cases only, for retrieval and the ICL judge."""
        if not self.directory.is_dir():
            return []
        out = []
        for p in self.directory.glob("*.json"):
            try:
                case = TransitionCase.from_dict(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, KeyError):
                continue
            if not (case.provenance or {}).get("held_out"):
                out.append(case)
        return out

    def held_out_cases(self) -> list[TransitionCase]:
        if not self.directory.is_dir():
            return []
        out = []
        for p in self.directory.glob("*.json"):
            try:
                case = TransitionCase.from_dict(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, KeyError):
                continue
            if (case.provenance or {}).get("held_out"):
                out.append(case)
        return out

    def comparable(self) -> list[TransitionCase]:
        seen = set()
        result = []
        for c in sorted(self.all(), key=lambda c: c.result_timestamp or ""):
            if c.status in MEASURED_STATUSES and c.case_id not in seen:
                seen.add(c.case_id)
                result.append(c)
        return result

    def best_deployable(self, key="speedup") -> TransitionCase | None:
        best, best_value = None, None
        for c in self.comparable():
            value = (c.outcome or {}).get(key)
            if value is None:
                continue
            if best_value is None or value > best_value:
                best, best_value = c, value
        return best


def compare_runtime_states(
    before: RuntimeState,
    after: RuntimeState,
    hypothesis: InfraHypothesis,
    *,
    transition_id: str,
) -> StateTransition:
    """Classify the bottleneck migration from one state to the next."""
    before_bn = {b.component for b in before.bottlenecks}
    after_bn = {b.component for b in after.bottlenecks}
    relieved = sorted(before_bn - after_bn)
    emerged = sorted(after_bn - before_bn)
    unchanged = sorted(before_bn & after_bn)
    before_top = before.bottlenecks[0].component if before.bottlenecks else None
    after_top = after.bottlenecks[0].component if after.bottlenecks else None
    objective_delta = {
        k: (after.objectives[k].value - before.objectives[k].value)
        for k in after.objectives.keys() & before.objectives.keys()
    }
    return StateTransition(
        transition_id=transition_id,
        parent_state_ref=before.state_id,
        child_state_ref=after.state_id,
        hypothesis_id=hypothesis.hypothesis_id,
        objective_delta=objective_delta,
        relieved=relieved,
        emerged=emerged,
        unchanged=unchanged,
        bottleneck_moved=(after_top is not None and after_top != before_top),
        measured_noise={},
    )


# Metadata keys the search owns. The grader never emits them, and a graded
# result must not be allowed to erase them.
#
# The last three are what lets prequential calibration survive a restart.
# The calibrator used to live in memory only, so every resume began cold: the
# bias fell back to zero and the first MIN_SAMPLES_FOR_BIAS candidates of the
# new process were ranked by an uncorrected judge. Writing the three numbers a
# record is made of onto the plan itself means the history is rebuilt from the
# same store the rest of the loop resumes from, rather than from a second file
# that could disagree with it.
PLAN_OWNED_METADATA = ("parent_commit", "baseline", "measured_at",
                       "predicted_delta", "parent_score", "strategy",
                       "selected_by", "acquisition_value", "acquisition_rank",
                       "acquisition_pool")

def promotable_plans(plans, margin: float, minimize: bool = False) -> list:
    """The measured plans whose whole lineage is a chain of readable gains.

    The baseline always qualifies. Any other plan qualifies only when the plan
    that produced its parent state qualifies and it beats that plan's score by
    ``margin`` (``spec.promotion_margin``). Holding the top score is not enough:
    a step inside the noise must not become the base everything after it is
    measured from, nor the number a run reports as its result. A plan whose
    parent cannot be found does not qualify. ``margin <= 0`` returns every
    measured plan, i.e. the plain argmax rule.
    """
    plans = [p for p in plans if p.result_ref and p.true_score is not None]
    if margin <= 0:
        return plans
    by_state: dict = {}
    for p in plans:
        have = by_state.get(p.result_ref)
        if have is None or (p.true_score < have.true_score if minimize
                            else p.true_score > have.true_score):
            by_state[p.result_ref] = p
    memo: dict = {}

    def ok(p, seen: frozenset = frozenset()) -> bool:
        key = p.stored_id or p.result_ref
        if key in memo:
            return memo[key]
        if (p.metadata or {}).get("baseline"):
            memo[key] = True
            return True
        parent = by_state.get(p.pre_state_ref or "")
        if parent is None or parent is p or key in seen or not parent.true_score:
            memo[key] = False
            return False
        gain = p.true_score / parent.true_score - 1.0
        readable = (-gain if minimize else gain) >= margin
        memo[key] = readable and ok(parent, seen | {key})
        return memo[key]

    return [p for p in plans if ok(p)]


# Objective keys that can serve as a state's score, best first.
# ``priced_speedup`` leads because a declared watchdog makes it the number the
# search optimises; scoring a priced child against an unpriced parent would
# read the pricing itself as a regression the candidate never caused.
SCORE_KEYS = ("priced_speedup", "speedup", "score")


def state_score(state: RuntimeState) -> float | None:
    """A state's score in the same currency as a child's ``ExecutionResult.score``."""
    for key in SCORE_KEYS:
        metric = (state.objectives or {}).get(key)
        if metric is not None:
            return float(metric.value)
    return None


class InfraEvolutionEngine:
    """Drive the infra loop for a fixed number of generations."""

    def __init__(
        self,
        *,
        store: PlanStore,
        paths: Paths,
        archive: TransitionArchive,
        generate_hypotheses,
        judge_hypotheses,
        implement_batch,
        observe,
        num_parents: int = 5,
        n_children: int = 15,
        top_k: int = 5,
        minimize: bool = False,
        gates=("applicability", "end_to_end_headroom", "coupling_completeness", "robustness"),
        # selection weights (section 7.8): value = pairwise + explore + lookahead
        # + diversity, minus risk; cost is treated as constant 1.0 in v1.
        beta: float = 0.5,
        lookahead: float = 0.3,
        eta: float = 0.2,
        rho: float = 1.0,
        # Weight on measured per-strategy unreliability. Same order as the
        # diversity term: a nudge toward the kinds of move the judge has been
        # worst about, not an override of what it recommends.
        zeta: float = 0.2,
        # Slots per generation given to a candidate the judge did NOT pick,
        # drawn at random from those that cleared the gates.
        #
        # Without it the judge can only ever be scored on candidates it chose,
        # and that is a censored sample: it can show whether the ordering
        # WITHIN its picks was right, never whether it separates good from
        # bad. It is also what keeps `trust` from closing a loop on itself --
        # a weight estimated only from the judge's own choices, used to
        # decide its own choices. One slot in five buys an unbiased arm of
        # the comparison and caps the damage a bad judge can do to a
        # generation. 0 keeps the historical behaviour exactly.
        control_slots: int = 0,
        load_graph_fn=load_graph,
        abstain_below_coverage: float = 0.25,
        cold_start_cases: int = 5,
        replay_history: bool = False,
        replay_decay: float = 0.7,
        # ``spec.promotion_margin``: a state may become a parent only through
        # a lineage of steps that each beat their own parent by this fraction.
        # 0 keeps the argmax over every measured state.
        promotion_margin: float = 0.0,
    ):
        self.store = store
        self.paths = paths
        self.archive = archive
        self.generate_hypotheses = generate_hypotheses
        self.judge_hypotheses = judge_hypotheses
        self.implement_batch = implement_batch
        self.observe = observe
        self.num_parents = num_parents
        self.n_children = n_children
        # Index into the ranked parent list; 0 is the incumbent.
        self.parent_rank = 0
        self.top_k = top_k
        self.minimize = minimize
        self.interceptor = InfraExecutionInterceptor(gates=gates)
        self.beta = beta
        self.lookahead = lookahead
        self.eta = eta
        self.rho = rho
        self.zeta = zeta
        self.control_slots = control_slots
        self.load_graph_fn = load_graph_fn
        self.abstain_below_coverage = abstain_below_coverage
        self.cold_start_cases = cold_start_cases
        self.replay_history = replay_history
        self.replay_decay = replay_decay
        self.promotion_margin = promotion_margin
        self.calibration = PrequentialCalibration()
        self.baseline_state: RuntimeState | None = None
        self._cases_revealed = 0
        self._restore_calibration()

    # --- calibration --------------------------------------------------------

    def _delta(self, score: float, parent_score: float) -> float:
        """The improvement a candidate actually made, oriented so higher is better.

        The judge predicts a *delta* (``expected_delta``), so a delta is what
        it has to be scored against. Recording the absolute speedup against a
        predicted delta -- which is what happened before -- put a constant of
        roughly 1.0 into every residual, so the bias measured the unit mismatch
        and not the judge's optimism.
        """
        return self._oriented(score) - self._oriented(parent_score)

    def _restore_calibration(self) -> int:
        """Rebuild the revealed (result, prediction) history from the store.

        Without this a resume starts cold however long the run has been going.
        Reconstructed from the three numbers each measured plan carries, so the
        rebuilt history is the one the previous process actually had rather
        than a re-derivation that could quietly differ from it.
        """
        records = []
        for plan in self.store.all():
            meta = plan.metadata or {}
            ts, mu, base = (meta.get("measured_at"), meta.get("predicted_delta"),
                            meta.get("parent_score"))
            if ts is None or mu is None or base is None or plan.true_score is None:
                continue
            records.append((str(ts), self._delta(plan.true_score, float(base)), float(mu),
                            str(meta.get("strategy") or "")))
        for ts, y, mu, group in sorted(records, key=lambda r: r[0]):
            self.calibration.record(ts, y, mu, group=group)
        return len(records)

    # --- baseline -----------------------------------------------------------

    def build_baseline(self, seed_text: str) -> RuntimeState:
        plan = Plan(text=seed_text, generation=-1, status="proposed", metadata={"baseline": True})
        _, commit = self.implement_batch([plan])[0]
        result = self.observe(plan, commit)
        if not is_comparable_measurement(result):
            raise BaselineMeasurementError(
                f"baseline not comparable (status={result.status or 'none'}, "
                f"score={result.score}, metadata={result.metadata})"
            )
        self.baseline_state = self._state_for(result)
        # Save the baseline plan + state so a crash can restart from it.
        plan.true_score = result.score
        plan.status = result.status
        plan.commit_hash = result.commit_hash
        plan.result_ref = result.runtime_state_ref
        plan.metadata = {**dict(result.metadata),
                         **{k: v for k, v in (plan.metadata or {}).items()
                            if k in PLAN_OWNED_METADATA}}
        self.store.save(plan)
        return self.baseline_state

    def _state_for(self, result: ExecutionResult) -> RuntimeState:
        path = self.paths.runtime_states / f"{result.runtime_state_ref}.json"
        return load_state(path)

    def _graph_for(self, state: RuntimeState) -> object:
        return self.load_graph_fn(self.paths.traces / f"{state.graph_ref}.json")

    def _counterfactuals(self, state: RuntimeState):
        return estimate_headroom_and_synergy(self._graph_for(state), state, top_n=8)

    # --- parents ------------------------------------------------------------

    def _select_parent_states(self) -> list[RuntimeState]:
        """Up to ``num_parents`` diverse current-best states."""
        if self.baseline_state is None:
            return []
        plans = [p for p in self.store.all() if p.result_ref and p.true_score is not None]
        if self.promotion_margin > 0:
            plans = self._promotable(plans)
        plans = sorted(plans, key=lambda p: p.true_score, reverse=not self.minimize)
        states: list[RuntimeState] = []
        for p in plans:
            try:
                st = load_state(self.paths.runtime_states / f"{p.result_ref}.json")
            except (OSError, json.JSONDecodeError, KeyError):
                continue
            if st.state_id not in {s.state_id for s in states}:
                states.append(st)
            if len(states) >= self.num_parents:
                break
        return states or [self.baseline_state]

    def _promotable(self, plans: list[Plan]) -> list[Plan]:
        return promotable_plans(plans, self.promotion_margin, self.minimize)

    # --- one iteration ------------------------------------------------------

    def _plan_for(self, state: RuntimeState, hypothesis: InfraHypothesis, generation: int) -> Plan:
        from .adapters import hypothesis_to_text

        stored_id = f"{state.state_id}-{hypothesis.hypothesis_id}"
        return Plan(
            text=hypothesis_to_text(hypothesis),
            generation=generation,
            parent_ids=[],
            stored_id=stored_id,
            hypothesis=hypothesis.to_dict(),
            pre_state_ref=state.state_id,
            # The executor starts its worktree from the *parent's* commit, so a
            # child is git-parented on the state it evolves from — not on the seed.
            metadata={"parent_commit": state.commit_hash},
            status="proposed",
        )

    def _acquisition(self, judgment: ICLJudgment, seen_signatures: dict[str, int], ops: list,
                     frozen_at: str, strategy: str = "") -> float:
        pairwise = judgment.pairwise_score
        if pairwise is None:
            # The judge's own delta, corrected by the bias its past predictions
            # have earned. Below MIN_SAMPLES_FOR_BIAS the correction is exactly
            # zero, so a cold run ranks precisely as it did before this existed.
            # `primary_delta`, not `.get("speedup")`: the judge names its own
            # metrics and only 45% of the judgments in one 8-generation run
            # used that literal key. Every other one was ranked on a constant
            # 0.0 -- the reward term dropped while `- rho * risk` stayed, so
            # the plans hurt worst were the high-risk/high-reward ones this
            # search exists to find.
            primary = judgment.primary_delta()
            primary = self.calibration.correct_center(frozen_at, primary)
        else:
            # A win rate in [0, 1], not a delta: the bias is in delta units, so
            # applying it here would be a category error rather than a fix.
            primary = pairwise
        # How much of the judge's opinion to believe, from how well its past
        # predictions ordered the results that came back. This weight used to
        # be a hardcoded 1.0 -- the one term in the formula that was never
        # allowed to be wrong, while every other input to the search is
        # measured and priced. At 0 the judge stops voting and the gates,
        # diversity and risk decide; a judge that earns its ordering back
        # gets its weight back with it.
        trust = self.calibration.trust(frozen_at)
        # Two different reasons to spend a benchmark on something, kept
        # separate because they disagree: `novelty_penalty` is low evidence
        # COVERAGE (nothing like this has been seen), `unreliability` is
        # measured INACCURACY on this kind of move (it has been seen, and the
        # judge was wrong about it). A judge is perfectly capable of being
        # confidently wrong exactly where it has the most history, and the
        # coverage term reduces exploration there, which is backwards.
        explore = judgment.novelty_penalty
        unreliability = self.calibration.unreliability(frozen_at, strategy)
        has_next = any(v > 0 for v in judgment.migration_scores.values())
        lookahead_value = 1.0 if has_next else 0.0
        sig = "|".join(sorted(f"{o.layer}:{o.component}:{o.action}" for o in ops))
        seen_signatures[sig] = seen_signatures.get(sig, 0) + 1
        diversity = 1.0 / seen_signatures[sig]
        risk = judgment.regression_risk_score
        return (
            trust * primary + self.beta * explore + self.zeta * unreliability
            + self.lookahead * lookahead_value
            + self.eta * diversity - self.rho * risk
        )

    def iterate(self, generation: int) -> list[Plan]:
        parents = self._select_parent_states()
        cases = self.archive.all()
        # Normally the incumbent. `parent_rank` lets the caller step back over
        # it -- the one move that can escape a lineage whose defect is
        # inherited, which is what three barren generations looked like here:
        # twenty-four candidates, one ancestor, all failing the same check.
        parent = parents[min(max(self.parent_rank, 0), len(parents) - 1)]
        # What a child of this parent has to beat, in the same currency as its
        # own score. Carried onto every measured plan, so the delta the judge
        # is scored against can be rebuilt after a restart.
        parent_score = state_score(parent)

        # Generate the whole batch of n_children hypotheses in ONE call. Asking
        # for a handful per parent (num_parents=5 -> 3 each) was flaky: a request
        # for 3 that returned <3 valid JSON objects degraded the whole parent to
        # sentinels. A single larger request is more reliable, and the 5-parent
        # diversity adds little — by the time several parents exist they share a
        # bottleneck anyway.
        hypotheses = self.generate_hypotheses(parent, cases, self.n_children)

        judgments = self.judge_hypotheses(parent, hypotheses, cases)
        plans = [self._plan_for(parent, h, generation) for h in hypotheses]
        counterfactuals = self._counterfactuals(parent)
        decisions = self.interceptor.screen(parent, plans, judgments, counterfactuals)

        # Select top_k under the value function, subject to gates + abstain.
        # Cold start (section 7.7): with too few cases the judgment cannot be
        # evidence-backed yet, so abstain must not veto the sentinel interventions
        # that seed the archive — the four gates still apply.
        cold_start = len(cases) < self.cold_start_cases
        # Frozen before selection, not after it. The bias that corrects a
        # judgment is now part of how candidates are ranked, so the cut-off
        # deciding which results may inform it has to be fixed before the
        # ranking happens -- otherwise a result revealed partway through could
        # reach some candidates in the batch and not others.
        frozen_at = utcnow()
        sigs: dict[str, int] = {}
        scored = []
        for i, (plan, judgment, decision) in enumerate(zip(plans, judgments, decisions, strict=False)):
            h = hypotheses[i]
            gated = decision.passed and (not judgment.abstain or cold_start)
            value = (self._acquisition(judgment, sigs, h.operations, frozen_at, h.strategy)
                     if gated else -1e9)
            scored.append((value, plan, decision, gated))

        # Replay: fold every past plan that was gated but never selected back
        # into this generation's pool, so a candidate the judge passed over has
        # a continuing chance to be implemented rather than expiring after one
        # generation. Their stored acquisition_value is reused unchanged; a
        # replay candidate carries the same value as the day it was screened.
        from simpleevolve.types import SCREENED_OUT

        if self.replay_history:
            for p in self.store.all():
                if p.status != SCREENED_OUT:
                    continue
                if p.generation is None or p.generation >= generation:
                    continue
                meta = p.metadata or {}
                if meta.get("gate_reason") != "all gates passed":
                    continue          # only plans the gate cleared, not the ones it refused
                if p.id in {pl.id for pl in plans}:
                    continue          # already present this generation
                v = meta.get("acquisition_value")
                if v is None:
                    continue
                age = generation - p.generation
                decayed = float(v) * (self.replay_decay ** age)
                replay_decision = ScreeningDecision(
                    plan_id=p.id, passed=True, gate_results={},
                    acquisition_value=decayed, reason="replay: previously gated, never selected")
                scored.append((decayed, p, replay_decision, True))

        scored.sort(key=lambda t: t[0], reverse=True)
        selected = self._select(scored, generation)

        # Freeze judgments atomically before executing any candidate -- to
        # DISK, not just to a local. `_freeze` builds the batch and nothing
        # mutates it afterwards, so the anti-hindsight property held; what did
        # not hold is the one `calibration` states two files over ("immutable
        # once written: crash recovery must reload"). The write used to sit
        # after implement_batch and the whole serial benchmark loop, so any
        # death during execution took the generation's predictions with it --
        # and a run that dies mid-generation is not hypothetical here: three
        # of this task's runs ended that way in one afternoon. A prediction
        # that is only in memory while the thing it predicts is being measured
        # is not frozen, it is merely early.
        batch = self._freeze(frozen_at, selected, judgments, plans, hypotheses, cases)
        save_batch(self.paths.judgments / f"batch_gen{generation}.json", batch)

        # Persist EVERY candidate at decision time, not after execution.
        # "Every candidate -- executed or not -- is saved with its screening
        # status and gate reason, so the selector's quality is auditable" is
        # this module's own promise, and the write used to sit past the
        # implement + benchmark loop: a death in execution erased the whole
        # brood, leaving a generation whose selection cannot be reviewed at
        # all. The selected plans are saved again below once they have a
        # result; this first write is what makes the DECISION durable
        # independently of whether the measurement ever happens.
        chosen = {id(p) for p, _ in selected}
        for plan, decision in zip(plans, decisions):
            if id(plan) not in chosen:
                plan.status = SCREENED_OUT
                plan.metadata["gate_reason"] = decision.reason
                plan.metadata["acquisition_value"] = decision.acquisition_value
            self.store.save(plan)

        results: list[tuple[Plan, ExecutionResult]] = []
        selected_plans = [plan for plan, _ in selected]
        # Phase 1 (parallelisable): implement every selected candidate. The
        # callback runs the claude implement agents in their own worktrees
        # concurrently; this is fine, because the *measurement* below stays
        # strictly serial (the generation barrier only protects wall-clock).
        committed = self.implement_batch(selected_plans)
        # Phase 2 (serial): benchmark each commit one at a time, machine at rest.
        for plan, commit in committed:
            result = self.observe(plan, commit)
            plan.commit_hash = result.commit_hash or commit
            if is_comparable_measurement(result):
                plan.true_score = result.score
                plan.status = result.status
                plan.objectives = {k: float(v) for k, v in (result.metadata.get("objectives") or {}).items()}
                plan.result_ref = result.runtime_state_ref
            else:
                plan.true_score = None
                plan.status = result.status or "no_score"
            # The grader's metadata replaces the plan's, so anything the search
            # put there is lost unless carried across. ``parent_commit`` is the
            # only link from a measured candidate back to what it was measured
            # against, and losing it silently disabled intervention validation
            # for every executed plan: the one place that checks whether the
            # attribution named the right cause saw only screened-out plans,
            # which have no measurement at all, and so reported nothing.
            lineage = {k: v for k, v in (plan.metadata or {}).items()
                       if k in PLAN_OWNED_METADATA}
            plan.metadata = {**dict(result.metadata), **lineage}
            plan.feedback = result.feedback
            # Record the outcome for prequential calibration -- as a DELTA
            # against the parent this candidate was bred from, because a delta
            # is what the judge predicted. The three numbers are written onto
            # the plan in the same save, so a resume rebuilds the history from
            # the store instead of starting cold.
            if (result.score is not None and result.status in MEASURED_STATUSES
                    and parent_score is not None):
                prior_center = self._center_for(frozen_at, plan, judgments, plans, hypotheses)
                measured_at = utcnow()
                strategy = ((plan.hypothesis or {}).get("strategy") or "")
                plan.metadata.update({"measured_at": measured_at,
                                      "predicted_delta": prior_center,
                                      "parent_score": parent_score,
                                      "strategy": strategy})
                self.calibration.record(
                    measured_at, self._delta(result.score, parent_score), prior_center,
                    group=strategy)
            self.store.save(plan)
            results.append((plan, result))
            self._save_case(parent, plan, result, generation)

        return [p for p, _ in selected]

    def _select(self, scored, generation: int):
        """Which candidates get a real benchmark, and on whose say-so.

        The judge fills every slot but ``control_slots`` and it fills them by
        ARGMAX: the highest acquisition values in the gated pool, in order.

        This used to be a softmax draw over the same values, so that a
        slightly-lower-value candidate still had a real chance and a run would
        not bet its only slot on the same top plan every generation. On a real
        run that reasoning failed, because the softmax took the acquisition
        value as a logit and the value is not on a logit scale. Values live in
        roughly [0, 1] and shrink as the pool matures; the replay pool grows by
        `n_children - top_k` every generation and never drains. By generation
        14 of the h3_video run, 65 live candidates spanned a value range of
        0.054 -- `exp(0.054) = 1.06`, so the best plan in the pool was 1.06x
        as likely to be drawn as the worst, against 1.00x for a coin. The draw
        had become uniform: P(top-ranked) was 1.6% where uniform is 1.5%. Six
        of the last nine generations spent their only benchmark on a replay the
        judge had ranked 13th, 16th, 17th, 37th and 48th, one of them a plan
        from generation 0 implemented 25 hours later; none beat the incumbent.
        `replay_decay` was along for the ride -- a multiplicative decay on a
        number that is then exponentiated is nearly a no-op, leaving a 14-
        generation-old reject 37% of the weight of a fresh best plan.

        Exploration is not this function's job. It is bought upstream, where
        it is cheap: `n_children` fresh hypotheses per generation, the brood
        planner's strategy mix, and the control arm below -- all of which
        diversify what is IN the pool. Randomising which pool member gets the
        one expensive benchmark only discards the ranking the judge was paid
        to produce.

        The control slots still go to gated candidates drawn at random from
        the ones the judge passed over. Each plan records which arm it belongs
        to, because the comparison between the two is the only read on whether
        the judge separates good from bad -- and that comparison is worth
        nothing if the arm is inferred afterwards from the ranking it was
        supposed to be independent of. The control draw is seeded from the
        generation so a resumed run reproduces it; an arm that reshuffled on
        every restart would be a different experiment each time.
        """
        import random

        pool = [t for t in scored if t[3]]
        if not pool:
            return []
        # rank_of needs to survive duplicate plan objects (a replay candidate
        # is a fresh Plan instance with the same id as a stun record); key by id.
        rank_of = {t[1].id: i for i, t in enumerate(pool)}
        n_control = max(0, min(self.control_slots, self.top_k - 1, max(0, len(pool) - self.top_k)))

        # Argmax: the judge's slots are the top of its own ranking. `pool` is
        # already in descending value order -- it is what `rank_of` above is
        # built from -- so the top of the list IS rank 0..n_judge-1.
        n_judge = self.top_k - n_control
        judge_picks: list[tuple] = list(pool[:max(0, n_judge)])

        # Control arm: uniform draw from whatever the judge left.
        controls: list[tuple] = []
        leftover = [t for t in pool if t not in judge_picks]
        if n_control > 0 and leftover:
            controls = random.Random(f"control-{generation}").sample(
                leftover, min(n_control, len(leftover)))

        out = []
        for arm, t in ([("judge", t) for t in judge_picks]
                       + [("control", t) for t in controls]):
            value, plan, decision, _g = t
            plan.metadata = {**(plan.metadata or {}),
                             "selected_by": arm,
                             "acquisition_value": value,
                             # Position in the judge's own ranking, kept for
                             # every executed candidate: without it a control
                             # pick cannot be told from a judge pick that
                             # happened to rank low, and the comparison the
                             # control arm exists for falls apart.
                             "acquisition_rank": rank_of.get(plan.id, -1) if plan.id in rank_of else -1,
                             "acquisition_pool": len(pool)}
            out.append((plan, decision))
        return out

    def _center_for(self, frozen_at, plan, judgments, plans, hypotheses):
        for p, j in zip(plans, judgments):
            if p.id == plan.id:
                return float(j.expected_delta.get("speedup", 0.0))
        return 0.0

    def _oriented(self, score: float) -> float:
        return -score if self.minimize else score

    def _freeze(self, frozen_at, selected, judgments, plans, hypotheses, cases):
        by_id = {p.id: j for p, j in zip(plans, judgments)}
        snapshots = []
        for plan, _ in selected:
            j = by_id.get(plan.id)
            center = float(j.expected_delta.get("speedup", 0.0)) if j else 0.0
            bias = self.calibration.bias(frozen_at)
            snapshots.append(
                FrozenSnapshot(
                    frozen_at=frozen_at,
                    hypothesis_id=plan.hypothesis.get("summary", plan.id) if plan.hypothesis else plan.id,
                    central_estimate=center,
                    judgment=j.to_dict() if j else {},
                    prompt_hash=plan.id,
                    retrieved_case_ids=[c.case_id for c in cases[-6:]],
                    bias=bias,
                    residual_band=self.calibration.residuals(frozen_at),
                )
            )
        return FrozenBatch(frozen_at=frozen_at, snapshots=snapshots)

    def _save_case(self, parent, plan, result, generation):
        hypothesis = None
        if plan.hypothesis:
            hypothesis = InfraHypothesis.from_dict(plan.hypothesis)
        base = {
            "decision_timestamp": utcnow(),
            "result_timestamp": utcnow() if result.commit_hash else None,
            "parent_commit": parent.commit_hash,
            "candidate_commit": result.commit_hash or None,
            "workload_split": "throughput",
            "code_diff_ref": _code_diff_ref(result),
            "status": result.status,
        }
        if is_comparable_measurement(result) and hypothesis is not None:
            post = self._state_for(result)
            transition = compare_runtime_states(
                parent, post, hypothesis,
                transition_id=f"{parent.state_id}->{post.state_id}",
            )
            outcome = {k: float(v) for k, v in (result.metadata.get("objectives") or {}).items()}
            post_summary = {
                "bottlenecks": [b.component for b in post.bottlenecks],
                "objectives": {k: m.value for k, m in post.objectives.items()},
            }
            case = TransitionCase(
                case_id=f"{plan.id}-{generation}",
                pre_state_summary={
                    "bottlenecks": [b.component for b in parent.bottlenecks],
                    "objectives": {k: m.value for k, m in parent.objectives.items()},
                    "hardware_fingerprint": parent.hardware_fingerprint,
                    "model_fingerprint": parent.model_fingerprint,
                },
                provenance={"generation": generation, "minimize": self.minimize},
                outcome=outcome,
                post_state_summary=post_summary,
                transition=transition,
                hypothesis=hypothesis,
                **base,
            )
        else:
            case = TransitionCase(
                case_id=f"{plan.id}-{generation}",
                pre_state_summary={
                    "bottlenecks": [b.component for b in parent.bottlenecks],
                    "objectives": {k: m.value for k, m in parent.objectives.items()},
                    "hardware_fingerprint": parent.hardware_fingerprint,
                    "model_fingerprint": parent.model_fingerprint,
                },
                provenance={"generation": generation, "error": result.feedback[-500:]},
                outcome=None,
                post_state_summary=None,
                transition=None,
                hypothesis=hypothesis if hypothesis is not None else _placeholder_hypothesis(),
                **base,
            )
        self.archive.add(case)

    def run(self, generations: int, seed_text: str) -> TransitionArchive:
        self.build_baseline(seed_text)
        for generation in range(generations):
            self.iterate(generation)
        return self.archive


def _placeholder_hypothesis() -> InfraHypothesis:
    from .infra_types import ExpectedTransition

    return InfraHypothesis(
        schema_version=2,
        summary="(failed) candidate without a validated hypothesis",
        target_bottleneck="",
        preconditions={},
        operations=[],
        mechanism="",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=[], expected_new_bottlenecks=[]
        ),
    )


def _code_diff_ref(result) -> str:
    """What this candidate actually changed on disk, not what it claimed to.

    The lineage used to record only the hypothesis summary (the agent's intent),
    so "cache each DiT residual" was written down as fact even when the landed
    edit was `vae.py` stack tiling. This reads the grader's own fingerprint /
    overlay report — the one authority that saw the real tree — and collapses it
    to a short, stable reference string for the archive. Empty (honest "nothing
    measured") when the grader produced no such report, which happens exactly
    for the no-op / crash paths that made no code change to describe.
    """
    meta = result.metadata or {}
    files, shadowed = overlay_report(meta)
    fp = meta.get("fingerprint") or {}
    if fp.get("verdict") == "identical":
        return "no-change"
    parts = []
    if files:
        parts.append("files=" + ",".join(sorted(str(f) for f in files)))
    if shadowed:
        parts.append("modules=" + ",".join(sorted(str(m) for m in shadowed)))
    if not parts and fp.get("detail"):
        parts.append("detail=" + str(fp["detail"]))
    return "; ".join(parts)