"""How narrow is the win? Measuring the cliff at the edge of the declared facts.

Every run of this search has drifted the same way: the candidate freezes the
computation into a shape that is optimal for exactly the declared workload and
inert -- or worse -- for anything else. The clearest instance captured a whole
128-step decode into one CUDA graph, which requires a batch whose members all
have the same number of tokens left, no early termination and no streaming. It
scored the best number of the run and would never fire in interactive serving.

The tempting response is to forbid it, and that response is wrong. Specialising
to the declared facts is the *entire point* of this system; a transformation
that exploits `max_new_tokens: 128` is doing what it was asked. The whole-decode
graph is not cheating against the contract -- it is the contract being narrower
than the deployment anyone actually cares about.

So this module does not judge. It **prices**. Three numbers, reported every
generation, so a narrow win can no longer look identical to a general one:

``offspec_speedup``  the candidate's speed on requests just outside the facts,
                     measured on runs the grader already performs and whose
                     timing it currently throws away. Free to collect.
``rigidity``         how much of the win disappears at that edge. 0 means the
                     win carries; 1 means the fast path simply stops firing;
                     above 1 means the specialised build is actively slower
                     than stock on traffic it was not built for -- which is a
                     regression dressed as a speedup.
``priced_score``     the scored geomean reweighted so that a cliff costs
                     something. With ``offspec_weight: 0`` this is the old
                     score exactly, so turning the watchdog on is opt-in and a
                     task that genuinely is offline-batch can decline it.

What this cannot do is tell a legal specialisation from an over-narrow one
when the declaration is already as narrow as the lock. No measurement can:
they are the same program. That distinction lives in what the task declares,
and the honest fix for a serving target is to declare serving. The watchdog's
job is to make the cliff impossible to not see while that is decided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Below this the measurement is noise, not a cliff.
MIN_WIN = 0.02

# The most a gate will widen itself by because the measurement was noisy.
#
# The slack exists so scatter cannot condemn an innocent candidate: an
# untouched engine measured 1.016, 1.000 and 0.947 off-spec across three
# runs, and a flat gate would have charged it with a regression. But the
# slack was twice the measured scatter and nothing else, so a candidate
# whose own measurement was noisy enough bought its way past the floor: at
# the 12.7% scatter one real candidate recorded, a declared floor of 0.80
# became an effective 0.545. That inverts the burden of proof -- the noisier
# the evidence, the easier the gate. Beyond this cap the honest reading is
# "this measurement cannot resolve the question", which is a reason to
# re-measure, not a reason to pass.
MAX_SLACK = 0.05


@dataclass(frozen=True)
class WatchdogPolicy:
    """What a task declares about how much narrowness it will tolerate."""

    offspec_weight: float = 0.0      # 0 keeps the historical score exactly
    max_rigidity: float | None = None  # None reports only; a number gates
    # No single off-spec scenario may fall below this. A geometric mean over
    # scenarios lets one cliff hide behind one win -- measured here as
    # off_long 0.63 and off_eos 1.82 averaging to a healthy-looking 1.08 --
    # so the floor is per scenario, not on the aggregate.
    min_offspec: float | None = None
    # Ceiling on how far the measured scatter may widen either gate above.
    max_slack: float = MAX_SLACK
    enabled: bool = True

    @classmethod
    def from_declaration(cls, d: dict | None) -> WatchdogPolicy:
        d = dict(d or {})
        # A misspelled key used to be dropped in silence, which turns this
        # whole block into decoration: `max_rigidty` loses an `i` and the
        # rigidity gate is off while the task file still says it is on. The
        # values were already validated below -- only the names were not, and
        # a gate that is silently absent is worse than one that is loudly
        # misconfigured. Same stance as `spec.audit`.
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown key(s) in spec.watchdog: {', '.join(sorted(unknown))}; "
                f"expected a subset of {sorted(cls.__dataclass_fields__)}")
        w = float(d.get("offspec_weight", 0.0))
        if not 0.0 <= w <= 1.0:
            raise ValueError("watchdog.offspec_weight must be between 0 and 1")
        mr = d.get("max_rigidity")
        mo = d.get("min_offspec")
        ms = float(d.get("max_slack", MAX_SLACK))
        if ms < 0:
            raise ValueError("watchdog.max_slack must not be negative")
        return cls(offspec_weight=w,
                   max_rigidity=None if mr is None else float(mr),
                   min_offspec=None if mo is None else float(mo),
                   max_slack=ms,
                   enabled=bool(d.get("enabled", True)))


@dataclass
class Rigidity:
    scored_speedup: float
    offspec_speedup: float | None
    per_offspec: dict = field(default_factory=dict)
    # Relative scatter of the off-spec ratio, measured in the same run. A gate
    # held tighter than the measurement is a gate that fires on noise, and the
    # off-spec shapes are the smallest thing here -- across three smoke runs
    # the unmodified baseline measured 1.016, 1.000 and 0.947 off-spec.
    offspec_mad: float = 0.0
    # How many paired repetitions the off-spec ratio rests on, and whether
    # the grader reached its precision target before the budget ran out.
    # Default True so a measurement from before this existed is not reported
    # as imprecise -- absent evidence is not evidence.
    offspec_reps: int = 0
    offspec_precise: bool = True

    @property
    def worst(self) -> float | None:
        """The off-spec scenario that fared worst -- the one a floor is about."""
        return min(self.per_offspec.values()) if self.per_offspec else self.offspec_speedup

    @property
    def value(self) -> float | None:
        """Share of the win that does not survive the edge of the facts.

        Defined on the *win* (speedup - 1), not the speedup, because a 1.0x
        off-spec result means "the fast path did not fire", which costs the
        whole win, not all of the runtime.
        """
        if self.offspec_speedup is None:
            return None
        win = self.scored_speedup - 1.0
        # A win no larger than the scatter on the comparison is not a win, and
        # decomposing it says nothing. The baseline measured a 2.5% "win" with
        # 3% off-spec scatter and was told that nearly all of it was shape.
        if win <= max(MIN_WIN, 2 * self.offspec_mad):
            return None
        return (win - (self.offspec_speedup - 1.0)) / win

    def priced_score(self, score: float, policy: WatchdogPolicy) -> float:
        """Geometric blend of the scored and off-spec speedups.

        A weight of 0 returns ``score`` unchanged -- the historical behaviour --
        so adopting the watchdog never silently rewrites a task's numbers.
        """
        if not policy.enabled or policy.offspec_weight <= 0 or self.offspec_speedup is None:
            return score
        # Against the WORST scenario, not the mean. Pricing the mean lets a
        # candidate buy a cliff with a win somewhere else, which is exactly
        # the trade this is here to make expensive.
        against = self.worst if policy.min_offspec is not None else self.offspec_speedup
        w = policy.offspec_weight
        return math.exp((1 - w) * math.log(max(score, 1e-9))
                        + w * math.log(max(against, 1e-9)))

    def slack(self, policy: WatchdogPolicy) -> float:
        """How far the measured scatter is allowed to widen a gate.

        Twice the per-repetition scatter, capped: see MAX_SLACK. This does
        NOT divide by sqrt(n) to get the uncertainty of the median it is
        actually compared against, so it concedes more than the evidence
        strictly requires and concedes the same amount however many
        repetitions ran. That is deliberate -- the cap is what keeps a noisy
        measurement from buying its way through.
        """
        return min(2 * self.offspec_mad, policy.max_slack)

    def _scatter_note(self, policy: WatchdogPolicy) -> str:
        """Said only when the cap is what is binding, so the reader knows the
        verdict rests on a measurement too coarse to settle the question.

        The grader now measures until the scatter is inside this cap rather
        than a fixed number of times, so reaching here means its repetition
        budget ran out first -- which is a different and much rarer thing
        than simply not having bothered to measure again."""
        if 2 * self.offspec_mad <= policy.max_slack:
            return ""
        spent = (f" after {self.offspec_reps} paired repetitions" if self.offspec_reps else "")
        return (f" This result's own scatter (+-{self.offspec_mad:.1%}){spent} is wider than the "
                f"{policy.max_slack:.0%} this gate will concede to noise, so the shortfall is "
                "not established by a precise measurement. The repetition budget ran out before "
                "it could be: the verdict here is that a result this coarse does not clear the "
                "floor on its own, not that the shortfall is proven.")

    def verdict(self, policy: WatchdogPolicy) -> tuple[bool, str]:
        """(acceptable, reason). Only gates when the task asked for a gate."""
        if not policy.enabled:
            return True, ""
        # The per-scenario floor first: it is the check a mean cannot make.
        if policy.min_offspec is not None and self.per_offspec:
            name = min(self.per_offspec, key=self.per_offspec.get)
            got = self.per_offspec[name]
            if got < policy.min_offspec - self.slack(policy):
                return False, (
                    f"off-spec scenario {name} measured {got:.3f}x, below the declared floor of "
                    f"{policy.min_offspec:.2f} (scatter +-{self.offspec_mad:.1%}). The aggregate "
                    f"{self.offspec_speedup:.3f}x hides it: a specialisation may be narrow, but "
                    "traffic it was not built for must not get materially worse than not "
                    "specialising at all." + self._scatter_note(policy))
        r = self.value
        if policy.max_rigidity is None or r is None:
            return True, ""
        # Only call it a shortfall once it clears the measured scatter.
        slack = self.slack(policy)
        win = self.scored_speedup - 1.0
        if r <= policy.max_rigidity + (slack / win if win > MIN_WIN else 0.0):
            return True, ""
        return False, (
            f"rigidity {r:.2f} exceeds the declared limit {policy.max_rigidity:.2f}: "
            f"the candidate is {self.scored_speedup:.3f}x on the declared workload but "
            f"{self.offspec_speedup:.3f}x just outside it, so {r * 100:.0f}% of the win "
            "is a property of the exact declared shape rather than of the engine"
            + self._scatter_note(policy))

    def render(self) -> str:
        if self.offspec_speedup is None:
            return ""
        r = self.value
        head = (f"NARROWNESS OF THE WIN (same requests the correctness gate already ran, now timed)\n"
                f"  declared workload {self.scored_speedup:.3f}x | just outside it "
                f"{self.offspec_speedup:.3f}x")
        if r is None:
            return (head + "\n  no win larger than the measurement's own scatter "
                    f"(+-{self.offspec_mad:.1%}), so there is nothing to attribute to shape")
        head += f" | rigidity {r:.2f}"
        if r >= 0.9:
            head += ("\n  — essentially all of the win is a property of the declared shape. That is "
                     "legal here, and it is also the reason this number is printed: a transformation "
                     "that stops firing one request outside the facts is a different object from one "
                     "that speeds the engine up.")
        elif r <= 0.3:
            head += "\n  — the win carries past the declared facts; this is an engine improvement."
        if self.offspec_speedup < 1 - min(2 * max(self.offspec_mad, 0.01), MAX_SLACK):
            head += (f"\n  WARNING: slower than stock off-spec ({self.offspec_speedup:.3f}x). The "
                     "specialised build is a regression for traffic it was not built for.")
        if self.per_offspec:
            head += "\n  " + ", ".join(f"{k} {v:.3f}x" for k, v in sorted(self.per_offspec.items()))
            w = self.worst
            if w is not None and self.offspec_speedup is not None and w < self.offspec_speedup - 0.1:
                head += (f"\n  the aggregate {self.offspec_speedup:.3f}x is an average over those; "
                         f"the worst of them is {w:.3f}x, which is the number a floor is about")
        return head


def from_metadata(metadata: dict | None) -> Rigidity | None:
    """Read what the grader measured, if it measured it."""
    m = metadata or {}
    obj = m.get("objectives") or {}
    scored = obj.get("speedup")
    if scored is None:
        return None
    per = {k: float(v) for k, v in (m.get("offspec_scenarios") or {}).items()}
    off = obj.get("offspec_speedup")
    return Rigidity(scored_speedup=float(scored),
                    offspec_speedup=None if off is None else float(off),
                    per_offspec=per, offspec_mad=float(obj.get("offspec_mad") or 0.0),
                    offspec_reps=int(obj.get("offspec_reps") or 0),
                    offspec_precise=bool(obj.get("offspec_precise", True)))
