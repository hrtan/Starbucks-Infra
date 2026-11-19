"""Who decides what a generation tries: a role that allocates the brood.

`spec.mutations` is a FIXED mix -- the same five strategies every generation,
whatever the run has learned. That is defensible as a default and wrong as a
permanent arrangement, for a reason this run made visible: selection happens
after generation, so the judge can only pick among the directions that were
proposed. A brood that proposes five variations on one axis cannot be rescued
downstream, however good the judge is.

Measured on h3_video r6, ten generations in:

    broaden   gen5-gen9  five consecutive generations on trtllm_attn/attention
    simplify  gen2-gen9  eight consecutive on "code-path generality tax"

Both briefs tell the model to move AWAY from what was just tried -- broaden
says "pick the largest term nobody has moved yet" -- and both collapsed onto
one axis anyway. The strategy label did not keep the directions apart.

What this module does NOT do is score strategies by their past returns and
reweight. That was the first design and it is wrong: within one label the
directions are wildly different (`deepen` across those ten generations
attacked dense-GEMM compute, per-step host launch, the video VAE decoder and
CPU kernel-issue bandwidth), so a per-label average assigns credit at a
granularity where it means nothing. The allocation needs to read the semantic
history, which is why it is a model call and not arithmetic.

Off unless a task asks for it. The brood mix is the search's control surface,
and handing it to a model is an experiment that needs its own ablation arm --
not a silent change to every run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .mutations import MUTATIONS, MutationPolicy


@dataclass(frozen=True)
class BroodPlannerPolicy:
    """What the task asks the planner to do. Empty declaration = off."""

    enabled: bool = False
    model: str = "sonnet"
    effort: str = ""
    settings: str = ""
    timeout: int = 600
    # Nothing to reason about before there is history: generation 0 has no
    # directions to avoid repeating, so it keeps the declared mix.
    min_generation: int = 1

    @classmethod
    def from_declaration(cls, declaration: dict | None, *,
                         default_model: str = "sonnet") -> BroodPlannerPolicy:
        d = dict(declaration or {})
        if not d:
            return cls(enabled=False)
        if d.pop("enabled", True) is False:
            return cls(enabled=False)
        known = {f for f in cls.__dataclass_fields__ if f != "enabled"}
        unknown = set(d) - known
        if unknown:
            # Loud, like the audit block: a misspelled key that silently
            # reverts to a default is worse than refusing to load.
            raise ValueError(f"unknown spec.brood_planner key(s): {sorted(unknown)}; "
                             f"known: {sorted(known)}")
        d.setdefault("model", default_model)
        return cls(enabled=True, **d)

    def describe(self) -> str:
        bits = [self.model]
        if self.effort:
            bits.append(f"at effort {self.effort}")
        return " ".join(bits)


def history_block(plans: list, limit: int = 24) -> str:
    """What each strategy has already attacked, and what it measured.

    Directions, not scores, are the payload. The planner's job is to notice
    that five of the last broods went at attention; a column of speedups
    cannot tell it that.
    """
    rows = []
    for p in plans:
        gen = p.get("generation")
        if gen is None or gen < 0:
            continue
        h = p.get("hypothesis") or {}
        score = p.get("true_score")
        rows.append((gen, h.get("strategy") or "?", str(h.get("target_bottleneck") or "?")[:70],
                     f"{score:.4f}" if isinstance(score, (int, float)) else "not executed"))
    rows.sort()
    rows = rows[-limit:]
    if not rows:
        return "(no history yet)"
    return "\n".join(f"  gen{g:<3} {s:<10} {t:<70} {sc}" for g, s, t, sc in rows)


PROMPT = """You allocate the next generation's brood for an inference-engine specialisation search.

Each generation proposes {n} hypotheses; exactly {top_k} of them will be implemented and
measured. You choose HOW MANY of the {n} go to each strategy. You do not write the
hypotheses themselves.

THE STRATEGIES
{strategies}

WHAT THIS LINEAGE HAS ALREADY ATTACKED (generation, strategy, target, measured score)
{history}

WHERE THE TIME GOES (measured; an axis that holds little of the time cannot pay much)
{measured}

CURRENT STATE
  best so far: {best}
  last {plateau_n} generations' best: {recent}
  declared default mix (what you are overriding): {declared}

WHY YOU EXIST
Selection happens after generation: the judge picks among what you cause to be
proposed, so a brood that crowds onto one axis cannot be fixed later. Read the
history above for axes that are being repeated and axes that have never been
tried, and move the counts accordingly. Repeating a strategy is correct when
its line is still paying; it is waste when the last several of them went at
the same component.

Reply with ONE JSON object and nothing else:
{{"counts": {{"<strategy>": <int>, ...}}, "why": "<one sentence, name the axis you are buying and the one you are dropping>"}}

The counts must use only the strategy keys listed above and must sum to exactly {n}.
"""


def plan_mix(policy: BroodPlannerPolicy, run_llm, *, n: int, top_k: int,
             declared: MutationPolicy, plans: list, best: float | None,
             recent: list, generation: int, cwd,
             measured: str = "") -> tuple[MutationPolicy, str] | None:
    """The planner's mix, or ``None`` to keep the declared one.

    Every failure path returns None rather than raising: this is an advisory
    on the search's control surface, and a planner that cannot answer must
    cost the generation nothing. The caller logs the reason and proceeds with
    the task's declared mix.
    """
    if not policy.enabled or generation < policy.min_generation:
        return None
    strategies = "\n".join(f"  {k}: {m.summary}" for k, m in MUTATIONS.items())
    prompt = PROMPT.format(
        n=n, top_k=top_k, strategies=strategies,
        history=history_block(plans),
        best=f"{best:.4f}" if best else "none yet",
        plateau_n=len(recent), recent=", ".join(f"{x:.4f}" for x in recent) or "none",
        declared=", ".join(f"{k}x{v}" for k, v in declared.counts) or "(none)",
        measured=measured.strip() or "(nothing measured)")
    try:
        raw = run_llm(prompt, cwd=cwd, model=policy.model, timeout=policy.timeout)
    except Exception as exc:
        return _fail(f"call failed: {type(exc).__name__}: {exc}")
    return parse_mix(raw, n=n)


def parse_mix(raw: str, *, n: int) -> tuple[MutationPolicy, str] | None:
    """Validate the reply hard. An unparseable allocation is not an allocation."""
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return _fail("reply contained no JSON object")
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError as exc:
        return _fail(f"reply was not valid JSON: {exc}")
    counts = obj.get("counts")
    if not isinstance(counts, dict) or not counts:
        return _fail("reply carried no `counts` object")
    pairs = []
    for key, v in counts.items():
        if key not in MUTATIONS:
            return _fail(f"unknown strategy {key!r}")
        try:
            iv = int(v)
        except (TypeError, ValueError):
            return _fail(f"count for {key!r} is not an integer: {v!r}")
        if iv < 0:
            return _fail(f"negative count for {key!r}")
        if iv:
            pairs.append((key, iv))
    total = sum(v for _, v in pairs)
    if total != n:
        # Not silently rescaled. A mix that does not add up is a planner that
        # did not understand the budget, and guessing its intent would hide
        # that from the ablation this feature has to face.
        return _fail(f"counts sum to {total}, not {n}")
    why = str(obj.get("why") or "").strip()[:300]
    return MutationPolicy(counts=tuple(pairs), enabled=True), why


def _fail(reason: str) -> None:
    _fail.last = reason          # read by the driver for the log line
    return None


_fail.last = ""


def collisions(hypotheses: list) -> list[tuple[str, int]]:
    """Which structural moves this brood proposed more than once.

    Asking for distinctness in the prompt is a request; this is the check.
    `operation_signature` is the existing identity of *what* a hypothesis
    does -- sorted ``layer:component:action`` triples -- so two hypotheses
    that differ only in wording collapse to the same string here.

    It matters most exactly where the planner is allowed to concentrate the
    brood: five slots on one strategy is a legitimate allocation when a line
    is paying, and five paraphrases of one plan is the failure mode that
    allocation invites. Selection cannot repair it -- the judge picks among
    what was proposed -- so it has to be visible at generation time.

    Returns ``[(signature, count), ...]`` for signatures seen more than once,
    empty when the brood is structurally distinct.
    """
    from collections import Counter

    from .recipes import operation_signature

    sigs = []
    for h in hypotheses:
        try:
            sig = operation_signature(h)
        except Exception:
            continue          # a malformed hypothesis is someone else's error
        if sig:
            sigs.append(sig)
    return [(sig, n) for sig, n in Counter(sigs).items() if n > 1]


@dataclass(frozen=True)
class DuplicatePolicy:
    """What a brood of paraphrases costs.

    Separate from the planner: duplicates can arrive under the fixed mix too,
    and concentrating the brood only makes them likelier. Default ``report``
    so no task starts paying for an extra hypothesis call it did not ask for.

    ``regenerate`` asks once more, naming the collisions, and falls back to
    ``drop`` when the retries are spent -- a model that has already returned
    the same move twice is not likely to be argued out of it a third time,
    and the generation still has to produce something.
    """

    mode: str = "report"          # report | regenerate | drop
    retries: int = 1

    @classmethod
    def from_declaration(cls, declaration: dict | None) -> DuplicatePolicy:
        d = dict(declaration or {})
        if not d:
            return cls()
        mode = str(d.pop("mode", "report"))
        if mode not in ("report", "regenerate", "drop"):
            raise ValueError("spec.brood_duplicates.mode must be 'report', "
                             f"'regenerate' or 'drop', got {mode!r}")
        retries = int(d.pop("retries", 1))
        if retries < 0:
            raise ValueError("spec.brood_duplicates.retries must not be negative")
        if d:
            raise ValueError(f"unknown spec.brood_duplicates key(s): {sorted(d)}")
        return cls(mode=mode, retries=retries)


def _retry_note(dupes: list[tuple[str, int]]) -> str:
    """What the model is told on a retry: the signature, not a scolding.

    It gets the exact ``layer:component:action`` triples that collided,
    because "produce distinct plans" is what it was already asked and did
    not do -- naming the collision is the only new information available.
    """
    rows = "\n".join(f"  {n} of your hypotheses reduce to: {sig}" for sig, n in dupes)
    return ("\n\nYOUR PREVIOUS REPLY WAS REJECTED FOR DUPLICATES\n"
            "Two or more hypotheses described the same move in different words. "
            "Identity here is the sorted set of layer:component:action triples, "
            "so renaming a component or rewording the summary does not make a "
            "second proposal:\n" + rows + "\n"
            "Reissue the whole brood. Keep the ones that were distinct and "
            "replace the collided ones with moves that touch a DIFFERENT "
            "component or perform a DIFFERENT action. If the strategy genuinely "
            "has only one move left, say that in `risks` and spend the slot on "
            "another term rather than restating.\n")


def dedupe(hypotheses: list, *, first_of_each: bool = True) -> list:
    """Keep one hypothesis per structural signature, in arrival order."""
    from .recipes import operation_signature

    seen, out = set(), []
    for h in hypotheses:
        try:
            sig = operation_signature(h)
        except Exception:
            out.append(h)         # unreadable: not a duplicate of anything
            continue
        if sig and sig in seen:
            continue
        if sig:
            seen.add(sig)
        out.append(h)
    return out


def resolve_duplicates(hypotheses: list, policy: DuplicatePolicy, *,
                       regenerate, log=print) -> list:
    """Apply the task's duplicate policy, returning the brood to use.

    ``regenerate(note)`` reissues the whole brood with ``note`` appended to
    the prompt; the whole brood, because this architecture generates all N
    in one call and splitting it per slot was tried and was flaky.
    """
    dupes = collisions(hypotheses)
    if not dupes:
        return hypotheses
    n_extra = sum(n - 1 for _, n in dupes)
    detail = "; ".join(f"{n}x {sig[:60]}" for sig, n in dupes)
    if policy.mode == "report":
        log(f"  [brood] WARNING: {n_extra} structural duplicate(s) — {detail}. "
            "The slots differ in wording, not in what they do.")
        return hypotheses
    for attempt in range(1, policy.retries + 1) if policy.mode == "regenerate" else ():
        log(f"  [brood] {n_extra} duplicate(s) — {detail}; reissuing the brood "
            f"(attempt {attempt}/{policy.retries})")
        try:
            fresh = regenerate(_retry_note(dupes))
        except Exception as exc:
            log(f"  [brood] reissue failed ({type(exc).__name__}: {exc}); "
                "keeping the brood as returned")
            return hypotheses
        if not fresh:
            log("  [brood] reissue returned nothing; keeping the brood as returned")
            return hypotheses
        hypotheses = fresh
        dupes = collisions(hypotheses)
        if not dupes:
            log("  [brood] reissue produced a structurally distinct brood")
            return hypotheses
        n_extra = sum(n - 1 for _, n in dupes)
        detail = "; ".join(f"{n}x {sig[:60]}" for sig, n in dupes)
    kept = dedupe(hypotheses)
    log(f"  [brood] {n_extra} duplicate(s) survived; dropping them "
        f"({len(hypotheses)} -> {len(kept)}; the shortfall is refilled by the "
        "caller's usual padding)")
    return kept
