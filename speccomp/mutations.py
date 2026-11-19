"""How a generation's brood differs from its parent, and from each other.

Until now a generation was eight samples from ONE prompt against ONE parent:
the current best. That has two failure modes, and this run hit both.

The first is that every child inherits whatever the best is carrying. When
generation 9's winner turned out to produce wrong tokens, three generations
in a row went barren -- twenty-four candidates, all descended from it, all
failing the same check. The search had no way to step back over a parent.

The second is that eight samples from one prompt are eight attempts at the
same kind of move. The diversity term in the acquisition function can only
reject duplicates after the fact; nothing ever asked for a different KIND of
change. So the brood kept pushing on whatever had just worked, which is how
a search ends up narrowing instead of exploring.

A mutation here is not a random perturbation -- there is no genome to
perturb, the child is written by an agent. It is a declared INTENT, rendered
into the hypothesis prompt, that says what relationship this child should
have to its parent. The brood is a declared mix of those intents, so a
generation covers several kinds of move by construction rather than by luck.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Which parent a strategy works from. "best" is the incumbent; "ancestor"
# deliberately steps back past it, which is the only move that can escape a
# lineage whose defect is inherited.
FROM_BEST, FROM_ANCESTOR = "best", "ancestor"


@dataclass(frozen=True)
class Mutation:
    key: str
    parent: str
    summary: str      # one line, for logs and the generation header
    brief: str        # what the hypothesis agent is told to do


MUTATIONS: dict[str, Mutation] = {
    "deepen": Mutation(
        "deepen", FROM_BEST,
        "push further on the term the parent just moved",
        "Push further along the SAME line the parent's last change opened. It "
        "worked once; find the next increment on that term before the easy "
        "margin is gone. Say in `risks` what tells you the line is exhausted."),
    "broaden": Mutation(
        "broaden", FROM_BEST,
        "attack a different roofline term than the parent did",
        "Attack a DIFFERENT term than the parent's last change touched. Name "
        "the term you are leaving alone and the one you are taking, and pick "
        "the largest one nobody has moved yet -- not the one most recently "
        "discussed. A brood that only deepens converges on one idea."),
    "repair": Mutation(
        "repair", FROM_BEST,
        "fix the worst off-spec leg, even at some cost to the scored number",
        "Spend this candidate on the WORST off-spec scenario, or on whatever "
        "the last failure was, even if the scored speedup does not move or "
        "drops slightly. A win that is priced down for being narrow, or a "
        "lineage that cannot pass the correctness gate, is worth more fixed "
        "than extended. Do not reach the target by removing a guard: say in "
        "`invariants` which guard you kept and what it still protects."),
    "simplify": Mutation(
        "simplify", FROM_BEST,
        "remove a special case without losing speed",
        "Remove a special case, a guard-heavy branch or a redundant fast path "
        "WITHOUT losing measured speed. Specialisation accretes: each winner "
        "adds a condition, and after a dozen generations most of the code is "
        "paths that rarely fire and that nothing re-tests. State what you "
        "deleted and which scenario proves it was not load-bearing."),
    "recombine": Mutation(
        "recombine", FROM_BEST,
        "port a transformation proven elsewhere into this lineage",
        "Take a transformation from the recipe library that was proven on a "
        "DIFFERENT lineage or target and port it here. Say which recipe, what "
        "it was proven on, and why the precondition that made it pay there "
        "holds here -- a transferred recipe is a lead, not a fact."),
    "backtrack": Mutation(
        "backtrack", FROM_ANCESTOR,
        "branch from an older ancestor, not the incumbent",
        "You are branching from an ANCESTOR, not from the current best: the "
        "incumbent line is carrying something -- a defect, or a local optimum "
        "it cannot leave. Take the route the lineage did NOT take from here. "
        "Do not re-derive the change that already happened downstream of this "
        "state; the point is a different branch, not the same one again."),
    "explore": Mutation(
        "explore", FROM_BEST,
        "open a brand-new resource axis the lineage has never touched",
        "Do NOT build on the parent's last change — that direction is a local "
        "optimum the whole lineage has been circling. Return to the static "
        "facts and derive a NEW axis nobody has spent: reuse denoise compute "
        "across steps (TeaCache-style step caching), skip slow-changing deep "
        "layers on some steps, or a different numerical route to the same "
        "pixels. Name the resource you attack and the fact that proves it is "
        "unspent. The grader's RMSE gate, not local timing, is the judge."),
}

# What `backtrack` can honestly ask for when the generation's parent is the
# incumbent. The engine breeds every child of a generation from ONE parent and
# only steps that parent back when generations go barren, so on an ordinary
# generation a backtrack child is implemented on the incumbent no matter what
# its brief says. Told "you are branching from an ANCESTOR", the model wrote
# plans like "branch from the gen-7 ancestor" -- including the winner of one
# qwen_image run -- that the implementer then applied to the gen-11 incumbent.
# This version asks for the move the tree actually allows.
BACKTRACK_IN_PLACE_SUMMARY = "undo one of the incumbent's earlier changes and take the route it closed"
BACKTRACK_IN_PLACE = (
    "This generation's parent IS the current best: the search has not stepped "
    "back, so there is no older checkout to branch from, and a plan written "
    "for an ancestor is implemented on the incumbent anyway. Backtrack inside "
    "it instead: pick ONE change this lineage made (it is in your working "
    "directory and in the lineage diff above), undo it, and take the route it "
    "closed off. Name the change you undo in `summary`, and say in `risks` "
    "what it was buying that the replacement must not lose.")

# When nothing is being measured, deepening the incumbent is the one thing
# that certainly will not help: the brood is barren precisely because the
# incumbent is the problem. Barrenness shifts the mix toward the strategies
# that leave it.
BARREN_MIX = ("repair", "backtrack", "backtrack", "simplify", "broaden")


@dataclass(frozen=True)
class MutationPolicy:
    """The declared mix, as counts per strategy."""

    counts: tuple[tuple[str, int], ...] = ()
    enabled: bool = True
    # Opt-in, via `fixed: true` in the task's mutations block: the declared
    # counts then bind on EVERY generation, barren included. Off by default,
    # so every other task keeps BARREN_MIX as its response to an exhausted
    # incumbent -- keying this off "the task declared something" instead would
    # have silently disarmed that mechanism repo-wide.
    fixed: bool = False
    # Per-strategy cooldown, in generations: a key listed here may appear in
    # the brood at most once per (1 + cooldown) generations. `brood()` swaps a
    # cooled strategy's slots to a still-allowed neighbour when the driver
    # passes the recent brood history. Empty by default = no rate limit.
    cooldown: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_declaration(cls, d: dict | None) -> MutationPolicy:
        d = dict(d or {})
        enabled = bool(d.pop("enabled", True))
        fixed = bool(d.pop("fixed", False))
        cooldown = dict(d.pop("cooldown", {}) or {})
        pairs = []
        for key, n in d.items():
            if key not in MUTATIONS:
                raise ValueError(
                    f"unknown mutation strategy {key!r}; known: {sorted(MUTATIONS)}")
            n = int(n)
            if n < 0:
                raise ValueError(f"mutation {key!r} count must not be negative")
            if n:
                pairs.append((key, n))
        for key, cd in list(cooldown.items()):
            if key not in MUTATIONS:
                raise ValueError(
                    f"unknown mutation strategy {key!r} in cooldown; known: {sorted(MUTATIONS)}")
            cooldown[key] = int(cd)
            if cooldown[key] < 0:
                raise ValueError(f"cooldown for {key!r} must not be negative")
        # A task that wrote a mix out gets it honoured everywhere, including
        # on a barren generation; an empty declaration leaves the framework's
        # defaults and its BARREN_MIX response in place.
        return cls(counts=tuple(pairs), enabled=enabled, fixed=fixed, cooldown=cooldown)

    @property
    def declared(self) -> int:
        return sum(n for _, n in self.counts)


def _substitute(key: str, policy: MutationPolicy, cooled: set[str]) -> str:
    """Swap a cooled strategy's slot to a still-allowed neighbour.

    Preference order broaden/deepen/explore, then any other declared,
    non-cooled strategy; if everything is cooled the original key sticks so the
    slot is not silently dropped.
    """
    declared = {k for k, _ in policy.counts}
    for cand in ("broaden", "deepen", "explore"):
        if cand in declared and cand not in cooled:
            return cand
    for k, _ in policy.counts:
        if k not in cooled:
            return k
    return key


def brood(n: int, policy: MutationPolicy, *, barren: int = 0, recent=()) -> list[Mutation]:
    """The strategy for each of this generation's ``n`` children.

    An undeclared or disabled policy returns nothing, and the caller then
    behaves exactly as it did before this module existed -- adopting mutation
    strategies is a task's choice, not a silent change to every run.

    ``recent`` names strategies that are on cooldown (appeared within their
    declared cooldown window): their slots are reallocated to a still-allowed
    neighbour instead of being dropped.
    """
    if n <= 0 or not policy.enabled or not policy.counts:
        return []
    cooled = set(recent or ())
    if barren > 0:
        # BARREN_MIX is the measured response to an exhausted incumbent, but a
        # task that declares its own mix has overridden that question: the
        # declaration says what this run may try, and a barren generation is
        # not a licence to ignore it.
        #
        # The first attempt here intersected BARREN_MIX with the declared keys
        # instead of deferring to them. On a 2:2:1 deepen/broaden/explore task
        # the intersection was {broaden} alone, so the first barren generation
        # emitted `5x broaden` -- it honoured the restriction and destroyed the
        # proportions, which is the half of the instruction that mattered.
        # A declared mix is declared in full or not at all.
        if policy.fixed:
            pass                      # fall through to the declared counts
        else:
            return [MUTATIONS[BARREN_MIX[i % len(BARREN_MIX)]] for i in range(n)]
    out: list[Mutation] = []
    for key, count in policy.counts:
        k = key if key not in cooled else _substitute(key, policy, cooled)
        out.extend([MUTATIONS[k]] * count)
    if len(out) >= n:
        return out[:n]
    # Short of a full brood: repeat the declared mix in order rather than
    # padding with one strategy, so the shortfall does not silently become a
    # vote for whichever happens to be listed first.
    i = 0
    while len(out) < n:
        out.append(out[i % max(len(out), 1)] if out else MUTATIONS["deepen"])
        i += 1
    return out[:n]


def render(group: list[Mutation], *, barren: int = 0, on_incumbent: bool = False,
           fixed: bool = False) -> str:
    """The block appended to the hypothesis prompt.

    One call produces the whole brood -- splitting it into one call per
    strategy was tried and was flaky, because a request for three that
    returned two valid objects degraded the parent to sentinels. So the mix
    is stated inside the single request instead.

    ``on_incumbent`` and ``fixed`` describe what the caller actually did --
    whether this brood's parent is the current best, and whether the mix was
    declared fixed -- so the text can say what is true of this generation.
    Their defaults reproduce the old wording for callers that do not know.
    """
    if not group:
        return ""
    order: list[str] = []
    for m in group:
        if m.key not in order:
            order.append(m.key)
    counts = {k: sum(1 for m in group if m.key == k) for k in order}
    # With every slot on one strategy the old header contradicted the mix it
    # was introducing -- "must not all be the same kind of move" above "5x
    # deepen" -- and said nothing about the only diversity left to ask for.
    # Concentrating the brood is a legitimate allocation (one line is paying,
    # buy more of it); producing five paraphrases of one plan is not, and
    # when the strategies cannot keep them apart the axes have to.
    single = len(set(m.key for m in group)) == 1
    if single:
        head = ("MUTATION STRATEGIES FOR THIS BROOD\n"
                f"All {len(group)} hypotheses use the SAME strategy this "
                "generation. They must still be {n} DIFFERENT proposals: each one "
                "takes a different component, resource or mechanism, and no two "
                "may be rewrites of each other. State in each hypothesis's "
                "`target_bottleneck` which term it takes, and put the strategy "
                "key in `strategy`.\n").replace("{n}", str(len(group)))
    else:
        head = ("MUTATION STRATEGIES FOR THIS BROOD\n"
                f"These {len(group)} hypotheses must not all be the same kind of move. "
                "Produce exactly the mix below and put the strategy key in each "
                "hypothesis's `strategy` field.\n")
    if barren and fixed:
        # A fixed mix does not shift, so the old header -- "the mix has
        # shifted away from extending the incumbent" -- was false on exactly
        # the tasks that declare one. What does change is the parent.
        head = ("MUTATION STRATEGIES FOR THIS BROOD — the last "
                f"{barren} generation(s) produced NO measured candidate. The "
                "declared mix is fixed, so the strategies below are unchanged; "
                + ("the parent is still the incumbent, because there is no older "
                   "one to step back to.\n" if on_incumbent else
                   "what changed is the parent: this brood branches from an older "
                   "candidate, not the incumbent.\n"))
    elif barren:
        head = ("MUTATION STRATEGIES FOR THIS BROOD — the last "
                f"{barren} generation(s) produced NO measured candidate, so the "
                "mix has shifted away from extending the incumbent: it is the "
                "incumbent that is failing.\n")
    rows = []
    for key in order:
        m = MUTATIONS[key]
        n_key = counts[key]
        summary, brief = m.summary, m.brief
        if m.parent == FROM_ANCESTOR and on_incumbent:
            summary, brief = BACKTRACK_IN_PLACE_SUMMARY, BACKTRACK_IN_PLACE
        rows.append(f"  {n_key}x {key} ({summary})\n      {brief}")
        if n_key > 1:
            # Numbered slots, because "produce 3 of these" is an instruction a
            # model satisfies with three paraphrases. Numbering them makes the
            # distinctness a property of each item rather than of the set.
            rows.append(
                f"      THESE {n_key} MUST DIFFER: number them "
                + ", ".join(f"{key}#{i + 1}" for i in range(n_key))
                + " and give each a different target term. If you cannot find "
                  f"{n_key} genuinely distinct ones, say so in the last one's "
                  "`risks` rather than padding with a restatement.")
    return head + "\n".join(rows) + "\n\n"


def parent_rank(group: list[Mutation], barren: int, available: int) -> int:
    """Which parent in the ranked list this generation should branch from.

    Only `backtrack` moves off the incumbent, and it can only move as far as
    there are distinct parent states to move to. Returns an index into the
    engine's ranked parent list.
    """
    if available <= 1 or not any(m.parent == FROM_ANCESTOR for m in group):
        return 0
    return min(barren, available - 1)
