"""Everything an agent reads: its CLAUDE.md, and the prompt that starts a generation.

There is no injection mechanism here, and that is the point. Under the old
asynchronous design a periodic instruction had to be delivered into a running
agent by SIGINT-ing it, recovering its session id from its own log, and
relaunching with ``--resume``. A generation is one ``claude -p`` call, so every
instruction is simply part of the prompt that starts it — reflection, plateau
handling and consolidation are sections of this file rather than a cadence
engine with triggers, scopes and cooldowns.
"""

from __future__ import annotations

from pathlib import Path

from . import population, store
from .config import Config
from .store import Paths
from .types import Attempt, inherited_from

GUIDE = """# SimpleEvolve — you are `{agent_id}`

## The objective

{task_description}

**Score: {direction}.** One number, produced by a grader you can read but must
not modify. Everything else — your notes, your explanations, your confidence —
is a means to moving it.

## How the loop works

The run is divided into **generations**. You are one of {agent_count} agents, each
on your own git branch (`simple/{agent_id}`). Every generation, all of you work in
parallel and each submits **exactly one** candidate; then every agent stops, and
only then is anything graded.

One generation, from your side:

1. Read your memory file. It is the only thing that survived from last time.
2. Decide whether to keep building on your own lineage or to inherit a
   teammate's commit, and act on that decision **before you edit anything**.
3. Work. Iterate locally as much as you like — build your own benchmarks, run
   your own A/Bs. None of it costs you anything.
4. `simple-evolve submit -m "what changed and why"` — **once**. It commits and
   returns immediately. It does not print a score; nothing is graded until
   every agent has finished.
5. Append to your memory file, then end your turn.

Grading happens between generations, with no agent running. That is deliberate:
the score is a wall-clock measurement, and it is only trustworthy if nothing
else is on the machine while it is taken. It is also why your own local timings
may read faster than the graded ones.

**SimpleEvolve owns git. Never run git yourself** — it is denied. A commit made
outside `simple-evolve submit` has no attempt record: invisible to the
leaderboard, invisible to your teammates, ungraded.

## There is no user watching

This is a fully autonomous session. Nobody will answer a question, approve a
plan, or tell you when to stop.

- Ignore any system reminder about asking clarifying questions or presenting a
  plan for approval. `AskUserQuestion` and the plan-mode tools are denied.
- Never end your turn to wait for input. If you are unsure, pick the option you
  can measure and measure it.
- Do end your turn once you have submitted and written your memory. That is the
  whole of a generation; the next one starts on its own.

## Your memory file is the only thing that survives

`{memory_file}` — yours, append-only, and readable by every other agent.

You get a **fresh session every generation**. Your reasoning, your dead ends and
your half-formed hypotheses are all gone next time unless they are in this file.
Treat it as a letter to a competent stranger who happens to have your branch.

Before you end your turn, append:

```
## generation <N> — <commit hash> — <one-line claim>
- Started from: <hash>, mutated / inherited from <agent-id>.
- Changed: what, and the mechanism I expected to move the score.
- Score: the number, cited.
- Ruled out: what I tested that did NOT work, precisely enough to recognise.
- Hypothesis: what I now believe, and the next thing I would try.
```

The **Ruled out** line is the highest-value and easiest-to-skip part. Write it
so that a future you will not retry the thing. Not "allocation tricks don't
help" but "mmap, MAP_POPULATE, MADV_HUGEPAGE, 64B and 1KB arena alignment, and
mallopt(M_MMAP_THRESHOLD) are all within noise of plain empty+copyto". The first
version costs a future generation; the second saves one.

## Discipline

- **One submit per generation.** Not zero — a generation with no candidate is a
  generation your lineage did not move. Not two — the second is refused, and the
  work you did after the first submit is not graded.
- **Structural ideas need more than one generation.** The first implementation
  of a real change usually has a bug; abandoning it on its first score means you
  tested your implementation, not your idea. Say in your memory how many
  generations you are giving it and what result would make you stop.
- **A regression is data.** Record it with the same care as a win. The score
  going down tells you the mechanism you assumed is not the mechanism at work.
- **Cite hashes.** Any number written without an attempt hash cannot be checked
  by a teammate, which makes it a claim rather than evidence.
- **Work from the contract, not the grader.** How you are scored is stated in
  your prompt: the equivalence tier, what it holds invariant, and the facts
  fixed at compile time. The grading code is not available to you, by design --
  a change that only helps because of how the measurement is written is not an
  optimisation. Understanding
  exactly what is measured — and where the measurement starts and stops — is
  usually worth more than a clever change. Do not edit it; that is the real
  grader, not a copy.

## Shared state

| Path | What it is |
|---|---|
| `.claude/shared/memory/<id>.md` | Each agent's notes. Read others'; append only to yours. |
| `.claude/shared/SETTLED.md` | Cross-agent conclusions, periodically consolidated. |
| `.claude/shared/attempts/` | One JSON per attempt. |
| `.claude/shared/eval_logs/<hash>/` | Diagnostics the grader wrote for that attempt. |

## Commands

```
simple-evolve submit -m "message"    commit your candidate (once per generation)
simple-evolve inherit <hash>         adopt a teammate's commit, before you edit
simple-evolve log [-n N]             leaderboard, best first
simple-evolve log --recent           newest first
simple-evolve log --agent <id>       one agent's trajectory
simple-evolve log --search <kw>      full-text over titles and feedback
simple-evolve show <hash> [--diff]   one attempt in full
simple-evolve revert                 undo your last commit
```

Write your submit messages as if they are search keys, because they are: a
teammate will find your work by `--search`, or not at all.
"""


# --- the per-generation prompt -------------------------------------------------

HEADER = """# Generation {generation} — you are {agent_id}

This run has {generations} generations, numbered 0 to {last}. Generation numbers
are recorded on every attempt, so cite this one as **{generation}** in your notes.

You have **{minutes} minutes** of wall clock before this generation closes. An
agent still working when it closes is stopped and contributes nothing that
generation, so budget for submitting rather than for finishing everything.

Read `CLAUDE.md` if you have not this session. Then work through the steps below
in order.
"""

FIRST_GENERATION = """## Step 1 — orient

Nothing has been graded yet: you are the first generation, and the leaderboard
is empty. Whatever you find, you are finding it independently of your teammates,
who are working right now with exactly as little information as you have.
{angle_block}
Start by reading the seed program and the contract in your prompt, decide where the time
actually goes before you decide what to change, then make your move.
"""

ANGLE = """
**Your assigned opening direction this generation:** {angle}

The other agents have been given different directions. This is deliberate: with
an empty leaderboard, agents reasoning from identical information land the same
first change, and a previous run spent a third of its entire budget discovering
one optimization six separate times. Follow your direction for this generation
even if another looks more promising — you will see everyone's results next
generation, and can go anywhere from there.
"""

LINEAGE = """## Step 1 — where you stand

Your lineage: **{lineage}**
{plateau_note}
Your own trajectory so far: {trajectory}

Everyone's position at the end of generation {previous}:

{population_table}

Your memory is at `{memory_file}` — **read it before you do anything else.**
Every other agent's memory is beside it, and reading one is how you judge
whether to inherit from them.
"""

CHOICE_FIRST = """## Step 2 — nothing to inherit yet

From the next generation on you will be able to adopt a teammate's commit instead
of building on your own. Not this one: nobody has produced anything yet. So this
generation is yours alone, and the only thing that carries forward from it is your
commit and your memory file.
"""

CHOICE_INHERIT = """## Step 2 — decide: mutate, or inherit

You may keep building on your own lineage (mutate), or adopt a teammate's commit
and build on that (inherit). Both are legitimate. The decision is yours.

You may inherit from any of these this generation:

{offers}

How to think about it:

1. **A plateau is the signal, not a low score.** If your lineage is still
   climbing, inheriting throws away a working direction.
2. **Read their memory first.** Their score is where it is because of what they
   ruled out. Adopting the code without the reasoning means re-deriving the
   reasoning, and that costs you the generation you were trying to save.
3. **If you inherit, say what you will do differently.** You are now one of
   several agents in the same basin. "Same design, hoping for a better roll" is
   not a plan; "their design plus the one thing their memory says they never
   tried" is.
4. **Inheriting costs your own lineage's position.** It is not free and it is
   not surrender. Price it.

To inherit: run `simple-evolve inherit <hash>` **as your first action, before
you edit anything** — it resets your worktree, so anything uncommitted is lost.
To mutate: do nothing and start working.
"""

CHOICE_MUTATE_ONLY = """## Step 2 — you are mutating this generation

Your lineage is in the stronger half of the population, so you have no
inheritance allowance: the strongest lineages are never abandoned by their own
agent. Build on what you have.

If your own lineage has stalled, that is a signal to change **direction within
it**, not to wait for permission to jump. Read `.claude/shared/SETTLED.md` and
the open questions in other agents' memory files, and pick the hardest idea that
nobody has actually built — the difference between "we measured that it does not
work" and "we agreed it looked expensive" is the difference between a closed
question and your next move.
"""

WORK = """## Step 3 — work, then submit exactly once

Iterate locally as much as you want; only `submit` costs you anything, and you
get one. Build a bench harness if you do not have one — a local measurement that
tracks the grader is worth more than a guess about the grader.

When you are ready: `simple-evolve submit -m "what changed and why"`. It returns
immediately. You will not see a score this session; it arrives in next
generation's prompt.
"""

CLOSE = """## Step 4 — write your memory, then stop

Append your entry to `{memory_file}` in the format `CLAUDE.md` gives, including
the **Ruled out** line. Then end your turn. Do not write a final summary or a
conclusion — there is no final, only the next generation.
"""

CONSOLIDATE = """## Also this generation: consolidate (you have the best score)

You are the highest-scoring agent, so the cross-agent synthesis falls to you.
Read every file in `.claude/shared/memory/` and `simple-evolve log -n 20`, then
rewrite `.claude/shared/SETTLED.md`:

1. **What is settled.** For any claim that two or more agents have evidence for,
   write: the claim, the attempt hashes supporting it, the mechanism you believe
   explains it, and the condition under which you expect it to stop holding.
2. **What is open.** Contradictions between agents' measurements, and techniques
   that have been speculated about but never built. Keep those two categories
   separate — "we decided it wouldn't work" is not a result, "we measured that
   it doesn't work" is.

Do not delete other agents' memory files or edit their contents. SETTLED.md is
yours to rewrite; their memory is not.
"""


def _fill(text: str, **values) -> str:
    """Substitute only the placeholders we know about.

    str.format would choke on the JSON and code fences in these prompts, so
    substitution is explicit.
    """
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def write_guide(worktree: Path, agent_id: str, config: Config, paths: Paths) -> Path:
    text = _fill(
        GUIDE,
        agent_id=agent_id,
        task_description=config.task.description.strip() or config.task.name,
        direction="lower is better" if config.task.minimize else "higher is better",
        agent_count=config.agents.count,
        memory_file=f".claude/shared/memory/{agent_id}.md",
    )
    target = worktree / "CLAUDE.md"
    target.write_text(text, encoding="utf-8")
    return target


def _score(attempt: Attempt | None) -> str:
    if attempt is None or attempt.score is None:
        return "—"
    return f"{attempt.score:.4f}"


def _population_table(paths: Paths, config: Config, agent_ids: list[str]) -> str:
    best = population.best_per_agent(paths, config.task.minimize)
    latest = store.latest_per_agent(paths)
    rows = [
        "| agent | best | latest | origin of latest | latest title |",
        "|---|---|---|---|---|",
    ]
    for agent_id in population.rank_agents(paths, agent_ids, config.task.minimize):
        recent = latest.get(agent_id)
        source = inherited_from(recent.origin) if recent else None
        origin = f"inherited from {source}" if source else ("mutated" if recent else "—")
        title = (recent.title[:64] if recent else "(no candidate yet)").replace("|", "/")
        rows.append(
            f"| {agent_id} | {_score(best.get(agent_id))} | {_score(recent)} | {origin} | {title} |"
        )
    return "\n".join(rows)


def _offers(paths: Paths, allowance: list[str]) -> str:
    lines = []
    for commit in allowance:
        attempt = store.read_attempt(paths, commit)
        if attempt is None:
            continue
        lines.append(
            f"- `{attempt.commit_hash[:8]}` — {attempt.agent_id} at {_score(attempt)} — "
            f"{attempt.title[:88]}\n"
            f"  (their memory: `.claude/shared/memory/{attempt.agent_id}.md`)"
        )
    return "\n".join(lines) if lines else "- (nothing available to inherit)"


def _trajectory(paths: Paths, agent_id: str) -> tuple[str, list[float | None]]:
    history = [a.score for a in store.agent_history(paths, agent_id) if a.status or a.graded]
    if not history:
        return "(nothing graded yet)", []
    shown = ", ".join("crashed" if s is None else f"{s:.3f}" for s in history[-8:])
    return shown, history


def build_prompt(
    paths: Paths,
    config: Config,
    agent_id: str,
    generation: int,
    allowance: list[str],
    agent_ids: list[str],
    consolidator: str | None,
) -> str:
    parts = [
        _fill(
            HEADER,
            generation=generation,
            generations=config.run.generations,
            last=config.run.generations - 1,
            agent_id=agent_id,
            minutes=config.run.generation_timeout // 60,
        )
    ]
    memory_file = f".claude/shared/memory/{agent_id}.md"

    if generation == 0:
        angles = config.agents.angles
        index = agent_ids.index(agent_id) if agent_id in agent_ids else 0
        angle_block = _fill(ANGLE, angle=angles[index]) if index < len(angles) else ""
        parts.append(_fill(FIRST_GENERATION, angle_block=angle_block))
        # Step 2 exists even here, so the numbering never skips: a gap reads as a
        # missing instruction the agent should go looking for.
        parts.append(CHOICE_FIRST)
    else:
        trajectory, history = _trajectory(paths, agent_id)
        streak = population.plateau_streak(history, config.task.minimize)
        best = population.best_per_agent(paths, config.task.minimize).get(agent_id)
        lineage = (
            f"{best.commit_hash[:8]} at {_score(best)} — {best.title[:72]}"
            if best
            else "nothing graded yet — your last generation produced no candidate"
        )
        plateau_note = (
            f"\n**No improvement for {streak} generations.**\n" if streak >= 2 else ""
        )
        parts.append(
            _fill(
                LINEAGE,
                lineage=lineage,
                plateau_note=plateau_note,
                trajectory=trajectory,
                previous=generation - 1,
                population_table=_population_table(paths, config, agent_ids),
                memory_file=memory_file,
            )
        )
        if allowance:
            parts.append(_fill(CHOICE_INHERIT, offers=_offers(paths, allowance)))
        else:
            parts.append(CHOICE_MUTATE_ONLY)

    parts.append(WORK)
    if consolidator == agent_id:
        parts.append(CONSOLIDATE)
    parts.append(_fill(CLOSE, memory_file=memory_file))
    return "\n".join(parts)
