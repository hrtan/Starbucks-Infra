"""Selection: who is allowed to inherit from whom, and who has stalled.

The one genuinely new concept in the generational design. Everything here is a
pure function of the attempt store, computed by the orchestrator before a
generation starts — which is what lets inheritance need no claim protocol, no
lock, and no coordination between the agents that are about to run.

The rule: rank agents by the best score their own lineage has produced. The top
half may only mutate; the bottom half is additionally offered the top half's
best commits and may adopt one. Two consequences worth stating:

- **Elitism falls out of it.** The strongest lineages are never abandoned by
  their own agent, because that agent is not allowed to inherit.
- **The same-parent cap falls out of it too.** There are only ceil(N/2)
  challengers, so at most ceil(N/2) agents can converge on any one parent — the
  cap is structural rather than enforced, so nothing has to be checked at
  runtime. A prior run showed two agents converging to an identical design with
  no inheritance mechanism at all; an unbounded inherit button would only make
  that faster.
"""

from __future__ import annotations

import math

from . import store
from .store import Paths
from .types import Attempt

# A score must beat the running best by more than this to count as improvement.
# Without it, measurement noise alone resets a plateau streak forever on any
# task whose score is a timing.
EPSILON = 1e-9


def best_per_agent(paths: Paths, minimize: bool) -> dict[str, Attempt]:
    """The best graded attempt each agent has produced.

    An agent's lineage is worth what its best commit is worth, not what its most
    recent one is worth: an agent whose last change regressed should still be
    inherited from at its high-water mark.
    """
    out: dict[str, Attempt] = {}
    for attempt in store.scored_attempts(paths):
        current = out.get(attempt.agent_id)
        if current is None:
            out[attempt.agent_id] = attempt
            continue
        better = attempt.score < current.score if minimize else attempt.score > current.score
        if better:
            out[attempt.agent_id] = attempt
    return out


def rank_agents(paths: Paths, agent_ids: list[str], minimize: bool) -> list[str]:
    """Agent ids best first. An agent with no graded attempt ranks last.

    Ties break on agent id so the ordering — and therefore every allowance
    derived from it — is reproducible across identical runs.
    """
    best = best_per_agent(paths, minimize)

    def key(agent_id: str):
        attempt = best.get(agent_id)
        if attempt is None:
            return (1, 0.0, agent_id)
        score = attempt.score if minimize else -attempt.score
        return (0, score, agent_id)

    return sorted(agent_ids, key=key)


def compute_allowances(
    paths: Paths, agent_ids: list[str], minimize: bool
) -> dict[str, list[str]]:
    """Which commits each agent may inherit from this generation.

    An empty list means "mutate from your own lineage" — which is also what an
    agent gets by simply never calling `inherit`.
    """
    ranked = rank_agents(paths, agent_ids, minimize)
    elite_count = math.ceil(len(ranked) / 2)
    elite, challengers = ranked[:elite_count], ranked[elite_count:]
    best = best_per_agent(paths, minimize)
    # Only elites that have actually produced something can be inherited from,
    # which is why generation 0 hands out no allowances at all.
    offers = [best[a].commit_hash for a in elite if a in best]
    return {a: (list(offers) if a in challengers else []) for a in agent_ids}


def plateau_streak(history: list[float | None], minimize: bool) -> int:
    """How many of the most recent attempts failed to beat the best before them.

    Anchored on the running best rather than on the previous score, so a
    sawtooth that oscillates without ever exceeding its own high water mark
    still counts as a plateau. A crashed attempt (None) extends the streak
    without moving the anchor — it is a lost generation, not a new best.
    """
    streak = 0
    best: float | None = None
    for score in history:
        if score is None:
            streak += 1
            continue
        improved = best is None or (score < best - EPSILON if minimize else score > best + EPSILON)
        if improved:
            best = score
            streak = 0
        else:
            streak += 1
    return streak
