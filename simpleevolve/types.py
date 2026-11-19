"""The single record type the whole system passes around."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime

# --- Canonical status enum ----------------------------------------------------
#
# One set of statuses for the whole system, so a flag can never disagree with a
# number and no module can invent an alias like "executed" or "crash". The
# proposal-stage statuses describe a candidate that has not been measured yet;
# the measured statuses are the only ones that can carry a comparable score; the
# failed statuses are terminal but not comparable.
PROPOSED = "proposed"
SCREENED_OUT = "screened_out"
IMPLEMENTATION_FAILED = "implementation_failed"

# Measured terminal statuses: a comparable end-to-end result.
IMPROVED = "improved"
BASELINE = "baseline"
REGRESSED = "regressed"

# Failed terminal statuses: no comparable measurement.
CRASHED = "crashed"
TIMEOUT = "timeout"
INCORRECT = "incorrect"
NO_SCORE = "no_score"

MEASURED_STATUSES = frozenset({IMPROVED, BASELINE, REGRESSED})
FAILED_STATUSES = frozenset({CRASHED, TIMEOUT, INCORRECT, NO_SCORE})
TERMINAL_STATUSES = MEASURED_STATUSES | FAILED_STATUSES
PROPOSAL_STATUSES = frozenset({PROPOSED, SCREENED_OUT, IMPLEMENTATION_FAILED})

# How an individual arrived at the tree it submitted.
MUTATE = "mutate"
_INHERIT = "inherit:"


def inherited_from(origin: str) -> str | None:
    """The agent an attempt's starting point came from, or None if it mutated."""
    return origin[len(_INHERIT) :] if origin.startswith(_INHERIT) else None


def inherit_origin(agent_id: str) -> str:
    return f"{_INHERIT}{agent_id}"


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class Attempt:
    commit_hash: str
    agent_id: str
    title: str
    # Which generation produced this. The whole run is sliced by it: allowances,
    # the population table an agent is shown, and the grading queue.
    generation: int = 0
    # `mutate`, or `inherit:<agent-id>`. Derived once at submit time from who
    # owns `parent_hash` — the commit you built on is the commit you started
    # from — and then stored, so no reader has to re-derive it.
    origin: str = MUTATE
    timestamp: str = field(default_factory=utcnow)
    status: str = ""
    parent_hash: str = ""
    score: float | None = None
    feedback: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def graded(self) -> bool:
        """True once grading has produced a *terminal* verdict.

        This is deliberately not ``score is not None``. A crashed or timed-out
        attempt has no numeric score but has still been evaluated; treating it as
        ungraded would put a finished failure back on the grading queue.
        """
        return self.status in TERMINAL_STATUSES

    @property
    def comparable(self) -> bool:
        """True when this attempt can enter the leaderboard and any surrogate.

        Only measured terminal statuses with a finite numeric score qualify. A
        crashed/timeout attempt is ``graded`` but not ``comparable``.
        """
        return self.status in MEASURED_STATUSES and self.score is not None and math.isfinite(self.score)

    def to_dict(self) -> dict:
        return {
            "commit_hash": self.commit_hash,
            "agent_id": self.agent_id,
            "title": self.title,
            "generation": self.generation,
            "origin": self.origin,
            "timestamp": self.timestamp,
            "status": self.status,
            "parent_hash": self.parent_hash,
            "score": self.score,
            "feedback": self.feedback,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Attempt:
        return cls(
            commit_hash=d["commit_hash"],
            agent_id=d.get("agent_id", "?"),
            title=d.get("title", ""),
            generation=d.get("generation", 0),
            origin=d.get("origin", MUTATE),
            timestamp=d.get("timestamp", ""),
            status=d.get("status", ""),
            parent_hash=d.get("parent_hash", ""),
            score=d.get("score"),
            feedback=d.get("feedback", ""),
            metadata=d.get("metadata") or {},
        )
