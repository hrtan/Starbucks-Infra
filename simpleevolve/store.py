"""All reads and writes of shared run state.

Writes are still atomic — temp file plus ``os.replace`` — but the reason is
narrower than it used to be. The orchestrator only writes scores between
generations, while no agent is running, so there is no longer a writer racing a
writer. What remains is a reader racing a writer: agent A runs ``submit`` (which
writes an attempt record) while agent B is reading the leaderboard in the same
directory. Atomic replace is what lets B's read be a plain read with no lock.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .types import Attempt


class Paths:
    """The on-disk layout of one run.

    ``shared`` is symlinked into every agent worktree; ``private`` is the one
    subtree agents are denied. They are siblings rather than nested so that
    granting the agent the whole shared tree cannot accidentally grant the
    answer key.
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir).resolve()
        self.shared = self.run_dir / "shared"
        self.private = self.run_dir / "private"
        self.repo = self.run_dir / "repo"
        # Where agents actually work. Normally inside the run, but a run
        # whose tree the agent's uid cannot traverse must put them
        # somewhere it can -- the secrets stay behind on the unreachable
        # side, which is the whole point. Persisted like task_dir so any
        # Paths(run_dir) recovers the same answer.
        self.agents_root_file = self.run_dir / "agents_root"
        self.agents = self.run_dir / "agents"
        try:
            moved = self.agents_root_file.read_text(encoding="utf-8").strip()
            if moved:
                self.agents = Path(moved)
                # The repo travels with the worktrees. A linked git worktree
                # holds only a `.git` FILE pointing back at
                # <repo>/.git/worktrees/<name>; leaving the repo behind in an
                # unreachable run directory left the agent with a worktree it
                # could write but on which no git command worked at all --
                # measured: `fatal: not a git repository`.
                self.repo = Path(moved) / "repo"
        except OSError:
            pass
        self.attempts = self.shared / "attempts"
        self.logs = self.shared / "logs"
        self.eval_logs = self.shared / "eval_logs"
        # Infra-mode artifacts. Large objects (traces, runtime states, code
        # diffs) live here and are only *referenced* by id from a Plan/Attempt,
        # never embedded into the per-plan JSON.
        self.traces = self.shared / "traces"
        self.runtime_states = self.shared / "runtime_states"
        self.transitions = self.shared / "transitions"
        self.judgments = self.shared / "judgments"
        # One file per agent, owned by that agent, readable by all. With a fresh
        # session every generation this is the agent's only continuity, and the
        # only way one agent can judge another well enough to inherit from it.
        self.memory = self.shared / "memory"
        self.settled = self.shared / "SETTLED.md"
        # Written by the orchestrator, read by `simple-evolve inherit`. Deciding
        # the allowance up front is what removes the need for a claim protocol.
        self.allowance = self.shared / "allowance"
        self.config_file = self.run_dir / "config.yaml"
        self.task_dir_file = self.run_dir / "task_dir"
        self.grader_venv = self.private / "grader_venv"
        self.checkouts = self.private / "checkouts"
        self.stop_file = self.run_dir / "STOP"
        # Which generation is running. The orchestrator writes it; `submit` and
        # `inherit` read it, so neither has to be told on the command line and
        # neither can disagree with the orchestrator about which one it is in.
        self.generation_file = self.run_dir / "generation"

    @property
    def grader_python(self) -> Path:
        return self.grader_venv / "bin" / "python"

    def worktree(self, agent_id: str) -> Path:
        return self.agents / agent_id

    def memory_file(self, agent_id: str) -> Path:
        return self.memory / f"{agent_id}.md"

    def allowance_file(self, generation: int, agent_id: str) -> Path:
        return self.allowance / str(generation) / f"{agent_id}.json"

    def relocate_agents(self, root: Path | str) -> Path:
        """Move where worktrees and the repo live, for this and later readers.

        The directory name carries a digest of the run's own path, not just
        its name. The shared root is per-machine, so two runs both called
        "run" -- the default -- landed in the same place and the second one
        inherited the first one's worktrees, `.git` pointer and all.
        Measured: a worktree from a deleted run was silently reused.
        """
        import hashlib
        import shutil
        tag = hashlib.sha1(str(self.run_dir).encode()).hexdigest()[:8]
        root = Path(root).resolve() / f"{self.run_dir.name}-{tag}"
        root.mkdir(parents=True, exist_ok=True)
        # World-traversable, not world-readable: a non-root agent has to
        # reach its own worktree, and nothing here is secret anyway.
        root.chmod(0o711)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.agents_root_file.write_text(str(root), encoding="utf-8")
        self.agents = root

        moved_repo = root / "repo"
        old_repo = self.run_dir / "repo"
        if not moved_repo.exists() and old_repo.exists():
            shutil.move(str(old_repo), str(moved_repo))
        if moved_repo.exists():
            moved_repo.chmod(0o755)
        self.repo = moved_repo
        return root

    def task_dir(self) -> Path:
        return Path(self.task_dir_file.read_text(encoding="utf-8").strip())

    def current_generation(self) -> int:
        try:
            return int(self.generation_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return 0


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_attempt(paths: Paths, attempt: Attempt) -> Path:
    target = paths.attempts / f"{attempt.commit_hash}.json"
    _atomic_write(target, json.dumps(attempt.to_dict(), indent=2))
    return target


def read_attempt(paths: Paths, commit_hash: str) -> Attempt | None:
    path = paths.attempts / f"{commit_hash}.json"
    try:
        return Attempt.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, KeyError):
        return None


def all_attempts(paths: Paths) -> list[Attempt]:
    """Every attempt, oldest first. Unreadable files are skipped, not fatal:
    a file caught mid-rename by a directory scan is a normal transient."""
    out = []
    if not paths.attempts.is_dir():
        return out
    for path in paths.attempts.glob("*.json"):
        try:
            out.append(Attempt.from_dict(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    out.sort(key=lambda a: a.timestamp)
    return out


def scored_attempts(paths: Paths) -> list[Attempt]:
    """Attempts that can be ranked — terminal *and* with a numeric score.

    A crashed or timed-out attempt is ``graded`` (it has a terminal verdict) but
    has no score, so it is excluded here and therefore never reaches the
    leaderboard or a fitted surrogate.
    """
    return [a for a in all_attempts(paths) if a.comparable]


def generation_attempts(paths: Paths, generation: int) -> list[Attempt]:
    return [a for a in all_attempts(paths) if a.generation == generation]


def ungraded(paths: Paths, generation: int) -> list[Attempt]:
    """This generation's grading queue, in submission order.

    Order matters even though nothing is racing: it is the order the scores will
    be reported in, and reproducing a run means reproducing it.
    """
    return [a for a in generation_attempts(paths, generation) if not a.graded]


def latest_per_agent(paths: Paths) -> dict[str, Attempt]:
    """Each agent's most recent graded attempt — i.e. where its lineage stands."""
    out: dict[str, Attempt] = {}
    for attempt in scored_attempts(paths):
        out[attempt.agent_id] = attempt
    return out


def agent_history(paths: Paths, agent_id: str) -> list[Attempt]:
    return [a for a in all_attempts(paths) if a.agent_id == agent_id]


def leaderboard(paths: Paths, minimize: bool, limit: int = 20) -> list[Attempt]:
    ranked = sorted(scored_attempts(paths), key=lambda a: a.score, reverse=not minimize)
    return ranked[:limit]


def best_attempt(paths: Paths, minimize: bool) -> Attempt | None:
    ranked = leaderboard(paths, minimize, limit=1)
    return ranked[0] if ranked else None


def search_attempts(paths: Paths, keyword: str) -> list[Attempt]:
    kw = keyword.lower()
    return [
        a
        for a in all_attempts(paths)
        if kw in a.title.lower() or kw in a.feedback.lower() or kw in a.commit_hash
    ]
