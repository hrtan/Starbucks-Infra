"""Grading, run by the orchestrator between generations.

Serialization is still the feature: scores on the tasks this is built for are
wall-clock measurements, so two graders at once would contend for CPU and
mis-score both attempts. The generational barrier makes that guarantee much
stronger than a serialized queue could. Under the old asynchronous design the
grader was the only thing not running concurrently — every *agent* was still
working, running its own local benchmarks, while a commit was being measured.
A prior run's journal recorded exactly that suspicion as an open question
("grader cold 29.9 vs local 22.7") and named the other agents' unserialised
benchmarks as a candidate cause. Here nothing else is running at all.

That is also why this is a plain function call and no longer a daemon: there is
no queue to drain concurrently, so there is no process to supervise, no pid file
to reconcile, and no failure mode where a dead grader leaves every agent
blocked forever.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from . import store
from .config import Config
from .grader import grade_commit
from .store import Paths
from .types import BASELINE, CRASHED, IMPROVED, REGRESSED, TIMEOUT, Attempt

logger = logging.getLogger(__name__)


def _add_checkout(repo: Path, commit: str, dest: Path) -> None:
    """A detached worktree at the commit under test.

    No retry loop: the old one existed because an agent could be committing in
    its own worktree while the daemon added this one, which could transiently
    fail to lock a ref. Grading now happens only when every agent has exited, so
    that race cannot occur.
    """
    _remove_checkout(repo, dest)
    proc = subprocess.run(
        ["git", "worktree", "add", "--detach", str(dest), commit],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {proc.stderr.strip()}")


def _remove_checkout(repo: Path, dest: Path) -> None:
    if dest.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(dest)],
            cwd=repo,
            capture_output=True,
        )
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    subprocess.run(["git", "worktree", "prune"], cwd=repo, capture_output=True)


def _status_for(paths: Paths, attempt: Attempt, score: float, minimize: bool,
                margin: float = 0.0) -> str:
    """Improved / baseline / regressed, judged against the tree this came from.

    The parent commit, not the agent's own history. Under inheritance an agent's
    previous attempt may sit on a lineage it has since abandoned, and comparing
    against that would report `regressed` to an agent that in fact improved on
    the commit it started this generation from. A parent with no attempt record
    is the seed, so there is nothing to regress against.

    ``margin`` (``spec.promotion_margin``) is the band inside which a change is
    not readable: such a result is ``baseline``, not a win or a loss, so the
    labels the search learns from are not coin flips.
    """
    parent = store.read_attempt(paths, attempt.parent_hash) if attempt.parent_hash else None
    if parent is None or parent.score is None:
        return IMPROVED
    if score == parent.score:
        return BASELINE
    if margin > 0 and parent.score and abs(score / parent.score - 1.0) < margin:
        return BASELINE
    better = score < parent.score if minimize else score > parent.score
    return IMPROVED if better else REGRESSED


def grade_one(paths: Paths, config: Config, attempt: Attempt) -> Attempt:
    checkout = paths.checkouts / attempt.commit_hash
    eval_logs = paths.eval_logs / attempt.commit_hash[:8]
    status, score, feedback = CRASHED, None, ""
    metadata = dict(attempt.metadata)
    try:
        _add_checkout(paths.repo, attempt.commit_hash, checkout)
        result = grade_commit(
            grader_python=paths.grader_python,
            entrypoint=config.grader.entrypoint,
            codebase_path=checkout,
            private_dir=paths.private,
            eval_logs_dir=eval_logs,
            args=config.grader.args,
            timeout=config.grader.timeout,
        )
        score = float(result["score"])
        feedback = result.get("feedback", "")
        metadata.update(result.get("metadata") or {})
        status = _status_for(paths, attempt, score, config.task.minimize,
                             config.spec.promotion_margin)
    except subprocess.TimeoutExpired:
        status, feedback = TIMEOUT, f"grader exceeded {config.grader.timeout}s"
    except Exception as exc:
        status, feedback = CRASHED, f"grader error: {exc}"
        logger.exception("grading %s failed", attempt.commit_hash[:8])
    finally:
        _remove_checkout(paths.repo, checkout)

    if eval_logs.is_dir() and any(eval_logs.iterdir()):
        feedback += f"\n(diagnostics written to .claude/shared/eval_logs/{eval_logs.name}/)"

    attempt.score = score
    attempt.status = status
    attempt.feedback = feedback.strip()
    attempt.metadata = metadata
    # timestamp is deliberately not restamped: it is the submission order, and
    # rewriting it here would reorder the generation's history.
    store.write_attempt(paths, attempt)
    logger.info(
        "graded %s by %s -> %s (%s)",
        attempt.commit_hash[:8],
        attempt.agent_id,
        "None" if score is None else f"{score:.4f}",
        status,
    )
    return attempt


def grade_generation(paths: Paths, config: Config, generation: int) -> list[Attempt]:
    """Every candidate this generation produced, one at a time, machine idle."""
    paths.checkouts.mkdir(parents=True, exist_ok=True)
    queue = store.ungraded(paths, generation)
    if not queue:
        logger.warning("generation %d produced no candidates to grade", generation)
    return [grade_one(paths, config, attempt) for attempt in queue]
