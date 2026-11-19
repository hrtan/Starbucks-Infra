"""Phase 0: the executor's git ownership and score semantics.

The bayes executor reuses one worktree across candidates. Two bugs used to make
that unsafe: ``_reset`` rewrote only the working tree (leaving HEAD on the last
candidate, so the next commit's real parent disagreed with ``Attempt.parent_hash``),
and a missing score was rewritten to ``0.0``. These tests pin the fixes: a real
git parent that matches the attempt record, a stable ``refs/attempts/<sha>`` that
survives a branch reset *and* ``git gc``, a plan file that never enters a commit,
and a ``None`` score that stays ``None``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from bayes.adapters import SimpleEvolveExecutor
from bayes.engine import is_comparable_measurement
from bayes.plans import Plan, PlanStore, plan_id
from simpleevolve import grading, store
from simpleevolve.config import load_config
from simpleevolve.store import Paths
from simpleevolve.types import Attempt
from simpleevolve.workspace import create_run

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
EXAMPLE = EXAMPLES / "prime_speedup"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def _edit_agent(prompt, *, cwd, model, **kwargs):
    """A fake implement agent: append a marker so the commit is non-empty."""
    (Path(cwd) / "solve.py").open("a", encoding="utf-8").write(f"\n# {model}\n")
    return "done"


def _grade_stub(paths, config, attempt):
    attempt.score = 2.0
    attempt.status = "improved"
    return attempt


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    config, task_dir = load_config(
        EXAMPLE / "task.yaml", [f"run.run_dir={tmp_path}", "agents.count=1"]
    )
    paths = create_run(config, task_dir)
    plan_store = PlanStore(paths.shared / "bayes_plans")
    monkeypatch.setattr(grading, "grade_one", _grade_stub)
    executor = SimpleEvolveExecutor(
        paths, config, task_dir, plan_store, run_claude=_edit_agent
    )
    return paths, plan_store, executor


def _git_parent(repo: Path, commit: str) -> str:
    parents = _git(repo, "log", "--format=%P", "-n", "1", commit).split()
    return parents[0] if parents else ""


def test_candidate_commits_have_a_real_git_parent(rig):
    paths, plan_store, executor = rig
    seed = _git(paths.repo, "rev-parse", "HEAD")

    first = executor(Plan(text="candidate one"))
    assert first.commit_hash != seed
    assert _git_parent(paths.repo, first.commit_hash) == seed
    assert store.read_attempt(paths, first.commit_hash).parent_hash == seed

    # A child that names the first candidate as parent must actually be git-
    # parented on its commit, not on the seed the branch happened to sit at.
    plan_store.save(Plan(text="candidate one", commit_hash=first.commit_hash))
    second = executor(Plan(text="candidate two", parent_ids=[plan_id("candidate one")]))
    assert _git_parent(paths.repo, second.commit_hash) == first.commit_hash
    assert store.read_attempt(paths, second.commit_hash).parent_hash == first.commit_hash


def test_each_candidate_gets_a_stable_refs_attempts_ref(rig):
    _, _, executor = rig
    result = executor(Plan(text="candidate X"))
    assert result.commit_hash
    # A stable, permanent ref, resolvable from the shared repo.
    assert _git(executor.worktree, "rev-parse", f"refs/attempts/{result.commit_hash}") == result.commit_hash


def test_orphaned_commits_survive_gc_via_refs(rig):
    paths, plan_store, executor = rig
    one = executor(Plan(text="gc one")).commit_hash
    plan_store.save(Plan(text="gc one", commit_hash=one))
    two = executor(Plan(text="gc two", parent_ids=[plan_id("gc one")])).commit_hash
    # A third candidate that starts fresh from the seed resets the branch away
    # from `one` and `two`, orphaning both.
    executor(Plan(text="gc three"))

    _git(paths.repo, "reflog", "expire", "--expire=now", "--all")
    _git(paths.repo, "gc", "--prune=now", "--quiet")
    assert subprocess.run(
        ["git", "cat-file", "-e", one], cwd=paths.repo, capture_output=True
    ).returncode == 0
    assert subprocess.run(
        ["git", "cat-file", "-e", two], cwd=paths.repo, capture_output=True
    ).returncode == 0
    # And their lineage is intact: the ref still points at the same object.
    assert _git(paths.repo, "rev-parse", f"refs/attempts/{one}") == one


def test_plan_file_never_enters_a_commit(rig):
    _, _, executor = rig
    result = executor(Plan(text="do not commit me"))
    tree = _git(executor.worktree, "ls-tree", "-r", "--name-only", result.commit_hash)
    assert ".bayes_plan.md" not in tree.splitlines()


def test_no_score_stays_none(rig):
    """A missing score must not be rewritten into a comparable 0.0."""
    _, _, executor = rig
    graded = Attempt(
        commit_hash="a" * 40,
        agent_id="bayes-0",
        title="crashed candidate",
        status="crashed",
        score=None,
    )
    result = executor._result("a" * 40, graded)
    assert result.score is None
    assert result.status == "crashed"
    assert is_comparable_measurement(result) is False