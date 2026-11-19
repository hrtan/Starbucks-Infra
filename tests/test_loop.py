"""Exercise the run's building blocks with the agent replaced by direct calls.

The one thing these tests cannot cover is whether a real `claude` process makes
good decisions. Everything between "an agent edited a file" and "a score is on
the leaderboard" is covered here; the generational loop itself is in
test_generation.py.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from simpleevolve import population, store
from simpleevolve.config import load_config
from simpleevolve.grading import grade_one
from simpleevolve.prompts import build_prompt, write_guide
from simpleevolve.store import Paths
from simpleevolve.types import Attempt
from simpleevolve.workspace import create_run, create_worktree, find_run

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "prime_speedup"

# A sieve: ~40x the naive seed at n=2000, so the improvement assertion below has
# real headroom. A sqrt-bounded trial division only reaches ~2.6x, because the
# `p <= limit` filter still walks the whole list.
FASTER = """
def run(n):
    if n <= 0:
        return []
    limit = 16
    while True:
        sieve = bytearray([1]) * (limit + 1)
        sieve[0:2] = b"\\x00\\x00"
        for p in range(2, int(limit ** 0.5) + 1):
            if sieve[p]:
                sieve[p * p :: p] = bytearray(len(sieve[p * p :: p]))
        primes = [i for i, is_prime in enumerate(sieve) if is_prime]
        if len(primes) >= n:
            return primes[:n]
        limit *= 2
"""

WRONG = "def run(n):\n    return [2] * n\n"


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    config, task_dir = load_config(
        EXAMPLE / "task.yaml",
        [f"run.run_dir={tmp_path_factory.mktemp('run')}", "agents.count=1"],
    )
    paths = create_run(config, task_dir)
    return paths, config, task_dir


def _submit(paths: Paths, worktree: Path, agent_id: str, title: str, generation: int = 0):
    subprocess.run(["git", "add", "-A"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-q", "-m", title], cwd=worktree, check=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=worktree, capture_output=True, text=True, check=True
    ).stdout.strip()
    parent = subprocess.run(
        ["git", "log", "--format=%P", "-n", "1", commit],
        cwd=worktree,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    attempt = Attempt(
        commit_hash=commit,
        agent_id=agent_id,
        title=title,
        generation=generation,
        parent_hash=parent[0] if parent else "",
    )
    store.write_attempt(paths, attempt)
    return attempt


def test_run_layout(run_dir):
    paths, _, _ = run_dir
    assert (paths.repo / "solve.py").exists()
    assert (paths.private / "taskdata" / "reference.json").exists()
    assert paths.grader_python.exists()
    # The answer key must not be reachable from the agent-visible tree.
    assert paths.private not in paths.shared.parents
    assert not (paths.shared / "taskdata").exists()
    # Memory is per-agent and lives in the shared tree, so teammates can read it.
    assert paths.memory.is_dir()
    assert paths.memory.parent == paths.shared


def test_worktree_is_agent_ready(run_dir):
    paths, config, task_dir = run_dir
    worktree = create_worktree(paths, "agent-1", config, task_dir)
    settings = json.loads((worktree / ".claude" / "settings.local.json").read_text())
    allow, deny = settings["permissions"]["allow"], settings["permissions"]["deny"]
    assert "Bash(git *)" in deny
    assert f"Read({paths.private}/**)" in deny
    # An agent must be able to write its own memory without a prompt; nothing
    # invites it to write a teammate's. The rule is Edit(...), which the CLI
    # matches for every file-editing tool — a Write(path) rule matches none of
    # them and is rejected at startup.
    assert f"Edit({paths.memory_file('agent-1')})" in allow
    assert not any(entry.startswith("Write(") for entry in allow)
    assert f"Edit({paths.settled})" in allow
    assert not any("agent-2.md" in entry for entry in allow)
    assert (worktree / ".claude" / "shared").resolve() == paths.shared
    # The grader is NOT linked in, and this is the point rather than an
    # omission: it used to be, and the prompts told the agent to read it
    # first. Handing the scoring code to the thing being scored invites
    # tailoring to the measurement. What a candidate legitimately needs --
    # the tier, what it holds invariant, the facts fixed at compile time --
    # is rendered into its prompt instead.
    assert not (worktree / ".claude" / "grader").exists()
    assert not (worktree / ".claude" / "grader").is_symlink()
    # Framework files are excluded via info/exclude, so they never show up as
    # staged changes and never land in a submitted commit.
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=worktree, capture_output=True, text=True
    ).stdout
    assert dirty.strip() == "", dirty
    found_paths, found_agent = find_run(worktree)
    assert found_agent == "agent-1"
    assert found_paths.run_dir == paths.run_dir


def test_grades_seed_then_improvement_then_rejects_wrong_answer(run_dir):
    paths, config, task_dir = run_dir
    worktree = create_worktree(paths, "agent-1", config, task_dir)

    (worktree / "note.txt").write_text("baseline eval\n")
    seed = grade_one(paths, config, _submit(paths, worktree, "agent-1", "seed baseline"))
    # The seed IS the reference implementation, so the ratio is ~1 by design.
    assert seed.status == "improved"
    assert 0.5 < seed.score < 2.0, seed.feedback

    (worktree / "solve.py").write_text(FASTER)
    fast = grade_one(paths, config, _submit(paths, worktree, "agent-1", "sqrt bound"))
    assert fast.status == "improved"
    assert fast.score > seed.score * 2, fast.feedback
    assert (paths.eval_logs / fast.commit_hash[:8] / "timing.json").exists()

    (worktree / "solve.py").write_text(WRONG)
    wrong = grade_one(paths, config, _submit(paths, worktree, "agent-1", "return garbage"))
    assert wrong.score == 0.0
    assert "wrong output" in wrong.feedback
    # A zero is a regression against the parent it was built on, not against
    # some other agent's high-water mark.
    assert wrong.status == "regressed"

    # Nothing the grader did may leave a checkout behind.
    assert not any(paths.checkouts.iterdir())

    board = store.leaderboard(paths, minimize=False)
    assert [a.commit_hash for a in board][0] == fast.commit_hash
    assert store.best_attempt(paths, minimize=False).commit_hash == fast.commit_hash
    assert store.search_attempts(paths, "sqrt")[0].commit_hash == fast.commit_hash
    assert store.ungraded(paths, generation=0) == []


def test_grader_crash_is_recorded_not_raised(run_dir):
    paths, config, task_dir = run_dir
    worktree = create_worktree(paths, "agent-1", config, task_dir)
    (worktree / "solve.py").write_text("import nonexistent_module_xyz\n")
    crashed = grade_one(paths, config, _submit(paths, worktree, "agent-1", "broken import"))
    # A program that cannot even be imported is a 0, not a dead run.
    assert crashed.score == 0.0
    assert "crashed" in crashed.feedback


def test_atomic_write_leaves_no_partial_file(run_dir):
    paths, _, _ = run_dir
    attempt = Attempt(commit_hash="deadbeef" * 5, agent_id="agent-1", title="x")
    store.write_attempt(paths, attempt)
    attempt.score = 1.5
    attempt.status = "improved"
    store.write_attempt(paths, attempt)
    assert store.read_attempt(paths, attempt.commit_hash).score == 1.5
    assert not list(paths.attempts.glob("*.tmp"))


def test_ungraded_is_the_absence_of_a_terminal_status(run_dir):
    """Graded means a terminal verdict has been reached, not that a number exists.

    A crashed attempt has no score yet must still leave the grading queue; a
    number with no terminal status is the inverse failure and must stay queued.
    """
    paths, _, _ = run_dir
    attempt = Attempt(commit_hash="f" * 40, agent_id="agent-9", title="queued", generation=7)
    store.write_attempt(paths, attempt)
    assert [a.commit_hash for a in store.ungraded(paths, 7)] == ["f" * 40]

    # A terminal failure carries no score but still counts as graded: it leaves
    # the queue and is never re-graded, and never enters the leaderboard.
    attempt.status = "crashed"
    store.write_attempt(paths, attempt)
    assert store.ungraded(paths, 7) == []
    restored = store.read_attempt(paths, "f" * 40)
    assert restored.graded
    assert not restored.comparable

    # A score with no terminal status is not graded: it stays on the queue.
    ghost = Attempt(
        commit_hash="e" * 40, agent_id="agent-9", title="score-only", generation=7, score=0.1
    )
    store.write_attempt(paths, ghost)
    assert [a.commit_hash for a in store.ungraded(paths, 7)] == ["e" * 40]


def test_plateau_streak_anchors_on_running_best():
    assert population.plateau_streak([1.0, 2.0, 3.0], minimize=False) == 0
    # A sawtooth that never exceeds its own high water mark is a plateau.
    assert population.plateau_streak([3.0, 1.0, 2.9, 1.0, 2.5], minimize=False) == 4
    # A crashed attempt is a lost generation: it extends the streak, it is not a
    # new best.
    assert population.plateau_streak([2.0, None, None], minimize=False) == 2
    assert population.plateau_streak([3.0, 2.0, 1.0], minimize=True) == 0
    assert population.plateau_streak([1.0, 2.0, 3.0], minimize=True) == 2


def test_prompts_have_no_unfilled_placeholders(run_dir, tmp_path):
    """A placeholder that survives is shipped to the agent literally."""
    paths, config, task_dir = run_dir
    worktree = create_worktree(paths, "agent-1", config, task_dir)
    guide = write_guide(worktree, "agent-1", config, paths).read_text()
    assert not re.search(r"\{[a-z_]+\}", guide), guide

    agent_ids = ["agent-1", "agent-2"]
    best = store.best_attempt(paths, config.task.minimize)
    for generation in (0, 1, 3):
        for allowance in ([], [best.commit_hash] if best else []):
            for consolidator in (None, "agent-1"):
                prompt = build_prompt(
                    paths, config, "agent-1", generation, allowance, agent_ids, consolidator
                )
                assert not re.search(r"\{[a-z_]+\}", prompt), prompt
                # Contiguous step numbers in every variant. A gap (generation 0
                # once had no Step 2) reads as an instruction the agent lost.
                steps = [int(m) for m in re.findall(r"^## Step (\d)", prompt, re.M)]
                assert steps == [1, 2, 3, 4], (generation, allowance, consolidator, steps)


def test_generation_0_prompt_carries_the_assigned_angle(run_dir):
    paths, config, task_dir = run_dir
    agent_ids = ["agent-1", "agent-2"]
    first = build_prompt(paths, config, "agent-1", 0, [], agent_ids, None)
    second = build_prompt(paths, config, "agent-2", 0, [], agent_ids, None)
    # Two agents in generation 0 must not be handed the same opening direction:
    # that is the entire point of the angles list.
    assert config.agents.angles[0] in first
    assert config.agents.angles[1] in second
    assert config.agents.angles[1] not in first
