"""Drive the generation loop with `claude` replaced by a script.

The fake agent is a real subprocess that sleeps, edits, and runs the real
`simple-evolve submit`. That matters for the property this file exists to check:
a barrier is only a barrier if grading genuinely cannot start while a process is
still alive, and a test that called the agent inline would prove nothing about
it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from simpleevolve import cli, population, store
from simpleevolve import generation as generation_mod
from simpleevolve.config import load_config
from simpleevolve.generation import Handle, Run
from simpleevolve.store import Paths
from simpleevolve.types import Attempt, inherited_from
from simpleevolve.workspace import create_run

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "prime_speedup"

FAKE_AGENT = '''
"""Stand-in for `claude`: sleep, edit, submit, append memory, exit."""
import pathlib
import subprocess
import sys
import time

delay, title = float(sys.argv[1]), sys.argv[2]
marker, memory = pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])

time.sleep(delay)

program = pathlib.Path("solve.py")
program.write_text(program.read_text() + f"\\n# {title}\\n")

subprocess.run(
    [sys.executable, "-m", "simpleevolve.cli", "submit", "-m", title],
    check=True,
)

with memory.open("a", encoding="utf-8") as f:
    f.write(f"\\n## {title}\\n- Ruled out: nothing, I am a test fixture.\\n")

# Written last, and only on the happy path: the barrier assertion compares
# against it, so it must mean "this agent is done".
marker.write_text(str(time.time()), encoding="utf-8")
'''


def _make_run(run_dir: Path, **overrides):
    args = [f"run.run_dir={run_dir}", "run.poll_seconds=0.1", "run.generation_timeout=120"]
    args += [f"{k.replace('__', '.')}={v}" for k, v in overrides.items()]
    config, task_dir = load_config(EXAMPLE / "task.yaml", args)
    return create_run(config, task_dir), config, task_dir


def _install_fake_agents(monkeypatch, script: Path, delays: dict[str, float]) -> None:
    def fake_spawn(self, agent_id, generation, prompt):
        worktree = self.paths.worktree(agent_id)
        log_path = self.paths.logs / f"{agent_id}.gen{generation}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the real prompt, so prompt content stays assertable.
        log_path.write_text(prompt, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        env["PYTHONPATH"] = str(ROOT)
        process = subprocess.Popen(
            [
                sys.executable,
                str(script),
                str(delays[agent_id]),
                f"gen{generation} from {agent_id}",
                str(self.paths.logs / f"{agent_id}.gen{generation}.finished"),
                str(self.paths.memory_file(agent_id)),
            ],
            cwd=worktree,
            stdout=(self.paths.logs / f"{agent_id}.out").open("a"),
            stderr=(self.paths.logs / f"{agent_id}.err").open("a"),
            start_new_session=True,
            env=env,
        )
        return Handle(agent_id, process, log_path)

    monkeypatch.setattr(Run, "_spawn", fake_spawn)


def _commit(worktree: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=worktree, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=worktree, capture_output=True, text=True, check=True
    ).stdout.strip()


def _git(worktree: Path, *args: str):
    return subprocess.run(["git", *args], cwd=worktree, capture_output=True, text=True)


# --- the barrier ---------------------------------------------------------------


@pytest.fixture(scope="module")
def looped(tmp_path_factory, module_monkeypatch):
    """Two generations, two agents, one deliberately much slower than the other."""
    run_dir = tmp_path_factory.mktemp("looped")
    paths, config, task_dir = _make_run(run_dir, agents__count=2, run__generations=2)
    script = run_dir.parent / "fake_agent.py"
    script.write_text(FAKE_AGENT, encoding="utf-8")
    _install_fake_agents(module_monkeypatch, script, {"agent-1": 0.1, "agent-2": 1.5})

    grade_starts: list[float] = []
    real_grade = generation_mod.grade_generation

    def timed_grade(paths_, config_, generation):
        grade_starts.append(time.time())
        return real_grade(paths_, config_, generation)

    module_monkeypatch.setattr(generation_mod, "grade_generation", timed_grade)

    run = Run(paths, config, task_dir)
    run.setup()
    run.run()
    return paths, config, grade_starts


@pytest.fixture(scope="module")
def module_monkeypatch():
    from _pytest.monkeypatch import MonkeyPatch

    patcher = MonkeyPatch()
    yield patcher
    patcher.undo()


def test_grading_starts_only_after_every_agent_has_exited(looped):
    paths, _, grade_starts = looped
    assert len(grade_starts) == 2, "one grading pass per generation"
    for generation, started in enumerate(grade_starts):
        finished = [
            float((paths.logs / f"{a}.gen{generation}.finished").read_text())
            for a in ("agent-1", "agent-2")
        ]
        # This is the barrier: the slow agent's exit precedes any measurement.
        assert started > max(finished), (
            f"generation {generation} was graded while an agent was still running"
        )


def test_every_agent_is_graded_every_generation(looped):
    paths, config, _ = looped
    for generation in (0, 1):
        graded = [a for a in store.generation_attempts(paths, generation) if a.graded]
        assert sorted(a.agent_id for a in graded) == ["agent-1", "agent-2"]
        assert all(a.score > 0 for a in graded), [a.feedback for a in graded]
    assert store.ungraded(paths, 0) == []
    assert store.ungraded(paths, 1) == []


def test_each_agent_keeps_its_own_memory(looped):
    paths, _, _ = looped
    for agent_id in ("agent-1", "agent-2"):
        text = paths.memory_file(agent_id).read_text()
        assert f"# Memory — {agent_id}" in text
        # One entry per generation, appended rather than overwritten.
        assert text.count("Ruled out") == 2


def test_second_generation_prompt_reports_the_first(looped):
    paths, _, _ = looped
    first = (paths.logs / "agent-1.gen0.log").read_text()
    second = (paths.logs / "agent-1.gen1.log").read_text()
    assert "the leaderboard\nis empty" in first or "leaderboard" in first
    # By generation 1 the agent is shown where everyone stands and what it may do.
    assert "agent-2" in second
    assert "Step 2" in second
    assert "mutate" in second


# --- selection -----------------------------------------------------------------


def test_allowances_go_to_the_weaker_half(tmp_path):
    """No grader venv needed: allowances are a pure function of the store."""
    paths = Paths(tmp_path / "synthetic")
    ids = [f"agent-{i}" for i in range(1, 5)]
    for i, score in enumerate([4.0, 3.0, 2.0, 1.0], start=1):
        store.write_attempt(
            paths,
            Attempt(
                commit_hash=str(i) * 40,
                agent_id=f"agent-{i}",
                title=f"score {score}",
                score=score,
                status="improved",
            ),
        )
    allowances = population.compute_allowances(paths, ids, minimize=False)
    # The strong half is not allowed to abandon its own lineage.
    assert allowances["agent-1"] == []
    assert allowances["agent-2"] == []
    # The weak half is offered the strong half's best commits.
    assert set(allowances["agent-3"]) == {"1" * 40, "2" * 40}
    assert set(allowances["agent-4"]) == {"1" * 40, "2" * 40}
    # At most ceil(N/2) agents can therefore converge on any one parent, because
    # that is how many challengers exist. The cap needs no runtime check.
    assert len([a for a, offer in allowances.items() if offer]) == 2


def test_generation_zero_offers_nothing(tmp_path):
    paths = Paths(tmp_path / "empty")
    ids = ["agent-1", "agent-2"]
    assert population.compute_allowances(paths, ids, minimize=False) == {
        "agent-1": [],
        "agent-2": [],
    }


def test_ranking_puts_ungraded_agents_last(tmp_path):
    paths = Paths(tmp_path / "partial")
    store.write_attempt(
        paths,
        Attempt(commit_hash="a" * 40, agent_id="agent-2", title="x", score=1.0, status="improved"),
    )
    ranked = population.rank_agents(paths, ["agent-1", "agent-2", "agent-3"], minimize=False)
    assert ranked[0] == "agent-2"
    # Ties among the scoreless break on id, so the order is reproducible.
    assert ranked[1:] == ["agent-1", "agent-3"]


# --- inheritance ---------------------------------------------------------------


@pytest.fixture(scope="module")
def manual(tmp_path_factory):
    """A run whose generations are driven by hand, one CLI call at a time."""
    paths, config, task_dir = _make_run(
        tmp_path_factory.mktemp("manual"), agents__count=2, run__generations=1
    )
    run = Run(paths, config, task_dir)
    run.setup()
    return paths, config, task_dir


def _latest_commit(paths: Paths, agent_id: str) -> str:
    """The agent's newest attempt, graded or not.

    Not `latest_per_agent`, which only sees graded attempts: these tests drive
    the CLI by hand and never run the grader.
    """
    return store.agent_history(paths, agent_id)[-1].commit_hash


def _set_generation(paths: Paths, generation: int, allowances: dict[str, list[str]]) -> None:
    paths.generation_file.write_text(str(generation), encoding="utf-8")
    for agent_id, allowance in allowances.items():
        target = paths.allowance_file(generation, agent_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(allowance), encoding="utf-8")


def test_inherit_then_submit_records_the_lineage(manual, monkeypatch):
    paths, config, _ = manual
    donor, heir = paths.worktree("agent-1"), paths.worktree("agent-2")

    # agent-1 produces something worth inheriting, through the real CLI.
    _set_generation(paths, 0, {"agent-1": [], "agent-2": []})
    (donor / "solve.py").write_text("def run(n):\n    return list(range(n))\n")
    monkeypatch.chdir(donor)
    assert cli.main(["submit", "-m", "donor tree"]) == 0
    donated = _latest_commit(paths, "agent-1")

    # Generation 1: agent-2 is allowed to adopt it.
    _set_generation(paths, 1, {"agent-1": [], "agent-2": [donated]})
    monkeypatch.chdir(heir)
    assert cli.main(["inherit", donated[:8]]) == 0
    assert (heir / "solve.py").read_text() == (donor / "solve.py").read_text()

    (heir / "solve.py").write_text("def run(n):\n    return list(range(n))  # mine now\n")
    assert cli.main(["submit", "-m", "built on the donor"]) == 0

    heirs = [a for a in store.agent_history(paths, "agent-2") if a.generation == 1]
    assert len(heirs) == 1
    # Lineage is free: the git parent of the new commit IS the adopted commit,
    # and origin is derived from who owns that parent.
    assert heirs[0].parent_hash == donated
    assert inherited_from(heirs[0].origin) == "agent-1"


def test_inherit_refuses_outside_the_allowance(manual, monkeypatch, capsys):
    paths, _, _ = manual
    donated = _latest_commit(paths, "agent-1")
    # agent-1 is elite this generation: no allowance at all.
    _set_generation(paths, 5, {"agent-1": [], "agent-2": [donated]})
    monkeypatch.chdir(paths.worktree("agent-1"))
    assert cli.main(["inherit", donated[:8]]) == 1
    assert "no inheritance allowance" in capsys.readouterr().err

    monkeypatch.chdir(paths.worktree("agent-2"))
    assert cli.main(["inherit", "deadbeef"]) == 1
    assert "not in your allowance" in capsys.readouterr().err


def test_inherit_refuses_to_discard_uncommitted_work(manual, monkeypatch, capsys):
    paths, _, _ = manual
    donated = _latest_commit(paths, "agent-1")
    heir = paths.worktree("agent-2")
    _set_generation(paths, 6, {"agent-2": [donated]})
    (heir / "solve.py").write_text("def run(n):\n    return 'work in progress'\n")
    monkeypatch.chdir(heir)
    assert cli.main(["inherit", donated[:8]]) == 1
    assert "uncommitted changes" in capsys.readouterr().err
    # Explicitly asked for, it does the reset.
    assert cli.main(["inherit", donated[:8], "--force"]) == 0
    assert "work in progress" not in (heir / "solve.py").read_text()


def test_one_candidate_per_generation(manual, monkeypatch, capsys):
    paths, _, _ = manual
    worktree = paths.worktree("agent-1")
    _set_generation(paths, 7, {"agent-1": []})
    monkeypatch.chdir(worktree)
    (worktree / "solve.py").write_text("def run(n):\n    return [0] * n  # first\n")
    assert cli.main(["submit", "-m", "first candidate"]) == 0
    (worktree / "solve.py").write_text("def run(n):\n    return [0] * n  # second\n")
    assert cli.main(["submit", "-m", "second candidate"]) == 1
    assert "already submitted" in capsys.readouterr().err
    assert len([a for a in store.agent_history(paths, "agent-1") if a.generation == 7]) == 1


def test_submitted_commits_survive_gc(manual, monkeypatch):
    """A later `inherit` orphans the commits it resets away from."""
    paths, _, _ = manual
    orphan = next(
        a.commit_hash
        for a in store.agent_history(paths, "agent-2")
        if a.generation == 1
    )
    # agent-2's branch no longer points at it (test_inherit_refuses_to_discard
    # reset the branch), so only refs/attempts keeps it alive.
    assert _git(paths.repo, "gc", "--prune=now", "--quiet").returncode == 0
    assert _git(paths.repo, "cat-file", "-e", orphan).returncode == 0, (
        "an orphaned attempt commit was garbage-collected; refs/attempts is not holding it"
    )


# --- the launching shell must not leak into the run ---------------------------


def test_launcher_session_env_does_not_reach_agents(monkeypatch, tmp_path):
    """A run's behaviour must not depend on the shell it was started from.

    The orchestrator is often started from inside a Claude Code session, whose
    environment carries that session's id, its messaging socket, and its
    reasoning effort. Inherited, they make every agent a child of the launcher
    and quietly change what is being measured.
    """
    from simpleevolve.generation import LAUNCHER_ENV, _clean_env

    for name in LAUNCHER_ENV:
        monkeypatch.setenv(name, "from-the-launcher")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://example.invalid")
    monkeypatch.setenv("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "262144")

    env = _clean_env(tmp_path)
    assert not [n for n in LAUNCHER_ENV if n in env]
    # Endpoint and context-window settings are how an operator points a run at a
    # different model, so they belong to the run and must survive.
    assert env["ANTHROPIC_BASE_URL"] == "http://example.invalid"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "262144"
    # Effort is set explicitly or not at all — never inherited.
    assert "CLAUDE_EFFORT" not in _clean_env(tmp_path)
    assert _clean_env(tmp_path, "xhigh")["CLAUDE_EFFORT"] == "xhigh"
