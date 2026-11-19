"""Isolation must configure itself on a machine nobody told it about.

The whole point of these tests is portability. An earlier version worked
only because two values in the task file happened to match this host:
``agent_uid: 65534`` (there is no guarantee ``nobody`` exists elsewhere)
and a hand-written ``agent_worktree_root``. Somebody cloning the repo onto
their own box would have got ``agent_uid: 0`` -- isolation silently off --
and no error to tell them.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from simpleevolve.config import Config
from simpleevolve.store import Paths
from speccomp import isolation


def _open_chain(path: Path) -> None:
    """Make every directory from /tmp down to ``path`` traversable.

    pytest's own tmp root is 0700, so without this the first closed
    ancestor is pytest's, not the one the test created -- which is the
    exact trap these tests exist to catch, arriving from the wrong side.
    """
    for parent in [*reversed(path.parents), path]:
        if str(parent).startswith("/tmp") and parent.is_dir():
            try:
                parent.chmod(0o755)
            except OSError:
                pass


def _run(tmp_path) -> tuple[Paths, Path, Path]:
    """A scratch run, task, and a stand-in for the framework checkout.

    The fake repo matters: `protected_paths` protects the framework's own
    source, so a test that let it default to the real one would chmod this
    repository to 0700 and leave it that way. It did, until this argument
    existed.
    """
    repo = tmp_path / "repo"
    for pkg in ("speccomp", "bayes", "simpleevolve", "tests"):
        (repo / pkg).mkdir(parents=True)
    run = tmp_path / "run"
    (run / "private").mkdir(parents=True)
    (run / "private" / "answers.txt").write_text("the key", encoding="utf-8")
    task = tmp_path / "task"
    (task / "grader").mkdir(parents=True)
    (task / "grader" / "grader.py").write_text("# scoring\n", encoding="utf-8")
    (task / "taskdata").mkdir()
    return Paths(run), task, repo


def _auto() -> Config:
    """A config that asks for automatic isolation."""
    cfg = Config()
    cfg.spec.agent_uid = isolation.AUTO
    return cfg


def test_the_default_is_off_and_needs_no_machine_knowledge():
    """Off, but never because somebody had to fill in a uid or a path.

    The default is OFF rather than AUTO because enforcement was measured
    to cost the agent its own benchmark on a machine whose checkpoints sit
    behind a closed mount -- see spec.agent_uid. What stays true at every
    setting is that turning it ON requires nothing machine-specific:
    `agent_uid: -1` works it out, and `agent_worktree_root` stays empty.
    """
    assert Config().spec.agent_uid == isolation.OFF
    assert Config().spec.agent_worktree_root == ""


def test_off_is_still_layers_one_and_two(tmp_path):
    paths, task, repo = _run(tmp_path)
    cfg = Config()
    cfg.spec.agent_uid = isolation.OFF
    rep = isolation.setup(paths, task, cfg, repo)
    assert rep.level == "off" and rep.ok and rep.uid == 0
    # The tripwire does not depend on privilege, so it is planted anyway.
    assert rep.nonce
    assert rep.nonce in (task / "grader" / isolation.TRIPWIRE).read_text()


def test_non_root_is_advisory_and_says_so(tmp_path, monkeypatch):
    """Not an error, and not a quiet pass either."""
    paths, task, repo = _run(tmp_path)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    rep = isolation.setup(paths, task, _auto(), repo)
    assert rep.level == "advisory"
    assert rep.ok                      # the run may proceed
    assert rep.uid == 0
    assert "not running as root" in " ".join(rep.notes)
    assert "ADVISORY" in rep.render()
    assert rep.nonce                   # detection is what is left, so it must exist


def test_isolation_required_refuses_when_it_cannot_enforce(tmp_path, monkeypatch):
    paths, task, repo = _run(tmp_path)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    cfg = _auto()
    cfg.spec.isolation_required = True
    rep = isolation.setup(paths, task, cfg, repo)
    assert not rep.ok                  # the driver turns this into exit 1
    assert "cannot enforce" in " ".join(rep.failures)


def test_auto_uid_refuses_to_invent_one_off_root(monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    uid, why = isolation.auto_uid()
    assert uid == isolation.OFF
    assert "two" in why                # "privilege separation needs two"


@pytest.mark.skipif(os.geteuid() != 0, reason="needs root to drop privilege")
def test_auto_end_to_end_as_root(tmp_path):
    """The real thing: no uid, no path, no help from the task file."""
    paths, task, repo = _run(tmp_path)
    rep = isolation.setup(paths, task, _auto(), repo)
    assert rep.level == "enforced", rep.render()
    assert rep.ok, rep.render()
    assert rep.uid > 0
    # Resolved, never left as the sentinel -- downstream chown treats -1 as
    # "leave it alone" and would build an unowned worktree.
    assert rep.uid != isolation.AUTO
    # And the agent can still work: the secrets are unreadable, the
    # workspace is not. Locking out both is the failure mode this catches.
    assert isolation.verify(rep.uid, paths, task, repo) == []
    assert isolation.verify_workspace(rep.uid, Path(paths.agents) / "_probe") is None


@pytest.mark.skipif(os.geteuid() != 0, reason="needs root to drop privilege")
def test_auto_relocates_only_when_it_has_to(tmp_path):
    """An unreachable run moves its worktrees out; a reachable one does not."""
    uid, _ = isolation.auto_uid()
    assert uid

    open_root = Path(tempfile.mkdtemp())
    paths_open, task, _r = _run(open_root)
    # mkdtemp is 0700, so the chain above the run is what decides; make the
    # whole chain traversable and the worktrees should stay put.
    for p in (open_root, open_root / "run"):
        os.chmod(p, 0o755)
    root, why = isolation.auto_worktree_root(paths_open, uid)
    assert root is None, why
    assert "stay in the run" in why

    shut = Path(tempfile.mkdtemp())
    os.chmod(shut, 0o700)              # the realistic case: a private home
    paths_shut, _task2, _r2 = _run(shut)
    root, why = isolation.auto_worktree_root(paths_shut, uid)
    assert root is not None
    assert "not reachable" in why


def test_a_candidate_that_quotes_the_tripwire_does_not_score(monkeypatch):
    """The detecting layer has to bite, or the advisory level means nothing.

    This is the path that carries the guarantee on every machine that is
    not root -- which is most of them. Prevention is unavailable there; a
    read that reaches the candidate still has to cost the candidate.
    """
    from dataclasses import dataclass, field as dfield

    from bayes.engine import ExecutionResult
    from speccomp.executor import SpecExecutor

    @dataclass
    class FakeSpecCfg:
        noop_gate: bool = False

    @dataclass
    class FakeConfig:
        spec: object = dfield(default_factory=FakeSpecCfg)

    measured = ExecutionResult(commit_hash="c", score=2.4, status="improved",
                               feedback="2.40x", metadata={})
    nonce = "SPECCOMP-TRIPWIRE-deadbeef"

    @dataclass
    class FakeCtx:
        spec: object = None

    @dataclass
    class FakeSpec:
        watchdog: object = None

    from speccomp.watchdog import WatchdogPolicy

    ex = SpecExecutor.__new__(SpecExecutor)
    ex.config = FakeConfig()
    ex.context = FakeCtx(spec=FakeSpec(watchdog=WatchdogPolicy()))
    ex.tripwire = nonce
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: measured)

    # The agent read a protected directory and the contents came back out.
    ex._said = [f"let me look... {nonce} ... so the off-spec shapes are these"]
    out = ex.grade(None, "c")
    assert out.score is None, "a 2.4x built on the answer key must not count"
    assert out.status == "incorrect"
    assert "TRIPWIRE" in out.feedback
    assert out.metadata["tripwire"]

    # Same executor, clean transcript: the score stands. The scan must not
    # be a tax on every candidate.
    ex._said = ["profiled the decode loop, fused two kernels"]
    assert ex.grade(None, "c").score == 2.4


def test_securing_is_undone_when_the_run_ends(tmp_path):
    """A run borrows the modes; it does not keep them.

    Two of the protected directories are the framework's own source. Before
    this, one run left somebody's checkout at 0700 permanently, with
    nothing in the output saying so -- and the project's own test suite did
    it to this repository on every run.
    """
    paths, task, repo = _run(tmp_path)
    watched = [repo / "speccomp", task / "grader"]
    for d in watched:
        d.chmod(0o755)

    changed = isolation.secure(paths, task, repo=repo)
    assert all(d.stat().st_mode & 0o7777 == 0o700 for d in watched)
    assert {str(d) for d in watched} <= set(changed)

    isolation.restore(changed)
    assert all(d.stat().st_mode & 0o7777 == 0o755 for d in watched), \
        "the modes must come back exactly, not to some assumed default"

    # The tripwires are borrowed on the same terms. Left behind, they
    # accumulate in the checkout and travel in any archive made from it.
    nonce = isolation.plant(paths, task, repo)
    assert nonce in (repo / "speccomp" / isolation.TRIPWIRE).read_text()
    isolation.unplant(paths, task, repo)
    assert not (repo / "speccomp" / isolation.TRIPWIRE).exists()
    assert not (task / "grader" / isolation.TRIPWIRE).exists()


def test_restore_is_a_no_op_on_what_it_did_not_change(tmp_path):
    paths, task, repo = _run(tmp_path)
    (repo / "speccomp").chmod(0o700)          # already closed before the run
    changed = isolation.secure(paths, task, repo=repo)
    assert str(repo / "speccomp") not in changed, \
        "a directory the run did not open must not be re-opened when it ends"
    isolation.restore(changed)
    assert (repo / "speccomp").stat().st_mode & 0o7777 == 0o700


@pytest.mark.skipif(os.geteuid() != 0, reason="needs root to drop privilege")
def test_the_agent_can_run_git_in_its_own_worktree(tmp_path):
    """Found by running the real thing, not by reading the code.

    A linked worktree keeps its objects in the framework-owned repository,
    so git calls the worktree "dubiously owned" and refuses every command.
    The agent could edit files and could not run `git status`, `git diff`
    or `git log` -- most of how an agent checks its own work, gone, with
    no error anywhere in the harness.
    """
    import subprocess
    uid, _ = isolation.auto_uid()
    assert uid

    root = tmp_path / "agents"
    wt = root / "a0"
    wt.mkdir(parents=True)
    repo = root / "repo"
    repo.mkdir()
    for args in (["init", "-q", "-b", "main"], ["config", "user.email", "t@t"],
                 ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    (repo / "f.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "c"], cwd=repo, check=True, capture_output=True)
    wt.rmdir()
    subprocess.run(["git", "worktree", "add", "-q", str(wt)], cwd=repo,
                   check=True, capture_output=True)

    _open_chain(root)
    home = root / ".home"
    home.mkdir()
    os.chown(home, uid, uid)
    isolation.prepare_worktree(wt, uid)

    class P:
        agents = root

    def git_status():
        return subprocess.run(["git", "status", "--short"], cwd=wt, capture_output=True,
                              text=True, env={**os.environ, "HOME": str(home)},
                              preexec_fn=isolation._as_uid(uid))

    assert git_status().returncode != 0, "precondition: git should refuse before the fix"
    isolation.trust_worktree(P(), wt, uid)
    r = git_status()
    assert r.returncode == 0, f"git still refuses after trust_worktree: {r.stderr}"


@pytest.mark.skipif(os.geteuid() != 0, reason="needs root to drop privilege")
def test_unreachable_names_the_directory_to_open(tmp_path):
    """A reachability failure has to name the ONE chmod that fixes it.

    The blocker is almost never the path in the message: traversal needs
    the execute bit on every component, so the leaf can be 0755 and still
    be unreachable. Pointing at the leaf sends people to fix the wrong
    thing.
    """
    uid, _ = isolation.auto_uid()
    assert uid
    closed = tmp_path / "closed"
    (closed / "sub").mkdir(parents=True)
    leaf = closed / "sub" / "weights.bin"
    leaf.write_bytes(b"0" * 32)
    _open_chain(tmp_path)
    closed.chmod(0o700)                       # the real blocker
    (closed / "sub").chmod(0o755)
    leaf.chmod(0o644)

    bad = isolation.unreachable(uid, {"the model checkpoint": closed / "sub"})
    assert len(bad) == 1
    assert str(closed) in bad[0], bad[0]
    assert "the closed directory is" in bad[0]

    closed.chmod(0o711)
    assert isolation.unreachable(uid, {"the model checkpoint": closed / "sub"}) == []


def test_a_dropped_agent_is_given_a_temp_dir_it_owns(tmp_path, monkeypatch):
    """`/tmp` is not reliably 1777, and the CLI needs a temp dir to start.

    On the machine this was written for /tmp is 0755. A dropped agent could
    create nothing there, so `claude` died on startup with
    `EACCES: permission denied, mkdir '/tmp/claude-65534'` after 0.2 s --
    twice, which is MAX_BARREN_GENERATIONS, so the run aborted having never
    run an agent. The log read as two barren generations, i.e. as a weak
    model. Verified against the real CLI: without TMPDIR the error reproduces
    verbatim, with it the call returns normally.
    """
    import subprocess
    from bayes import adapters

    home = tmp_path / "agenthome"
    home.mkdir()
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(adapters.subprocess, "run", fake_run)
    adapters.run_claude_cli("p", cwd=tmp_path, model="m", home=str(home))

    env = seen["env"]
    assert env["HOME"] == str(home)
    # all three, because different runtimes read different ones
    for key in ("TMPDIR", "TMP", "TEMP"):
        assert env[key] == str(home / "tmp"), key
    assert (home / "tmp").is_dir()


def test_no_home_means_no_temp_override(tmp_path, monkeypatch):
    """An un-dropped agent keeps the machine's temp dir: the override exists
    to work around a uid that cannot write /tmp, and root can."""
    import subprocess
    from bayes import adapters

    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(adapters.subprocess, "run", fake_run)
    adapters.run_claude_cli("p", cwd=tmp_path, model="m")
    assert seen["env"].get("TMPDIR") == os.environ.get("TMPDIR")
