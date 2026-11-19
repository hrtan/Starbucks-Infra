"""The framework must be able to commit with no ambient git config.

Regression test for the fault that cost generations 18-25 of
h3-video-v1-flash-1107 (~14 h): `_init_repo` writes the commit identity into
the seed repository's own config, a git bundle carries objects and refs but
not config, so a bundle-restored repo had no identity -- and with no
~/.gitconfig on the machine either, every `bayes: apply plan` commit died on
"Author identity unknown" (exit 128). `implement_batch` logged the exception
and recorded the generation as barren, so the run re-brooded against it for
eight generations without anyone being told.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speccomp.isolation import (  # noqa: E402
    FRAMEWORK_GIT_EMAIL,
    FRAMEWORK_GIT_NAME,
    framework_git,
)


def _no_ambient_config(home: Path) -> dict:
    """An environment where git can find no identity of its own."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),            # empty: no ~/.gitconfig
        "GIT_CONFIG_NOSYSTEM": "1",   # and no /etc/gitconfig
    }


def _bundle_restored_repo(tmp_path: Path) -> Path:
    """A repo rebuilt from a bundle: objects and refs, but no config."""
    origin = tmp_path / "origin"
    origin.mkdir()
    env = _no_ambient_config(tmp_path / "home")
    (tmp_path / "home").mkdir(exist_ok=True)
    run = lambda *a, **k: subprocess.run(*a, check=True, capture_output=True, **k)
    run(["git", "init", "-q", "-b", "master"], cwd=origin, env=env)
    run(["git", "config", "user.email", FRAMEWORK_GIT_EMAIL], cwd=origin, env=env)
    run(["git", "config", "user.name", FRAMEWORK_GIT_NAME], cwd=origin, env=env)
    (origin / "f.txt").write_text("seed\n")
    run(["git", "add", "-A"], cwd=origin, env=env)
    run(["git", "commit", "-q", "-m", "Initial commit"], cwd=origin, env=env)
    bundle = tmp_path / "all.bundle"
    run(["git", "bundle", "create", str(bundle), "--all"], cwd=origin, env=env)

    restored = tmp_path / "restored"
    restored.mkdir()
    run(["git", "init", "-q", "-b", "staging"], cwd=restored, env=env)
    run(["git", "fetch", "-q", str(bundle), "+refs/heads/*:refs/heads/*"],
        cwd=restored, env=env)
    run(["git", "checkout", "-q", "master"], cwd=restored, env=env)
    return restored


def test_bundle_restored_repo_has_no_identity_of_its_own(tmp_path):
    """The precondition: this is what made the production failure possible."""
    repo = _bundle_restored_repo(tmp_path)
    got = subprocess.run(["git", "config", "--local", "user.email"],
                         cwd=repo, capture_output=True, text=True,
                         env=_no_ambient_config(tmp_path / "home"))
    assert got.stdout.strip() == "", "a bundle restore should carry no config"


def test_plain_git_cannot_commit_without_ambient_config(tmp_path):
    """Without the fix the commit dies exactly as it did in production."""
    repo = _bundle_restored_repo(tmp_path)
    (repo / "f.txt").write_text("changed\n")
    env = _no_ambient_config(tmp_path / "home")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=env)
    r = subprocess.run(["git", "-c", f"safe.directory={repo}",
                        "commit", "-q", "-m", "bayes: apply plan"],
                       cwd=repo, capture_output=True, text=True, env=env)
    assert r.returncode == 128
    assert "Author identity unknown" in r.stderr


def test_framework_git_commits_without_ambient_config(tmp_path):
    """The fix: `framework_git` carries the identity on the command."""
    repo = _bundle_restored_repo(tmp_path)
    (repo / "f.txt").write_text("changed\n")
    env = _no_ambient_config(tmp_path / "home")
    git = framework_git(repo)
    subprocess.run([*git, "add", "-A"], cwd=repo, check=True, env=env)
    r = subprocess.run([*git, "commit", "-q", "-m", "bayes: apply plan"],
                       cwd=repo, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr

    author = subprocess.run([*git, "log", "-1", "--format=%an <%ae>"],
                            cwd=repo, capture_output=True, text=True, env=env)
    # The same identity `_init_repo` writes, so lineage stays continuous with
    # commits made before a restore.
    assert author.stdout.strip() == f"{FRAMEWORK_GIT_NAME} <{FRAMEWORK_GIT_EMAIL}>"


def test_repo_config_is_not_relabelled(tmp_path):
    """`-c` outranks repo config, so the values must match `_init_repo`'s."""
    import simpleevolve.workspace as ws
    source = Path(ws.__file__).read_text()
    assert "FRAMEWORK_GIT_EMAIL" in source and "FRAMEWORK_GIT_NAME" in source, (
        "_init_repo must use the shared constants, or a bundle-restored repo "
        "would be committed under a different author than a fresh one")


def _agent_env(home: Path) -> dict:
    return {"PATH": "/usr/bin:/bin", "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1"}


def test_agent_gitconfig_keeps_safe_paths_out_of_the_user_section(tmp_path):
    """Each new worktree appends a path; it must land under [safe].

    `write_agent_gitconfig` is called again for every worktree created. An
    earlier version of the identity fix appended `[user]` at the end of the
    file, so the *next* call's `directory =` line was written underneath it
    and git read it as `user.directory` -- silently losing safe.directory
    trust for every worktree after the first.
    """
    from speccomp.isolation import write_agent_gitconfig

    home = tmp_path / "home"
    home.mkdir()
    worktrees = [tmp_path / f"wt{i}" for i in range(3)]
    for wt in worktrees:
        write_agent_gitconfig(home, 65534, wt)

    env = _agent_env(home)
    got = subprocess.run(["git", "config", "--global", "--get-all", "safe.directory"],
                         capture_output=True, text=True, env=env).stdout.split()
    assert got == [str(w) for w in worktrees], got

    for key, want in (("user.name", FRAMEWORK_GIT_NAME),
                      ("user.email", FRAMEWORK_GIT_EMAIL)):
        val = subprocess.run(["git", "config", "--global", key],
                             capture_output=True, text=True, env=env).stdout.strip()
        assert val == want, (key, val)


def test_agent_gitconfig_is_idempotent(tmp_path):
    """Repeated calls must not duplicate paths or the identity block."""
    from speccomp.isolation import write_agent_gitconfig

    home = tmp_path / "home"
    home.mkdir()
    wt = tmp_path / "wt"
    for _ in range(4):
        write_agent_gitconfig(home, 65534, wt)
    text = (home / ".gitconfig").read_text()
    assert text.count("[user]") == 1
    assert text.count("[safe]") == 1
    assert text.count(f"directory = {wt}\n") == 1
