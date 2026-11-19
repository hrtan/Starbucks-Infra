"""Build a run on disk: the repo, the grader venv, and one worktree per agent."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .config import Config
from .store import Paths

BREADCRUMB = ".simpleevolve.json"

# Framework files that must never enter a commit and must survive the
# `reset --hard` that `simple-evolve revert` performs. That rules out
# .gitignore (agent-visible, committable) in favour of the worktree's
# info/exclude, which is not part of the tree at all.
# __pycache__ is here because a real agent committed a .pyc alongside its .py: it
# is noise in every diff, and a stale one in a detached checkout can shadow the
# source the grader is supposed to be measuring.
# .home/ because implement agents on h3_video committed 19 scratch scripts under
# it across one run's lineage (one is in the champion): dead code that rides
# along into every later diff and every export.
EXCLUDED = [BREADCRUMB, "CLAUDE.md", ".claude/", ".venv/", "__pycache__/", "*.pyc", ".bayes_plan.md",
            ".home/"]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "task"


def _run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def _clean_env() -> dict:
    """The parent's environment minus anything that would leak our own venv
    into a child that is supposed to pick its own interpreter."""
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    return env


# --- repo ---------------------------------------------------------------------


def _init_repo(source: Path, dest: Path) -> None:
    if (source / ".git").is_dir():
        _run(["git", "clone", "--no-hardlinks", str(source), str(dest)])
    else:
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, dest, dirs_exist_ok=True)
        _run(["git", "init", "-q"], cwd=dest)
    # Shared with `speccomp.isolation.framework_git`, which passes the same
    # identity with `-c` so a repository that lost this config -- a bundle
    # restore carries objects and refs but not config -- still commits.
    from speccomp.isolation import FRAMEWORK_GIT_EMAIL, FRAMEWORK_GIT_NAME
    _run(["git", "config", "user.email", FRAMEWORK_GIT_EMAIL], cwd=dest)
    _run(["git", "config", "user.name", FRAMEWORK_GIT_NAME], cwd=dest)
    # Absolute, because a worktree resolves a relative hooksPath against its own
    # toplevel; and pinned at all so a user's global hooks cannot fail every
    # single eval commit.
    _run(["git", "config", "core.hooksPath", str(dest / ".git" / "hooks")], cwd=dest)
    if subprocess.run(["git", "rev-parse", "HEAD"], cwd=dest, capture_output=True).returncode:
        _run(["git", "add", "-A"], cwd=dest)
        _run(["git", "commit", "-q", "--allow-empty", "-m", "Initial commit"], cwd=dest)


def _copy_seed(seed: Path, repo: Path) -> None:
    # Contents, not the directory itself: the seed *is* the starting program.
    shutil.copytree(seed, repo, dirs_exist_ok=True)
    _run(["git", "add", "-A"], cwd=repo)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo).returncode != 0:
        _run(["git", "commit", "-q", "-m", "Add seed"], cwd=repo)


# --- grader venv --------------------------------------------------------------


def setup_grader_venv(paths: Paths, config: Config, task_dir: Path) -> None:
    if shutil.which("uv") is None:
        raise RuntimeError("uv is required to build the grader venv (https://astral.sh/uv)")
    if not paths.grader_python.exists():
        cmd = ["uv", "venv", "--python", sys.executable, str(paths.grader_venv)]
        if config.grader.system_site_packages:
            cmd.insert(2, "--system-site-packages")
        _run(cmd)
    if config.grader.system_site_packages:
        # Refreshed every run: the orchestrator's path can change between runs.
        _inherit_site_packages(paths.grader_venv)
    env = _clean_env()
    env["VIRTUAL_ENV"] = str(paths.grader_venv)
    env["PATH"] = f"{paths.grader_venv / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    for command in config.grader.setup:
        proc = subprocess.run(command, shell=True, cwd=task_dir, env=env, timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError(f"grader.setup failed: {command}")


def _inherit_site_packages(venv: Path) -> None:
    """Expose the orchestrator's own import paths to the grader venv.

    ``--system-site-packages`` only reaches the *base* interpreter; when the
    orchestrator itself runs from a virtualenv (where torch/CUDA usually live),
    its packages would stay invisible. A .pth file appends them after the
    grader venv's own site-packages, so task-specific installs still win.

    It copies the whole resolved ``sys.path``, not just ``getsitepackages()``:
    distributions increasingly ship their own .pth files that graft extra
    directories onto the path (nvidia-cutlass-dsl puts ``cutlass`` under
    ``nvidia_cutlass_dsl/dsl_packages``), and those directories are invisible
    to anything that only copies the site-packages roots.
    """
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    target = (venv / "lib" / ver / "site-packages").resolve()
    target.mkdir(parents=True, exist_ok=True)
    skip = {str(Path.cwd().resolve()), str(Path(sys.argv[0]).resolve().parent), str(target)}
    dirs, seen = [], set()
    for entry in sys.path:
        if not entry:
            continue
        resolved = str(Path(entry).resolve())
        if resolved in skip or resolved in seen or not Path(resolved).is_dir():
            continue
        seen.add(resolved)
        dirs.append(resolved)
    (target / "_orchestrator_site.pth").write_text("\n".join(dirs) + "\n", encoding="utf-8")


# --- run directory ------------------------------------------------------------


def create_run(config: Config, task_dir: Path) -> Paths:
    if config.run.run_dir:
        run_dir = Path(config.run.run_dir).resolve()
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        run_dir = task_dir / config.workspace.results_dir / slugify(config.task.name) / stamp
    paths = Paths(run_dir)
    for d in (
        paths.attempts,
        paths.logs,
        paths.eval_logs,
        paths.memory,
        paths.allowance,
        paths.private,
        paths.agents,
        paths.traces,
        paths.runtime_states,
        paths.transitions,
        paths.judgments,
    ):
        d.mkdir(parents=True, exist_ok=True)

    config.save(paths.config_file)
    paths.task_dir_file.write_text(str(task_dir), encoding="utf-8")

    _init_repo((task_dir / config.workspace.repo).resolve(), paths.repo)
    if config.workspace.seed:
        seed = (task_dir / config.workspace.seed).resolve()
        if seed.is_dir():
            _copy_seed(seed, paths.repo)

    for name in config.grader.private:
        src = (task_dir / name).resolve()
        if not src.exists():
            raise FileNotFoundError(f"grader.private path not found: {src}")
        dest = paths.private / Path(name).name
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dest)

    setup_grader_venv(paths, config, task_dir)
    _link_latest(paths, task_dir, config)
    return paths


def _link_latest(paths: Paths, task_dir: Path, config: Config) -> None:
    latest = task_dir / config.workspace.results_dir / slugify(config.task.name) / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(paths.run_dir.name)
    except OSError:
        pass


# --- agent worktree -----------------------------------------------------------


def create_worktree(paths: Paths, agent_id: str, config: Config, task_dir: Path) -> Path:
    worktree = paths.worktree(agent_id)
    if worktree.exists():
        return worktree
    branch = f"simple/{agent_id}"
    head = _run(["git", "rev-parse", "HEAD"], cwd=paths.repo)
    existing = _run(["git", "branch", "--list", branch], cwd=paths.repo)
    if not existing:
        _run(["git", "branch", branch, head], cwd=paths.repo)
    _run(["git", "worktree", "add", str(worktree), branch], cwd=paths.repo)

    (worktree / BREADCRUMB).write_text(
        json.dumps({"run_dir": str(paths.run_dir), "agent_id": agent_id}, indent=2),
        encoding="utf-8",
    )
    _write_exclude(worktree)
    # max(.., 0): -1 means "the driver has not resolved it yet", which
    # happens when simpleevolve is driven without speccomp. os.chown(p,-1,-1)
    # is a silent no-op rather than an error, so an unresolved -1 would
    # build an unowned worktree and look like it worked.
    uid = max(int(getattr(config.spec, "agent_uid", 0) or 0), 0)
    _write_shared_links(worktree, paths, task_dir, uid)
    _write_settings(worktree, paths, agent_id, uid, task_dir)
    _run_worktree_setup(worktree, config)
    if uid:
        from speccomp import isolation
        isolation.prepare_worktree(worktree, uid)
        isolation.trust_worktree(paths, worktree, uid)
    return worktree


def _write_exclude(worktree: Path) -> None:
    # `-c safe.directory`: under ENFORCED isolation this worktree is owned by
    # the agent uid and the framework is not it.
    common = Path(_run(["git", "-c", f"safe.directory={worktree}",
                        "rev-parse", "--git-common-dir"], cwd=worktree))
    if not common.is_absolute():
        common = (worktree / common).resolve()
    exclude = common / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    current = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
    missing = [e for e in EXCLUDED if e not in current.splitlines()]
    if missing:
        with exclude.open("a", encoding="utf-8") as f:
            f.write("\n# SimpleEvolve\n" + "\n".join(missing) + "\n")


def _write_shared_links(worktree: Path, paths: Paths, task_dir: Path, uid: int = 0) -> None:
    """Two symlinks, not eight: the agent sees the whole shared tree at once.

    Only possible because `private/` is a sibling of `shared/` rather than a
    child, so there is no hole to punch in the middle of the link.
    """
    claude = worktree / ".claude"
    claude.mkdir(exist_ok=True)
    # The grader is deliberately NOT linked. It used to be, and the prompts
    # told the agent to read it first -- which hands the answer key to the
    # thing being measured and invites tailoring to the measurement instead
    # of to the engine. What a candidate legitimately needs is the contract
    # and the declared facts, and those are rendered into its prompt.
    if uid:
        # A dropped-privilege agent cannot follow a link into the run tree --
        # that tree is exactly what it is being kept out of. It gets its own
        # memory as a real local file instead; the executor copies it back.
        # Memory also arrives in the prompt, so reading never depended on
        # this link, only writing did.
        local = claude / "memory.md"
        if not local.exists():
            src = paths.memory_file(_agent_of(worktree))
            local.write_text(src.read_text(encoding="utf-8") if src.exists() else "",
                             encoding="utf-8")
        return
    links = {"shared": paths.shared}
    for name, target in links.items():
        link = claude / name
        if link.is_symlink() or link.exists():
            continue
        if target.exists():
            link.symlink_to(target.resolve())


def _isolation_denies(paths: Paths, task_dir: Path | None) -> list:
    """Deny entries for the directories that hold the measurement."""
    if task_dir is None:
        return []
    try:
        from speccomp import isolation
        return isolation.deny_rules(paths, task_dir)
    except Exception:
        return []


def _agent_of(worktree: Path) -> str:
    return worktree.name


def _write_settings(worktree: Path, paths: Paths, agent_id: str, uid: int = 0,
                    task_dir: Path | None = None) -> None:
    # Writes into `shared/` are listed for the two files an agent is supposed to
    # write — its own memory, and SETTLED.md when it is the consolidator — so
    # those land without a prompt while nothing invites it to edit a teammate's
    # memory. Both the real path and the symlinked path through the worktree are
    # listed because the agent will naturally type the latter. The rules are
    # ``Edit(...)`` only: the CLI matches every file-editing tool (Write
    # included) against Edit rules, and rejects a ``Write(path)`` rule outright
    # with "only Edit(path) rules are [matched]". This is guidance,
    # not a sandbox: `Bash` is allowed wholesale, so the honest enforcement of
    # "append to yours, do not rewrite theirs" is CLAUDE.md, not this file.
    memory = paths.memory_file(agent_id)
    linked_memory = worktree / ".claude" / "shared" / "memory" / f"{agent_id}.md"
    linked_settled = worktree / ".claude" / "shared" / "SETTLED.md"
    settings = {
        "permissions": {
            "allow": [
                # Bash is wholesale, and that is why it is not the
                # enforcement: a Read() deny stops the Read tool while `cat`
                # walks past it. What actually keeps the measurement out of
                # reach is `spec.agent_uid` -- these entries state the
                # boundary, they do not hold it.
                "Bash",
                f"Read({worktree}/**)",
                f"Edit({worktree}/**)",
                f"Read({paths.shared}/**)",
                *[
                    f"Edit({target})"
                    for target in (memory, linked_memory, paths.settled, linked_settled)
                ],
                "WebSearch",
                "WebFetch",
            ],
            # git is denied because the framework owns commit boundaries: an
            # agent committing on its own would produce a commit with no
            # attempt record, invisible to the daemon and the leaderboard.
            "deny": [
                "Bash(git *)",
                f"Read({paths.private}/**)",
                *_isolation_denies(paths, task_dir),
                "AskUserQuestion",
                "EnterPlanMode",
                "ExitPlanMode",
            ],
        }
    }
    if uid:
        settings["permissions"]["allow"].append(f"Edit({worktree}/.claude/memory.md)")
    (worktree / ".claude" / "settings.local.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )


def _run_worktree_setup(worktree: Path, config: Config) -> None:
    env = _clean_env()
    env["UV_PROJECT_ENVIRONMENT"] = str(worktree / ".venv")
    for command in config.workspace.setup:
        subprocess.run(command, shell=True, cwd=worktree, env=env, timeout=1800)


# --- finding the run from inside a worktree -----------------------------------


def find_run(start: Path | None = None) -> tuple[Paths, str]:
    """Walk up from cwd to the breadcrumb an agent worktree was stamped with."""
    node = (start or Path.cwd()).resolve()
    for candidate in [node, *node.parents]:
        crumb = candidate / BREADCRUMB
        if crumb.is_file():
            data = json.loads(crumb.read_text(encoding="utf-8"))
            return Paths(Path(data["run_dir"])), data["agent_id"]
    raise RuntimeError(f"no {BREADCRUMB} found in {node} or any parent")
