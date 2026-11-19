"""The commands. Five for the agent, two for you."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from . import store
from .config import Config, _build, load_config
from .generation import Run
from .store import Paths
from .types import MUTATE, Attempt, inherit_origin, utcnow
from .workspace import create_run, find_run


def load_run_config(paths: Paths) -> Config:
    data = yaml.safe_load(paths.config_file.read_text(encoding="utf-8")) or {}
    return _build(Config, data, "config.yaml")


# --- start --------------------------------------------------------------------


def cmd_start(args) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if shutil.which("claude") is None:
        print("the `claude` CLI is not on PATH", file=sys.stderr)
        return 1
    config, task_dir = load_config(args.config, args.overrides)
    paths = create_run(config, task_dir)
    print(f"run: {paths.run_dir}")

    run = Run(paths, config, task_dir)
    try:
        run.setup()
        run.run()
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        run.stop_all()
    best = store.best_attempt(paths, config.task.minimize)
    if best:
        print(f"best: {best.score:.4f}  {best.commit_hash[:8]}  {best.title}")
    return 0


# --- agent side ---------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _dirty(worktree: Path) -> bool:
    return bool(_git(worktree, "status", "--porcelain"))


def cmd_submit(args) -> int:
    paths, agent_id = find_run()
    worktree = paths.worktree(agent_id)
    generation = paths.current_generation()

    # One candidate per generation. Refuse before touching git: a second commit
    # would be graded in nobody's budget and would move the branch out from
    # under the first one's score.
    mine = [a for a in store.generation_attempts(paths, generation) if a.agent_id == agent_id]
    if mine:
        print(
            f"you already submitted {mine[0].commit_hash[:8]} in generation {generation}; "
            "one candidate per generation",
            file=sys.stderr,
        )
        return 1

    _git(worktree, "add", "-A")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=worktree).returncode == 0:
        print("nothing to commit", file=sys.stderr)
        return 1
    _git(worktree, "commit", "-q", "-m", args.message)
    commit = _git(worktree, "rev-parse", "HEAD")
    parents = _git(worktree, "log", "--format=%P", "-n", "1", commit).split()
    parent = parents[0] if parents else ""

    # Keep this commit reachable forever. A later `inherit` moves this branch to
    # another lineage, which would otherwise leave everything committed here
    # dangling and eligible for `git gc --auto` — while grading and
    # `simple-evolve show` still need to look it up by hash.
    _git(worktree, "update-ref", f"refs/attempts/{commit}", commit)

    # Derived, not declared: the commit you built on is the commit you started
    # from, so whoever owns your parent tells us whether you mutated or adopted.
    source = store.read_attempt(paths, parent) if parent else None
    origin = (
        inherit_origin(source.agent_id) if source and source.agent_id != agent_id else MUTATE
    )

    store.write_attempt(
        paths,
        Attempt(
            commit_hash=commit,
            agent_id=agent_id,
            title=args.message,
            generation=generation,
            origin=origin,
            parent_hash=parent,
            timestamp=utcnow(),
        ),
    )
    print(f"submitted {commit[:8]} for generation {generation} ({origin}).")
    print("Grading runs once every agent has finished; the score arrives in your next prompt.")
    return 0


def cmd_inherit(args) -> int:
    paths, agent_id = find_run()
    worktree = paths.worktree(agent_id)
    generation = paths.current_generation()

    try:
        allowance = json.loads(
            paths.allowance_file(generation, agent_id).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        allowance = []

    matches = [h for h in allowance if h.startswith(args.hash)]
    if not matches:
        if not allowance:
            print(
                f"you have no inheritance allowance in generation {generation}: your lineage is "
                "in the stronger half of the population, so it is yours to keep improving.",
                file=sys.stderr,
            )
        else:
            print(
                f"{args.hash} is not in your allowance for generation {generation}. "
                f"You may inherit from: {', '.join(h[:8] for h in allowance)}",
                file=sys.stderr,
            )
        return 1
    commit = matches[0]

    if _dirty(worktree) and not args.force:
        print(
            "your worktree has uncommitted changes and inherit resets it. Run inherit as your "
            "first action of the generation, or pass --force to discard them.",
            file=sys.stderr,
        )
        return 1

    _git(worktree, "reset", "--hard", commit)
    source = store.read_attempt(paths, commit)
    who = source.agent_id if source else "?"
    score = "?" if source is None or source.score is None else f"{source.score:.4f}"
    print(f"adopted {commit[:8]} from {who} (score {score}); your worktree is now that tree.")
    print(f"Read .claude/shared/memory/{who}.md before you change anything.")
    return 0


# --- log / show / revert ------------------------------------------------------


def cmd_log(args) -> int:
    paths, _ = find_run()
    config = load_run_config(paths)
    if args.search:
        rows = store.search_attempts(paths, args.search)
    elif args.recent:
        rows = list(reversed(store.all_attempts(paths)))
    else:
        rows = store.leaderboard(paths, config.task.minimize, limit=10**6)
    if args.agent:
        rows = [a for a in rows if a.agent_id == args.agent]
    rows = rows[: args.number]
    if not rows:
        print("no attempts yet")
        return 0
    print(f"{'hash':<10}{'score':>10}  {'gen':>3}  {'agent':<10}{'status':<11}title")
    for a in rows:
        score = " ungraded" if a.score is None else f"{a.score:9.4f}"
        print(
            f"{a.commit_hash[:8]:<10}{score:>10}  {a.generation:>3}  "
            f"{a.agent_id:<10}{a.status or '-':<11}{a.title[:56]}"
        )
    return 0


def cmd_show(args) -> int:
    paths, _ = find_run()
    matches = [a for a in store.all_attempts(paths) if a.commit_hash.startswith(args.hash)]
    if not matches:
        print(f"no attempt matching {args.hash}", file=sys.stderr)
        return 1
    a = matches[0]
    print(f"commit     {a.commit_hash}")
    print(f"agent      {a.agent_id}")
    print(f"generation {a.generation}")
    print(f"origin     {a.origin}")
    print(f"score      {a.score}  ({a.status or 'ungraded'})")
    print(f"parent     {a.parent_hash[:8]}")
    print(f"time       {a.timestamp}")
    print(f"title      {a.title}")
    if a.metadata:
        print(f"metadata   {a.metadata}")
    if a.feedback:
        print(f"\n{a.feedback}")
    what = "--patch" if args.diff else "--stat"
    print("\n" + _git(paths.repo, "show", what, a.commit_hash))
    return 0


def cmd_revert(args) -> int:
    paths, agent_id = find_run()
    worktree = paths.worktree(agent_id)
    head = _git(worktree, "rev-parse", "HEAD")
    _git(worktree, "reset", "--hard", "HEAD~1")
    print(f"reverted {head[:8]}; now at {_git(worktree, 'rev-parse', '--short', 'HEAD')}")
    return 0


def cmd_stop(args) -> int:
    paths = Paths(Path(args.run_dir).resolve()) if args.run_dir else find_run()[0]
    paths.stop_file.write_text(utcnow(), encoding="utf-8")
    print(f"stop requested for {paths.run_dir}")
    return 0


# --- entrypoint ---------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="simple-evolve")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("start", help="set up a run and drive the generations")
    p.add_argument("-c", "--config", required=True)
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. agents.count=8")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("submit", help="commit this generation's candidate")
    p.add_argument("-m", "--message", required=True)
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("inherit", help="adopt a teammate's commit as your starting point")
    p.add_argument("hash")
    p.add_argument("--force", action="store_true", help="discard uncommitted changes")
    p.set_defaults(func=cmd_inherit)

    p = sub.add_parser("log", help="show attempts")
    p.add_argument("-n", "--number", type=int, default=20)
    p.add_argument("--recent", action="store_true", help="newest first instead of best first")
    p.add_argument("--agent")
    p.add_argument("--search")
    p.set_defaults(func=cmd_log)

    p = sub.add_parser("show", help="show one attempt")
    p.add_argument("hash")
    p.add_argument("--diff", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("revert", help="undo your last commit")
    p.set_defaults(func=cmd_revert)

    p = sub.add_parser("stop", help="stop a run")
    p.add_argument("run_dir", nargs="?")
    p.set_defaults(func=cmd_stop)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
