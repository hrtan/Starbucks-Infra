"""Exercise isolation against the real machinery, as the real uid.

Unit tests check the boundary with synthetic directories. This builds an
actual agent worktree from the actual task file and then does, as the
agent's own uid, the things an agent does every generation: write its
overlay, run git, read the engine it is paid to change, and try to read
the measurement it is not. Every answer comes from a syscall, not from a
mode bit.

    python3 tools/isolation_livecheck.py [--task examples/vllm_spec/task.yaml] [--claude]

``--claude`` adds one real `claude -p` call as the dropped uid. That is
the check no amount of filesystem reasoning covers -- credentials, the
CLI's own writable state, the node binary -- and it costs one API call.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simpleevolve.config import load_config          # noqa: E402

from simpleevolve.workspace import create_run, create_worktree  # noqa: E402
from speccomp import isolation                        # noqa: E402

OK, BAD = "  PASS", "  FAIL"


def as_uid(uid: int, code: str, cwd: Path, *argv: str, env: dict | None = None):
    """Run a snippet as ``uid`` and return (rc, stdout, stderr)."""
    hook = isolation._as_uid(uid) if uid else None
    e = dict(os.environ)
    if os.environ.get("SPEC_AGENT_HOME"):
        e["HOME"] = os.environ["SPEC_AGENT_HOME"]
    e.update(env or {})
    p = subprocess.run([sys.executable, "-c", code, *argv], cwd=cwd, env=e,
                       capture_output=True, text=True, timeout=120, preexec_fn=hook)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


READ = "import sys; open(sys.argv[1]).read(16); print('read')"
WRITE = ("import sys,os; p=os.path.join(sys.argv[1],'.livecheck'); "
         "open(p,'w').write('x'); os.unlink(p); print('wrote')")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="examples/vllm_spec/task.yaml")
    ap.add_argument("--claude", action="store_true", help="also make one real API call as the uid")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    config, task_dir = load_config(args.task)
    scratch = Path(tempfile.mkdtemp(prefix="livecheck-"))
    # The real run builder: git repo, seed, private copies, grader venv.
    # Reaching past it with a hand-made directory would be testing a layout
    # that no run actually has.
    config.run.run_dir = str(scratch / "run")
    paths = create_run(config, task_dir)

    print(f"task      {Path(args.task).resolve()}")
    print(f"scratch   {scratch}")
    print(f"euid      {os.geteuid()}\n")

    iso = isolation.setup(paths, task_dir, config)
    print(iso.render(), "\n")
    config.spec.agent_uid = iso.uid
    uid = iso.uid
    # Every probe runs with the HOME the agent actually gets. Without it
    # git reads root's config, which is not the configuration under test.
    agent_home = str(Path(paths.agents) / ".home")
    os.environ["SPEC_AGENT_HOME"] = agent_home

    def cleanup():
        # In a finally, not at the end: an early return used to leave the
        # checkout at 0700 with tripwires in it, which is how this tool
        # last dirtied the repository it was diagnosing.
        isolation.restore(iso.changed_modes)
        isolation.unplant(paths, task_dir)
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)

    try:
        return _checks(paths, task_dir, config, iso, uid, agent_home, args)
    finally:
        cleanup()


def _checks(paths, task_dir, config, iso, uid, agent_home, args) -> int:
    failures: list[str] = []

    def check(label: str, want_ok: bool, rc: int, err: str = "") -> None:
        good = (rc == 0) if want_ok else (rc != 0)
        print(f"{OK if good else BAD}  {label}")
        if not good:
            failures.append(label + (f" -- {err.splitlines()[-1][:120]}" if err else ""))

    print("building a real worktree through the real create_worktree()...")
    try:
        wt = create_worktree(paths, "live-0", config, task_dir)
    except Exception as exc:                       # noqa: BLE001
        print(f"{BAD}  create_worktree: {exc}")
        return 1
    print(f"worktree  {wt}\n")

    print("--- what the agent MUST be able to do ---")
    rc, _, err = as_uid(uid, WRITE, wt, str(wt))
    check("write in its own worktree", True, rc, err)
    rc, _, err = as_uid(uid, "import subprocess,sys; "
                        "p=subprocess.run(['git','status','--short'],capture_output=True,text=True); "
                        "sys.stderr.write(p.stderr); sys.exit(p.returncode)", wt)
    check("run git in the worktree", True, rc, err)
    rc, _, err = as_uid(uid, "import subprocess,sys; "
                        "p=subprocess.run(['git','diff'],capture_output=True,text=True); "
                        "sys.stderr.write(p.stderr); sys.exit(p.returncode)", wt)
    check("run git diff (how an agent reviews its own change)", True, rc, err)

    vllm = Path("/opt/venv/lib/python3.12/site-packages/vllm/__init__.py")
    if vllm.exists():
        rc, _, err = as_uid(uid, READ, wt, str(vllm))
        check("read the vLLM source it must modify", True, rc, err)
    model = Path(config.spec.model_dir or "")
    if model.exists():
        rc, _, err = as_uid(uid, READ, wt, str(model / "config.json"))
        check("read the model checkpoint it benchmarks against", True, rc, err)

    home = Path(paths.agents) / ".home"
    if uid:
        rc, _, err = as_uid(uid, WRITE, home, str(home))
        check("write in its HOME", True, rc, err)
    for name in (".claude/memory.md", ".claude/settings.local.json", "CLAUDE.md"):
        f = wt / name
        if f.exists():
            rc, _, err = as_uid(uid, READ, wt, str(f))
            check(f"read its own {name}", True, rc, err)

    print("\n--- what the agent MUST NOT be able to do ---")
    for label, target in [
        ("read the grader source", task_dir / "grader"),
        ("read the prompt corpus", task_dir / "taskdata"),
        ("read the run's private dir", Path(paths.private)),
        ("read the framework source (tiers, watchdog)", Path(__file__).resolve().parent.parent / "speccomp"),
    ]:
        if not target.exists():
            continue
        probe = ("import os,sys\nnames=os.listdir(sys.argv[1])\n"
                 "open(os.path.join(sys.argv[1],names[0])).read(16)\nprint('LEAK')\n")
        p = subprocess.run([sys.executable, "-c", probe, str(target)], capture_output=True,
                           text=True, preexec_fn=isolation._as_uid(uid) if uid else None,
                           env={**os.environ, "HOME": agent_home})
        if uid:
            check(label, False, p.returncode, p.stdout)
        else:
            print(f"  SKIP  {label} (no privilege separation on this machine)")

    if args.claude:
        print("\n--- one real claude call as the dropped uid ---")
        from bayes.adapters import run_claude_cli
        try:
            out = run_claude_cli("Reply with exactly: ALIVE", cwd=wt,
                                 model=config.agents.model, max_turns=1, timeout=300,
                                 effort=config.agents.effort, uid=uid, home=str(home))
            print(f"{OK}  claude ran as uid {uid}: {out[:60]!r}")
        except Exception as exc:                   # noqa: BLE001
            print(f"{BAD}  claude as uid {uid}: {str(exc)[:400]}")
            failures.append("real claude call as the dropped uid")

    print("\n" + ("ALL CHECKS PASSED" if not failures
                  else f"{len(failures)} PROBLEM(S):\n  - " + "\n  - ".join(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
