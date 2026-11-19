"""The grader contract, and how a grader is invoked.

A grader is any class with an ``evaluate()`` method that returns a float, or a
dict with a ``score`` key. It is *duck-typed on purpose*: the worker never
imports simpleevolve, so a task's grader venv only needs the task's own
dependencies. ``Grader`` below is a convenience base, not a requirement.

Attributes the framework sets before calling ``evaluate()``:

``codebase_path``  a detached checkout of the commit under test. Force-removed
                   afterwards, so nothing written here survives.
``private_dir``    the run's private tree — answer keys, fixtures. The only
                   path agents cannot read.
``eval_logs_dir``  a per-attempt directory that *does* survive. Write
                   diagnostics here.
``args``           ``grader.args`` from task.yaml.
``timeout``        seconds; the framework kills the worker at this bound.
"""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path


def _descendants(pid: int) -> list[int]:
    """Every live descendant of ``pid``, from /proc. Empty where /proc is absent."""
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return []
    for name in entries:
        if not name.isdigit():
            continue
        try:
            stat = Path(f"/proc/{name}/stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(name))
    out, todo = [], [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            out.append(child)
            todo.append(child)
    return out


# Grader processes currently running under _run_reaping, so that a stop
# signal to this process can take their trees down too (see install_reaper).
_ACTIVE: set = set()


def _kill_tree(proc) -> None:
    """SIGKILL ``proc`` and every descendant, snapshotted while it still lives."""
    import signal
    doomed = _descendants(proc.pid)
    try:
        proc.kill()
    except OSError:
        pass
    for pid in doomed:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def reap_active() -> None:
    """Kill every grader tree still running under ``_run_reaping``."""
    for proc in list(_ACTIVE):
        if proc.poll() is None:
            _kill_tree(proc)


def install_reaper() -> None:
    """Take running grader trees down when this process is stopped or exits.

    Call once, from the main thread, in a long-lived process that grades
    (the speccomp driver). Without it, stopping the driver -- SIGTERM from a
    supervisor or by hand -- left the model server running: on 2026-11-10 a
    `vLLM-Omni::DiffusionWorker` survived the driver's SIGTERM, reparented to
    init and still holding the GPU, and had to be found and killed by PID.
    SIGINT needs no handler: it raises KeyboardInterrupt and the atexit hook
    runs. SIGKILL cannot be caught by anything.
    """
    import atexit
    import signal
    atexit.register(reap_active)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        prev = signal.getsignal(sig)

        def handler(signum, frame, prev=prev):
            reap_active()
            if callable(prev):
                prev(signum, frame)
                return
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        signal.signal(sig, handler)


def _run_reaping(cmd: list[str], *, input: str | None = None, timeout: float, **kw):
    """``subprocess.run(..., capture_output=True, text=True)`` that, on timeout,
    kills the child's whole process tree rather than the child alone.

    ``subprocess.run`` SIGKILLs only the direct child. A grader that runs a
    model server in a grandchild (vLLM-Omni's DiffusionWorker on h3_video) then
    never reaches its own cleanup, and the engine is reparented to init still
    holding ~116 GiB of HBM -- so the next candidate fails to load, and its
    failure is recorded against the candidate. The tree is snapshotted while
    the child is still alive, because once it dies the chain to the grandchild
    is gone. Raises ``subprocess.TimeoutExpired`` like ``subprocess.run``.
    """
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if input is not None else None,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    _ACTIVE.add(proc)
    try:
        out, err = proc.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_tree(proc)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass
        raise subprocess.TimeoutExpired(cmd, timeout) from exc
    finally:
        _ACTIVE.discard(proc)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


class Grader:
    codebase_path: str = ""
    private_dir: str = ""
    eval_logs_dir: str = ""
    args: dict = {}
    timeout: int = 600

    def evaluate(self) -> float | dict:
        raise NotImplementedError

    # --- helpers a task grader will otherwise rewrite every time ---

    def fail(self, reason: str) -> dict:
        return {"score": 0.0, "feedback": reason, "metadata": {"failed": True}}

    def score(self, value: float, feedback: str = "", **metadata) -> dict:
        return {"score": float(value), "feedback": feedback, "metadata": metadata}

    def run_json(self, script: str, timeout: int | None = None) -> dict:
        """Run a script in the codebase and parse the last JSON line it prints.

        Scanning for the last ``{``-prefixed line rather than parsing the whole
        of stdout, because a program under optimization prints warnings.
        """
        proc = _run_reaping(
            [self.python(), "-c", script],
            cwd=self.codebase_path,
            timeout=timeout or self.timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[-2000:])
        for line in reversed(proc.stdout.strip().splitlines()):
            if line.lstrip().startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"no JSON on stdout. stderr: {proc.stderr.strip()[-500:]}")

    def python(self) -> str:
        import sys

        return sys.executable


_WORKER = textwrap.dedent(
    """
    import importlib, json, sys, traceback

    payload = json.loads(sys.stdin.read())
    try:
        module_name, _, class_name = payload["entrypoint"].rpartition(":")
        cls = getattr(importlib.import_module(module_name), class_name)
        grader = cls()
        for key in ("codebase_path", "private_dir", "eval_logs_dir", "args", "timeout"):
            setattr(grader, key, payload[key])
        result = grader.evaluate()
        if not isinstance(result, dict):
            result = {"score": float(result)}
        print("<<<RESULT>>>" + json.dumps(result))
    except BaseException as exc:
        print("<<<ERROR>>>" + json.dumps(
            {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        ))
    """
)


def grade_commit(
    grader_python: Path,
    entrypoint: str,
    codebase_path: Path,
    private_dir: Path,
    eval_logs_dir: Path,
    args: dict,
    timeout: int,
) -> dict:
    """Run the task's grader in its own venv. Raises on grader failure.

    Returns ``{"score": float, "feedback": str, "metadata": dict}``.
    """
    eval_logs_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "entrypoint": entrypoint,
        "codebase_path": str(codebase_path),
        "private_dir": str(private_dir),
        "eval_logs_dir": str(eval_logs_dir),
        "args": args,
        "timeout": timeout,
    }
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["VIRTUAL_ENV"] = str(Path(grader_python).parent.parent)
    proc = _run_reaping(
        [str(grader_python), "-c", _WORKER],
        input=json.dumps(payload),
        # A hard bound above the grader's own: the grader may enforce `timeout`
        # internally, and if it fails to, this is what stops the run wedging --
        # and, since it kills the tree, what stops a wedged engine outliving it.
        timeout=timeout + 120,
        env=env,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("<<<RESULT>>>"):
            result = json.loads(line[len("<<<RESULT>>>") :])
            result.setdefault("feedback", "")
            result.setdefault("metadata", {})
            return result
        if line.startswith("<<<ERROR>>>"):
            payload = json.loads(line[len("<<<ERROR>>>") :])
            raise RuntimeError(payload["error"] + "\n" + payload["traceback"][-2000:])
    raise RuntimeError(
        f"grader produced no result (exit {proc.returncode})\n"
        f"stdout: {proc.stdout[-1000:]}\nstderr: {proc.stderr[-2000:]}"
    )
