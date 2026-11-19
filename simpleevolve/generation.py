"""The generation loop: spawn every agent, wait for all of them, grade, repeat.

Three things this file no longer has to do, all of them consequences of the
barrier rather than of extra care:

- **No daemon to supervise.** Grading is a function call between generations, so
  there is no separate process that can die silently and leave every agent
  blocked in `eval` forever — the failure the old design called "the one that
  hides itself".
- **No session plumbing.** Each generation is a fresh ``claude -p``, so nothing
  needs to be SIGINT-ed to inject a prompt, no session id has to be recovered
  from a log, and a broken transcript cannot poison a restart.
- **No stall watchdog.** An agent is either finished or past the generation's
  deadline. There is no "silent but legitimately blocked on grading" state to
  detect, so there is no exemption to bound.

What replaces all of it is one deadline per generation.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from . import population, store
from .config import Config
from .grading import grade_generation
from .prompts import build_prompt, write_guide
from .store import Paths
from .workspace import create_worktree

logger = logging.getLogger(__name__)

MEMORY_HEADER = """# Memory — {agent_id}

Append one entry per generation, newest last. This file is the only thing that
survives your session; every other agent can read it.
"""

SETTLED_HEADER = """# Settled

Cross-agent conclusions, rewritten periodically by the highest-scoring agent.
Empty until the first consolidation.
"""


# Variables that describe the Claude Code session that *launched* the run rather
# than the run itself. Inheriting them makes every agent a child of whoever
# started the orchestrator: the same session id, the same messaging socket, and —
# the one that changes results — the launcher's reasoning effort. A run whose
# behaviour depends on the shell it was started from is not comparable with
# another run, which is the whole point of keeping the rest of the environment
# pinned. ANTHROPIC_* and the other CLAUDE_CODE_* settings are deliberately NOT
# here: redirecting the endpoint or the context window is how an operator points
# a run at a different model, and that belongs to the run.
LAUNCHER_ENV = (
    "CLAUDECODE",
    "CLAUDE_PID",
    "CLAUDE_EFFORT",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_MESSAGING_SOCKET",
    "CLAUDE_CODE_MESSAGING_TOKEN",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_EXECPATH",
)


def _clean_env(worktree: Path, effort: str = "") -> dict:
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    for name in LAUNCHER_ENV:
        env.pop(name, None)
    # Set explicitly or not at all, and recorded in the run's config.yaml either
    # way, so a run documents the effort it was measured at.
    if effort:
        env["CLAUDE_EFFORT"] = effort
    venv = worktree / ".venv"
    env["UV_PROJECT_ENVIRONMENT"] = str(venv)
    if (venv / "bin").is_dir():
        env["VIRTUAL_ENV"] = str(venv)
        env["PATH"] = f"{venv / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    return env


@dataclass
class Handle:
    agent_id: str
    process: subprocess.Popen
    log_path: Path

    @property
    def alive(self) -> bool:
        return self.process.poll() is None


class Run:
    def __init__(self, paths: Paths, config: Config, task_dir: Path):
        self.paths = paths
        self.config = config
        self.task_dir = task_dir
        self.agent_ids = [f"agent-{i + 1}" for i in range(config.agents.count)]
        self._handles: list[Handle] = []

    # --- setup ---

    def setup(self) -> None:
        self.paths.memory.mkdir(parents=True, exist_ok=True)
        if not self.paths.settled.exists():
            self.paths.settled.write_text(SETTLED_HEADER, encoding="utf-8")
        for agent_id in self.agent_ids:
            worktree = create_worktree(self.paths, agent_id, self.config, self.task_dir)
            write_guide(worktree, agent_id, self.config, self.paths)
            memory = self.paths.memory_file(agent_id)
            if not memory.exists():
                memory.write_text(MEMORY_HEADER.format(agent_id=agent_id), encoding="utf-8")

    # --- the loop ---

    def run(self) -> None:
        try:
            for generation in range(self.config.run.generations):
                if self.paths.stop_file.exists():
                    logger.info("STOP file present, ending before generation %d", generation)
                    return
                self._run_generation(generation)
        finally:
            self.stop_all()

    def _run_generation(self, generation: int) -> None:
        allowances = population.compute_allowances(
            self.paths, self.agent_ids, self.config.task.minimize
        )
        consolidator = self._consolidator(generation)

        # Both of these must be on disk before any agent starts: the agents read
        # them through `submit` and `inherit`.
        self.paths.generation_file.write_text(str(generation), encoding="utf-8")
        for agent_id, allowance in allowances.items():
            target = self.paths.allowance_file(generation, agent_id)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(allowance, indent=2), encoding="utf-8")

        self._handles = [
            self._spawn(
                agent_id,
                generation,
                build_prompt(
                    self.paths,
                    self.config,
                    agent_id,
                    generation,
                    allowances[agent_id],
                    self.agent_ids,
                    consolidator,
                ),
            )
            for agent_id in self.agent_ids
        ]
        offered = sum(1 for a in allowances.values() if a)
        logger.info(
            "generation %d: %d agents running, %d may inherit, consolidator=%s",
            generation,
            len(self._handles),
            offered,
            consolidator or "-",
        )

        self._barrier()
        self._handles = []

        graded = grade_generation(self.paths, self.config, generation)
        submitted = {a.agent_id for a in graded}
        missing = [a for a in self.agent_ids if a not in submitted]
        if missing:
            logger.warning(
                "generation %d: no candidate from %s", generation, ", ".join(sorted(missing))
            )
        best = store.best_attempt(self.paths, self.config.task.minimize)
        logger.info(
            "generation %d done: %d graded, run best %s",
            generation,
            len(graded),
            "-" if best is None else f"{best.score:.4f} ({best.agent_id})",
        )

    def _consolidator(self, generation: int) -> str | None:
        """Who also rewrites SETTLED.md this generation.

        The highest-scoring agent, chosen by the orchestrator rather than
        volunteered for, so exactly one agent does it and no two agents can pick
        each other. Never in generation 0: there is nothing to consolidate.
        """
        every = self.config.cadence.consolidate_every
        if every <= 0 or generation == 0 or generation % every != 0:
            return None
        best = store.best_attempt(self.paths, self.config.task.minimize)
        return best.agent_id if best else None

    # --- processes ---

    def _spawn(self, agent_id: str, generation: int, prompt: str) -> Handle:
        worktree = self.paths.worktree(agent_id)
        cmd = [
            "claude",
            "-p",
            prompt,
            "--model",
            self.config.agents.model,
            # Must be a CLI flag: in headless `-p` mode a project-level
            # permissions.defaultMode is silently downgraded back to `default`.
            "--permission-mode",
            "auto",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if self.config.agents.max_turns > 0:
            cmd += ["--max-turns", str(self.config.agents.max_turns)]

        log_path = self.paths.logs / f"{agent_id}.gen{generation}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            log.write(
                json.dumps({"type": "simpleevolve", "generation": generation, "prompt": prompt})
                + "\n"
            )
        log = log_path.open("a", encoding="utf-8")
        err = (self.paths.logs / f"{agent_id}.err").open("a", encoding="utf-8")
        process = subprocess.Popen(
            cmd,
            cwd=worktree,
            stdout=log,
            stderr=err,
            # Its own process group, so stopping it reaches the whole agent tree
            # (the CLI plus whatever it spawned) and not just the parent.
            start_new_session=True,
            env=_clean_env(worktree, self.config.agents.effort),
        )
        logger.info("started %s (pid %d, log %s)", agent_id, process.pid, log_path.name)
        return Handle(agent_id, process, log_path)

    def _barrier(self) -> None:
        """Block until every agent has exited, or the generation's time is up.

        Nothing is graded until this returns, which is what makes a wall-clock
        score trustworthy: the machine is idle for the measurement.
        """
        deadline = time.monotonic() + self.config.run.generation_timeout
        while time.monotonic() < deadline:
            if all(not h.alive for h in self._handles):
                return
            if self.paths.stop_file.exists():
                logger.info("STOP file present, cutting the generation short")
                break
            time.sleep(self.config.run.poll_seconds)
        for handle in self._handles:
            if handle.alive:
                logger.info("%s did not finish in time, stopping it", handle.agent_id)
                self._stop(handle)

    def _stop(self, handle: Handle) -> None:
        """Escalate until the process group is gone.

        This returns only once the agent is actually dead, because grading walks
        the same git repo the agent was committing in.
        """
        if not handle.alive:
            return
        for sig, grace in ((signal.SIGINT, 15), (signal.SIGTERM, 5)):
            try:
                os.killpg(os.getpgid(handle.process.pid), sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                handle.process.wait(grace)
                return
            except subprocess.TimeoutExpired:
                continue
        handle.process.kill()
        handle.process.wait(5)

    def stop_all(self) -> None:
        for handle in self._handles:
            self._stop(handle)
        self._handles = []
