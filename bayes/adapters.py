"""Wiring the dual-track engine to the real Claude + SimpleEvolve machinery.

``DualTrackBayesianEngine`` is pure arithmetic; these two adapters supply its two
injected callbacks, using the SimpleEvolve package copied alongside:

- ``ClaudeChildGenerator`` — a ``claude -p`` call that turns parent Plans into
  N distinct child Plans (text only).
- ``SimpleEvolveExecutor`` — implements one child Plan on a git worktree, commits
  it, and grades it through ``simpleevolve.grading.grade_one``.

Both take a ``run_claude`` callable so the model dependency can be replaced in
tests; the default shells out to the ``claude`` CLI.
"""

from __future__ import annotations


import json
import os
import signal
import subprocess
from pathlib import Path

from simpleevolve import grading, store
from simpleevolve.config import Config
from simpleevolve.store import Paths
from simpleevolve.types import MEASURED_STATUSES, Attempt
from simpleevolve.workspace import create_worktree

from .engine import ExecutionResult
from .infra_types import (
    InfraHypothesis,
    MetricEstimate,
    RuntimeState,
    TransitionCase,
)
from .plans import Plan, PlanStore
from .runtime_state import build_runtime_state, save_state
from .trace_graph import build_graph, events_from_raw, save_graph

AGENT_SELF_KILL_RULE = (
    "- Never give `pkill -f` / `pgrep -f` a pattern that also occurs in this prompt or in CLAUDE.md (a script name, a module path). Your parent `claude` process carries the whole prompt in its command line, so the pattern matches it and you kill yourself: the generation ends with no commit. Stop a job you started by PID, captured at launch (`cmd & pid=$!; ... ; kill $pid`).\n"
)

_SEPARATOR = "<<<NEXT_PLAN>>>"


def _drop_to(uid: int):
    """A preexec hook that becomes ``uid`` before exec, or None.

    The point is what the child can READ. An agent running as the same user
    as the framework can read the grader, the prompt corpus and the tier
    definitions whatever the permission file says -- measured: both the
    grader source and the full corpus were readable from an agent's working
    directory, because `Bash` is allowed wholesale and `cat` does not
    consult Claude's permission rules.

    Dropping the group first is deliberate: setuid first would give away
    the privilege needed to setgid afterwards.
    """
    if uid <= 0:
        return None

    def hook():
        os.setgid(uid)
        os.setgroups([])
        os.setuid(uid)
        if os.getuid() != uid or os.geteuid() != uid:
            raise OSError(f"failed to drop to uid {uid}")
    return hook


def run_claude_cli(
    prompt: str,
    *,
    cwd: Path,
    model: str,
    max_turns: int = 0,
    timeout: int = 3600,
    effort: str = "",
    uid: int = 0,
    home: str = "",
    env_extra: dict | None = None,
) -> str:
    """The real default: one ``claude -p``, text out, no resume semantics.

    ``effort`` is passed as ``--effort``, not as the CLAUDE_EFFORT environment
    variable: the env var does not reach the request, and some gateway models
    reject the session's default value outright (bailian/glm-5.3 accepts only
    ``low`` or ``high``, so an inherited ``xhigh`` fails every call with
    "InvalidParameter: 'reasoning_effort' must be one of: 'low', 'high'").
    """
    cmd = [
        "claude",
        "-p",
        prompt,
        "--model",
        model,
        "--permission-mode",
        "auto",
        "--output-format",
        "text",
    ]
    if effort:
        cmd += ["--effort", effort]
    if max_turns > 0:
        cmd += ["--max-turns", str(max_turns)]
    env = dict(os.environ)
    if env_extra:
        # Per-call, never exported. One role can speak to a different
        # gateway or model than the rest of the run without the process
        # environment changing under everyone else -- the implement
        # agents keep whatever they were configured with.
        env.update({k: str(v) for k, v in env_extra.items()})
    if home:
        # A HOME of its own: the CLI needs somewhere writable, and the
        # framework's own ~/.claude holds this session's history, plans and
        # transcripts, which are not the agent's to read. Credentials travel
        # in the environment (ANTHROPIC_*), so nothing is lost by withholding
        # the directory.
        env["HOME"] = home
        # ...and a temp dir it owns. The CLI makes `/tmp/claude-<uid>` on
        # startup; /tmp is 0755 on some machines, and then a dropped agent
        # cannot create it and the call dies before its first turn. HOME is
        # provisioned for this uid by `isolation.setup`, which also verifies
        # this directory is writable, so point the whole temp family there
        # rather than depending on a mode nobody guaranteed.
        agent_tmp = Path(home) / "tmp"
        try:
            agent_tmp.mkdir(parents=True, exist_ok=True)
            env["TMPDIR"] = env["TMP"] = env["TEMP"] = str(agent_tmp)
        except OSError:
            pass        # keep the inherited temp dir rather than fail the call
    # Own session, then the uid drop: the agent's whole process tree gets its
    # own process group, so a timeout can kill it to the leaves. Killing only
    # `claude` (what subprocess.run(timeout=...) does) leaves grandchildren --
    # a timed-out implement agent's smoke bench.py -- alive as orphans holding
    # the GPU, and the next bench OOMs on the memory they never released.
    def _session_and_drop():
        os.setsid()
        drop = _drop_to(uid)
        if drop:
            drop()
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                env=env, preexec_fn=_session_and_drop)
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # After setsid, proc.pid is also the process-group id; killpg reaps
        # the agent and everything it spawned in one sweep.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.communicate()
        raise
    if proc.returncode != 0:
        # `claude -p` prints most failures (gateway errors, bad model ids) on
        # stdout, so stderr alone made this "claude failed: " with nothing after.
        said = err.strip()[-1000:] or out.strip()[-1000:]
        raise RuntimeError(f"claude failed (exit {proc.returncode}): {said}")
    return out.strip()


class ClaudeChildGenerator:
    """Generate N child Plans from the chosen parents."""

    PROMPT = """You are proposing code modifications for an optimization task.

{task}

{measurement}{parent_block}
Produce exactly {n} DISTINCT modification plans. Each plan is a self-contained,
concrete proposal (200-500 words): the specific change, the mechanism by which
it is expected to move the score, and what could go wrong. Do not write code
that implements them — a plan is a proposal, not a patch.

Separate consecutive plans with a line containing exactly: {sep}
Output nothing else.
"""

    def __init__(self, task_description: str, model: str = "sonnet", run_claude=None):
        self.task_description = task_description
        self.model = model
        self._run = run_claude or run_claude_cli

    def __call__(self, parents: list[Plan], n: int) -> list[str]:
        if parents:
            cited = "\n\n".join(
                f"PARENT {i + 1} (true score {p.true_score}):\n{p.text}"
                for i, p in enumerate(parents)
            )
            parent_block = f"Build on these parents:\n\n{cited}\n"
            feedbacks = [p.feedback for p in parents if p.feedback]
            measurement = (
                "The grader reported this per-stage timing for the leading parent "
                "(aim proposals at the measured bottleneck, not unmeasured stages):\n"
                f"{feedbacks[0]}\n"
            ) if feedbacks else ""
        else:
            parent_block = "There are no parents yet: propose from a blank slate.\n"
            measurement = ""
        prompt = self.PROMPT.format(
            task=self.task_description.strip(),
            measurement=measurement,
            parent_block=parent_block,
            n=n,
            sep=_SEPARATOR,
        )
        out = self._run(prompt, cwd=Path.cwd(), model=self.model)
        plans = [chunk.strip() for chunk in out.split(_SEPARATOR) if chunk.strip()]
        return plans[:n]


class SimpleEvolveExecutor:
    """Implement one Plan on a worktree and grade it through SimpleEvolve.

    A single worktree is reused across plans, reset to the parent's commit (or
    the seed HEAD) before each one. Git itself is run by the executor, not by
    the model — which preserves SimpleEvolve's "framework owns git" invariant.
    """

    IMPLEMENT = """You are implementing a cross-layer optimization in an inference
pipeline. Do the implementation deeply, not in one blind shot.

RECENT HISTORY (what earlier candidates in this search already learned)
------------------------------------------------------------------------
{memory}

THE TASK
--------
{task}

{measurement}Workflow — the whole job, not a formality:
1. Read CLAUDE.md and the grader at `.claude/grader/` until you know exactly what
   is measured and where the clock starts and stops.
2. Build a tiny local benchmark that reproduces the grader's number to within a
   few percent, and run it on the code AS IS before you edit anything.
3. Implement the plan FULLY and FAITHFULLY, and get it RUNNING. Use your benchmark
   as a smoke test — to confirm the edit executes and does not obviously break
   (crash, wrong output) — NOT to decide whether the plan is worth keeping. If
   it runs without error, LEAVE THE CHANGE IN. Do not revert because a local
   benchmark cannot confirm a speedup: the local harness measures a different
   prompt set on a noisy clock, so "no measurable gain here" is not evidence
   against the plan. The grader's objective gate is the only judge of whether
   it scores. A plan you ship is graded; a plan you revert costs the whole
   evaluation for nothing.

   You may NOT decline, refute, or silently skip the plan — that is not your
   call to make. If a symbol, mechanism, or structure the plan names does not
   exist in the tree, DO NOT stop: implement the closest faithful version of
   the plan's intent (the change it is reaching for, landed where it should
   land), and state the divergence in your final message. Whether the plan is
   a good idea, or whether it will pass the quality budget, is for the grader
   to measure — never for you to pre-judge and refuse.
4. Do not hoist work into module import time (the score is cold-start), and do
   not change what `run(...)` returns — correctness is a hard gate.

Do NOT commit and do NOT run `simple-evolve` — the harness owns commit boundaries.
When you are satisfied that you have implemented the plan faithfully, stop; your
final working tree is what gets graded. "Satisfied" means the change is landed
and runs — never that you judged the plan unworthy and left the tree unchanged.

THE PLAN TO IMPLEMENT
---------------------
{plan}
"""

    def __init__(
        self,
        paths: Paths,
        config: Config,
        task_dir: Path,
        plan_store: PlanStore | None = None,
        *,
        agent_id: str = "bayes-0",
        model: str = "sonnet",
        run_claude=None,
        require_runtime_metadata: bool = False,
    ):
        self.paths = paths
        self.config = config
        self.task_dir = task_dir
        self.plan_store = plan_store
        self.agent_id = agent_id
        self.model = model
        self._run = run_claude or run_claude_cli
        self.require_runtime_metadata = require_runtime_metadata
        # Cross-generation memory (Fix 4), refreshed by the driver before each
        # generation so the implement agent sees what earlier candidates ruled out.
        self.memory_text = ""
        self.worktree = create_worktree(paths, agent_id, config, task_dir)
        self._write_guide(config)

    def __call__(self, plan: Plan) -> ExecutionResult:
        """Implement then grade, serially (the simple, non-parallel path)."""
        commit = self.implement(plan)
        return self.grade(plan, commit)

    def implement(self, plan: Plan) -> str:
        """Run the implement agent in this executor's worktree and commit the
        result. Returns the commit hash. Safe to call concurrently across
        different executor instances (each owns its own worktree/branch)."""
        start = self._start_commit(plan)
        self._reset(start)
        (self.worktree / ".bayes_plan.md").write_text(plan.text, encoding="utf-8")
        measurement = ""
        for pid in plan.parent_ids:
            if self.plan_store is not None:
                parent = self.plan_store.get(pid)
                if parent and parent.feedback:
                    measurement = (
                        "The grader measured this for the parent you are building on "
                        f"(score {parent.true_score}):\n{parent.feedback}\n"
                    )
                    break
        # The baseline is the *unmodified seed measured as-is*: skip the implement
        # agent entirely, so the deep-iteration prompt cannot "improve" the seed
        # into a false starting point. The candidate loop below is where the deep
        # implement work belongs.
        if not (plan.metadata or {}).get("baseline"):
            self._run(
                self._implement_prompt(plan, measurement),
                cwd=self.worktree,
                model=self.model,
            )

        commit = self._commit(plan)
        attempt = Attempt(
            commit_hash=commit,
            agent_id=self.agent_id,
            title=(plan.text.splitlines()[0][:80] if plan.text else "bayes plan"),
            generation=plan.generation,
            parent_hash=start,
        )
        store.write_attempt(self.paths, attempt)
        return commit

    def _implement_prompt(self, plan: Plan, measurement: str) -> str:
        return self.IMPLEMENT.format(
            task=self.config.task.description.strip(),
            measurement=measurement,
            plan=plan.text,
            memory=self.memory_text or "(no history yet)",
        )

    def grade(self, plan: Plan, commit: str) -> ExecutionResult:
        """Benchmark one commit (serially, machine at rest) and canonicalise the
        result. ``commit`` is whatever ``implement`` returned."""
        if not commit:
            return ExecutionResult(
                commit_hash="", score=None, status="no_score",
                feedback="implement step produced no commit",
                require_runtime_metadata=self.require_runtime_metadata,
            )
        attempt = store.read_attempt(self.paths, commit) or Attempt(
            commit_hash=commit, agent_id=self.agent_id, title=plan.text[:80],
            generation=plan.generation, parent_hash="",
        )
        graded = grading.grade_one(self.paths, self.config, attempt)
        return self._result(commit, graded)

    def _result(self, commit: str, graded: Attempt) -> ExecutionResult:
        """Turn a graded attempt into a canonical ``ExecutionResult``.

        The score stays nullable: a crash/timeout keeps ``score=None`` instead of
        being silently rewritten to 0.0. A correctness-gate failure is surfaced
        as the ``incorrect`` status so it can never enter the leaderboard.
        """
        metadata = dict(graded.metadata or {})
        correctness = bool(
            (metadata.get("correctness") or {}).get("passed", True)
        )
        status = graded.status
        if status in MEASURED_STATUSES and not correctness:
            status = "incorrect"
        score = self._honest_score(commit, graded)
        trace_ref, state_ref = "", ""
        if self.require_runtime_metadata and correctness and status in MEASURED_STATUSES:
            trace_ref, state_ref = self._build_runtime_artifacts(commit, metadata)
        return ExecutionResult(
            commit_hash=commit,
            score=score,
            status=status,
            feedback=graded.feedback,
            metadata=metadata,
            runtime_state_ref=state_ref,
            trace_ref=trace_ref,
            correctness_passed=correctness,
            require_runtime_metadata=self.require_runtime_metadata,
        )

    def _build_runtime_artifacts(self, commit: str, metadata: dict) -> tuple[str, str]:
        """Build and persist the interaction graph + runtime state for a commit.

        Returns ``(trace_ref, state_ref)``. Runs only for comparable infra evals:
        the trace is measurement evidence for causal attribution, so it is written
        only when there is a real runtime to describe.
        """
        events = events_from_raw(metadata.get("trace_events") or [])
        graph = build_graph(events, workload_hash=commit[:8], environment_hash="cpu")
        trace_ref = commit[:8]
        save_graph(self.paths.traces / f"{trace_ref}.json", graph)

        objectives = {
            k: MetricEstimate(value=float(v), n=1)
            for k, v in (metadata.get("objectives") or {}).items()
        }
        environment = metadata.get("environment") or {}
        state = build_runtime_state(
            commit_hash=commit,
            objectives=objectives,
            graph=graph,
            hardware_fingerprint={"environment": environment},
            graph_ref=trace_ref,
        )
        state_ref = state.state_id
        save_state(self.paths.runtime_states / f"{state_ref}.json", state)
        return trace_ref, state_ref

    def _write_guide(self, config) -> None:
        """Write a CLAUDE.md into the worktree so the implement agent has the
        full task context.

        The bayes worktree is created by ``create_worktree`` alone — which,
        unlike simple-evolve's ``Run.setup``, does not call ``write_guide`` — so
        without this the agent is told to "read CLAUDE.md" that does not exist.
        It lives in the worktree's git exclude list, so it survives the
        ``git clean`` in ``_reset`` across plans.
        """
        guide = (
            "# Optimization task\n\n"
            + config.task.description.strip()
            + "\n\n"
            "## Rules\n\n"
            "- The grader at `.claude/grader/` is the real scoring source; read it.\n"
            "- Correctness is a hard gate: wrong output scores zero regardless of speed.\n"
            "- Do NOT move work into module import time to game the clock: the score is "
            "cold-start (import + run), so import-time hoisting buys nothing.\n"
            + AGENT_SELF_KILL_RULE +
            "- Do NOT commit and do NOT run `simple-evolve`: the harness owns commits.\n"
            "- Make real edits and run the seed's own `__main__` / local checks before you stop.\n"
            f"- Score direction: {'lower is better' if config.task.minimize else 'higher is better'}.\n"
        )
        (self.worktree / "CLAUDE.md").write_text(guide, encoding="utf-8")

    def _honest_score(self, commit: str, graded: Attempt) -> float | None:
        """Score on cold-start (import + run) speedup, not the scored call alone.

        ``grader.score`` is ``baseline / end_to_end``, which excludes import
        time — so a module that hoists its work (or the whole answer) into
        import scores absurdly high while being no faster in reality. The grader
        already writes the honest number, ``cold_start_speedup = baseline /
        (import_s + end_to_end_s)``, into ``eval_logs/<hash>/timing.json``;
        prefer it when present.

        Returns None (never a fabricated 0.0) when the attempt has no score.
        """
        try:
            tj = json.loads(
                (self.paths.eval_logs / commit[:8] / "timing.json").read_text(encoding="utf-8")
            )
            if tj.get("cold_start_speedup") is not None:
                return float(tj["cold_start_speedup"])
        except (OSError, ValueError, KeyError):
            pass
        return graded.score

    def _start_commit(self, plan: Plan) -> str:
        # Infra plans carry the parent state's commit in metadata; build on it so
        # lineage and the StateTransition attribution are real, not reset-to-seed.
        pc = (plan.metadata or {}).get("parent_commit")
        if pc:
            return pc
        for pid in reversed(plan.parent_ids):
            if self.plan_store is not None:
                parent = self.plan_store.get(pid)
                if parent and parent.commit_hash:
                    return parent.commit_hash
        return self._head()

    def _head(self) -> str:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=self.paths.repo, capture_output=True, text=True
        ).stdout.strip()
        return out or "HEAD"

    def _reset(self, commit: str) -> None:
        # Move HEAD, the index and the working tree all at once. The previous
        # ``git checkout -f <commit> -- .`` rewrote only the working tree content
        # and left HEAD on the last candidate's commit, so the next commit was
        # parented on the *wrong* commit — silently corrupting lineage and every
        # StateTransition attribution built on it.
        git = self._git()
        subprocess.run([*git, "reset", "--hard", commit], cwd=self.worktree, check=True)
        subprocess.run([*git, "clean", "-fdq"], cwd=self.worktree)

    def _git(self) -> list[str]:
        """``git``, trusting this worktree even when an agent uid owns it."""
        from speccomp.isolation import framework_git
        return framework_git(self.worktree)

    def _commit(self, plan: Plan) -> str:
        git = self._git()
        subprocess.run([*git, "add", "-A"], cwd=self.worktree, check=True)
        if (
            subprocess.run([*git, "diff", "--cached", "--quiet"], cwd=self.worktree).returncode
            == 0
        ):
            subprocess.run(
                [*git, "commit", "-q", "--allow-empty", "-m", "bayes: no-op"],
                cwd=self.worktree,
                check=True,
            )
        else:
            subprocess.run(
                [*git, "commit", "-q", "-m", "bayes: apply plan"],
                cwd=self.worktree,
                check=True,
            )
        sha = subprocess.run(
            [*git, "rev-parse", "HEAD"], cwd=self.worktree, capture_output=True, text=True
        ).stdout.strip()
        # A stable ref at creation time: the next candidate's ``reset --hard``
        # moves this branch elsewhere, and without a ref the commit would dangle
        # and eventually be garbage-collected while grading/storage still hold it.
        subprocess.run(
            [*git, "update-ref", f"refs/attempts/{sha}", sha],
            cwd=self.worktree,
            check=True,
        )
        return sha

# --- Structured hypothesis generation (Phase B) -------------------------------

_HYPOTHESIS_SCHEMA = """{
  "schema_version": 2,
  "summary": "one sentence",
  "target_bottleneck": "component | resource being relieved",
  "preconditions": {"parallelism": "tp4", "...": "..."},
  "operations": [
    {"layer": "scheduler|memory|runtime|kernel|communication|graph",
     "component": "e.g. all_reduce", "symbol": "function name or null",
     "action": "overlap | vectorize | cache | reorder | ...",
     "params": {}}
  ],
  "mechanism": "how the operations change the runtime",
  "expected_transition": {
    "relieved_bottlenecks": ["..."],
    "expected_new_bottlenecks": ["..."],
    "metric_ranges": {"speedup": [lo, hi]}
  },
  "invariants": ["numerics unchanged", "..."],
  "risks": ["..."],
  "falsification_tests": [
    {"metric": "speedup", "condition": "greedy decode reproduces reference",
     "minimum_effect": null or number}
  ],
  "evidence_refs": ["case id or empty"],
  "strategy": "the brood strategy key this one fills, or empty if none was asked for",
  "code_refs": [
    {"file": "path in your working directory, or the absolute path of an installed module's .py",
     "symbol": "a function, class or Class.method that file defines, which this plan changes"}
  ]
}"""


def validate_hypothesis(data: dict) -> InfraHypothesis:
    """Strictly coerce a single hypothesis dict into an ``InfraHypothesis``.

    Raises ``ValueError`` with a readable reason on any missing or malformed
    field, so a format failure can be fed back to the model for one repair.
    """
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    for key in ("summary", "target_bottleneck", "mechanism"):
        if not data.get(key):
            raise ValueError(f"missing or empty {key!r}")
    ops = data.get("operations")
    if not isinstance(ops, list) or not ops:
        raise ValueError("operations must be a non-empty list")
    for i, op in enumerate(ops):
        if not isinstance(op, dict) or not op.get("component") or not op.get("action"):
            raise ValueError(f"operations[{i}] needs component and action")
        if op.get("layer") not in ("scheduler", "memory", "runtime", "kernel", "communication", "graph", None):
            raise ValueError(f"operations[{i}] has unknown layer {op.get('layer')!r}")
    expected = data.get("expected_transition")
    if not isinstance(expected, dict):
        raise ValueError("expected_transition must be an object")
    refs = data.get("code_refs")
    if refs is not None:
        if not isinstance(refs, list):
            raise ValueError("code_refs must be a list")
        for i, ref in enumerate(refs):
            if not isinstance(ref, dict) or not str(ref.get("file") or "").strip() \
                    or not str(ref.get("symbol") or "").strip():
                raise ValueError(f"code_refs[{i}] needs a file and a symbol")
    try:
        return InfraHypothesis.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid hypothesis: {exc}") from exc


def parse_hypotheses(text: str) -> tuple[list[InfraHypothesis], list[str]]:
    """Parse a model response into typed hypotheses, collecting per-line errors.

    The model is not promised JSON Lines: it may emit a JSON array, a single
    object, a ``{"hypotheses": [...]}`` wrapper, or JSON wrapped in markdown
    fences. This parser accepts all of them, then falls back to one object per
    line.
    """
    valid: list[InfraHypothesis] = []
    errors: list[str] = []

    def _validate(item, where: str) -> None:
        try:
            valid.append(validate_hypothesis(item))
        except (ValueError, TypeError) as exc:
            errors.append(f"{where}: {exc}")

    stripped = "\n".join(
        l for l in text.splitlines() if not l.strip().startswith("```")
    )
    try:
        whole = json.loads(stripped)
    except json.JSONDecodeError:
        whole = None

    candidates: list | None = None
    if isinstance(whole, list):
        candidates = whole
    elif isinstance(whole, dict):
        if "summary" in whole and "operations" in whole:
            candidates = [whole]  # a single hypothesis object
        elif "hypotheses" in whole and isinstance(whole["hypotheses"], list):
            candidates = whole["hypotheses"]
        elif whole and all(isinstance(v, dict) for v in whole.values()):
            candidates = list(whole.values())  # {"0": {...}, "1": {...}}
    if candidates:
        for i, item in enumerate(candidates):
            _validate(item, f"item {i}")
        return valid, errors

    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        try:
            _validate(json.loads(line), f"line {lineno}")
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: not JSON ({exc})")
    return valid, errors


def _extract_json(text: str):
    """Best-effort extraction of a JSON value from a possibly fenced response.

    Returns a parsed dict/list, or None. Handles markdown fences and a JSON
    object that spans multiple lines (which a single-line scan would miss).
    """
    without_fences = "\n".join(
        l for l in text.splitlines() if not l.strip().startswith("```")
    )
    try:
        return json.loads(without_fences)
    except json.JSONDecodeError:
        pass
    # Scan for the first balanced { ... } or [ ... ] block.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = without_fences.find(opener)
        while start != -1:
            depth = 0
            for i in range(start, len(without_fences)):
                if without_fences[i] == opener:
                    depth += 1
                elif without_fences[i] == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(without_fences[start : i + 1])
                        except json.JSONDecodeError:
                            break
            start = without_fences.find(opener, start + 1)
    return None


def hypothesis_to_text(h: InfraHypothesis) -> str:
    """Render a hypothesis to prose — the ``Plan.text`` shown in CLI/tests."""
    ops = "; ".join(
        f"{op.layer}.{op.component}: {op.action}" for op in h.operations
    )
    new_bn = ", ".join(h.expected_transition.expected_new_bottlenecks) or "(none predicted)"
    tests = "; ".join(
        f"{t.metric} {t.condition}" for t in h.falsification_tests
    ) or "(none)"
    # Unverified references stay visible, flagged: the implementer is told to
    # land the closest faithful version when a named symbol is missing, and
    # it can only do that if it knows which one is.
    code = "; ".join(
        f"{r.get('file')}::{r.get('symbol')}"
        + ("" if r.get("verified", True) else " (NOT found in the parent's code)")
        for r in h.code_refs)
    return (
        f"{h.summary}\n"
        f"Target bottleneck: {h.target_bottleneck}\n"
        f"Operations: {ops}\n"
        + (f"Code: {code}\n" if code else "")
        + f"Mechanism: {h.mechanism}\n"
        f"Expected migration: relieve [{', '.join(h.expected_transition.relieved_bottlenecks)}] "
        f"-> new [{new_bn}]\n"
        f"Falsify: {tests}"
    )


def _state_block(state: RuntimeState, graph: bool = True) -> str:
    obj = state.objectives or {}
    objectives = "  ".join(f"{k}={m.value:.3g}" for k, m in obj.items())
    if not graph:
        # Ablation: no coarse component vocabulary. Let the agent locate the
        # hotspot itself (read the source, profile), rather than handing it a
        # single named "bottleneck" component.
        return (
            f"Current objectives: {objectives or '(none)'}\n"
            "The measured trace gives only a coarse stage breakdown; locate the "
            "real hotspot yourself by reading the source and profiling, and name "
            "your target accordingly."
        )
    bn = ", ".join(
        f"{b.component}({b.critical_share:.2f})" for b in (state.bottlenecks or []))
    if not bn:
        # "(none)" conflated two opposite readings. A grader that reports no
        # trace events at all (h3_video is one) produced a zero-node graph, so
        # this line said "no bottlenecks" to an agent that was being told, in
        # the same prompt, to attack the biggest one. An absence of data must
        # not render as a finding. `trace_nodes is None` means the record
        # predates the field, so the old wording is kept rather than guessed at.
        nodes = getattr(state, "trace_nodes", None)
        bn = ("(not measured: this grader reports no trace events, so no "
              "bottleneck could be computed -- profile it yourself)" if nodes == 0
              else "(none above the reporting threshold)" if nodes
              else "(none)")
    return (
        f"Current objectives: {objectives or '(none)'}\n"
        f"Current bottlenecks (critical share): {bn}"
    )


def _case_block(cases: list[TransitionCase]) -> str:
    rows = []
    for c in cases:
        outcome = c.outcome or {}
        delta = ", ".join(f"{k}={v:.3g}" for k, v in outcome.items())
        landed = f"; changed={c.code_diff_ref}" if c.code_diff_ref else "; changed=n/a"
        rows.append(
            f"- [{c.status}] target={c.hypothesis.target_bottleneck} "
            f"summary=\"{c.hypothesis.summary}\"; outcome: {delta or '-'}; "
            f"moved to {', '.join(c.transition.emerged) if c.transition else '-'}{landed}"
        )
    return "\n".join(rows) if rows else "(no past cases yet)"


class ClaudeHypothesisGenerator:
    """The HypothesisAgent: propose N structured ``InfraHypothesis`` objects.

    Reads the current runtime state, the critical path, optional counterfactual
    headroom/synergy and past transition cases, and must answer — for every
    candidate — the target bottleneck, the cross-layer operations, the mechanism,
    the expected migration and a falsification test. Output is JSONL, validated
    with a schema; a single format-repair retry is allowed before giving up.
    """

    PROMPT = (
        "You are the HypothesisAgent of an inference-infrastructure evolution "
        "system. Propose cross-layer code interventions, not single-operator "
        "micro-optimizations.\n\n"
        "RECENT SEARCH MEMORY (best so far, and what earlier generations already "
        "ruled out — do not re-propose a ruled-out mechanism)\n"
        "{memory}\n\n"
        "{context}"
        "RUNTIME STATE\n{state}\n\n"
        "{cases}"
        "{headroom}"
        "Produce exactly {n} DISTINCT hypotheses as JSON Lines (one JSON object "
        "per line, no prose, no code fences). Each object must follow this "
        "schema exactly:\n{schema}\n\n"
        "Every hypothesis must name a target bottleneck, list concrete "
        "cross-layer operations, name in `code_refs` the existing code it "
        "changes, state the mechanism, predict the bottleneck "
        "migration, and give at least one falsification test. Do not include "
        "future results — only what is shown above. Prefer targeting the "
        "component named under CURRENT BOTTLENECKS, but you may propose a new "
        "component when a mechanism genuinely calls for it."
    )

    def __init__(self, *, model: str = "sonnet", run_claude=None, cwd: Path | None = None,
                 check_refs=None):
        self.model = model
        self._run = run_claude or run_claude_cli
        # Optional ``(hypothesis) -> [problem, ...]`` over its ``code_refs``,
        # which also stamps each ref ``verified``. A problem anywhere buys the
        # same single repair round a schema error does.
        self.check_refs = check_refs
        # The call has tools, so its working directory is what it reads. It
        # used to be Path.cwd() -- the framework's own repo -- which put the
        # seed, the grader and the framework source in reach and the
        # candidate being extended out of it. The driver passes the parent's
        # checkout; the default keeps a bare generator working in tests.
        self.cwd = Path(cwd) if cwd else None

    def __call__(
        self,
        state: RuntimeState,
        cases: list[TransitionCase],
        n: int,
        *,
        headroom_block: str = "",
        memory_text: str = "",
        graph: bool = True,
        context_block: str = "",
        show_cases: bool = True,
    ) -> list[InfraHypothesis]:
        # ``show_cases=False`` when ``memory_text`` already lists every case:
        # the speccomp driver's lineage table does, and the same history twice
        # over is context spent on repetition.
        cases_text = ("PAST TRANSITION CASES (successes and failures; they are the only "
                      "evidence you may treat as history)\n" + _case_block(cases) + "\n\n"
                      if show_cases else "")
        prompt = self.PROMPT.format(
            context=context_block,
            state=_state_block(state, graph=graph),
            cases=cases_text,
            headroom=headroom_block,
            memory=memory_text or "(no memory yet)",
            n=n,
            schema=_HYPOTHESIS_SCHEMA,
        )
        cwd = self.cwd or Path.cwd()
        out = self._run(prompt, cwd=cwd, model=self.model)
        valid, errors = parse_hypotheses(out)
        ref_errors = self._ref_errors(valid)
        if (not valid and errors) or ref_errors:
            # One repair attempt: hand the model its own errors, not a blank ask.
            repair = self._run(
                f"Your hypotheses failed {'validation' if ref_errors else 'schema validation'}. "
                "Fix every error and "
                "re-emit all objects as JSON Lines only.\n\nErrors:\n"
                + "\n".join(errors + ref_errors)
                + "\n\nOriginal output:\n"
                + out,
                cwd=cwd,
                model=self.model,
            )
            fixed, _ = parse_hypotheses(repair)
            # A repair must not cost hypotheses: one that comes back with
            # fewer valid objects than it was handed loses to the original,
            # whose unresolved references then stay marked unverified.
            if len(fixed) >= len(valid):
                valid = fixed
                self._ref_errors(valid)
        return valid[:n]

    def _ref_errors(self, hypotheses: list[InfraHypothesis]) -> list[str]:
        if self.check_refs is None:
            return []
        out = []
        for i, h in enumerate(hypotheses):
            out += [f"hypothesis {i} ({h.summary[:60]}): {why}" for why in self.check_refs(h)]
        return out
