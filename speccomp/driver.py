"""Drive the specialising compiler over a task — resumably.

    python -m speccomp.driver --task examples/qwen_decode/task.yaml --check
    python -m speccomp.driver --task examples/qwen_decode/task.yaml --run-dir RUN --generations 8

One generation = one pass of the InfraEvolutionEngine (hypotheses -> ICL judge
-> four gates -> Top-K implemented concurrently -> serial measurement), with
the compiler context (target, static facts, contract, roofline, recipes)
injected into every agent prompt, recipes distilled from the generation's
transitions, and the roofline / plateau stopping rule checked afterwards.

``--no-context`` and ``--no-recipes`` are the ablation switches: the first runs
the plain infra engine prompts (no target / facts / roofline / recipes), the
second keeps everything but the recipe library.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bayes.adapters import ClaudeHypothesisGenerator, run_claude_cli
from bayes.calibration import MIN_SAMPLES_FOR_BIAS, utcnow
from bayes.case_retrieval import CaseRetriever
from bayes.icl_judge import ICLJudge
from bayes.infra_engine import BaselineMeasurementError, InfraEvolutionEngine, TransitionArchive
from bayes.engine import ExecutionResult
from bayes.infra_types import (
    ExpectedTransition,
    FalsificationTest,
    ICLJudgment,
    InfraHypothesis,
    InfraOperation,
)
from bayes.plans import PlanStore
from bayes.runtime_state import load_state
from simpleevolve.config import Config, _build, load_config
from simpleevolve.store import Paths
from simpleevolve.types import Attempt
from simpleevolve.workspace import create_run, create_worktree

from . import measured as measured_ctx
from .context import CompilerContext
from .executor import SpecExecutor
from . import broodplan
from .recipes import RecipeLibrary, as_mapping
from . import audit
from . import dossier as dsr
from . import coderefs, intervention, mutations, selfcheck
from .roofline import build_report, should_stop
from .spec import SpecializationSpec
from .target import TargetProfile

SEED_TEXT = "Baseline: leave the general engine unchanged and measure it as-is."
# Consecutive generations without a single measured candidate before giving up.
#
# Raised from 2 after r7: under a tier-3 quality budget a barren generation no
# longer means "the agents cannot produce working code". It can equally mean
# the gate rejected a working candidate, and rejection is the normal cost of
# searching near a budget's edge -- the first real candidate of that run was a
# measured 1.723x and was rejected. Two strikes abandons a 50-generation run
# on two such draws. This bound exists to stop a run that is genuinely stuck,
# not to stop one that is exploring.
# Disabled by operator instruction (was 12): the run must not stop for a
# barren streak; the parent-step + brood reallocation response still runs.
MAX_BARREN_GENERATIONS = 10**9
PROGRESS_FIELDS = ["gen", "evals", "best_so_far", "wall_elapsed_s", "n_claude_calls", "n_cases",
                   "min_roofline_fraction", "plans_anchored"]


def migrate_progress(path: Path, rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Bring an existing progress.csv up to the current columns.

    A resume writes new rows with ``DictWriter(fieldnames=PROGRESS_FIELDS)``
    while the file keeps the header it was created with, so adding a column
    silently writes N+1 values under N headings and every later row is
    misaligned by one. Resuming the same ``--run-dir`` is the normal way
    these runs are driven, so the header is upgraded once, in place, with
    the missing cells left blank -- blank being the honest value for a
    generation that ran before the column existed.

    Written to a temporary file and renamed, so an interrupted migration
    leaves the original intact rather than a half-written curve.
    """
    present = [c for c in (rows[0].keys() if rows else []) if c]
    if not rows or present == PROGRESS_FIELDS:
        return rows, PROGRESS_FIELDS
    missing = [c for c in PROGRESS_FIELDS if c not in present]
    # Columns this version does not know are kept rather than dropped: the
    # file may have been written by a newer driver, and silently deleting a
    # curve someone recorded is worse than carrying a column we ignore.
    extra = [c for c in present if c not in PROGRESS_FIELDS]
    if not missing:
        return rows, present
    fields = PROGRESS_FIELDS + extra
    tmp = path.with_suffix(".csv.migrating")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    tmp.replace(path)
    print(f"  [progress.csv] added column(s) {', '.join(missing)} to {len(rows)} existing "
          "row(s), blank where that generation predates them", flush=True)
    return [{k: r.get(k, "") for k in fields} for r in rows], fields


def roofline_cells(frac: float | None) -> tuple[float | str, str]:
    """The two renderings of a roofline fraction: CSV cell, then status line.

    One function so the file and the console cannot disagree about what "no
    floor" looks like. Both cases were wrong in their own way: the console
    printed ``frac or 0`` as "0.0%", which reads as an engine catastrophically
    far from its floor rather than as a machine nobody measured, and the CSV
    wrote the blank with ``if frac``, which also swallowed a legitimate 0.0.
    An absent floor is ``None``, and only ``None``.
    """
    if frac is None:
        return "", "n/a"
    return round(frac, 4), f"{frac:.1%}"


# --- claude call accounting ---------------------------------------------------

# Every call kind that runs after isolation is set up, and so can be run as the
# agent uid. All of them are the same `claude -p` with the same wholesale Bash,
# so a root call reads straight past the 0700 the grader is locked behind. This
# used to be "implement" alone, on the theory that the hypothesis and judge
# calls never touch a worktree -- but they do not need to: the hypothesis
# transcripts of one compablation run `sed`-ed the grader's timing code and
# listed its taskdata from the framework directory they ran in. The dossier is
# absent only because it runs before there is a uid to drop to.
DROPPED_KINDS = frozenset({"implement", "hypothesis", "judge", "broodplan", "audit"})


class ImplementInfraFailure(RuntimeError):
    """Every plan in a generation failed on machinery, not on content.

    Distinct from a barren generation, which means the agents genuinely
    proposed nothing measurable and which the run answers by stepping the
    parent back and re-weighting the brood. That response is useless against
    a broken worktree, an unwritable repository or a git that cannot commit:
    the next generation fails the same way, and the run quietly spends its
    budget discovering that. Raised so a run stops with the reason visible.
    """


class LoggingClaude:
    """Counts claude calls and appends one row per call to call_log.csv."""

    def __init__(self, call_log: Path, effort: str = "", uid: int = 0, home: str = ""):
        self.effort = effort
        # The uid every kind in DROPPED_KINDS runs as; 0 means isolation is
        # off and nothing drops. Each of those kinds must therefore be given a
        # cwd that uid can reach -- an agent worktree, never the run dir.
        self.uid = uid
        self.home = home
        self.call_log = call_log
        self.n_calls = 0
        self._lock = threading.Lock()
        if not call_log.exists():
            with call_log.open("w", newline="") as f:
                csv.writer(f).writerow(["idx", "kind", "ts", "duration_s", "status"])
        else:
            with call_log.open() as f:
                self.n_calls = max(0, sum(1 for _ in f) - 1)

    def __call__(self, prompt, *, cwd, model, kind="call", max_turns=0, timeout=3600,
                 effort=None, env=None):
        t0 = time.time()
        try:
            drop = self.uid if kind in DROPPED_KINDS else 0
            out = run_claude_cli(prompt, cwd=cwd, model=model, max_turns=max_turns,
                                 timeout=timeout,
                                 effort=self.effort if effort is None else effort,
                                 uid=drop, home=self.home if drop else "",
                                 env_extra=env)
            self._log(kind, time.time() - t0, "ok")
            return out
        except Exception as exc:
            self._log(kind, time.time() - t0, f"FAILED {type(exc).__name__}")
            raise

    def _log(self, kind, dt, status):
        with self._lock:
            self.n_calls += 1
            with self.call_log.open("a", newline="") as f:
                csv.writer(f).writerow([self.n_calls, kind, round(time.time(), 3), f"{dt:.1f}", status])


def make_runner(tracker, kind, default_timeout: int = 3600, *, effort=None, env=None):
    """A claude runner for one call kind. ``default_timeout`` is what the
    caller gets when it does not pass one — the implement agents need far more
    than an hour on a real engine, and a timeout there costs a whole candidate."""
    def run(prompt, *, cwd, model, max_turns=0, timeout=None):
        return tracker(prompt, cwd=cwd, model=model, kind=kind,
                       max_turns=max_turns, timeout=timeout or default_timeout,
                       effort=effort, env=env)
    return run


# --- deterministic fallbacks --------------------------------------------------

DEFAULT_SENTINELS = [
    {"layer": "runtime", "component": "dispatch",
     "action": "resolve the per-call dispatch that the declared facts make constant",
     "mechanism": "the engine re-decides dtype/shape/backend on every call; the facts fix them"},
    {"layer": "memory", "component": "allocation",
     "action": "preallocate and reuse the buffers whose shapes the declared facts fix",
     "mechanism": "allocation and resizing per step disappear once shapes cannot vary"},
    {"layer": "runtime", "component": "bookkeeping",
     "action": "drop the per-step work the declared sampling mode never consumes",
     "mechanism": "state kept for features this workload does not use is pure overhead"},
    {"layer": "scheduler", "component": "step_loop",
     "action": "remove host round trips the declared workload cannot need",
     "mechanism": "a fixed batch that cannot finish early needs no per-step host decision"},
]


def sentinel_hypotheses(state, n: int, declared: list | None = None,
                        contract=None) -> list[InfraHypothesis]:
    """Fallback used only when the model cannot produce enough valid hypotheses.

    These are the task author's priors, not search results. They are declared in
    ``spec.sentinels`` so a reader can see exactly which ideas were supplied
    rather than found, and ``--no-sentinels`` removes them entirely.
    """
    moves = list(declared) if declared else list(DEFAULT_SENTINELS)
    comps = []
    for b in state.bottlenecks or []:
        if b.component not in comps:
            comps.append(b.component)
    out = []
    for i in range(n):
        m = moves[i % len(moves)]
        comp = m.get("component") or (comps[i % len(comps)] if comps else "runtime")
        action = m["action"]
        out.append(InfraHypothesis(
            schema_version=2,
            summary=f"[sentinel {i}] {action} ({comp})",
            target_bottleneck=m.get("target_bottleneck") or comp,
            preconditions=as_mapping(m.get("preconditions")),
            operations=[InfraOperation(layer=m.get("layer", "runtime"), component=comp,
                                       symbol=m.get("symbol"), action=f"{action} #{i}", params={})],
            mechanism=m.get("mechanism", "remove generality overhead on the measured hot path"),
            expected_transition=ExpectedTransition(relieved_bottlenecks=[comp], expected_new_bottlenecks=[]),
            invariants=list(m.get("invariants") or
                            [contract.default_invariant() if contract
                             else "the delivered artifact identical to the reference",
                             "guarded fallback to the general path"]),
            risks=list(m.get("risks") or ["guard missing for an off-spec shape"]),
            falsification_tests=[FalsificationTest(metric="speedup", condition="exact and faster", minimum_effect=1.0)],
        ))
    return out


def fallback_judgment(n) -> list[ICLJudgment]:
    return [ICLJudgment(
        expected_delta={"speedup": 0.1}, elicited_intervals={}, migration_scores={},
        regression_risk_score=0.3, aleatoric_noise=0.0, prompt_sensitivity=0.0,
        novelty_penalty=0.5, evidence_coverage=0.5, pairwise_score=None,
        order_consistency=1.0, calibration_status="uncalibrated", abstain=False,
    ) for _ in range(n)]


def _ensure_guards(h: InfraHypothesis, contract=None) -> InfraHypothesis:
    gate = contract.short_gate() if contract else "exact and faster"
    if not h.falsification_tests:
        h.falsification_tests = [FalsificationTest(metric="speedup", condition=gate)]
    if not h.invariants:
        h.invariants = [contract.default_invariant() if contract
                        else "the delivered artifact identical to the reference"]
    return h


# --- run directory --------------------------------------------------------------

def resolve_run(task: Path, overrides: list[str], run_dir: Path | None) -> tuple[Paths, Config, Path]:
    import yaml

    config, task_dir = load_config(task, overrides)
    if run_dir is not None and (run_dir / "config.yaml").exists():
        paths = Paths(run_dir)
        config = _build(Config, yaml.safe_load((run_dir / "config.yaml").read_text()) or {}, "config.yaml")
        mirror_contract(config)
        return paths, config, paths.task_dir()
    if run_dir is not None:
        config.run.run_dir = str(run_dir)
    mirror_contract(config)
    return create_run(config, task_dir), config, task_dir


# Facts about the workload are DERIVED, never declared. The task file used
# to state them a second time in prose and in `spec.static_facts`, and the
# moment the scored scenarios changed both were wrong: the agents were told
# batch 8 and 256-token prompts while the grader measured batch 1 at up to
# 22000. The grader is what actually runs, so it is the source; anything a
# task writes under these keys is overwritten.
DERIVED_FACTS = ("model", "batch_sizes", "min_prompt_len", "max_prompt_len",
                 "max_new_tokens", "max_model_len", "ignore_eos",
                 "resolutions", "duration_s", "steps")


def _shape_facts(shapes: list) -> dict:
    """Workload facts for an engine that has no token loop.

    Same job as the scenario branch: the facts an agent is allowed to assume
    are read off what the grader will actually run, so a hand-written list
    cannot drift from the scored shapes. Until this existed the derivation
    returned nothing at all for a diffusion task -- while its task file told
    the agent, in prose, that these facts were derived from the grader.

    Only a key every shape declares is derived. `aspect_ratio` is the reason
    that rule is written down: one of the six scored shapes declares it, so
    deriving it would replace a correct declared pair with the single value
    that happened to be spelled out, and the overwrite below is unconditional.
    """
    if not shapes:
        return {}
    out: dict = {}
    if all(s.get("width") and s.get("height") for s in shapes):
        out["resolutions"] = str(sorted({f"{int(s['width'])}x{int(s['height'])}"
                                         for s in shapes}))
    if all(s.get("duration") is not None for s in shapes):
        out["duration_s"] = str(sorted({float(s["duration"]) for s in shapes}))
    if all(s.get("steps") is not None for s in shapes):
        out["steps"] = str(sorted({int(s["steps"]) for s in shapes}))
    return out


def derive_workload_facts(config) -> dict:
    """The workload facts the grader will actually measure, as a dict."""
    a = config.grader.args
    # The model name comes from the directory the grader will load, not
    # from a hand-written string. Caught by copying a task file to a
    # second model: the path changed and `static_facts.model` did not, so
    # the 1.5B task told its agents they were specialising the 0.5B AND
    # gave both runs the same recipe target_key -- every 0.5B recipe would
    # have arrived at the 1.5B run labelled "proven on this target".
    model_dir = (getattr(config.spec, "model_dir", "") or "").rstrip("/")
    derived = {"model": Path(model_dir).name} if model_dir else {}
    scen = list(a.get("scenarios") or [])
    if not scen:
        # An engine without a token loop declares `shapes` instead, in its own
        # vocabulary. Deriving those matters for exactly the reason the model
        # name above is derived: the task prose promises these come from what
        # the grader measures.
        return {**derived, **_shape_facts(list(a.get("shapes") or []))}
    lens = [s["prompt_len"] for s in scen]
    gens = [max(int(s["max_new_tokens"]),
                int((s.get("new_tokens_jitter") or [0, 0])[1])) for s in scen]
    eos = {bool((s.get("sampling") or {}).get("ignore_eos", True)) for s in scen}
    return {
        **derived,
        "batch_sizes": str(sorted({int(s["batch"]) for s in scen})),
        "min_prompt_len": min(int(lo) for lo, _ in lens),
        "max_prompt_len": max(int(hi) for _, hi in lens),
        "max_new_tokens": max(gens),
        # A task that hands the grader whole engine kwargs keeps the length
        # there (qwen38_flash_vllm: grader.args.engine.max_model_len); reading
        # only the top level told that task's agents 2048 while it served
        # 240k-token prompts.
        "max_model_len": int(a.get("max_model_len")
                             or (a.get("engine") or {}).get("max_model_len")
                             or 2048),
        # Only a fact when every scored scenario agrees; otherwise it is not
        # something a candidate may assume.
        **({"ignore_eos": next(iter(eos))} if len(eos) == 1 else {}),
    }


def mirror_contract(config) -> None:
    """Copy the declared tier into the grader's args, in place.

    The grader is a separate process in its own venv; it cannot import
    speccomp, and `grading.py` hands it `config.grader.args` verbatim. A
    tier not copied here is a tier the measurement never applies -- it
    falls back to the tier-2 token check and says nothing.

    Called from the one place every path loads config, because putting it
    next to the main run's setup was not enough: the baseline is graded
    earlier than that, so the baseline ran under tier 2 while the
    candidates ran under tier 1, and `--check` never saw the tier at all.
    """
    from .spec import SpecializationSpec
    # Workload facts first: the spec describes what the grader measures,
    # so the grader wins. A task that writes these by hand has them
    # replaced rather than believed.
    config.spec.static_facts.update(derive_workload_facts(config))

    contract = SpecializationSpec.from_config(config).contract
    tier = contract.tier
    config.grader.args.setdefault("equivalence_tier", tier.name)
    config.grader.args.setdefault("tier_rank", tier.rank)
    # The RESOLVED tolerance, not the tier default. A task that declares a
    # tighter rel_tol used to have it honoured everywhere the contract was
    # rendered -- the agent's prompt said 1e-5 -- and dropped on the one
    # path that decides anything, so the gate stayed at the default and
    # the declaration was decoration.
    rtol = contract.rel_tol if contract.rel_tol is not None else tier.default_rel_tol
    if rtol is not None:
        config.grader.args.setdefault("logit_rtol", rtol)
        config.grader.args.setdefault("logit_abs_floor", contract.abs_floor)
    # Tier 3's numbers, for exactly the reason in this function's docstring: a
    # budget the grader never receives is a budget nothing enforces, and at
    # tier 3 the fallback is worse than silence -- the token check the grader
    # applies by default is the tier-2 gate, which a tier-3 candidate is
    # allowed to fail, so an unmirrored tier 3 fails every candidate for the
    # wrong reason. Guarded on rank so tiers 1 and 2 keep the arg set they
    # were measured with; nesting is fine here, unlike in `fingerprint_facts`,
    # because these cross as JSON rather than as canonicalised strings.
    if tier.rank == 3:
        config.grader.args.setdefault(
            "quality_distances", [d.to_dict() for d in contract.distances])
        if contract.probe is not None:
            config.grader.args.setdefault("quality_probe", contract.probe.to_dict())


def _touches_engine(repo, parent_commit: str, commit: str, engine_paths: list[str]) -> bool:
    """Did ``commit`` change any file the task declares as its engine?

    Diffing the whole tree lets a candidate whose only change is a profiling
    script or a log count as real and spend a GPU slot (~70 min here)
    re-measuring the unmodified engine. Only the declared engine paths can
    make a candidate real; with none declared, the whole tree decides. A diff
    that cannot be taken is NOT evidence of a no-op: the candidate is measured
    and any failure surfaces there.
    """
    cmd = ["git", "diff", "--quiet", parent_commit, commit]
    if engine_paths:
        cmd += ["--", *engine_paths]
    try:
        proc = subprocess.run(cmd, cwd=repo, capture_output=True)
    except OSError as exc:
        print(f"  [noop] could not diff {parent_commit[:8]}..{commit[:8]}: {exc}; "
              "measuring the candidate", flush=True)
        return True
    if proc.returncode in (0, 1):
        return proc.returncode == 1
    print(f"  [noop] git diff failed ({proc.returncode}) for {parent_commit[:8]}..{commit[:8]}; "
          "measuring the candidate", flush=True)
    return True


def best_plan(store: PlanStore, margin: float = 0.0):
    """The best plan the run stands behind.

    With ``spec.promotion_margin`` set, only a plan on a lineage of readable
    gains counts (``promotable_plans``), so the reported best -- and the
    numbers agents are shown as the incumbent -- is never a top score that is
    noise. Unmeasured or unparented plans fall back to the plain argmax only
    when no lineage qualifies at all."""
    scored = [p for p in store.all() if p.true_score is not None]
    if margin > 0:
        from bayes.infra_engine import promotable_plans
        scored = promotable_plans(scored, margin) or scored
    return max(scored, key=lambda p: p.true_score) if scored else None


def plan_at(store: PlanStore, commit: str):
    """The plan whose candidate is ``commit``, or None. Guards the empty
    hash, which ``by_commit`` would match against an unsaved plan."""
    return store.by_commit(commit) if commit else None


# --- the hypothesis agent's tree ----------------------------------------------------

HYPOTHESIS_AGENT = "hypothesis"

TREE_GUIDE = (
    "# The parent's code, for reading\n\n"
    "This directory is a checkout of the candidate the next brood branches from. It is "
    "reset to that commit before every brood, so nothing written here is kept.\n\n"
    "- Read it, and the installed modules it overlays, to see what the parent already does.\n"
    "- Do not edit and do not run git: the harness owns this tree.\n"
    "- The grader, its prompt corpus and the framework's source are not inputs; how a change "
    "is measured is stated in the prompt you were given.\n"
)


def point_tree(worktree: Path, commit: str, uid: int = 0) -> str:
    """Reset ``worktree`` to ``commit`` -- HEAD, index and files.

    The same two commands the executor's ``_reset`` runs, for the reason it
    gives there. Returns "" on success, otherwise why not, so the caller can
    tell the agent its directory is NOT the parent instead of letting it read
    the previous brood's tree as if it were.

    The reset runs as the framework and writes files the framework owns, so
    ownership is handed back afterwards: this tree is reset before every
    brood, and an agent that cannot read its own working directory would look
    like a model that had stopped proposing anything.
    """
    from . import isolation
    git = isolation.framework_git(worktree)
    try:
        subprocess.run([*git, "reset", "--hard", commit], cwd=worktree, check=True,
                       capture_output=True, text=True)
        subprocess.run([*git, "clean", "-fdq"], cwd=worktree, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        return ((getattr(exc, "stderr", "") or "") or str(exc)).strip()[-300:]
    if uid > 0:
        isolation.prepare_worktree(worktree, uid)
    return ""


def parent_tree_block(repo: Path, commit: str, score: float | None, failed: str = "",
                      limit: int = 40) -> str:
    """What the hypothesis agent's working directory is, and what is in it.

    The lineage's diff against the seed comes as a file list so a plan can
    start from what is already there: a plan that re-proposes a change this
    tree already holds is a no-op, and the grader pays a full evaluation to
    find that out.
    """
    if failed:
        return ("THE PARENT'S CODE\n"
                f"Your working directory could NOT be reset to the parent ({commit[:12]}): "
                f"{failed}\nDo not read it as the parent's code.\n\n")
    roots = subprocess.run(["git", "rev-list", "--max-parents=0", commit], cwd=repo,
                           capture_output=True, text=True).stdout.split()
    seed = roots[-1] if roots else ""
    stat = ""
    if seed and seed != commit:
        stat = subprocess.run(["git", "diff", "--stat=120", seed, commit], cwd=repo,
                              capture_output=True, text=True).stdout.rstrip()
    lines = stat.splitlines()
    if len(lines) > limit:
        # Keep git's closing "N files changed" line: it is the total the cut hides.
        lines = lines[:limit - 2] + [f" ... {len(lines) - limit + 1} more file(s)", lines[-1]]
    scored = f"scored {score:.4f}x" if score is not None else "not scored"
    return (
        "THE PARENT'S CODE (your working directory)\n"
        f"Your working directory is a checkout of the parent this brood branches from: "
        f"commit {commit[:12]}, {scored}. Every plan in this brood is implemented on exactly "
        "this tree. Read it before you propose: what the parent already does at the code you "
        "name is what your plan changes, and a plan that re-proposes something this tree "
        "already does is a no-op that still costs a full evaluation. Where a file here "
        "overlays an installed module, the installed original is the other half of the code; "
        "read it too. Nothing you write here is kept, and your final message must still be "
        "the JSON Lines alone.\n"
        "What this lineage changed relative to the seed (git diff --stat):\n"
        + ("\n".join(lines) if lines else "  (nothing: this is the seed itself)")
        + "\n\n"
    )


# --- engine wiring ----------------------------------------------------------------

def measured_generations(store, history_len: int) -> list[bool]:
    """Per generation 0..history_len-1, did anything get graded?

    Read from the store rather than accumulated in the loop, for the same
    reason the barren streak is: a restart would otherwise start the list
    empty and the plateau detector would judge the run on one process's
    memory of it.
    """
    by_gen: dict[int, bool] = {}
    for p in store.all():
        g = p.generation
        if g is None or g < 0:
            continue
        by_gen[g] = by_gen.get(g, False) or (p.true_score is not None)
    return [by_gen.get(g, False) for g in range(history_len)]


def barren_streak(store, before_gen: int) -> int:
    """How many generations immediately before ``before_gen`` measured nothing.

    Derived from the plan store rather than carried in a counter, because the
    counter was a local in the run loop: every restart reset it to zero, and
    with it the one fact that mattered -- that the incumbent had already
    failed to produce a measurable child. Observed here: generations 12 and
    13 both went barren, a restart in between (to load a config change)
    cleared the count, and generation 14 bred from the same parent for the
    third time.

    A generation with no plans at all is not barren, it simply has not run,
    so the walk stops there rather than counting it.
    """
    by_gen: dict[int, list] = {}
    for p in store.all():
        if p.generation is not None and p.generation >= 0:
            by_gen.setdefault(p.generation, []).append(p)
    streak = 0
    gen = before_gen - 1
    while gen >= 0:
        plans = by_gen.get(gen)
        if not plans or any(x.true_score is not None for x in plans):
            break
        streak += 1
        gen -= 1
    return streak


def build(paths, config, task_dir, tracker, ctx: CompilerContext, *, workers: int, n_children: int,
          tripwire: str = "",
          top_k: int, num_parents: int, use_context: bool, use_sentinels: bool = True,
          implement_timeout: int = 9000):
    plan_store = PlanStore(paths.shared / "bayes_plans")
    archive = TransitionArchive(paths.transitions)
    memory_path = paths.shared / "evolve_memory.md"
    model = config.agents.model
    # Applied to this run's own agents only, per subprocess. The auditor
    # resolves its own block separately and deliberately: it is supposed to
    # be able to differ from whatever the implement agents are driven with.
    agents_env = audit.settings_env(config.agents.settings, label="agents.settings") or None

    executors = [
        SpecExecutor(
            paths, config, task_dir, plan_store,
            agent_id=f"spec-{i}", model=model,
            run_claude=make_runner(tracker, "implement", implement_timeout, env=agents_env),
            require_runtime_metadata=True,
            context=ctx,
        )
        for i in range(workers)
    ]
    for ex in executors:
        ex.implement_timeout = implement_timeout
    # The hypothesis agent's own checkout of the parent, which is the one
    # thing its plans are about. It used to run in Path.cwd() -- the
    # framework's repo -- so the agent that reads code read the seed, the
    # grader and the framework, never the candidate being extended. Built by
    # the same factory as the implement worktrees, so it gets their deny
    # rules, ownership and git trust. The judge and the brood planner run here
    # too: as the agent uid they cannot reach the run dir they used to get.
    hyp_tree = create_worktree(paths, HYPOTHESIS_AGENT, config, task_dir)
    (hyp_tree / "CLAUDE.md").write_text(TREE_GUIDE, encoding="utf-8")

    # The grader's second role. Its own runner, so an audit is a separate
    # line in the call log and cannot inherit the implement agent's
    # timeout -- a nine-thousand-second audit would stall a generation
    # for something that should take a minute.
    dup_policy = broodplan.DuplicatePolicy.from_declaration(config.spec.brood_duplicates)
    if dup_policy.mode != "report":
        print(f"  [brood] duplicate policy: {dup_policy.mode}"
              + (f", up to {dup_policy.retries} reissue(s) before dropping"
                 if dup_policy.mode == "regenerate" else ""), flush=True)
    brood_policy = broodplan.BroodPlannerPolicy.from_declaration(
        config.spec.brood_planner, default_model=config.agents.model)
    brood_env = audit.settings_env(brood_policy.settings, label="spec.brood_planner.settings") \
        if brood_policy.settings else None
    brood_run = make_runner(tracker, "broodplan", brood_policy.timeout,
                            effort=brood_policy.effort or None, env=brood_env)
    if brood_policy.enabled:
        print(f"  [brood-planner] the brood mix is allocated each generation by "
              f"{brood_policy.describe()}; the declared mutations mix is the fallback",
              flush=True)
    audit_policy = audit.AuditPolicy.from_declaration(config.spec.audit)
    audit_env = audit_policy.env()
    for ex in executors:
        ex.tripwire = tripwire
        ex.audit_policy = audit_policy
        ex.audit_run = make_runner(tracker, "audit", audit_policy.timeout,
                                   effort=audit_policy.effort or None, env=audit_env or None)
    if audit_policy.enabled:
        print(f"  [audit] every candidate above {audit_policy.min_speedup:.2f}x is read by "
              f"{audit_policy.describe()}; cheating -> {audit_policy.on_cheating}, "
              f"suspect -> {audit_policy.on_suspect}", flush=True)

    def refresh_context(parent_commit: str = ""):
        # The parent's numbers when the batch has one: it differs from the
        # best exactly when the run has stepped back, and then every plan in
        # the batch is implemented on the parent.
        best = best_plan(plan_store, config.spec.promotion_margin)
        shown = plan_at(plan_store, parent_commit) or best
        stepped_back = bool(shown and best and shown.commit_hash != best.commit_hash)
        subject = "THE PARENT" if stepped_back else "THE BEST CANDIDATE"
        text = ctx.render(shown.metadata if shown else None, subject) if use_context else ""
        for ex in executors:
            ex.context_text = text
            ex.memory_text = lineage_tail(archive, plan_store, repo=paths.repo,
                                          margin=config.spec.promotion_margin)
        return text

    def implement_batch(plans):
        if not plans:
            return []
        refresh_context((plans[0].metadata or {}).get("parent_commit", ""))
        infra_failures: list[str] = []

        def one(idx, plan):
            ex = executors[idx % len(executors)]
            try:
                return (plan, ex.implement(plan))
            except Exception as exc:
                print(f"  [implement] plan {plan.id[:12]} failed: {type(exc).__name__}: {exc}", flush=True)
                # Tell apart "the agent produced nothing" from "the machinery
                # could not record what it produced". Only the first is a
                # search signal; the second says nothing about the plan, and
                # treating it as barren is how generations 18-25 of
                # h3-video-v1-flash-1107 spent ~14 h re-broodding against a
                # git commit that failed identically every time. Counted here
                # and acted on by the run loop, which can see the whole batch.
                if isinstance(exc, (OSError, subprocess.CalledProcessError)):
                    infra_failures.append(f"{plan.id[:12]}: {type(exc).__name__}: {exc}")
                return (plan, "")

        # Plans beyond the worker count queue on the pool; a worktree is never
        # shared by two plans at once because each pool slot owns one executor.
        results = [None] * len(plans)
        with ThreadPoolExecutor(max_workers=min(len(executors), len(plans))) as pool:
            for slot in range(min(len(executors), len(plans))):
                def run_slot(slot=slot):
                    for i in range(slot, len(plans), len(executors)):
                        results[i] = one(slot, plans[i])
                pool.submit(run_slot)
        # Every plan in the batch lost to the same kind of breakage: that is
        # the environment, not the search. Raise rather than return an empty
        # batch, so the run stops at the first bad generation instead of
        # burning the remaining ones on a fault no brood can route around.
        if infra_failures and len(infra_failures) == len(plans):
            raise ImplementInfraFailure(
                f"every plan in this generation ({len(plans)}) failed on "
                f"infrastructure, not on content:\n  " + "\n  ".join(infra_failures))
        return [r for r in results if r is not None]

    def observe(plan, commit):
        # No-op gate: a candidate whose tree is byte-identical to its parent
        # did not change the engine, so measuring it spends a GPU slot to re-run
        # the parent's own program. Skip the measurement. Crucially this does
        # NOT inherit the parent's score: a no-op is the search failing to make
        # progress, and giving it a score hides that — it keeps the incumbent
        # as a "measured" candidate, resets the barren counter, and the brood
        # re-derives the same plan from the same parent forever. Returning
        # no_score instead lets the barren mechanism step the parent back.
        parent_commit = (plan.metadata or {}).get("parent_commit")
        if parent_commit and commit:
            if not _touches_engine(paths.repo, parent_commit, commit,
                                   list(config.spec.engine_paths or [])):
                parent_plan = None
                for p in plan_store.all():
                    if p.commit_hash == parent_commit:
                        parent_plan = p
                        break
                inherited = parent_plan.true_score if parent_plan else None
                # A withdrawal is not the same event as an empty pass, and the
                # difference is only visible in what the candidate wrote.
                note = withdrawal_note(paths.repo, commit)
                dropped = withdrew_engine_work(paths.repo, commit,
                                               list(config.spec.engine_paths or []))
                if dropped:
                    # Name it for what it is. "changed no engine path" reads as
                    # an idle pass; this pass built the change and took it back,
                    # which is a different failure with a different fix.
                    note = ("\nWITHDRAWN, NOT ABSENT: this pass built "
                            f"{len(dropped)} engine file(s) during its run and deleted them "
                            f"before committing ({', '.join(dropped[:4])}"
                            f"{', ...' if len(dropped) > 4 else ''}). Deciding that its own "
                            "work would not pass is not an implement pass's call -- the "
                            "grader's gate is, and the local harness's budgets are "
                            "calibrated on a different prompt pool (measured on this task: "
                            "1.5-2.6x tighter than the grader's on four shapes, up to 5.4x "
                            "looser on four others). The change was never measured.\n") + note
                    print(f"  [withdrawn] plan {plan.id[:12]} built and then deleted "
                          f"{len(dropped)} engine file(s): {', '.join(dropped[:3])}"
                          f"{' ...' if len(dropped) > 3 else ''}", flush=True)
                print(f"  [noop] plan {plan.id[:12]} changed no engine path of parent "
                      f"{parent_commit[:8]}; not measured, no score (parent was "
                      f"{inherited})"
                      + (f"; carrying forward its {len(note)} chars of notes" if note else ""),
                      flush=True)
                return ExecutionResult(
                    commit_hash=commit,
                    score=None,                     # no_score, not inherited: it is not progress
                    status="no_score",
                    feedback=(
                        "NO OBSERVABLE EFFECT: this candidate changed nothing under the "
                        "task's engine paths (spec.engine_paths) relative to its parent, so "
                        "it is not re-measured and carries no score.\n" + note),
                    metadata={"noop": {"kind": "withdrawn" if dropped else "tree_identical",
                                       "parent_commit": parent_commit,
                                       "withdrew": dropped,
                                       "wrote": bool(note)},
                              # For provenance only; never read back as a score.
                              "inherited_score": inherited},
                )
        return executors[0].grade(plan, commit)

    # The brood mix depends on how many generations have measured nothing,
    # which the run loop counts. A dict rather than a nonlocal so the closure
    # and the loop share it without build() returning a setter. ``brood_hist``
    # is the rolling window of brood strategy-sets, used for mutation cooldowns.
    state_of_run = {"barren": 0, "brood_hist": []}

    # Rebuilt per brood (the tree is reset between them) and read by the
    # generator through this box, so an index never answers about the
    # previous parent's code.
    ref_index: dict[str, coderefs.SymbolIndex | None] = {"index": None}
    min_refs = int(config.spec.min_code_refs)

    def check_refs(h):
        index = ref_index["index"]
        if index is None or not min_refs:
            # No index means the tree reset failed: the references may be
            # perfectly good and there is nothing to check them against, so
            # they go through unstamped rather than condemned.
            return []
        return index.problems(h.code_refs, minimum=min_refs)

    # The hypothesis agent explores the tree and spawns subagents; on a slower
    # backend that pass does not fit in the 3600 s default, and a timeout there
    # costs the whole generation (it falls back to the task's sentinels, which
    # have no search behind them). SPECCOMP_HYPOTHESIS_TIMEOUT raises it without
    # touching the frozen run config.
    hypothesis_timeout = int(os.environ.get("SPECCOMP_HYPOTHESIS_TIMEOUT", "3600"))
    generator = ClaudeHypothesisGenerator(
        model=model, run_claude=make_runner(tracker, "hypothesis", hypothesis_timeout,
                                            env=agents_env),
        cwd=hyp_tree, check_refs=check_refs)

    def headroom_for(state) -> str:
        """What the headroom gate will measure this generation's children by.

        Computed here from the same state and the same function the engine's
        gate uses, so the agent is shown the ruler rather than a paraphrase
        of it. A trace that will not load is not worth failing a generation
        over -- the gate degrades to "not attributable" in that case too.
        """
        try:
            from bayes.counterfactual import estimate_headroom_and_synergy, render_headroom
            from bayes.trace_graph import load_graph
            graph = load_graph(paths.traces / f"{state.graph_ref}.json")
            return render_headroom(estimate_headroom_and_synergy(graph, state))
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            print(f"  [headroom] not shown to the agent this generation: "
                  f"{type(exc).__name__}", flush=True)
            return ""

    def generate(state, cases, n):
        # Composed here rather than inside the generator so the engine can
        # report what it asked for, and so `barren` -- which the run loop
        # owns -- can shift the mix away from extending a failing incumbent.
        # Who allocates this brood. The planner never runs while the lineage
        # is barren: BARREN_MIX is a measured response to "the incumbent is
        # the problem", and a planner reading a history of nothing has no
        # better information than that rule already encodes.
        #
        # First, the tree every reader of this brood works in: the planner,
        # the hypothesis agent and then the judge all read it as the parent.
        tree_failed = point_tree(hyp_tree, state.commit_hash,
                                 uid=max(int(config.spec.agent_uid or 0), 0))
        if tree_failed:
            print(f"  [hypothesis] could not reset its tree to {state.commit_hash[:12]}: "
                  f"{tree_failed}", flush=True)
        ref_index["index"] = None if tree_failed else coderefs.SymbolIndex(
            hyp_tree, coderefs.engine_roots(hyp_tree, ctx.spec.engine_paths))
        policy, why = ctx.spec.mutations, ""
        if brood_policy.enabled and not state_of_run["barren"]:
            # Derived from the store, not from the run loop's locals: this
            # closure lives in build() and `history` belongs to cmd_run.
            saved = [p.to_dict() if hasattr(p, "to_dict") else vars(p)
                     for p in plan_store.all()]
            measured = sorted(
                ((int(d.get("generation") or 0), float(d["true_score"]))
                 for d in saved
                 if d.get("true_score") is not None and (d.get("generation") or 0) >= 0))
            running, recent = 0.0, []
            for _g, sc in measured:
                running = max(running, sc)
                recent.append(running)
            gen_now = (max((int(d.get("generation") or 0) for d in saved), default=-1) + 1)
            incumbent = best_plan(plan_store, config.spec.promotion_margin)
            picked = broodplan.plan_mix(
                brood_policy, brood_run, n=n, top_k=top_k, declared=ctx.spec.mutations,
                plans=saved, best=(running or None), recent=recent[-5:],
                generation=gen_now, cwd=hyp_tree,
                measured=measured_ctx.render(incumbent.metadata if incumbent else None,
                                             ctx.spec))
            if picked is None:
                print(f"  [brood-planner] kept the declared mix: "
                      f"{broodplan._fail.last or 'not applicable this generation'}", flush=True)
            else:
                policy, why = picked
                print(f"  [brood-planner] {', '.join(f'{v}x {k}' for k, v in policy.counts)}"
                      + (f" — {why}" if why else ""), flush=True)
                (paths.run_dir / "brood_plan.log").open("a", encoding="utf-8").write(
                    json.dumps({"generation": state_of_run.get("generation"),
                                "counts": dict(policy.counts), "why": why}) + "\n")
        cooled = set()
        hist = state_of_run.setdefault("brood_hist", [])
        for _key, _cd in (getattr(policy, "cooldown", {}) or {}).items():
            if _cd > 0 and any(_key in _s for _s in hist[-_cd:]):
                cooled.add(_key)
        group = mutations.brood(n, policy, barren=state_of_run["barren"], recent=cooled)
        if group:
            hist.append({m.key for m in group})
            del hist[:-16]  # bounded look-back window for cooldowns
        parent_plan = plan_at(plan_store, state.commit_hash)
        best = best_plan(plan_store, config.spec.promotion_margin)
        # Normally one and the same. They differ only once the run has stepped
        # back, and then this brood's plans all land on the parent: show its
        # numbers, and tell backtrack the truth about where it stands.
        on_incumbent = best is None or best.commit_hash == state.commit_hash
        context_block = ""
        if use_context:
            shown = best if on_incumbent else (parent_plan or best)
            rendered = ctx.render(
                shown.metadata if shown else None,
                "THE BEST CANDIDATE" if on_incumbent else "THE PARENT")
            # The judge ranks this brood against the same measurements the
            # planner was shown, not against its own priors.
            state_of_run["judge_context"] = rendered
            context_block = rendered + ctx.hypothesis_rules()
        # Not behind use_context: --no-context ablates the compiler's analysis,
        # not where the agent sits, and an agent left in an unexplained
        # directory would be a third experiment rather than either arm.
        context_block += parent_tree_block(
            paths.repo, state.commit_hash,
            parent_plan.true_score if parent_plan else None, tree_failed)
        context_block += mutations.render(group, barren=state_of_run["barren"],
                                          on_incumbent=on_incumbent,
                                          fixed=getattr(policy, "fixed", False))
        if group:
            counts = {}
            for m in group:
                counts[m.key] = counts.get(m.key, 0) + 1
            print("  [brood] " + ", ".join(f"{v}x {k}" for k, v in counts.items()), flush=True)
        def _ask(extra: str = ""):
            """One brood from the hypothesis agent. `extra` is appended to the
            prompt on a reissue, carrying the collisions that rejected the
            previous reply."""
            # One history channel: the lineage table already carries every
            # case, so the generator's own case dump would list each twice.
            got = generator(state, cases, n, memory_text=lineage_tail(archive, plan_store, repo=paths.repo,
                                                                  margin=config.spec.promotion_margin),
                            context_block=context_block + extra,
                            headroom_block=headroom_for(state), show_cases=False)
            return [_ensure_guards(h, ctx.spec.contract) for h in got]

        try:
            out = _ask()
        except Exception as exc:
            print(f"  [hypothesis] generation failed: {type(exc).__name__}: {exc}", flush=True)
            out = []
        # Asking for distinct plans is a request; this is what happens when
        # the request is not met. Reissue first (the model gets the colliding
        # signatures, which is the only new information there is), and drop
        # only once the reissues are spent -- the generation still has to
        # produce something, and the caller's padding refills the shortfall.
        if out:
            out = broodplan.resolve_duplicates(
                out, dup_policy,
                regenerate=lambda note: _ask(note),
                log=lambda m: print(m, flush=True))
        # Counted on the model's own hypotheses, before the sentinel padding
        # below: a sentinel is a task-authored prior with no code to point at.
        # Reported rather than left in the plan JSON -- this codebase's
        # recurring failure is a thing that was built, declared, and never
        # reached the place that uses it, and a check nobody reads is one.
        tally = coderefs.tally(out) if min_refs else None
        state_of_run["code_refs"] = tally
        if tally:
            print("  [code-refs] " + coderefs.render_tally(tally), flush=True)
        # Did the brood actually come back distinct? The prompt asks; this
        # checks. Reported, not dropped: a duplicate still carries a guard
        # and a falsification test, and silently deleting one would shrink
        # the generation below the budget the caller asked for. What it must
        # not do is pass unnoticed -- a brood of paraphrases spends five
        # judge calls to choose between one idea and itself.
        if not use_sentinels:
            if not out:
                print("  [fallback] no hypotheses and sentinels are disabled; "
                      "this generation has nothing to execute", flush=True)
            return out[:n]
        pad = config.spec.sentinels
        if len(out) >= max(2, n // 3):
            return (out + sentinel_hypotheses(state, n - len(out), pad, ctx.spec.contract))[:n] \
                if len(out) < n else out[:n]
        print(f"  [fallback] only {len(out)} model hypotheses; padding with "
              f"{n - len(out)} task-declared sentinels", flush=True)
        return (out + sentinel_hypotheses(state, n, pad, ctx.spec.contract))[:n]

    # From the task's `judge:` block, whose defaults are the literals this
    # call used to hardcode -- so a task that declares nothing gets exactly
    # the behaviour it got before, and one that declares something finally
    # gets that instead of silence.
    jc = config.judge
    judge = ICLJudge(
        retriever=CaseRetriever(), model=jc.model or model,
        run_claude=make_runner(tracker, "judge", env=agents_env),
        retrieval_k=jc.retrieval_k, pairwise=jc.pairwise, order_swap=jc.order_swap,
        cheap=jc.cheap, parallel=jc.parallel,
        initial_samples=jc.initial_samples, escalation_samples=jc.escalation_samples,
        abstain_below_coverage=jc.abstain_below_coverage,
        # Runs after generate() has pointed the tree at the same parent.
        cwd=hyp_tree,
    )
    if not jc.cheap or jc.pairwise:
        print(f"  [judge] {'multi-sample' if not jc.cheap else 'single-sample'}"
              f"{', pairwise with order swap' if jc.pairwise and jc.order_swap else ''}"
              f"{', pairwise' if jc.pairwise and not jc.order_swap else ''}"
              " — this costs more LLM calls per candidate than the default",
              flush=True)

    def judge_fn(state, hyps, cases):
        judge.context_text = state_of_run.get("judge_context", "")
        try:
            return judge.judge(state, hyps, cases)
        except Exception as exc:
            print(f"  [fallback] judge failed ({type(exc).__name__}); deterministic judgment", flush=True)
            return fallback_judgment(len(hyps))

    engine = InfraEvolutionEngine(
        store=plan_store, paths=paths, archive=archive,
        generate_hypotheses=generate, judge_hypotheses=judge_fn,
        implement_batch=implement_batch, observe=observe,
        num_parents=num_parents, n_children=n_children, top_k=top_k,
        minimize=config.task.minimize,
        control_slots=config.spec.control_slots,
        replay_history=config.spec.replay_history,
        replay_decay=config.spec.replay_decay,
        promotion_margin=config.spec.promotion_margin,
        rho=config.infra.rho,
        lookahead=config.infra.lookahead,
        beta=config.infra.beta,
        zeta=config.infra.zeta,
        eta=config.infra.eta,
    )
    # The run loop counts barren generations and owns the parent choice; the
    # generate() closure above reads the count. Hung off the engine so build()
    # keeps its return shape.
    engine.state_of_run = state_of_run
    return engine, plan_store, archive, memory_path


# --- memory -------------------------------------------------------------------------

def read_memory_tail(memory_path: Path, limit: int = 60) -> str:
    if not memory_path.exists():
        return ""
    lines = memory_path.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[-limit:])


def _worst_scored(metadata: dict | None) -> str:
    """The slowest scored scenario as ``name ratio``, or "" when not reported.

    Two grader dialects: qwen_image writes ``ref_s``, h3_video ``ref_median_s``.
    """
    worst = None
    for name, s in ((metadata or {}).get("scenarios") or {}).items():
        if not isinstance(s, dict):
            continue
        cand = s.get("cand_s") or s.get("median_s")
        ref = s.get("ref_s") or s.get("ref_median_s")
        if not cand or not ref:
            continue
        ratio = float(ref) / float(cand)
        if worst is None or ratio < worst[1]:
            worst = (name, ratio)
    return f"{worst[0]} {worst[1]:.3f}x" if worst else ""


def _excerpt(body: str, limit: int) -> str:
    """Keep the head and the part that says why, not just the head.

    A report of this kind opens with what was built and closes with the
    mechanism; measured on the one that prompted this (8636 chars), "## 5. Why
    it failed" began at 5857 and the proposed next experiment at 7074, so the
    first 1800 characters carried the setup and dropped every conclusion. The
    tail is what the next generation needs.
    """
    if len(body) <= limit:
        return body
    head = body[: limit // 3]
    tail_marks = ("## 5.", "why it failed", "why this failed", "conclusion",
                  "what to do", "next pass", "recommend")
    low = body.lower()
    start = next((low.find(m.lower()) for m in tail_marks if low.find(m.lower()) > len(head)), -1)
    if start < 0:
        start = max(len(head), len(body) - (limit - len(head)))
    tail = body[start:start + (limit - len(head))]
    return head.rstrip() + "\n\n[...]\n\n" + tail


def withdrew_engine_work(repo, commit: str, engine_paths: list[str]) -> list[str]:
    """Engine files this candidate BUILT during its pass and then deleted.

    A pass is not allowed to decide for itself that its work would fail the
    grader -- that is what the grader is for, and the implement prompt says so
    in those words. The gate on that rule has to be structural, because the
    prose alone did not hold: measured 2026-11-04, a pass wrote three overlay
    files, read a local MISMATCH whose allowance was 1.7x tighter than the
    grader's, deleted all three, and shipped a report. Its tree then equalled
    its parent's, so the no-op gate could not tell it apart from a pass that
    simply did nothing, and the generation was spent for no measurement.

    Reflog walks that pass's own commits, so a file it created and removed is
    visible even though the final tree does not have it.
    """
    if not (repo and commit and engine_paths):
        return []
    try:
        seen = subprocess.run(
            ["git", "log", "-g", "--format=%H", "-n", "40"],
            cwd=repo, capture_output=True, text=True, timeout=60).stdout.split()
        built: set[str] = set()
        for sha in seen:
            out = subprocess.run(
                ["git", "show", "--name-only", "--format=", sha, "--", *engine_paths],
                cwd=repo, capture_output=True, text=True, timeout=60).stdout
            built.update(n.strip() for n in out.splitlines() if n.strip())
        if not built:
            return []
        final = set(subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", commit, "--", *engine_paths],
            cwd=repo, capture_output=True, text=True, timeout=60).stdout.split())
        return sorted(f for f in built if f not in final and not f.endswith(".gitkeep"))
    except (OSError, subprocess.SubprocessError):
        return []


def withdrawal_note(repo, commit: str, limit: int = 2400) -> str:
    """What a candidate that shipped no engine change wrote about why.

    An implement pass that measures its own work, finds it fails a gate and
    withdraws it is producing the most valuable thing a generation can
    produce -- a refutation with numbers -- and the no-op gate used to record
    only the framework's own sentence, so the lesson left no trace. Measured
    (qwen38_flash_vllm, 2026-11-04): generation 0 spent 184 minutes proving
    that extending the TP=1 GEMM plan table trips the decode-regret gate even
    when the substituted kernels are bit-identical, named the mechanism
    (kernels compiled before CUDA-graph capture move the allocator layout, and
    the gate reads near-ties), and proposed the fix. Four generations later
    another candidate re-derived the same plan and scored 0.971, because the
    only history it could read said "landed: nothing".

    Markdown the candidate committed outside the engine paths is where that
    reasoning lives, so it is read back from the commit itself.
    """
    if not (repo and commit):
        return ""
    try:
        names = subprocess.run(["git", "show", "--name-only", "--format=", commit],
                               cwd=repo, capture_output=True, text=True, timeout=60).stdout
        docs = [n.strip() for n in names.splitlines()
                if n.strip().lower().endswith((".md", ".txt"))]
        if not docs:
            return ""
        # The largest, which is the report rather than a touched README line.
        best, body = "", ""
        for name in docs:
            text = subprocess.run(["git", "show", f"{commit}:{name}"],
                                  cwd=repo, capture_output=True, text=True, timeout=60).stdout
            if len(text) > len(body):
                best, body = name, text
        if not body.strip():
            return ""
        return (f"\nWHAT THIS CANDIDATE WROTE INSTEAD ({best}, excerpted -- it changed no engine "
                f"path, so this text is the whole of what it delivered):\n"
                + _excerpt(body.strip(), limit))
    except (OSError, subprocess.SubprocessError):
        return ""


def _why(plan, case) -> str:
    """Why a candidate ended where it did, in one line, from the record.

    A measured candidate is explained by what the harness did to its number
    -- pricing, refusal, the audit -- read from metadata rather than parsed
    out of prose. A failed one by the first line the grader wrote, which
    names the gate and the value that tripped it: `[incorrect]` alone is all
    the history used to keep, so "fp8 attention breaks the RMSE budget at
    1312" was a lesson every generation had to pay for again.
    """
    meta = (plan.metadata if plan is not None else None) or {}
    notes = []
    wd = meta.get("watchdog") or {}
    worst_off = wd.get("worst_offspec")
    off = f" (worst off-spec {worst_off:.3f}x)" if isinstance(worst_off, (int, float)) else ""
    if wd and not wd.get("accepted", True):
        notes.append("refused by the watchdog" + off)
    elif isinstance(wd.get("priced"), (int, float)) and isinstance(wd.get("measured"), (int, float)) \
            and wd["priced"] < wd["measured"] - 1e-9:
        notes.append(f"priced down from {wd['measured']:.3f}x measured" + off)
    au = meta.get("audit") or {}
    if au.get("ran") and au.get("verdict") not in (None, "clean"):
        notes.append(f"audit: {au['verdict']}")
    if plan is not None and plan.true_score is not None:
        return "; ".join(notes)
    if plan is None and case.outcome:
        notes.append("outcome: " + ", ".join(f"{k}={v:.3g}" for k, v in case.outcome.items()))
    text = (plan.feedback if plan is not None else "") or str((case.provenance or {}).get("error") or "")
    first = next((ln.strip() for ln in text.splitlines()
                  if ln.strip() and not ln.strip().startswith("(diagnostics written to")), "")
    # A candidate that withdrew its own engine change explains itself below
    # that first line, and one line of the framework's own wording is not the
    # lesson. Keep the body for exactly this case; everything else stays a
    # one-liner so the prompt does not grow per generation.
    if (meta.get("noop") or {}).get("wrote"):
        body = text.split("WHAT THIS CANDIDATE WROTE INSTEAD", 1)
        if len(body) == 2:
            return "; ".join(notes + [first]) + "\n    WITHDREW ITS OWN CHANGE -- " \
                + "WHAT THIS CANDIDATE WROTE INSTEAD" + body[1]
    return "; ".join(notes + ([first] if first else []))


def _history_rows(archive, store, margin: float = 0.0) -> list[dict]:
    cases = [c for c in archive.all() if not (c.provenance or {}).get("held_out")]
    cases.sort(key=lambda c: c.result_timestamp or c.decision_timestamp or "")
    plans = {p.commit_hash: p for p in store.all() if p.commit_hash} if store is not None else {}
    rows = []
    for c in cases:
        plan = plans.get(c.candidate_commit or "")
        parent = plans.get(c.parent_commit or "")
        score = plan.true_score if plan is not None else None
        base = parent.true_score if parent is not None else None
        delta = (score / base - 1.0) if score is not None and base else None
        rows.append({
            "gen": (c.provenance or {}).get("generation"),
            "strategy": c.hypothesis.strategy or "-",
            # From the number when there is one: a stored status can say
            # "improved" about a candidate the audit then capped at 1.0x.
            # Inside ``margin`` (spec.promotion_margin) the change is not
            # readable, and calling it a win or a loss teaches noise.
            "verdict": ("within noise" if margin > 0 and abs(delta) < margin
                        else "improved" if delta > 0 else "regressed") if delta is not None
            else (plan.status if plan is not None and plan.status else c.status) or "-",
            "score": score,
            "parent": base,
            "delta": delta,
            "commits": (c.parent_commit or "", c.candidate_commit or ""),
            "worst": _worst_scored(plan.metadata if plan is not None else None),
            "why": _why(plan, c),
            "landed": c.code_diff_ref or "NO CODE LANDED",
            "summary": c.hypothesis.summary,
            "layers": sorted({op.layer or "unspecified" for op in c.hypothesis.operations}),
        })
    return rows


def _landed(repo, row: dict) -> str:
    """The files this candidate changed relative to its parent, from git.

    The archive's ``code_diff_ref`` is built from what the grader reports
    about an overlay, and a grader that reports nothing (qwen_image) left
    every row reading "NO CODE LANDED" -- including a 1.475x improvement.
    The repository is the record of what landed; the field is the fallback.
    """
    parent, cand = row["commits"]
    if repo is not None and parent and cand:
        out = subprocess.run(["git", "diff", "--name-only", parent, cand], cwd=repo,
                             capture_output=True, text=True)
        if out.returncode == 0:
            files = out.stdout.split()
            if not files:
                return "nothing (tree identical to the parent)"
            return ", ".join(files[:3]) + (f" +{len(files) - 3} more" if len(files) > 3 else "")
    return row["landed"]


def _by_layer(rows: list[dict]) -> str:
    """Every candidate so far, aggregated: the part of history that does not
    grow with the run. Layer is the schema's own closed vocabulary, so the
    groups stay comparable where a free-text component would split one idea
    into five spellings."""
    import statistics
    stats: dict[str, dict] = {}
    for r in rows:
        for layer in r["layers"]:
            s = stats.setdefault(layer, {"tries": 0, "wins": 0, "deltas": [], "fails": {}})
            s["tries"] += 1
            if r["delta"] is not None:
                s["deltas"].append(r["delta"])
                s["wins"] += r["delta"] > 0
            elif r["score"] is None:
                s["fails"][r["verdict"]] = s["fails"].get(r["verdict"], 0) + 1
    if not stats:
        return ""
    out = [f"EVERY CANDIDATE SO FAR, BY LAYER ({len(rows)} in all; a plan counts once under "
           "each layer its operations touch)",
           f"  {'layer':<14}{'tries':>6}{'beat parent':>13}{'median Δ':>10}   did not measure"]
    for layer, s in sorted(stats.items(), key=lambda kv: -kv[1]["tries"]):
        med = f"{statistics.median(s['deltas']) * 100:+.1f}%" if s["deltas"] else "-"
        fails = ", ".join(f"{k} {v}" for k, v in sorted(s["fails"].items(), key=lambda kv: -kv[1]))
        out.append(f"  {layer:<14}{s['tries']:>6}{s['wins']:>13}{med:>10}   {fails or '-'}")
    return "\n".join(out)


def lineage_tail(archive, store=None, limit: int = 30, repo=None,
                 margin: float = 0.0) -> str:
    """Rebuild the search lineage from the record: the archive's cases, joined
    to the plan store by commit for the numbers the search actually ranks by.

    This is the single source of agent-facing history -- the hypothesis agent
    reads it in place of the full case dump it used to get beside it, and the
    implement agents read the same text. Each row keeps what ACTUALLY landed
    (``code_diff_ref``) apart from what the plan's summary *claimed*: that
    separation stops the failure mode where "cache each DiT residual ->
    improved" was recorded as fact while the landed edit was ``vae.py``.

    What it adds is what a reader needs to learn from a row: the score
    against the PARENT (1.49x reads as a win until the parent was 1.54x),
    the slowest scored scenario, and why a failure failed. The newest
    ``limit`` rows are listed; the per-layer table covers all of them, so
    the oldest lessons survive the cut without the prompt growing per
    generation.

    ``evolve_memory.md`` is deliberately NOT an input here. It stays on disk as
    a human audit trail (append_memory below), but agents must read this view,
    which is rebuilt from the per-case JSON facts every generation — so a bad
    row cannot accumulate across generations; the next rebuild supersedes it.
    """
    rows = _history_rows(archive, store, margin)
    if not rows:
        return ""

    def num(v):
        return f"{v:.3f}x" if v is not None else "unscored"

    shown = rows[-limit:]
    lines = [f"LAST {len(shown)} OF {len(rows)} CANDIDATES (score is what the search ranks by; "
             "Δ is against the parent each was built on)"]
    for r in shown:
        delta = f"{r['delta'] * 100:+.1f}% vs parent {num(r['parent'])}" if r["delta"] is not None \
            else f"parent {num(r['parent'])}"
        lines.append(
            f"[gen {r['gen']} {r['strategy']}] {r['verdict']} {num(r['score'])} ({delta})"
            + (f" | slowest scored: {r['worst']}" if r["worst"] else "")
            + f" | landed: {_landed(repo, r)}\n"
            f"    tried: {r['summary'][:110]}"
            # 160 chars is right for "which gate tripped at what value"; a
            # candidate that withdrew its own change carries its reasoning
            # here instead, and truncating that to one line is what let the
            # same refuted plan be re-derived four generations later.
            + (f"\n    why: {r['why'][:2200 if 'WITHDREW ITS OWN CHANGE' in r['why'] else 160]}"
               if r["why"] else ""))
    return "\n".join(lines) + "\n\n" + _by_layer(rows)


def append_memory(memory_path: Path, gen: int, archive, best: float) -> None:
    """Human audit trail only — NOT an agent input.

    Agents read ``lineage_tail`` (rebuilt from the per-case JSON facts). This
    file is kept for a human who wants to skim a run, and it now carries the
    same ``landed`` column as the fact view so the two can never silently
    disagree about what a candidate actually changed.
    """
    cases = [c for c in archive.all() if (c.provenance or {}).get("generation") == gen]
    lines = [f"## gen {gen} — best {best:.2f}x"]
    for c in cases:
        before = float(((c.pre_state_summary or {}).get("objectives") or {}).get("speedup") or 0.0)
        after = (c.outcome or {}).get("speedup")
        if after is not None and before > 0:
            verdict = f"{after:.2f}x (parent {before:.2f}x, ratio {after / before:.2f})"
        else:
            err = str((c.provenance or {}).get("error", ""))[-160:].replace("\n", " ")
            verdict = f"[{c.status}] {err}"
        landed = f"  [landed: {c.code_diff_ref}]" if c.code_diff_ref else "  [landed: nothing]"
        lines.append(f"- {c.hypothesis.summary[:110]} -> {verdict}{landed}")
    with memory_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# --- commands -------------------------------------------------------------------------

# Directories a container restart empties here. A run whose graded
# references live on one of these comes back measuring nothing.
EPHEMERAL_ROOTS = ("/opt", "/root", "/tmp", "/var/tmp")

# grader.args keys that name data a candidate is GRADED AGAINST. Losing one
# does not stop a run -- it silently scores every candidate 0.0.
GRADED_INPUT_KEYS = ("ref_tensors_dir", "refdata_dir", "gold_dir")

# Keys naming an expensive CACHE. Losing one is not fatal -- it is recomputed
# -- but on ephemeral storage it is recomputed on every restart, which for the
# h3 reference timings means a second engine load and 43 extra requests per
# grade, and twice the exposure to the engine's transient wedge. Warn only.
CACHE_PATH_KEYS = ("ref_cache_path",)


def preflight_inputs(config, log=print) -> list[str]:
    """Check the task's declared inputs before a run spends anything.

    This exists because of a specific, expensive failure: `ref_tensors_dir`
    pointed at /opt/h3ref/taskdata_tensors, a DSW restart emptied /opt, and
    the tier-3 gate then compared nothing and scored every candidate 0.0.
    The run reported 14 generations of `[barren]` -- the same word it uses
    when the agents genuinely propose nothing -- and burned ~9 h of GPU
    before anyone opened a quality.json. Nothing in the loop could notice:
    a missing reference and a bad candidate produced identical verdicts.

    Returns the fatal problems. A graded input that is missing is fatal: the
    run cannot measure anything and should not start. One that merely sits
    on ephemeral storage is a warning -- it works today and will vanish at
    the next restart, which is worth saying once, loudly, while it is cheap
    to move.
    """
    args = (getattr(config, "grader", None) and config.grader.args) or {}
    fatal: list[str] = []
    for key in GRADED_INPUT_KEYS:
        raw = args.get(key)
        if not raw:
            continue
        path = Path(str(raw))
        # An empty directory is as useless as an absent one and is the more
        # likely state after someone recreates the path by hand: the check
        # would pass and the gate would still compare nothing.
        if path.is_dir() and not any(path.iterdir()):
            fatal.append(
                f"grader.args.{key} = {path} exists but is empty. Every "
                f"candidate would be graded against nothing and score 0.0, "
                f"and the run would report barren generations with no error. "
                f"Rebuild the references into it.")
        elif not path.exists():
            fatal.append(
                f"grader.args.{key} = {path} does not exist. Every candidate "
                f"would be graded against nothing and score 0.0, and the run "
                f"would report barren generations with no error. Rebuild the "
                f"references, or point this at where they are.")
        elif str(path).startswith(EPHEMERAL_ROOTS):
            log(f"  [preflight] WARNING: grader.args.{key} is on {path} -- "
                f"{'/'.join(EPHEMERAL_ROOTS)} do not survive a restart here. "
                f"The references are present now, but when they vanish this "
                f"run will score every candidate 0.0 and look barren. Move "
                f"them onto the workspace volume.")
    # Caches are not fatal: a missing one is rebuilt. One on ephemeral storage
    # is rebuilt every restart, which is a cost, not a correctness problem.
    for key in CACHE_PATH_KEYS:
        raw = args.get(key)
        if raw and str(Path(str(raw))).startswith(EPHEMERAL_ROOTS):
            log(f"  [preflight] WARNING: grader.args.{key} is on {raw} and will "
                f"be lost on every restart, so each grade pays to rebuild it. "
                f"Move it onto the workspace volume.")
    return fatal


def cmd_check(paths, config) -> int:
    from simpleevolve import grading

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.repo, capture_output=True, text=True).stdout.strip()
    graded = grading.grade_one(paths, config, Attempt(commit_hash=head, agent_id="check", title="baseline",
                                                      generation=0, parent_hash=""))
    print(f"CHECK score={graded.score} status={graded.status}\n{graded.feedback}")
    return 0 if graded.score else 1


def cmd_run(paths, config, task_dir, args) -> int:
    run_dir = paths.run_dir
    # Before anything is spent: can this run measure at all? A missing graded
    # reference is indistinguishable, once the loop is running, from a model
    # that proposes nothing -- so it is caught here, where it is still one
    # clear message instead of hours of silent zeros.
    for problem in preflight_inputs(config):
        print(f"  [preflight] FATAL: {problem}", flush=True)
        return 2
    # `probe_target` used to be read by nobody: the probe ran unconditionally,
    # so turning it off in a task file did nothing and said it had.
    if config.spec.probe_target:
        # Measured at the thread count the grader pins its engines to, when
        # the task declares one: a bandwidth or a GEMM rate read at 144
        # threads is not the ceiling the thing being scored can reach, and
        # the roofline divides by exactly that number.
        target = TargetProfile.load_or_probe(
            paths.shared / "target_profile.json",
            threads=(config.grader.args or {}).get("threads"))
    else:
        target = TargetProfile()
        print("=== target probe disabled by spec.probe_target: no measured device "
              "constants, so no roofline and no analytical floor ===", flush=True)
    spec = SpecializationSpec.from_config(config)
    lib_path = Path(config.spec.recipe_library) if config.spec.recipe_library else run_dir / "recipes.json"
    recipes = RecipeLibrary(lib_path)
    # Researched once per device and cached beside the recipe library: a probe
    # measures how fast this machine is, not which mechanisms it offers, and a
    # search cannot reach for an instruction it has never heard of.
    tracker0 = LoggingClaude(run_dir / "call_log.csv", effort=config.agents.effort)
    agents_env = audit.settings_env(config.agents.settings, label="agents.settings") or None
    if agents_env:
        print(f"=== agents: {config.agents.model}"
              + (f" at effort {config.agents.effort}" if config.agents.effort else "")
              + f", via {Path(config.agents.settings).name} (this run's subprocesses only) ===",
              flush=True)
    # The dossier researches an accelerator's documented mechanisms. There is
    # nothing to research on a host with no accelerator, and asking anyway
    # spends up to forty minutes producing facts about a device named
    # "unknown", so the question is skipped rather than asked badly. The test
    # is for "cuda", not against "cpu": an unprobed or failed profile knows of
    # no accelerator either, and it is the same forty minutes wasted.
    if config.spec.device_dossier and target.kind == "cuda":
        ctx_dossier = dsr.build(target, make_runner(tracker0, "dossier", env=agents_env),
                                cache_dir=lib_path.parent, model=config.agents.model)
    else:
        ctx_dossier = dsr.Dossier(device=target.device)
    if ctx_dossier.facts:
        print(f"=== device dossier: {len(ctx_dossier.facts)} researched fact(s), "
              f"{ctx_dossier.disagreements} contradicting the probe ===", flush=True)
    ctx = CompilerContext(spec=spec, target=target, recipes=recipes,
                          use_recipes=not args.no_recipes, device_dossier=ctx_dossier)
    print("=== target ===\n" + target.render(), flush=True)

    tracker = LoggingClaude(run_dir / "call_log.csv", effort=config.agents.effort)
    # --- isolation, before anything an agent could read ----------------
    # One call, no machine-specific paths. `setup` probes for a uid and a
    # reachable worktree root, applies what the machine allows, and then
    # CHECKS -- by reading as that uid -- that what it applied is real.
    from . import isolation
    # A previous run that was killed before it could put the modes back
    # left them here. Restoring first means a hard kill costs nothing
    # beyond the next startup, instead of leaving the checkout at 0700
    # with nobody aware of it.
    restore_file = paths.run_dir / "isolation_restore.json"
    try:
        isolation.restore(json.loads(restore_file.read_text(encoding="utf-8")))
        restore_file.unlink()
    except (OSError, ValueError):
        pass
    iso = isolation.setup(paths, task_dir, config)
    if iso.changed_modes:
        restore_file.write_text(json.dumps(iso.changed_modes), encoding="utf-8")

        def _put_back():
            isolation.restore(iso.changed_modes)
            isolation.unplant(paths, task_dir)
            restore_file.unlink(missing_ok=True)

        atexit.register(_put_back)
    print("  " + iso.render().replace("\n", "\n  "), flush=True)
    if not iso.ok:
        print("ABORTING: isolation was supposed to hold and does not. A measurement "
              "the measured party can read is not a measurement.", flush=True)
        return 1
    # Write the RESOLVED uid back: `-1` means "work it out", and every
    # downstream reader (worktree ownership, the CLI's privilege drop)
    # needs the answer, not the question.
    config.spec.agent_uid = iso.uid
    (paths.run_dir / "isolation.txt").write_text(iso.render() + "\n", encoding="utf-8")
    if iso.uid:
        tracker0.uid = tracker.uid = iso.uid
        tracker0.home = tracker.home = str(Path(paths.agents) / ".home")


    engine, store, archive, memory_path = build(
        paths, config, task_dir, tracker, ctx,
        tripwire=iso.nonce,
        workers=args.workers, n_children=args.n_children, top_k=args.top_k,
        num_parents=args.num_parents, use_context=not args.no_context,
        use_sentinels=not args.no_sentinels, implement_timeout=args.implement_timeout,
    )

    # What the judge's track record says about itself, rebuilt from the plan
    # store. Printed because a correction applied to the search's ranking
    # should not be invisible: a resume that recovers nothing looks exactly
    # like a fresh run, and that used to be true of every resume.
    n_records = len(engine.calibration.records)
    if n_records:
        now = utcnow()
        bias = engine.calibration.bias(now)
        rho = engine.calibration.rank_correlation(now)
        print(f"  [calibration] {n_records} past prediction(s) restored; "
              + (f"bias {bias:+.3f}"
                 if bias else f"fewer than {MIN_SAMPLES_FOR_BIAS} revealed, no bias yet")
              + (f", rank correlation {rho:+.2f}, so the judge's estimate carries weight "
                 f"{engine.calibration.trust(now):.2f}" if rho is not None else
                 ", ordering skill not measurable yet, so the judge keeps full weight"),
              flush=True)
    if config.spec.control_slots:
        print(f"  [control] {config.spec.control_slots} of {args.top_k} slot(s) per generation go "
              "to a gated candidate the judge did not pick, so its ranking can be compared "
              "against an unbiased draw", flush=True)

    progress_csv = run_dir / "progress.csv"
    rows, progress_fields = [], PROGRESS_FIELDS
    if progress_csv.exists():
        with progress_csv.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows, progress_fields = migrate_progress(progress_csv, rows)
    else:
        with progress_csv.open("w", newline="") as f:
            csv.writer(f).writerow(PROGRESS_FIELDS)
    start_gen = int(rows[-1]["gen"]) + 1 if rows else 0
    history = [float(r["best_so_far"]) for r in rows]

    print("=== baseline ===", flush=True)
    baseline = next((p for p in store.all() if p.generation == -1 and p.result_ref), None)
    if baseline is not None:
        engine.baseline_state = load_state(paths.runtime_states / f"{baseline.result_ref}.json")
    else:
        try:
            engine.build_baseline(SEED_TEXT)
        except BaselineMeasurementError as exc:
            print(f"baseline failed: {exc}", flush=True)
            return 1
    # Audit this run's attributability against its own baseline, before any
    # generation consumes the numbers. Findings are printed, stored, and shown
    # to the agents, so a search is never handed a figure the system cannot
    # vouch for. A warning does not stop the run; an unexamined number would.
    base_plan = next((p for p in store.all() if p.generation == -1 and p.metadata), None)
    findings = selfcheck.run(spec, target, base_plan.metadata if base_plan else None)
    report = selfcheck.render(findings)
    print(report, flush=True)
    (run_dir / "attribution_selfcheck.txt").write_text(report + "\n", encoding="utf-8")
    ctx.selfcheck_note = "\n".join(f.render() for f in findings if not f.ok)
    # The baseline is graded exactly like a candidate, so its score IS this
    # harness's answer for "no change". Handing it to the agents turns an
    # unwritten caveat into a number they can compare against: three runs of
    # h3_video scored the untouched engine 0.9837, 1.0020 and 1.0072, and a
    # generation that lands 1.01 has not cleared that.
    # What every agent will be told about where the time goes. Printed, and
    # with spec.require_profile a missing profile stops the run here: a search
    # that cannot say where the time goes plans blind (qwen38_flash_vllm ran
    # nine generations of host-side edits against a GPU-bound engine).
    base_meta = base_plan.metadata if base_plan is not None else None
    print("  [profile] " + measured_ctx.render(base_meta, ctx.spec, "THE BASELINE")
          .replace("\n", "\n  [profile] "), flush=True)
    if config.spec.require_profile and not measured_ctx.has_profile(base_meta, ctx.spec):
        raise SystemExit(
            "spec.require_profile: the baseline evaluation reported no profile (no "
            "diagnostics.profile, no profile_by_scenario device time, no per-kernel rows), so "
            "no agent could be told where the time goes. Fix the grader's profiling pass, or "
            "set spec.require_profile: false to run without it.")
    if base_plan is not None and base_plan.true_score:
        ctx.noise_floor = float(base_plan.true_score)
        ctx.repeat_noise = (base_plan.metadata or {}).get("measurement_noise") or None
        print(f"  [noise] the unmodified engine measured itself at {ctx.noise_floor:.4f}x; "
              f"differences under {abs(ctx.noise_floor - 1.0) * 100:.1f}% are not readable "
              "as progress", flush=True)
    record = intervention.Record()

    t0 = time.time() - (float(rows[-1]["wall_elapsed_s"]) if rows else 0.0)

    stop_reason = "generation budget exhausted"
    # Read back from the store, not started at zero: barrenness is a fact
    # about the lineage, not about this process.
    barren = barren_streak(store, start_gen)
    if barren:
        engine.parent_rank = barren
        print(f"  [resume] the {barren} generation(s) before {start_gen} measured nothing; "
              f"branching from parent rank {barren} rather than the incumbent", flush=True)
    for gen in range(start_gen, args.generations):
        print(f"=== generation {gen} ===", flush=True)
        engine.state_of_run["barren"] = barren
        plans = engine.iterate(gen)
        # A generation that measured nothing means the machinery is broken (the
        # model endpoint is refusing calls, every implement crashed), not that
        # the search is out of ideas. Burning the remaining budget on it only
        # buries the cause under empty generations, so stop and say so.
        if any(p.true_score is not None for p in plans):
            barren = 0
            engine.parent_rank = 0
        else:
            # Distinguish the two ways a generation can carry no measured score.
            # A no-op candidate means the implement step produced nothing new
            # (the A/B loop reverted every edit): that is the search failing to
            # make progress, not broken machinery, so it must NOT abort the run
            # the way a crashed/timeout generation does. It steps the parent
            # back so the next brood branches off a different ancestor.
            noops = [p for p in plans
                     if ((p.metadata or {}).get("noop") or {}).get("kind") == "tree_identical"]
            failures = [p for p in plans if p not in noops]
            if noops and not failures:
                barren += 1
                print(f"  [no-op] generation {gen} implemented only no-op candidates "
                      f"({barren} in a row); stepping the parent back rather than aborting",
                      flush=True)
                engine.parent_rank = barren
            else:
                barren += 1
                print(f"  [barren] generation {gen} produced no measured candidate "
                      f"({barren} in a row)", flush=True)
                engine.parent_rank = barren
                if barren >= MAX_BARREN_GENERATIONS:
                    stop_reason = (f"{barren} consecutive generations produced no measured candidate — "
                                   "check call_log.csv for failing claude calls")
                    print(f"ABORTING: {stop_reason}", flush=True)
                    break
        # Every executed candidate is an experiment on the attribution itself:
        # the hypothesis named a term, the measurement says which term moved.
        # Disagreement means a term carries the right number under the wrong
        # name, which neither closure nor a known-answer test can detect.
        by_commit = {p.commit_hash: p for p in store.all() if p.commit_hash}
        for pl in plans:
            parent = by_commit.get((pl.metadata or {}).get("parent_commit"))
            if pl.metadata and parent and parent.metadata:
                record.add(intervention.check(
                    spec, target, parent.metadata, pl.metadata, pl.hypothesis,
                    case_id=pl.id[:12]))
        ctx.track_record = record.render()
        if record.checks:
            (run_dir / "attribution_track_record.txt").write_text(
                record.render(limit=50) + "\n", encoding="utf-8")

        anchoring = engine.state_of_run.get("code_refs")
        best = best_plan(store, config.spec.promotion_margin)
        best_score = best.true_score if best else 0.0
        history.append(best_score)
        report = build_report(spec, target, best.metadata if best else None)
        # Bookkeeping after the generation was measured and promoted. An
        # exception here used to exit the driver before the progress row was
        # written, so the supervisor re-ran the whole generation -- four times
        # on h3-video gen 16, ~3.5 h each, over one malformed `preconditions`.
        # The promotions survive a restart; the recipe is the only thing lost
        # by skipping it, so skip it and say so.
        try:
            added = recipes.ingest(
                [c for c in archive.all() if (c.provenance or {}).get("generation") == gen],
                target=ctx.target_key, run=run_dir.name, min_gain=config.spec.min_gain,
                repo=paths.repo,
            )
            recipes.save()
        except Exception as exc:                  # noqa: BLE001
            added = []
            print(f"  [recipes] ingest failed, generation kept: {type(exc).__name__}: {exc}",
                  flush=True)
        append_memory(memory_path, gen, archive, best_score)
        frac = report.min_fraction()
        roofline_cell, roofline_said = roofline_cells(frac)
        row = {
            "gen": gen, "evals": sum(1 for _ in store.all()), "best_so_far": best_score,
            "wall_elapsed_s": round(time.time() - t0, 1), "n_claude_calls": tracker.n_calls,
            "n_cases": len(archive.all()), "min_roofline_fraction": roofline_cell,
            # Blank, not 0, when the generation had no brood to measure: the
            # same distinction roofline_cells draws for an absent floor.
            "plans_anchored": (round(anchoring["fraction"], 3) if anchoring else ""),
        }
        with progress_csv.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=progress_fields,
                           extrasaction="ignore").writerow(row)
        status = (f"gen {gen} done: best {best_score:.3f}x, roofline {roofline_said}, "
                  f"{tracker.n_calls} claude calls, +{len(added)} recipes"
                  + (f", {anchoring['anchored']}/{anchoring['plans']} plans anchored"
                     if anchoring else ""))
        (run_dir / "status.txt").write_text(status + "\n", encoding="utf-8")
        print(status, flush=True)
        decision = should_stop(report, history, roofline_fraction=config.spec.stop_at_roofline_fraction,
                               plateau_generations=config.spec.plateau_generations,
                               min_gain=config.spec.min_gain,
                               measured=measured_generations(store, len(history)))
        if decision.stop:
            stop_reason = decision.reason
            break

    best = best_plan(store, config.spec.promotion_margin)
    report = build_report(spec, target, best.metadata if best else None)
    summary = {
        "best_score": best.true_score if best else None,
        "best_commit": best.commit_hash if best else None,
        "best_summary": (best.text.splitlines()[0] if best and best.text else ""),
        "stop_reason": stop_reason,
        "history": history,
        "roofline": report.render(),
        "claude_calls": tracker.n_calls,
        "recipes": len(recipes.recipes),
        "target": target.to_dict(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "target"}, indent=2), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--check", action="store_true", help="build the run and grade the baseline only")
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--n-children", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--num-parents", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--implement-timeout", type=int, default=9000,
                    help="seconds one implement agent may run (a timeout costs the whole candidate)")
    ap.add_argument("--no-context", action="store_true", help="ablation: plain infra-engine prompts")
    ap.add_argument("--no-recipes", action="store_true", help="ablation: no recipe library in prompts")
    ap.add_argument("--no-sentinels", action="store_true",
                    help="ablation: never substitute the task's fallback hypotheses, so every "
                         "executed candidate came from the model")
    ap.add_argument("overrides", nargs="*", help="task.yaml dotted overrides, e.g. agents.model=opus")
    args = ap.parse_args(argv)
    # A stopped driver must not leave a grader's model server holding the GPU.
    from simpleevolve.grader import install_reaper
    install_reaper()
    paths, config, task_dir = resolve_run(args.task, args.overrides, args.run_dir)
    print(f"run dir: {paths.run_dir}", flush=True)
    if args.check:
        return cmd_check(paths, config)
    return cmd_run(paths, config, task_dir, args)


if __name__ == "__main__":
    sys.exit(main())
