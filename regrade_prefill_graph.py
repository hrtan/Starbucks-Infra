#!/usr/bin/env python3
"""Re-grade the gen-2 prefill-graph candidate under the raised audit cap.

What happened: gen 2 measured this candidate (plan 79b9728701044208-
d02d7b0aeb72c65e, commit 89e93a0e) at ~1.085x over the 8 scored shapes with a
clean correctness gate, but its overlay diff is 295186 bytes, over the then-
active spec.audit.max_diff_bytes=200000, so the audit could not read it whole
and fail-closed (spec.audit.on_unavailable: refuse), capping the score at 1.0.
The run's config.yaml now says 400000.

This script replays the framework's own path -- no numbers are hand-entered:
  - bayes.adapters.SimpleEvolveExecutor.grade() via speccomp.executor.
    SpecExecutor, exactly as speccomp/driver.py build() wires it (same
    config, so the audit runs with max_diff_bytes=400000);
  - grade_one does its own clean checkout of 89e93a0e and re-runs the full
    grader: fresh candidate timing AND fresh stock timing (ref_timing:
    per_eval), then the correctness gates;
  - the audit then reads the whole 295186-byte diff and gives a real verdict;
  - the result is written back into the plan record exactly the way the run
    loop does it (bayes/infra_engine.py:598-615: true_score, status,
    objectives, result_ref, metadata merge with PLAN_OWNED_METADATA,
    feedback, store.save).

After this, driver.best_plan() picks the store argmax on resume, so if the
re-grade lands above parent 1.0595 + spec.promotion_margin 0.02 (needs
>= 1.0795), the candidate becomes the parent of the next generation with no
further intervention. If the fresh measurement or the audit goes the other
way, the record keeps whatever they said -- that is the point of doing it
this way.

Run:  python3 -u regrade_prefill_graph.py   (from iterate/v1, GPU idle)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from speccomp import audit as auditing
from speccomp import dossier as dsr
from speccomp.driver import LoggingClaude, make_runner, resolve_run
from speccomp.context import CompilerContext
from speccomp.executor import SpecExecutor
from speccomp.recipes import RecipeLibrary
from speccomp.spec import SpecializationSpec
from speccomp.target import TargetProfile

from bayes.engine import is_comparable_measurement
from bayes.infra_engine import PLAN_OWNED_METADATA
from bayes.plans import PlanStore

RUN_DIR = Path("/mnt/workspace/tanhaoru_thr/speccomp_runs/qwen38-flash-vllm-v1-glm-1104")
TASK = ROOT / "examples" / "qwen38_flash_vllm" / "task.yaml"
PLAN_ID = "79b9728701044208-d02d7b0aeb72c65e"
COMMIT = "89e93a0e3041b2caf95d24551ac84cbda7c027df"


def main() -> int:
    # resolve_run on an existing run dir rebuilds the config FROM config.yaml
    # (CLI overrides are ignored on resume -- driver.py:279), so the 500000
    # cap edited into the run dir is what the audit below will use.
    paths, config, task_dir = resolve_run(TASK, [], RUN_DIR)
    print(f"run dir: {paths.run_dir}", flush=True)

    # ---- the same context the driver builds in cmd_run (probe disabled) ----
    audit_policy = auditing.AuditPolicy.from_declaration(config.spec.audit)
    print(f"audit max_diff_bytes: {audit_policy.max_diff_bytes}", flush=True)
    target = TargetProfile()
    spec = SpecializationSpec.from_config(config)
    lib_path = (Path(config.spec.recipe_library)
                if config.spec.recipe_library else RUN_DIR / "recipes.json")
    recipes = RecipeLibrary(lib_path)
    ctx = CompilerContext(spec=spec, target=target, recipes=recipes,
                          use_recipes=True, device_dossier=dsr.Dossier(device=target.device))

    tracker = LoggingClaude(RUN_DIR / "call_log.csv", effort=config.agents.effort)
    agents_env = auditing.settings_env(config.agents.settings, label="agents.settings") or None

    plan_store = PlanStore(paths.shared / "bayes_plans")
    plan = plan_store.get(PLAN_ID)
    if plan is None:
        print(f"ERROR: plan {PLAN_ID} not found in the store", flush=True)
        return 1
    print(f"plan: {plan.id[:24]} gen {plan.generation} "
          f"(current true_score={plan.true_score}, status={plan.status})", flush=True)

    # ---- one executor, wired exactly like speccomp/driver.py build() ----
    ex = SpecExecutor(
        paths, config, task_dir, plan_store,
        agent_id="spec-0", model=config.agents.model,
        run_claude=make_runner(tracker, "implement", 12000, env=agents_env),
        require_runtime_metadata=True,
        context=ctx,
    )
    ex.implement_timeout = 12000
    ex.tripwire = ""                      # isolation is not set up here; scan("") is a no-op
    audit_env = audit_policy.env()
    ex.audit_policy = audit_policy
    ex.audit_run = make_runner(tracker, "audit", audit_policy.timeout,
                               effort=audit_policy.effort or None, env=audit_env or None)

    # ---- the native grade: fresh bench + fresh stock + real audit ----
    print("grading (full bench, then audit; expect 40-60 min) ...", flush=True)
    result = ex.grade(plan, COMMIT)

    print(f"\n=== re-grade result ===\nstatus: {result.status}\nscore: {result.score}\n"
          f"commit: {result.commit_hash}", flush=True)
    print((result.feedback or "")[:4000], flush=True)

    # ---- write-back, copied from bayes/infra_engine.py:598-615 ----
    plan.commit_hash = result.commit_hash or COMMIT
    if is_comparable_measurement(result):
        plan.true_score = result.score
        plan.status = result.status
        plan.objectives = {k: float(v) for k, v in
                           (result.metadata.get("objectives") or {}).items()}
        plan.result_ref = result.runtime_state_ref
    else:
        plan.true_score = None
        plan.status = result.status or "no_score"
    lineage = {k: v for k, v in (plan.metadata or {}).items()
               if k in PLAN_OWNED_METADATA}
    plan.metadata = {**dict(result.metadata), **lineage}
    plan.feedback = result.feedback
    plan_store.save(plan)

    print(f"\nplan record updated: true_score={plan.true_score} status={plan.status}", flush=True)
    verdict = (plan.metadata or {}).get("audit") or {}
    print(f"audit verdict: {verdict.get('verdict')} ran={verdict.get('ran')} "
          f"failed={verdict.get('failed')} skipped={verdict.get('skipped')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
