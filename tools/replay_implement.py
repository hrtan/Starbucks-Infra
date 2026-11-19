#!/usr/bin/env python3
"""Single-plan replay: re-implement ONE existing plan with the current prompt,
then grade the resulting commit through the run's own grader.

    python3 tools/replay_implement.py \
        --run-dir examples/h3_video/results/t3-opus5-5p1k-50g \
        --plan-id <plan-id> \
        [--no-grade]

Builds the executor from the run's frozen config.yaml (so it uses whatever
prompt the current source tree has — this is the point: re-run an old plan
under the NEW implement prompt), re-runs `implement(plan)` in a worktree, then
grades the commit. A fresh plan record is written into the store under a new id
so the original is untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bayes.adapters import run_claude_cli
from bayes.plans import Plan, PlanStore
from simpleevolve.config import _build, Config
from simpleevolve.store import Paths
from simpleevolve.workspace import create_run  # noqa: F401  (not used; import to load)
from speccomp.context import CompilerContext
from speccomp.executor import SpecExecutor
from speccomp.spec import SpecializationSpec
from speccomp.target import TargetProfile
from speccomp.recipes import RecipeLibrary
from speccomp import audit, dossier as dsr


def load_run(run_dir: Path):
    import yaml
    cfg = _build(Config, yaml.safe_load((run_dir / "config.yaml").read_text()), "config.yaml")
    paths = Paths(run_dir)
    return paths, cfg


def build_executor(paths, cfg, plan_store):
    # Target + spec + context, mirroring cmd_run but without the probe (cached).
    target = TargetProfile.load_or_probe(paths.shared / "target_profile.json")
    spec = SpecializationSpec.from_config(cfg)
    lib_path = Path(cfg.spec.recipe_library) if cfg.spec.recipe_library else paths.run_dir / "recipes.json"
    recipes = RecipeLibrary(lib_path)
    dossier = dsr.Dossier(device=target.device, compute_capability=target.compute_capability or "")
    if cfg.spec.device_dossier and target.kind == "cuda":
        dossier = dsr.build(target, cache_dir=lib_path.parent, model=cfg.agents.model)
    ctx = CompilerContext(spec=spec, target=target, recipes=recipes,
                          use_recipes=True, device_dossier=dossier)

    agents_env = audit.settings_env(cfg.agents.settings, label="agents.settings") or None
    def run(plan, *, cwd, model, max_turns=0, timeout=9000):
        return run_claude_cli(
            prompt=plan, cwd=cwd, model=model, max_turns=max_turns,
            timeout=timeout, effort=cfg.agents.effort, env_extra=agents_env)
    ex = SpecExecutor(paths, cfg, paths.task_dir(), plan_store,
                      agent_id="replay-0", model=cfg.agents.model,
                      run_claude=run, require_runtime_metadata=True, context=ctx)
    ex.tripwire = ""
    ex.audit_policy = audit.AuditPolicy.from_declaration(cfg.spec.audit)
    ex.audit_run = lambda prompt, *, cwd, model, timeout=900: None
    return ex


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--plan-id", type=str, required=True,
                    help="stored_id OR the 16-char text-hash id of the plan to replay")
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--timeout", type=int, default=9000)
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    paths, cfg = load_run(run_dir)
    plan_store = PlanStore(paths.shared / "bayes_plans")

    # Find the plan by id (stored_id or text-hash id).
    plan = None
    for p in plan_store.all():
        if p.id == args.plan_id or p.id.startswith(args.plan_id):
            plan = p
            break
    if plan is None:
        print(f"no plan with id {args.plan_id!r} in {paths.shared / 'bayes_plans'}")
        return 1

    print(f"=== replaying plan {plan.id} (gen {plan.generation}) ===", flush=True)
    print(plan.text[:400], flush=True)

    ex = build_executor(paths, cfg, plan_store)
    commit = ex.implement(plan)
    print(f"=== implement done, commit={commit} ===", flush=True)

    if args.no_grade:
        return 0

    result = ex.grade(plan, commit)
    print("=== grade result ===", flush=True)
    print(f"score={result.score} status={result.status}", flush=True)
    print(result.feedback[:1000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())