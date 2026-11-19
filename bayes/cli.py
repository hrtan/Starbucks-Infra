"""``bayes-evolve`` — drive the dual-track loop end to end.

Reads the same ``task.yaml`` as ``simple-evolve start`` (the ``bayes:`` section
is optional and defaults), builds the SimpleEvolve run on disk, then assembles
the engine from the adapters in this package. One command:

    bayes-evolve start -c examples/prime_speedup/task.yaml \\
        bayes.generations=10 bayes.n_children=8 bayes.top_k=2
"""

from __future__ import annotations

import argparse
import sys

from simpleevolve.config import load_config
from simpleevolve.workspace import create_run, find_run

from .adapters import ClaudeChildGenerator, SimpleEvolveExecutor
from .embedding import EmbeddingService
from .engine import DualTrackBayesianEngine
from .interceptor import ExecutionInterceptor
from .plans import PlanStore
from .surrogate import BayesianSurrogate


def cmd_start(args) -> int:
    config, task_dir = load_config(args.config, args.overrides)
    paths = create_run(config, task_dir)
    b = config.bayes

    plan_store = PlanStore(paths.shared / "bayes_plans")
    embedding = EmbeddingService(
        endpoint=b.embedding_endpoint,
        model=b.embedding_model,
        dim=b.embedding_dim,
        mock=b.embedding_mock,
        api_key=b.embedding_api_key or None,
    )
    surrogate = BayesianSurrogate(
        minimize=config.task.minimize, proj_dim=b.surrogate_proj_dim
    )
    interceptor = ExecutionInterceptor(kappa_child=b.kappa_child, top_k=b.top_k)
    generator = ClaudeChildGenerator(config.task.description.strip(), model=config.agents.model)
    executor = SimpleEvolveExecutor(
        paths, config, task_dir, plan_store, model=config.agents.model
    )
    engine = DualTrackBayesianEngine(
        store=plan_store,
        embedding=embedding,
        surrogate=surrogate,
        interceptor=interceptor,
        generate_children=generator,
        execute_and_score=executor,
        kappa_parent=b.kappa_parent,
        num_parents=b.num_parents,
        n_children=b.n_children,
        selection=b.selection,
        temperature=b.temperature,
        eval_cooldown=b.eval_cooldown,
        min_samples_for_surrogate=b.surrogate_min_samples,
    )

    seed_texts = b.seed_texts or [
        "Baseline: leave the seed implementation unchanged and measure it as-is."
    ]
    final = engine.run(b.generations, seed_texts=seed_texts)

    ranked = sorted(
        (p for p in final if p.true_score is not None),
        key=lambda p: p.true_score,
        reverse=not config.task.minimize,
    )
    if ranked:
        best = ranked[0]
        print(
            f"best: {best.true_score:.4f}  {best.commit_hash[:8] or '(uncommitted)'}  "
            f"{best.text.splitlines()[0][:56] if best.text else ''}"
        )
    print(f"run: {paths.run_dir}")
    return 0


def cmd_inspect(args) -> int:
    paths, _ = find_run()
    store = PlanStore(paths.shared / "bayes_plans")
    rows = store.all()
    if not rows:
        print("no plans yet")
        return 0
    print(f"{'id':<18}{'score':>10}  {'gen':>3}  {'status':<9}title")
    for p in sorted(
        rows, key=lambda p: (p.true_score is not None, p.true_score), reverse=True
    ):
        score = "       -" if p.true_score is None else f"{p.true_score:9.4f}"
        title = (p.text.splitlines()[0] if p.text else "")[:48]
        print(f"{p.id:<18}{score:>10}  {p.generation:>3}  {p.status:<9}{title}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bayes-evolve")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("start", help="build a run and drive the dual-track loop")
    p.add_argument("-c", "--config", required=True)
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. bayes.n_children=16")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("inspect", help="list the plan population of a run")
    p.set_defaults(func=cmd_inspect)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())