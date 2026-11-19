"""Correctness, environment, noise and trace references survive the full chain.

The doc's Phase A contract: one real evaluation must leave enough on disk to
recover the pre-state, hypothesis, post-state and transition — and nothing may
be dropped between ``grade_one -> ExecutionResult -> PlanStore``. This drives the
real ``system_opt`` grader once and checks every field of that chain.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bayes.adapters import SimpleEvolveExecutor
from bayes.engine import is_comparable_measurement
from bayes.plans import Plan, PlanStore
from bayes.runtime_state import load_state
from bayes.trace_graph import load_graph
from simpleevolve.config import load_config
from simpleevolve.workspace import create_run

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "system_opt"


@pytest.fixture(scope="module")
def infra_run(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("infra_pipeline")
    config, task_dir = load_config(
        EXAMPLE / "task.yaml", [f"run.run_dir={run_dir}", "agents.count=1"]
    )
    paths = create_run(config, task_dir)
    return paths, config, task_dir


def _noop(prompt, *, cwd, model, **kwargs):
    return ""


def test_metadata_flows_grader_to_result_to_store(infra_run):
    paths, config, task_dir = infra_run
    store = PlanStore(paths.shared / "bayes_plans")
    executor = SimpleEvolveExecutor(
        paths, config, task_dir, store, run_claude=_noop, require_runtime_metadata=True
    )

    result = executor(Plan(text="baseline: measure the seed unchanged"))

    # Comparable: a real number, a measured status, correctness passed, and the
    # runtime metadata the infra path requires.
    assert result.status == "improved"
    assert result.score is not None and result.score > 0
    assert is_comparable_measurement(result)
    assert result.trace_ref and result.runtime_state_ref

    md = result.metadata
    assert md["correctness"]["passed"] is True
    assert md["objectives"]["speedup"] > 0
    assert md["measurement_noise"]["repetitions"] == 1
    assert md["environment"]["accelerator"] == "cpu"
    assert len(md["trace_events"]) >= 4  # run + tokenize/embed/transformer_layers

    # The trace graph and runtime state are on disk and reloadable.
    graph = load_graph(paths.traces / f"{result.trace_ref}.json")
    assert graph.critical_path, "a nested trace must produce a critical path"
    state = load_state(paths.runtime_states / f"{result.runtime_state_ref}.json")
    assert "speedup" in state.objectives
    assert state.bottlenecks, "bottlenecks must be derived from the critical path"

    # And none of it is dropped when the result is stored on a Plan.
    plan = Plan(
        text="baseline: measure the seed unchanged",
        commit_hash=result.commit_hash,
        true_score=result.score,
        status=result.status,
        metadata=md,
        result_ref=result.runtime_state_ref,
    )
    store.save(plan)
    restored = store.get(plan.id)
    assert restored.metadata["correctness"]["passed"] is True
    assert restored.metadata["objectives"]["speedup"] == pytest.approx(md["objectives"]["speedup"])
    assert restored.result_ref == result.runtime_state_ref


def test_incorrect_candidate_is_not_comparable(infra_run):
    paths, config, task_dir = infra_run
    store = PlanStore(paths.shared / "bayes_plans")

    # Delete the program the grader measures: the candidate cannot be correct.
    def sabotage(prompt, *, cwd, model, **kwargs):
        (Path(cwd) / "pipeline.py").unlink()
        return ""

    executor = SimpleEvolveExecutor(
        paths, config, task_dir, store, run_claude=sabotage, require_runtime_metadata=True
    )
    result = executor(Plan(text="delete the program"))
    assert result.status == "incorrect"
    assert is_comparable_measurement(result) is False