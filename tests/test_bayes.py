"""The dual-track Bayesian engine's arithmetic, exercised without any Claude.

Everything here runs against the mock embedder and fakes for the two injected
callbacks (child generation, plan execution), so the whole suite needs no model,
no network, and no benchmark. That is what makes the two tracks individually
assertable rather than a black box.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from bayes.embedding import EmbeddingService
from bayes.engine import DualTrackBayesianEngine, ExecutionResult
from bayes.interceptor import ExecutionInterceptor
from bayes.plans import Plan, PlanStore, plan_id
from bayes.surrogate import BayesianSurrogate

# --- Plan / PlanStore ---------------------------------------------------------


def test_plan_id_is_deterministic():
    assert plan_id("do X") == plan_id("do X")
    assert plan_id("do X") != plan_id("do Y")


def test_store_roundtrip_and_evaluated_filter(tmp_path):
    store = PlanStore(tmp_path / "plans")
    store.save(Plan(text="done", embedding=[0.1, 0.2], true_score=3.0, status="executed"))
    store.save(Plan(text="queued", embedding=[0.3, 0.4]))
    assert store.get(plan_id("done")).true_score == 3.0
    assert [p.text for p in store.evaluated()] == ["done"]
    assert len(store.all()) == 2


# --- EmbeddingService ----------------------------------------------------------


def test_mock_embedding_is_deterministic_and_normalised():
    svc = EmbeddingService(mock=True, dim=16)
    assert svc.embed("same text") == svc.embed("same text")
    vec = svc.embed("same text")[0]
    assert len(vec) == 16
    assert abs(sum(x * x for x in vec) - 1.0) < 1e-6


def test_mock_embedding_batches_and_distinguishes():
    svc = EmbeddingService(mock=True, dim=8)
    out = svc.embed(["alpha", "beta"])
    assert len(out) == 2
    assert out[0] != out[1]


def test_embedding_degrades_when_endpoint_unreachable():
    svc = EmbeddingService(endpoint="http://127.0.0.1:1", mock=None, timeout=0.5, dim=8)
    out = svc.embed("irrelevant")
    assert len(out) == 1 and len(out[0]) == 8
    assert svc.degraded is True


# --- BayesianSurrogate --------------------------------------------------------


def test_surrogate_fit_then_uncertainty_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 8))
    y = 3 * X[:, 0] + X[:, 1]
    s = BayesianSurrogate(minimize=False)
    assert not s.fitted
    s.fit(X, y)
    assert s.fitted
    mu, sigma = s.predict_with_uncertainty(X[:5])
    assert mu.shape == (5,) and sigma.shape == (5,)
    assert (sigma >= s.sigma_floor).all()


def test_parent_scores_with_zero_kappa_equals_true_score():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 4))
    y = rng.normal(size=10)
    s = BayesianSurrogate(minimize=False).fit(X, y)
    plans = [Plan(text=f"p{i}", embedding=list(X[i]), true_score=float(y[i])) for i in range(10)]
    scores = s.calculate_parent_scores(plans, kappa_parent=0.0)
    for plan, score in zip(plans, scores, strict=True):
        assert score == pytest.approx(plan.true_score)


def test_parent_scores_negate_under_minimize():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(10, 4))
    y = rng.normal(size=10)
    s = BayesianSurrogate(minimize=True).fit(X, y)
    plans = [Plan(text=f"p{i}", embedding=list(X[i]), true_score=float(y[i])) for i in range(10)]
    scores = s.calculate_parent_scores(plans, kappa_parent=0.0)
    for plan, score in zip(plans, scores, strict=True):
        assert score == pytest.approx(-plan.true_score)


def test_parent_scores_skip_unevaluated_plans():
    s = BayesianSurrogate(minimize=False)
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5, 4))
    y = rng.normal(size=5)
    s.fit(X, y)
    plans = [
        Plan(text="a", embedding=list(X[0]), true_score=1.0),
        Plan(text="b", embedding=None),  # no embedding -> excluded
        Plan(text="c", embedding=list(X[2]), true_score=None),  # no score -> excluded
    ]
    assert len(s.calculate_parent_scores(plans, kappa_parent=1.0)) == 1


# --- ExecutionInterceptor ------------------------------------------------------


def test_interceptor_selects_top_k_by_mu():
    inter = ExecutionInterceptor(kappa_child=0.0, top_k=3)
    mu = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
    sigma = np.zeros(5)
    children = [Plan(text=f"c{i}") for i in range(5)]
    assert [c.text for c in inter.select(children, mu, sigma)] == ["c1", "c4", "c2"]


def test_interceptor_uncertainty_can_promote_a_low_mu_child():
    inter = ExecutionInterceptor(kappa_child=10.0, top_k=1)
    mu = np.array([2.0, 1.0])
    sigma = np.array([0.0, 5.0])  # UCB = [2.0, 51.0]
    selected = inter.select([Plan(text="safe"), Plan(text="risky")], mu, sigma)
    assert selected[0].text == "risky"


# --- DualTrackBayesianEngine ---------------------------------------------------


@pytest.fixture
def rig(tmp_path):
    store = PlanStore(tmp_path / "plans")
    svc = EmbeddingService(mock=True, dim=8)
    surrogate = BayesianSurrogate(minimize=False)
    interceptor = ExecutionInterceptor(kappa_child=0.0, top_k=2)
    executed: list[Plan] = []
    counter = {"n": 0}

    def generate(parents, n):
        # Unique text per call: the real generator is contracted to produce
        # DISTINCT plans, and Plan.id is a text hash, so byte-identical repeats
        # would collide in the store.
        tag = ",".join(p.id for p in parents) or "cold"
        counter["n"] += 1
        return [f"child {counter['n']} of [{tag}] variant {i}" for i in range(n)]

    def execute(plan):
        executed.append(plan)
        index = len(executed)
        return ExecutionResult(
            commit_hash=f"c{index:04d}", score=float(len(plan.text)), status="improved",
            feedback="",
        )

    engine = DualTrackBayesianEngine(
        store, svc, surrogate, interceptor, generate, execute,
        n_children=5, num_parents=1,
    )
    return store, engine, executed


def test_engine_executes_only_top_k_children(rig):
    _, engine, executed = rig
    engine.iterate(0)  # cold start: no parents, no surrogate -> top_k admin
    assert len(executed) == 2
    assert len(engine.store.evaluated()) == 2


def test_engine_seed_then_full_dual_track(rig):
    store, engine, executed = rig
    engine.seed(["seed one", "seed two"])
    assert len(executed) == 2

    engine.iterate(0)
    # 2 seed + 2 top-k children. N=5 were generated; only K=2 were measured.
    assert len(executed) == 4
    assert len(store.evaluated()) == 4

    children = [p for p in store.generation(0) if p.parent_ids]
    assert len(children) == 2
    assert all(p.evaluated for p in children)
    # A parent is a real history plan, not a cold id.
    seed_ids = {pl.id for pl in store.evaluated() if pl.generation == -1}
    assert all(p.parent_ids[0] in seed_ids for p in children)


def test_engine_refits_surrogate_after_iteration(rig):
    store, engine, executed = rig
    engine.seed(["a", "b", "c"])
    assert engine.surrogate.fitted
    engine.iterate(0)
    # Knowledge base now holds seed + top-k truths.
    assert len(store.evaluated()) == 5


def test_run_total_budget_is_seed_plus_generations_times_k(rig):
    store, engine, executed = rig
    engine.run(generations=3, seed_texts=["baseline"])
    # 1 seed + 3 generations * top_k(2) = 7 benchmarks, no more.
    assert len(executed) == 7
    assert len(store.evaluated()) == 7


def test_engine_serializes_execution_with_cooldown(tmp_path):
    store = PlanStore(tmp_path / "plans")
    svc = EmbeddingService(mock=True, dim=4)
    surrogate = BayesianSurrogate(minimize=False)
    interceptor = ExecutionInterceptor(kappa_child=0.0, top_k=3)
    stamps: list[float] = []

    def generate(parents, n):
        return [f"child {i}" for i in range(n)]

    def execute(plan):
        stamps.append(time.monotonic())
        return ExecutionResult(
            commit_hash=f"c{len(stamps)}", score=float(len(plan.text)), status="improved",
            feedback="",
        )

    engine = DualTrackBayesianEngine(
        store, svc, surrogate, interceptor, generate, execute,
        n_children=6, num_parents=1, eval_cooldown=0.1,
    )

    engine.seed(["single seed"])
    stamps.clear()  # measure only the iteration's own serial benchmark chain

    engine.iterate(0)  # top_k=3, executed strictly serially with cooldown

    assert len(stamps) == 3
    gaps = [stamps[i] - stamps[i - 1] for i in range(1, len(stamps))]
    assert all(gap >= 0.08 for gap in gaps), gaps


def test_surrogate_projection_reduces_dimension():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 1024))
    y = 3 * X[:, 0] + X[:, 1]
    s = BayesianSurrogate(minimize=False, proj_dim=64)
    s.fit(X, y)
    assert s._dim == 64
    mu, sigma = s.predict_with_uncertainty(X[:5])
    assert mu.shape == (5,) and sigma.shape == (5,)


def test_engine_cold_start_selects_uniformly_below_threshold(tmp_path):
    store = PlanStore(tmp_path / "plans")
    svc = EmbeddingService(mock=True, dim=4)
    surrogate = BayesianSurrogate(minimize=False)
    interceptor = ExecutionInterceptor(kappa_child=0.0, top_k=2)
    executed: list[Plan] = []

    def generate(parents, n):
        return [f"child {i}" for i in range(n)]

    def execute(plan):
        executed.append(plan)
        return ExecutionResult(commit_hash=f"c{len(executed)}", score=float(len(plan.text)), status="improved", feedback="")

    # Threshold absurdly high: even though the seed fits the surrogate, no
    # iteration ever trusts it — children are picked uniformly at random.
    engine = DualTrackBayesianEngine(
        store, svc, surrogate, interceptor, generate, execute,
        n_children=6, num_parents=1, min_samples_for_surrogate=10**6,
    )
    engine.seed(["baseline"])
    engine.iterate(0)
    assert len(executed) == 3  # 1 seed + 2 uniformly chosen children
    assert engine.surrogate.fitted is True  # fit happened, but below threshold it is ignored