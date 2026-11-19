"""The dual-track loop.

One iteration is the whole algorithm from section 2 of the brief:

    outer track (mode 2)  ->  pick parents from *history* by acquisition
    inner track (mode 1)  ->  generate N children, embed, predict, keep Top-K
    execute               ->  only those Top-K ever pay for a real benchmark
    refresh               ->  fold the new truths into the surrogate

Two of the pieces — how children are generated and how a plan is turned into a
real measured score — are injected. That keeps this file pure arithmetic, unit-
testable with a fake generator and a fake executor, while the `adapters` module
wires the real Claude + SimpleEvolve machinery in.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .embedding import EmbeddingService
from .interceptor import ExecutionInterceptor
from .plans import Plan, PlanStore
from .surrogate import BayesianSurrogate
from simpleevolve.types import MEASURED_STATUSES

# A plan executed against a real codebase yields a commit and a benchmark score.
GenerateChildren = Callable[[list[Plan], int], list[str]]
ExecuteAndScore = Callable[[Plan], "ExecutionResult"]


@dataclass
class ExecutionResult:
    """Everything one real evaluation produced, or why it produced nothing.

    ``score`` is nullable on purpose: a crashed or timed-out candidate has no
    number, and no code path may invent one. ``status`` is the canonical enum so
    the engine and archive share one vocabulary with grading.
    """

    commit_hash: str = ""
    score: float | None = None
    status: str = ""  # one of the canonical statuses; '' means "not terminal yet"
    feedback: str = ""
    metadata: dict = field(default_factory=dict)
    runtime_state_ref: str = ""
    trace_ref: str = ""
    correctness_passed: bool = True
    # When True, ``has_complete_runtime_metadata`` requires trace + state refs.
    require_runtime_metadata: bool = False

    def has_complete_runtime_metadata(self) -> bool:
        """Whether the runtime observability an infra eval must carry is present.

        Legacy evals carry no trace, so the check is vacuous for them; infra
        evals must have emitted both a trace and a runtime state.
        """
        if not self.require_runtime_metadata:
            return True
        return bool(self.trace_ref and self.runtime_state_ref)


def is_comparable_measurement(result: ExecutionResult) -> bool:
    """The single predicate for "this result can be ranked end to end".

    Used by baseline validation, the engine loop, the archive and the final
    selection so no module can disagree about what a comparable result is. A
    near-miss cannot flood a ``minimize`` leaderboard: crash/timeout/incorrect
    results and missing runtime metadata are all excluded here.
    """
    return (
        result.status in MEASURED_STATUSES
        and result.score is not None
        and math.isfinite(result.score)
        and result.correctness_passed
        and result.has_complete_runtime_metadata()
    )


class DualTrackBayesianEngine:
    def __init__(
        self,
        store: PlanStore,
        embedding: EmbeddingService,
        surrogate: BayesianSurrogate,
        interceptor: ExecutionInterceptor,
        generate_children: GenerateChildren,
        execute_and_score: ExecuteAndScore,
        *,
        kappa_parent: float = 1.0,
        num_parents: int = 1,
        n_children: int = 8,
        selection: str = "roulette",
        temperature: float = 1.0,
        seed: int = 0,
        # Min evaluated plans before the surrogate is trusted. Below this the
        # inner track selects children uniformly at random and the outer track
        # scores parents by true score alone — a surrogate fitted on a handful
        # of points is worse than a coin flip.
        min_samples_for_surrogate: int = 24,
        # Seconds to idle between real benchmarks. Wall-clock scores are only
        # trustworthy if the machine is back at rest — no cache heat, no
        # frequency boost, no thermal throttle — so the tracks execute strictly
        # serially and pause this long between consecutive measurements.
        eval_cooldown: float = 0.0,
    ):
        self.store = store
        self.embedding = embedding
        self.surrogate = surrogate
        self.interceptor = interceptor
        self.generate_children = generate_children
        self.execute_and_score = execute_and_score
        self.kappa_parent = kappa_parent
        self.num_parents = num_parents
        self.n_children = n_children
        self.selection = selection
        self.temperature = temperature
        self.eval_cooldown = eval_cooldown
        self.min_samples_for_surrogate = min_samples_for_surrogate
        self._rng = random.Random(seed)

    # --- outer track ---------------------------------------------------------

    def _fit_on_population(self, population: list[Plan]) -> None:
        if not population:
            return
        self.surrogate.fit(
            [list(p.embedding) for p in population],
            [p.true_score for p in population],
        )

    def _select_parents(self, population: list[Plan], scores: list[float]) -> list[Plan]:
        k = min(self.num_parents, len(population))
        if k <= 0:
            return []
        if self.selection == "top":
            order = np.argsort(np.asarray(scores, dtype=float))[::-1]
            return [population[int(i)] for i in order[:k]]
        return self._roulette(population, scores, k)

    def _roulette(self, population: list[Plan], scores: list[float], k: int) -> list[Plan]:
        """Weighted sampling *without* replacement (Efraimidis–Spirakis).

        Roulette rather than argmax: a high-true-score plan is *likely* to be
        chosen, but an uncertain plan is not shut out — that is what the
        ``kappa_parent`` bonus is for, and argmax would throw it away.
        """
        s = np.asarray(scores, dtype=float)
        w = np.exp((s - s.max()) / max(self.temperature, 1e-6))
        total = w.sum()
        if total <= 0 or not np.isfinite(total):
            return [population[i] for i in np.argsort(s)[::-1][:k]]
        keys = [self._rng.random() ** (1.0 / (w[i] / total)) for i in range(len(w))]
        order = sorted(range(len(population)), key=lambda i: keys[i], reverse=True)
        return [population[i] for i in order[:k]]

    def _cooldown(self, needed: bool) -> None:
        """Idle before a measurement so it reads the machine at rest.

        ``needed`` is False for the first benchmark in a sequence — there is
        nothing before it to cool down from.
        """
        if needed and self.eval_cooldown > 0:
            time.sleep(self.eval_cooldown)

    # --- one iteration -------------------------------------------------------

    def iterate(self, generation: int) -> list[Plan]:
        population = self.store.evaluated()
        self._fit_on_population(population)

        # Outer track: choose parents from history by acquisition, not by rank.
        if population:
            # Below the sample threshold, don't let an under-fit surrogate
            # invent an exploration bonus: parents are scored by true score
            # alone (kappa=0).
            warm = self.surrogate.fitted and len(population) >= self.min_samples_for_surrogate
            parent_scores = self.surrogate.calculate_parent_scores(
                population, self.kappa_parent if warm else 0.0
            )
            parents = self._select_parents(population, parent_scores)
        else:
            parents = []

        # Inner track: generate N children, embed them, predict, keep Top-K.
        docs = self.generate_children(parents, self.n_children)
        embeddings = self.embedding.embed(docs)
        children = [
            Plan(
                text=doc,
                generation=generation,
                parent_ids=[p.id for p in parents],
                embedding=emb,
            )
            for doc, emb in zip(docs, embeddings, strict=True)
        ]

        warm = self.surrogate.fitted and len(population) >= self.min_samples_for_surrogate
        if warm and children:
            mu, sigma = self.surrogate.predict_with_uncertainty(
                np.asarray([c.embedding for c in children], dtype=float)
            )
            selected = self.interceptor.select(children, mu, sigma)
        else:
            # Cold start (no or too few histories): the surrogate would be pure
            # noise, so pick children uniformly at random — the honest
            # exploration baseline until there is enough truth to fit on.
            selected = self._rng.sample(
                children, min(self.interceptor.top_k, len(children))
            )

        # The interceptor's gate is here: only `selected` pay for execution.
        for i, plan in enumerate(selected):
            self._cooldown(i > 0)
            try:
                result = self.execute_and_score(plan)
            except Exception as exc:  # a dead plan is knowledge, not a crash
                result = ExecutionResult(
                    status="crashed", feedback=f"{type(exc).__name__}: {exc}"
                )
            plan.commit_hash = result.commit_hash
            # Only a comparable measurement carries a number. A crash/timeout has
            # no score, and no code path may turn that None into a 0.0.
            plan.true_score = result.score if is_comparable_measurement(result) else None
            plan.status = result.status or "crashed"
            plan.feedback = result.feedback
            plan.metadata = dict(result.metadata)
            self.store.save(plan)

        # Knowledge-base refresh: refit on everything with a truth now.
        self._fit_on_population(self.store.evaluated())
        return [p for p in children if p.evaluated]

    # --- whole run -----------------------------------------------------------

    def seed(self, seed_texts: list[str]) -> list[Plan]:
        """Execute initial plans directly to establish a measured baseline.

        There is nothing to select *from* yet, so the outer/inner tracks are
        skipped and these are benchmarked as-is — they become the first history.
        """
        plans = []
        for i, text in enumerate(seed_texts):
            self._cooldown(i > 0)
            plan = Plan(text=text, generation=-1, embedding=self.embedding.embed(text)[0])
            try:
                result = self.execute_and_score(plan)
            except Exception as exc:
                result = ExecutionResult(
                    status="crashed", feedback=f"{type(exc).__name__}: {exc}"
                )
            plan.commit_hash = result.commit_hash
            plan.true_score = result.score if is_comparable_measurement(result) else None
            plan.status = result.status or "crashed"
            plan.feedback = result.feedback
            plan.metadata = dict(result.metadata)
            self.store.save(plan)
            plans.append(plan)
        self._fit_on_population(self.store.evaluated())
        return plans

    def run(self, generations: int, seed_texts: list[str] | None = None) -> list[Plan]:
        if seed_texts:
            self.seed(seed_texts)
        for generation in range(generations):
            self.iterate(generation)
        return self.store.evaluated()