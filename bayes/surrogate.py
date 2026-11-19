"""A Bayesian surrogate mapping Plan embeddings to predicted benchmark scores.

``RandomForestRegressor`` is used deliberately over a Gaussian process: it is
robust to the high, unstructured dimension of an embedding, it needs no kernel
tuning, and its per-tree predictions give a cheap, honest measure of predictive
uncertainty — ``sigma`` is the standard deviation across trees. That is the
signal the two tracks depend on.

All internal quantities are in "higher is better" space. ``minimize`` tasks have
their scores negated on the way in so the UCB direction (``mu + kappa * sigma``)
never flips sign.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np
from sklearn.ensemble import RandomForestRegressor


class CandidateJudge(Protocol):
    """The unified judging interface; both ``icl`` and ``legacy_rf`` satisfy it.

    ``judge`` turns a runtime state plus a set of structured hypotheses and the
    relevant history into one ``ICLJudgment`` per hypothesis. The legacy random
    forest becomes *one* implementation of this protocol, not the default.
    """

    def judge(
        self,
        state,
        hypotheses: list,
        cases: list,
    ) -> list:
        ...


class BayesianSurrogate:
    def __init__(
        self,
        minimize: bool = False,
        n_estimators: int = 100,
        sigma_floor: float = 1e-4,
        seed: int = 0,
        proj_dim: int | None = None,
    ):
        self.minimize = minimize
        self.sigma_floor = sigma_floor
        self.seed = seed
        self.proj_dim = proj_dim
        self._proj = None
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
        )
        self._fitted = False
        self._dim: int | None = None

    @property
    def fitted(self) -> bool:
        return self._fitted

    def orient(self, scores) -> np.ndarray:
        """Map raw task scores onto "higher is better"."""
        arr = np.asarray(scores, dtype=float)
        return -arr if self.minimize else arr

    def _project(self, X) -> np.ndarray:
        """Optionally map embeddings down to ``proj_dim`` before fitting.

        A fixed, seeded Gaussian projection (Johnson–Lindenstrauss): one matrix
        multiply, preserves pairwise distance structure in expectation, and
        turns a hopeless few-samples-in-1024-dims regime into one the forest
        can actually learn from.
        """
        if self.proj_dim is None or X.shape[1] <= self.proj_dim:
            return X
        if self._proj is None or self._proj.shape[0] != X.shape[1]:
            rng = np.random.default_rng(self.seed)
            self._proj = rng.normal(
                0.0, 1.0 / np.sqrt(self.proj_dim), size=(X.shape[1], self.proj_dim)
            )
        return X @ self._proj

    def fit(self, X, y) -> BayesianSurrogate:
        """Fit on an (n, dim) embedding matrix and raw task scores.

        ``y`` is in the task's own direction; it is oriented internally.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X = self._project(X)
        if X.shape[0] == 0:
            return self
        Y = self.orient(y).reshape(-1)
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"X/Y length mismatch: {X.shape[0]} vs {Y.shape[0]}")
        self._model.fit(X, Y)
        self._fitted = True
        self._dim = X.shape[1]
        return self

    def _tree_predictions(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X = self._project(X)
        return np.vstack([tree.predict(X) for tree in self._model.estimators_]).T

    def predict_with_uncertainty(self, X) -> tuple[np.ndarray, np.ndarray]:
        """``(mu, sigma)`` in "higher is better" space. Raises until fitted."""
        if not self._fitted:
            raise RuntimeError("surrogate has not been fitted")
        trees = self._tree_predictions(X)
        mu = trees.mean(axis=1)
        sigma = trees.std(axis=1)
        sigma = np.maximum(sigma, self.sigma_floor)
        return mu, sigma

    def predict(self, X) -> np.ndarray:
        mu, _ = self.predict_with_uncertainty(X)
        return mu

    def calculate_parent_scores(self, history_plans, kappa_parent: float) -> list[float]:
        """Acquisition score for each evaluated plan, for parent selection.

        ``Parent_Score = True_Score + kappa_parent * Sigma_parent``, where
        ``Sigma_parent`` is the surrogate's own uncertainty about that plan's
        region. Plans without an embedding or a score score ``-inf``: they are
        never offered as parents, because the surrogate cannot reason about them.
        """
        plans = [p for p in history_plans if p.embedding and p.evaluated]
        if not plans:
            return []
        if not self._fitted:
            # No model yet: fall back to exploration-by-distance from the best
            # is impossible, so give everyone a unit score and let the selector
            # break the tie. Cold start only.
            return [1.0] * len(plans)
        X = np.asarray([list(p.embedding) for p in plans], dtype=float)
        _, sigma = self.predict_with_uncertainty(X)
        scores = []
        for plan, s in zip(plans, sigma, strict=True):
            true = float(self.orient(plan.true_score))
            scores.append(true + kappa_parent * float(s))
        return scores

class LegacyRFJudge:
    """The pre-evolution random forest, kept as a shadow ``legacy_rf`` baseline.

    It is *not* the default path: a forest trained on a handful of hash-features
    cannot transfer across runtime states. It exists so papers can run the exact
    ablation "RandomForest surrogate" against the ICL judge. Its scalar output is
    surfaced as an uncalibrated ``pairwise_score`` — explicitly not a posterior,
    not a win probability.
    """

    FEATURE_DIM = 64

    def __init__(self, *, n_estimators: int = 100, seed: int = 0):
        self._model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed, n_jobs=-1
        )
        self._fitted = False

    def _features(self, hypothesis) -> np.ndarray:
        vec = np.zeros(self.FEATURE_DIM, dtype=float)
        for op in hypothesis.operations:
            token = f"{op.layer}:{op.component}:{op.action}".encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "big")
            idx = h % self.FEATURE_DIM
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def _label(self, case) -> float | None:
        if case.status == "improved":
            return 1.0
        if case.status == "baseline":
            return 0.0
        if case.status == "regressed":
            return -1.0
        return None

    @property
    def fitted(self) -> bool:
        return self._fitted

    def fit(self, cases) -> "LegacyRFJudge":
        X, y = [], []
        for c in cases:
            label = self._label(c)
            if label is None or c.hypothesis is None:
                continue
            X.append(self._features(c.hypothesis))
            y.append(label)
        if X:
            self._model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
            self._fitted = True
        return self

    def judge(self, state, hypotheses, cases) -> list:
        from .infra_types import ICLJudgment

        if not self._fitted:
            self.fit(cases)
        out = []
        for h in hypotheses:
            score = float(self._model.predict(self._features(h)[None, :])[0]) if self._fitted else None
            out.append(
                ICLJudgment(
                    expected_delta={},
                    elicited_intervals={},
                    migration_scores={},
                    regression_risk_score=0.0,
                    aleatoric_noise=0.0,
                    prompt_sensitivity=0.0,
                    novelty_penalty=0.0,
                    evidence_coverage=0.0,
                    pairwise_score=score,
                    order_consistency=1.0,
                    calibration_status="uncalibrated",
                    abstain=score is None,
                )
            )
        return out
