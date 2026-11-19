"""Bayes — a dual-track Bayesian evolution engine layered on simpleevolve.

Track A (outer, "mode 2") selects parents from the evaluated population with an
acquisition function over the surrogate's uncertainty, so the lineage is not
pinned to the current global best. Track B (inner, "mode 1") generates many
children per parent, embeds them, and lets the surrogate UCB-rank them so only a
Top-K subset ever pays for a real benchmark.
"""

from .embedding import EmbeddingService
from .plans import Plan, PlanStore
from .surrogate import BayesianSurrogate

__all__ = ["BayesianSurrogate", "EmbeddingService", "Plan", "PlanStore"]