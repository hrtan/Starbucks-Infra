"""Prequential residual calibration and frozen-batch snapshots.

Two rules make the online calibration honest rather than a leaky re-fit:

- A prediction is only ever corrected by residuals whose result was revealed
  *strictly before* the batch's ``frozen_at`` — never by the batch's own later
  results, never by a global bias recomputed after the fact.
- Residuals are saved *prequentially*: ``r_i = |y_i - mu_i - b_i|`` where
  ``b_i`` is the median of the deltas seen *before* ``i``. Fewer than five prior
  samples means ``b_i = 0`` and the residual is flagged cold-start.

A ``FrozenBatch.snapshot`` is immutable once written: crash recovery must reload
it, not regenerate a prediction from newly revealed results.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
import tempfile
import os

# Below this many revealed samples we refuse to fit even a bias: the only thing
# available is pairwise ranking and a wide heuristic interval.
MIN_SAMPLES_FOR_BIAS = 5
# Above this many samples a run may start reporting prequential coverage; below
# it, correcting the center is all that is allowed.
MIN_SAMPLES_FOR_CALIBRATION = 15
# A rank correlation needs more evidence than a median shift before it may
# move anything: a bias is one number about location, while a correlation is a
# claim about whether the judge orders candidates at all, and five points can
# show a strong one by luck. Below this the judge keeps the weight it has
# always had; over the following MIN_SAMPLES_FOR_TRUST samples the measured
# value is phased in.
MIN_SAMPLES_FOR_TRUST = 10


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _ranks(xs: list[float]) -> list[float]:
    """Ranks with ties averaged, so repeated predictions do not fabricate an
    order the judge never expressed."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        shared = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = shared
        i = j + 1
    return out


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    """Rank correlation, or ``None`` when it is not defined.

    Undefined whenever either side is constant: a judge that predicted the
    same number for everything expressed no ordering, so there is no
    correlation to report. Saying 0.0 there would be a measurement claim the
    data does not support, and the caller distinguishes the two.
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    if dx <= 0 or dy <= 0:
        return None
    return num / math.sqrt(dx * dy)


@dataclass
class FrozenSnapshot:
    """An immutable prediction made before a batch's first execution."""

    frozen_at: str
    hypothesis_id: str
    central_estimate: float
    judgment: dict
    prompt_hash: str
    retrieved_case_ids: list[str]
    bias: float
    residual_band: list[float]

    def to_dict(self) -> dict:
        return {
            "frozen_at": self.frozen_at,
            "hypothesis_id": self.hypothesis_id,
            "central_estimate": self.central_estimate,
            "judgment": self.judgment,
            "prompt_hash": self.prompt_hash,
            "retrieved_case_ids": self.retrieved_case_ids,
            "bias": self.bias,
            "residual_band": self.residual_band,
        }

    @classmethod
    def from_dict(cls, d: dict) -> FrozenSnapshot:
        return cls(
            frozen_at=d["frozen_at"],
            hypothesis_id=d["hypothesis_id"],
            central_estimate=d["central_estimate"],
            judgment=d.get("judgment", {}),
            prompt_hash=d.get("prompt_hash", ""),
            retrieved_case_ids=d.get("retrieved_case_ids", []),
            bias=d.get("bias", 0.0),
            residual_band=d.get("residual_band", []),
        )


@dataclass
class FrozenBatch:
    frozen_at: str
    snapshots: list[FrozenSnapshot] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "frozen_at": self.frozen_at,
            "snapshots": [s.to_dict() for s in self.snapshots],
        }

    @classmethod
    def from_dict(cls, d: dict) -> FrozenBatch:
        return cls(
            frozen_at=d["frozen_at"],
            snapshots=[FrozenSnapshot.from_dict(s) for s in d.get("snapshots", [])],
        )


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_batch(path: Path, batch: FrozenBatch) -> Path:
    _atomic_write(path, json.dumps(batch.to_dict(), indent=2))
    return path


def load_batch(path: Path) -> FrozenBatch:
    return FrozenBatch.from_dict(json.loads(path.read_text(encoding="utf-8")))


class PrequentialCalibration:
    """Tracks revealed (result, prediction) pairs and answers bias/residuals.

    Records are appended in reveal order. Every query takes a ``frozen_at`` and
    only sees records whose ``result_timestamp < frozen_at``, so a query posed
    during a batch can never observe that batch's own later results.
    """

    def __init__(self):
        # (result_timestamp, y, mu, group) in reveal order. ``group`` labels
        # the kind of move the prediction was about, so the spread can be
        # asked for one kind rather than only for the run as a whole.
        self.records: list[tuple[str, float, float, str]] = []

    def record(self, result_timestamp: str, y: float, mu: float, group: str = "") -> None:
        self.records.append((result_timestamp, float(y), float(mu), str(group or "")))

    def _visible(self, frozen_at: str) -> list[tuple[str, float, float, str]]:
        return [r for r in self.records if r[0] < frozen_at]

    def visible_count(self, frozen_at: str) -> int:
        return len(self._visible(frozen_at))

    def bias(self, frozen_at: str) -> float:
        vis = self._visible(frozen_at)
        if len(vis) < MIN_SAMPLES_FOR_BIAS:
            return 0.0
        return _median([y - mu for _, y, mu, _g in vis])

    def residuals(self, frozen_at: str) -> list[float]:
        """Prequential residuals: each uses only the bias available before it."""
        vis = self._visible(frozen_at)
        out: list[float] = []
        for i, (_, y, mu, _g) in enumerate(vis):
            prior = [yj - muj for (_, yj, muj, _gj) in vis[:i]]
            b = _median(prior) if len(prior) >= MIN_SAMPLES_FOR_BIAS else 0.0
            out.append(abs(y - mu - b))
        return out

    def cold_start_flags(self, frozen_at: str) -> list[bool]:
        vis = self._visible(frozen_at)
        return [len(vis[:i]) < MIN_SAMPLES_FOR_BIAS for i in range(len(vis))]

    def correct_center(self, frozen_at: str, mu: float) -> float:
        return float(mu) + self.bias(frozen_at)

    def empirical_band(self, frozen_at: str, mu: float) -> tuple[float, float]:
        """A residual-quantile band around the bias-corrected center.

        Only meaningful above MIN_SAMPLES_FOR_BIAS; the caller decides what to
        do with the empty-band case (before that, only a wide heuristic interval
        and pairwise ranking are used).
        """
        center = self.correct_center(frozen_at, mu)
        r = sorted(self.residuals(frozen_at))
        if len(r) < MIN_SAMPLES_FOR_BIAS:
            return (center, center)
        q25 = r[len(r) // 4]
        q75 = r[(3 * len(r)) // 4]
        return (center - q75, center + q75)

    # --- is the judge any good? ---------------------------------------------
    #
    # Everything above corrects WHERE the judge's estimate sits. None of it
    # asks whether the estimate orders candidates at all, which is the only
    # thing the estimate is used for: the judge's whole job is to pick five
    # of twenty for a real benchmark. A judge with a perfectly corrected
    # centre and no ordering skill is an expensive random choice, and until
    # now nothing in the system could tell that apart from a good one.

    def rank_correlation(self, frozen_at: str) -> float | None:
        """Spearman between predicted and measured, over revealed results.

        ``None`` when it cannot be computed -- too few points, or every
        prediction identical (a judge that says the same thing about
        everything has expressed no ordering, and no correlation exists to
        report). ``None`` means "not measured", never "measured as zero":
        the difference decides whether the weight below moves at all.

        Deliberately rank-based rather than error-based. An error score can
        be improved by predicting timidly -- shrink every estimate toward the
        mean and the residuals fall -- which would train the judge to hedge
        instead of to discriminate. A rank correlation is unchanged by any
        monotone shrinkage, so hedging buys nothing.
        """
        vis = self._visible(frozen_at)
        if len(vis) < MIN_SAMPLES_FOR_BIAS:
            return None
        return _spearman([mu for _, _y, mu, _g in vis], [y for _, y, _mu, _g in vis])

    def trust(self, frozen_at: str) -> float:
        """How much of the judge's estimate to believe, in [0, 1].

        1.0 until there is enough evidence to say otherwise, then phased
        toward the measured rank correlation over the next
        MIN_SAMPLES_FOR_TRUST samples. Two consequences worth stating:

        - A cold run behaves exactly as it did before this existed, so
          adopting the weighting cannot silently rewrite an early generation.
        - A judge that starts poorly and improves earns its weight back; the
          weight is a running measurement, not a verdict recorded once.

        Negative correlation clamps to 0 rather than going negative: the
        evidence that a judge is reliably BACKWARDS would have to be much
        stronger than this before inverting its advice, and inverting on a
        noisy negative is how a search starts chasing its own tail.
        """
        rho = self.rank_correlation(frozen_at)
        if rho is None:
            return 1.0
        n = self.visible_count(frozen_at)
        if n < MIN_SAMPLES_FOR_TRUST:
            return 1.0
        # Ramp 0 -> 1 across the samples after the threshold.
        w = min(1.0, (n - MIN_SAMPLES_FOR_TRUST) / float(MIN_SAMPLES_FOR_TRUST))
        return (1.0 - w) * 1.0 + w * max(0.0, rho)

    def spread(self, frozen_at: str, group: str | None = None) -> float | None:
        """Typical absolute residual, overall or for one kind of move.

        ``None`` when that group has too little history to say anything --
        which is itself the interesting state, and the caller treats it as
        "unknown", not as "fine".
        """
        vis = self._visible(frozen_at)
        if group is not None:
            vis = [r for r in vis if r[3] == group]
        if len(vis) < MIN_SAMPLES_FOR_BIAS:
            return None
        centre = _median([y - mu for _, y, mu, _g in vis])
        return _median([abs(y - mu - centre) for _, y, mu, _g in vis])

    def unreliability(self, frozen_at: str, group: str) -> float:
        """How much less predictable this kind of move is than the run's norm.

        0.0 when the group matches the overall spread or cannot be measured;
        positive when the judge has been unusually wrong about this kind.
        That is a reason to spend a benchmark on it -- not knowing is what
        makes a measurement worth buying -- so it enters the acquisition as
        exploration, alongside the retrieval-coverage term that answers a
        different question ("has anything like this been seen") rather than
        this one ("were we right when it had").
        """
        if not group:
            return 0.0
        overall = self.spread(frozen_at)
        mine = self.spread(frozen_at, group)
        if overall is None or mine is None:
            return 0.0                      # cannot say, which is not "fine"
        if overall <= 0:
            # The judge has been exact everywhere else, so any error at all
            # here is as exceptional as this can report. Returning 0 because
            # the ratio is undefined would read "normal" off a division by
            # zero, which is the opposite of what the numbers say.
            return 0.0 if mine <= 0 else 2.0
        return max(-1.0, min(2.0, mine / overall - 1.0))

    def status(self, frozen_at: str) -> str:
        n = self.visible_count(frozen_at)
        if n >= MIN_SAMPLES_FOR_CALIBRATION:
            # A run may *call* itself calibrated here; the ICL layer still only
            # flips to `prequentially_calibrated` after coverage targets are met
            # on independent data, so this stays conservative.
            return "prequentially_calibrated"
        return "uncalibrated"