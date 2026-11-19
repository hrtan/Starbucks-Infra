"""Only strictly-past results may correct a prediction, and a frozen batch is
immutable: the same batch's own later results never move a candidate that has
already been frozen.
"""

from __future__ import annotations

import pytest

from bayes.calibration import (
    FrozenBatch,
    FrozenSnapshot,
    PrequentialCalibration,
    load_batch,
    save_batch,
)


def test_bias_uses_only_strictly_past_results():
    cal = PrequentialCalibration()
    cal.record("2026-09-29T00:01:00Z", y=2.0, mu=1.0)  # +1
    cal.record("2026-09-29T00:02:00Z", y=3.0, mu=1.0)  # +2
    cal.record("2026-09-29T00:03:00Z", y=4.0, mu=1.0)  # +3
    cal.record("2026-09-29T00:04:00Z", y=5.0, mu=1.0)  # +4
    cal.record("2026-09-29T00:05:00Z", y=6.0, mu=1.0)  # +5  -> 5 visible at 00:06

    # At 00:06 all five are visible: bias = median([1,2,3,4,5]) = 3.
    assert cal.bias("2026-09-29T00:06:00Z") == 3.0
    # A future result recorded after the cut must not move that same bias.
    cal.record("2026-09-29T00:10:00Z", y=100.0, mu=1.0)
    assert cal.bias("2026-09-29T00:06:00Z") == 3.0


def test_fewer_than_five_samples_uses_zero_bias():
    cal = PrequentialCalibration()
    cal.record("2026-09-29T00:01:00Z", y=2.0, mu=1.0)
    cal.record("2026-09-29T00:02:00Z", y=3.0, mu=1.0)
    assert cal.bias("2026-09-29T00:03:00Z") == 0.0
    # The center estimate is then uncorrected.
    assert cal.correct_center("2026-09-29T00:03:00Z", 1.5) == 1.5


def test_residuals_are_prequential():
    cal = PrequentialCalibration()
    # Each residual must use only the bias that *preceded* that record.
    cal.record("t1", y=2.0, mu=1.0)
    cal.record("t2", y=3.0, mu=1.0)
    cal.record("t3", y=4.0, mu=1.0)
    cal.record("t4", y=5.0, mu=1.0)
    cal.record("t5", y=6.0, mu=1.0)
    residuals = cal.residuals("t9")
    # All five early records had <5 priors, so all used b=0.
    assert residuals == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(cal.cold_start_flags("t9"))


def test_cold_start_flags_mark_early_residuals():
    cal = PrequentialCalibration()
    for i in range(8):
        cal.record(f"t{i}", y=1.0 + i, mu=1.0)
    flags = cal.cold_start_flags("t99")
    assert flags[:5] == [True] * 5  # first five have <5 priors
    assert any(not f for f in flags[5:])


def test_status_transitions_only_at_enough_samples():
    cal = PrequentialCalibration()
    for i in range(5):
        cal.record(f"t{i}", y=1.0, mu=1.0)
    assert cal.status("t9") == "uncalibrated"
    for i in range(5, 15):
        cal.record(f"t{i}", y=1.0, mu=1.0)
    assert cal.status("t99") == "prequentially_calibrated"


def test_frozen_batch_saves_and_reloads_identically(tmp_path):
    batch = FrozenBatch(
        frozen_at="2026-09-29T00:00:00Z",
        snapshots=[
            FrozenSnapshot(
                frozen_at="2026-09-29T00:00:00Z",
                hypothesis_id="h1",
                central_estimate=1.5,
                judgment={"expected_delta": {"speedup": 0.5}},
                prompt_hash="abc",
                retrieved_case_ids=["c1"],
                bias=0.1,
                residual_band=[0.2, 0.3],
            )
        ],
    )
    path = save_batch(tmp_path / "batch.json", batch)
    loaded = load_batch(path)
    assert loaded.frozen_at == batch.frozen_at
    assert loaded.snapshots[0].judgment == batch.snapshots[0].judgment
    assert loaded.snapshots[0].residual_band == [0.2, 0.3]


def test_reloading_does_not_regenerate_from_newer_results(tmp_path):
    # A frozen snapshot must be read back verbatim; recording a later result on a
    # *new* calibrator never changes the already-persisted prediction.
    batch = FrozenBatch(frozen_at="T0", snapshots=[
        FrozenSnapshot("T0", "h", 1.0, {"central": 1.0}, "p", ["c1"], 0.0, [])
    ])
    path = save_batch(tmp_path / "b.json", batch)
    cal = PrequentialCalibration()
    cal.record("T1", y=9.0, mu=1.0)  # revealed after the batch froze
    assert load_batch(path).snapshots[0].central_estimate == 1.0

# --- is the judge any good, rather than where does its estimate sit ---------
#
# The module above corrects the LOCATION of a prediction. None of it asks
# whether the prediction orders candidates, which is the only use the search
# makes of it. These pin that second question, including its refusals: a
# measurement that cannot be made must say so rather than return a number.


def test_rank_correlation_is_none_when_the_judge_said_one_thing():
    cal = PrequentialCalibration()
    for i in range(8):
        cal.record(f"t{i}", y=float(i), mu=0.5)      # identical predictions
    # Not 0.0: a judge that predicted the same number for everything expressed
    # no ordering at all, which is an absence of evidence. Reporting zero
    # correlation would be a claim the data cannot support, and `trust` below
    # relies on telling the two apart.
    assert cal.rank_correlation("t99") is None


def test_rank_correlation_reads_order_not_magnitude():
    cal = PrequentialCalibration()
    # Predictions are 100x too large but perfectly ordered.
    for i in range(8):
        cal.record(f"t{i}", y=float(i), mu=100.0 * i)
    assert cal.rank_correlation("t99") == pytest.approx(1.0)
    # Reversed: the judge is exactly backwards.
    back = PrequentialCalibration()
    for i in range(8):
        back.record(f"t{i}", y=float(i), mu=-float(i))
    assert back.rank_correlation("t99") == pytest.approx(-1.0)


def test_trust_starts_at_one_and_follows_the_measurement():
    cal = PrequentialCalibration()
    # Cold: the judge keeps exactly the weight it always had, so adopting this
    # cannot silently rewrite an early generation.
    assert cal.trust("t99") == 1.0
    for i in range(5):
        cal.record(f"t{i:02d}", y=float(i), mu=float(i))
    assert cal.trust("t99") == 1.0          # measurable, but under the threshold

    # A judge that orders perfectly keeps full weight however much evidence
    # accumulates.
    for i in range(5, 30):
        cal.record(f"t{i:02d}", y=float(i), mu=float(i))
    assert cal.trust("t99") == pytest.approx(1.0)

    # One that orders backwards is driven to zero, not negative: inverting a
    # noisy negative is how a search starts chasing its own tail.
    bad = PrequentialCalibration()
    for i in range(30):
        bad.record(f"t{i:02d}", y=float(i), mu=-float(i))
    assert bad.trust("t99") == 0.0


def test_trust_obeys_the_same_cutoff_as_everything_else():
    cal = PrequentialCalibration()
    for i in range(30):
        cal.record(f"t{i:02d}", y=float(i), mu=-float(i))
    # A query posed before any of it was revealed sees none of it.
    assert cal.trust("t00") == 1.0


def test_spread_can_be_asked_for_one_kind_of_move():
    cal = PrequentialCalibration()
    for i in range(6):
        cal.record(f"a{i}", y=1.0, mu=1.0, group="deepen")     # perfectly predicted
    for i in range(6):
        cal.record(f"b{i}", y=float(i), mu=0.0, group="broaden")  # wildly not
    assert cal.spread("t99", "deepen") == pytest.approx(0.0)
    assert cal.spread("t99", "broaden") > 0.0
    # Unknown or unlabelled groups are "cannot say", never "fine".
    assert cal.spread("t99", "repair") is None
    assert cal.unreliability("t99", "repair") == 0.0
    assert cal.unreliability("t99", "broaden") > 0.0
