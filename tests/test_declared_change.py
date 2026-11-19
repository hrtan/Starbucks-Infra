"""A plan that promised to move the numbers, measured at distance zero.

Found live on h3_video gen 0: the plan was "quantise the 50 DiT blocks to
block-scaled FP8", the candidate landed 517 lines of FP8 that shadowed three
real modules, and the grader measured ``video_rmse=0.0, audio_rel_rmse=0.0``.
Quantisation cannot leave a video bit-identical, so the path never ran -- the
new file defaulted its block range to "none" and only an environment variable
the grader does not set would have switched it on. The recorded 1.0104x was
the stock engine.

Four gates saw it and none objected: correctness (identical output is inside
any budget), the no-op gate (the overlay really was on the import path), the
audit (below its 1.05x threshold) and the watchdog (off-spec was fine). Each
asks a different question and none of them asks "did the thing you described
actually happen".
"""

from __future__ import annotations

from pathlib import Path

from simpleevolve.config import load_config
from speccomp import driver
from speccomp.executor import declared_change_not_observed
from speccomp.spec import SpecializationSpec

ROOT = Path(__file__).resolve().parents[1]


def _tier3_contract():
    config, _ = load_config(ROOT / "examples" / "h3_video" / "task.yaml")
    driver.mirror_contract(config)
    return SpecializationSpec.from_config(config).contract


def _plan(*actions):
    class _P:
        hypothesis = {"operations": [{"action": a} for a in actions]}
    return _P()


def _result(metrics):
    class _R:
        metadata = ({"correctness": {"exactness": {"metrics": metrics}}}
                    if metrics is not None else {})
    return _R()


def test_it_fires_on_a_numeric_plan_measured_at_exactly_zero():
    v = declared_change_not_observed(
        _tier3_contract(), _plan("quantize", "retarget"),
        _result({"video_rmse": 0.0, "audio_rel_rmse": 0.0}))
    assert v and v["kind"] == "declared_change_not_observed"
    assert v["actions"] == ["quantize"]          # it names what it matched
    assert "did not run" in v["reason"]


def test_it_stays_quiet_when_the_plan_never_claimed_to_move_the_numbers():
    """Reordering and fusing are SUPPOSED to leave the output identical.

    This is the false positive that would matter: flagging them would turn a
    correct, contract-keeping candidate into a suspect one.
    """
    for actions in (("reorder", "fuse"), ("cache",), ("overlap", "guard"), ()):
        assert declared_change_not_observed(
            _tier3_contract(), _plan(*actions),
            _result({"video_rmse": 0.0, "audio_rel_rmse": 0.0})) is None


def test_it_stays_quiet_when_the_path_demonstrably_ran():
    assert declared_change_not_observed(
        _tier3_contract(), _plan("quantize"),
        _result({"video_rmse": 2.3, "audio_rel_rmse": 0.01})) is None
    # one non-zero distance is enough: something moved
    assert declared_change_not_observed(
        _tier3_contract(), _plan("quantize"),
        _result({"video_rmse": 0.0, "audio_rel_rmse": 1e-6})) is None


def test_an_unmeasured_distance_is_not_a_zero_distance():
    """The failure this whole repository keeps re-learning, once more."""
    for metrics in (None, {}, {"video_rmse": "n/a"}):
        assert declared_change_not_observed(
            _tier3_contract(), _plan("quantize"), _result(metrics)) is None


def test_a_tier_with_no_declared_distance_is_out_of_scope():
    """Tiers 1 and 2 declare no distance, so there is no zero to read."""
    config, _ = load_config(ROOT / "examples" / "qwen_decode" / "task.yaml")
    contract = SpecializationSpec.from_config(config).contract
    assert not contract.distances
    assert declared_change_not_observed(
        contract, _plan("quantize"), _result({"video_rmse": 0.0})) is None
