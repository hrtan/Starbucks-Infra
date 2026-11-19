"""The tier-3 criteria for h3_video, and the floor semantics they rest on."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
H3 = ROOT / "examples" / "h3_video"
sys.path.insert(0, str(H3 / "grader" / "src"))

from h3_video_grader import quality as Q            # noqa: E402
from h3_video_grader.workload import Scenario       # noqa: E402

H3_TASK = H3 / "task.yaml"


def _task():
    return yaml.safe_load(H3_TASK.read_text())


def _video(seed=0, frames=6, h=48, w=64):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(1, h, w, 3), dtype=np.uint8)
    # A drifting clip rather than noise: a real metric should see structure.
    return np.concatenate([np.roll(base, i, axis=2) for i in range(frames)], axis=0)


def _blur(video, k=5):
    f = video.astype(np.float32)
    pad = np.pad(f, ((0, 0), (k // 2, k // 2), (k // 2, k // 2), (0, 0)), mode="edge")
    out = np.zeros_like(f)
    for dy in range(k):
        for dx in range(k):
            out += pad[:, dy:dy + f.shape[1], dx:dx + f.shape[2], :]
    return (out / (k * k)).astype(np.uint8)


def _audio(seed=0, n=8000):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n, dtype=np.float32)
    tone = np.sin(2 * np.pi * 220 * t) + 0.3 * rng.standard_normal(n).astype(np.float32)
    return np.stack([tone, tone * 0.8])[None, ...]


# --- the registry and the declaration must agree -----------------------------


def test_every_declared_distance_resolves_in_the_grader_registry():
    """A name the task can write and the grader cannot find is a run that dies
    at grade time, after the implement agent has already spent its hour."""
    declared = {d["name"] for d in
                _task()["spec"]["equivalence_contract"]["distance"]}
    assert declared <= set(Q.METRICS), sorted(declared - set(Q.METRICS))


def test_the_contract_still_gates_something():
    """tiers.py refuses a tier-3 contract with no gated distance, but it cannot
    tell that every gated one happens to be a `report` metric here."""
    gated = [d["name"] for d in _task()["spec"]["equivalence_contract"]["distance"]
             if d.get("budget") is not None]
    assert gated, "tier 3 with nothing gated"
    assert any(Q.METRICS[n]["kind"] != "report" for n in gated)


def test_the_reported_metrics_are_the_ones_the_old_contract_gated():
    """Continuity: every candidate graded before this change carries
    video_rmse and audio_rel_rmse, and executor.declared_change_not_observed
    reads them out of `exactness.metrics`."""
    for name in ("video_rmse", "audio_rel_rmse"):
        assert Q.METRICS[name]["kind"] == "report"


# --- the measurements behave --------------------------------------------------


def test_self_distance_is_zero_for_every_distance_metric():
    v, a = _video(1), _audio(1)
    assert Q.lpips_vs_gold(v, v) == pytest.approx(0.0, abs=1e-6)
    assert Q.mel_vs_gold(a, a) == pytest.approx(0.0, abs=1e-6)
    assert Q.video_rmse(v, v) == 0.0
    assert Q.audio_rel_rmse(a, a) == 0.0


def test_a_more_damaged_copy_is_further_away():
    v = _video(2)
    rng = np.random.default_rng(0)
    mild = np.clip(v.astype(np.int16) + rng.integers(-8, 9, v.shape), 0, 255).astype(np.uint8)
    harsh = np.clip(v.astype(np.int16) + rng.integers(-60, 61, v.shape), 0, 255).astype(np.uint8)
    assert Q.lpips_vs_gold(mild, v) < Q.lpips_vs_gold(harsh, v)


def test_the_detail_floor_falls_when_the_picture_is_blurred():
    """Why `hf_energy_floor` exists at all.

    Blur moves an image toward the mean of every trajectory, so it can REDUCE
    a distance to gold while looking worse -- the one direction a
    distance-only gate rewards for free. The floor is one-sided and catches
    exactly that: the blurred copy must score lower here even if it scored
    better on the distance.
    """
    v = _video(3)
    assert Q.hf_energy(_blur(v)) < Q.hf_energy(v) * 0.9


def test_a_changed_frame_count_is_refused_rather_than_crashing():
    """A candidate that returns a different number of frames has changed the
    deliverable, which is not a quality question; it must fail the gate, not
    the grade."""
    v = _video(4, frames=6)
    short = _video(4, frames=4)
    assert Q.lpips_vs_gold(short, v) == float("inf")
    assert Q.video_rmse(short, v) == float("inf")


# --- floor semantics ----------------------------------------------------------


def test_floor_and_gold_keys_differ_only_in_the_step_count():
    s = Scenario(name="x", width=448, height=256, duration=4.0, steps=50, floor_steps=16)
    assert "|s50|" in s.gold_key(50)
    assert "|s16|" in s.floor_key(50)
    assert s.gold_key(50).replace("|s50|", "|sX|") == s.floor_key(50).replace("|s16|", "|sX|")


def test_a_scenario_with_no_declared_floor_is_gated_hardest_not_left_open():
    """A forgotten budget must fail closed. With no floor the threshold
    collapses onto gold's distance to itself, which is zero."""
    s = Scenario(name="x", width=448, height=256, duration=4.0, steps=50)
    assert s.floor_key(50) == s.gold_key(50)


def test_the_floor_never_demands_better_than_the_request():
    for key in ("shapes", "offspec_shapes"):
        for d in _task()["grader"]["args"].get(key, []):
            s = Scenario.from_dict(d)
            assert s.floor_steps is not None, f"{s.name} declares no budget"
            assert s.floor_steps <= s.steps, f"{s.name}: floor above its own step count"


def test_the_budget_is_the_ceiling_it_claims_to_be():
    """`floor_steps` is not advisory: with the measured step-independent cost
    of ~1.41 step-equivalents it fixes the fastest a passing candidate can be,
    and the task file's comment quotes those numbers. If someone retunes a
    floor, the admitted speedup moves with it and the claim must move too.
    """
    fix = 1.41
    want = {"v448_4s_50step": 2.95, "v672_4s_50step": 2.95, "v832_4s_32step": 2.69,
            "v448_8s_20step": 2.55, "p256_4s_8step": 1.47, "v448_4s_6step": 1.16}
    for d in _task()["grader"]["args"]["shapes"]:
        s = Scenario.from_dict(d)
        ceiling = (fix + s.steps) / (fix + s.floor_steps)
        assert ceiling == pytest.approx(want[s.name], abs=0.01), s.name


# --- the gate, end to end -----------------------------------------------------


def _dump(d, v, a):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "[0]_images[0].npy", v)
    np.save(d / "[0]__multimodal_output_audio.npy", a)


@pytest.fixture
def gate(tmp_path):
    """A one-scenario grader wired to synthetic gold and floor references."""
    from h3_video_grader.grader import Grader

    s = Scenario(name="v448_4s_50step", width=448, height=256,
                 duration=4.0, steps=50, floor_steps=16)
    ref, logs = tmp_path / "refs", tmp_path / "logs"
    logs.mkdir(parents=True)

    g_v, g_a = _video(0), _audio(0)
    rng = np.random.default_rng(7)
    f_v = np.clip(g_v.astype(np.int16) + rng.integers(-25, 26, g_v.shape),
                  0, 255).astype(np.uint8)
    f_a = g_a + 0.05 * rng.standard_normal(g_a.shape).astype(np.float32)
    _dump(ref / f"{s.gold_key(50)}__0", g_v, g_a)
    _dump(ref / f"{s.floor_key(50)}__0", f_v, f_a)
    (ref / "floors.json").write_text(json.dumps({"entries": {"v448_4s_50step|0": {
        "lpips_vs_gold": Q.lpips_vs_gold(f_v, g_v),
        "hf_energy_floor": Q.hf_energy(f_v),
        "mel_vs_gold": Q.mel_vs_gold(f_a, g_a),
        "video_rmse": Q.video_rmse(f_v, g_v),
        "audio_rel_rmse": Q.audio_rel_rmse(f_a, g_a)}}}))

    gr = Grader.__new__(Grader)
    gr.private_dir = str(tmp_path)
    gr.args = {"ref_tensors_dir": str(ref), "gold_steps": 50, "quality_distances": [
        {"name": "lpips_vs_gold", "budget": 0.10},
        {"name": "hf_energy_floor", "budget": 0.10},
        {"name": "mel_vs_gold", "budget": 0.10},
        {"name": "video_rmse", "budget": None},
        {"name": "audio_rel_rmse", "budget": None}]}

    def check(cand_v, cand_a, name="c"):
        cd = tmp_path / f"cand_{name}"
        _dump(cd, cand_v, cand_a)
        return gr._check_quality({(s.key(), 0): str(cd)}, {s.key(): s}, logs)

    return check, (g_v, g_a), (f_v, f_a)


def test_stock_at_floor_steps_sits_exactly_on_the_gate(gate):
    """The calibration self-check: the reference that DEFINES the threshold
    must pass it. If this ever fails the floor is not what it claims to be."""
    check, (g_v, g_a), (f_v, f_a) = gate
    assert check(g_v, g_a, "gold")["passed"], "gold must clear its own gate"
    assert check(f_v, f_a, "floor")["passed"], "the floor must clear the floor"


def test_a_candidate_well_below_the_floor_is_refused(gate):
    check, (g_v, g_a), _ = gate
    rng = np.random.default_rng(11)
    worse = np.clip(g_v.astype(np.int16) + rng.integers(-70, 71, g_v.shape),
                    0, 255).astype(np.uint8)
    v = check(worse, g_a, "worse")
    assert not v["passed"]
    assert "further from gold" in v["reason"]


def test_the_metrics_dict_stays_flat_and_named(gate):
    """speccomp.executor.declared_change_not_observed walks this dict and goes
    silent if it stops being {name: float}."""
    check, (g_v, g_a), _ = gate
    m = check(g_v, g_a, "gold")["metrics"]
    assert set(m) == set(Q.METRICS)
    assert all(isinstance(x, float) for x in m.values())


def test_audio_is_gated_on_loudness_not_on_distance_to_gold():
    """The stock baseline failed its own gate when `mel_vs_gold` was gated.

    Distance-to-gold is not monotone in step count for audio: on
    v832_4s_32step the 32-step render sat 0.496 from the 50-step gold while
    the 11-step render sat 0.255. Each step count writes a different but
    equally valid soundtrack, so which one resembles gold is luck, and a
    quantity that does not move with the resource being spent cannot be a
    budget. Loudness does move -- every frozen low-step render measured
    14-57% quieter than its 50-step counterpart, never louder -- so the gate
    is a loudness floor and mel is reported.
    """
    assert Q.METRICS["mel_vs_gold"]["kind"] == "report"
    assert Q.METRICS["audio_energy_floor"]["kind"] == "floor"
    gated = {d["name"] for d in _task()["spec"]["equivalence_contract"]["distance"]
             if d.get("budget") is not None}
    assert "mel_vs_gold" not in gated
    assert "audio_energy_floor" in gated


def test_silence_is_caught_by_the_loudness_floor():
    a = _audio(5)
    assert Q.audio_energy(np.zeros_like(a)) < Q.audio_energy(a) * 0.9
