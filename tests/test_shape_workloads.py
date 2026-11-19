"""A scored workload that is not a token decode must not be invisible.

Every bug covered here had one shape. The diffusion tasks declare what the
grader measures under ``shapes`` / ``offspec_shapes``, in a resolution /
duration / steps vocabulary. ``SpecializationSpec`` read only ``scenarios`` /
``offspec``, whose fields are ``batch`` / ``prompt_len`` / ``max_new_tokens``.
A mismatch there produced an EMPTY list rather than an error, and empty
propagated quietly:

* the contract block told the agent "the grader checks off-spec requests:
  (none declared)" while the grader measured three of them and the watchdog
  priced the result on them;
* the roofline block said the machine's bandwidth "was not measured" on a run
  that had probed it and printed 6694.9 GB/s two lines earlier;
* ``derive_workload_facts`` returned nothing, while the task file tells the
  agent in prose that its facts come from what the grader will actually run.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from simpleevolve.config import load_config
from speccomp import driver
from speccomp.roofline import build_report, scenario_floor
from speccomp.spec import ModelFacts, ScenarioFacts, SpecializationSpec
from speccomp.target import TargetProfile

ROOT = Path(__file__).resolve().parents[1]
H3_TASK = ROOT / "examples" / "h3_video" / "task.yaml"
QWEN_TASK = ROOT / "examples" / "qwen_decode" / "task.yaml"


def _h3_spec() -> SpecializationSpec:
    config, _ = load_config(H3_TASK)
    return SpecializationSpec.from_config(config)


def _probed() -> TargetProfile:
    return TargetProfile(device="gb200", kind="cuda", gemv_gbps=5000.0, fp32_tflops=60.0)


def _llm_spec(model: ModelFacts) -> SpecializationSpec:
    return SpecializationSpec(model=model, scenarios=[ScenarioFacts("b1", 1, (8, 8), 4)],
                              offspec=[], static_facts={})


# --- the declaration is read, whichever vocabulary it uses --------------------


def test_diffusion_shapes_are_read_as_scenarios():
    spec = _h3_spec()
    assert [s.name for s in spec.scenarios] == [
        "v448_4s_50step", "v672_4s_50step", "v832_4s_32step",
        "v448_8s_20step", "p256_4s_8step", "v448_4s_6step"]
    assert {s.name for s in spec.offspec} == {"off_square", "off_long", "off_steps"}
    assert all(s.kind == "shape" for s in spec.scenarios)


def test_the_scored_set_is_a_step_ladder_and_every_rung_declares_its_budget():
    """The step count is a resource the candidate may spend, not a condition.

    Two published techniques carry almost all of the speedup on a diffusion
    engine, and both are inert on a short schedule: adaptive step caching
    converges to a content-determined effective step count (~14 at the
    reference threshold) regardless of what is asked for, and block-sparse
    attention holds its first 10 steps dense. A scored set that was five
    parts 6-to-8 steps bought nothing from either. The ladder exists so the
    search can reach them, and `floor_steps` is what makes spending the step
    axis legible rather than a way to cheat: it names the quality the output
    must still clear, and (fix + steps) / (fix + floor_steps) is exactly the
    speedup that budget admits.
    """
    spec = _h3_spec()
    steps = [s.shape["steps"] for s in spec.scenarios]
    assert sorted(set(steps)) == [6, 8, 20, 32, 50], "the ladder must span the step axis"
    for s in list(spec.scenarios) + list(spec.offspec):
        floor = s.shape.get("floor_steps")
        assert floor is not None, f"{s.name} declares no quality budget"
        assert floor <= s.shape["steps"], (
            f"{s.name} floor {floor} above its own step count: a budget cannot "
            "demand better than the request")


def test_the_contract_block_no_longer_says_there_are_no_offspec_requests():
    text = _h3_spec().render()
    assert "(none declared)" not in text
    for name in ("off_square", "off_long", "off_steps"):
        assert name in text


def test_a_shape_renders_in_its_own_vocabulary_not_in_tokens():
    s = ScenarioFacts("off_square", kind="shape",
                      shape={"width": 480, "height": 480, "steps": 4})
    assert s.render() == "off_square (width 480, height 480, steps 4)"
    assert "prompt" not in s.render()


def test_an_llm_workload_is_unchanged():
    config, _ = load_config(QWEN_TASK)
    config.spec.model_dir = ""
    config.grader.args = dict(config.grader.args, model_dir="")
    spec = SpecializationSpec.from_config(config)
    assert [s.name for s in spec.scenarios] == ["b1_chat", "b8_batch"]
    assert all(s.kind == "llm" for s in spec.scenarios)
    assert "batch 3, prompt 10-20" in ScenarioFacts("off_shape", 3, (10, 20), 4).render()


# --- no floor is better than a floor of zero ---------------------------------


def test_a_shape_gets_no_token_decode_floor():
    """The formula is prefill + max_new_tokens x step. A diffusion shape has
    neither term, so the honest answer is no floor -- not a floor of zero,
    which reads downstream as 'infinitely far from optimal'."""
    spec = _h3_spec()
    assert all(scenario_floor(spec, _probed(), s) is None for s in spec.scenarios)
    report = build_report(spec, _probed(), None)
    assert report.floors == {} and report.min_fraction() is None


def test_zero_model_facts_produce_no_floor_rather_than_a_floor_of_zero():
    spec = _llm_spec(ModelFacts())        # what a task with no model_dir gets
    assert scenario_floor(spec, _probed(), spec.scenarios[0]) is None


def test_the_no_floor_message_names_the_cause_that_actually_applied():
    full = ModelFacts(architecture="a", num_layers=2, hidden_size=8, intermediate_size=16,
                      num_heads=2, num_kv_heads=1, head_dim=4, vocab_size=32,
                      total_params=1000, embedding_params=100)
    assert "token-decode model" in build_report(_h3_spec(), _probed(), None).no_floor_reason
    assert "model_dir" in build_report(_llm_spec(ModelFacts()), _probed(), None).no_floor_reason
    unprobed = build_report(_llm_spec(full), TargetProfile(), None)
    assert "were not measured" in unprobed.no_floor_reason
    assert "no floor:" in unprobed.render()


# --- the facts an agent may assume come from what will be measured -----------


def test_workload_facts_are_derived_from_the_shapes_the_grader_will_run():
    config, _ = load_config(H3_TASK)
    facts = driver.derive_workload_facts(config)
    assert facts["resolutions"] == str(["256x448", "448x256", "672x384", "832x480"])
    assert facts["duration_s"] == str([4.0, 8.0])
    assert facts["steps"] == str([6, 8, 20, 32, 50])


def test_a_key_only_some_shapes_declare_is_not_derived():
    """One of the six scored shapes spells out aspect_ratio. The merge into
    static_facts is an overwrite ('the grader wins'), so deriving from that one
    shape would replace the correct declared pair with the single value that
    happened to be written down."""
    config, _ = load_config(H3_TASK)
    assert "aspect_ratio" not in driver.derive_workload_facts(config)
    assert config.spec.static_facts["aspect_ratio"] == ["16:9", "9:16"]


# --- one dict, one unit ------------------------------------------------------


def _h3_worker():
    path = ROOT / "examples/h3_video/grader/src/h3_video_grader/_worker.py"
    spec_ = importlib.util.spec_from_file_location("h3_worker_under_test", path)
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


def test_stage_durations_are_normalised_to_seconds():
    """vLLM-Omni encodes the unit in the key name (its printer picks
    '(ms)' if the key ends with _ms, else '(s)'), so the map it returns mixes
    both. It is published as `per_stage_s` and rendered by multiplying by
    1000: unconverted, a 2.9 s stage reached the agent as 2910356.3 ms, beside
    a genuinely-seconds entry that rendered correctly."""
    out = _h3_worker()._stage_seconds(
        {"stage_0_gen_ms": 2910.3563, "queue_wait": 0.1709, "junk": "x"})
    assert out["stage_0_gen"] == 2910.3563 / 1000.0
    assert out["queue_wait"] == 0.1709
    assert "junk" not in out and "stage_0_gen_ms" not in out
    # and the rendering those feed is now one scale
    from speccomp.context import component_breakdown
    text = component_breakdown({"per_stage_s": out})
    assert "stage_0_gen=2910.4ms" in text and "queue_wait=170.9ms" in text
