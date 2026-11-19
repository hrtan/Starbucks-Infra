"""speccomp: spec facts, roofline + stopping, recipes, context, legality gate,
and the qwen_decode grader's pure helpers. No GPU, model or network needed."""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import pytest

from bayes.infra_types import (
    ExpectedTransition,
    FalsificationTest,
    InfraHypothesis,
    InfraOperation,
    RuntimeState,
    TransitionCase,
)
from bayes.interceptor import apply_infra_gates
from simpleevolve.config import load_config
from speccomp.context import CompilerContext
from speccomp.recipes import RecipeLibrary, operation_signature
from speccomp.roofline import build_report, scenario_floor, should_stop
from speccomp.spec import ModelFacts, ScenarioFacts, SpecializationSpec
from speccomp.target import TargetProfile

ROOT = Path(__file__).resolve().parents[1]
QWEN_TASK = ROOT / "examples" / "qwen_decode" / "task.yaml"


def _tiny_checkpoint(tmp_path: Path) -> Path:
    """A config.json + safetensors header describing a 2-layer toy model."""
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 2, "hidden_size": 8,
        "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
        "vocab_size": 32, "tie_word_embeddings": True,
    }))
    header = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [32, 8], "data_offsets": [0, 0]},
        "model.layers.0.mlp.up_proj.weight": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [0, 0]},
        "model.layers.1.mlp.up_proj.weight": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [0, 0]},
        "__metadata__": {"format": "pt"},
    }
    raw = json.dumps(header).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return d


def _spec(model: ModelFacts | None = None) -> SpecializationSpec:
    model = model or ModelFacts(
        architecture="Qwen2ForCausalLM", num_layers=24, hidden_size=896, intermediate_size=4864,
        num_heads=14, num_kv_heads=2, head_dim=64, vocab_size=151936, tie_word_embeddings=True,
        total_params=494_032_768, embedding_params=136_134_656,
    )
    return SpecializationSpec(
        model=model,
        scenarios=[ScenarioFacts("b1", 1, (100, 100), 128), ScenarioFacts("b8", 8, (64, 64), 64)],
        offspec=[ScenarioFacts("off", 3, (300, 500), 16)],
        static_facts={"model": "toy", "dtype": "float32", "batch_sizes": [1, 8], "sampling": "greedy"},
    )


def _target() -> TargetProfile:
    return TargetProfile(device="GPU-X", hbm_gbps=1000.0, fp32_tflops=50.0, launch_us=10.0, graph_launch_us=1.0)


def _hyp(summary="capture decode in a CUDA graph", pre=None, action="cuda_graph") -> InfraHypothesis:
    return InfraHypothesis(
        schema_version=2, summary=summary, target_bottleneck="model_forward",
        preconditions=pre or {},
        operations=[InfraOperation(layer="graph", component="model_forward", symbol=None, action=action, params={})],
        mechanism="replay the fixed-shape step", expected_transition=ExpectedTransition(relieved_bottlenecks=[], expected_new_bottlenecks=[]),
        invariants=["guard: shape check, else eager path"], risks=[],
        falsification_tests=[FalsificationTest(metric="speedup", condition="exact")],
    )


def _case(case_id, before, after, hyp=None) -> TransitionCase:
    return TransitionCase(
        case_id=case_id, decision_timestamp="t", result_timestamp="t", parent_commit="p",
        candidate_commit="c", workload_split="throughput",
        pre_state_summary={"objectives": {"speedup": before}}, hypothesis=hyp or _hyp(),
        code_diff_ref="", status="improved", outcome={"speedup": after} if after is not None else None,
    )


# --- spec ----------------------------------------------------------------------


def test_model_facts_from_checkpoint_headers(tmp_path):
    m = ModelFacts.from_checkpoint(_tiny_checkpoint(tmp_path))
    assert (m.num_layers, m.head_dim, m.num_kv_heads) == (2, 4, 1)
    assert m.total_params == 32 * 8 + 2 * 16 * 8
    assert m.embedding_params == 32 * 8
    # tied embeddings: the LM head re-reads the table once per step
    assert m.weights_read_per_step() == m.total_params - m.embedding_params + 32 * 8
    assert m.kv_bytes_per_token(4) == 2 * 2 * 1 * 4 * 4


def test_spec_from_qwen_task_config_is_single_sourced():
    config, _ = load_config(QWEN_TASK)
    config.spec.model_dir = ""  # do not need the checkpoint here
    config.grader.args = dict(config.grader.args, model_dir="")
    spec = SpecializationSpec.from_config(config)
    assert [s.name for s in spec.scenarios] == ["b1_chat", "b8_batch"]
    assert {s.name for s in spec.offspec} == {"off_shape", "off_eos", "off_long"}
    assert spec.equivalence == "token_exact" and spec.fallback_required
    assert spec.fingerprint()["batch_sizes"] == [1, 8]


def test_spec_rejects_unknown_equivalence_level():
    config, _ = load_config(QWEN_TASK)
    config.spec.equivalence = "close_enough"
    with pytest.raises(ValueError):
        SpecializationSpec.from_config(config)


def test_render_mentions_contract_and_guards():
    text = _spec().render()
    assert "token_exact" in text and "fall back" in text and "off (batch 3" in text


# --- roofline ----------------------------------------------------------------------


def test_decode_floor_is_weight_streaming_for_small_batches():
    spec, target = _spec(), _target()
    f = scenario_floor(spec, target, spec.scenarios[0])
    weights = spec.model.weights_read_per_step() * 4
    assert f.bound == "memory"
    assert f.decode_step_s == pytest.approx((weights + spec.model.kv_bytes_per_token(4) * 164) / 1e12, rel=1e-6)
    assert f.total_s == pytest.approx(f.prefill_s + 128 * f.decode_step_s)


def test_report_fraction_and_stop_at_roofline():
    spec, target = _spec(), _target()
    floors = {s.name: scenario_floor(spec, target, s).total_s for s in spec.scenarios}
    meta = {"scenarios": {n: {"cand_s": t / 0.9} for n, t in floors.items()}}
    report = build_report(spec, target, meta)
    assert report.min_fraction() == pytest.approx(0.9)
    assert should_stop(report, [1.0], roofline_fraction=0.8, plateau_generations=3, min_gain=0.01).stop
    assert not should_stop(report, [1.0], roofline_fraction=0.95, plateau_generations=3, min_gain=0.01).stop


def test_plateau_stop_needs_a_full_window():
    report = build_report(_spec(), _target(), None)
    kw = dict(roofline_fraction=0.8, plateau_generations=3, min_gain=0.01)
    assert not should_stop(report, [2.0, 2.0, 2.0], **kw).stop  # window not full yet
    assert should_stop(report, [2.0, 2.0, 2.005, 2.01], **kw).stop
    assert not should_stop(report, [2.0, 2.0, 2.0, 2.5], **kw).stop


# --- recipes -------------------------------------------------------------------------


def test_recipe_ingest_keeps_only_real_parent_relative_gains(tmp_path):
    lib = RecipeLibrary(tmp_path / "lib.json")
    added = lib.ingest(
        [_case("a", 2.0, 4.0), _case("b", 2.0, 2.02, _hyp(action="tiny")), _case("c", 2.0, None, _hyp(action="x"))],
        target="toy @ GPU-X", run="r1", min_gain=0.03,
    )
    assert len(added) == 1 and len(lib.recipes) == 1
    (recipe,) = lib.recipes.values()
    assert recipe.best_ratio == pytest.approx(2.0)
    # re-ingesting the same case is a no-op; a new case with the same ops merges
    lib.ingest([_case("a", 2.0, 4.0)], target="toy @ GPU-X", run="r1")
    lib.ingest([_case("d", 4.0, 5.0, _hyp(summary="reworded"))], target="toy @ GPU-X", run="r1")
    assert len(lib.recipes) == 1 and len(recipe.observations) == 2
    lib.save()
    again = RecipeLibrary(tmp_path / "lib.json")
    assert again.recipes[recipe.recipe_id].best_ratio == pytest.approx(2.0)


def test_recipe_signature_ignores_wording_and_order():
    a = _hyp(summary="one wording", action="CUDA Graph")
    b = _hyp(summary="another", action="cuda-graph")
    assert operation_signature(a) == operation_signature(b)


def test_recipe_retrieval_splits_local_and_transferred_and_filters_by_facts(tmp_path):
    lib = RecipeLibrary(tmp_path / "lib.json")
    lib.ingest([_case("a", 1.0, 3.0)], target="other-model @ GPU-X", run="r0")
    lib.ingest([_case("b", 1.0, 2.0, _hyp(action="static_kv"))], target="toy @ GPU-X", run="r1")
    lib.ingest([_case("c", 1.0, 9.0, _hyp(action="bf16", pre={"dtype": "bfloat16"}))], target="x @ GPU-X", run="r0")
    local, transferred = lib.retrieve({"dtype": "float32"}, "toy @ GPU-X")
    assert [r.best_ratio for r in local] == [2.0]
    assert [r.best_ratio for r in transferred] == [3.0]  # the bf16 recipe is not applicable
    text = lib.render({"dtype": "float32"}, "toy @ GPU-X")
    assert "proven on this target" in text and "transferred from other targets" in text


# --- context + legality gate ---------------------------------------------------------------


def test_context_renders_all_blocks(tmp_path):
    ctx = CompilerContext(spec=_spec(), target=_target(), recipes=RecipeLibrary(tmp_path / "l.json"))
    meta = {"objectives": {"launches_per_token": 1000, "device_busy_frac": 0.1},
            "per_stage_s": {"attention": 0.1, "mlp": 0.05}, "scenarios": {"b1": {"cand_s": 2.0}}}
    text = ctx.render(meta)
    for block in ("COMPILATION TARGET", "STATIC FACTS AND CONTRACT", "ROOFLINE", "WHERE THE BEST",
                  "SPECIALISATION RECIPES"):
        assert block in text
    assert "10.00 ms/token" in text  # 1000 launches x 10 us
    assert "preconditions" in ctx.hypothesis_rules()
    assert "SPECIALISATION RECIPES" not in CompilerContext(_spec(), _target(), None).render(meta)


def test_the_caveats_do_not_depend_on_the_grader_reporting_kernels(tmp_path):
    """Both were appended to the kernel table alone, so a task whose grader
    reports no kernels -- h3_video, qwen_image -- never saw either, while the
    driver's own comment said the agents were shown the self-check's findings.
    They qualify every number in the block, not just that table."""
    ctx = CompilerContext(spec=_spec(), target=_target(),
                          recipes=RecipeLibrary(tmp_path / "l.json"))
    ctx.selfcheck_note = "the launch-cost term is extrapolated, not measured here"
    ctx.track_record = "attribution named the moving term in 7 of 20 interventions"
    # No `kernels` key: exactly the metadata both GPU tasks produce.
    text = ctx.render({"objectives": {"launches_per_token": 1000}})
    assert "LIMITS OF THE NUMBERS ABOVE" in text
    assert "extrapolated, not measured here" in text
    assert "7 of 20 interventions" in text


def test_the_block_names_whose_time_it_is_breaking_down(tmp_path):
    """On a stepped-back generation the parent is not the best candidate, and
    every plan in the brood lands on the parent."""
    ctx = CompilerContext(spec=_spec(), target=_target(),
                          recipes=RecipeLibrary(tmp_path / "l.json"))
    meta = {"objectives": {"launches_per_token": 1000}, "per_stage_s": {"attention": 0.1}}
    assert "WHERE THE BEST CANDIDATE SPENDS ITS TIME" in ctx.render(meta)
    assert "WHERE THE PARENT SPENDS ITS TIME" in ctx.render(meta, "THE PARENT")


class _CF:
    single_component_headroom = {"model_forward": 5.0}
    pair_synergy = {}


def _state(spec):
    return RuntimeState(state_id="s", commit_hash="c", model_fingerprint=spec.fingerprint(),
                        hardware_fingerprint=_target().fingerprint(), workload_fingerprint={},
                        objectives={}, bottlenecks=[], graph_ref="")


def test_applicability_gate_is_a_legality_check_against_static_facts():
    st = _state(_spec())
    ok = apply_infra_gates(st, _hyp(pre={"sampling": "Greedy", "batch_sizes": "[1,8]", "fast_path_batch": 1}), _CF())
    assert ok["applicability"] == "pass"
    bad = apply_infra_gates(st, _hyp(pre={"dtype": "bfloat16"}), _CF())
    assert bad["applicability"].startswith("fail") and "dtype" in bad["applicability"]


# --- grader helpers (pure functions, loaded by path; no GPU) ---------------------------------


def _grader_module():
    path = ROOT / "examples" / "qwen_decode" / "grader" / "src" / "qwen_decode_grader" / "grader.py"
    pkg_dir = path.parent
    import sys
    import types

    pkg = types.ModuleType("qwen_decode_grader")
    pkg.__path__ = [str(pkg_dir)]
    sys.modules.setdefault("qwen_decode_grader", pkg)
    spec = importlib.util.spec_from_file_location("qwen_decode_grader.grader", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grader_first_mismatch_and_precision_canary():
    g = _grader_module()
    assert g._first_mismatch([[1, 2, 3]], [[1, 2, 3]]) is None
    msg = g._first_mismatch([[1, 2, 9]], [[1, 2, 3]])
    assert "index 2" in msg
    assert "returned 1 sequences" in g._first_mismatch([[1]], [[1], [2]])
    assert g._lossy_flags(dict(g.LOSSLESS_FLAGS)) is None
    assert "allow_tf32" in g._lossy_flags({**g.LOSSLESS_FLAGS, "cuda_matmul_allow_tf32": True})


def test_gap_attribution_uses_scored_wall_not_profiled_wall():
    """A profiler inflates host time in proportion to how much host work there
    is, so the device/wall ratio measured *inside* the profiled run overstates
    host stall exactly where it matters. Attribution must take device time from
    the profile and the wall clock from the scored run."""
    from speccomp.roofline import attribute_gap

    spec, target = _spec(), _target()
    s = spec.scenarios[0]                       # b1, 128 new tokens
    scored = 0.128                              # 1.000 ms/step of scored wall
    meta = {
        "scenarios": {s.name: {"cand_s": scored, "max_new_tokens": s.max_new_tokens}},
        # The profiled run reported a wall of 2 ms/step -- twice the truth.
        "objectives": {"steady_busy_frac": 0.45, "steady_step_device_s": 0.0009},
        "profile_by_scenario": {s.name: {"device_s": 0.0009, "fixed_device_s": 0.0}},
    }
    (row,) = [r for r in attribute_gap(spec, target, meta) if r.name == s.name]
    assert row.device_s == pytest.approx(0.128 * 0.9)      # 0.9 ms/step x 128
    assert row.host_stall_s == pytest.approx(0.128 * 0.1)  # 10%, not 55%
    assert row.shares["host"] == pytest.approx(0.1, abs=1e-6)


def test_gap_attribution_never_reports_device_above_wall():
    """A noisy profile must not produce a negative host stall."""
    from speccomp.roofline import attribute_gap

    spec, target = _spec(), _target()
    s = spec.scenarios[0]
    meta = {
        "scenarios": {s.name: {"cand_s": 0.05, "max_new_tokens": s.max_new_tokens}},
        "objectives": {},
        "profile_by_scenario": {s.name: {"device_s": 0.01, "fixed_device_s": 0.0}},
    }
    (row,) = [r for r in attribute_gap(spec, target, meta) if r.name == s.name]
    assert row.device_s == pytest.approx(0.05)
    assert row.host_stall_s == pytest.approx(0.0)


def test_gap_attribution_refuses_to_borrow_another_scenarios_device_time():
    """Only the profiled scenario may use the single legacy device number."""
    from speccomp.roofline import attribute_gap, render_attribution

    spec, target = _spec(), _target()
    first, second = spec.scenarios[0], spec.scenarios[1]
    meta = {
        "scenarios": {first.name: {"cand_s": 0.128, "max_new_tokens": first.max_new_tokens},
                      second.name: {"cand_s": 0.155, "max_new_tokens": second.max_new_tokens}},
        "objectives": {"steady_step_device_s": 0.0009},
    }
    rows = {r.name: r for r in attribute_gap(spec, target, meta)}
    assert rows[first.name].attributed
    assert not rows[second.name].attributed
    assert "not attributed" in render_attribution(list(rows.values()))


# --- attribution must not lose its remainder -------------------------------------


def test_decomposition_reports_an_unattributed_remainder():
    """The failure mode this guards: parts that look complete while a quantity
    nobody measured sits silently inside one of them."""
    from speccomp.attribution import Decomposition

    d = Decomposition("step", total=1.0, total_regime="scored")
    d.add("a", 0.6, "scored")
    d.add("b", 0.1, "scored")
    assert d.residual == pytest.approx(0.3)
    assert d.coverage == pytest.approx(0.7)
    assert any("unaccounted" in w for w in d.check())
    assert "UNATTRIBUTED" in d.render()


def test_decomposition_is_quiet_when_it_actually_closes():
    from speccomp.attribution import Decomposition

    d = Decomposition("step", total=1.0, total_regime="scored")
    d.add("a", 0.99, "scored")
    assert d.check() == []
    assert "UNATTRIBUTED" not in d.render()


def test_decomposition_flags_mixed_measurement_regimes():
    """Subtracting a profiled number from a scored one is the move that
    produced the 56%-vs-10% host-stall error."""
    from speccomp.attribution import Decomposition

    d = Decomposition("step", total=1.0, total_regime="scored")
    d.add("device", 0.9, "profiled")
    d.add("host stall", 0.1, "scored")
    assert any("mix measurement regimes" in w for w in d.check())


def test_decomposition_flags_overlapping_terms():
    from speccomp.attribution import Decomposition

    d = Decomposition("step", total=1.0, total_regime="scored")
    d.add("a", 1.2, "scored")
    d.add("b", -0.2, "scored")
    assert any("not disjoint" in w for w in d.check())


def test_coverage_note_says_what_is_missing():
    from speccomp.attribution import coverage_note

    partial = coverage_note("the weight bytes a step must stream", 1432, 1976)
    assert "72%" in partial and "544" in partial and "NOT" in partial
    assert "NOT" not in coverage_note("x", 99, 100)


def test_kernel_byte_groups_reach_the_spec_from_the_task():
    """A declaration the task makes but the spec drops is worse than none: the
    self-check reported 'no mapping declared' while task.yaml plainly had one."""
    config, _ = load_config(QWEN_TASK)
    config.spec.model_dir = ""
    config.grader.args = dict(config.grader.args, model_dir="")
    config.spec.kernel_byte_groups = {"gemv2T": ["gate_up"]}
    spec = SpecializationSpec.from_config(config)
    assert spec.kernel_byte_groups == {"gemv2T": ["gate_up"]}
