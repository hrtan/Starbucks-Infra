"""v1/v2 Plan round-trip and the infra object schemas.

These pin the persistence contract: old records keep their text-derived id, new
records honour a pinned ``stored_id``, and every infra object survives a JSON
round-trip with its tuple keys and nested structures intact (so a run can be
resumed from disk without regenerating anything).
"""

from __future__ import annotations

import json

from bayes.infra_types import (
    CounterfactualReport,
    ExpectedTransition,
    FalsificationTest,
    ICLJudgment,
    InfraHypothesis,
    InfraOperation,
    JudgeSample,
    MetricEstimate,
    RuntimeState,
    StateTransition,
    TransitionCase,
)
from bayes.plans import Plan, PlanStore, plan_id


def _roundtrip(obj):
    return type(obj).from_dict(json.loads(json.dumps(obj.to_dict())))


# --- Plan schema --------------------------------------------------------------


def test_plan_v1_reads_with_text_id_and_lazily_migrates():
    p = Plan.from_dict(
        {"text": "legacy free text", "generation": 1, "true_score": 2.5, "embedding": [0.1]}
    )
    assert p.id == plan_id("legacy free text")
    assert p.schema_version == 1
    # Lazy migration: the v1 scalar score is exposed as the canonical objective.
    assert p.objectives == {"score": 2.5}


def test_plan_text_construction_keeps_old_id():
    assert Plan(text="say something").id == plan_id("say something")


def test_plan_v2_roundtrip_preserves_stored_id():
    p = Plan(
        text="rendered prose",
        stored_id="prestate-deadbeef",
        hypothesis={"summary": "vectorize embed"},
        pre_state_ref="state-1",
        judgment_ref="judge-1",
        objectives={"score": 3.0, "ttft_ms": 12.0},
        status="improved",
        metadata={"correctness": {"passed": True}},
    )
    p2 = Plan.from_dict(json.loads(json.dumps(p.to_dict())))
    assert p2.id == "prestate-deadbeef"
    assert p2.objectives == {"score": 3.0, "ttft_ms": 12.0}
    assert p2.status == "improved"
    assert p2.metadata["correctness"]["passed"] is True


def test_plan_store_survives_both_versions(tmp_path):
    store = PlanStore(tmp_path / "plans")
    store.save(Plan(text="old plan", true_score=1.0, status="executed"))  # text id
    store.save(Plan(text="new plan", stored_id="uuid-ish", true_score=2.0, status="improved"))
    assert store.get(plan_id("old plan")).true_score == 1.0
    assert store.get("uuid-ish").true_score == 2.0
    assert len(store.all()) == 2


# --- RuntimeState / TransitionCase -------------------------------------------


def _hypothesis() -> InfraHypothesis:
    return InfraHypothesis(
        schema_version=2,
        summary="overlap attention with all-reduce",
        target_bottleneck="all_reduce",
        preconditions={"tp": 4},
        operations=[
            InfraOperation(layer="communication", component="all_reduce", symbol="all_reduce",
                           action="overlap", params={"mode": "async"}),
            InfraOperation(layer="kernel", component="attention", symbol="attn_fwd",
                           action="reorder", params={}),
        ],
        mechanism="hide the collective under compute",
        expected_transition=ExpectedTransition(
            relieved_bottlenecks=["all_reduce"],
            expected_new_bottlenecks=["softmax"],
            metric_ranges={"throughput": (1.1, 1.4)},
        ),
        invariants=["numerics unchanged"],
        risks=["bubble grows at low concurrency"],
        falsification_tests=[FalsificationTest(metric="throughput", condition="p99", minimum_effect=1.05)],
        evidence_refs=["case-3"],
    )


def test_runtime_state_roundtrip():
    state = RuntimeState(
        state_id="s1",
        commit_hash="c" * 40,
        model_fingerprint={"attention": "gqa", "ffn": "moe"},
        hardware_fingerprint={"accelerator": "gpu", "topology": "tp4"},
        workload_fingerprint={"regime": "throughput"},
        objectives={"throughput": MetricEstimate(value=120.0, n=3, std_error=1.5)},
        graph_ref="abc1234",
        invariants={"correctness": "exact"},
    )
    s2 = _roundtrip(state)
    assert s2.objectives["throughput"].value == 120.0
    assert s2.objectives["throughput"].n == 3
    assert s2.model_fingerprint["ffn"] == "moe"


def test_transition_case_roundtrip():
    case = TransitionCase(
        case_id="case-1",
        decision_timestamp="2026-09-29T00:00:00Z",
        result_timestamp="2026-09-29T00:10:00Z",
        parent_commit="a" * 40,
        candidate_commit="b" * 40,
        workload_split="throughput",
        pre_state_summary={"bottleneck": "all_reduce"},
        hypothesis=_hypothesis(),
        code_diff_ref="diff-1",
        status="improved",
        outcome={"throughput_delta": 0.2},
        post_state_summary={"bottleneck": "softmax"},
        transition=StateTransition(
            transition_id="t1",
            parent_state_ref="s0",
            child_state_ref="s1",
            hypothesis_id=_hypothesis().hypothesis_id,
            objective_delta={"throughput": 0.2},
            relieved=["all_reduce"],
            emerged=["softmax"],
            bottleneck_moved=True,
        ),
    )
    c2 = _roundtrip(case)
    assert c2.status == "improved"
    assert c2.hypothesis.operations[1].layer == "kernel"
    assert c2.transition.bottleneck_moved is True
    assert c2.transition.emerged == ["softmax"]


def test_hypothesis_id_is_stable_across_roundtrip():
    h = _hypothesis()
    assert h.hypothesis_id == _hypothesis().hypothesis_id
    assert _roundtrip(h).hypothesis_id == h.hypothesis_id


# --- Tuple-carrying schemas ---------------------------------------------------


def test_counterfactual_pair_synergy_tuple_keys_roundtrip():
    report = CounterfactualReport(
        baseline_state_ref="s0",
        single_component_headroom={"attention": 0.4},
        pair_synergy={("attention", "all_reduce"): 0.15},
    )
    r2 = _roundtrip(report)
    assert ("attention", "all_reduce") in r2.pair_synergy
    assert r2.pair_synergy[("attention", "all_reduce")] == 0.15


def test_icl_judgment_interval_tuples_roundtrip():
    j = ICLJudgment(
        expected_delta={"throughput": 0.2},
        elicited_intervals={"throughput": (0.05, 0.2, 0.4)},
        migration_scores={"softmax": 0.7},
        regression_risk_score=0.1,
        aleatoric_noise=0.02,
        prompt_sensitivity=0.3,
        novelty_penalty=0.1,
        evidence_coverage=0.5,
        pairwise_score=0.8,
        order_consistency=1.0,
        calibration_status="uncalibrated",
        abstain=False,
    )
    j2 = _roundtrip(j)
    assert j2.elicited_intervals["throughput"] == (0.05, 0.2, 0.4)


def test_judge_sample_roundtrip():
    s = JudgeSample(
        predicted_delta={"throughput": 0.2},
        elicited_intervals={"throughput": (0.0, 0.2, 0.5)},
        migration_scores={"softmax": 0.6},
        regression_risk_score=0.2,
        evidence_case_ids=["c1"],
    )
    s2 = _roundtrip(s)
    assert s2.elicited_intervals["throughput"] == (0.0, 0.2, 0.5)

# --- three graders, three overlay schemas ------------------------------------


def test_overlay_report_reads_every_shape_a_grader_actually_emits():
    """No two graders in this repo agree on how to report what landed.

    vllm_spec emits a dict, h3_video a bare list of shadowed modules plus a
    sibling `overridden_modules`, qwen_image no `overlay` key at all. Both
    consumers (`_code_diff_ref` and the no-op gate) were written against the
    dict. On h3's list that is `AttributeError: 'list' object has no attribute
    'get'` -- invisible on a baseline, whose overlay is empty and therefore
    falsy, and fatal on the first candidate that actually shadows a module.
    """
    from bayes.infra_types import overlay_report

    # vllm_spec
    assert overlay_report({"overlay": {"files": ["vspec/overlay/a.py"],
                                       "modules_overridden": ["vllm.x"]}}) == (
        ["vspec/overlay/a.py"], ["vllm.x"])
    # h3_video: a bare list is a list of MODULES, not of files
    assert overlay_report({"overlay": ["vllm_omni.denoise"],
                           "overridden_modules": ["vllm_omni.denoise"]}) == (
        [], ["vllm_omni.denoise"])
    # qwen_image: no `overlay` key, only the sibling
    assert overlay_report({"overridden_modules": ["diffusers.transformer"]}) == (
        [], ["diffusers.transformer"])
    # nothing reported stays honestly empty
    assert overlay_report({}) == ([], [])
    assert overlay_report(None) == ([], [])


def test_a_landed_change_is_never_recorded_as_nothing_landed():
    """`code_diff_ref` feeds the lineage the next generation reads as fact.

    Returning "" for a candidate that did shadow a module is the failure the
    field was introduced to stop, one level down: instead of recording the
    wrong change it records no change, and `lineage_tail` renders that as
    "NO CODE LANDED".
    """
    from bayes.infra_engine import _code_diff_ref

    class _R:
        def __init__(self, metadata):
            self.metadata = metadata

    for meta in ({"overlay": ["vllm_omni.denoise"]},
                 {"overridden_modules": ["diffusers.transformer"]},
                 {"overlay": {"files": ["a.py"], "modules_overridden": []}}):
        assert _code_diff_ref(_R(meta)), f"reported nothing for {meta}"


def test_a_path_is_filed_as_a_file_and_a_dotted_name_as_a_module():
    """Classify per entry; a bare list is not uniformly one or the other.

    h3_video's `overlay` holds overlay FILE paths while its sibling
    `overridden_modules` holds module names, so filing the whole list under
    "modules" renames three paths. That is not cosmetic: the no-op gate fires
    on `files and not shadowed`, and with every path misfiled as a module the
    condition can never be true -- the check for "wrote an overlay that
    shadows nothing", the one failure mode where a candidate silently
    measures the stock engine, becomes unreachable.
    """
    from bayes.infra_types import overlay_report

    files, modules = overlay_report({
        "overlay": ["vllm_omni/diffusion/models/minimax_h3/denoise_loop.py",
                    "vllm_omni/diffusion/models/minimax_h3/step_graph.py"],
        "overridden_modules": ["vllm_omni.diffusion.models.minimax_h3.denoise_loop"]})
    assert files == ["vllm_omni/diffusion/models/minimax_h3/denoise_loop.py",
                     "vllm_omni/diffusion/models/minimax_h3/step_graph.py"]
    assert modules == ["vllm_omni.diffusion.models.minimax_h3.denoise_loop"]

    # and the gate's "shadowed nothing" condition is reachable again
    files, modules = overlay_report({"overlay": ["a/b.py"]})
    assert files and not modules
