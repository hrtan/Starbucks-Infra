"""The measured time breakdown: from the grader's profiler pass to every role.

The chain under test, end to end with no GPU:

    _worker._two_point (slope between two decode lengths)
      -> Grader._profile_meta (the shapes the framework reads)
      -> speccomp.measured / speccomp.kernels / CompilerContext.render
      -> the hypothesis context, the judge's prompts, the brood planner's prompt.

qwen38_flash_vllm ran nine generations with no breakdown in any prompt; these
tests pin each link so that cannot recur silently.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from bayes.icl_judge import ICLJudge
from bayes.infra_types import (
    ExpectedTransition,
    InfraHypothesis,
    InfraOperation,
    RuntimeState,
)
from simpleevolve.config import load_config
from speccomp import kernels as kern
from speccomp import measured
from speccomp.broodplan import BroodPlannerPolicy, plan_mix
from speccomp.context import CompilerContext
from speccomp.mutations import MutationPolicy
from speccomp.spec import ModelFacts, ScenarioFacts, SpecializationSpec
from speccomp.target import TargetProfile

ROOT = Path(__file__).resolve().parents[1]
Q38 = ROOT / "examples" / "qwen38_flash_vllm"
CATS = [["hyperconn", "_hc_"], ["moe", "moe|bmm_"], ["gemm", "nvjet|splitkreduce"]]


# --- the grader side ---------------------------------------------------------


@pytest.fixture(scope="module")
def worker():
    """_worker.py repoints fd 1 at import (its protocol needs stdout to
    itself); neutralise that so importing it cannot eat pytest's output."""
    real_dup, real_dup2, env = os.dup, os.dup2, dict(os.environ)
    os.dup = lambda fd: os.open(os.devnull, os.O_WRONLY)       # noqa: E731
    os.dup2 = lambda a, b: None                                 # noqa: E731
    try:
        spec = importlib.util.spec_from_file_location(
            "q38_worker_under_test", Q38 / "grader/src/qwen38_flash_grader/_worker.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.dup, os.dup2 = real_dup, real_dup2
        os.environ.clear()
        os.environ.update(env)
    return mod


@pytest.fixture(scope="module")
def grader_mod():
    sys.path.insert(0, str(Q38 / "grader/src"))
    try:
        from qwen38_flash_grader import grader, workload
    finally:
        sys.path.remove(str(Q38 / "grader/src"))
    return grader, workload


def _run(tokens: int, rows: int = 1, prefill_us: float = 30000.0) -> dict:
    """A profiled generate: prefill once, then per generated token per row
    3000 us of device time in 3 kernels (1500 GEMM, 1000 MoE, 500 hc)."""
    per_row = tokens / rows
    k = {"nvjet_tst_128x64": [1500.0 * per_row + 20000.0, int(100 * per_row) + 400],
         "bmm_E2m1_moe": [1000.0 * per_row + 8000.0, int(10 * per_row) + 48],
         "_hc_combine_norm": [500.0 * per_row + 2000.0, int(50 * per_row) + 48]}
    return {"wall_s": 1.0, "busy_us": prefill_us + 3000.0 * per_row,
            "sum_us": sum(v[0] for v in k.values()),
            "launches": sum(v[1] for v in k.values()), "tokens": tokens, "kernels": k}


def test_union_of_overlapping_kernels_is_not_their_sum(worker):
    # Two streams overlapping by 5 us, then a gap, then one more kernel.
    assert worker._union_us([(0, 10), (5, 15), (20, 30)]) == 25
    assert worker._union_us([]) == 0
    assert worker._union_us([(0, 10), (2, 3)]) == 10        # nested


def test_two_point_slope_cancels_the_prefill(worker):
    tp = worker._two_point(_run(8), _run(56), rows=1)
    assert tp["per_step"]["device_s"] == pytest.approx(3000e-6)
    assert tp["fixed_device_s"] == pytest.approx(30000e-6)
    by = {r["name"]: r for r in tp["per_kernel"]}
    assert by["nvjet_tst_128x64"]["us_per_step"] == pytest.approx(1500)
    assert by["_hc_combine_norm"]["calls_per_step"] == pytest.approx(50)
    assert [r["name"] for r in tp["per_kernel"]][0] == "nvjet_tst_128x64"   # heaviest first


def test_two_point_is_per_row_for_a_batch(worker):
    tp = worker._two_point(_run(8 * 8, rows=8), _run(56 * 8, rows=8), rows=8)
    assert tp["per_step"]["device_s"] == pytest.approx(3000e-6)


def _grader(grader_mod, **args):
    grader, workload = grader_mod
    g = grader.Grader()
    g.args = {"profile_reference": "chat", **args}
    scored = [workload.Scenario.from_dict({"name": "chat", "batch": 1, "prompt_len": [1024, 1024],
                                           "max_new_tokens": 1000, "corpus": "prose"}),
              workload.Scenario.from_dict({"name": "long", "batch": 1, "prompt_len": [4096, 4096],
                                           "max_new_tokens": 10, "corpus": "code"})]
    return g, scored


def test_profile_meta_has_every_shape_the_framework_reads(worker, grader_mod):
    g, scored = _grader(grader_mod)
    chat = worker._two_point(_run(8), _run(56), rows=1)
    long_ = worker._two_point(_run(8, prefill_us=900000.0), _run(56, prefill_us=900000.0), rows=1)
    walls = {"chat": [3.33], "long": [1.0]}
    meta = g._profile_meta({"by_scenario": {"chat": chat, "long": long_}, "errors": []},
                           scored, lambda n: walls[n])
    sc = meta["diagnostics"]["profile"]["scenarios"]
    # chat: 30 ms prefill + 1000 x 3 ms = 3.03 s of device in 3.33 s of wall.
    assert sc["chat"]["device_s"] == pytest.approx(3.03)
    assert sc["chat"]["idle_frac"] == pytest.approx(1 - 3.03 / 3.33)
    assert sc["chat"]["decode_us_per_token"] == pytest.approx(3000)
    assert not sc["chat"]["prefill_heavy"]
    # long: 0.9 s prefill + 10 x 3 ms; prefill-dominated, so its kernels are listed.
    assert sc["long"]["prefill_heavy"] and sc["long"]["prefill_top"]
    # The legacy shapes roofline / selfcheck / kernels read.
    assert meta["profile_by_scenario"]["chat"]["device_s"] == pytest.approx(3000e-6)
    assert meta["profile_by_scenario"]["chat"]["fixed_device_s"] == pytest.approx(0.03)
    assert meta["diagnostics"]["two_point"]["per_step"]["device_s"] == pytest.approx(3000e-6)
    assert kern.build(meta).rows, "the per-kernel table must be buildable from it"


def test_a_slope_past_the_wall_clock_reports_unknown_idle_not_zero(worker, grader_mod):
    """The real defect this caught (2026-11-04, qwen38 baseline): chat_1k's
    8..56-token slope extrapolated to 3.573 s of device time inside a 3.340 s
    call, and clamping device to the wall reported "GPU idle 0.0%" -- a number
    no measurement supports, in the one column that tells an agent whether
    host-side work is worth touching."""
    g, scored = _grader(grader_mod)
    chat = worker._two_point(_run(8), _run(56), rows=1)   # 30 ms + 1000 x 3 ms
    meta = g._profile_meta({"by_scenario": {"chat": chat}}, scored, lambda n: [1.0])
    row = meta["diagnostics"]["profile"]["scenarios"]["chat"]
    assert row["idle_frac"] is None, "0.0% here would be fabricated"
    assert row["device_s"] == pytest.approx(1.0)          # still a lower bound
    assert row["device_extrapolated_s"] == pytest.approx(3.03)
    assert "over" in meta["diagnostics"]["profile"]["error"]
    text = measured.render(meta, _spec())
    assert "unknown" in text and "0.0%" not in text
    assert "GPU idle is UNKNOWN for chat" in text
    assert "faster (geomean" not in text, "no host ceiling from zero usable rows"


def test_the_host_ceiling_uses_only_the_shapes_with_a_measured_idle(worker, grader_mod):
    g, scored = _grader(grader_mod)
    chat = worker._two_point(_run(8), _run(56), rows=1)
    long_ = worker._two_point(_run(8, prefill_us=900000.0), _run(56, prefill_us=900000.0), rows=1)
    meta = g._profile_meta({"by_scenario": {"chat": chat, "long": long_}}, scored,
                           lambda n: {"chat": [1.0], "long": [1.2]}[n])
    sc = meta["diagnostics"]["profile"]["scenarios"]
    assert sc["chat"]["idle_frac"] is None and sc["long"]["idle_frac"] is not None
    text = measured.render(meta, _spec())
    # long: 0.9 s prefill + 10 x 3 ms = 0.93 s of 1.2 s -> 22.5% idle -> 1.290x.
    assert "1.290x faster (geomean, over the 1 shapes with a measured idle share)" in text


def test_profiled_lengths_follow_each_shapes_own_length(grader_mod):
    """n2 past a shape's own length clamps both points to it -> no slope at
    all; n2 far below it extrapolates from the atypical start of a generation."""
    grader, workload = grader_mod
    g = grader.Grader()
    g.args = {"profile_n1": 8, "profile_n2": 256}

    def lengths(max_new):
        s = workload.Scenario.from_dict({"name": "s", "batch": 1, "prompt_len": [8, 8],
                                         "max_new_tokens": max_new, "corpus": "prose"})
        return g._profile_lengths(s)

    assert lengths(16384) == (8, 256)
    assert lengths(1024) == (8, 256)
    assert lengths(64) == (8, 64)      # profiled AT its scored length
    assert lengths(256) == (8, 256)
    n1, n2 = lengths(8)                # a shape shorter than n1 itself
    assert n1 < n2 <= 8


def test_a_failed_profile_is_reported_not_hidden(grader_mod):
    g, scored = _grader(grader_mod)
    meta = g._profile_meta({"by_scenario": {}, "errors": ["chat: RuntimeError: CUPTI"]},
                           scored, lambda n: [1.0])
    assert "CUPTI" in meta["diagnostics"]["profile"]["error"]
    assert not measured.has_profile(meta)
    assert "CUPTI" not in measured.render(meta) or "partial" in measured.render(meta)


# --- rendering ---------------------------------------------------------------


def _spec(**kw) -> SpecializationSpec:
    model = ModelFacts(architecture="X", num_layers=4, hidden_size=64, intermediate_size=128,
                       num_heads=4, num_kv_heads=1, head_dim=16, vocab_size=100)
    return SpecializationSpec(model=model,
                              scenarios=[ScenarioFacts("chat", 1, (1024, 1024), 1000),
                                         ScenarioFacts("long", 1, (4096, 4096), 10)],
                              offspec=[], static_facts={"model": "toy"}, **kw)


def _meta(worker, grader_mod) -> dict:
    g, scored = _grader(grader_mod)
    chat = worker._two_point(_run(8), _run(56), rows=1)
    long_ = worker._two_point(_run(8, prefill_us=900000.0), _run(56, prefill_us=900000.0), rows=1)
    meta = g._profile_meta({"by_scenario": {"chat": chat, "long": long_}}, scored,
                           lambda n: {"chat": [3.33], "long": [1.0]}[n])
    meta["scenarios"] = {"chat": {"cand_s": 3.33}, "long": {"cand_s": 1.0}}
    return meta


def test_render_shows_idle_ceiling_and_categories(worker, grader_mod):
    text = measured.render(_meta(worker, grader_mod), _spec(kernel_categories=CATS), "THE BASELINE")
    assert "MEASURED TIME BREAKDOWN of THE BASELINE" in text
    assert "chat" in text and "3000" in text                     # decode us/token
    assert "HOST" not in text or "faster (geomean)" in text
    assert "removing EVERY microsecond of GPU idle time" in text
    # 1500 / 1000 / 500 of 3000 us.
    assert "gemm 50.0%" in text and "moe 33.3%" in text and "hyperconn 16.7%" in text
    assert "heaviest kernels (prefill-dominated)" in text


def test_render_says_none_when_nothing_was_measured():
    text = measured.render({}, _spec(), "THE BEST CANDIDATE")
    assert "NONE" in text and "is a guess" in text
    assert not measured.has_profile({}, _spec())


def test_declared_profile_is_shown_with_or_without_a_live_one(worker, grader_mod):
    spec = _spec(measured_profile="splitKreduce_kernel 0.44 ms/step")
    assert "splitKreduce_kernel 0.44" in measured.render({}, spec)
    assert "splitKreduce_kernel 0.44" in measured.render(_meta(worker, grader_mod), spec)


def test_legacy_grader_shapes_are_read():
    """vllm_spec / qwen_decode emit profile_by_scenario + two_point only."""
    meta = {"profile_by_scenario": {"chat": {"device_s": 0.003, "fixed_device_s": 0.03,
                                             "launches": 160}},
            "scenarios": {"chat": {"cand_s": 3.33}},
            "diagnostics": {"two_point": {"per_kernel": [
                {"name": "nvjet_x", "us_per_step": 1500, "calls_per_step": 100, "us_per_call": 15}]}}}
    assert measured.has_profile(meta, _spec())
    text = measured.render(meta, _spec(kernel_categories=CATS))
    assert "chat" in text and "gemm 100.0%" in text


def test_categories_first_match_wins():
    rows = [{"name": "bmm_E2m1_nvjet", "us_per_step": 10}, {"name": "zzz", "us_per_step": 5}]
    assert measured.categorise(rows, [["moe", "bmm_"], ["gemm", "nvjet"]]) == {"moe": 10, "other": 5}
    # A bad regex is skipped, not fatal.
    assert measured.categorise(rows, [["bad", "("], ["gemm", "nvjet"]]) == {"gemm": 10, "other": 5}


# --- delivery to every role --------------------------------------------------


def _target() -> TargetProfile:
    return TargetProfile(device="GPU-X", hbm_gbps=1000.0, fp32_tflops=50.0, launch_us=10.0,
                         graph_launch_us=1.0)


def test_compiler_context_carries_the_breakdown(worker, grader_mod):
    """What the hypothesis agent and (via ex.context_text) every implement
    agent are given."""
    ctx = CompilerContext(spec=_spec(kernel_categories=CATS), target=_target(), recipes=None)
    text = ctx.render(_meta(worker, grader_mod))
    assert "MEASURED TIME BREAKDOWN" in text and "gemm 50.0%" in text
    assert "INSIDE THE DEVICE TIME" in text and "nvjet_tst_128x64" in text
    # And with nothing measured, it says so rather than staying silent.
    assert "NONE" in CompilerContext(spec=_spec(), target=_target(), recipes=None).render(None)


def _hyp(i: int) -> InfraHypothesis:
    return InfraHypothesis(
        schema_version=2, summary=f"fuse thing {i}", target_bottleneck=f"kernel{i}",
        preconditions={}, mechanism=f"m{i}",
        operations=[InfraOperation(layer="kernel", component=f"k{i}", symbol=None,
                                   action="fuse", params={})],
        expected_transition=ExpectedTransition(relieved_bottlenecks=[f"kernel{i}"],
                                               expected_new_bottlenecks=[]))


def test_every_judge_prompt_carries_the_measurements():
    prompts = []
    sample = ('{"predicted_delta": {"speedup": 0.1}, "elicited_intervals": {"speedup": '
              '[0.0, 0.1, 0.2]}, "migration_scores": {}, "regression_risk_score": 0.2}')

    def fake(prompt, *, cwd, model, **kwargs):
        prompts.append(prompt)
        return "A" if "A:" in prompt and "B:" in prompt else sample

    judge = ICLJudge(run_claude=fake, pairwise=True, order_swap=True, initial_samples=1)
    judge.context_text = "MEASURED TIME BREAKDOWN sentinel-gemm-44%"
    judge.judge(RuntimeState(state_id="s", commit_hash="c" * 40), [_hyp(0), _hyp(1)], [])
    assert prompts, "the judge never called the model"
    assert all("sentinel-gemm-44%" in p for p in prompts)


def test_brood_planner_prompt_carries_the_measurements():
    seen = {}

    def run(prompt, **kw):
        seen["prompt"] = prompt
        return '{"counts": {"explore": 5}}'

    declared = MutationPolicy.from_declaration(
        {"deepen": 1, "broaden": 1, "repair": 1, "simplify": 1, "explore": 1})
    plans = [{"generation": 1, "true_score": 1.0, "hypothesis": {"strategy": "deepen"}}]
    plan_mix(BroodPlannerPolicy(enabled=True), run, n=5, top_k=1, declared=declared,
             plans=plans, best=1.0, recent=[1.0], generation=2, cwd=".",
             measured="sentinel-moe-19%")
    assert "sentinel-moe-19%" in seen["prompt"]
    plan_mix(BroodPlannerPolicy(enabled=True), run, n=5, top_k=1, declared=declared,
             plans=plans, best=1.0, recent=[1.0], generation=2, cwd=".")
    assert "(nothing measured)" in seen["prompt"]


# --- the qwen38 task itself --------------------------------------------------


def test_qwen38_task_requires_and_declares_a_profile():
    cfg, _ = load_config(Q38 / "task.yaml", [])
    assert cfg.spec.require_profile
    spec = SpecializationSpec.from_config(cfg)
    assert spec.kernel_categories and spec.measured_profile.startswith("MEASURED PROFILE")
    args = cfg.grader.args
    assert args.get("profile", True) and int(args["profile_n2"]) > int(args["profile_n1"])
    # n2 is a ceiling, capped per shape by Grader._profile_lengths; every
    # scored shape must still get two distinct, usable decode lengths.
    sys.path.insert(0, str(Q38 / "grader/src"))
    try:
        from qwen38_flash_grader.grader import Grader
        from qwen38_flash_grader.workload import Scenario
    finally:
        sys.path.remove(str(Q38 / "grader/src"))
    g = Grader()
    g.args = args
    for d in args["scenarios"]:
        n1, n2 = g._profile_lengths(Scenario.from_dict(d))
        assert 0 < n1 < n2 <= int(d["max_new_tokens"]), d["name"]
    # Every category regex compiles.
    measured.categorise([{"name": "x", "us_per_step": 1}], spec.kernel_categories)
