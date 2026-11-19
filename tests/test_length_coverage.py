"""Every evaluation must span the context lengths, not sample them.

A single prompt shape is what a static trap needs: freeze the graph to it,
or skip inference and look the answer up. The defence is that there is no
single shape -- each repetition is handed a different order of magnitude,
so coverage is a property of every evaluation rather than an expectation
over many of them.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import random
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader"


def _load(name):
    if "vllm_spec_grader" not in sys.modules:
        pkg = types.ModuleType("vllm_spec_grader")
        pkg.__path__ = [str(PKG)]
        sys.modules["vllm_spec_grader"] = pkg
    ldr = importlib.machinery.SourceFileLoader(f"vllm_spec_grader.{name}", str(PKG / f"{name}.py"))
    spec = importlib.util.spec_from_loader(ldr.name, ldr)
    m = importlib.util.module_from_spec(spec)
    # Registered before exec: the module defines dataclasses, and dataclass
    # resolves annotations by looking its own module up in sys.modules.
    sys.modules[ldr.name] = m
    spec.loader.exec_module(m)
    return m


W = _load("workload")


def test_buckets_divide_by_ratio_not_by_width():
    """Equal width would put nine of ten buckets above 3000: on a range of
    three decades the short end is a rounding error of the interval."""
    b = W.log_strata(10, 22000, 10)
    assert len(b) == 10
    assert b[0][0] == 10 and b[-1][1] == 22000
    assert b[0][1] < 30, f"first bucket must stay tiny, got {b[0]}"
    assert b[4][1] < 1000, f"middle must not already be huge, got {b[4]}"
    # each bucket is a roughly constant MULTIPLE of the one before it
    ratios = [b[i + 1][1] / b[i][1] for i in range(len(b) - 1)]
    assert max(ratios) / min(ratios) < 1.3, f"uneven ratios: {ratios}"


def test_buckets_tile_the_range_without_gaps_or_overlap():
    b = W.log_strata(10, 22000, 10)
    for (_, hi), (lo, _) in zip(b[:-1], b[1:], strict=True):
        assert lo == hi + 1, f"gap or overlap at {hi} -> {lo}"


def test_every_repetition_gets_a_different_magnitude():
    s = W.Scenario.from_dict({"name": "x", "batch": 1, "prompt_len": [10, 22000],
                              "max_new_tokens": 512, "stratify_length": True})
    got = [W.stratified_bounds(s, r, 10) for r in range(10)]
    assert len(set(got)) == 10, "ten repetitions must land in ten different buckets"
    assert got[0][1] < 30 and got[9][0] > 10000, f"ends not covered: {got[0]} {got[9]}"


def test_coverage_holds_for_any_seed():
    """The point of stratifying: it is not luck. Independent log-uniform
    draws miss an end often; this never does."""
    s = W.Scenario.from_dict({"name": "x", "batch": 1, "prompt_len": [10, 22000],
                              "max_new_tokens": 512, "stratify_length": True})
    for seed in range(25):
        rng = random.Random(seed)
        lens = []
        for r in range(10):
            lo, hi = W.stratified_bounds(s, r, 10)
            lens.append(rng.randint(lo, hi))
        assert min(lens) < 50, f"seed {seed}: no short prompt, {sorted(lens)}"
        assert max(lens) > 10000, f"seed {seed}: no long prompt, {sorted(lens)}"


def test_a_scenario_that_does_not_ask_for_it_is_untouched():
    """Every existing task keeps its exact workload."""
    s = W.Scenario.from_dict({"name": "x", "batch": 1, "prompt_len": [96, 160],
                              "max_new_tokens": 128})
    assert s.stratify_length is False
    assert W.stratified_bounds(s, 3, 10) is None


def test_the_position_inside_a_bucket_is_still_random():
    """A fixed ladder of lengths would be a new thing to key on."""
    s = W.Scenario.from_dict({"name": "x", "batch": 1, "prompt_len": [10, 22000],
                              "max_new_tokens": 512, "stratify_length": True})
    lo, hi = W.stratified_bounds(s, 9, 10)
    draws = {random.Random(k).randint(lo, hi) for k in range(20)}
    assert len(draws) > 10, "the bucket must be sampled, not pinned to an endpoint"


# --- what the shipped task now declares ---------------------------------

def _args(task):
    from simpleevolve.config import load_config
    return load_config(task)[0].grader.args


@pytest.mark.parametrize("task", ("examples/vllm_spec/task.yaml",
                                  "examples/vllm_spec/task.yaml"))
def test_only_batch_one_is_scored(task):
    sc = _args(task)["scenarios"]
    assert [s["name"] for s in sc] == ["b1_chat"]
    assert all(int(s["batch"]) == 1 for s in sc)


@pytest.mark.parametrize("task", ("examples/vllm_spec/task.yaml",
                                  "examples/vllm_spec/task.yaml"))
def test_the_scored_scenario_spans_decades(task):
    s = _args(task)["scenarios"][0]
    lo, hi = s["prompt_len"]
    assert s["stratify_length"] is True
    assert lo <= 16, f"no very short prompt: {lo}"
    assert hi / lo > 1000, f"range spans too little: {lo}..{hi}"
    g_lo, g_hi = s["new_tokens_jitter"]
    assert g_lo <= 100 and g_hi >= 10000, f"generation budget too narrow: {g_lo}..{g_hi}"


@pytest.mark.parametrize("task", ("examples/vllm_spec/task.yaml",
                                  "examples/vllm_spec/task.yaml"))
def test_the_longest_draw_still_fits_the_engine(task):
    """max_model_len is the budget for prompt PLUS generation. Getting this
    wrong fails deep inside an evaluation, after both engines are up."""
    a = _args(task)
    cap = int(a["max_model_len"])
    for s in list(a["scenarios"]) + list(a.get("offspec") or []):
        worst = int(s["prompt_len"][1]) + max(int(s["max_new_tokens"]),
                                              int((s.get("new_tokens_jitter") or [0, 0])[1]))
        assert worst <= cap, f"{task}:{s['name']} can reach {worst} > {cap}"


def test_the_engine_is_told_the_same_limit_the_task_declares():
    """焊死 rather than documented: the worker reads it instead of hardcoding."""
    src = (PKG / "_worker.py").read_text(encoding="utf-8")
    assert 'os.environ.get("SPEC_MAX_MODEL_LEN"' in src
    assert "max_model_len=2048," not in src
