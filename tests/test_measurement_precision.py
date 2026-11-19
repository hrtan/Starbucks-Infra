"""Measuring until the number is precise enough, instead of a fixed number of times.

A fixed repetition count buys a fixed amount of GPU time and an unknown
precision; every gate downstream needs the opposite. These pin the stop rule
and the parity fix, both of which are decided before any engine starts, so
they are testable without one.

The module under test is the grader, which lives in its own package outside
the import path -- it is loaded from its file, the same way
``test_workload_jitter`` does it. The STAGED file is preferred when present:
a grader change cannot be dropped into a running experiment mid-generation,
so it waits beside the live one until the restart swaps it in, and the tests
have to cover the version that will actually run.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader"
LIVE, STAGED = PKG / "grader.py", PKG / "grader.py.staged"


def _load():
    """Import grader.py (or its staged successor) without its package deps."""
    path = STAGED if STAGED.exists() else LIVE
    # The module imports siblings at module scope; stub the package so the
    # import machinery resolves them without dragging in vLLM.
    for name in ("vllm_spec_grader",):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(PKG)]
            sys.modules[name] = pkg
    # spec_from_file_location cannot infer a loader for ".staged", so name it.
    loader = importlib.machinery.SourceFileLoader("vllm_spec_grader.grader", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:                      # pragma: no cover
        pytest.skip(f"grader not importable here: {exc}")
    return mod


G = _load()


def test_scatter_is_measured_with_mad_not_range():
    """A range grows with the number of samples, so a stop rule built on one
    would make measuring MORE look noisier and never terminate."""
    tight = [1.00, 1.01, 0.99, 1.00, 1.01, 0.99]
    assert G.rel_mad(tight) < 0.02
    # one wild sample moves a range a long way and a MAD hardly at all
    assert G.rel_mad(tight + [2.0]) < 0.03
    assert G.rel_mad([]) == 0.0
    assert G.rel_mad([0.0, 0.0]) == 0.0, "a zero median must not divide"


def test_it_keeps_measuring_while_the_number_is_too_coarse():
    coarse = [1.0, 1.3, 0.8, 1.25, 0.75, 1.2, 0.85, 1.15]      # ~20% scatter
    assert not G.enough_repetitions(coarse, min_reps=8, max_reps=24, target=0.025)


def test_it_stops_once_the_number_is_pinned_down():
    sharp = [1.200, 1.205, 1.198, 1.202, 1.199, 1.203, 1.201, 1.200]
    assert G.enough_repetitions(sharp, min_reps=8, max_reps=24, target=0.025)


def test_the_minimum_is_honoured_even_when_the_first_samples_agree():
    """Two samples that happen to land on each other are not a precise
    measurement; they are two samples."""
    assert not G.enough_repetitions([1.2, 1.2], min_reps=8, max_reps=24, target=0.025)


def test_the_budget_really_ends_it():
    coarse = [1.0, 1.4, 0.7, 1.3] * 6                            # 24 samples, awful
    assert G.enough_repetitions(coarse, min_reps=8, max_reps=24, target=0.025), (
        "the loop must terminate on a workload that never converges")


def test_both_repetition_counts_are_even():
    """The order alternates ref-first / cand-first. An odd count lets one
    engine go first once more than the other, and at three repetitions that
    made an untouched baseline read 0.95x off-spec. The off-spec loop forced
    this; the scored loop did not, while the task declared 9."""
    from simpleevolve.config import load_config
    for task in ("examples/vllm_spec/task.yaml",):
        a = load_config(task)[0].grader.args
        assert int(a["repetitions"]) % 2 == 0, f"{task}: scored repetitions must be even"
        assert int(a.get("offspec_repetitions", 8)) % 2 == 0, task
        assert int(a["offspec_max_repetitions"]) >= int(a.get("offspec_repetitions", 8))


# --- the correctness gate's own sample size ------------------------------

def test_offspec_prompts_are_drawn_once_per_repetition():
    """The gate's weakest point: off-spec correctness rested on ONE prompt
    set per scenario, compared on repetition 0, with later repetitions
    reusing it and discarding their output. A candidate had to be right
    once, on one input. Generation 9's winner passed that way for three
    generations and then failed in all four of its children the moment the
    draw changed."""
    src = (STAGED if STAGED.exists() else LIVE).read_text(encoding="utf-8")
    assert "draw(s, r, off_max) for r in range(off_max)" in src
    assert "prompts = draws[r % len(draws)]" in src


def test_every_offspec_repetition_is_compared():
    """Checking only repetition 0 threw away up to 23 free correctness
    checks -- those forward passes already run."""
    src = (STAGED if STAGED.exists() else LIVE).read_text(encoding="utf-8")
    off = src[src.index("for s, draws in off:"):src.index("diag = self._profile")]
    assert off.count("_first_mismatch") == 1, "exactly one check, inside the loop"
    assert "ref_out" not in off and "cand_out" not in off, (
        "the single post-loop comparison on repetition 0 must be gone")
    inner = off[off.index("for _ in range(2):"):]
    assert inner.index("_first_mismatch") < inner.index("r += 1"), (
        "the check must run inside the repetition, before it advances")


def test_the_target_is_half_what_the_gate_concedes():
    """`offspec_mad_target` and `watchdog.max_slack` are one statement from
    two sides: the gate concedes 2 x scatter and will concede at most
    max_slack, so measuring to half the cap means the concession is never
    what decides. Change one and change the other."""
    from simpleevolve.config import load_config

    from speccomp.spec import SpecializationSpec
    # Every shipped task, not just the first one. This existed twice under
    # one name, so the earlier copy never ran -- pyflakes found it. Both
    # copies checked a single file; the tier-1 tasks were generated from it
    # later and nothing would have noticed them drifting.
    for task in ("examples/vllm_spec/task.yaml",
                 "examples/vllm_spec/task_t1_qwen05.yaml",
                 "examples/vllm_spec/task_t1_qwen15.yaml"):
        cfg, _ = load_config(task)
        pol = SpecializationSpec.from_config(cfg).watchdog
        assert 2 * float(cfg.grader.args["offspec_mad_target"]) == pytest.approx(pol.max_slack), task


# --- what the scenario set actually covers -------------------------------

TASKS = ("examples/vllm_spec/task.yaml",
         "examples/vllm_spec/task_coverage.yaml")
# Declared by the task now and handed to the engine via SPEC_MAX_MODEL_LEN,
# rather than hardcoded in the worker.


def _args(task):
    from simpleevolve.config import load_config
    return load_config(task)[0].grader.args


@pytest.mark.parametrize("task", TASKS)
def test_no_scenario_can_exceed_the_engines_context(task):
    """A scenario whose longest prompt plus its generation overruns
    max_model_len does not fail at load; it fails deep inside an evaluation,
    after both engines are up, and costs a whole candidate to find out."""
    a = _args(task)
    cap = int(a["max_model_len"])
    for s in list(a["scenarios"]) + list(a.get("offspec") or []):
        hi = int(s["prompt_len"][1])
        gen = max(int(s["max_new_tokens"]), int((s.get("new_tokens_jitter") or [0, 0])[1]))
        assert hi + gen <= cap, f"{task}:{s['name']} peaks at {hi + gen} > {cap}"


@pytest.mark.parametrize("task", TASKS)
def test_offspec_is_outside_the_declared_facts(task):
    """An off-spec scenario that sits inside the declared envelope probes
    nothing: the candidate was told it could specialise for that."""
    a = _args(task)
    lo = min(int(s["prompt_len"][0]) for s in a["scenarios"])
    hi = max(int(s["prompt_len"][1]) for s in a["scenarios"])
    widths = {int(s["batch"]) for s in a["scenarios"]}
    for s in a.get("offspec") or []:
        outside = (int(s["prompt_len"][1]) > hi
                   or int(s["batch"]) not in widths
                   or s.get("sampling", {}).get("ignore_eos") is True)
        assert outside, f"{task}:{s['name']} is inside the declared envelope"


def test_the_coverage_arm_probes_every_axis_a_frozen_shape_needs():
    """The axes changed when scoring dropped to batch 1 and the scored
    workload grew to span 10..22000 tokens. Length is no longer an axis a
    specialisation can be frozen along unnoticed -- the scored set walks it
    every evaluation. What is left outside the declared facts is batch
    width, the shape of the work, and whether EOS may stop a run."""
    a = _args("examples/vllm_spec/task_coverage.yaml")
    off = {s["name"]: s for s in a["offspec"]}
    sc = a["scenarios"][0]
    declared_hi = int(sc["prompt_len"][1])

    # A batch-1 off-spec scenario is fine when it is off-spec on another
    # axis -- off_ultralong is batch 1 and exceeds the length ceiling.
    widths = sorted({int(v["batch"]) for v in off.values()})
    assert len([w for w in widths if w != 1]) >= 4, f"batch width barely probed: {widths}"
    assert max(widths) >= 16, "no batch far wider than the declared one"
    assert any(int(v["prompt_len"][1]) > declared_hi for v in off.values()), \
        "nothing past the declared length ceiling"
    assert any(int(v["max_new_tokens"]) == 1 for v in off.values()), "no prefill-only shape"
    assert any(v["prompt_len"][1] / max(v["prompt_len"][0], 1) >= 50 for v in off.values()), \
        "no batch mixing very unlike prompt lengths"
    assert any(v.get("new_tokens_jitter") for v in off.values()), "jitter never probed off-spec"
    assert any(v.get("arrivals") for v in off.values()), "arrivals never probed off-spec"
    assert any(v.get("sampling", {}).get("ignore_eos") is True for v in off.values()), \
        "a run that cannot stop early is never probed"
