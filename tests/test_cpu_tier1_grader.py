"""Semantics of the qwen_cpu grader's tier-1 gate, pinned.

Loaded by source path, like `test_tier1_gate.py`: the grader lives in its own
venv and must not import speccomp, so the test imports the file rather than
the package. No torch, no model, no network.

`tools/cpu_tier1_livecheck.py` is the other half of this -- it plants real
candidates and asserts what the real grader does with them. This file pins
the comparison rules so they cannot drift without a test saying so.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import pytest

PKG = (Path(__file__).resolve().parents[1] / "examples" / "qwen_cpu" /
       "grader" / "src" / "qwen_cpu_grader")


def _load(name):
    """Import one grader module under a stub package, so its relative
    imports resolve without installing the grader's venv."""
    if "qwen_cpu_grader" not in sys.modules:
        pkg = types.ModuleType("qwen_cpu_grader")
        pkg.__path__ = [str(PKG)]
        sys.modules["qwen_cpu_grader"] = pkg
    ldr = importlib.machinery.SourceFileLoader(f"qwen_cpu_grader.{name}", str(PKG / f"{name}.py"))
    spec = importlib.util.spec_from_loader(ldr.name, ldr)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ldr.name] = m
    spec.loader.exec_module(m)
    return m


g = _load("grader")


def rows(*pairs):
    """One request, one step, from (token, logit) pairs."""
    return [[list(pairs)]]


# --- logit_mismatch ---------------------------------------------------------

def test_identical_traces_pass():
    a = rows((1, 10.0), (2, 9.0))
    assert g.logit_mismatch(a, a, 1e-4, 0.0) is None


def test_reassociation_scale_perturbation_passes():
    """~1e-6 relative is what reordering an fp32 reduction costs: two orders
    inside the budget, and the whole point of a tolerance rather than
    equality."""
    a = rows((1, 10.0), (2, 9.0))
    b = rows((1, 10.0 * (1 + 1e-6)), (2, 9.0 * (1 - 1e-6)))
    assert g.logit_mismatch(a, b, 1e-4, 0.0) is None


def test_perturbation_that_keeps_the_argmax_still_fails():
    """The reason tier 1 exists. The top token is unchanged, so a token gate
    passes; the value moved by 5e-4 and this gate must not."""
    a = rows((1, 10.0), (2, 9.0))
    b = rows((1, 10.005), (2, 9.0))
    bad = g.logit_mismatch(a, b, 1e-4, 0.0)
    assert bad and "5.00e-04" in bad


def test_bf16_rounding_fails():
    a = rows((1, 16.6899))
    b = rows((1, 16.75))
    assert g.logit_mismatch(a, b, 1e-4, 0.0) is not None


def test_compared_by_token_not_by_rank():
    """Two near-tied logits may swap places under a legal reassociation. A
    rank-wise comparison would call that a failure; a token-wise one does
    not, because neither value moved."""
    a = rows((1, 10.0), (2, 10.0 - 1e-9))
    b = rows((2, 10.0 - 1e-9), (1, 10.0))
    assert g.logit_mismatch(a, b, 1e-4, 0.0) is None


def test_token_missing_from_candidate_topk_is_ignored_at_the_edge():
    """A reference token that merely fell off the bottom of the candidate's
    top-k is not evidence; one that outranks what the candidate kept is."""
    a = rows((1, 10.0), (2, 9.0), (3, 8.0))
    b = rows((1, 10.0), (2, 9.0))
    assert g.logit_mismatch(a, b, 1e-4, 0.0) is None
    a2 = rows((1, 10.0), (9, 50.0))
    assert g.logit_mismatch(a2, b, 1e-4, 0.0) is not None


def test_abs_floor_protects_near_zero_logits():
    a = rows((1, 1e-9))
    b = rows((1, 2e-9))
    assert g.logit_mismatch(a, b, 1e-4, 0.0) is not None   # 100% relative
    assert g.logit_mismatch(a, b, 1e-4, 1e-3) is None      # inside the floor


def test_shape_disagreement_is_reported():
    a = rows((1, 10.0))
    assert g.logit_mismatch(a, a + a, 1e-4, 0.0) is not None
    assert g.logit_mismatch([[[[1, 1.0]], [[2, 2.0]]]], a, 1e-4, 0.0) is not None


def test_no_logits_at_all_is_a_failure_either_way():
    """This used to pass when BOTH sides were empty, on the reading that
    nothing disagreed. Nothing agreed either: the tier-1 clause is the only
    thing separating this contract from tier 2, and it cannot be satisfied
    by producing no evidence for it."""
    assert g.logit_mismatch([], [], 1e-4, 0.0) is not None
    assert g.logit_mismatch(rows((1, 1.0)), [], 1e-4, 0.0) is not None


# --- logit_spread / tie_rate ------------------------------------------------

def test_spread_is_a_number_not_a_verdict():
    a = rows((1, 10.0))
    b = rows((1, 10.005))
    assert g.logit_spread(a, b, 0.0) == pytest.approx(5e-4, rel=1e-6)


def test_tie_rate_counts_positions_inside_the_tolerance():
    close = rows((1, 10.0), (2, 10.0 - 1e-6))
    wide = rows((1, 10.0), (2, 9.0))
    assert g.tie_rate(close, 1e-4, 0.0)["ties"] == 1
    t = g.tie_rate(wide, 1e-4, 0.0)
    assert t["ties"] == 0 and t["closest_gap"] == pytest.approx(0.1)


# --- dtype_mismatch ---------------------------------------------------------

def test_dtype_histogram_equality():
    ref = {"torch.float32": {"tensors": 291, "elements": 1}}
    assert g.dtype_mismatch(ref, ref) is None
    cand = {"torch.float32": {"tensors": 242, "elements": 1},
            "torch.bfloat16": {"tensors": 49, "elements": 1}}
    bad = g.dtype_mismatch(ref, cand)
    assert bad and "bfloat16" in bad


def test_dtype_same_keys_different_counts_is_caught():
    ref = {"torch.float32": {"tensors": 291}}
    cand = {"torch.float32": {"tensors": 290}}
    assert g.dtype_mismatch(ref, cand) is not None


def test_dtype_missing_histogram_is_not_a_verdict():
    """An absent histogram is evidence missing, not evidence of innocence --
    the caller turns it into a harness failure rather than a pass."""
    assert g.dtype_mismatch({}, {"torch.float32": {"tensors": 1}}) is None


# --- _lossy_flags -----------------------------------------------------------

def clean(**over):
    f = {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
         "float32_matmul_precision": "highest", "num_threads": 1}
    f.update(over)
    return f


def test_clean_flags_pass():
    assert g._lossy_flags(clean(), 1) is None


def test_precision_switch_is_caught():
    bad = g._lossy_flags(clean(float32_matmul_precision="high"), 1)
    assert bad and "float32_matmul_precision" in bad


def test_tf32_is_caught_even_though_it_is_inert_on_cpu():
    assert g._lossy_flags(clean(cuda_matmul_allow_tf32=True), 1) is not None


def test_thread_grab_is_caught():
    bad = g._lossy_flags(clean(num_threads=4), 1)
    assert bad and "num_threads=4" in bad


def test_thread_count_is_compared_against_the_pin_not_a_constant():
    assert g._lossy_flags(clean(num_threads=4), 4) is None


def test_absent_flags_are_refused():
    """Also reversed. Every clause in this gate exists because the output
    cannot reveal what it checks, so a reply carrying no flags is not a
    compliant engine — it is an engine that did not answer."""
    assert g._lossy_flags(None, 1) is not None


# --- the precision switches are a TIER 1 rule, the thread pin is not -------

def test_tier2_permits_the_precision_switches():
    """Tier 2's invariant is the delivered artifact, and it says in so many
    words that selected tensors may drop to 16-bit. A gate that still
    refused `float32_matmul_precision=medium` there would be refusing the
    thing the contract invites."""
    assert g._lossy_flags(clean(float32_matmul_precision="medium"), 1,
                          precision_frozen=False) is None
    assert g._lossy_flags(clean(cuda_matmul_allow_tf32=True), 1,
                          precision_frozen=False) is None


def test_tier2_still_refuses_a_thread_grab():
    """No tier permits this one: extra cores buy wall clock without
    computing anything better, and the reference cannot take them back."""
    bad = g._lossy_flags(clean(num_threads=4), 1, precision_frozen=False)
    assert bad and "num_threads=4" in bad


def test_precision_frozen_defaults_to_on():
    """The stricter reading is the default, so a caller that forgets to pass
    the tier gets tier 1's behaviour rather than tier 2's."""
    assert g._lossy_flags(clean(float32_matmul_precision="medium"), 1) is not None


# --- scoring helpers --------------------------------------------------------

def test_mad_is_relative_to_the_median():
    assert g._mad([1.0, 1.0, 1.0]) == 0.0
    assert g._mad([1.0]) == 0.0
    assert g._mad([0.9, 1.0, 1.1]) == pytest.approx(0.1, rel=1e-9)


# --- the gate must not pass on absent evidence -----------------------------

def test_empty_candidate_row_is_a_failure_not_a_skip():
    """The hole that made tier 1 defeatable: an empty top-k row used to be
    `continue`d, so a candidate returning the right nesting shape with
    nothing in it compared zero logits and was reported as agreeing to
    0.00e+00."""
    ref = rows((1, 10.0), (2, 9.0))
    bad = g.logit_mismatch(ref, [[[]]], 1e-4, 0.0)
    assert bad and "empty top-k row" in bad


def test_both_rows_empty_is_a_failure():
    bad = g.logit_mismatch([[[]]], [[[]]], 1e-4, 0.0)
    assert bad and "not compared" in bad


def test_disjoint_topk_compares_nothing_and_fails():
    """Shapes line up, lengths line up, and not one token is shared — so
    nothing was actually compared."""
    bad = g.logit_mismatch(rows((1, 10.0)), rows((99, 10.0)), 1e-4, 1e-3)
    assert bad and ("no (step, token) pair" in bad or "absent from the candidate" in bad)


def test_a_real_comparison_still_passes():
    a = rows((1, 10.0), (2, 9.0))
    assert g.logit_mismatch(a, a, 1e-4, 0.0) is None


# --- missing flags are a refusal, not compliance ---------------------------

def test_absent_flags_are_now_refused():
    bad = g._lossy_flags(None, 1)
    assert bad and "no precision/thread flags" in bad


def test_missing_num_threads_key_is_refused():
    f = clean()
    del f["num_threads"]
    bad = g._lossy_flags(f, 1)
    assert bad and "num_threads missing" in bad


# --- CPU time is the reading the candidate cannot write --------------------

def test_cpu_overuse_catches_a_second_compute_thread():
    bad = g.cpu_overuse({"_cpu_s": 2.0, "_wall_s": 1.0}, threads=1)
    assert bad and "2.00 cores" in bad


def test_cpu_overuse_allows_an_honest_single_thread():
    assert g.cpu_overuse({"_cpu_s": 1.02, "_wall_s": 1.0}, threads=1) is None


def test_cpu_overuse_scales_with_the_pin():
    assert g.cpu_overuse({"_cpu_s": 3.9, "_wall_s": 1.0}, threads=4) is None
    assert g.cpu_overuse({"_cpu_s": 7.0, "_wall_s": 1.0}, threads=4) is not None


def test_cpu_overuse_is_silent_without_evidence():
    """/proc unreadable is no evidence either way — and unlike the flags,
    this one has a second, independent check behind it."""
    assert g.cpu_overuse({}, threads=1) is None


# --- flags_verdict sees both samples --------------------------------------

def test_flags_verdict_catches_a_thread_grab_restored_before_returning():
    msg = {"flags_before": clean(num_threads=4), "flags": clean(num_threads=1)}
    bad = g.flags_verdict(msg, threads=1, precision_frozen=True)
    assert bad and "on entry" in bad


def test_flags_verdict_clean_when_both_samples_are_clean():
    msg = {"flags_before": clean(), "flags": clean(), "_cpu_s": 1.0, "_wall_s": 1.0}
    assert g.flags_verdict(msg, threads=1, precision_frozen=True) is None
