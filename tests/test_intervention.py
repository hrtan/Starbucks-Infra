"""Known-answer tests for intervention validation.

The claim being tested is not "the numbers add up" (closure covers that) nor
"the instrument reads true" (the synthetic profiler tests cover that). It is
the one neither can reach: that a term carries the right number under the
right *name*. So each case here plants a change whose true cause is known, and
asserts the verdict identifies it — including the cases where the attribution
is wrong, because a validator that can only say "confirmed" validates nothing.
"""

from __future__ import annotations

import pytest

from speccomp.intervention import Record, check, match_term
from tests.test_speccomp import _spec, _target


# The synthetic model in `_spec()` streams ~2.0 ms of weights per step against
# `_target()`'s 1 TB/s, so a step must cost more than that to have anything
# above the floor to attribute. Numbers below are per-step seconds.
STEP_FLOOR_S = 0.002


def meta(scenario, cand_s, step_device_s, small_calls, max_new_tokens, unit_us=2.0):
    """A measurement with a chosen device/host split and small-kernel count.

    ``small_calls`` tiny kernels of ``unit_us`` each: fusion lowers the count,
    it does not shrink the unit, so both states stay below the threshold and
    the term is comparable across them.
    """
    small_tax_us = small_calls * unit_us
    return {
        "scenarios": {scenario: {"cand_s": cand_s, "max_new_tokens": max_new_tokens}},
        "objectives": {},
        "profile_by_scenario": {scenario: {"device_s": step_device_s, "fixed_device_s": 0.0}},
        "diagnostics": {"two_point": {
            "per_step": {"device_s": step_device_s, "wall_s": step_device_s, "launches": 100},
            "per_kernel": [
                {"name": "tiny", "us_per_step": small_tax_us, "calls_per_step": small_calls,
                 "us_per_call": unit_us},
                {"name": "gemv2T", "us_per_step": 500.0, "calls_per_step": 24.0,
                 "us_per_call": 20.8},
            ],
        }},
    }


FUSION = {"target_bottleneck": "small-kernel tax", "summary": "fuse the elementwise kernels",
          "mechanism": "one megakernel per layer", "operations": [{"layer": "kernel",
          "component": "rmsnorm", "action": "fuse"}]}
SCHED = {"target_bottleneck": "host stall", "summary": "collapse the scheduler round trip",
         "mechanism": "no per-step host decision", "operations": [{"layer": "scheduler",
         "component": "step_loop", "action": "reorder"}]}


def test_confirms_when_the_targeted_term_is_what_moved():
    spec, target = _spec(), _target()
    s = spec.scenarios[0]
    n = s.max_new_tokens
    # Small-kernel tax falls from 300 to 60 us/step; nothing else changes.
    before = meta(s.name, 0.0030 * n, 0.0026, 140, n)
    after = meta(s.name, 0.0027 * n, 0.0023, 24, n)
    (c,) = check(spec, target, before, after, FUSION)
    assert c.targeted == "small-kernel tax"
    assert c.verdict == "confirmed"
    assert c.targeted_delta_s < 0


def test_flags_mislocation_when_a_different_term_moved():
    """The hypothesis claimed host stall; the device time is what fell."""
    spec, target = _spec(), _target()
    s = spec.scenarios[0]
    n = s.max_new_tokens
    before = meta(s.name, 0.0030 * n, 0.0026, 100, n)
    after = meta(s.name, 0.0028 * n, 0.0024, 100, n)   # host stall unchanged at 0.4 ms/step
    (c,) = check(spec, target, before, after, SCHED)
    assert c.targeted == "host stall"
    assert c.verdict == "mislocated"
    assert abs(c.other_delta_s) > abs(c.targeted_delta_s)


def test_reports_no_effect_rather_than_crediting_noise():
    spec, target = _spec(), _target()
    s = spec.scenarios[0]
    n = s.max_new_tokens
    before = meta(s.name, 0.0030 * n, 0.0026, 100, n)
    after = meta(s.name, 0.0030015 * n, 0.0026, 100, n)
    (c,) = check(spec, target, before, after, FUSION)
    assert c.verdict == "no effect"


def test_unmatched_hypothesis_is_not_counted_as_evidence():
    """A gap in the alias table must not masquerade as a failed attribution."""
    spec, target = _spec(), _target()
    s = spec.scenarios[0]
    n = s.max_new_tokens
    before = meta(s.name, 0.0030 * n, 0.0026, 100, n)
    after = meta(s.name, 0.0026 * n, 0.0022, 100, n)
    weird = {"target_bottleneck": "quantum flux", "summary": "", "mechanism": "",
             "operations": []}
    (c,) = check(spec, target, before, after, weird)
    assert c.verdict == "unmatched" and c.targeted is None


def test_match_term_prefers_the_best_overlap_and_refuses_a_tie_with_nothing():
    avail = ["host stall", "small-kernel tax", "weight streaming", "attention"]
    assert match_term(FUSION, avail) == "small-kernel tax"
    assert match_term(SCHED, avail) == "host stall"
    assert match_term({"target_bottleneck": "", "operations": []}, avail) is None
    # A term the attribution does not have is never returned.
    assert match_term(FUSION, ["host stall"]) is None


def test_record_reports_the_hit_rate_and_warns_when_it_is_poor():
    rec = Record()
    spec, target = _spec(), _target()
    s = spec.scenarios[0]
    n = s.max_new_tokens
    rec.add(check(spec, target, meta(s.name, 0.0030 * n, 0.0026, 140, n),
                  meta(s.name, 0.0027 * n, 0.0023, 24, n), FUSION))
    for _ in range(2):
        rec.add(check(spec, target, meta(s.name, 0.0030 * n, 0.0026, 100, n),
                      meta(s.name, 0.0028 * n, 0.0024, 100, n), SCHED))
    text = rec.render()
    assert rec.tally()["confirmed"] == 1 and rec.tally()["mislocated"] == 2
    assert "33%" in text
    assert "hypotheses, not" in text        # the warning fires under 50%
    assert "where it has been wrong" in text
