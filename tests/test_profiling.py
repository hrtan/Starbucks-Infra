"""Known-answer tests for the two-point profiler and the attribution built on it.

Closure (``attribution.Decomposition``) proves the parts add up. It does not
prove they are the *right* parts: a term can carry the correct number under
the wrong name, or two errors can cancel. The only way to show the instrument
reads true is to point it at a workload whose answer was decided in advance
and check that it recovers it.

So each test here constructs a synthetic "engine" with a chosen fixed cost, a
chosen per-step cost, a chosen kernel mix, and (where relevant) a chosen byte
volume, then asserts the pipeline reports those numbers and not others. The
three production bugs this file would have caught, had it existed first:

- per-step cost taken as total/count, so a prefill-only kernel was charged to
  every decode step (``test_recovers_per_step_cost_with_a_large_fixed_cost``);
- a profiled wall clock used as if it were the scored one
  (``test_profiled_wall_is_not_taken_for_scored_wall``);
- a bandwidth table that listed some kernel families as though they were all
  of them (``test_bandwidth_coverage_is_reported_when_families_are_missing``).
"""

from __future__ import annotations

import pytest

from speccomp import kernels as kern
from speccomp.profiling import Run, slope, two_point


def synthetic(fixed_device, fixed_wall, step_device, step_wall,
              per_step_kernels, fixed_kernels=None):
    """A profiled_run whose answer is decided here, not measured.

    ``per_step_kernels`` maps a kernel name to (microseconds, calls) per step;
    ``fixed_kernels`` to the same but charged once per run.
    """
    fixed_kernels = fixed_kernels or {}

    def run(tokens: int) -> Run:
        kernels: dict[str, list] = {}
        for name, (us, calls) in per_step_kernels.items():
            kernels[name] = [us * tokens, calls * tokens]
        for name, (us, calls) in fixed_kernels.items():
            k = kernels.setdefault(name, [0.0, 0])
            k[0] += us
            k[1] += calls
        launches = sum(int(c) for _, c in kernels.values())
        return Run(tokens=tokens, launches=launches,
                   device_s=fixed_device + tokens * step_device,
                   wall_s=fixed_wall + tokens * step_wall,
                   kernels=kernels)

    return run


def test_recovers_per_step_cost_with_a_large_fixed_cost():
    """Prefill is 20x one step here; total/count would be wrong by ~2x."""
    run = synthetic(fixed_device=0.020, fixed_wall=0.030,
                    step_device=0.001, step_wall=0.0012,
                    per_step_kernels={"decode_gemv": (600.0, 3), "decode_norm": (400.0, 24)},
                    fixed_kernels={"prefill_gemm": (18000.0, 24)})
    tp = two_point(run, 16, 64)

    assert tp.step_device_s == pytest.approx(0.001)
    assert tp.step_wall_s == pytest.approx(0.0012)
    assert tp.fixed_device_s == pytest.approx(0.020)
    assert tp.fixed_wall_s == pytest.approx(0.030)
    assert tp.step_launches == pytest.approx(27)

    by = {r["name"]: r for r in tp.per_kernel}
    assert by["decode_gemv"]["us_per_step"] == pytest.approx(600.0)
    assert by["decode_norm"]["calls_per_step"] == pytest.approx(24)
    # The naive estimate for a prefill kernel at 16 tokens would be 1125 us/step.
    assert "prefill_gemm" not in by


def test_profiled_wall_is_not_taken_for_scored_wall():
    """The profiler doubles host time here while device time is unchanged.

    Attribution must use the scored wall clock, so host stall comes out as the
    truth (10%) rather than the profiled artefact (55%).
    """
    from speccomp.roofline import attribute_gap
    from tests.test_speccomp import _spec, _target

    spec, target = _spec(), _target()
    s = spec.scenarios[0]
    run = synthetic(fixed_device=0.0, fixed_wall=0.0,
                    step_device=0.0009, step_wall=0.0020,   # profiled wall is inflated
                    per_step_kernels={"gemv": (900.0, 1)})
    tp = two_point(run, 16, 64)
    assert tp.steady_busy_frac == pytest.approx(0.45)       # what the profile says

    scored_step = 0.001                                      # what the clean run says
    meta = {
        "scenarios": {s.name: {"cand_s": scored_step * s.max_new_tokens,
                               "max_new_tokens": s.max_new_tokens}},
        "objectives": {},
        "profile_by_scenario": {s.name: {"device_s": tp.step_device_s, "fixed_device_s": 0.0}},
    }
    (row,) = [r for r in attribute_gap(spec, target, meta) if r.name == s.name]
    assert row.shares["host"] == pytest.approx(0.10, abs=1e-6)


def test_small_kernel_tax_matches_the_planted_one():
    """140 kernels of 2 us planted; the tax must read 280 us, not the total."""
    run = synthetic(fixed_device=0.0, fixed_wall=0.0,
                    step_device=0.001, step_wall=0.001,
                    per_step_kernels={"tiny_a": (160.0, 80), "tiny_b": (120.0, 60),
                                      "big_gemv": (720.0, 3)})
    tp = two_point(run, 16, 64)
    bd = kern.build({"diagnostics": {"two_point": tp.to_dict()}})

    assert bd.small_calls == pytest.approx(140)
    assert bd.small_tax_us == pytest.approx(280.0)
    assert [r.name for r in bd.small] == ["tiny_a", "tiny_b"] or \
           sorted(r.name for r in bd.small) == ["tiny_a", "tiny_b"]
    # Fusing 140 calls down to 24 leaves 24 units of the same unit cost.
    assert bd.fusion_headroom_us(24) == pytest.approx(280.0 - 24 * 2.0)


def test_bandwidth_recovers_a_planted_rate():
    """A kernel moving 600 MB in 300 us is 2.00 TB/s and nothing else."""
    run = synthetic(fixed_device=0.0, fixed_wall=0.0,
                    step_device=0.0003, step_wall=0.0003,
                    per_step_kernels={"planted_gemv": (300.0, 1)})
    tp = two_point(run, 16, 64)
    bd = kern.build({"diagnostics": {"two_point": tp.to_dict()}})
    text = kern.bandwidth_table(bd, {"planted_gemv": 600e6}, ceiling_gbps=4000.0,
                                total_bytes=600e6)
    assert "2.00 TB/s" in text
    assert "50%" in text                      # 2.00 of the 4.00 TB/s ceiling
    assert "NOT" not in text                  # full coverage, so no warning


def test_bandwidth_coverage_is_reported_when_families_are_missing():
    """Listing 600 of 1000 MB must say so, not read as a complete account."""
    run = synthetic(fixed_device=0.0, fixed_wall=0.0,
                    step_device=0.0003, step_wall=0.0003,
                    per_step_kernels={"planted_gemv": (300.0, 1)})
    tp = two_point(run, 16, 64)
    bd = kern.build({"diagnostics": {"two_point": tp.to_dict()}})
    text = kern.bandwidth_table(bd, {"planted_gemv": 600e6}, ceiling_gbps=4000.0,
                                total_bytes=1000e6)
    assert "60%" in text and "400" in text and "NOT" in text


def test_slope_rejects_two_runs_at_the_same_length():
    with pytest.raises(ValueError):
        slope(Run(16, 0, 0.0, 0.0), Run(16, 0, 0.0, 0.0))
