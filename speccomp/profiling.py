"""The two-point profiler, extracted so it can be run against a known answer.

The graders used to carry this logic inline, which meant the only way to
exercise it was to run a real engine on a real GPU and believe whatever came
out. That is how a profiler-inflated wall clock was reported as engine host
stall for four generations. An instrument nobody can point at a known answer
is not an instrument, it is a rumour.

``two_point`` takes any ``generate(n_tokens)`` callable, profiles it at two
token counts, and returns per-step costs by slope — so a fixed cost (prefill,
setup) cancels exactly instead of being divided into the steps. The same
function serves the real graders and ``tests/test_profiling.py``, which drives
it with a synthetic workload whose per-step kernel count, duration and byte
volume are chosen in advance.

What this module does NOT claim: that device time measured under a profiler
equals device time without one. It does claim that kernel *durations* are
stable under profiling while wall clocks are not, which is why callers are
given both and told to take wall from the scored run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Run:
    tokens: int
    launches: int
    device_s: float
    wall_s: float
    kernels: dict[str, list] = field(default_factory=dict)   # name -> [us_total, count]


@dataclass
class TwoPoint:
    """Steady-state per-step costs, with the fixed cost separated by slope."""

    low: Run
    high: Run
    step_device_s: float
    step_wall_s: float
    step_launches: float
    fixed_device_s: float
    fixed_wall_s: float
    per_kernel: list[dict] = field(default_factory=list)

    @property
    def steady_busy_frac(self) -> float | None:
        return (self.step_device_s / self.step_wall_s) if self.step_wall_s > 0 else None

    def to_dict(self) -> dict:
        return {
            str(self.low.tokens): {"tokens": self.low.tokens, "launches": self.low.launches,
                                   "device_s": self.low.device_s, "wall_s": self.low.wall_s},
            str(self.high.tokens): {"tokens": self.high.tokens, "launches": self.high.launches,
                                    "device_s": self.high.device_s, "wall_s": self.high.wall_s},
            "per_step": {
                "device_s": self.step_device_s,
                "wall_s": self.step_wall_s,
                "launches": self.step_launches,
                "steady_busy_frac": self.steady_busy_frac,
                "fixed_wall_s": self.fixed_wall_s,
                "fixed_device_s": self.fixed_device_s,
            },
            "per_kernel": self.per_kernel,
        }


def slope(low: Run, high: Run, limit: int = 40) -> TwoPoint:
    """Per-step costs as the slope between two token counts.

    A quantity measured at two points has a slope and an intercept. The slope
    is what one more generated token costs; the intercept is everything that
    happens once. Dividing a total by a count conflates them, which is how
    prefill-only kernels end up charged to every decode step.
    """
    dn = high.tokens - low.tokens
    if dn <= 0:
        raise ValueError("the two profiled runs must differ in token count")
    step_device = (high.device_s - low.device_s) / dn
    step_wall = (high.wall_s - low.wall_s) / dn
    step_launch = (high.launches - low.launches) / dn

    per_kernel = []
    for name in set(low.kernels) | set(high.kernels):
        d0, c0 = low.kernels.get(name, [0.0, 0])
        d1, c1 = high.kernels.get(name, [0.0, 0])
        us = (d1 - d0) / dn
        calls = (c1 - c0) / dn
        if us <= 0.5 and calls <= 0.01:
            continue                       # fixed-cost only, or noise
        per_kernel.append({
            "name": name, "us_per_step": us, "calls_per_step": calls,
            "us_per_call": (us / calls) if calls > 0 else 0.0,
            "prefill_us": d0 - low.tokens * us,
        })
    per_kernel.sort(key=lambda r: -r["us_per_step"])

    return TwoPoint(
        low=low, high=high,
        step_device_s=step_device, step_wall_s=step_wall, step_launches=step_launch,
        fixed_device_s=low.device_s - low.tokens * step_device,
        fixed_wall_s=low.wall_s - low.tokens * step_wall,
        per_kernel=per_kernel[:limit],
    )


def two_point(profiled_run: Callable[[int], Run], n: int, n2: int) -> TwoPoint:
    """Profile at ``n`` and ``n2`` tokens and return the slope."""
    return slope(profiled_run(n), profiled_run(max(n2, n + 1)))
