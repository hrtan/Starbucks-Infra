"""Roofline: an analytical floor for each scenario, and when to stop compiling.

For an autoregressive decoder each step must at least stream every weight it
multiplies (memory floor) and perform 2 FLOPs per parameter per row (compute
floor); prefill is one large GEMM pass over the prompt. The floor for a
scenario is prefill + max_new_tokens x max(memory, compute) per step, using the
*measured* bandwidth and GEMM rate from the TargetProfile. ``fraction`` is
floor / measured time: 1.0 would be a perfect engine.

The same numbers give the stopping rule: a specialising compiler should stop
once every scenario is close to its floor (further search cannot pay), or when
the search plateaus.
"""

from __future__ import annotations

from dataclasses import dataclass

from .spec import ScenarioFacts, SpecializationSpec
from .target import TargetProfile


@dataclass
class ScenarioFloor:
    name: str
    prefill_s: float
    decode_step_s: float
    total_s: float
    bound: str  # "memory" | "compute"


def scenario_floor(spec: SpecializationSpec, target: TargetProfile,
                   s: ScenarioFacts) -> ScenarioFloor | None:
    """The analytical floor for one scenario, or None if the device was never
    measured.

    None rather than a default. The defaults used to be 1000 GB/s and 10
    TFLOP/s, which on a machine with no accelerator produced a complete,
    confident floor for a device that does not exist -- and that floor fed
    `min_roofline_fraction` in progress.csv, the agents' prompt block, and
    the decision to stop searching. An unmeasured machine must produce no
    floor, not a plausible one.
    """
    # Everything below is a TOKEN-DECODE roofline: a prefill, then one
    # weight-streaming step per generated token. A shape that does not decode
    # tokens -- a diffusion resolution/duration/step triple -- has no such
    # decomposition, and running it through this formula would answer a
    # question nobody asked with a number that looks measured.
    if s.kind != "llm":
        return None
    # Zero model facts are not a tiny model, they are a task that declared no
    # `model_dir`: nothing was read from a checkpoint. The arithmetic below
    # would still return a floor -- 0 s -- and a zero floor reads downstream
    # as "infinitely far from optimal", which is the same class of confident
    # fiction the defaults above were removed for.
    if not spec.model.num_layers or not spec.model.total_params:
        return None
    # The decode floor is set by what a GEMV can actually sustain, not by what a
    # device-to-device copy can: no matrix-vector kernel reaches copy bandwidth,
    # so using the copy number would put the floor below anything reachable.
    if not target.decode_bw_gbps or not target.fp32_tflops:
        return None
    bw = target.decode_bw_gbps * 1e9
    flops = target.fp32_tflops * 1e12
    m = spec.model
    nbytes = spec.dtype_bytes
    weights = m.weights_read_per_step() * nbytes
    prompt = (s.prompt_len[0] + s.prompt_len[1]) / 2
    # Prefill: one pass, all prompt rows; logits only needed for the last row.
    prefill_compute = 2 * (m.total_params - m.embedding_params) * s.batch * prompt / flops
    prefill_s = max(prefill_compute, weights / bw)
    # Decode: average context over the generated span.
    ctx = prompt + s.max_new_tokens / 2
    kv = m.kv_bytes_per_token(nbytes) * ctx * s.batch
    mem_s = (weights + kv) / bw
    comp_s = 2 * m.weights_read_per_step() * s.batch / flops
    step = max(mem_s, comp_s)
    return ScenarioFloor(
        name=s.name,
        prefill_s=prefill_s,
        decode_step_s=step,
        total_s=prefill_s + s.max_new_tokens * step,
        bound="memory" if mem_s >= comp_s else "compute",
    )


@dataclass
class RooflineReport:
    floors: dict[str, ScenarioFloor]
    measured_s: dict[str, float]
    # Why `floors` is empty, decided by the caller that actually knows. There
    # is more than one reason and they are not interchangeable.
    no_floor_reason: str = ""

    def fraction(self, name: str) -> float | None:
        t = self.measured_s.get(name)
        f = self.floors.get(name)
        return (f.total_s / t) if (t and f) else None

    def min_fraction(self) -> float | None:
        fr = [self.fraction(n) for n in self.floors]
        fr = [f for f in fr if f is not None]
        return min(fr) if fr else None

    def render(self) -> str:
        if not self.floors:
            # An empty string here was rendered under the "ROOFLINE" heading
            # as a blank, which says nothing about why it is blank -- and the
            # reason matters: no floor is not "you are at the floor", it is
            # "the machine was never measured, so no floor exists to compare
            # against". `scenario_floor` returns None for exactly that case.
            why = self.no_floor_reason or "no floor could be computed"
            return (f"no floor: {why}. Speedups are still measured; distance to the "
                    "floor is not available, and no stopping rule reads it.")
        lines = []
        for name, f in self.floors.items():
            t = self.measured_s.get(name)
            frac = self.fraction(name)
            meas = f"best so far {t * 1000:.1f} ms = {frac * 100:.1f}% of floor" if t else "not measured yet"
            lines.append(
                f"{name}: floor {f.total_s * 1000:.2f} ms ({f.bound}-bound; prefill {f.prefill_s * 1000:.2f} ms + "
                f"{f.decode_step_s * 1e6:.0f} us/step); {meas}"
            )
        return "\n".join(lines)


def build_report(spec: SpecializationSpec, target: TargetProfile, best_metadata: dict | None) -> RooflineReport:
    floors = {s.name: f for s in spec.scenarios
              if (f := scenario_floor(spec, target, s)) is not None}
    measured = {}
    for name, row in ((best_metadata or {}).get("scenarios") or {}).items():
        if row.get("cand_s"):
            measured[name] = float(row["cand_s"])
    # Which reason, checked in the order `scenario_floor` rejects on. The
    # message used to assert "the probe failed" for all of them, and said so
    # on a run whose probe had succeeded and printed its bandwidth two lines
    # earlier -- the floor was missing because the task declares no model_dir.
    reason = ""
    if not floors:
        if not spec.scenarios:
            reason = "the task declares no scored workload to compute a floor for"
        elif all(s.kind != "llm" for s in spec.scenarios):
            reason = ("every scored shape is a non-token workload, and this floor is a "
                      "token-decode model (prefill plus one weight-streaming step per "
                      "generated token), so it does not apply here")
        elif not spec.model.num_layers or not spec.model.total_params:
            reason = ("the task declares no `model_dir`, so no layer count, parameter count "
                      "or hidden size was read from a checkpoint to compute a floor from")
        elif not target.decode_bw_gbps or not target.fp32_tflops:
            reason = ("this machine's bandwidth and GEMM rate were not measured "
                      "(no target probe, or the probe failed)")
        else:
            reason = "no scored scenario produced a floor"
    return RooflineReport(floors=floors, measured_s=measured, no_floor_reason=reason)


@dataclass
class GapAttribution:
    """Where a scenario's time goes, split three ways.

    ``measured = floor + kernel_inefficiency + host_stall``

    ``host_stall`` is the part of the wall clock the device spent idle waiting
    for the host, estimated from the profiled run's device-busy fraction.
    ``kernel_inefficiency`` is the device-busy time above the analytical floor:
    kernels that run, but move their bytes slower than a GEMV can.
    """

    name: str
    measured_s: float
    floor_s: float
    device_s: float
    host_stall_s: float
    kernel_ineff_s: float
    achieved_bw_gbps: float | None
    ceiling_bw_gbps: float | None
    # False when this scenario has no device measurement of its own. Borrowing
    # another scenario's per-step device time is worse than saying nothing: at
    # batch 8 it silently reattributes heavier device work as host stall.
    attributed: bool = True

    @property
    def shares(self) -> dict[str, float]:
        t = self.measured_s or 1.0
        return {
            "floor": self.floor_s / t,
            "kernel": max(self.kernel_ineff_s, 0.0) / t,
            "host": max(self.host_stall_s, 0.0) / t,
        }


def attribute_gap(
    spec: SpecializationSpec, target: TargetProfile, best_metadata: dict | None
) -> list[GapAttribution]:
    """Split each scenario's measured time into floor / kernel / host stall.

    Device time is taken from the profiled run and the wall clock from the
    *scored* run; the profiled run's own wall clock is never used. A profiler
    inflates host time roughly in proportion to how much host work there is,
    so a device/wall ratio computed inside the profiled run is biased exactly
    where the answer matters — measured here, it reported stock vLLM as 56%
    host-stalled when the scored runs put it at 10%. Kernel *device* durations
    are unaffected by profiling, so mixing the two sources is the correct move,
    not a convenience.
    """
    meta = best_metadata or {}
    obj = meta.get("objectives") or {}
    per_scenario = meta.get("profile_by_scenario") or {}
    # Results recorded before per-scenario profiling have one device number,
    # measured on the first scenario. It may only be used for that scenario.
    legacy_step_device = float(obj.get("steady_step_device_s") or 0.0)
    legacy_owner = spec.scenarios[0].name if spec.scenarios else None
    rows: list[GapAttribution] = []
    for s in spec.scenarios:
        row = ((meta.get("scenarios") or {}).get(s.name)) or {}
        measured = float(row.get("cand_s") or 0.0)
        if measured <= 0:
            continue
        f = scenario_floor(spec, target, s)
        if f is None:
            continue   # no measured device: nothing to attribute the gap against
        ps = per_scenario.get(s.name) or {}
        step_device = float(ps.get("device_s") or 0.0)
        if step_device <= 0 and s.name == legacy_owner:
            step_device = legacy_step_device
        attributed = step_device > 0
        fixed_device = float(ps.get("fixed_device_s") or 0.0)
        device = (fixed_device + s.max_new_tokens * step_device) if attributed else measured
        device = min(device, measured)   # device time cannot exceed the wall clock
        # Bytes a correct implementation must stream, over the time it took.
        weights = spec.model.weights_read_per_step() * spec.dtype_bytes
        streamed = weights * s.max_new_tokens * 1.0
        rows.append(
            GapAttribution(
                name=s.name,
                measured_s=measured,
                floor_s=f.total_s,
                device_s=device,
                host_stall_s=measured - device,
                kernel_ineff_s=device - f.total_s,
                achieved_bw_gbps=streamed / measured / 1e9,
                ceiling_bw_gbps=target.decode_bw_gbps,
                attributed=attributed,
            )
        )
    return rows


def render_attribution(rows: list[GapAttribution]) -> str:
    if not rows:
        return ""
    out = []
    for r in rows:
        sh = r.shares
        if not r.attributed:
            out.append(
                f"{r.name}: {r.measured_s * 1000:.1f} ms, floor {r.floor_s * 1000:.1f} ms "
                f"({r.floor_s / r.measured_s * 100:.0f}%) — device/host split not measured for "
                "this scenario, so the rest is not attributed"
            )
        else:
            out.append(
                f"{r.name}: {r.measured_s * 1000:.1f} ms = floor {r.floor_s * 1000:.1f} ms ({sh['floor'] * 100:.0f}%) "
                f"+ kernel inefficiency {max(r.kernel_ineff_s, 0) * 1000:.1f} ms ({sh['kernel'] * 100:.0f}%) "
                f"+ host stall {max(r.host_stall_s, 0) * 1000:.1f} ms ({sh['host'] * 100:.0f}%)"
            )
        if r.achieved_bw_gbps and r.ceiling_bw_gbps:
            out.append(
                f"    weight streaming achieves {r.achieved_bw_gbps:.0f} GB/s of the "
                f"{r.ceiling_bw_gbps:.0f} GB/s a GEMV can sustain "
                f"({r.achieved_bw_gbps / r.ceiling_bw_gbps * 100:.0f}%)"
            )
    return "\n".join(out)


def launch_diagnosis(target: TargetProfile, best_metadata: dict | None) -> str:
    """How much of a step the host's kernel launches alone account for."""
    obj = (best_metadata or {}).get("objectives") or {}
    lpt = obj.get("launches_per_token")
    busy = obj.get("device_busy_frac")
    if not lpt or not target.launch_us:
        return ""
    eager = lpt * target.launch_us / 1000
    # The graph figure is quoted only where a graph replay was actually
    # measured. `graph_launch_us or launch_us` printed the eager number a
    # second time under the label "if replayed from a CUDA graph", which on
    # CPU -- where graph_launch_us is always None -- promised a saving of
    # exactly zero from a mechanism the host does not have.
    graph = ""
    if getattr(target, "kind", "unknown") == "cuda" and target.graph_launch_us:
        graph = (f" (~{lpt * target.graph_launch_us / 1000:.2f} ms if replayed from a "
                 "CUDA graph)")
    return (
        f"~{lpt:.0f} kernel launches per generated token: ~{eager:.2f} ms/token of host launch cost in "
        f"eager mode{graph}; device busy "
        f"{(busy or 0) * 100:.0f}% of wall in the profiled run."
    )


@dataclass
class StopDecision:
    stop: bool
    reason: str


def comparable_tail(history: list[float]) -> list[float]:
    """The run of history that is on ONE scale.

    ``best_so_far`` only ever rises while the scoring rule is fixed, so a
    DECREASE in it is not a result -- it is the rule changing underneath.
    This run was rescored twice (pricing, then a per-scenario floor), and the
    plateau detector happily compared 1.681 on the raw scale against 1.502 on
    the priced one and called the difference a stall. Everything up to and
    including the last decrease belongs to a superseded scale.
    """
    start = 0
    for i in range(1, len(history)):
        if history[i] < history[i - 1]:
            start = i
    return history[start:]


def should_stop(
    report: RooflineReport,
    history: list[float],
    *,
    roofline_fraction: float,
    plateau_generations: int,
    min_gain: float,
    measured: list[bool] | None = None,
) -> StopDecision:
    """Stop at the roofline, or after a plateau of ``plateau_generations``.

    ``plateau_generations <= 0`` disables the plateau rule entirely and lets
    the generation budget be the only limit.

    ``measured`` marks, per generation, whether anything was actually graded.
    A barren generation appends an unchanged best to the history, so without
    this a stretch of them is indistinguishable from a search with no ideas
    left -- and they are opposite problems. Measured here: generations 11-14
    produced nothing because every candidate inherited one parent's
    correctness defect, and the run was stopped for "plateau" one generation
    after it escaped and improved.
    """
    frac = report.min_fraction()
    # A fraction above 1.0 says the measured engine is FASTER than the floor
    # that is supposed to bound it -- which means the floor is wrong, not
    # that the search is finished. Stopping on it is stopping on a number
    # the run has already falsified.
    #
    # Measured twice, in opposite directions. Tier 1 ended at 106% / 168%
    # because the probe's single cold GEMV understates what the engine
    # sustains with cache reuse. Tier 2 then reached 354% in two
    # generations, because it halves the bytes it streams while the floor
    # still counts them at float32 -- and the run stopped at generation 1 of
    # 20 against a `stop_at_roofline_fraction: 1.5` that had been set to
    # "effectively off". Raising the threshold again would only move the
    # same mistake further out; the floor has to disqualify itself.
    if frac is not None and frac > 1.0:
        return StopDecision(False, "")
    if frac is not None and frac >= roofline_fraction:
        return StopDecision(True, f"every scenario is at >= {roofline_fraction:.0%} of its roofline floor")
    if plateau_generations <= 0:
        return StopDecision(False, "")
    tail = comparable_tail(history)
    if measured is not None and len(measured) >= len(history):
        offset = len(history) - len(tail)
        tail = [h for h, ok in zip(tail, measured[offset:], strict=False) if ok]
    if len(tail) <= plateau_generations:
        return StopDecision(False, "")
    before, now = tail[-plateau_generations - 1], tail[-1]
    if before and now < before * (1 + min_gain):
        return StopDecision(
            True, f"plateau: best moved {before:.3f} -> {now:.3f} over {plateau_generations} "
                  "generations that each measured something"
        )
    return StopDecision(False, "")
