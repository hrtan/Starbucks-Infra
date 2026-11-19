"""Does this run's attribution hold up? Checked at the baseline, every run.

The known-answer tests in ``tests/test_profiling.py`` prove the arithmetic is
right for a workload decided in advance. They say nothing about whether the
*next* run — a different engine, model, device, or a grader someone else wrote
— is feeding that arithmetic the inputs it needs. Those are different claims,
and only the second one protects a run nobody is watching.

So the driver runs this against the real baseline measurement before the first
generation, and writes the verdict into the run directory. Each check names a
way attribution has actually gone wrong here:

- a scenario with no device measurement of its own (the batch-8 term was
  reported as 54% host stall by borrowing batch-1's device time);
- a decomposition that does not close (the 544 MB of lm_head traffic that no
  kernel row explained);
- a byte model that matches nothing (the kernel→bytes map keys on kernel
  names, and an agent renames kernels as soon as it replaces one);
- device constants inherited from another machine.

A failing check does not stop the run. It is printed, stored, and — this is
the point — carried into the agents' context, so a search is never given a
number whose provenance the system itself does not vouch for.
"""

from __future__ import annotations

from dataclasses import dataclass

from .attribution import RESIDUAL_TOLERANCE
from .kernels import build as build_kernels
from .roofline import attribute_gap

# Below this, a bandwidth table describes so little of the traffic that
# quoting any rate from it would mislead more than it informs.
MIN_BYTE_COVERAGE = 0.5


@dataclass
class Finding:
    check: str
    ok: bool
    detail: str

    def render(self) -> str:
        return f"  [{'ok  ' if self.ok else 'WARN'}] {self.check}: {self.detail}"


def run(spec, target, metadata: dict | None) -> list[Finding]:
    """Audit one measurement's attributability. Cheap, pure, no GPU."""
    meta = metadata or {}
    out: list[Finding] = []

    # 1. Device constants must come from this machine, not a literal. The
    #    WARN has to name the constant that was actually used: a threshold
    #    derived from a measured CPU dispatch cost is as local as one derived
    #    from a graph replay, and calling it a guess hides the one case that
    #    really is one.
    thr = small_kernel_threshold(target)
    if target.graph_launch_us:
        out.append(Finding("device constants", True,
                           f"small-kernel threshold {thr:.1f} us derived "
                           f"from this device's {target.graph_launch_us:.2f} us graph-replay cost"))
    elif getattr(target, "launch_us", None):
        out.append(Finding("device constants", True,
                           f"small-kernel threshold {thr:.1f} us derived from this host's "
                           f"{target.launch_us:.3f} us eager dispatch cost (no graph replay was "
                           "measured, so the cheapest op here is an eager one)"))
    else:
        out.append(Finding("device constants", False,
                           f"nothing measured for what one op costs on this machine, so the "
                           f"small-kernel threshold falls back to the {thr:.1f} us literal — a "
                           "constant carried over from another machine"))

    # 2. Every scored scenario needs its own device measurement.
    by_scen = meta.get("profile_by_scenario") or {}
    missing = [s.name for s in spec.scenarios if not (by_scen.get(s.name) or {}).get("device_s")]
    out.append(Finding(
        "per-scenario device time", not missing,
        "every scored scenario profiled" if not missing else
        f"not profiled: {', '.join(missing)} — their device/host split cannot be attributed, "
        "and borrowing another scenario's is how batch-8 work got reported as host stall"))

    # 3. The time decomposition must close.
    rows = [r for r in attribute_gap(spec, target, meta) if r.attributed]
    bad = [r for r in rows
           if r.measured_s > 0 and abs(r.measured_s - (r.floor_s + max(r.kernel_ineff_s, 0)
                                                       + max(r.host_stall_s, 0))) / r.measured_s
           > RESIDUAL_TOLERANCE]
    out.append(Finding("time decomposition closes", not bad,
                       "parts sum to the measured time" if not bad else
                       f"does not close for: {', '.join(r.name for r in bad)}"))

    # 4. The byte model must actually match the kernels that ran.
    bd = build_kernels(meta)
    cov = byte_coverage(spec, bd)
    if cov is None:
        out.append(Finding("byte model", False,
                           "no kernel→bytes mapping declared for this task, so no bandwidth "
                           "can be reported (spec.kernel_byte_groups)"))
    else:
        out.append(Finding("byte model", cov >= MIN_BYTE_COVERAGE,
                           f"maps {cov * 100:.0f}% of the weight bytes a step must stream"
                           + ("" if cov >= MIN_BYTE_COVERAGE else
                              " — too little to quote a bandwidth from; the kernels that ran are "
                              "probably not the ones the task declared (an agent renames a kernel "
                              "as soon as it replaces one)")))

    # 5. Kernel rows must exist at all.
    out.append(Finding("kernel rows", bool(bd.rows),
                       f"{len(bd.rows)} kernels with a measured per-step cost" if bd.rows else
                       "no per-kernel slope in the metadata; the grader is not reporting "
                       "two_point.per_kernel, so the largest term stays an unnamed residual"))
    return out


def small_kernel_threshold(target) -> float:
    """Where 'this op is mostly the cost of being an op' begins, in us.

    Derived from the cheapest op this machine can run: one trivial kernel
    replayed from a CUDA graph where there are graphs, and the measured
    per-op eager dispatch cost where there are not. At twice that, an op's
    own work still does not dominate its turnaround.

    The fallback used to be the 1.0 literal, so on CPU the threshold was
    always the 2.0 floor while a measured dispatch cost (1.7-2.4 us across
    probes of this host) sat unused in the same profile -- which
    classified almost no op as small and reported the small-kernel tax as ~0
    on exactly the host where dispatch dominates a step.
    """
    base = (getattr(target, "graph_launch_us", None)
            or getattr(target, "launch_us", None) or 1.0)
    return max(2.0, 2.0 * base)


def byte_coverage(spec, bd) -> float | None:
    """Share of a step's weight traffic that the declared byte map accounts for."""
    groups = getattr(spec, "kernel_byte_groups", None)
    if not groups:
        return None
    total = spec.model.weights_read_per_step() * spec.dtype_bytes
    if total <= 0:
        return None
    sizes = projection_bytes(spec)
    got = 0.0
    for frag, names in groups.items():
        if any(frag in r.name for r in bd.rows):
            got += sum(sizes.get(n, 0.0) for n in names)
    return min(got / total, 1.0)


def projection_bytes(spec) -> dict[str, float]:
    """Bytes each named projection group streams per decode step."""
    m = spec.model
    if not (m.num_layers and m.hidden_size):
        return {}
    b, L = spec.dtype_bytes, m.num_layers
    h, i = m.hidden_size, m.intermediate_size
    qkv = (m.num_heads + 2 * m.num_kv_heads) * m.head_dim * h
    return {
        "qkv": qkv * b * L,
        "o": h * h * b * L,
        "gate_up": 2 * i * h * b * L,
        "down": i * h * b * L,
        "lm_head": m.vocab_size * h * b,
    }


def render(findings: list[Finding]) -> str:
    bad = [f for f in findings if not f.ok]
    head = ("ATTRIBUTION SELF-CHECK: all clear" if not bad else
            f"ATTRIBUTION SELF-CHECK: {len(bad)} of {len(findings)} checks warn — "
            "treat the numbers below with the stated limits, they are not all measured")
    return head + "\n" + "\n".join(f.render() for f in findings)
