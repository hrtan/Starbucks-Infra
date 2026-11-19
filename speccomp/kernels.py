"""Kernel-level attribution: what the device microseconds are actually spent on.

``roofline.attribute_gap`` answers "how much of the step is above the floor".
That leaves the largest term as one undifferentiated bucket called "kernel
inefficiency", which is not something an agent can act on. This module splits
that bucket.

Every number here comes from the per-kernel two-point slope the grader
measures: a kernel's cost is ``(device_at_n2 - device_at_n1) / (n2 - n1)``, so
prefill cancels exactly and each kernel's steady-state per-step cost is
measured rather than inferred from how often it happens to be called.

Two facts drive the decomposition:

- **A kernel has a floor price.** Below roughly 2.5 us on this class of device
  a kernel's duration is dominated by starting it, not by the bytes it moves.
  A decode step that runs 140 such kernels pays that price 140 times no matter
  how little each one does, and the only fix is fusion. This is reported as
  the *small-kernel tax* and is measured without needing to know what any
  kernel does.
- **A weight-streaming kernel can be compared to the memory system.** Given
  the bytes a kernel family must move, its achieved bandwidth says how much of
  the device's measured GEMV ceiling it reaches. When two families in the same
  engine move comparable data at different rates, the slower one has a
  concrete, local target: the faster one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .attribution import coverage_note

# Below this, a kernel's duration is mostly the cost of being a kernel.
SMALL_KERNEL_US = 2.6


@dataclass
class KernelRow:
    name: str
    us_per_step: float
    calls_per_step: float
    us_per_call: float
    bytes_per_step: float | None = None      # when the caller can attribute it

    @property
    def achieved_gbps(self) -> float | None:
        if not self.bytes_per_step or self.us_per_step <= 0:
            return None
        return self.bytes_per_step / (self.us_per_step * 1e-6) / 1e9

    def short(self, width: int = 54) -> str:
        n = self.name
        # A demangled C++ name leads with its return type and often an
        # anonymous namespace; cutting at "(" left only "void " of
        # `void (anonymous namespace)::gdn_decode_post_conv_mtp_kernel<...>`.
        for lead in ("void ", "(anonymous namespace)::"):
            if n.startswith(lead):
                n = n[len(lead):]
        # cuBLAS/CUTLASS template names are mostly template arguments.
        for cut in ("<", "("):
            if cut in n:
                n = n.split(cut)[0]
        return n[:width]


@dataclass
class KernelBreakdown:
    rows: list[KernelRow] = field(default_factory=list)
    device_us_per_step: float = 0.0
    launches_per_step: float = 0.0

    small_us: float = SMALL_KERNEL_US

    @property
    def small(self) -> list[KernelRow]:
        return [r for r in self.rows if 0 < r.us_per_call < self.small_us]

    @property
    def small_tax_us(self) -> float:
        return sum(r.us_per_step for r in self.small)

    @property
    def small_calls(self) -> float:
        return sum(r.calls_per_step for r in self.small)

    def fusion_headroom_us(self, target_calls_per_step: float) -> float:
        """What the small-kernel tax would fall to if those calls were fused
        down to ``target_calls_per_step`` kernels of the same unit cost."""
        if not self.small or self.small_calls <= target_calls_per_step:
            return 0.0
        unit = self.small_tax_us / self.small_calls
        return self.small_tax_us - target_calls_per_step * unit


def build(metadata: dict | None, scenario: str | None = None) -> KernelBreakdown:
    meta = metadata or {}
    diag = meta.get("diagnostics") or {}
    two = diag.get("two_point") or {}
    rows = [
        KernelRow(
            name=r["name"],
            us_per_step=float(r["us_per_step"]),
            calls_per_step=float(r["calls_per_step"]),
            us_per_call=float(r["us_per_call"]),
        )
        for r in (two.get("per_kernel") or [])
        if float(r["us_per_step"]) > 0
    ]
    ps = two.get("per_step") or {}
    return KernelBreakdown(
        rows=rows,
        device_us_per_step=float(ps.get("device_s") or 0.0) * 1e6,
        launches_per_step=float(ps.get("launches") or 0.0),
    )


def render(bd: KernelBreakdown, limit: int = 12, layers: int | None = None,
           small_us: float | None = None) -> str:
    if small_us:
        bd.small_us = small_us
    if not bd.rows:
        return ""
    out = [
        f"per decode step: {bd.device_us_per_step:.0f} us on device across "
        f"{bd.launches_per_step:.0f} kernels (prefill removed by two-point slope)",
        f"{'us/step':>8} {'calls':>7} {'us/call':>8}  kernel",
    ]
    for r in bd.rows[:limit]:
        out.append(f"{r.us_per_step:8.0f} {r.calls_per_step:7.1f} {r.us_per_call:8.1f}  {r.short()}")
    rest = bd.rows[limit:]
    if rest:
        out.append(f"{sum(r.us_per_step for r in rest):8.0f} {sum(r.calls_per_step for r in rest):7.1f}"
                   f" {'':8}  ... {len(rest)} more")

    if bd.small:
        share = bd.small_tax_us / bd.device_us_per_step * 100 if bd.device_us_per_step else 0
        line = (f"small-kernel tax: {bd.small_calls:.0f} kernels/step under {bd.small_us:.1f} us cost "
                f"{bd.small_tax_us:.0f} us/step ({share:.0f}% of device time)")
        if layers:
            saved = bd.fusion_headroom_us(float(layers))
            line += (f"; fusing them to one per layer ({layers}) would leave "
                     f"{bd.small_tax_us - saved:.0f} us, saving ~{saved:.0f} us/step")
        out.append(line)
        out.append("  (a kernel under a few microseconds is paying mostly for being a kernel; "
                   "its bytes are not the problem, its count is)")
    return "\n".join(out)


def _rate(gbps: float) -> str:
    """A bandwidth in the unit that keeps its digits.

    TB/s was hardcoded here, which is the right unit for an HBM device and
    unreadable anywhere else: a CPU ceiling of ~11 GB/s printed as "0.01
    TB/s", and every kernel under it as "0.00 TB/s", so the whole table said
    zero. The number decides the unit.
    """
    return f"{gbps / 1000:.2f} TB/s" if gbps >= 1000 else f"{gbps:.1f} GB/s"


def bandwidth_table(bd: KernelBreakdown, attributed: dict[str, float],
                    ceiling_gbps: float | None, total_bytes: float | None = None,
                    sm_count: int | None = None) -> str:
    """Achieved bandwidth for kernel families whose byte volume the caller knows.

    ``attributed`` maps a substring of the kernel name to the bytes that family
    must move per step. Families left out are simply not reported — guessing a
    byte count would turn an unknown into a wrong number.
    """
    if not attributed or not ceiling_gbps:
        return ""
    out = []
    for frag, byts in attributed.items():
        row = next((r for r in bd.rows if frag in r.name), None)
        if row is None or row.us_per_step <= 0:
            continue
        got = byts / (row.us_per_step * 1e-6) / 1e9
        floor_us = byts / (ceiling_gbps * 1e9) * 1e6
        line = (f"  {row.short(40):40s} {byts / 1e6:7.0f} MB/step in {row.us_per_step:5.0f} us "
                f"= {_rate(got)} ({got / ceiling_gbps * 100:3.0f}% of the "
                f"{_rate(ceiling_gbps)} a GEMV sustains; floor {floor_us:.0f} us)")
        # How much data one launch gives each SM to keep in flight. Bandwidth is
        # bytes-in-flight over latency, so a launch whose whole per-SM working
        # set is a few tens of KB cannot reach a rate that needs that much
        # outstanding at every instant -- it finishes before the pipe fills.
        if sm_count and row.calls_per_step > 0:
            per_sm_kb = byts / row.calls_per_step / sm_count / 1024
            line += f"\n  {'':40s} {per_sm_kb:7.0f} KB per SM per launch"
        out.append(line)
    if not out:
        return ""
    tail = ("\n  (when two families here differ, the slower one's target is the faster one, "
            "measured on this same device in this same step)")
    # Say what fraction of the traffic these rows explain. Listing two families
    # without this line reads as a complete account when it may be 72% of one.
    if total_bytes:
        got = sum(b for f, b in attributed.items() if any(f in r.name for r in bd.rows))
        tail = "\n" + coverage_note("the weight bytes a step must stream",
                                    got / 1e6, total_bytes / 1e6) + tail
    return "weight-streaming kernels against the memory system:\n" + "\n".join(out) + tail
