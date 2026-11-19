"""Closed attribution: a decomposition that cannot quietly lose its remainder.

Three separate wrong numbers were shipped to the search before this module
existed, and all three were the same mistake — a quantity nobody had measured
was absorbed into a bucket that did have a name:

- host stall was computed as ``measured x (1 - device/wall)`` where the ratio
  came from a *profiled* run, so torch.profiler's own overhead was reported as
  the engine's host stall (56% claimed, 10% real);
- a kernel's per-step cost was its total divided by a guessed call count, so
  prefill-only kernels were charged to every decode step;
- a bandwidth table listed two kernel families as if that were all of them,
  while 28% of the bytes the model must stream had no row at all.

None of these would have survived a conservation check. So the rule here is
mechanical rather than advisory:

1. **A decomposition states its own total.** Parts never define the whole.
2. **The residual is always computed and always rendered** once it exceeds a
   few percent. An unexplained remainder is a finding, not an embarrassment.
3. **Every term records where it was measured.** Subtracting two numbers from
   different measurement regimes is the specific move that produced the first
   bug, so the regime travels with the number and ``check()`` refuses to mix.
4. **Coverage is reported with the result.** "Two families at 43% and 69%"
   means something different when they are 72% of the traffic than when they
   are all of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Below this share, a residual is reported but not treated as a problem.
RESIDUAL_TOLERANCE = 0.03


@dataclass(frozen=True)
class Term:
    """One named part of a measured whole.

    ``regime`` names the measurement it came from ("scored", "profiled",
    "analytic"). Terms from different regimes may be presented together but
    may not be silently subtracted from one another.
    """

    name: str
    value: float
    regime: str
    note: str = ""


@dataclass
class Decomposition:
    """A total, the parts claimed against it, and what is left over."""

    what: str
    total: float
    total_regime: str
    unit: str = "s"
    terms: list[Term] = field(default_factory=list)
    scale: float = 1e3            # display multiplier (s -> ms by default)
    unit_label: str = "ms"

    def add(self, name: str, value: float, regime: str, note: str = "") -> None:
        self.terms.append(Term(name, value, regime, note))

    @property
    def claimed(self) -> float:
        return sum(t.value for t in self.terms)

    @property
    def residual(self) -> float:
        return self.total - self.claimed

    @property
    def coverage(self) -> float:
        return (self.claimed / self.total) if self.total else 0.0

    def check(self) -> list[str]:
        """Problems a reader must be told about, in plain words."""
        out = []
        if self.total <= 0:
            return [f"{self.what}: no total to attribute against"]
        if abs(self.residual) / self.total > RESIDUAL_TOLERANCE:
            out.append(
                f"{self.what}: {abs(self.residual) * self.scale:.1f} {self.unit_label} "
                f"({abs(self.residual) / self.total * 100:.0f}%) is "
                f"{'unaccounted' if self.residual > 0 else 'over-claimed'}"
            )
        if any(t.value < 0 for t in self.terms):
            out.append(f"{self.what}: a term is negative, so the parts are not disjoint")
        regimes = {t.regime for t in self.terms} | {self.total_regime}
        if len(regimes) > 1:
            out.append(
                f"{self.what}: terms mix measurement regimes ({', '.join(sorted(regimes))}) "
                "— defensible only when each term is measured, not derived by subtraction"
            )
        return out

    def render(self, indent: str = "") -> str:
        if self.total <= 0:
            return ""
        lines = [f"{indent}{self.what}: {self.total * self.scale:.1f} {self.unit_label} total"]
        for t in sorted(self.terms, key=lambda x: -x.value):
            lines.append(
                f"{indent}  {t.value * self.scale:8.1f} {self.unit_label} "
                f"({t.value / self.total * 100:3.0f}%)  {t.name}"
                + (f"  [{t.note}]" if t.note else "")
            )
        if abs(self.residual) / self.total > RESIDUAL_TOLERANCE:
            lines.append(
                f"{indent}  {self.residual * self.scale:8.1f} {self.unit_label} "
                f"({self.residual / self.total * 100:3.0f}%)  UNATTRIBUTED — not measured by "
                "anything above, so it is not yet a target"
            )
        lines.append(f"{indent}  (coverage {self.coverage * 100:.0f}%; "
                     f"total measured in the '{self.total_regime}' regime)")
        return "\n".join(lines)


def coverage_note(what: str, attributed: float, expected: float, unit: str = "MB") -> str:
    """One line stating how much of a known whole a table actually covers."""
    if expected <= 0:
        return ""
    frac = attributed / expected
    if frac > 1 - RESIDUAL_TOLERANCE:
        return f"  (covers {frac * 100:.0f}% of {what})"
    return (f"  (covers {attributed:.0f} of {expected:.0f} {unit} = {frac * 100:.0f}% of {what}; "
            f"the remaining {expected - attributed:.0f} {unit} has no row here and is NOT "
            "explained by the rows above)")
