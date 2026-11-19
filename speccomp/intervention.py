"""Does the attribution predict what an intervention actually does?

Closure proves the parts add up. Known-answer tests prove the arithmetic reads
true on a workload decided in advance. Neither can catch the remaining failure:
a term carrying the right number under the wrong name. "287 us of small-kernel
tax" is a claim about *cause*, and the only way to test a causal claim is to
intervene and see whether the predicted thing moves.

The search already performs interventions — every executed candidate is one —
and already measures the result. So each candidate is a free experiment on the
attribution itself:

    the hypothesis names a term     -> a prediction about which term will fall
    the measurement says what fell  -> the prediction is confirmed or not

Four verdicts, each meaning something different:

``confirmed``   the targeted term fell, and the total fell by about as much.
``mislocated``  the total improved but the targeted term did not — something
                else moved, so the attribution named the wrong cause.
``diffuse``     several terms moved comparably, so they are not disjoint, or
                the change was global and the decomposition cannot resolve it.
``no effect``   nothing moved; the intervention says nothing either way.

Accumulated over a run these give the attribution its own track record, which
is reported to the agents next to the numbers. An attribution that has been
wrong four times out of five is a different object from one that has been
right, and a search deserves to know which it is being handed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .kernels import build as build_kernels
from .roofline import attribute_gap

# A term must move by at least this share of the total to count as "moved".
MOVE_THRESHOLD = 0.02
# The targeted term must explain at least this share of the total change.
EXPLAINS_THRESHOLD = 0.5

# Words that point at a term. A hypothesis is free text plus structured
# operations; this maps either onto the terms the attribution actually has.
TERM_ALIASES: dict[str, tuple[str, ...]] = {
    "host stall": ("host", "scheduler", "schedule", "step_loop", "round trip", "python",
                   "bookkeeping", "sync", "synchronis", "output", "dispatch", "launch overhead",
                   "engine_core", "detokeni"),
    "small-kernel tax": ("fuse", "fusion", "megakernel", "mega-kernel", "elementwise",
                         "rms_norm", "rmsnorm", "silu", "epilogue", "kernel count",
                         "launches per", "persistent"),
    "weight streaming": ("gemv", "gemm", "weight", "bandwidth", "layout", "repack",
                         "split-k", "splitk", "linear", "projection", "qkv", "mlp",
                         "down_proj", "gate_up", "streaming"),
    "attention": ("attention", "kv_cache", "kv cache", "paged", "block table", "block-table",
                  "slab", "flash"),
}


@dataclass
class InterventionCheck:
    case_id: str
    scenario: str
    targeted: str | None
    verdict: str
    total_delta_s: float
    targeted_delta_s: float
    other_delta_s: float
    detail: str = ""

    def render(self) -> str:
        return (f"  [{self.verdict:11s}] {self.scenario}: total {self.total_delta_s * 1000:+.1f} ms, "
                f"targeted '{self.targeted or '?'}' {self.targeted_delta_s * 1000:+.1f} ms, "
                f"everything else {self.other_delta_s * 1000:+.1f} ms"
                + (f" — {self.detail}" if self.detail else ""))


def terms_for(spec, target, metadata: dict | None) -> dict[str, dict[str, float]]:
    """Per scenario, the attribution terms as a flat name -> seconds map."""
    out: dict[str, dict[str, float]] = {}
    bd = build_kernels(metadata)
    steps = {s.name: s.max_new_tokens for s in spec.scenarios}
    for row in attribute_gap(spec, target, metadata):
        if not row.attributed:
            continue
        terms = {
            "floor": row.floor_s,
            "host stall": max(row.host_stall_s, 0.0),
        }
        # The kernel table is per decode step; the attribution row is for the
        # whole scenario. Scaling is not a detail: they differ by the token
        # count, and comparing them unscaled silently zeroed the term.
        small = bd.small_tax_us / 1e6 * steps.get(row.name, 1)
        kernel = max(row.kernel_ineff_s, 0.0)
        terms["small-kernel tax"] = min(small, kernel)
        terms["other kernel time"] = max(kernel - terms["small-kernel tax"], 0.0)
        out[row.name] = terms
    return out


def match_term(hypothesis: dict | None, available: list[str]) -> str | None:
    """Which term does this hypothesis claim to attack?

    Returns None rather than a guess when nothing matches: an unmatched
    intervention is a gap in the alias table, not evidence about attribution.
    """
    if not hypothesis:
        return None
    text = " ".join([
        str(hypothesis.get("target_bottleneck") or ""),
        str(hypothesis.get("summary") or ""),
        str(hypothesis.get("mechanism") or ""),
        " ".join(f"{o.get('layer','')} {o.get('component','')} {o.get('action','')}"
                 for o in (hypothesis.get("operations") or [])),
    ]).lower()
    best, score = None, 0
    for term, words in TERM_ALIASES.items():
        if term not in available:
            continue
        hits = sum(1 for w in words if w in text)
        if hits > score:
            best, score = term, hits
    return best if score else None


def check(spec, target, parent_meta: dict | None, cand_meta: dict | None,
          hypothesis: dict | None, case_id: str = "") -> list[InterventionCheck]:
    """Compare what the attribution predicted against what the measurement did."""
    before = terms_for(spec, target, parent_meta)
    after = terms_for(spec, target, cand_meta)
    out: list[InterventionCheck] = []
    for scen, b in before.items():
        a = after.get(scen)
        if not a:
            continue
        total_before = sum(b.values())
        total_after = sum(a.values())
        total_delta = total_after - total_before          # negative is an improvement
        if total_before <= 0:
            continue
        targeted = match_term(hypothesis, list(b))
        t_delta = (a.get(targeted, 0.0) - b.get(targeted, 0.0)) if targeted else 0.0
        o_delta = total_delta - t_delta

        rel = abs(total_delta) / total_before
        if rel < MOVE_THRESHOLD:
            verdict, detail = "no effect", "total moved less than the noise floor"
        elif targeted is None:
            verdict, detail = "unmatched", "no attribution term matches this hypothesis"
        elif t_delta < 0 and abs(t_delta) >= EXPLAINS_THRESHOLD * abs(total_delta):
            verdict, detail = "confirmed", "the targeted term explains most of the change"
        elif abs(o_delta) > abs(t_delta):
            verdict = "mislocated"
            detail = ("the total moved but a different term did — the attribution named "
                      "the wrong cause for this change")
        else:
            verdict, detail = "diffuse", "several terms moved comparably; terms may overlap"
        out.append(InterventionCheck(case_id, scen, targeted, verdict,
                                     total_delta, t_delta, o_delta, detail))
    return out


@dataclass
class Record:
    """The attribution's running track record over a run."""

    checks: list[InterventionCheck] = field(default_factory=list)

    def add(self, checks: list[InterventionCheck]) -> None:
        self.checks.extend(checks)

    def tally(self) -> dict[str, int]:
        t: dict[str, int] = {}
        for c in self.checks:
            t[c.verdict] = t.get(c.verdict, 0) + 1
        return t

    def render(self, limit: int = 6) -> str:
        if not self.checks:
            return ""
        t = self.tally()
        informative = sum(v for k, v in t.items() if k in ("confirmed", "mislocated", "diffuse"))
        head = ("ATTRIBUTION TRACK RECORD (each executed candidate is an experiment on the "
                "attribution itself)\n  " + ", ".join(f"{k}: {v}" for k, v in sorted(t.items())))
        if informative:
            rate = t.get("confirmed", 0) / informative
            head += (f"\n  of {informative} interventions that moved the clock, "
                     f"{rate * 100:.0f}% landed on the term the attribution pointed at")
            if rate < 0.5:
                head += ("\n  — under half: treat the term names below as hypotheses, not "
                         "findings, and prefer the raw per-kernel table")
        recent = [c for c in self.checks if c.verdict in ("mislocated", "diffuse")][-limit:]
        if recent:
            head += "\n  where it has been wrong:\n" + "\n".join(c.render() for c in recent)
        return head
