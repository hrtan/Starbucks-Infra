#!/usr/bin/env python3
"""Was the judge worth consulting? Read-only, from a run's own records.

The judge ranks N hypotheses and the run benchmarks the few it liked best.
Every other part of this system reports its own hit rate -- attribution says
how often it named the right term, the watchdog prices how narrow a win is,
the auditor must quote a real line -- and the judge, which decides what gets
built at all, reported nothing. This is that missing line.

Three questions, each with the reason its answer may be "cannot say":

1. Does the judge's ORDER match the outcome? Spearman between the acquisition
   value and the measured delta. Rank-based on purpose: an error score rewards
   timid predictions, and a judge that learns to hedge has not learned to
   discriminate.

2. Does it SEPARATE good from bad? Only answerable where a run spent control
   slots -- candidates it passed over, benchmarked anyway. Without those the
   sample is censored: every measured candidate is one the judge chose, so a
   judge that picks at random from a pool where everything is mediocre looks
   exactly like one with taste.

3. Are the declared intervals honest? Share of outcomes inside the elicited
   lo..hi band. A band that holds 100% of the time is as uninformative as one
   that holds 20% -- the first is too wide to constrain anything.

Usage:
    python3 tools/judge_report.py <run-dir> [<run-dir> ...]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        shared = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = shared
        i = j + 1
    return out


def spearman(xs, ys):
    """``None`` when undefined -- fewer than two points, or one side constant.

    A constant side is not a correlation of zero: it is a judge that said the
    same thing about everything, which is an absence of evidence rather than
    evidence of absence.
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    if dx <= 0 or dy <= 0:
        return None
    return num / math.sqrt(dx * dy)


def load(run: Path) -> list[dict]:
    """Every measured candidate, with what was predicted about it."""
    out = []
    for p in sorted((run / "shared" / "bayes_plans").glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        m = d.get("metadata") or {}
        if d.get("true_score") is None or m.get("parent_score") is None:
            continue
        out.append({
            "gen": d.get("generation"),
            "score": float(d["true_score"]),
            "parent": float(m["parent_score"]),
            "delta": float(d["true_score"]) - float(m["parent_score"]),
            "predicted": m.get("predicted_delta"),
            "acq": m.get("acquisition_value"),
            "rank": m.get("acquisition_rank"),
            "pool": m.get("acquisition_pool"),
            "arm": m.get("selected_by"),
            "strategy": m.get("strategy") or "",
            "summary": (d.get("text") or "").splitlines()[0][:58],
        })
    return sorted(out, key=lambda r: (r["gen"] if r["gen"] is not None else -9, -r["delta"]))


def report(run: Path) -> None:
    rows = [r for r in load(run) if r["gen"] is not None and r["gen"] >= 0]
    print(f"\n=== {run.name} ===")
    if not rows:
        print("  no measured candidate carries the fields this needs "
              "(pre-dates them, or nothing was measured).")
        return

    print(f"  {len(rows)} measured candidate(s) across "
          f"{len(set(r['gen'] for r in rows))} generation(s)")

    # --- 1. ordering ------------------------------------------------------
    paired = [r for r in rows if r["acq"] is not None]
    rho = spearman([r["acq"] for r in paired], [r["delta"] for r in paired]) if paired else None
    print("\n  [1] does the judge's order match the outcome?")
    if rho is None:
        why = ("no candidate records an acquisition value" if not paired
               else "every acquisition value is identical, so no order was expressed")
        print(f"      cannot say: {why}")
    else:
        print(f"      Spearman {rho:+.2f} over {len(paired)} pair(s)"
              + ("  -- on this few points, treat as a hint, not a result"
                 if len(paired) < 15 else ""))

    # Within a generation is the comparison that matters -- across
    # generations the parent moves, so a late candidate competes with a
    # harder baseline and the pooled number mixes two effects.
    per_gen = {}
    for r in paired:
        per_gen.setdefault(r["gen"], []).append(r)
    inner = [(g, spearman([x["acq"] for x in v], [x["delta"] for x in v]))
             for g, v in sorted(per_gen.items()) if len(v) >= 3]
    inner = [(g, s) for g, s in inner if s is not None]
    if inner:
        print(f"      within generations: "
              + ", ".join(f"gen {g} {s:+.2f}" for g, s in inner)
              + f"  (median {_median([s for _, s in inner]):+.2f})")

    # --- 2. discrimination ------------------------------------------------
    judge = [r for r in rows if r["arm"] == "judge"]
    control = [r for r in rows if r["arm"] == "control"]
    print("\n  [2] does it separate good from bad?")
    if not control:
        print("      cannot say: no control slots were spent, so every measured")
        print("      candidate is one the judge picked. This is the censored sample")
        print("      the control arm exists to fix -- set spec.control_slots.")
    else:
        mj, mc = _median([r["delta"] for r in judge]), _median([r["delta"] for r in control])
        print(f"      judge picks  n={len(judge):<3} median delta {mj:+.4f}")
        print(f"      random picks n={len(control):<3} median delta {mc:+.4f}")
        print(f"      gap {mj - mc:+.4f}"
              + ("  -- too few control points to read as more than a direction"
                 if len(control) < 8 else ""))

    # --- 3. calibration of the numbers ------------------------------------
    have_mu = [r for r in rows if r["predicted"] is not None]
    print("\n  [3] are the predicted numbers in the right units and place?")
    if not have_mu:
        print("      cannot say: no candidate records a prediction")
    else:
        res = [r["delta"] - r["predicted"] for r in have_mu]
        bias, spread = _median(res), _median([abs(x - _median(res)) for x in res])
        print(f"      bias {bias:+.3f}, typical residual {spread:.3f}, "
              f"over {len(have_mu)} pair(s)")
        if abs(bias) > 0.5:
            print("      WARNING: a bias near 1.0 means the judge is reporting an ABSOLUTE")
            print("      speedup where a delta is recorded. The correction then does nothing")
            print("      useful: it shifts every candidate by the same constant, which cannot")
            print("      change an ordering. Fix the units before reading anything into it.")

    # --- per strategy -----------------------------------------------------
    by_s = {}
    for r in rows:
        by_s.setdefault(r["strategy"] or "<unlabelled>", []).append(r)
    print("\n  [4] which kind of move paid?")
    if set(by_s) == {"<unlabelled>"}:
        print("      cannot say: no candidate carries a strategy label "
              "(the field post-dates this run)")
    else:
        for s, v in sorted(by_s.items(), key=lambda kv: -_median([x["delta"] for x in kv[1]])):
            print(f"      {s:<14} n={len(v):<3} median delta {_median([x['delta'] for x in v]):+.4f}")


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 2
    for d in argv:
        run = Path(d)
        if not (run / "shared" / "bayes_plans").is_dir():
            print(f"\n=== {run} ===\n  not a run directory (no shared/bayes_plans)")
            continue
        report(run)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
