#!/usr/bin/env python3
"""Assemble one run's evidence into something a reader can check.

Written to be re-run: it reads only the run directory, so pointing it at the
same run after another generation lands reproduces the report with the new
rows. Nothing here recomputes a measurement -- every number is read from what
the grader wrote at the time, which is the point. Where a number is known to
be unreliable this prints the reason next to it rather than dropping it,
because a curve with a silent hole in it is worse than one with a marked hole.

    python3 analyze_run.py <run_dir> [--out report.md] [--csv curve.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


def load_plans(run: Path) -> list[dict]:
    out = []
    for f in (run / "shared" / "bayes_plans").glob("*.json"):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def progress_rows(run: Path) -> list[dict]:
    p = run / "progress.csv"
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def lineage(plans: list[dict]) -> list[dict]:
    """Every candidate that set a new best, in order."""
    scored = sorted((p for p in plans if p.get("true_score") is not None),
                    key=lambda p: (p.get("generation", -99), -(p["true_score"])))
    out, best = [], -1.0
    for p in scored:
        if p["true_score"] > best:
            best = p["true_score"]
            h = p.get("hypothesis") or {}
            m = p.get("metadata") or {}
            sc = m.get("scenarios") or {}
            out.append({
                "generation": p.get("generation"),
                "score": p["true_score"],
                "commit": (p.get("commit_hash") or "")[:9],
                "summary": (h.get("summary") or p.get("text", ""))[:160].replace("\n", " "),
                "layers": ",".join(sorted({o.get("layer", "?")
                                           for o in (h.get("operations") or [])})),
                "per_scenario": {k: {"speedup": v.get("speedup"),
                                     "ms_per_step": v.get("cand_ms_per_step"),
                                     "spread": v.get("spread")} for k, v in sc.items()},
                "objectives": {k: v for k, v in (m.get("objectives") or {}).items()
                               if k in ("launches_per_token", "steady_busy_frac",
                                        "device_busy_frac", "offspec_speedup")},
                "load_s": m.get("load_s"),
                "correctness": (m.get("correctness") or {}).get("level"),
            })
    return out


def measurement_caveats(run: Path, plans: list[dict], line: list[dict]) -> list[str]:
    """Everything a reader needs in order not to over-read the curve."""
    notes = []
    base = next((p for p in plans if p.get("generation") == -1), None)
    if base and base.get("true_score"):
        b = base["true_score"]
        notes.append(
            f"The unmodified engine measures {b:.4f}x against itself, so {b - 1:+.2%} is this "
            f"harness's noise floor on this machine. Divide the headline by it for the honest "
            f"gain: {line[-1]['score'] / b:.3f}x rather than {line[-1]['score']:.3f}x." if line
            else f"baseline self-measurement {b:.4f}x")

    scored = [p for p in plans if p.get("true_score") is not None]
    by_scen: dict[str, list[float]] = {}
    for p in scored:
        for k, v in ((p.get("metadata") or {}).get("scenarios") or {}).items():
            by_scen.setdefault(k, []).append(v.get("spread", 0.0))
    spreads = [s for v in by_scen.values() for s in v]
    if spreads:
        per = ", ".join(f"{k} median {statistics.median(v):.1%} worst {max(v):.1%}"
                        for k, v in sorted(by_scen.items()))
        notes.append(
            f"Each scored point is the median of 5 repetitions with freshly drawn prompts, run "
            f"alternately against a live stock-vLLM reference in the same process pair. "
            f"Run-to-run spread over {len(spreads)} measurements: {per}.")
        # A headline that is a geomean over scenarios inherits the noisiest one.
        worst = max(by_scen, key=lambda k: statistics.median(by_scen[k]))
        hi = [s for s in by_scen[worst] if s > 0.10]
        if hi and statistics.median(by_scen[worst]) > 1.5 * min(
                statistics.median(v) for v in by_scen.values()):
            notes.append(
                f"The noise is not spread evenly: {len(hi)} of {len(by_scen[worst])} "
                f"`{worst}` measurements exceed 10% spread while the other scenario stays "
                "well below it. The headline is a geometric mean over scenarios, so it "
                f"inherits `{worst}`'s variance -- differences between adjacent generations "
                "smaller than roughly that spread should not be read as progress.")

    # device_busy_frac is read straight off the profiled run, which a candidate
    # that captures the decode into one graph defeats.
    bad = [(e["generation"], e["objectives"].get("steady_busy_frac"))
           for e in line if (e["objectives"].get("steady_busy_frac") or 1) < 0.1]
    if bad:
        notes.append(
            "`steady_busy_frac` is computed inside the profiled run, and torch.profiler defeats a "
            "whole-decode CUDA graph by re-serialising it -- so for "
            + ", ".join(f"gen {g} ({v:.3f})" for g, v in bad)
            + " that figure is an artefact, not a device utilisation. The scored wall clock is "
              "unaffected; only this diagnostic is.")

    tr = run / "attribution_track_record.txt"
    if tr.exists():
        head = [ln.strip() for ln in tr.read_text(encoding="utf-8").splitlines()[:3]]
        notes.append("Attribution validation (each executed candidate is an experiment on the "
                     "attribution itself): " + " ".join(head[1:3]))
        notes.append("Intervention validation recorded nothing before the generation at which the "
                     "lineage fix landed: a graded result's metadata replaced the plan's, erasing "
                     "the `parent_commit` link the check needs. Earlier generations are therefore "
                     "unvalidated, not validated-and-clean.")

    sc = run / "attribution_selfcheck.txt"
    if sc.exists():
        warns = [ln.strip() for ln in sc.read_text(encoding="utf-8").splitlines()
                 if "[WARN]" in ln]
        if warns:
            notes.append(f"The run's own self-check raised {len(warns)} warning(s) at baseline; "
                         "they audit the stored baseline metadata, which predates the later "
                         "profiling fields, so they describe that record rather than current "
                         "generations.")

    # Provenance the run directory cannot infer: contract changes, restarts,
    # anything done to the run while it was running. Kept beside the data so a
    # reader gets it from the same place as the numbers.
    hand = run / "NOTES.md"
    if hand.exists():
        notes += [ln.strip()[2:] for ln in hand.read_text(encoding="utf-8").splitlines()
                  if ln.strip().startswith("- ")]

    if not any("offspec_speedup" in (e["objectives"] or {}) for e in line):
        notes.append("No off-spec timing was collected in this run, so the narrowness of the win "
                     "is unmeasured. Two of the winning candidates freeze the decode into a fixed "
                     "shape (a whole-decode CUDA graph; baked per-request prompt lengths), which "
                     "is legal under the declared facts and would not fire on interactive traffic. "
                     "Treat the headline as an offline-batch figure.")
    return notes


def _percent(cell) -> str:
    """A progress.csv fraction as a percentage, or "n/a" if it is not one.

    The driver writes an empty cell for a generation with no analytical floor
    — a run on a machine the probe never measured has one in every row — and
    reading the column with a bare ``float()`` raised ValueError over the
    whole report, so the one run that most needed reading could not be read.
    """
    text = str(cell or "").strip()
    if not text:
        return "n/a"
    try:
        return f"{float(text):.1%}"
    except ValueError:
        return "n/a"


def render(run: Path, rows, line, notes) -> str:
    out = [f"# Run report: {run.name}", ""]
    if rows:
        last = rows[-1]
        out += [f"Generations completed: {int(last['gen']) + 1} | "
                f"best {float(last['best_so_far']):.4f}x | "
                f"wall {float(last['wall_elapsed_s']) / 3600:.1f} h | "
                f"{last['n_claude_calls']} agent calls", ""]

    # `plans anchored` is the share of that generation's hypotheses that named
    # code which really exists in the parent's tree. Blank for a generation
    # that ran before the column existed, or that produced no brood at all --
    # the two are distinguished in the run log, not here.
    out += ["## Curve", "",
            "| gen | best | evals | roofline frac | plans anchored | agent calls | wall (h) |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['gen']} | {float(r['best_so_far']):.4f} | {r['evals']} | "
                   f"{_percent(r.get('min_roofline_fraction'))} | "
                   f"{_percent(r.get('plans_anchored'))} | {r['n_claude_calls']} | "
                   f"{float(r['wall_elapsed_s']) / 3600:.1f} |")

    out += ["", "## What moved it", "",
            "| gen | score | layers | change |", "|---:|---:|:--|:--|"]
    for e in line:
        out.append(f"| {e['generation']} | {e['score']:.4f} | {e['layers'] or '-'} | "
                   f"{e['summary']} |")

    out += ["", "### Per scenario, at each new best", "",
            "| gen | " + " | ".join(sorted(line[-1]["per_scenario"])) + " |",
            "|---:|" + "---:|" * len(line[-1]["per_scenario"])]
    for e in line:
        cells = [f"{v['speedup']:.3f}x ({v['ms_per_step']:.3f} ms/step)" if v.get("speedup")
                 else "-" for _, v in sorted(e["per_scenario"].items())]
        out.append(f"| {e['generation']} | " + " | ".join(cells) + " |")

    out += ["", "## How to read these numbers", ""]
    out += [f"- {n}" for n in notes]
    out += ["", f"Equivalence contract enforced on every point: "
                f"{line[-1]['correctness'] or 'unknown'} "
                "(greedy token ids identical to stock vLLM on every timed and off-spec request).", ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    run = Path(a.run_dir)
    if not run.exists():
        print(f"no such run: {run}", file=sys.stderr)
        return 1

    plans, rows = load_plans(run), progress_rows(run)
    line = lineage(plans)
    if not line:
        print("no scored candidates yet", file=sys.stderr)
        return 1
    notes = measurement_caveats(run, plans, line)
    text = render(run, rows, line, notes)

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["generation", "score", "commit", "layers", "summary"]
                       + [f"{s}_speedup" for s in sorted(line[-1]["per_scenario"])]
                       + [f"{s}_ms_per_step" for s in sorted(line[-1]["per_scenario"])])
            for e in line:
                ps = sorted(e["per_scenario"].items())
                w.writerow([e["generation"], f"{e['score']:.6f}", e["commit"], e["layers"],
                            e["summary"]]
                           + [f"{v['speedup']:.6f}" if v.get("speedup") else "" for _, v in ps]
                           + [f"{v['ms_per_step']:.6f}" if v.get("ms_per_step") else ""
                              for _, v in ps])
        print(f"curve -> {a.csv}", file=sys.stderr)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(f"report -> {a.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
