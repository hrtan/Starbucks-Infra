#!/usr/bin/env python3
"""Withdraw a recorded score whose correctness later failed to hold.

A candidate is graded once. If a later, stronger check shows it was wrong,
nothing in the engine goes back and says so: the score stands, the plan stays
at the top of the population, and every subsequent generation breeds from it.
That happened here. Generation 9's winner removed the prompt-length guards
from the speculative-decoding path, passed an off-spec correctness check that
only ever used one prompt draw, led for three generations, and then produced
wrong tokens in all four of its children the moment the draw changed.

This writes the withdrawal down rather than deleting anything: the measured
speedup stays in `objectives.speedup` and in the watchdog note, the score is
capped at 1.0 -- the same "no better than not specialising" the watchdog uses
for a refusal -- and `metadata["revoked"]` records why, by whom and against
what evidence, so the curve can still be read honestly afterwards.

    python3 revoke_plan.py <run_dir> <commit_prefix> --why "..." [--apply]
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def _write(path: Path, obj) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("commit", help="commit hash or unique prefix")
    ap.add_argument("--why", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    hits = 0
    for f in sorted((Path(a.run_dir) / "shared" / "bayes_plans").glob("*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        commit = p.get("commit_hash") or p.get("commit") or ""
        if not commit.startswith(a.commit) or p.get("true_score") is None:
            continue
        before = float(p["true_score"])
        if before <= 1.0 and (p.get("metadata") or {}).get("revoked"):
            continue
        meta = p.get("metadata") or {}
        meta["revoked"] = {"was": before, "why": a.why, "commit": commit}
        p["metadata"] = meta
        p["true_score"] = min(before, 1.0)
        p["status"] = "incorrect"
        print(f"  gen{p.get('generation')} {commit[:12]} {before:.4f} -> {p['true_score']:.4f}")
        hits += 1
        if a.apply:
            _write(f, p)
    print(f"{hits} plan(s) {'revoked' if a.apply else 'would be revoked (dry run)'}")
    return 0 if hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
