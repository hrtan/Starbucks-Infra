#!/usr/bin/env python3
"""Re-apply a run's declared watchdog policy to scores already recorded.

Turning pricing on mid-run puts two different scales in one store: the
generations measured before it hold a raw speedup, the ones after hold a
priced one. The engine compares them directly, so every later candidate
would lose to an earlier high raw draw and the run would look stalled when
it is only mis-scaled.

This recomputes the stored score from each plan's own recorded metadata --
the measurement is never re-run and never changed, only the policy applied
to it -- so the whole curve ends up on one scale. The raw number stays in
``objectives.speedup`` and in ``metadata["watchdog"]["measured"]``.

    python3 rescore_run.py <run_dir> [--apply]      (default: dry run)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simpleevolve.config import load_config          # noqa: E402
from speccomp.spec import SpecializationSpec          # noqa: E402
from speccomp.watchdog import from_metadata           # noqa: E402


def _write(path: Path, obj) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir)
    cfg, _ = load_config(str(run / "config.yaml"))
    policy = SpecializationSpec.from_config(cfg).watchdog
    print(f"policy: weight={policy.offspec_weight} max_rigidity={policy.max_rigidity} "
          f"min_offspec={policy.min_offspec} max_slack={policy.max_slack}")
    if not policy.enabled or policy.offspec_weight <= 0:
        print("nothing to apply"); return 0

    changed = 0
    for f in sorted((run / "shared" / "bayes_plans").glob("*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        if p.get("true_score") is None:
            continue
        meta = p.get("metadata") or {}
        # A revoked plan keeps its withdrawal. Pricing re-derives the score
        # from the raw measurement, which would quietly restore a score that
        # was taken away for being WRONG -- a different question from how
        # the policy prices a correct one, and not one pricing may overrule.
        if meta.get("revoked"):
            continue
        rig = from_metadata(meta)
        if rig is None or rig.offspec_speedup is None:
            continue
        # Re-apply from the RAW measurement, never from a price already
        # applied: ``true_score`` holds the priced value once this has run, so
        # reading it back would price a priced number. That also makes the
        # script idempotent and lets a changed policy be applied to the whole
        # run at once, instead of leaving one more scale in the store.
        prior = (meta.get("watchdog") or {}).get("measured")
        before = float(p["true_score"])
        raw = float(prior if prior is not None else before)
        priced = rig.priced_score(raw, policy)
        ok, why = rig.verdict(policy)
        if not ok:
            priced = min(priced, 1.0)
        if abs(priced - before) < 1e-9:
            continue                                   # already on this scale
        meta["watchdog"] = {"measured": raw, "priced": priced,
                            "offspec": rig.offspec_speedup, "worst_offspec": rig.worst,
                            "rigidity": rig.value, "accepted": ok, "rescored": True,
                            "policy": {"offspec_weight": policy.offspec_weight,
                                       "max_rigidity": policy.max_rigidity,
                                       "min_offspec": policy.min_offspec,
                                       "max_slack": policy.max_slack}}
        obj = dict(meta.get("objectives") or {})
        obj["priced_speedup"] = priced
        meta["objectives"] = obj
        p["metadata"] = meta
        p["true_score"] = priced
        if p.get("objectives"):
            p["objectives"]["priced_speedup"] = priced
        print(f"  gen{p.get('generation')} {raw:.4f} -> {priced:.4f}"
              + ("  REFUSED: " + why[:60] if not ok else ""))
        changed += 1
        if a.apply:
            _write(f, p)
    print(f"{changed} plan(s) {'rewritten' if a.apply else 'would change (dry run)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
