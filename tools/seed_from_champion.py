#!/usr/bin/env python3
"""Build a seed directory from a finished run's best candidate.

A tier-2 run that starts from stock vLLM would spend its first generations
re-deriving the lossless wins the tier-1 run already paid for. Seeding from
that run's champion makes the second curve continue the first one instead of
restarting it -- and because the reference stays stock vLLM, the scores stay
cumulative and the two runs stay on one axis.

The champion is read from the plan store (highest `true_score`, which is the
PRICED score -- the same number the search optimised, not the raw speedup),
and its tree is extracted with `git archive`, so what lands in the seed is
exactly the commit that was measured, not a reconstruction of it.

    python3 tools/seed_from_champion.py <run-dir> <seed-dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def champion(run: Path) -> dict:
    best = None
    for p in (run / "shared" / "bayes_plans").glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        # Generation >= 0 only: the baseline is stock by definition and
        # seeding from it would silently produce a from-scratch run wearing
        # a continuation's name.
        if d.get("true_score") is None or (d.get("generation") or -1) < 0:
            continue
        if not d.get("commit_hash"):
            continue
        if best is None or d["true_score"] > best["true_score"]:
            best = d
    if best is None:
        raise SystemExit(f"{run}: no measured candidate with a commit to seed from")
    return best


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    run, seed = Path(argv[0]), Path(argv[1])
    best = champion(run)
    commit = best["commit_hash"]
    repo = run / "repo"

    kind = subprocess.run(["git", "-C", str(repo), "cat-file", "-t", commit],
                          capture_output=True, text=True)
    if kind.stdout.strip() != "commit":
        raise SystemExit(f"{commit} is not a commit in {repo}")

    if seed.exists():
        raise SystemExit(f"{seed} already exists; refusing to overwrite a seed in place")
    seed.mkdir(parents=True)
    tar = subprocess.run(["git", "-C", str(repo), "archive", commit],
                         capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(seed)], input=tar.stdout, check=True)

    meta = {
        "from_run": run.name,
        "commit": commit,
        "generation": best["generation"],
        "priced_score": best["true_score"],
        "measured_speedup": ((best.get("metadata") or {}).get("objectives") or {}).get("speedup"),
        "summary": (best.get("text") or "").splitlines()[0][:300],
    }
    (seed / "SEED_PROVENANCE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"seeded {seed} from {run.name} gen {meta['generation']}")
    print(f"  commit   {commit}")
    print(f"  priced   {meta['priced_score']:.4f}   measured {meta['measured_speedup']}")
    print(f"  files    {sum(1 for _ in seed.rglob('*') if _.is_file())}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
