#!/usr/bin/env python3
"""Re-measure a finished run's top trees, paired, to find the real champion.

A run picks its champion with ``max(true_score)`` over candidates that were
mostly measured ONCE each. The maximum of many noisy single draws is a
selection on noise: the tree that wins is the tree that got the luckiest
workload, and the gap between it and the rest is mostly the luck. Measured on
the tier-2 run: the seed tree, which happened to be re-measured nine times,
has a priced standard deviation of 0.034 (2.3%) -- while twenty-four of the
twenty-six distinct trees in that run were measured exactly once.

This tool measures the top trees again, several times each, and compares them
properly:

* **Paired.** Every tree in a repetition is measured under the SAME
  ``SPEC_WORKLOAD_SEED``, so all of them answer the same prompts. Prompt draw
  is the dominant variance term -- the workload spans three and a half decades
  of prompt length -- and pairing removes it instead of averaging it down.
  (The grader randomises the seed per evaluation on purpose, so a live run
  cannot be beaten by a lookup table. Fixing it is right for an offline
  re-measurement and wrong for the gate.)
* **Rotated.** The order of trees within a repetition rotates, so that machine
  drift over the hours this takes does not land preferentially on whichever
  tree is always measured first.

    python3 tools/recheck_candidates.py \\
        --run-dir examples/vllm_spec/results/t2-bf16-qwen05 --top 5 --reps 7

Writes every measurement to ``<out>/recheck.json`` as it goes, so an
interrupted sweep is still readable and can be resumed by hand.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def plans(run: Path) -> list[dict]:
    out = []
    for p in (run / "shared" / "bayes_plans").glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("true_score") is None or not d.get("commit_hash"):
            continue
        out.append(d)
    return out


def overlay_id(repo: Path, commit: str) -> str:
    """Content id of the overlay subtree.

    Two candidates with different commits and identical engines are the same
    object for this purpose, and the run's own records do not say so.
    """
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", f"{commit}:vspec/overlay"],
                       capture_output=True, text=True)
    return (r.stdout.strip() or f"nooverlay-{commit[:8]}")[:12]


def extract(repo: Path, commit: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "-C", str(repo), "archive", commit],
                         capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar.stdout, check=True)


GRADE_SCRIPT = (
    "import json,sys\n"
    "from vllm_spec_grader.grader import Grader\n"
    "p=json.loads(sys.stdin.read())\n"
    "g=Grader()\n"
    "for k,v in p.items(): setattr(g,k,v)\n"
    "print('<<<R>>>'+json.dumps(g.evaluate()))\n"
)


def grade(run: Path, codebase: Path, logs: Path, seed: int, timeout: int) -> dict:
    """One evaluation, with the run's own args and a pinned workload seed."""
    import yaml

    # The grader opens its worker stderr logs by path and does not create the
    # directory; the driver does that for it. One directory per evaluation,
    # so a failure an hour in still has its own logs to read.
    logs.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    payload = {"codebase_path": str(codebase),
               "private_dir": str(run / "private"),
               "eval_logs_dir": str(logs),
               "args": cfg["grader"]["args"],
               "timeout": timeout}
    env = {**os.environ, "SPEC_WORKLOAD_SEED": str(seed)}
    python = run / "private" / "grader_venv" / "bin" / "python"
    proc = subprocess.run([str(python), "-c", GRADE_SCRIPT], input=json.dumps(payload),
                          capture_output=True, text=True, timeout=timeout + 600, env=env)
    for line in proc.stdout.splitlines():
        if line.startswith("<<<R>>>"):
            return json.loads(line[len("<<<R>>>"):])
    return {"error": (proc.stdout[-1500:] + "\n" + proc.stderr[-1500:]).strip()}


def priced(score: float, offspec: float | None, weight: float) -> float:
    """The run's own pricing, replicated: see speccomp/watchdog.priced_score."""
    if not weight or offspec is None:
        return score
    return math.exp((1 - weight) * math.log(max(score, 1e-9))
                    + weight * math.log(max(offspec, 1e-9)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--top", type=int, default=5, help="how many trees, by recorded best")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--base-seed", type=int, default=20261013)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--commits", default=None,
                    help="comma-separated commits to use instead of the top-N pick")
    args = ap.parse_args()

    run = args.run_dir.resolve()
    repo = run / "repo"
    out = (args.out or run / "recheck").resolve()
    out.mkdir(parents=True, exist_ok=True)

    import yaml
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    weight = float(((cfg.get("spec") or {}).get("watchdog") or {}).get("offspec_weight", 0.0))

    rows = plans(run)
    by_tree: dict[str, list[dict]] = collections.defaultdict(list)
    for d in rows:
        by_tree[overlay_id(repo, d["commit_hash"])].append(d)

    # One representative commit per tree, and what the run recorded for it.
    trees = []
    for tid, ds in by_tree.items():
        ds.sort(key=lambda d: -d["true_score"])
        trees.append(dict(tree=tid, commit=ds[0]["commit_hash"],
                          gen=ds[0].get("generation"),
                          recorded_best=ds[0]["true_score"],
                          recorded_n=len(ds),
                          recorded_mean=st.mean(d["true_score"] for d in ds)))
    trees.sort(key=lambda t: -t["recorded_best"])

    if args.commits:
        want = {c.strip() for c in args.commits.split(",") if c.strip()}
        chosen = [t for t in trees if t["commit"] in want]
    else:
        chosen = trees[:args.top]
        # The incumbent that everything was measured against belongs in the
        # comparison whatever it scored: without it the question "did the run
        # improve on its own starting point" has no left-hand side.
        anchor = next((t for t in trees if any((d.get("generation") or 0) < 0
                                               for d in by_tree[t["tree"]])), None)
        if anchor and anchor not in chosen:
            chosen.append(anchor)

    print(f"run        {run.name}")
    print(f"trees      {len(by_tree)} distinct overlays among {len(rows)} scored candidates")
    print(f"re-testing {len(chosen)} of them, {args.reps} paired repetitions each "
          f"= {len(chosen) * args.reps} evaluations")
    print(f"pricing    offspec_weight = {weight}\n")
    for t in chosen:
        print(f"  {t['tree']}  gen {t['gen']:>2}  recorded best {t['recorded_best']:.4f} "
              f"(n={t['recorded_n']}, mean {t['recorded_mean']:.4f})  {t['commit'][:10]}")
    print()

    work = Path(tempfile.mkdtemp(prefix="recheck_"))
    for t in chosen:
        t["dir"] = work / t["tree"]
        extract(repo, t["commit"], t["dir"])
    print(f"extracted into {work}\n", flush=True)

    results: list[dict] = []
    res_path = out / "recheck.json"
    t_start = time.time()
    for i in range(args.reps):
        seed = args.base_seed + i
        order = chosen[i % len(chosen):] + chosen[:i % len(chosen)]   # rotate
        for t in order:
            t0 = time.time()
            r = grade(run, t["dir"], out / "eval_logs" / f"rep{i}_{t['tree']}",
                      seed, args.timeout)
            dt = time.time() - t0
            o = ((r.get("metadata") or {}).get("objectives") or {})
            rec = dict(rep=i, seed=seed, tree=t["tree"], commit=t["commit"],
                       ok=bool(r.get("score")), score=r.get("score"),
                       speedup=o.get("speedup"), offspec=o.get("offspec_speedup"),
                       ms_per_step=o.get("b1_chat_ms_per_step"), seconds=round(dt, 1),
                       feedback=(r.get("feedback") or r.get("error") or "")[:300])
            rec["priced"] = (priced(rec["speedup"], rec["offspec"], weight)
                             if rec["speedup"] else None)
            results.append(rec)
            res_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            tag = (f"priced {rec['priced']:.4f}  raw {rec['speedup']:.4f}"
                   if rec["priced"] else f"FAILED: {rec['feedback'][:90]}")
            print(f"  rep {i} seed {seed}  {t['tree']}  {tag}  ({dt:.0f}s)", flush=True)
        print(f"  -- rep {i} done, {(time.time() - t_start) / 60:.0f} min elapsed\n",
              flush=True)

    # ---- summary ----------------------------------------------------------
    print("\n" + "=" * 78)
    by: dict[str, list[dict]] = collections.defaultdict(list)
    for r in results:
        if r["priced"] is not None:
            by[r["tree"]].append(r)

    summary = []
    for tid, rs in by.items():
        p = [r["priced"] for r in rs]
        summary.append(dict(tree=tid, n=len(p), mean=st.mean(p),
                            sd=st.stdev(p) if len(p) > 1 else 0.0,
                            lo=min(p), hi=max(p),
                            raw_mean=st.mean(r["speedup"] for r in rs),
                            recorded=next(t["recorded_best"] for t in chosen
                                          if t["tree"] == tid)))
    summary.sort(key=lambda s: -s["mean"])

    print(f"{'tree':14s} {'n':>2s} {'priced mean':>12s} {'sd':>8s} "
          f"{'range':>17s} {'raw mean':>9s} {'run recorded':>13s}")
    for s in summary:
        print(f"{s['tree']:14s} {s['n']:2d} {s['mean']:12.4f} {s['sd']:8.4f} "
              f"{s['lo']:8.4f}-{s['hi']:.4f} {s['raw_mean']:9.4f} {s['recorded']:13.4f}")

    # Paired comparison against the best-by-mean tree: same seed, both trees.
    if len(summary) > 1:
        top = summary[0]["tree"]
        print(f"\npaired vs {top} (same workload seed on both sides):")
        for s in summary[1:]:
            d = [a["priced"] - b["priced"]
                 for a in by[top] for b in by[s["tree"]] if a["rep"] == b["rep"]]
            if len(d) < 2:
                print(f"  {s['tree']}: too few paired reps")
                continue
            m, sd = st.mean(d), st.stdev(d)
            se = sd / math.sqrt(len(d))
            print(f"  {s['tree']}: {m:+.4f} +- {se:.4f} over {len(d)} pairs"
                  f"   t = {m / se if se else float('inf'):+.2f}"
                  f"   {'distinguishable' if se and abs(m / se) > 2.5 else 'NOT distinguishable'}")

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {res_path} and {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
