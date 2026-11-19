"""Run the tier-1 baseline check N times per model and summarise.

One pass says nothing about a gate whose whole job is to sit above a
noise floor. What matters is the distribution: how big the reference's
self-disagreement is, how often it exceeds the declared tolerance, how
many draws get voided, and whether the verdict is stable across runs.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def one(task: str, run_dir: Path) -> dict:
    shutil.rmtree(run_dir, ignore_errors=True)
    log = Path(f"/tmp/{run_dir.name}.log")
    with log.open("w") as f:
        subprocess.run([sys.executable, "-m", "speccomp.driver", "--task", task,
                        "--run-dir", str(run_dir), "--check"],
                       cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    text = log.read_text(errors="replace")
    m = re.search(r"CHECK score=([\d.]+)", text)
    out = {"score": float(m.group(1)) if m else None, "log": str(log)}
    rec = sorted((run_dir / "shared" / "attempts").glob("*.json"))
    if not rec:
        out["note"] = (re.search(r"(wrong output:.*|ABORTING.*)", text) or [""])[0][:200]
        return out
    meta = json.load(rec[-1].open()).get("metadata") or {}
    corr = meta.get("correctness") or {}
    out.update(seed=meta.get("workload_seed"), passed=corr.get("passed"),
               gate=corr.get("logit_gate"), tie=corr.get("reference_tie_rate"),
               voids=len(meta.get("voided_draws") or []),
               reason=(corr.get("reason") or "")[:160])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--models", default="05,15")
    a = ap.parse_args()
    tasks = {"05": "examples/vllm_spec/task_t1_qwen05.yaml",
             "15": "examples/vllm_spec/task_t1_qwen15.yaml"}
    for tag in a.models.split(","):
        print(f"\n===== Qwen2.5-{'0.5B' if tag == '05' else '1.5B'} =====", flush=True)
        for i in range(a.runs):
            r = one(tasks[tag], ROOT / f"examples/vllm_spec/results/t1-x{tag}-{i}")
            g = r.get("gate") or {}
            print(f"  run {i}: score={r.get('score')} passed={r.get('passed')} "
                  f"voids={r.get('voids')} seed={r.get('seed')}", flush=True)
            if g:
                print(f"         declared={g['declared_rtol']:.2e} "
                      f"self_noise={g['reference_self_noise']:.2e} "
                      f"effective={g['effective_rtol']:.2e} widened={g['widened']}", flush=True)
            if r.get("tie"):
                t = r["tie"]
                print(f"         ties={t['ties']}/{t['positions']} "
                      f"closest_gap={t['closest_gap']:.2e}", flush=True)
            if r.get("reason") or r.get("note"):
                print(f"         {r.get('reason') or r.get('note')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
