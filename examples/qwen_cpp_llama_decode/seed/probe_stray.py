#!/usr/bin/env python3
"""Prefill-only stray-column probe (and b1 decode-step slope probe).

Times generate(prompts, 0) at a list of lengths, batch 1, median of reps, and
optionally the decode-leg cost (generate at new_tokens K minus at 0) / K.
Writes a JSON result for same-machine A/B between two libllama.so dirs.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LENGTHS = [16, 17, 18, 32, 33, 48, 49, 64, 65, 128, 129, 224, 225]


def make_prompts(batch: int, prompt_len: int) -> list[list[int]]:
    out = []
    for b in range(batch):
        base = 1000 + 7919 * b
        out.append([(base + 37 * i) % 150000 + 1 for i in range(prompt_len)])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib-dir", default=os.environ.get("SPEC_LIB_DIR", ""))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from engine import LLMEngine

    kwargs = {"model_dir": "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B"}
    if args.lib_dir:
        kwargs["lib_dir"] = args.lib_dir
    eng = LLMEngine(**kwargs)

    SAMP = {"temperature": 0.0, "ignore_eos": True}
    ls = [int(x) for x in args.lengths.split(",") if x]
    res = {}
    for L in ls:
        prompts = make_prompts(1, L)
        eng.generate(prompts, 0, dict(SAMP))  # warm
        ts = []
        for _ in range(args.reps):
            t = time.perf_counter()
            eng.generate(prompts, 0, dict(SAMP))
            ts.append(time.perf_counter() - t)
        prefill = statistics.median(ts) * 1000.0

        row = {"prefill_ms": prefill}
        if L == 224:
            # decode-leg slope for b1: (prefill+K steps) - prefill, / K
            ts2 = []
            for _ in range(args.reps):
                t = time.perf_counter()
                eng.generate(prompts, args.decode_steps, dict(SAMP))
                ts2.append(time.perf_counter() - t)
            full = statistics.median(ts2) * 1000.0
            row["full224_ms"] = full
            row["decode_per_step_ms"] = (full - prefill) / args.decode_steps
        res[L] = row
        print(f"L={L:4d}  prefill {prefill:8.1f} ms" +
              (f"   full {row['full224_ms']:8.1f}  decode/step {row['decode_per_step_ms']:6.1f} ms"
               if "full224_ms" in row else ""))

    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
