#!/usr/bin/env python3
"""Same-process interleaved A/B of two libllama builds.

Usage: python3 ab_probe.py LIB_A LIB_B [--rounds N]
Measures, interleaved per length within each round:
  - prefill-only wall (generate L, 0 new tokens) for the stray-column lengths
  - b1 decode leg: (generate 224+16 - generate 224+0) / 16
  - batch-4 ragged prefill sums (48+65+130+151-style lengths that hit %4 remainders)
Checks token equality between the two engines on a few shapes.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODEL = "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B"
SAMP = {"temperature": 0.0, "ignore_eos": True}

LENGTHS = [16, 17, 18, 19, 20, 21, 32, 33, 34, 35, 48, 49, 50, 51,
           64, 65, 128, 129, 147, 160, 161, 224, 225]
B4_LENS = [48, 65, 130, 151]   # batch-4 prefill: total tokens 394 (394%16 = 10)


def prompts(b, lens):
    out = []
    for i in range(b):
        L = lens[i % len(lens)] if isinstance(lens, list) else lens
        base = 1000 + 7919 * i
        out.append([(base + 37 * j) % 150000 + 1 for j in range(L)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib_a")
    ap.add_argument("lib_b")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from engine import LLMEngine

    A = LLMEngine(model_dir=MODEL, lib_dir=args.lib_a)
    B = LLMEngine(model_dir=MODEL, lib_dir=args.lib_b)

    # token-equality sanity across stray lengths (new_tokens > 0 to cover decode)
    for L in [17, 19, 21, 33, 49, 65, 129, 225]:
        p = prompts(1, [L])
        ta = A.generate(p, 8, dict(SAMP))
        tb = B.generate(p, 8, dict(SAMP))
        assert ta == tb, f"TOKEN MISMATCH at L={L}: {ta} vs {tb}"
    p4 = prompts(4, B4_LENS)
    assert A.generate(p4, 6, dict(SAMP)) == B.generate(p4, 6, dict(SAMP)), "token mismatch b4"
    print("token equality: OK on all probed ragged shapes")

    res = {}
    for L in LENGTHS:
        p = prompts(1, [L])
        ta, tb = [], []
        for _ in range(args.rounds):
            t0 = time.perf_counter(); A.generate(p, 0, dict(SAMP)); ta.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); B.generate(p, 0, dict(SAMP)); tb.append(time.perf_counter() - t0)
        res[L] = (statistics.median(ta) * 1000, statistics.median(tb) * 1000)

    # decode leg at 224
    p = prompts(1, [224])
    da, db = [], []
    for _ in range(args.rounds):
        t0 = time.perf_counter(); A.generate(p, 16, dict(SAMP)); da.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); B.generate(p, 16, dict(SAMP)); db.append(time.perf_counter() - t0)
    full_a, full_b = statistics.median(da) * 1000, statistics.median(db) * 1000
    dec_a = full_a - res[224][0]
    dec_b = full_b - res[224][1]

    print(f"{'L':>5} {'A ms':>9} {'B ms':>9} {'B-A ms':>8}")
    for L, (a, b) in res.items():
        print(f"{L:>5} {a:9.1f} {b:9.1f} {b - a:8.1f}")
    print(f"b1 decode leg (16 steps, prefill subtracted): A {dec_a:7.1f} ms   B {dec_b:7.1f} ms"
          f"   per step A {dec_a/16:5.1f} B {dec_b/16:5.1f}")

    # summary of the boundary jumps (A -> odd, B -> absorbed)
    for lo in (16, 32, 48, 64, 128, 224):
        for step in (1, 2, 3):
            if lo + step in res:
                dA = res[lo + step][0] - res[lo][0]
                dB = res[lo + step][1] - res[lo][1]
                print(f"  L={lo}->{lo+step}: A {dA:+7.1f} ms   B {dB:+7.1f} ms")

    if args.out:
        Path(args.out).write_text(json.dumps({str(k): v for k, v in res.items()} |
                                            {"decode224": [dec_a, dec_b]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
