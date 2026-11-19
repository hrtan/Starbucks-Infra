#!/usr/bin/env python3
"""Interleaved A/B of the persistent batch buffers.

One engine, two arms per round: the pooled ``llama_batch`` (``pool``) and the
general per-call ``llama_batch_init``/``llama_batch_free`` path (``malloc``),
selected by swapping ``engine._bbatch`` — so both arms see the same process,
the same library and the same machine load, alternating every repetition.

The C++ side (``llama_batch_ext`` scratch, ubatch ``data_t`` pool) is decided
from the environment once per process, so run this twice — once with the
defaults (both on) and once with them off — and compare the ``pool`` medians
across the two runs, using the ``malloc`` medians as the cross-process
yardstick:

  LLAMA_BATCH_EXT_SCRATCH=0 LLAMA_UBATCH_POOL=0 python3 bb_probe.py
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODEL = "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B"
SAMP = {"temperature": 0.0, "ignore_eos": True}


def prompts(b, lens):
    return [[(1000 + 7919 * i + 37 * j) % 150000 + 1 for j in range(lens[i % len(lens)])]
            for i in range(b)]


SHAPES = {
    "b1_chat": (prompts(1, [224]), 16),
    "b4_even": (prompts(4, [128]), 8),
    "b4_ragged": (prompts(4, [48, 65, 130, 151]), 6),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    from engine import LLMEngine

    eng = LLMEngine(model_dir=MODEL)
    pool = eng._bbatch
    assert pool is not None, "persistent batch is disabled via SPEC_BATCH_BUFFERS"
    print(f"arms: pool / malloc   scratch={os.environ.get('LLAMA_BATCH_EXT_SCRATCH', 'on')} "
          f"pool_cpp={os.environ.get('LLAMA_UBATCH_POOL', 'on')}")

    ts = {name: {"pool": [], "malloc": []} for name in SHAPES}
    for r in range(args.rounds):
        for name, (p, n) in SHAPES.items():
            for arm in ("pool", "malloc"):
                eng._bbatch = pool if arm == "pool" else None
                t0 = time.perf_counter()
                eng.generate(p, n, dict(SAMP))
                ts[name][arm].append(time.perf_counter() - t0)
        eng._bbatch = pool
        print(f"  round {r}: " + "  ".join(
            f"{name} pool {ts[name]['pool'][-1]*1000:.0f} malloc {ts[name]['malloc'][-1]*1000:.0f}"
            for name in SHAPES), flush=True)

    for name in SHAPES:
        a = statistics.median(ts[name]["pool"])
        b = statistics.median(ts[name]["malloc"])
        print(f"{name:11s} pool {a*1000:7.1f} ms   malloc {b*1000:7.1f} ms   "
              f"malloc/pool {b/a:.4f}   delta {(b-a)*1000:+6.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
