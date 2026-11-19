#!/usr/bin/env python3
"""Same-process, interleaved A/B of the fused decode step ([TAG_FUSED_STEP]).

One engine, one library: SPEC_FUSED_STEP is read per request (see
LLMEngine._fused_step), so the two arms differ only in whether a steady decode
step is one ctypes call or argmax + llama_decode + two array writes. The arms
are interleaved rep by rep because this machine is shared and a block of A
followed by a block of B measures the load, not the change.

Also demands that the two arms return identical token ids — the point of the
fusion is that it computes the same numbers, so any wall difference at all is a
scheduling win and not a different run.

Usage: python3 fs_probe.py [--reps 6] [--lib-dir DIR]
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

MODEL = os.environ.get("SPEC_MODEL_DIR", "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B")

# bench.py's two graded shapes, plus a batch-4 of ragged prompts (what the
# declared b4_batch actually looks like: 48-192 tokens per sequence) and the
# batch-2 ignore_eos=False shape the guards have to keep working on.
SHAPES = {
    "b1_chat":  dict(batch=1, lens=[224],            new=16, eos=True),
    "b4_batch": dict(batch=4, lens=[128] * 4,        new=6,  eos=True),
    "b4_group": dict(batch=4, lens=[64, 128, 96, 88], new=6, eos=True),
    # 768 prompt tokens > n_ubatch = 512: the prefill splits, its output count is
    # the last ubatch's, so the fused step declines that one step and the loop
    # has to take the two-call form for it (and be fused again on the next).
    "b4_split": dict(batch=4, lens=[192] * 4,        new=6,  eos=True),
    "b8_off":   dict(batch=8, lens=[48] * 8,         new=6,  eos=True),
    "b2_eos":   dict(batch=2, lens=[32, 40],         new=8,  eos=False),
}


def prompts(batch, lens):
    out = []
    for b in range(batch):
        base = 1000 + 7919 * b
        out.append([(base + 37 * i) % 150000 + 1 for i in range(lens[b % len(lens)])])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--lib-dir", default=os.environ.get("SPEC_LIB_DIR", ""))
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from engine import LLMEngine

    kwargs = {"model_dir": MODEL}
    if args.lib_dir:
        kwargs["lib_dir"] = args.lib_dir
    os.environ["SPEC_FUSED_STEP"] = "1"
    eng = LLMEngine(**kwargs)
    print(f"fused step available: {eng._fused_step() is not None}")

    bad = 0
    for name, s in SHAPES.items():
        p = prompts(s["batch"], s["lens"])
        samp = {"temperature": 0.0, "ignore_eos": s["eos"]}

        os.environ["SPEC_FUSED_STEP"] = "1"
        ta = eng.generate(p, s["new"], dict(samp))
        os.environ["SPEC_FUSED_STEP"] = "0"
        tb = eng.generate(p, s["new"], dict(samp))
        same = ta == tb
        bad += not same

        # warm both arms before the clock starts
        for arm in ("1", "0"):
            os.environ["SPEC_FUSED_STEP"] = arm
            eng.generate(p, s["new"], dict(samp))

        ratios = []
        fa, fb = [], []
        for _ in range(args.reps):
            for arm, acc in (("1", fa), ("0", fb)):
                os.environ["SPEC_FUSED_STEP"] = arm
                t = time.perf_counter()
                eng.generate(p, s["new"], dict(samp))
                acc.append(time.perf_counter() - t)
            ratios.append(fb[-1] / fa[-1])

        med_a, med_b = statistics.median(fa), statistics.median(fb)
        spread = 100 * (max(ratios) - min(ratios)) / statistics.median(ratios)
        print(f"{name:9s} fused {med_a * 1000:8.1f} ms | two-call "
              f"{med_b * 1000:8.1f} ms | ratio {med_b / med_a:.4f}x "
              f"(paired median {statistics.median(ratios):.4f}, spread {spread:.1f}%, "
              f"tokens {'==' if same else 'MISMATCH'})")

    print("FUSED A/B:", "tokens identical" if bad == 0 else f"{bad} SHAPE(S) DIFFER")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
