#!/usr/bin/env python3
"""Soak the persistent batch buffers across a mixed sequence of shapes.

Pooling only pays off when a slot is free, so the hazard it introduces is
staleness: a slot reused after a *different* shape must still behave like a
fresh allocation. This runs a long sequence of requests — batches 1/2/4/8,
lengths from 17 to 1200 tokens, ragged and equal, decode legs of 1..8 steps,
EOS allowed and ignored — and dumps every generated token plus the top-k
logits of every step to JSON.

Run it three ways and diff the files:

  python3 bb_soak.py out_cand.json                        # specialised paths on
  LLAMA_BATCH_EXT_SCRATCH=0 LLAMA_UBATCH_POOL=0 SPEC_BATCH_BUFFERS=0 \
      python3 bb_soak.py out_gen.json                     # general paths
  python3 bb_soak.py out_parent.json --lib-dir /tmp/lib_parent   # the parent build

Any difference is a stale-buffer bug, not a numeric one: none of these paths
touch the arithmetic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODEL = "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B"


def synth(b, lens):
    return [[(1000 + 7919 * i + 37 * j) % 150000 + 1 for j in range(lens[i])]
            for i in range(b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--lib-dir", default="")
    args = ap.parse_args()

    from engine import LLMEngine
    from transformers import AutoTokenizer

    kwargs = {"model_dir": MODEL}
    if args.lib_dir:
        kwargs["lib_dir"] = args.lib_dir
    eng = LLMEngine(**kwargs)

    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = ["The capital of France is", "Write a haiku about the sea.",
             "Explain briefly what a KV cache is:", "1, 2, 3, 4,"]
    real = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]

    # a mixed sequence: shape changes are what the pools have to survive.
    # total prompt tokens stay under n_batch (2048) - llama.cpp asserts that
    # per llama_decode call, so no arm of the engine can exceed it
    seq = []
    lens_pool = [17, 33, 48, 64, 65, 128, 129, 151, 192, 224, 256, 288, 300, 511, 512, 513,
                 768, 1023, 1200]
    k = 0
    for b in (1, 2, 4, 8, 4, 1, 8, 2):
        cap = max(17, 2000 // b)
        for _ in range(4):
            lens = [min(cap, lens_pool[(k + 3 * s + 7 * b) % len(lens_pool)])
                    for s in range(b)]
            seq.append((synth(b, lens), 1 + (k % 8), True))
            k += 1
    for t in real:                                  # real text, EOS may fire
        seq.append(([t], 8, False))
        seq.append(([t, t[:40]], 5, False))
    seq.append((real, 6, False))
    seq.append((synth(1, [1]), 4, True))            # degenerate: single token

    dump = []
    for p, n, ignore_eos in seq:
        sam = {"temperature": 0.0, "ignore_eos": ignore_eos}
        gen = eng.generate(p, n, dict(sam))
        lg = eng.generate_logits(p, min(n, 4), 5, dict(sam))
        dump.append({"b": len(p), "lens": [len(x) for x in p], "new": n,
                     "eos": ignore_eos,
                     "tokens": [[int(t) for t in row] for row in gen],
                     "logits": lg})

    Path(args.out).write_text(json.dumps(dump))
    print(f"soak: {len(seq)} requests -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
