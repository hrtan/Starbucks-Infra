#!/usr/bin/env python3
"""Freeze the tier-3 quality set for the CPU line, with CPU reference labels.

    python3 tools/make_cpu_quality_refdata.py [--screen 1200] [--gate 200]

Two different things are borrowed from two different places, and keeping them
apart is the whole point of this script:

**The questions come from the GPU session's results** (`phase0/out/`), which
measured Qwen2.5-0.5B on MMLU with vLLM at bfloat16. Those per-question
correctness flags are used ONLY to pre-filter: a question the model gets wrong
carries no signal about a candidate, so screening the ones it got right is
just a cheaper way to find a usable set. That is guidance, and guidance is
allowed to come from another engine.

**The labels are regenerated here**, by this line's own float32 CPU reference
engine. They have to be: the gate asks "did the candidate answer this the way
the reference does", and the reference is the engine the grader runs, not
vLLM on a GB200. Using the GPU answers as labels would be grading engine B
with engine A's answer key -- the kind of mistake that looks like a working
gate for the whole run.

Only MMLU is used. It is `mc_letter`: one prefill, then the logits at the
first generated position scored over A/B/C/D. ARC-Easy in the same suite is
`mc_loglik`, which needs per-token prompt logprobs over four continuations --
an engine interface this line does not have, and not worth adding for a
second multiple-choice set.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "examples/vllm_spec/taskdata/quality/mmlu.json"
OUT = ROOT / "examples/qwen_cpu_t3/taskdata/quality"
MODEL = "/tmp/speccomp_models/Qwen2.5-0.5B"
LETTERS = ("A", "B", "C", "D")
TOPK = 200   # measured: the four letters rank 21-53 at an MMLU answer position,
             # so the default top-20 would silently drop some of them.


def letter_ids(tok):
    """Every token id whose text strips to a bare letter, by letter.

    Both "A" and " A" count, the same convention the GPU pass used when it
    read `info.decoded_token.strip()` out of vLLM's logprob table. The gate
    has to score the candidate the way the reference was scored.
    """
    out: dict[str, list[int]] = {L: [] for L in LETTERS}
    for L in LETTERS:
        for variant in (L, " " + L):
            ids = tok(variant, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                out[L].append(ids[0])
    return out


def grade(top_row, lids, gold):
    """(predicted index, correct) from one top-k row of (token id, logit)."""
    table = {int(t): float(v) for t, v in top_row}
    best, best_v = -1, None
    for i, L in enumerate(LETTERS):
        vals = [table[i2] for i2 in lids[L] if i2 in table]
        if not vals:
            continue
        v = max(vals)
        if best_v is None or v > best_v:
            best, best_v = i, v
    return best, best == gold


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", type=int, default=1200,
                    help="how many GPU-correct questions to re-measure here")
    ap.add_argument("--gate", type=int, default=200, help="size of the gated set")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT / "examples/qwen_cpu/grader/src"))
    from qwen_cpu_grader._reference_engine import LLMEngine

    src = json.loads(SRC.read_text(encoding="utf-8"))
    pool = [it for it in src["items"] if it.get("ref_correct")]
    print(f"MMLU: {len(src['items'])} items, {len(pool)} the GPU pass answered correctly")

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    screen = pool[:args.screen]

    tok = AutoTokenizer.from_pretrained(args.model)
    lids = letter_ids(tok)
    print(f"letter token ids: { {k: v for k, v in lids.items()} }")

    engine = LLMEngine(args.model)
    sampling = {"temperature": 0.0, "ignore_eos": True}
    kept, dropped, t0 = [], 0, time.time()
    for n, it in enumerate(screen, 1):
        ids = tok(it["prompt"])["input_ids"]
        rows = engine.generate_logits([ids], 1, TOPK, dict(sampling))
        pred, ok = grade(rows[0][0], lids, it["gold"])
        if ok:
            kept.append({**it, "cpu_ref_pred": pred, "cpu_ref_correct": True})
        else:
            dropped += 1
        if n % 50 == 0:
            rate = (time.time() - t0) / n
            print(f"  {n}/{len(screen)}  kept {len(kept)}  dropped {dropped}  "
                  f"{rate:.2f}s/q  eta {(len(screen) - n) * rate / 60:.0f} min",
                  flush=True)

    agree = len(kept) / max(len(screen), 1)
    print(f"\nCPU fp32 reference agrees with the GPU bf16 pass on "
          f"{len(kept)}/{len(screen)} = {agree:.1%} of GPU-correct questions")

    gate = kept[:args.gate]
    holdout = kept[args.gate:]
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "benchmark": "mmlu", "kind": "mc_letter", "topk": TOPK,
        "model": args.model, "seed": args.seed,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reference_engine": "qwen_cpu_grader._reference_engine (PyTorch, float32, 1 thread)",
        "selection": ("questions the GPU/vLLM/bf16 pass answered correctly, re-measured "
                      "and kept only where this line's own float32 CPU reference also "
                      "answers correctly"),
        "screened": len(screen), "kept": len(kept), "agreement": agree,
        "n_gate": len(gate), "n_holdout": len(holdout),
        "acc_ref_by_construction": 1.0,
    }
    (OUT / "mmlu.json").write_text(json.dumps(
        {"meta": meta, "items": kept}, ensure_ascii=False), encoding="utf-8")
    (OUT / "splits.json").write_text(json.dumps(
        {"gate": [it["id"] for it in gate],
         "holdout": [it["id"] for it in holdout]}), encoding="utf-8")
    print(f"wrote {OUT/'mmlu.json'}  gate={len(gate)}  holdout={len(holdout)}")
    print(f"total {(time.time() - t0) / 60:.0f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
