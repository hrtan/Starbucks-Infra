#!/usr/bin/env python3
"""Differential check of the off-spec guard shapes between two builds.

Usage: python3 off_probe.py LIB_A LIB_B
Mirrors the grader's off-spec requests (off_batch8, off_long, off_eos) and
demands bit-identical tokens AND top-k logits from the parent build and the
specialised one. off_eos uses real tokenizer text so EOS can actually fire.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODEL = "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B"


def synth(b, lo, hi, new, eos):
    lens = [lo + (11 * i + 3) % (hi - lo + 1) for i in range(b)]
    prompts = []
    for i in range(b):
        base = 1000 + 7919 * i
        prompts.append([(base + 37 * j) % 150000 + 1 for j in range(lens[i])])
    return prompts, {"temperature": 0.0, "ignore_eos": eos}, new


def main():
    from engine import LLMEngine
    from transformers import AutoTokenizer

    A = LLMEngine(model_dir=MODEL, lib_dir=sys.argv[1])
    B = LLMEngine(model_dir=MODEL, lib_dir=sys.argv[2])

    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = ["The capital of France is", "Write a haiku about the sea."]
    eos_prompts = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]

    cases = {
        "off_batch8": synth(8, 24, 64, 6, True),
        "off_long":   synth(1, 900, 1200, 4, True),
        "off_eos":    (eos_prompts, {"temperature": 0.0, "ignore_eos": False}, 16),
        # plus the graded shapes themselves, bit-checked
        "b1_chat":    synth(1, 160, 288, 16, True),
        "b4_batch":   synth(4, 48, 192, 6, True),
    }

    bad = 0
    for name, (p, samp, new) in cases.items():
        ta, tb = A.generate(p, new, dict(samp)), B.generate(p, new, dict(samp))
        la, lb = A.generate_logits(p, min(new, 4), 5, dict(samp)), B.generate_logits(p, min(new, 4), 5, dict(samp))
        ok_t = ta == tb
        ok_l = repr(la) == repr(lb)
        print(f"{name:11s} tokens {'==' if ok_t else 'MISMATCH'}  logits {'==' if ok_l else 'MISMATCH'}"
              + ("" if ok_t else f"\n  A={ta}\n  B={tb}"))
        bad += (not ok_t) + (not ok_l)
    print("OFF-SPEC DIFFERENTIAL:", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
