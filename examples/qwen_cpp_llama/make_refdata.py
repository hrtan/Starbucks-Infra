#!/usr/bin/env python3
"""Freeze the reference engine's answers into `seed/refdata/reference.json`.

Runs the FROZEN reference engine (the bundled .so + wrapper in the grader, not
the seed copy) and stores token ids, top-k raw logits, the parameter-dtype
histogram and the reference's own timing for the local bench shapes.

    python3 examples/qwen_cpp_llama/make_refdata.py

Rebuilding the reference answers is rare: they live with the seed and are
regenerated only when the frozen build or the workload changes.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
THREADS = int(os.environ.get("SPEC_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

sys.path.insert(0, str(HERE / "seed"))
from bench import LOGIT_STEPS, SAMPLING, SHAPES, TOPK, dtype_hist, local_prompts  # noqa: E402


def main() -> int:
    model_dir = os.environ.get("SPEC_MODEL_DIR",
                               "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B")
    ref_dir = HERE / "grader" / "src" / "qwen_cpp_llama_grader" / "_reference_engine"
    import sys as _sys

    _sys.path.insert(0, str(HERE / "grader" / "src"))
    from qwen_cpp_llama_grader._reference_engine import LLMEngine

    engine = LLMEngine(model_dir, lib_dir=str(ref_dir / "bin"))

    out = {"model_dir": model_dir, "threads": THREADS, "rtol": 1e-4, "topk": TOPK,
           "dtypes": dtype_hist(engine.model), "shapes": {}}

    for name, s in SHAPES.items():
        prompts = local_prompts(s["batch"], s["prompt_len"])
        n = s["max_new_tokens"]
        tokens = [[int(t) for t in row] for row in engine.generate(prompts, n, dict(SAMPLING))]
        logits = engine.generate_logits(prompts, LOGIT_STEPS, TOPK, dict(SAMPLING))
        engine.generate(prompts, n, dict(SAMPLING))  # warm
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            engine.generate(prompts, n, dict(SAMPLING))
            ts.append(time.perf_counter() - t)
        out["shapes"][name] = {"tokens": tokens, "logits": logits,
                               "seed_time_s": statistics.median(ts)}
        print(f"{name}: {len(tokens)} rows, {statistics.median(ts) * 1000:.0f} ms")

    dst = HERE / "seed" / "refdata" / "reference.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {dst} ({dst.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())