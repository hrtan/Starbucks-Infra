#!/usr/bin/env python3
"""Local correctness + timing harness for the llama.cpp engine. `python3 bench.py`

Checks the candidate engine against the grader's tier-1 contract without a
second engine: token equality and raw-logit agreement against the frozen
reference answers in `refdata/reference.json`, and the parameter-dtype
histogram against the reference's (the real GGUF census).

Important: bench.py does NOT rebuild the C++. It assumes `libllama.so` for this
checkout already exists. Run it from a checkout that the grader's build step
(or your own `python3 -c "from engine import LLMEngine; LLMEngine(...)"`) has
already compiled, or let `--build` trigger construction — the build happens at
engine construction, untimed, the same as in the grader.

Its prompts are a fixed local set, NOT the graded ones, and the timing is a
smoke test, not the score.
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
THREADS = int(os.environ.get("SPEC_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

RTOL = 1e-4
TOPK = 20
LOGIT_STEPS = 8

SHAPES = {
    "b1_chat": {"batch": 1, "prompt_len": 224, "max_new_tokens": 16},
    "b4_batch": {"batch": 4, "prompt_len": 128, "max_new_tokens": 8},
}
SAMPLING = {"temperature": 0.0, "ignore_eos": True}


def local_prompts(batch: int, prompt_len: int) -> list[list[int]]:
    """Deterministic token ids, no tokenizer needed, stable across machines.

    The ids must be valid Qwen2.5 tokens (0..151935); these stay inside the
    range and are drawn to look like plausible traffic.
    """
    out = []
    for b in range(batch):
        base = 1000 + 7919 * b
        out.append([(base + 37 * i) % 150000 + 1 for i in range(prompt_len)])
    return out


def dtype_hist(model) -> dict:
    hist: dict = {}
    for name, t in model.named_parameters():
        e = hist.setdefault(str(t.dtype), {"tensors": 0, "example": name})
        e["tensors"] += 1
    return hist


def worst_logit_rel(ref: list, got: list) -> tuple[float, str]:
    worst, where = 0.0, ""
    if len(ref) != len(got):
        return float("inf"), f"{len(ref)} requests of logits vs {len(got)}"
    for i, (rs, cs) in enumerate(zip(ref, got, strict=True)):
        if len(rs) != len(cs):
            return float("inf"), f"request {i}: {len(rs)} steps vs {len(cs)}"
        for step, (rrow, crow) in enumerate(zip(rs, cs, strict=True)):
            cmap = {int(t): float(v) for t, v in crow}
            for t, rv in ((int(t), float(v)) for t, v in rrow):
                cv = cmap.get(t)
                if cv is None:
                    continue
                denom = abs(rv)
                rel = abs(cv - rv) / denom if denom else (0.0 if cv == rv else float("inf"))
                if rel > worst:
                    worst, where = rel, f"request {i} step {step} token {t}: {rv:.6g} vs {cv:.6g}"
    return worst, where


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-logits", action="store_true")
    ap.add_argument("--model-dir", default=os.environ.get(
        "SPEC_MODEL_DIR", "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B"))
    ap.add_argument("--lib-dir", default=os.environ.get("SPEC_LIB_DIR", ""))
    ap.add_argument("--build", action="store_true", help="recompile cpp/ (via LLMEngine)")
    args = ap.parse_args()

    if args.shape and args.shape not in SHAPES:
        print(f"unknown --shape {args.shape!r}; known: {', '.join(SHAPES)}", file=sys.stderr)
        return 2

    sys.path.insert(0, str(HERE))
    from engine import LLMEngine

    ref_path = HERE / "refdata" / "reference.json"
    if not ref_path.exists():
        print(f"no {ref_path}; regenerate with make_refdata.py", file=sys.stderr)
        return 2
    refdata = json.loads(ref_path.read_text(encoding="utf-8"))

    kwargs = {"model_dir": args.model_dir}
    if args.lib_dir:
        kwargs["lib_dir"] = args.lib_dir
    elif not args.build:
        # Without --build and without --lib-dir, prefer a prebuilt checkout lib.
        for cand in (HERE / "build" / "bin", HERE.parent / "build" / "bin"):
            if (cand / "libllama.so").exists():
                kwargs["lib_dir"] = str(cand)
    t0 = time.perf_counter()
    engine = LLMEngine(**kwargs)
    load_s = time.perf_counter() - t0
    print(f"construction (incl. any build): {load_s:.1f}s  (untimed for score)")

    got_dt = dtype_hist(engine.model)
    ref_dt = refdata["dtypes"]
    if {k: v["tensors"] for k, v in got_dt.items()} != {k: v["tensors"] for k, v in ref_dt.items()}:
        print(f"FAIL dtypes: reference {ref_dt} vs candidate {got_dt}")
        return 1
    print("dtypes: " + ", ".join(f"{k} x{v['tensors']}" for k, v in sorted(got_dt.items())) + "  OK")

    names = [args.shape] if args.shape else list(SHAPES)
    ratios, failed = [], False
    for name in names:
        s = SHAPES[name]
        stored = refdata["shapes"][name]
        prompts = local_prompts(s["batch"], s["prompt_len"])
        n = s["max_new_tokens"]

        out = engine.generate(prompts, n, dict(SAMPLING))
        out = [[int(t) for t in row] for row in out]
        if out != stored["tokens"]:
            bad = next((i for i, (a, b) in enumerate(zip(out, stored["tokens"], strict=False)) if a != b), 0)
            print(f"FAIL {name}: token ids differ (row {bad})\n  got      {out[bad][:8]}\n"
                  f"  expected {stored['tokens'][bad][:8]}")
            failed = True
            continue

        if not args.no_logits:
            lg = engine.generate_logits(prompts, LOGIT_STEPS, TOPK, dict(SAMPLING))
            rel, where = worst_logit_rel(stored["logits"], lg)
            if rel > RTOL:
                print(f"FAIL {name}: logits off by {rel:.2e} (tol {RTOL:.0e})\n  {where}")
                failed = True
                continue
            print(f"  {name}: logits worst {rel:.2e} of {RTOL:.0e}  OK")

        engine.generate(prompts, n, dict(SAMPLING))  # warm
        ts = []
        for _ in range(args.reps):
            t = time.perf_counter()
            engine.generate(prompts, n, dict(SAMPLING))
            ts.append(time.perf_counter() - t)
        med = statistics.median(ts)
        seed_s = stored["seed_time_s"]
        ratios.append(seed_s / med if med > 0 else 0.0)
        print(f"  {name}: {med * 1000:.0f} ms ({med / n * 1000:.1f} ms/step, "
              f"spread {100 * (max(ts) - min(ts)) / med:.1f}%) vs seed {seed_s * 1000:.0f} ms "
              f"-> {seed_s / med:.3f}x")

    if failed:
        print("\nCORRECTNESS FAILED — the grader would score this 0.")
        return 1
    if ratios:
        geo = statistics.geometric_mean([max(r, 1e-9) for r in ratios])
        print(f"\nall shapes exact. local geomean {geo:.3f}x (smoke test only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())