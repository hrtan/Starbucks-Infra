#!/usr/bin/env python3
"""Local A/B harness for the Qwen-Image-2.1 specialisation (GPU).

    python3 bench.py                          # every scored shape, overlay on
    python3 bench.py --scenario s1024_4step --reps 3
    python3 bench.py --all                    # scored + off-spec shapes
    python3 bench.py --no-overlay             # stock, to re-measure the baseline

Run under the image-task venv:  PYTHONPATH= /tmp/qwenimage_venv/bin/python bench.py

It compares against stored stock answers in `refdata/reference_gpu.json`, so it
needs no second engine. The tier-3 quality (RMSE) gate is the grader's job;
locally a digest match proves "byte-identical to stock" and a digest change
means the grader will run its RMSE gate.

The scored set varies both resolution and step count: 1024x1024 at 8, 20 and 4
steps plus 768x768 at 8 steps. The off-spec shapes (1312x1312 and 512x512, both
20 steps) have no frozen stock answer in `refdata/`, so they are timed only --
run them with `--no-overlay` once to get their stock times.

The pipeline is loaded once and every request generates in-process, so a request
measures generation, not loading. Each bench run takes an exclusive GPU lock
(/tmp/qwen_image_gpu.lock) so that concurrent implement agents do not time each
other's kernels.

Its prompts are a fixed LOCAL set, not the graded ones, and its ratio is a
smoke test, not the score.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

MODEL_DIR = os.environ.get("QWEN_IMAGE_MODEL_DIR", "/tmp/qwen_image_local/model")
GPU_LOCK = os.environ.get("QWEN_IMAGE_GPU_LOCK", "/tmp/qwen_image_gpu.lock")

SCENARIOS = {
    # name -> (width, height, steps). Both dims must be multiples of 32 or the
    # pipeline silently resizes the request.
    # scored: same resolution at three step counts, plus one smaller size
    "s1024_8step": (1024, 1024, 8),     # 64x64 = 4096 tokens
    "s1024_20step": (1024, 1024, 20),
    "s1024_4step": (1024, 1024, 4),
    "s768_8step": (768, 768, 8),        # 48x48 = 2304 tokens
    # off-spec guard shapes (quality + no-regression checks in the grader)
    "off_1312_20step": (1312, 1312, 20),  # 82x82 = 6724 tokens
    "off_512_20step": (512, 512, 20),     # launch-bound
}

SCORED = ["s1024_8step", "s1024_20step", "s1024_4step", "s768_8step"]
OFFSPEC = ["off_1312_20step", "off_512_20step"]

LOCAL_INDEX_OFFSET = 10_000  # must match the reference builder


def scen_key(name, s):
    w, h, steps = s
    return f"{w}x{h}|s{steps}"


def image_digest(arr):
    return {
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        "shape": list(arr.shape), "dtype": str(arr.dtype),
    }


def load_refs():
    p = HERE / "refdata" / "reference_gpu.json"
    return json.loads(p.read_text()).get("entries", {}) if p.is_file() else {}


def rmse_vs(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def gpu_lock():
    """Exclusive lock: one bench run on the GPU at a time."""
    fh = open(GPU_LOCK, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"bench: waiting for {GPU_LOCK} (another bench is on the GPU)", flush=True)
        fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    ap.add_argument("--all", action="store_true", help="scored + off-spec shapes")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-images", default=None, metavar="DIR",
                    help="write each generated image here as .npy (stock reference run)")
    ap.add_argument("--compare", default=None, metavar="DIR",
                    help="compare against the .npy set in DIR and report image RMSE")
    args = ap.parse_args()

    lock = gpu_lock()

    if not args.no_overlay:
        sys.path.insert(0, str(HERE))
        import qispec
        qispec.install()
        print(f"overlay: {len(qispec.overlay_files())} file(s): {qispec.overlay_files()}")
    else:
        print("overlay: OFF (stock)")

    import torch
    torch.set_num_threads(int(os.environ.get("SPEC_THREADS", "4")))
    from diffusers import QwenImage21Pipeline

    ref = load_refs()
    prompts = json.loads((HERE / "refdata" / "prompts.json").read_text())["prompts"]

    t0 = time.perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
    if args.device != "cpu":
        pipe.to(args.device)
    print(f"load: {time.perf_counter() - t0:.1f}s")

    if args.scenario:
        names = args.scenario
    elif args.all or args.save_images or args.compare:
        names = SCORED + OFFSPEC
    else:
        names = SCORED

    ratios = []
    scored_ratios = []
    for name in names:
        w, h, steps = SCENARIOS[name]
        key = scen_key(name, SCENARIOS[name])
        times = []
        for rep in range(args.reps + 1):  # rep 0 is warm-up
            idx = rep % len(prompts)
            gen = torch.Generator(device="cpu").manual_seed(1_000_000 + LOCAL_INDEX_OFFSET + idx)
            t = time.perf_counter()
            out = pipe(prompt=prompts[idx], height=h, width=w,
                       num_inference_steps=steps, generator=gen, output_type="pil")
            if args.device != "cpu":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t
            arr = np.stack([np.asarray(im.convert("RGB")).astype(np.uint8)
                            for im in out.images], axis=0)
            if args.save_images:
                Path(args.save_images).mkdir(parents=True, exist_ok=True)
                np.save(Path(args.save_images) / f"{key}||{LOCAL_INDEX_OFFSET + idx}.npy", arr)
            if rep == 0:
                continue
            times.append(dt)
            bits = []
            want = ref.get(f"{key}||{LOCAL_INDEX_OFFSET + idx}")
            if want is None:
                bits.append("no stored stock answer")
            else:
                got = image_digest(arr)
                bits.append("byte-identical to stock" if got["sha256"] == want["digests"]["sha256"]
                            else "output changed vs stock")
            if args.compare:
                p = Path(args.compare) / f"{key}||{LOCAL_INDEX_OFFSET + idx}.npy"
                if p.is_file():
                    bits.append(f"rmse {rmse_vs(arr, np.load(p)):.3f}")
            print(f"  {name} rep{rep}: {dt:.3f}s  " + "  ".join(bits), flush=True)

        if times:
            med = statistics.median(times)
            stock = [v["stock_wall_s"] for k, v in ref.items() if k.startswith(key + "||")]
            line = f"{name}: median {med:.3f}s over {len(times)} rep(s)"
            if stock:
                r = statistics.median(stock) / med
                ratios.append(r)
                if name in SCORED:
                    scored_ratios.append(r)
                line += f"  | stock {statistics.median(stock):.3f}s  -> {r:.3f}x"
            print(line, flush=True)

    if len(scored_ratios) > 1:
        g = float(np.exp(np.mean(np.log(scored_ratios))))
        print(f"geomean over {len(scored_ratios)} scored shape(s): {g:.3f}x")
    lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())