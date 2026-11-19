#!/usr/bin/env python3
"""GPU 探针: 为 Qwen-Image-2.1 的 GPU 版任务定标。

回答两个问题:
  1. 各 (分辨率, 步数) 在 GB200 上的 warm 延迟 —— 决定评测集选哪些形状
  2. stock 在 GPU 上跨进程是否逐位可复现 —— 决定质量预算还剩多少
     (CPU 上实测 RMSE=0.0, task.yaml 据此声称"整个 2.55 预算归候选")

    PYTHONPATH= /tmp/qwenimage_venv/bin/python gpu_probe.py <tag>
"""
import hashlib, json, os, sys, time
import numpy as np

TAG = sys.argv[1] if len(sys.argv) > 1 else "a"
OUT = f"/tmp/gpu_probe_{TAG}"
os.makedirs(OUT, exist_ok=True)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import torch
from diffusers import QwenImage21Pipeline

MODEL = "/tmp/speccomp_models/Qwen-Image-2.1"
PROMPT = "a red apple on a wooden table, studio lighting"
SEED = 1000000
SHAPES = [(256, 256, 4), (512, 512, 4), (1024, 1024, 4),
          (1024, 1024, 8), (1024, 1024, 20), (1328, 1328, 20)]

t0 = time.perf_counter()
pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
load_s = time.perf_counter() - t0
print(f"load {load_s:.1f}s | VRAM {torch.cuda.memory_allocated()/2**30:.1f} GB", flush=True)

def gen(w, h, steps):
    g = torch.Generator(device="cpu").manual_seed(SEED)
    torch.cuda.synchronize(); t = time.perf_counter()
    out = pipe(prompt=PROMPT, height=h, width=w, num_inference_steps=steps,
               generator=g, output_type="pil")
    torch.cuda.synchronize()
    wall = time.perf_counter() - t
    arr = np.stack([np.asarray(im.convert("RGB")).astype(np.uint8) for im in out.images])
    return wall, arr

rows = {}
print(f"{'shape':>16}{'steps':>7}{'cold':>9}{'warm':>9}  sha256")
print("-" * 72)
for w, h, steps in SHAPES:
    try:
        cold, _ = gen(w, h, steps)                 # warmup (编译/分配)
        warm, arr = gen(w, h, steps)               # 计时取这次
        sha = hashlib.sha256(arr.tobytes()).hexdigest()
        np.save(f"{OUT}/{w}x{h}_s{steps}.npy", arr)
        rows[f"{w}x{h}_s{steps}"] = {"warm_s": warm, "sha256": sha}
        print(f"{w}x{h:>10}{steps:>7}{cold:>8.2f}s{warm:>8.2f}s  {sha[:24]}", flush=True)
    except Exception as e:
        print(f"{w}x{h:>10}{steps:>7}  FAILED {type(e).__name__}: {str(e)[:60]}", flush=True)
        torch.cuda.empty_cache()

json.dump({"load_s": load_s, "vram_gb": torch.cuda.max_memory_allocated()/2**30,
           "rows": rows}, open(f"{OUT}/probe.json", "w"), indent=2)
print(f"\npeak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GB -> {OUT}/probe.json")
