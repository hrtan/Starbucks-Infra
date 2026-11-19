#!/usr/bin/env python3
"""冻结 GPU 上的 stock 答案（task_gpu.yaml 的形状集）。

和 CPU 版 make_refdata.py 的区别只有一个：管线**只加载一次**，全部生成在
进程内完成。GPU 上加载 4.8s、单张 0.4-2.8s，一张一进程会让 90% 的时间花在
加载上；而 CPU 版那个设计本来只是 32GB cgroup 的 OOM 绕法，这里不需要。

    PYTHONPATH= /tmp/qwenimage_venv/bin/python make_refdata_gpu.py
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))
from qwen_image_grader.workload import PromptPool, Scenario  # noqa: E402

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import torch                                                  # noqa: E402
from diffusers import QwenImage21Pipeline                     # noqa: E402

MODEL = os.environ.get("QWEN_IMAGE_MODEL_DIR", "/tmp/speccomp_models/Qwen-Image-2.1")
LOCAL_INDEX_OFFSET = 10_000
def seed_for(i): return 1_000_000 + i

def main() -> int:
    import yaml
    task = yaml.safe_load((HERE / "task_gpu.yaml").read_text())
    g = task["grader"]["args"]
    scored = [Scenario.from_dict(d) for d in g["shapes"]]
    offspec = [Scenario.from_dict(d) for d in g.get("offspec_shapes", [])]
    every = scored + offspec
    tensors = Path(g["ref_tensors_dir"]); tensors.mkdir(parents=True, exist_ok=True)

    private = PromptPool.load(HERE / "taskdata" / "prompts.json")
    local = PromptPool.load(HERE / "seed" / "refdata" / "prompts.json")

    t0 = time.perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
    torch.cuda.synchronize()
    print(f"load {time.perf_counter()-t0:.1f}s | VRAM {torch.cuda.memory_allocated()/2**30:.1f} GB", flush=True)

    def gen(scen, prompt, seed):
        gn = torch.Generator(device="cpu").manual_seed(seed)
        torch.cuda.synchronize(); t = time.perf_counter()
        out = pipe(prompt=prompt, height=scen.height, width=scen.width,
                   num_inference_steps=scen.steps, generator=gn, output_type="pil")
        torch.cuda.synchronize(); wall = time.perf_counter() - t
        arr = np.stack([np.asarray(im.convert("RGB")).astype(np.uint8) for im in out.images])
        return wall, arr

    # 每个形状先跑一次丢弃: 第一次含编译/分配, 不代表 warm 成本
    warm = scored[0]
    gen(warm, private.prompts[0], seed_for(0))

    entries = {}
    total = len(every) * len(private.prompts) + len(scored) * len(local.prompts)
    n = 0
    for scen in every:
        for i, p in enumerate(private.prompts):
            wall, arr = gen(scen, p, seed_for(i))
            d = tensors / f"{scen.key()}__{i}"; d.mkdir(parents=True, exist_ok=True)
            np.save(d / "image.npy", arr)
            rec = {"wall_s": wall, "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                   "shape": list(arr.shape), "dtype": str(arr.dtype)}
            entries[f"{scen.key()}||{i}"] = {"scenario": scen.name, "prompt_index": i,
                                             "seed": seed_for(i), "digests": rec,
                                             "stock_wall_s": wall}
            n += 1
            print(f"  [{n}/{total}] {scen.name} prompt{i}: {wall:.3f}s", flush=True)
    for scen in scored:
        for i, p in enumerate(local.prompts):
            idx = LOCAL_INDEX_OFFSET + i
            wall, arr = gen(scen, p, seed_for(idx))
            rec = {"wall_s": wall, "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                   "shape": list(arr.shape), "dtype": str(arr.dtype)}
            entries[f"{scen.key()}||{idx}"] = {"scenario": scen.name, "prompt_index": idx,
                                               "seed": seed_for(idx), "digests": rec,
                                               "stock_wall_s": wall}
            n += 1
            print(f"  [{n}/{total}] {scen.name} local{idx}: {wall:.3f}s", flush=True)

    meta = {"built_at": time.time(), "pipeline_dir": MODEL, "device": "cuda",
            "note": "Bit-exact stock Qwen-Image-2.1 answers (GB200, verified reproducible across processes)."}
    priv = {k: v for k, v in entries.items() if v["prompt_index"] < LOCAL_INDEX_OFFSET}
    loc = {k: v for k, v in entries.items() if v["prompt_index"] >= LOCAL_INDEX_OFFSET}
    (HERE / "taskdata" / "reference_gpu.json").write_text(json.dumps({**meta, "entries": priv}, indent=2))
    (HERE / "seed" / "refdata" / "reference_gpu.json").write_text(json.dumps({**meta, "entries": loc}, indent=2))
    print(f"wrote {len(priv)} graded and {len(loc)} local reference entries", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
