"""Where does stock vLLM's time go on each scored qwen38 shape?

Run under nsys with --capture-range=cudaProfilerApi. Phase 1 (outside the capture)
times every config with no profiler attached; phase 2 runs each config once inside
the capture, wrapped in an NVTX range "scenario|config", so the kernel trace can be
cut per config and set against the untraced wall time.

Configs per scenario: "prefill" (every row generates 1 token) and "decode" (the
scenario's max_new_tokens, capped where a full trace would be tens of millions of
kernel records). decode minus prefill is the decode phase.
"""
import fcntl
import importlib.util
import json
import statistics
import sys
import time

BENCH = "/mnt/workspace/tanhaoru_thr/iterate/v1/examples/qwen38_flash_vllm/seed/bench.py"
OUT = "/tmp/q38_profile/walls.json"
# Decode tokens profiled per scenario; None = the scenario's own max_new_tokens.
CAP = {"chat_1k": None, "prefill_4k": None, "ctx_32k": 1024, "ctx_128k": None,
       "ctx_240k": None, "gen_16k": 2048, "batch8_2k": None, "mm_1024": None}

spec = importlib.util.spec_from_file_location("bench", BENCH)   # sets the host env fixes
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

import torch                      # noqa: E402
from vllm import LLM, SamplingParams   # noqa: E402

lock = bench._open_gpu_lock(bench.GPU_LOCK)
fcntl.flock(lock, fcntl.LOCK_EX)

refdata = bench.HERE / "refdata"
ref = json.loads((refdata / "reference.json").read_text())
passages = bench.read_passages(refdata)
images = refdata / "images"

t0 = time.perf_counter()
llm = LLM(model=bench.MODEL_DIR, **bench.ENGINE)
print(f"PROFILE load {time.perf_counter() - t0:.1f}s", flush=True)

configs = []
for name, cap in CAP.items():
    scen = bench.SCENARIOS[name]
    entry = ref["entries"][name][0]
    prompts, lengths = bench.request(scen, entry, passages, images)
    n_dec = [min(l, cap) if cap else l for l in lengths]
    configs.append((name, "prefill", prompts, [1] * len(lengths)))
    configs.append((name, "decode", prompts, n_dec))


def go(prompts, lengths):
    params = [SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True) for n in lengths]
    torch.cuda.synchronize()
    t = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    torch.cuda.synchronize()
    return time.perf_counter() - t, sum(len(o.outputs[0].token_ids) for o in outs)


walls = {}
for name, cfg, prompts, lengths in configs:          # phase 1: untraced
    go(prompts, lengths)                             # warm-up
    ts = [go(prompts, lengths) for _ in range(3)]
    walls[f"{name}|{cfg}"] = {"wall_s": statistics.median(t for t, _ in ts),
                              "walls": [t for t, _ in ts], "tokens": ts[0][1],
                              "rows": len(lengths), "prompt_len": bench.SCENARIOS[name]["prompt_len"]}
    print(f"PROFILE wall {name:10s} {cfg:7s} {walls[f'{name}|{cfg}']['wall_s']:.3f}s "
          f"({ts[0][1]} tokens)", flush=True)
    json.dump(walls, open(OUT, "w"), indent=1)

torch.cuda.profiler.start()                          # phase 2: traced
for name, cfg, prompts, lengths in configs:
    torch.cuda.nvtx.range_push(f"{name}|{cfg}")
    dt, _ = go(prompts, lengths)
    torch.cuda.nvtx.range_pop()
    walls[f"{name}|{cfg}"]["traced_wall_s"] = dt
    print(f"PROFILE traced {name:10s} {cfg:7s} {dt:.3f}s", flush=True)
torch.cuda.profiler.stop()
json.dump(walls, open(OUT, "w"), indent=1)
print("PROFILE done", flush=True)
