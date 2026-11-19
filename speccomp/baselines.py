"""Strong off-the-shelf baselines on exactly the grader's workload.

    python -m speccomp.baselines --task examples/qwen_decode/task.yaml [--engine path/to/engine_parent]

A specialisation result is only meaningful against the best thing one could
have used instead. For every scenario this times, warm and synchronised:

- ``seed``          the general engine the compiler starts from (the reference)
- ``hf_eager``      transformers ``generate`` (greedy, float32, TF32 off)
- ``hf_compiled``   transformers with a static KV cache + ``torch.compile``
- ``vllm``          vLLM, float32, CUDA graphs on (enforce_eager=False)
- ``candidate``     optionally, an evolved engine (``--engine``)

and reports whether each one's greedy ids equal the seed's — a fast baseline
that is not token-exact is not a lossless alternative, and the table says so.
Each system runs in its own subprocess so they cannot interfere.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

_RUNNER = r"""
import json, statistics, sys, time
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
system, model_dir, payload_path, engine_parent = sys.argv[1:5]
payload = json.load(open(payload_path))
reps = payload["reps"]

def timed(fn, prompts, n):
    fn(prompts, n)  # warm-up at the same shapes
    torch.cuda.synchronize()
    ts, out = [], None
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter()
        out = fn(prompts, n)
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return statistics.median(ts), out

if system in ("seed", "candidate"):
    sys.path.insert(0, engine_parent)
    from engine import LLMEngine
    eng = LLMEngine(model_dir)
    sp = {"temperature": 0.0, "ignore_eos": True}
    fn = lambda prompts, n: eng.generate(prompts, n, sp)
elif system.startswith("hf_"):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()
    kw = {}
    if system == "hf_compiled":
        # Static cache + default inductor mode. `mode="reduce-overhead"` (the
        # inductor CUDA-graph path) segfaults on this transformers/torch pair
        # while capturing the static cache's `cumulative_length.add_`, so the
        # compiled baseline is compile-without-graphs rather than nothing.
        model.generation_config.cache_implementation = "static"
        model.forward = torch.compile(model.forward)
    def fn(prompts, n):
        L = max(len(p) for p in prompts)
        ids = torch.tensor([[0] * (L - len(p)) + p for p in prompts], device="cuda")
        att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device="cuda")
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=n, min_new_tokens=n,
                                 do_sample=False, pad_token_id=0)
        return out[:, L:].tolist()
elif system == "vllm":
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_dir, dtype="float32", enforce_eager=False, gpu_memory_utilization=0.3,
              seed=0, max_model_len=2048)
    def fn(prompts, n):
        sp = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
        res = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        return [list(r.outputs[0].token_ids) for r in res]
else:
    raise SystemExit(f"unknown system {system}")

results = {}
for s in payload["scenarios"]:
    t, out = timed(fn, s["prompts"], s["n"])
    results[s["name"]] = {"time_s": t, "out": out}
print("<<<BASE>>>" + json.dumps(results))
"""


def build_payload(task: Path, reps: int, seed: int) -> tuple[dict, str]:
    from simpleevolve.config import load_config

    config, task_dir = load_config(task)
    sys.path.insert(0, str(task_dir / "grader" / "src"))
    from qwen_decode_grader.workload import PromptFactory, Scenario  # noqa: E402

    model_dir = config.grader.args["model_dir"]
    factory = PromptFactory(task_dir / "taskdata" / "passages.json", Path(model_dir))
    rng = random.Random(seed)
    scenarios = []
    for d in config.grader.args["scenarios"]:
        s = Scenario.from_dict(d)
        scenarios.append({"name": s.name, "n": s.max_new_tokens, "prompts": factory.batch(rng, s)})
    return {"reps": reps, "scenarios": scenarios}, model_dir


# vLLM initialises a one-rank process group even for a single GPU, and gloo
# picks its interface from the environment. In this container the default pick
# (`bond1`) does not exist, so the engine core dies with "Unable to find address
# for: bond1"; naming a real interface is the whole fix.
_ENV = {"GLOO_SOCKET_IFNAME": "eth0", "VLLM_HOST_IP": "127.0.0.1"}


def run_system(system: str, model_dir: str, payload_path: Path, engine_parent: str, timeout: int) -> dict:
    import os

    proc = subprocess.run([sys.executable, "-c", _RUNNER, system, model_dir, str(payload_path), engine_parent],
                          capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, **_ENV})
    for line in proc.stdout.splitlines():
        if line.startswith("<<<BASE>>>"):
            return json.loads(line[len("<<<BASE>>>"):])
    return {"error": (proc.stderr or proc.stdout)[-1500:]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--engine", type=str, default="", help="directory containing an evolved engine/ package")
    ap.add_argument("--systems", default="seed,hf_eager,hf_compiled,vllm")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    payload, model_dir = build_payload(args.task, args.reps, args.seed)
    task_dir = args.task.resolve().parent
    payload_path = Path("/tmp/speccomp_baseline_payload.json")
    payload_path.write_text(json.dumps(payload))
    systems = args.systems.split(",") + (["candidate"] if args.engine else [])

    table = {}
    for system in systems:
        parent = args.engine if system == "candidate" else str(task_dir / "seed")
        print(f"... {system}", flush=True)
        table[system] = run_system(system, model_dir, payload_path, parent, args.timeout)

    ref = table.get("seed", {})
    rows = []
    for system, res in table.items():
        if "error" in res:
            rows.append(f"{system:12s} FAILED: {res['error'].strip().splitlines()[-1][:160]}")
            continue
        cells = []
        for s in payload["scenarios"]:
            r = res[s["name"]]
            exact = "exact" if ref and r["out"] == ref.get(s["name"], {}).get("out") else "NOT exact"
            speed = ref[s["name"]]["time_s"] / r["time_s"] if ref and "error" not in ref else float("nan")
            cells.append(f"{s['name']}: {r['time_s'] * 1000:8.1f} ms ({speed:5.2f}x vs seed, {exact})")
        rows.append(f"{system:12s} " + " | ".join(cells))
    report = "\n".join(rows)
    print(report)
    if args.out:
        args.out.write_text(json.dumps({"table": {k: {n: {kk: vv for kk, vv in v.items() if kk != "out"}
                                                     for n, v in res.items()} if "error" not in res else res
                                                 for k, res in table.items()},
                                        "report": report}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
