"""Same-node A/B of the two census arms, with the timed legs after it.

    python3 ab_census.py <walk|general>

Pins the process to one CPU on one NUMA node before anything else (the box has
144 cpus across 2 nodes and the engine's weight arena follows the node the
thread happens to run on, which is worth ~30% of a local leg), constructs the
engine, runs the census exactly as the graded dtype check does, then times the
two declared shapes.
"""
import os
import statistics
import sys
import time

CPU = int(os.environ.get("AB_CPU", "4"))
os.sched_setaffinity(0, {CPU})

arm = sys.argv[1]
os.environ["SPEC_CENSUS_WALK"] = "1" if arm == "walk" else "0"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from engine import LLMEngine

t0 = time.perf_counter()
eng = LLMEngine("/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B",
                lib_dir="/tmp/speccomp_models/llama_build_spec-0/bin")
t1 = time.perf_counter()
hist = bench.dtype_hist(eng.model)
t2 = time.perf_counter()
print(f"{arm}: construct={t1 - t0:.3f}s census={t2 - t1:.3f}s "
      f"dtypes={ {k: v['tensors'] for k, v in hist.items()} }", flush=True)

for name in bench.SHAPES:
    s = bench.SHAPES[name]
    prompts = bench.local_prompts(s["batch"], s["prompt_len"])
    out = eng.generate(prompts, s["max_new_tokens"], dict(bench.SAMPLING))
    eng.generate(prompts, s["max_new_tokens"], dict(bench.SAMPLING))  # warm
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        again = eng.generate(prompts, s["max_new_tokens"], dict(bench.SAMPLING))
        ts.append(time.perf_counter() - t)
    assert again == out, f"{name}: tokens not reproducible"
    print(f"{arm}: {name} median {statistics.median(ts) * 1000:.0f} ms "
          f"({min(ts) * 1000:.0f}-{max(ts) * 1000:.0f})", flush=True)
