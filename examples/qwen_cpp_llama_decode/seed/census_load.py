"""Wall time of a fresh process up to and including the tensor census read.

    python3 census_load.py <walk|general>

Times import -> LLMEngine(...) -> list(engine.model.named_parameters()), the
window the graded construction/dtype-check pass actually spans.
"""
import os
import sys
import time

arm = sys.argv[1]
os.environ["SPEC_CENSUS_WALK"] = "1" if arm == "walk" else "0"

t0 = time.perf_counter()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import LLMEngine

t1 = time.perf_counter()
eng = LLMEngine("/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B",
                lib_dir="/tmp/speccomp_models/llama_build_spec-0/bin")
t2 = time.perf_counter()
n = sum(1 for _ in eng.model.named_parameters())
t3 = time.perf_counter()
print(f"{arm:7s} import={t1 - t0:6.3f} construct={t2 - t1:6.3f} "
      f"census={t3 - t2:6.3f} total={t3 - t0:6.3f} tensors={n}", flush=True)
