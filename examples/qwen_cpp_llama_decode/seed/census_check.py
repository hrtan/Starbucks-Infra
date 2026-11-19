"""A/B the census arms inside the real class: same triples, timed.

    python3 -I census_check.py
"""
import os
import time
from pathlib import Path

from engine.llm import GgufTensorCensus, _gguf_walk_tensor_info

GGUF = Path("/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B/qwen2.5-0.5b-f16.gguf")


def triples(c):
    return [(p.name, p.dtype, p.numel()) for _n, p in c.named_parameters()]


os.environ["SPEC_CENSUS_WALK"] = "0"
t0 = time.perf_counter()
old = triples(GgufTensorCensus(GGUF))
t1 = time.perf_counter()

os.environ["SPEC_CENSUS_WALK"] = "1"
os.environ["SPEC_CENSUS_VERIFY"] = "1"
t2 = time.perf_counter()
new = triples(GgufTensorCensus(GGUF))
t3 = time.perf_counter()

print(f"general GGUFReader : {t1 - t0:.3f} s ({len(old)} entries)")
print(f"header walk+verify : {t3 - t2:.3f} s ({len(new)} entries)")
print(f"equal              : {old == new}")

# dtype histogram the grader compares, both arms
from collections import Counter
h_old = Counter(d for _n, d, _s in old)
h_new = Counter(d for _n, d, _s in new)
print(f"histograms equal   : {h_old == h_new}  {dict(h_new)}")

# fallback behaviour on files the walker must refuse
import struct
tmp = Path("/tmp/census_check")
tmp.mkdir(exist_ok=True)
for name, payload in [
    ("not_a_gguf.bin", b"NOPE" + os.urandom(4096)),
    ("truncated.bin", GGUF.open("rb").read(1 << 20)),
    ("swapped.bin", b"GGUF" + struct.pack(">I", 3) + os.urandom(4096)),
]:
    p = tmp / name
    p.write_bytes(payload)
    assert _gguf_walk_tensor_info(p) is None, name
    # and the general path still answers (by raising, exactly as before)
    os.environ["SPEC_CENSUS_WALK"] = "1"
    try:
        triples(GgufTensorCensus(p))
        print(f"{name}: walk returned a census for garbage -- BAD")
    except Exception as e:
        print(f"{name}: walk refused, general path raised {type(e).__name__}")

os.environ["SPEC_CENSUS_WALK"] = "0"
del os.environ["SPEC_CENSUS_WALK"]
