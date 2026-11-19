"""census_parse_seconds_ratio: median of 5 in-process reads of each arm.

    python3 -I census_ratio.py
"""
import statistics
import time

from engine.llm import GgufTensorCensus, _gguf_walk_tensor_info
from gguf.gguf_reader import GGUFReader

GGUF = "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B/qwen2.5-0.5b-f16.gguf"


def general():
    out = []
    for t in GGUFReader(GGUF).tensors:
        dtype = getattr(t.tensor_type, "name", str(int(t.tensor_type)))
        n = 1
        for d in t.shape:
            n *= d
        out.append((t.name, dtype, int(n)))
    return out


def walk():
    return _gguf_walk_tensor_info(GGUF)


def timed(fn, reps=5):
    ts, res = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), res


# one warm pass each so neither arm is timed on its import/page faults
general()
walk()
g, gres = timed(general)
w, wres = timed(walk)
print(f"general (GGUFReader): median {g:.3f} s")
print(f"walk   (header)     : median {w:.3f} s")
print(f"ratio  general/walk : {g / w:.1f}x   cut {g - w:.3f} s")
print(f"identical           : {gres == wres}  ({len(wres)} entries)")
assert gres == wres
