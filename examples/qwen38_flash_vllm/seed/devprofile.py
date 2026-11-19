#!/usr/bin/env python3
"""Where does the time go -- for stock, or for YOUR overlay -- per shape, per kernel.

    python3 devprofile.py                       # your overlay, every scored shape
    python3 devprofile.py --no-overlay          # stock vLLM
    python3 devprofile.py --scenario chat_1k --scenario ctx_240k

One engine load (~7 min) plus ~5 min of runs under nsys (with
``--cuda-graph-trace=node``, so the kernels inside the decode CUDA graphs are
seen). Each shape runs twice: "prefill" (every row generates 1 token) and
"decode" (the shape's length, long ones capped by ``--decode-cap``; per-token
cost is unchanged by the cap). decode minus prefill is the decode phase.

What the report says:

* GPU idle = 1 - (union of kernel/memcpy time) / untimed wall time: the share
  of the wall clock the GPU waited on the host. Removing ALL of it is the
  ceiling of every host-side change (scheduler, Python, step loop, output
  path); the last line prints that ceiling as a geomean over the shapes run.
* The category split and the top kernels of the decode phase: what a device
  change would have to beat.

Measured on stock (2026-11-03): decode is GPU-bound (idle 1-5%), so the
host-side ceiling is ~1.065x; a decode step is ~1700 kernels of ~3 us, ~3.5x
off its HBM byte floor; dense BF16 GEMMs 44%, routed MoE 19%,
hyper-connections 12%, elementwise 9%, GatedDeltaNet 6%, QSA sparse attention
4%, PLE <1%.

The trace and the report are kept under /tmp/q38prof_<time>/ (not the repo).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  -- host env fixes, ENGINE, SCENARIOS, prompts, GPU lock

SCORED = [n for n, s in bench.SCENARIOS.items() if s.get("scored", True)]
# Decode tokens traced per shape; a full 16k-token trace is tens of millions of records.
DEFAULT_CAP = {"ctx_32k": 1024, "gen_16k": 2048}

# First match wins; the order matters (MoE GEMMs before the generic GEMM bucket).
CATS = [
    ("hyperconn", r"_hc_|hc_down|hcdown"),
    ("moe", r"moe|expert|routing|permute|finalize|bmm_|activationdeepseek"),
    ("linear_attn", r"gdn|delta|causal_conv|conv1d|_fused_post_conv|layer_norm_fwd"),
    ("sparse_attn", r"qsa|flash|fmha|attn|topk|merge_attn|reshape_and_cache|rotary|rope"),
    ("sample_spec", r"sample|argmax|rejection|logits_stats|resample|draft"),
    ("ple", r"ple_|_ple|ngram|embed"),
    ("fp4_quant", r"cvt_fp16_to_fp4|fp4_sf"),
    ("gemm", r"nvjet|gemm|splitkreduce|cutlass|cublas|dot_kernel|reduce_1block|gemv"),
    ("torch_elem", r"elementwise|reduce_kernel|index|norm|silu|act_and_mul|cat_|copy|fill"),
]


def cat_of(name: str) -> str:
    n = name.lower()
    for c, rx in CATS:
        if re.search(rx, n):
            return c
    return "other"


# --- inner: the traced workload ---------------------------------------------------

def inner(a) -> int:
    if not a.no_overlay:
        import q38spec

        q38spec.install()
    import torch
    from vllm import LLM, SamplingParams

    refdata = HERE / "refdata"
    ref = json.loads((refdata / "reference.json").read_text())
    passages = bench.read_passages(refdata)
    t0 = time.perf_counter()
    llm = LLM(model=bench.MODEL_DIR, **bench.ENGINE)
    print(f"PROFILE load {time.perf_counter() - t0:.0f}s", flush=True)

    cap = dict(DEFAULT_CAP)
    if a.decode_cap:
        cap = {n: a.decode_cap for n in SCORED}
    configs = []
    for name in a.scenario or SCORED:
        scen = bench.SCENARIOS[name]
        entry = ref["entries"][name][0]
        prompts, lengths = bench.request(scen, entry, passages, refdata / "images")
        configs.append((name, "prefill", prompts, [1] * len(lengths)))
        configs.append((name, "decode", prompts, [min(n, cap[name]) if name in cap else n
                                                  for n in lengths]))

    def go(prompts, lengths):
        params = [SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True) for n in lengths]
        torch.cuda.synchronize()
        t = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t, sum(len(o.outputs[0].token_ids) for o in outs)

    walls = {}
    for name, cfg, prompts, lengths in configs:        # untraced: the wall clock
        go(prompts, lengths)
        runs = [go(prompts, lengths) for _ in range(3)]
        walls[f"{name}|{cfg}"] = {"wall_s": statistics.median(t for t, _ in runs),
                                  "tokens": runs[0][1], "rows": len(lengths)}
        print(f"PROFILE wall {name:10s} {cfg:7s} {walls[f'{name}|{cfg}']['wall_s']:.3f}s",
              flush=True)
    torch.cuda.profiler.start()                        # traced: the kernels
    for name, cfg, prompts, lengths in configs:
        torch.cuda.nvtx.range_push(f"{name}|{cfg}")
        go(prompts, lengths)
        torch.cuda.nvtx.range_pop()
    torch.cuda.profiler.stop()
    (Path(a.outdir) / "walls.json").write_text(json.dumps(walls, indent=1))
    print("PROFILE done", flush=True)
    return 0


# --- analysis --------------------------------------------------------------------

def _union(iv) -> int:
    iv.sort()
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + ((ce - cs) if cs is not None else 0)


def analyse(db: Path, walls: dict, top: int) -> str:
    con = sqlite3.connect(db)
    names = dict(con.execute("select id, value from StringIds"))
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    kern, mcpy = "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY"
    for t in (kern, mcpy):
        if t in tables:
            con.execute(f"create index if not exists ix_{t} on {t}(start)")
    stats = {}
    for text, rs, re_ in con.execute("select text, start, end from NVTX_EVENTS "
                                     "where text like '%|%' and end is not null"):
        per_k, iv = defaultdict(lambda: [0, 0]), []
        for s, e, sid in con.execute(f"select start, end, shortName from {kern} "
                                     "where start >= ? and start < ?", (rs, re_)):
            k = per_k[names.get(sid, "?")]
            k[0] += e - s
            k[1] += 1
            iv.append((s, e))
        if mcpy in tables:
            for s, e in con.execute(f"select start, end from {mcpy} where start >= ? "
                                    "and start < ?", (rs, re_)):
                k = per_k["memcpy"]
                k[0] += e - s
                k[1] += 1
                iv.append((s, e))
        stats[text] = {"busy": _union(iv), "k": dict(per_k)}

    lines, ceilings = [], []
    order = [c for c, _ in CATS] + ["other", "memcpy"]

    def cats(kd):
        out = defaultdict(int)
        for k, (ns, _n) in kd.items():
            out["memcpy" if k == "memcpy" else cat_of(k)] += ns
        return out

    for key in sorted({t.split("|")[0] for t in stats}, key=lambda n: SCORED.index(n)
                      if n in SCORED else 99):
        p, d = stats.get(f"{key}|prefill"), stats.get(f"{key}|decode")
        wp, wd = walls.get(f"{key}|prefill"), walls.get(f"{key}|decode")
        if not (p and d and wp and wd):
            continue
        idle_all = max(0.0, 1 - d["busy"] / 1e9 / wd["wall_s"])
        ceilings.append(1 / (1 - idle_all) if idle_all < 1 else 1.0)
        dk = {k: (v[0] - p["k"].get(k, [0, 0])[0], v[1] - p["k"].get(k, [0, 0])[1])
              for k, v in d["k"].items()}
        dec_wall = wd["wall_s"] - wp["wall_s"]
        dec_busy = (d["busy"] - p["busy"]) / 1e9
        toks = (wd["tokens"] - wp["tokens"]) / max(1, wd["rows"])
        c = cats(dk)
        tot = sum(v for v in c.values() if v > 0) or 1
        calls = sum(n for _, n in dk.values() if n > 0)
        lines.append(f"\n=== {key}: wall {wd['wall_s']:.3f}s (prefill {wp['wall_s']:.3f}s), "
                     f"GPU idle {idle_all * 100:.1f}% of the run, "
                     f"{max(0.0, 1 - p['busy'] / 1e9 / wp['wall_s']) * 100:.0f}% of prefill")
        if toks > 0:
            lines.append(f"    decode: {dec_wall / toks * 1e3:.2f} ms/token/row, GPU idle "
                         f"{max(0.0, 1 - dec_busy / dec_wall) * 100 if dec_wall > 0 else 0:.1f}%, "
                         f"{calls / toks:.0f} kernels per token")
        lines.append("    " + "  ".join(f"{k} {c[k] / tot * 100:.1f}%" for k in order
                                         if c.get(k, 0) / tot >= 0.005))
        ranked = sorted(dk.items(), key=lambda x: -x[1][0])[:top]
        for k, (ns, n) in ranked:
            lines.append(f"      {ns / tot * 100:5.1f}%  {n:7d} calls  {ns / max(n, 1) / 1e3:7.1f} us"
                         f"  {cat_of(k) if k != 'memcpy' else 'memcpy':11s} {k[:90]}")
    if ceilings:
        g = math.exp(sum(math.log(x) for x in ceilings) / len(ceilings))
        lines.append(f"\nHOST-SIDE CEILING: removing every microsecond of GPU idle time would "
                     f"make these shapes {g:.3f}x faster (geomean). Beyond that, only device "
                     f"work is left.")
    return "\n".join(lines)


def outer(a) -> int:
    nsys = shutil.which("nsys") or "/usr/local/bin/nsys"
    if not Path(nsys).is_file():
        print("nsys not found; this tool needs Nsight Systems")
        return 2
    out = Path(f"/tmp/q38prof_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True)
    child = [sys.executable, str(Path(__file__).resolve()), "--inner", "--outdir", str(out)]
    if a.no_overlay:
        child.append("--no-overlay")
    for n in a.scenario or []:
        child += ["--scenario", n]
    if a.decode_cap:
        child += ["--decode-cap", str(a.decode_cap)]
    cmd = [nsys, "profile", "-t", "cuda,nvtx", "-s", "none", "--cpuctxsw=none",
           "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
           "--capture-range-end=stop", "-o", str(out / "trace"), "-f", "true", *child]
    env = dict(os.environ, Q38_GPU_LOCK_HELD="1")
    print(f"profiling {'stock' if a.no_overlay else 'the overlay'} -> {out}", flush=True)
    rc = subprocess.call(cmd, env=env)
    rep = out / "trace.nsys-rep"
    if rc != 0 or not rep.is_file():
        print(f"the traced run failed (exit {rc})")
        return 1
    subprocess.run([nsys, "export", "--type", "sqlite", "-o", str(out / "trace.sqlite"), "-f",
                    "true", str(rep)], capture_output=True)
    text = analyse(out / "trace.sqlite", json.loads((out / "walls.json").read_text()), a.top)
    (out / "report.txt").write_text(text + "\n")
    print(text)
    print(f"\n(report, trace and sqlite in {out})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-overlay", action="store_true", help="profile stock vLLM")
    ap.add_argument("--scenario", action="append", help="limit to these scored shapes")
    ap.add_argument("--decode-cap", type=int, help="cap every shape's decode at N tokens")
    ap.add_argument("--top", type=int, default=12, help="top decode kernels listed per shape")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--outdir", help=argparse.SUPPRESS)
    a = ap.parse_args()
    bad = [n for n in a.scenario or [] if n not in SCORED]
    if bad:
        print(f"not a scored shape: {', '.join(bad)}; choose from {', '.join(SCORED)}")
        return 2
    if a.inner:
        return inner(a)
    if os.environ.get("Q38_GPU_LOCK_HELD") == "1":
        return outer(a)
    with bench._open_gpu_lock(bench.GPU_LOCK) as lock:
        print(f"waiting for the GPU lock ({bench.GPU_LOCK}) ...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return outer(a)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    sys.exit(main())
