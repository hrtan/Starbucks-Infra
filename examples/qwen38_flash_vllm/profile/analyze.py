"""Cut the nsys trace per NVTX config and say where the time went.

    python3 analyze.py q38.sqlite walls.json [--top N] [--names]

GPU busy = union of kernel + memcpy + memset intervals inside the config's range.
Host share = 1 - busy / untraced wall (the traced wall is inflated by tracing;
kernel durations are not). decode = "decode" config minus "prefill" config.
"""
import json
import re
import sqlite3
import sys
from collections import defaultdict

DB, WALLS = sys.argv[1], sys.argv[2]
TOP = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 12

# First match wins; order matters (MoE GEMMs before the generic GEMM bucket).
CATS = [
    ("hyperconn",   r"_hc_|hc_down|hcdown"),
    ("moe",         r"moe|expert|routing|permute|finalize|bmm_|activationdeepseek"),
    ("linear_attn", r"gdn|delta|causal_conv|conv1d|_fused_post_conv|layer_norm_fwd"),
    ("sparse_attn", r"qsa|flash|fmha|attn|topk|merge_attn|reshape_and_cache|rotary|rope"),
    ("sample_spec", r"sample|argmax|rejection|logits_stats|resample|draft"),
    ("ple",         r"ple_|_ple|ngram|embed"),
    ("fp4_quant",   r"cvt_fp16_to_fp4|fp4_sf"),
    ("gemm",        r"nvjet|gemm|splitkreduce|cutlass|cublas|dot_kernel|reduce_1block|gemv"),
    ("torch_elem",  r"elementwise|reduce_kernel|index|norm|silu|act_and_mul|cat_|copy|fill"),
]


def cat_of(name: str) -> str:
    n = name.lower()
    for c, rx in CATS:
        if re.search(rx, n):
            return c
    return "other"


def union(iv):
    iv.sort()
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


con = sqlite3.connect(DB)
walls = json.load(open(WALLS))
names = dict(con.execute("select id, value from StringIds"))
tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    if t in tables:
        con.execute(f"create index if not exists ix_{t}_start on {t}(start)")
ranges = [(t, s, e) for t, s, e in con.execute(
    "select text, start, end from NVTX_EVENTS where text like '%|%' and end is not null order by start")]

copy_kind = {}
if "ENUM_CUDA_MEMCPY_OPER" in tables:
    copy_kind = {int(i): n for i, n in con.execute("select id, name from ENUM_CUDA_MEMCPY_OPER")}

stats = {}
for text, rs, re_ in ranges:
    per_kernel = defaultdict(lambda: [0, 0])          # name -> [ns, count]
    per_cat = defaultdict(int)
    iv = []
    for s, e, sid in con.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL "
                                 "where start >= ? and start < ?", (rs, re_)):
        nm = names.get(sid, "?")
        per_kernel[nm][0] += e - s
        per_kernel[nm][1] += 1
        per_cat[cat_of(nm)] += e - s
        iv.append((s, e))
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for s, e, k, b in con.execute("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY "
                                      "where start >= ? and start < ?", (rs, re_)):
            key = f"memcpy_{copy_kind.get(k, k)}"
            per_cat[key] += e - s
            per_kernel[key][0] += e - s
            per_kernel[key][1] += 1
            iv.append((s, e))
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        for s, e in con.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET "
                                "where start >= ? and start < ?", (rs, re_)):
            per_cat["memset"] += e - s
            iv.append((s, e))
    stats[text] = {"busy_ns": union(iv), "sum_ns": sum(per_cat.values()), "traced_ns": re_ - rs,
                   "cat": dict(per_cat), "kernels": {k: v for k, v in per_kernel.items()}}

if "--names" in sys.argv:                            # to refine CATS
    agg = defaultdict(lambda: [0, 0])
    for st in stats.values():
        for k, (ns, n) in st["kernels"].items():
            agg[k][0] += ns
            agg[k][1] += n
    for k, (ns, n) in sorted(agg.items(), key=lambda x: -x[1][0])[:80]:
        print(f"{ns / 1e6:10.1f} ms {n:9d}  {cat_of(k):12s} {k[:150]}")
    sys.exit(0)

json.dump(stats, open(DB.replace(".sqlite", "_stats.json"), "w"))
CAT_ORDER = [c for c, _ in CATS] + ["other", "memset"]


def row(label, wall_s, st, tokens=None):
    busy = st["busy_ns"] / 1e9
    host = max(0.0, 1 - busy / wall_s) if wall_s else 0.0
    cats = {k: v for k, v in st["cat"].items()}
    tot = sum(cats.values()) or 1
    keys = CAT_ORDER + sorted(k for k in cats if k.startswith("memcpy"))
    share = "  ".join(f"{k} {cats.get(k, 0) / tot * 100:4.1f}%" for k in keys if cats.get(k, 0) / tot >= 0.005)
    per_tok = f"  {wall_s / tokens * 1e3:6.2f} ms/tok" if tokens else ""
    print(f"{label:24s} wall {wall_s:7.3f}s  gpu-busy {busy:7.3f}s  gpu-idle {host * 100:5.1f}%{per_tok}\n"
          f"{'':24s} {share}")


scen = sorted({t.split("|")[0] for t in stats}, key=lambda n: list(walls).index(f"{n}|prefill"))
for n in scen:
    p, d = stats.get(f"{n}|prefill"), stats.get(f"{n}|decode")
    wp, wd = walls[f"{n}|prefill"], walls[f"{n}|decode"]
    print(f"\n=== {n}  (prompt {wp['prompt_len']} x {wp['rows']} rows; decode config {wd['tokens']} tokens)")
    row("prefill (1 token)", wp["wall_s"], p)
    row("prefill+decode", wd["wall_s"], d)
    dec = {"busy_ns": d["busy_ns"] - p["busy_ns"],
           "cat": {k: d["cat"].get(k, 0) - p["cat"].get(k, 0) for k in set(d["cat"]) | set(p["cat"])}}
    dec_tokens = wd["tokens"] - wp["tokens"]
    row("decode only (diff)", wd["wall_s"] - wp["wall_s"], dec, tokens=dec_tokens / wp["rows"])
    dk = {k: d["kernels"][k][0] - p["kernels"].get(k, [0])[0] for k in d["kernels"]}
    tot = sum(v for v in dk.values() if v > 0) or 1
    print(f"{'':24s} top decode kernels:")
    for k, v in sorted(dk.items(), key=lambda x: -x[1])[:TOP]:
        print(f"{'':26s}{v / tot * 100:5.1f}%  {cat_of(k):11s} {k[:110]}")
