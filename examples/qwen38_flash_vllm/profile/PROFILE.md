# Stock vLLM 0.32 + Qwen3.8-Flash-Next NVFP4 on one GB200: where the time goes

Measured 2026-11-03, stock engine (no overlay), the task's own engine config
(`FULL_DECODE_ONLY`, MTP 1 token), one public prompt per scored shape, machine
otherwise idle (every evolution run killed first). nsys 2025 with
`--cuda-graph-trace=node` (sees the kernels inside the decode graphs).

Each shape was run two ways: **prefill** (every row generates 1 token) and
**decode** (the shape's own length; ctx_32k capped at 1024 tokens and gen_16k at
2048, which only shortens the run: per-token cost is the same). decode minus
prefill = the decode phase. "GPU idle" = 1 - (union of kernel/memcpy time) /
untraced wall time, i.e. the share of the wall clock the GPU sat waiting on the host.

## 1. Per shape

| shape | wall (s) | decode share | GPU idle, whole run | GPU idle, prefill only |
|---|---|---|---|---|
| chat_1k    | 3.20 | 96% | 5.9%  | 78% (0.133 s wall, 0.030 s GPU) |
| prefill_4k | 0.355 | 61% | 15.5% | 38% |
| ctx_32k    | 3.72 (1024 tok) | ~94% at 3000 tok | 1.6% | 2% |
| ctx_128k   | 4.32 | 41% | 2.6% | 2% |
| ctx_240k   | 5.77 | 14% | 2.3% | 2% |
| gen_16k    | 6.42 (2048 tok) | ~99.7% at 16k tok | 4.9% | 5% |
| batch8_2k  | 5.06 | 95% | 4.3% | 5% |
| mm_1024    | 0.99 | 85% | 10.9% | 26% |

Decode is ~3.0 ms/token at batch 1 for any context up to 240k (3.5 ms on the
128k prose prompt; MTP accepts less on prose), 4.7 ms/token/row at batch 8.

**Ceiling of every host-side change combined** (scheduler, Python, step loop,
spec-decode bookkeeping, output path) = removing all GPU idle time:
geomean over the 8 shapes **~1.065x**. Every candidate graded in the
`qwen38-flash-vllm-dsflash-50g*` runs was a host-side change; they scored 0.99-1.008.

The one sizeable host cost is a **fixed ~0.1 s per request on short prompts**:
a 1k, 4k or 8k prefill takes 0.13-0.17 s of wall clock for 0.03-0.16 s of GPU.
Prefill runs eager (`FULL_DECODE_ONLY`, because graph-captured prefill <= 1024
tokens is wrong on this checkpoint), so every one of its ~1700 kernels is a
Python-side launch. Worth up to 1.18x on prefill_4k, 1.12x on mm_1024, 1.06x on chat_1k.

## 2. One decode step (batch 1, chat_1k): 5.6 ms GPU, ~1700 kernels

MTP: 531 verify steps for 1023 tokens = 1.93 tokens/step.

| component | ms/step | kernels/step | avg kernel | weight bytes read/step | floor at 7.5 TB/s |
|---|---|---|---|---|---|
| dense BF16 GEMMs (cuBLASLt nvjet + splitKreduce) | 2.50 | 600 | 5.5 us | 8.1 GiB (GDN 3.9, attn 1.2, shared expert 0.4, router 0.1, lm_head 1.2 x2, MTP 0.2) | ~1.16 ms |
| routed MoE (TRT-LLM NVFP4 + routing + finalize) | 1.08 | 197 | 7.3 us | 1.3-2.6 GiB (10/512 experts x 2 tokens) | 0.18-0.37 ms |
| hyper-connections (`_hc_*`, cute-DSL `hc_down_silu`) | 0.69 | 299 | 3.1 us | 1.2 GiB | ~0.17 ms |
| torch elementwise / index / reduce | 0.50 | 300 | 2.2 us | ~0 | ~0 |
| gated DeltaNet (36 layers) | 0.35 | 72 | 6.5 us | state only | small |
| QSA sparse attention + indexer (12 layers) | 0.22 | 81 | 3.5 us | KV of 2048 selected tokens | small |
| NVFP4 activation quant, sampling, PLE, memcpy | 0.27 | 120 | | | |
| **total** | **5.6** | **~1700** | 3.3 us | **~11-12 GiB** | **~1.5-1.7 ms** |

- Only the routed experts are NVFP4 (`hf_quant_config` targets `mlp.experts`
  only); everything else on the decode path is BF16. 44% of the step is BF16
  weight streaming.
- The lm_head GEMM (248320 x 2560 BF16, twice per step: target + MTP) runs at
  ~7.2 TB/s, i.e. already at the HBM ceiling. The ~600 small per-layer GEMMs do
  not: GEMMs as a whole are ~2x off their byte floor, MoE 3-6x, hyper-connections ~4x.
- `splitKreduce_kernel`: 148 launches/step, 0.44 ms (8% of the step) - the
  separate reduction pass of cuBLASLt's split-K choice for the skinny decode GEMMs.
- The step is ~3.5x off its bandwidth floor, and the gap is **launch- and
  tail-bound small kernels**, not bandwidth: 1700 kernels averaging 3.3 us.
  Closing it means fusing kernels on the GPU (per-layer fused/persistent
  kernels for hyper-connection + norms + elementwise, a decode MoE kernel, a
  split-K-free decode GEMM), not host-side work.

## 3. Long-context prefill (ctx_128k / ctx_240k)

GPU idle ~2%. Sparse attention (QSA indexer + top-k + sparse paged attention)
is 31-36% of prefill kernel time, MoE 14-15%, GEMM 22-23%, GDN ~10%, hyper-connections ~10%.

## 4. What the task description gets wrong

- **PLE** (described as "gathered across the PCIe link in the middle of the
  layer stack"): 0.02 ms/step plus a negligible H2D copy = **<1%**. The
  `ple_embedding` sentinel, and gen0's "move PLE onto the device" plan, target
  nothing.
- **Hyper-connections** (`hc_count: 4`, `hc_lowrank: 320`): 12% of every decode
  step, and **not mentioned at all**. Their kernels are vLLM's own Triton/cute-DSL
  code in `vllm/models/qwen4_exp/nvidia/ops/hc.py` + `cute_dsl/`, so they are
  reachable through the overlay.
- **"The weights are already NVFP4"**: only the routed experts are. The largest
  single cost is BF16 dense GEMMs.
- The 12 "full attention" layers are **QSA sparse attention** (an indexer picks
  2048 KV tokens), so decode attention cost barely grows with context. That is
  why decode is ~3 ms/token from 1k to 240k.
- The FA4 -> FA2 fallback warning in every log is not on the decode or prefill
  hot path (no flash-attention kernel appears in the trace).

## Reproduce

```
# kill anything holding the GPU first; takes ~7 min load + ~5 min runs + ~1 min write
cd /tmp/q38_profile   # or any scratch dir; copy profile_q38.py and analyze.py there
env -u PYTHONPATH nsys profile -t cuda,nvtx -s none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o q38 -f true /mnt/workspace/tanhaoru_thr/venvs/vllm032/bin/python profile_q38.py > run.log 2>&1
nsys export --type sqlite -o q38.sqlite -f true q38.nsys-rep
python3 analyze.py q38.sqlite walls.json --top 10      # per-shape breakdown (report.txt)
python3 analyze.py q38.sqlite walls.json --names       # top kernels, to refine CATS
```

`profile_q38.py` takes the engine config, scenarios and public prompts from
`../seed/bench.py`. Raw trace (213 MB `.nsys-rep`, 633 MB sqlite) is in
`/tmp/q38_profile/`, not copied here.
