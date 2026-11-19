# vLLM + Qwen3.8-Flash-Next (NVFP4) — same predictions, faster engine

> **Rebuild the engine env on a new machine: [`ENV.md`](ENV.md)** (qualified
> versions, hardware gates, pinned [`engine-requirements.lock.txt`](engine-requirements.lock.txt),
> build/warm/verify). Generic process: [`../ENGINE_ENV.md`](../ENGINE_ENV.md).

Specialise **vLLM itself** for one fixed target: `nvidia/Qwen3.8-Flash-Next-NVFP4`
on a single GB200, one engine, one request-set. The engine under optimisation is
the installed vLLM 0.32.0 in `/mnt/workspace/tanhaoru_thr/venvs/vllm032`; the
harness owns the engine configuration, the workload, the prompts and the
reference answers, and none of those are in the checkout.

The delivered artifact is **what the engine predicts**. A candidate must keep
emitting stock's answers — on every scored request and every off-spec request —
and be faster. Because stock is not bit-reproducible on this checkpoint (see
below), "stock's answers" is three enforced checks and one report:

1. **exact output length** — under `ignore_eos` every row is exactly as long as
   requested; with EOS honoured, an early stop must be an EOS. Checked on every
   timed repetition. (Before this, a candidate that truncated its output was
   simply faster: nothing compared the candidate's own lengths.)
2. **the column (prefill path, full context)** — stock's continuation is put
   back after the *whole* prompt, at its real length (up to 240k tokens), and at
   each of those positions the engine's logprob for stock's token must be
   within **0.02 nats mean absolute drift** of stock's, with at most **2% of
   positions** moving more than **2 nats** (per row; worst row counts). Both are
   floors: the effective allowance is `max(floor, 8 × what stock moved against
   its own repeat)` on that row / at that position.
3. **decode self-consistency** — the candidate's own timed output is scored by
   the candidate's own prefill path (held to stock by check 2). Greedy decoding
   emits the argmax, so the *regret* `top1_logp − logp(emitted)` is held, as
   a mean and as the share of positions with regret above 1 nat: **pooled
   over every row drawn for a scenario**, to `max(floor, 1.5 × stock's worst
   pooled pool entry)` — the tight check — and **per row** to
   `max(floor, 4 × stock's worst single row)` — a gross-error check (floors
   0.02 nats / 1%). Pooling matters: a single row's share is coarse and
   stock's worst single row is noisy (a 64-token row reached 0.39 nats), so a
   per-row bound loose enough for stock let a decode path that is wrong every
   16th step through. This is the check that sees decode kernels, the KV
   append, CUDA-graph decode and MTP draft/verify. `make_refdata.py
   --recalibrate` re-measures only this calibration in place.
4. **the timed stream against stock's stream** — reported, not gated: stock
   does not reproduce its own decode stream across processes.

### What changed in the 2026-10-30 rework, and why

| problem in the first version | fix |
|---|---|
| the teacher-forced column used only the **last 2048 tokens** of context, so every multi-chunk prefill (32k/100k/120k, and the gated-DeltaNet state carried between chunks) was outside the gate | full-context teacher probe; `gpu_memory_utilization` 0.92 → 0.78 so the float32 log-softmax over a 16384-token chunk fits beside the KV reservation |
| the decode path (MTP, decode graphs, KV append) was **ungated** — only a reported stream | decode self-consistency check (3 above) |
| the task's own engine config (default cudagraph mode) made stock **generate garbage for every prompt ≤ 1024 tokens** | `compilation_config: {cudagraph_mode: FULL_DECODE_ONLY}` (below) |
| no length check: a truncated answer scored as faster | exact-length check (1 above) |
| frozen stock time came from the build's record loop (each timed call right after logprob probes) and disagreed with a grader-style measurement by up to 4.5% (mm_1024); the 24 h TTL then **swapped the baseline mid-run** | one timing routine, `grader.time_plan`, for both sides; and by default (`ref_timing: per_eval`) **stock is re-timed in every evaluation**, right after the candidate, on the same drawn prompts — a stock timing frozen 1.2 h before a grade on this host was 17–26% slower on every shape and the unmodified seed scored 1.205 against it. `ref_timing: ttl` keeps per-entry frozen/cached timings (7-day TTL, keyed on the reference hash) for quiet hosts |
| per-scenario score was the median of 4 single runs on 4 different prompts (MTP acceptance follows the text, so prompts of one shape differ in cost) | 3 prompts drawn from a pool of 6, each timed twice; speedup = geometric mean over prompts of per-prompt ratios |
| the private passages were **byte-identical** to the seed's public ones (only the offsets differed) | private passages from `/opt/venv` site-packages code and docs; public from vLLM's source and this repo's docs |
| the driver told agents `max_model_len: 2048` (it read only `grader.args.max_model_len`) | `speccomp/driver.py` falls back to `grader.args.engine.max_model_len` |
| the workload stopped at 100k prompts / 512 new tokens | 1k → 240k prompts, answers up to 16k tokens (below) |

### A stock bug the rework found: every prefill chunk of ≤ 1024 tokens is wrong

Measured 2026-10-30 on stock vLLM 0.32.0 + this checkpoint (MTP on,
`max_num_batched_tokens` 16384) with the **default** cudagraph mode
(FULL_AND_PIECEWISE, `max_cudagraph_capture_size` 1024): any prefill chunk of
≤ 1024 tokens — which is graph-captured — is computed wrongly.

* **Short prompts generate garbage.** Prompts of 37, 256, 512, 1000 and 1024
  tokens (prose and code, three prompts each) all continue with "Register
  Register Register …"; at 1025 tokens the continuation is coherent. The old
  `decode_512` scenario was timing that garbage, and the "phantom rows" the
  first build dropped (decode emits tokens prefill scores at −15 nats) were
  this bug.
* **A short last chunk after long context is wrong.** With 49 152 tokens of
  prior context, real text in a final chunk of ≤ 1024 tokens scores around
  −12 nats (−0.002 at 1025).

`compilation_config: {cudagraph_mode: FULL_DECODE_ONLY}` (prefill eager, decode
in full graphs) fixes both — short prompts coherent with decode regret
0.01–0.35 nats, the long-context tail at −0.03 nats — with decode speed
unchanged, so the task's engine runs that mode. As a second line of defence
every shape is still sized so that its prompt and its teacher probe end in a
full chunk or one longer than 2048 tokens (`ctx_128k` = 128000, `ctx_240k` =
240000), and `make_refdata.py` refuses a shape that does not
(`short_tail_chunks`), so a config revert cannot silently freeze a reference
to the bug. A candidate that makes graph-captured prefill *correct* is free to
use it.

## What changed in the iterate/v1 copy (2026-11-03/04), and why

Two `compablation_fastjudge` runs on this task (nine generations, ~44 h) never
left the noise: the unmodified engine scored 0.993 / 1.005, every graded
candidate 0.993-1.008, and the 1.008 one was built on for three generations.
The causes, each measured, and what this copy does about them:

| cause | fix |
|---|---|
| `bench.py` divided by stock times frozen on 2026-10-30: an unmodified engine read 1.18x locally (chat_1k 1.29x, prefill_4k 1.67x) | stock is timed on this host in a child process and cached 2 h, shared by every agent (`Q38_STOCK_CACHE`, `Q38_STOCK_TTL_S`) |
| promotion was the argmax; statuses were "improved"/"regressed" on any delta | `spec.promotion_margin: 0.01` (framework): a step must beat its parent by 1% to count, along the whole lineage; inside the band it is "baseline"; the reported best follows the same rule |
| an audit that failed passed the candidate; overlay files reached the auditor as whole copies, cut in the middle past 60 KB | `spec.audit.on_unavailable: refuse`, `retries: 1`; overlay files are diffed against the upstream vLLM file (`spec.audit.upstream`); a refused candidate is labelled "regressed", an unaudited one "baseline" |
| the agents were told reduced precision was in scope (the tier's freedom, not this contract's) | the rule text follows the contract's effective freedoms |
| the task description pointed at PLE (<1% measured) and host-side work (<=6.5% together); hyper-connections (12%) were not mentioned, and "the weights are NVFP4" (only the experts are) | the description and the sentinels are the nsys profile (`profile/PROFILE.md`) |
| no way to iterate on one kernel without a 7-min engine load and a 40-60 min bench | `seed/opbench.py`: record an op's real calls once, replay stock vs yours in minutes |
| no profiler in the seed | `seed/devprofile.py`: nsys per shape and per kernel, for stock or the overlay |
| kernels built for `sm_100` (no tcgen05 / block-scaled FP4 MMA), no CUTLASS headers, no way to link cuBLASLt | `sm_100a`, CUTLASS/CuTe on the include path, `src/BUILD_FLAGS` (fast-math flags refused) |
| 40% of implement passes ran into the 12000 s kill, unaware of it | the implement prompt states the budget; the launch uses `--workers 1` (two agents shared one GPU lock) |
| v1 could not read this checkpoint's config (no `intermediate_size`) and told agents `max_model_len` 2048 | ported from fastjudge: MoE FFN fallback, `grader.args.engine.max_model_len`, no-op gate scoped to `spec.engine_paths` |
| `bench.py`, `opbench.py` and `devprofile.py` ran on **vllm 0.30** from `/opt/venv` whenever started with `python3` (= /opt/venv's) or with the image's `PYTHONPATH` (its entries precede the venv's on `sys.path`; popping the variable in-process is too late): the agents' local candidate was a different engine from the grader's, and the stock child (clean env, 0.32) never matched the parent's cache key | the tools re-exec themselves under the engine venv's interpreter with a clean environment (`bench.ENGINE_PYTHON`, `Q38_ENGINE_PYTHON`); `spec.bench_command` names that interpreter |
| no agent was ever shown where the time goes: the grader measured end-to-end seconds only, and the framework's breakdown needs a probed device and a dense-model floor | after the scored block the grader profiles each scored shape in the candidate's own engine (torch.profiler, two decode lengths, `grader.args.profile*`) into `metadata.diagnostics.profile`; `speccomp/measured.py` renders it -- plus the fixed nsys profile in `spec.measured_profile`, by `spec.kernel_categories` -- for the hypothesis, implement, judge and brood-planner prompts; `spec.require_profile` stops the run if the baseline came back without one. `tools/agent_views.py` prints what each role sees |

Launch: `iterate/v1/LAUNCH_QWEN38_V1.md`.

## The workload

| scenario | batch | prompt | generate | what it stresses |
|---|---|---|---|---|
| `chat_1k` | 1 | 1 024 | 1 024 | decode, short context, MTP accept/verify (garbage on the default cudagraph mode) |
| `prefill_4k` | 1 | 4 096 | 64 | small prefill + step overhead |
| `ctx_32k` | 1 | 32 768 | 3 000 | long document + long answer |
| `ctx_128k` | 1 | 128 000 | 512 | 8 prefill chunks, prose |
| `ctx_240k` | 1 | 240 000 | 256 | 15 chunks, near the 262 144 position limit |
| `gen_16k` | 1 | 8 192 | 16 384 | reasoning-length generation |
| `batch8_2k` | 8 | 2 048 | 1 024 | one 16 384-token prefill step, then 8-wide decode |
| `mm_1024` | 1 | 4 096 + 1×1024px | 256 | vision tower, merged 5k-position sequence |

Off-spec, held to the same gate and timed: `off_batch4` (4 × 2k → 128),
`off_ctx77k` (77 777 → 128, an undeclared length), `off_short` (37 → 512),
`off_eos` (2 × 1k → ≤512, EOS honoured), `off_mixed` (4 × 4k → 8/64/256/1024).

Shapes stock cannot serve are not declared: 8 × 8k faults in
`_qsa_mqa_paged_prefill_kernel` (a request's last prefill chunk beside seven
decoding ones), and 32 concurrent 2k sequences segfault in
`CUDAGraph::replay`.

## Layout

```
seed/                     the run's starting repo (the agent works here)
seed/q38spec/             the overlay package: install() + overlay/ + kernels/
seed/q38spec/overlay/     shadowed vllm.* modules (the Python half of the patch)
seed/q38spec/kernels/     candidate CUDA sources, nvcc build, ctypes loader
seed/bench.py             agent-facing local harness (same checks as the grader + timing vs stock timed here)
seed/opbench.py           op-level capture/replay A/B (minutes, no engine)
seed/devprofile.py        nsys profile per shape / kernel, stock or overlay
profile/                  the stock profile this task description is written from
seed/refdata/             GENERATED by make_refdata.py (public prompts, public corpus)
grader/                   worker protocol -> length/column/self-consistency gate -> score
taskdata/                 GENERATED by make_refdata.py; private to the grader
taskdata_smoke/           GENERATED for task_smoke.yaml; private too
task.yaml                 the real task
task_smoke.yaml           wiring test on Qwen2.5-0.5B (minutes)
make_refdata.py           freezes stock answers, calibrations and timings
probe_determinism.py      does config X reproduce itself inside the budget? one load
```

### The kernel surface

vLLM's own compiled extensions cannot be rebuilt on this host, but candidate
device code can be. `q38spec/kernels/src/*.cu` (CUDA) and `*.cpp` (host C++)
are compiled by the seed's own
driver with the host nvcc (CUDA 13.0, `sm_100a`, CUTLASS/CuTe headers on the
include path, extra flags from `src/BUILD_FLAGS`) into a small C-ABI shared
library, cached by source hash under `q38spec/kernels/build/` (git-ignored),
and loaded through ctypes from an overlaid Python module:

```python
from q38spec import kernels
lib = kernels.try_load()          # None when this host cannot build
```

It uses `nvcc -shared -Xcompiler -fPIC -O3 -arch sm_100a` directly, **not**
`torch.utils.cpp_extension`: on this one-core host the torch helper spends
minutes preprocessing headers before it reaches the candidate's file, while
the direct build takes about a second. The loader takes the current torch
stream and never synchronises, so kernels are safe inside the
`FULL_DECODE_ONLY` CUDA graphs. The shipped `q38_add_rmsnorm_bf16` is a
working template; `q38spec/kernels/README.md` documents the ABI, a worked
`fused_add_rmsnorm` replacement, and the precision/fallback rules. Both
`q38spec/overlay/` and `q38spec/kernels/` are declared in
`spec.engine_paths`, so both count as engine changes.

## Why this case is shaped the way it is

* **Reference and candidate cannot be co-resident** (75–78 GiB resident on a
  185 GiB device), so each role loads alone and runs its whole block.
* **Stock is not token-reproducible.** Two identical calls in one process part
  within a few dozen tokens on most prompts; `VLLM_BATCH_INVARIANT=1` is refused
  for the gated-DeltaNet layers. A token-identity gate fails stock itself, so
  the gate is a logprob column (the score of a *fixed* token moves only by the
  tie width) plus the self-consistency regret, each calibrated on stock.
* **Witness rows.** A row is graded by the column only if stock predicts its
  own continuation (median forced logprob ≥ −2 nats) and reproduces it within
  0.3 nats. With the 2048-token teacher tail several rows failed the first
  rule because their real context had been cut off; full context removes that
  cause, and the rule stays for whatever remains.
* **Warm-up.** The first call at a prompt length pays lazy kernel/graph
  selection and can answer differently, so `time_plan` warms one request per
  scenario before timing, and every teacher probe is preceded by one warm
  teacher call per scenario. The build does the same.
* **Prompts are stored as offsets** into passages of real text (`*.u32`,
  little-endian uint32, read with the stdlib `array` module).
* **The engine runs under `worker_python`**; the grader venv is stdlib-only.

## Requirements

* One GB200 (185 GiB). 129 GiB of checkpoint staged on local NVMe (`/tmp/q38nvme`).
* `/mnt/workspace/tanhaoru_thr/venvs/vllm032` with vLLM 0.32.0, torch 2.13.0+cu130.
* Host gotchas, handled in the code: `GLOO_SOCKET_IFNAME=bond1` (set to eth0),
  `PYTHONPATH=/opt/venv/...` shadowing the venv (unset), slow NFS imports.

## Build the reference data

```
cd examples/qwen38_flash_vllm
/mnt/workspace/tanhaoru_thr/venvs/vllm032/bin/python make_refdata.py --rebuild-passages
```

Three engine loads. **Record**: per entry the timed stream `stream_reps` times
(one with `logprobs=2` for stock's top-2 gaps) and the full-context forced
column (logprob of stock's token, argmax, argmax logprob — the last two give
stock's own decode regret). **Timing** (fresh engine): every pool entry through
`grader.time_plan`, `ref_reps_per_entry` times — the frozen stock time.
**Screen** (same engine): the column `screen_reps` more times, freezing per-row
and per-position self-drift; each repeat's regret joins the per-scenario regret
calibration (worst row over every pool row and repeat, public and private).

| path | visibility | contents |
|------|------------|----------|
| `taskdata/passages.json`, `*.u32` | private | passages from `corpus` (/opt/venv code + docs) |
| `taskdata/reference.json` | private | offsets, stock ids, gaps, columns, self-drift, witness mask, per-entry stock timings, `regret_calibration` |
| `taskdata/images/` | private | the multimodal leg's image |
| `seed/refdata/...` | public | passages from `public_corpus` (vLLM source + repo docs), two entries per shape |

Re-run for new scenarios, a new engine configuration or a new engine build —
never to "fix" a mismatch a candidate caused. `--verify` replays the frozen set
and fails on any witness row outside its allowance.

**After a rebuild, use a fresh `--run-dir`** (the driver copies taskdata into
`<run-dir>/private/` once and never refreshes it).

## Check the baseline

```
cd /mnt/workspace/tanhaoru_thr/compablation
python3 -m speccomp.driver --task examples/qwen38_flash_vllm/task.yaml \
  --run-dir /tmp/speccomp_runs/qwen38_flash_check --check
```

## Smoke test

```
cd examples/qwen38_flash_vllm
/mnt/workspace/tanhaoru_thr/venvs/vllm032/bin/python make_refdata.py \
    --task task_smoke.yaml --rebuild-passages --no-public
cd /mnt/workspace/tanhaoru_thr/compablation
python3 -m speccomp.driver --task examples/qwen38_flash_vllm/task_smoke.yaml \
  --run-dir /tmp/qwen38_smoke --check
```

## What the score measures

A candidate that fails any enforced check scores 0. Given a pass, the score is
the geometric mean over the eight scored shapes of the geometric mean over the
three drawn prompts of `stock_time(prompt) / candidate_time(prompt)`, each time
the median of two warm repetitions. Both sides are timed in the same
evaluation (`ref_timing: per_eval`): candidate engine, then stock engine, same
plan, same `time_plan`. An evaluation is therefore two engine loads plus two
timed blocks and the probes — about 65–80 minutes. Per-prompt ratios, their
spread and the stock-timing source are in the feedback.

## Measured baseline

See the build log (`make_refdata.py` prints per-entry stock times) and the
`stock_wall_s` fields in `seed/refdata/reference.json`. Indicative stock
numbers from the 2026-10-30 feasibility probe (single runs, MTP on): 1k→1k
5.7 s, 32k→2k 6.8 s, 128k→512 4.1 s, 245k→256 6.0 s, 8k→16k 48 s, 8×2k→1k 4.7 s.

`seed/bench.py` does **not** compute its speedups from those frozen
`stock_wall_s`. Measured 2026-11-03: an unmodified engine read 1.178x against
them locally (chat_1k 1.29x, prefill_4k 1.67x, ctx_32k 1.25x, gen_16k 1.02x)
while the grader scored it 1.005x, and every agent of the
`qwen38-flash-vllm-dsflash-50g-kernels` run read its ~1.00x candidate as
1.15–1.27x — the same defect `ref_timing: per_eval` removed from the grader.
bench.py now times stock vLLM on the host itself: before an overlay run, any
shape without a cached stock time younger than `Q38_STOCK_TTL_S` (default 2 h)
is timed by a `--no-overlay --timing-only` child under the same GPU lock, and
the per-entry times are cached in `Q38_STOCK_CACHE`
(`/tmp/qwen38_flash_local_stock.json`, keyed by vLLM build, engine config,
checkpoint, shape and prompt), shared by every agent on the host.
`--no-overlay` runs refresh it, `--remeasure-stock` forces a new measurement,
`--frozen-stock` keeps the old comparison and labels it as not a speedup.

## Notes for future edits

* The engine configuration lives in `grader.args.engine` and is mirrored in
  `seed/bench.py`'s `ENGINE` dict (and its `SCENARIOS`). Change both.
* `_worker.py` is self-contained (stdlib + torch/vllm) on purpose: it runs
  under the vllm venv, which does not have the grader package installed.
* The worker repoints fd 1 at stderr and speaks JSON on a dup'd fd; vLLM logs
  on stdout and would corrupt the protocol.
* The gate cannot see a **result cache** (the pool is fixed); `spec.audit` is
  the gate for that.
* **Do not shrink the teacher context back.** It is what puts multi-chunk
  prefill inside the gate; if memory is tight, lower `gpu_memory_utilization`
  further rather than truncating.
* **Keep every shape off the short-final-chunk bug** (`short_tail_chunks`).
* The budget numbers live in `grader.args`; `make_refdata.py` copies them into
  `reference.json` under `budget` so `bench.py` grades locally with the same
  ones. Change them in one place and rebuild.
* `spec.probe_target` and the roofline stop are off: a floor from
  `total_params` would be a confident wrong number for routed experts, a CPU
  n-gram table and a recurrent scan.
