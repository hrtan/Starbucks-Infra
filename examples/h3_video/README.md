# h3_video — specialising the MiniMax-H3 video+audio pipeline

A speccomp example that optimises **vLLM-Omni's MiniMax-H3 pipeline** on one
GB200, under a **quality budget denominated in the model's own step-degradation
curve**: for every scenario the candidate's output must be no further from the
50-step stock output ("gold") than stock at that scenario's declared
`floor_steps` is. The step count is a resource the candidate may spend.

The task began at tier 1 (bit-exact) and ran its first lineages at a
pairwise-RMSE tier 3. Both are recorded below, because the move between them
is the most load-bearing decision in this example.

It is the first diffusion target in this repo, and three properties of that
target make its harness differ from `vllm_spec` and `qwen_decode`. Each
difference below is a consequence, not a preference.

## 1. The reference cannot be co-resident

One H3 partition is **115.6 GiB** resident; the device has 185 GiB. Two engines
do not fit, so reference and candidate cannot alternate within a repetition the
way the text examples do. Each role loads alone, runs its whole block, exits.

## 2. The reference answers are frozen, not re-measured

Stock H3 was verified bit-exact reproducible on this machine — the same request
twice in one process, and again across a process restart, produced identical
frame and audio hashes. That makes a frozen reference sound, and it buys two
things:

- a **78-second model load removed from every evaluation** (correctness needs
  no reference run at all), and
- a **stronger gate**: the candidate is checked against the stock answer for
  every prompt in the private pool, not only the ones a live reference was
  asked.

Only stock *timings* can drift, so only those are re-measured, on a TTL
(`ref_cache_ttl_s`, default 1 h). The age of the reference actually used is
reported in `metadata["reference"]`.

## 3. The gate is on the raw signal, before the lossy mux

`DiffusionOutput` carries the frames as a uint8 array under `images[0]` and the
audio as a **float** array under `_multimodal_output['audio']`. The grader
hashes every array the pipeline returns, so the comparison happens before H.264
and AAC. The audio side is a true floating-point comparison: a single-ULP
change anywhere in the denoise or audio-VAE path is caught rather than
quantised away.

## Why the contract moved, twice

The text examples gate on token ids, which absorb small numeric perturbation —
reassociating a reduction is legal there as long as no argmax moves. A
diffusion pipeline has no argmax to absorb it. Under `rel_tol: 0.0` the entire
class of "same answer, different arithmetic" optimisations is excluded, and
what remains is everything that is not arithmetic at all: Python overhead in
the step loop, constant-foldable dispatch, host-device synchronisation,
allocation and buffer reuse, layout and residency, the scheduler round trip,
and CPU-side postprocessing. That was tier 1, and it was deliberate: whatever
it found was free of any quality argument.

Tier 3 then arrived as `video_rmse <= 6.0 vs stock on the same request`, which
*reads* as a quality budget and *behaves* as a trajectory-preservation
constraint. On a diffusion model anything that perturbs the sampling path
diverges within a few steps and lands tens of gray levels away while looking
perfectly good. Run r6 measured the consequence over 16 graded candidates:
`audio_rel_rmse` was **exactly 0.0 on 16 of 17**, `video_rmse` peaked at 1.095
against a budget of 6.0, and **98% of the declared budget went unspent**. It
was a tier-2 run wearing a tier-3 label.

The scale of what that excluded is measurable. NVIDIA's Sol-Engine publishes a
controlled attribution on one RTX 4090 at 768p/5s/50 steps, same prompt and
seed throughout:

| arm | E2E (s) | incremental | cumulative |
|---|---:|---:|---:|
| dense baseline runtime | 2239.22 | — | — |
| lossless opt (kernels, fusion, AdaLN table, compile) | 1951.27 | 1.148x | 1.148x |
| + TeaCache | 613.71 | **3.18x** | 3.65x |
| + Sol-Attn | 504.33 | 1.22x | **4.44x** |

In log terms: lossless engineering 9%, cache reuse 78%, sparse attention 13%.
Run r6 reached **1.2564x**, which already exceeds that entire lossless line —
and the remaining 3.87x lives in two operations the RMSE gate forbade. Sol's
own shipped MXFP8 mode measures 13.82 dB PSNR against its own BF16 output,
where 6.0 gray levels is about 32.6 dB; their production default would have
been rejected here outright.

The contract now in force is the step-degradation one described at the top.
Its budget is self-calibrating (the threshold is whatever this model does to
itself at that shape and step count), and `floor_steps` is simultaneously the
declared budget and the attainable ceiling, `(fix + steps) / (fix + floor)`.
So the documented H3 wins — FP8/NVFP4, SAGE, block-sparse attention, TeaCache
and FirstBlockCache, fewer effective steps, cheaper solvers — are **in scope
and priced**, not excluded. See `grader/src/h3_video_grader/quality.py`.

A number from this contract must be quoted as **"Nx at stock@floor_steps
quality"**. It is not comparable to r6's 1.2564x, which was near-lossless.

## Layout

```
task.yaml                       the declaration (tier, workload, knobs, contract)
seed/                           the starting program, and the git root per candidate
  h3spec/__init__.py            overlay finder: shadows vllm_omni.* and vllm.*
  h3spec/overlay/               the candidate's patch — empty in the seed
  bench.py                      local bit-exactness + timing harness
  refdata/                      local (non-graded) prompts and stock answers
make_refdata.py                 rebuilds both reference files from one engine load
grader/src/h3_video_grader/
  grader.py                     scoring, the exactness gate, the reference cache
  _worker.py                    the resident engine subprocess (one role)
  workload.py                   Scenario + prompt pool
taskdata/                       private: graded prompts and frozen stock answers
```

## Running it

```bash
# rebuild frozen references (needed after any scenario or engine change)
/root/h3/.venv/bin/python examples/h3_video/make_refdata.py

# validate the harness end to end by grading the stock seed (expect ~1.00x)
python3 -m speccomp.driver --task examples/h3_video/task.yaml \
    --run-dir examples/h3_video/results/check --check

# evolve
nohup python3 -u -m speccomp.driver \
    --task examples/h3_video/task.yaml \
    --run-dir examples/h3_video/results/t1-bitexact \
    --generations 20 --n-children 5 --top-k 3 --workers 2 \
    > /tmp/h3-t1.log 2>&1 &
```

Re-running the same `--run-dir` resumes from the last completed generation.

## Building the engine environment (not shipped with the repo; rebuild per machine)

> **Authoritative spec card: [`ENV.md`](ENV.md)** — exact qualified versions,
> hardware gates, the pinned [`engine-requirements.lock.txt`](engine-requirements.lock.txt),
> build/warm/verify commands, and the acceptance gate. The generic process and
> cross-example rules live in [`../ENGINE_ENV.md`](../ENGINE_ENV.md). The
> summary below is kept for orientation; follow ENV.md to actually rebuild.

This example needs three large assets that cannot travel with the repository:

| asset | size | where it ends up |
|---|---|---|
| engine venv (vLLM 0.30.0 + vLLM-Omni 0.30.0 + torch 2.13.0+cu130) | ~20 GB | `grader.args.worker_python` |
| MiniMax-H3 FL2VA weights | 135 GiB | `grader.args.pipeline_dir` |
| one GPU with ≥150 GiB (GB200-class; the engine holds ~116 GiB at runtime) | — | `cuda:0` |

### 1. Engine venv

The engine under optimisation lives in its own venv, separate from the
grader's venv (which never imports vLLM). The version triple is **not
negotiable**: the task, its frozen references and the quality budgets were
qualified against exactly this stack.

```bash
uv venv /root/h3/.venv --python 3.12 --seed --clear
uv pip install --python /root/h3/.venv/bin/python vllm==0.30.0 --torch-backend=auto
uv pip install --python /root/h3/.venv/bin/python vllm-omni==0.30.0
# verify — with the host's PYTHONPATH stripped (see pitfalls below):
env -u VIRTUAL_ENV -u PYTHONPATH /root/h3/.venv/bin/python -c "
import torch, vllm, vllm_omni
from importlib.metadata import version
print(torch.__version__, torch.version.cuda, version('vllm'), version('vllm-omni'), torch.cuda.is_available())"
```

Put it on **local disk** if you can: importing torch from a network mount
adds minutes to every worker start.

### 2. Model weights

Obtain the MiniMax-H3 FL2VA checkpoint (packed video/audio diffusion
weights) and stage it to fast local disk at `grader.args.pipeline_dir`
(default `/root/models/MiniMax-H3/FL2VA`). A network mount reading at
<1 GB/s turns one engine load into ~45 minutes and exhausts the
orchestrator's startup budget; local disk loads in ~90 s. A 16-way
parallel copy of the tree is enough to stage it:

```bash
SRC=<your FL2VA source> DST=/root/models/MiniMax-H3/FL2VA
mkdir -p "$DST" && cd "$SRC"
find . -type d | while read -r d; do mkdir -p "$DST/$d"; done
find . -type f -print0 | xargs -0 -P 16 -I{} cp -f "{}" "$DST/{}"
```

### 3. Wire it into task.yaml

- `grader.args.worker_python` → `<your h3 venv>/bin/python`
- `grader.args.pipeline_dir` → `<your staged FL2VA path>`
- `spec.audit.upstream` (two entries) → the venv's `vllm_omni/` and `vllm/`
  site-packages directories (the baseline the overlay diff is taken against)

### 4. Validate without spending tokens

```bash
python3 -m speccomp.driver --task examples/h3_video/task.yaml \
    --run-dir examples/h3_video/results/check --check
```

Expect the stock seed to grade ~1.00x against the frozen references. If
the references were built with a different engine build or shape list,
rebuild them first with `make_refdata.py` (see the driver's `--check`
output; a stale reference fails loudly, not silently).
### Pitfalls paid for on the original box

- **FIXED (2026-11-18): the postprocess D2H wedge.** On a freshly rebuilt
  engine venv the grader's worker wedged deterministically around request
  ~44 of the interleaved scored+offspec schedule: the orchestrator thread
  spun in `_minimax_h3_post_process`'s `video.detach().cpu().numpy()` (the
  final GPU→CPU transfer of the decoded frames) while the GPU sat idle
  (2% util, ~206 W). It was a hang, not slowness — zero progress for 30 min
  at `request_timeout=1800`. Root cause: the **pageable** D2H copy stalls on
  a cross-stream/staging path that only manifests in the subprocess worker
  under the round-robin offspec schedule. Discriminating facts: running the
  same engine **in-process never wedges**; subprocess + sequential
  scored-only also fine; only subprocess + interleaved offspec wedges.
  **The fix** (in `grader/.../_worker.py`, default on, `H3_POST_PIN=0`
  reproduces the bug): replace the pageable `.cpu()` with a **pinned-memory
  copy on a dedicated CUDA stream**. This changes only the final output
  transfer — all GPU compute is untouched, and candidate/reference both run
  the same worker so the comparison stays fair. Verified: stock wedges at
  ~44/51 requests, the fix completes 51/51, and `--check` grades the stock
  seed at ~1.006x with the quality budget passed. Ruled out along the way
  (all ineffective): attention backend (TRTLLM and CUDNN identical),
  `janus` 2.0.0 vs 2.1.1, cumem allocator, torch.compile, flashinfer cold
  cache, `torch.cuda.synchronize()` before the copy,
  `CUDA_DEVICE_MAX_CONNECTIONS=1`, and `empty_cache()` between requests.
  The original runs hit the same bug (~31% of sessions, 40 retries in the
  88-eval h3-video-v1-flash-1107 run) but their retries happened to recover;
  this rebuild's threshold was low enough that every block wedged.
- **FIXED (2026-11-18): the audio quality gate's torchaudio.** Once the
  wedge no longer blocked progress, `_check_quality`'s `_log_mel` died on
  `import torchaudio`: `lpips` pulls a private torch into the grader venv,
  and with `system_site_packages: true` the otherwise-inherited
  `/opt/venv` torchaudio is built against a *different* torch and fails
  `torch.ops.load_library`. Fix: declare `torchaudio` in
  `grader/pyproject.toml` so it is installed paired with the grader venv's
  own torch (same class of bug as the lpips note in that file).
- **The first run must warm the flashinfer JIT cache, or it fails as a
  wedge.** flashinfer compiles/downloads TRTLLM attention cubins **at
  runtime, from NVIDIA's public artifactory** (`edge.urm.nvidia.com`). On a
  cold cache the first denoise step of each new kernel shape costs tens of
  seconds (observed: step 1 of 50 at 54 s vs the usual 0.15 s), and a
  request that hits several uncached kernels blows the grader's 180 s
  per-request timeout — surfacing as `_EngineWedge: no 'done' within 180s`
  on *every* retry, which looks like a broken engine but is not. Warm the
  cache once (network required, ~1 GB, cached under
  `/root/.cache/flashinfer`, instance-local) by running the local bench
  over all shapes before the first `--check` or evolution run:

  ```bash
  cd examples/h3_video/seed && env -u VIRTUAL_ENV -u PYTHONPATH \
      /root/h3/.venv/bin/python bench.py
  ```

  The bench uses a fixed LOCAL prompt set and the public `refdata/`
  references, never the graded pool, so warming it cannot leak answers.
- **A new workload needs a new `--run-dir`.** The driver freezes
  `config.yaml` (including the shape set) into the run dir at creation and
  resumes from that copy, ignoring later task.yaml edits. The
  `results/check` and `results/t1-bitexact` dirs carry the old two-shape
  workload and cannot be resumed against the new one.
- `PYTHONPATH` is unset for the worker: the host image points it at
  `/opt/venv`, which holds a different torch.
- `GLOO_SOCKET_IFNAME` is forced to `lo`: the image presets `bond1`, which does
  not exist here, and gloo fails to initialise without this even on one GPU.
- vLLM-Omni logs to **stdout**, so the worker duplicates the real stdout to a
  private fd for its JSON protocol and repoints fd 1 at stderr. Redirecting the
  fd (not `sys.stdout`) also catches C-extension and child-process output.
- Tearing down an engine frees 116 GiB and takes tens of seconds; the spawned
  `DiffusionWorker` child does **not** match a `vllm serve` process pattern and
  must be reaped by the PID `nvidia-smi` reports, or the next load dies on
  CUDA OOM.
- Measurement is serialised by an flock (`gpu_lock_path`) so the driver may use
  more than one worker without two engines colliding on the device.

## Verified on this box, before the first run

Each of these was measured, not assumed; several changed the design.

| Claim | Evidence |
|---|---|
| Stock H3 is bit-exact reproducible **in a process** | Same request twice, same seed: identical frame and audio sha256. |
| …and **across a process restart** | Re-measured after a full teardown and reload: identical. This is what licenses the frozen reference. |
| The overlay reaches the process that runs the model | A marker written at import time of an overlaid `denoise_loop.py` carried PID 3312553 — the same PID `nvidia-smi` reported holding 122 GiB. vLLM-Omni's `DiffusionWorker` is forked, so it inherits `sys.meta_path`. |
| The output exposes pre-mux signal | `images[0]` is uint8 RGB; `_multimodal_output['audio']` is float. 38 arrays hashed per evaluation at the current shape list. |
| Measurement noise floor | Grading the unmodified seed against a fresh stock reference — two identical engines that should tie at 1.000 — returned **0.977** and **0.965**, with 7% MAD on the smaller scored shape. `min_gain` is 0.04 and `audit.min_speedup` 1.05 because of this, not by taste. |
| Stock's own precision switches | `matmul_allow_tf32=False`, `cudnn_allow_tf32=**True**`, `float32_matmul_precision=highest`. The gate compares against these, recorded in refdata. An absolute "all must be False" table failed the unmodified engine on the first check. |

### Two bugs the harness has already paid for

**Grouped plans fabricated an off-spec regression.** With all scored requests
first and off-spec last, the off-spec leg always landed in the tail state of a
65-second burst, and the two roles are measured minutes apart, so it did not
cancel. Two stock engines that should have tied read `off_long` at **0.465x** —
enough to trip `watchdog.min_offspec` on every candidate, forever. The plan is
now round-robin and the same comparison reads 1.058x.

**A leaked engine child eats the next candidate.** `vLLM-Omni::DiffusionWorker`
does not always die with its parent and its argv matches no `vllm serve`
pattern; a survivor holds ~116 GiB and the next load fails with CUDA OOM. The
grader reaps GPU processes that are descendants of its own worker after every
block, and `run_t1.sh` clears the device before each driver attempt.

## Known limitations

- ~~**The scored shapes are scaled-down proxies, and that biases the search.**~~
  **Fixed (2026-10-16): the scored set now spans four axes.** The original
  two-shape set let the search over-reward per-request fixed costs — the first
  run's champion scored 1.56x on the small shapes but only **1.0196x** at the
  1344x768 / 8 s / 50-step production shape, because per-request fixed costs
  are 23% of a 2 s request and 2% of a 277 s one. The scored set is now six
  shapes across resolution (448/672/832 width), duration (4 s / 8 s, the
  latter exactly on the engine's 17n+5 frame grid), step count (6 / 8 / 50,
  so the denoise loop dominates at least one leg) and aspect (16:9 / 9:16).
  A win that specialises one shape is now diluted by every shape it does not
  help. Re-timing the champion at the production shape (prodcheck.py)
  remains mandatory — 1344x768 is still too expensive to score directly.
- **The no-op fingerprint is file-level.** It sees whether the overlay shadows
  anything, not whether a landed edit changed a kernel. `spec.noop_gate` is off
  for that reason; the fingerprint is still recorded on every candidate.
- **The reference timing is cached for an hour.** Correctness never uses the
  cache. A comparison made against an older stock measurement carries its age
  in `metadata["reference"]`.

### A third bug, found by the run itself

The first implement agent wrote its own `grab2.sh` (a free-memory poller with
randomised backoff) and `runbench.sh` (an env wrapper clearing `PYTHONPATH`
and setting `GLOO_SOCKET_IFNAME=lo`) before it could use `bench.py` at all.
It was working around three defects in the seed:

- `bench.py` used `setdefault` for `GLOO_SOCKET_IFNAME`, so the image's
  `bond1` survived — the same mistake already fixed in `_worker.py` and not
  carried across.
- `bench.py` did not clear `PYTHONPATH`, so it imported the host torch.
- `bench.py` took no lock, so two agents benching, or an agent benching while
  the grader measured, raced for a device that fits one engine.

All three are fixed in the seed. The third was the serious one: an unlocked
bench overlapping a graded measurement corrupts the only number this example
produces, and it fails silently rather than loudly.
