# ENV — qwen38_flash_vllm (Qwen3.8-Flash-Next-NVFP4 on vLLM 0.32)

> Spec card for rebuilding this example's engine environment. Follow the
> generic process in [`../ENGINE_ENV.md`](../ENGINE_ENV.md); this file supplies
> the concrete values. Versions captured from a **verified-working** env
> (`task_smoke.yaml --check` passed: engine load, off-spec checks, overlay
> accounting all clean). Full pinned set:
> [`engine-requirements.lock.txt`](engine-requirements.lock.txt) (198 packages).

## 0. Hardware / OS gates

| requirement | value | why |
|---|---|---|
| GPU | NVIDIA **GB200** (sm_100), ≥185 GiB HBM | NVFP4 experts + BF16 rest; ~120 GiB resident |
| GPU driver | 580.x (CUDA 13 capable) | torch 2.13 cu13 build |
| CUDA | 13.0 | nvcc sm_100a for the candidate's CuTe/CUDA kernels |
| Python | 3.12 | engine venv |
| Local NVMe | ≥140 GiB free | 129 GiB checkpoint staged off NAS |
| Network | PyPI/mirror + `edge.urm.nvidia.com` | flashinfer runtime cubins |

## 1. Key versions (qualified set)

Engine venv (`grader.args.worker_python` / `bench_command`):

| package | version |
|---|---|
| vllm | **0.32.0** |
| torch | **2.13.0** (cu13) |
| flashinfer-python | **0.7.0.post1** |
| triton | 3.7.1 |
| transformers | 5.19.0 |
| numpy | 2.3.5 |
| nvidia-cudnn-cu13 | 9.20.0.48 |
| xgrammar | 0.2.8 |
| tokenspeed-triton | 3.9.10.post20261008 |

Install from the lock file to avoid transitive drift; the vllm/torch/flashinfer
set is what the task's tier-3 quality budgets and frozen references were
qualified against.

## 2. Model weights

Qwen3.8-Flash-Next-NVFP4, ~124 GiB on NAS
(`/mnt/workspace/tanhaoru_thr/models/Qwen3.8-Flash-Next-NVFP4`), **staged to
local NVMe at `/tmp/q38nvme`** (`grader.args.model_dir`). NAS reads make engine
load crawl; local NVMe loads in ~minutes. Stage with a parallel copy:

```bash
SRC=<your Qwen3.8-Flash-Next-NVFP4 source>  DST=/tmp/q38nvme
mkdir -p "$DST" && cd "$SRC"
find . -type d | while read -r d; do mkdir -p "$DST/$d"; done
find . -type f -print0 | xargs -0 -P 16 -I{} cp -f "{}" "$DST/{}"
```

## 3. Build the engine venv

```bash
uv venv /path/to/vllm032 --python 3.12 --seed --clear
uv pip install --python /path/to/vllm032/bin/python \
    -r examples/qwen38_flash_vllm/engine-requirements.lock.txt --torch-backend=auto
# minimal alternative (may drift): uv pip install … vllm==0.32.0 --torch-backend=auto
```

Verify (strip host PYTHONPATH):

```bash
env -u VIRTUAL_ENV -u PYTHONPATH /path/to/vllm032/bin/python -c "
import torch, vllm; from importlib.metadata import version
print(torch.__version__, version('vllm'), torch.cuda.is_available())"
# expect: 2.13.0 0.32.0 True
```

## 4. Wire task.yaml

- `grader.args.worker_python` → `<vllm032>/bin/python`
- `grader.args.model_dir` → `/tmp/q38nvme` (staged checkpoint)
- `spec.bench_command` → `<vllm032>/bin/python bench.py`
- `spec.audit.upstream` → `{"q38spec/overlay/": "<vllm032>/lib/python3.12/site-packages/"}`
  (overlay diff baseline)

## 5. Warm flashinfer JIT cache

Same as h3: flashinfer pulls TRTLLM cubins from `edge.urm.nvidia.com` at
runtime; warm once via the seed bench before the first `--check`/evolution so
cold-cache kernel downloads don't blow the request timeout. Cache lives in
`/root/.cache/flashinfer` (instance-local).

## 6. Verify (acceptance gate)

```bash
python3 -m speccomp.driver --task examples/qwen38_flash_vllm/task_smoke.yaml \
    --run-dir /tmp/q38-smoke --check
```

Pass: engine loads, baseline graded, off-spec requests checked, overlay
accounting reported, no `_EngineWedge`. The full `task.yaml` uses the same
engine; smoke is the cheap gate. If it wedges, warm the flashinfer cache and
confirm the GPU is exclusive.

> **Hardware note:** the ~1.00x stock self-check is *relative* and transfers to
> any box where the engine runs; absolute times and evolution speedups (e.g.
> the v1 1.106x) are **GB200-specific**. The TRTLLM cubins / `+cu130` wheels are
> sm_100/CUDA-13 only — a different GPU arch needs a different backend/wheel set
> and re-qualification, and frozen references may need rebasing. See
> [`../ENGINE_ENV.md`](../ENGINE_ENV.md) → "Measurements are hardware-specific".

## 7. Evolution-ready checklist

- [ ] smoke `--check` passes
- [ ] checkpoint staged on local NVMe, `model_dir` points there
- [ ] flashinfer cache warm
- [ ] GPU exclusive during grading
- [ ] any version change → re-freeze lock file + re-run smoke
