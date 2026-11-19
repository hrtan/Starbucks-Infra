# ENV — qwen_image (diffusers Qwen-Image-2.1)

> Spec card for rebuilding this example's engine environment. Follow
> [`../ENGINE_ENV.md`](../ENGINE_ENV.md). **Two variants exist — pick the right
> one:**
>
> | variant | task file | device | use | speed |
> |---|---|---|---|---|
> | **GPU** | `task_gpu.yaml` | cuda | **the evolution path (what v1 used)** | seconds/request |
> | CPU | `task.yaml` | cpu | low-resource fallback | minutes/request |
>
> Both were verified on the reference box: **GPU `--check` 0.987x**, CPU
> `--check` 0.998x, quality within budget. Lock files:
> [`engine-requirements-gpu.lock.txt`](engine-requirements-gpu.lock.txt) (71 pkg)
> and [`engine-requirements.lock.txt`](engine-requirements.lock.txt) (52 pkg, CPU).
>
> **Why the CPU check feels absurdly slow:** the 7B pipeline on CPU costs
> ~14 s *per denoise step* plus a per-request weight reload, and the grader
> times a burn block + 3 cand/ref pairs. That is ~1–2 h on CPU vs a few minutes
> on GPU. Same protocol, ~100× hardware gap — not a hang. If you are evolving,
> use the GPU variant.

## 0. Hardware / OS gates

| | GPU variant | CPU variant |
|---|---|---|
| device | NVIDIA GB200 (sm_100), ≥40 GiB free VRAM | ≥4 CPU cores, ≥40 GiB RAM |
| CUDA / driver | CUDA 13, driver 580.x | not needed |
| Python | 3.12 | 3.12 |
| local disk | ≥40 GiB (31 GiB weights) | same |

## 1. Key versions

| package | GPU variant | CPU variant |
|---|---|---|
| torch | **2.14.0+cu130** | **2.14.0+cpu** |
| torchvision | 0.29.1+cu130 | 0.29.2+cpu |
| diffusers | **0.41.0** | 0.41.0 |
| transformers | **5.20.0** | 5.20.0 |
| accelerate | 1.16.0 | 1.16.0 |

**torchvision is mandatory in both**: the embedded Qwen3-VL text encoder's
`Qwen3VLVideoProcessor` raises `ImportError … requires the Torchvision library`
without it. diffusers/transformers install fine without it; the failure only
appears at engine load.

## 2. Model weights (both variants)

Qwen-Image-2.1, 31 GiB (HF `Qwen/Qwen-Image-2.1`). Stage to local disk:
- GPU variant → `/tmp/qwen_image_local/model` (`grader.args.pipeline_dir`)
- CPU variant → `/tmp/speccomp_models/Qwen-Image-2.1`

```bash
SRC=<your Qwen-Image-2.1 source>  DST=<variant path above>
mkdir -p "$DST" && cd "$SRC"
find . -type d | while read -r d; do mkdir -p "$DST/$d"; done
find . -type f -print0 | xargs -0 -P 16 -I{} cp -f "{}" "$DST/{}"
```

## 3. Build the engine venv

```bash
# GPU variant (the evolution path):
uv venv /tmp/qwen_image_local/venv --python 3.12 --seed --clear
uv pip install --python /tmp/qwen_image_local/venv/bin/python \
    -r examples/qwen_image/engine-requirements-gpu.lock.txt --torch-backend=auto
# CPU variant:
uv venv /tmp/qwenimage_venv --python 3.12 --seed --clear
uv pip install --python /tmp/qwenimage_venv/bin/python \
    -r examples/qwen_image/engine-requirements.lock.txt --torch-backend=cpu
```

Verify (strip host PYTHONPATH):

```bash
env -u VIRTUAL_ENV -u PYTHONPATH <venv>/bin/python -c "
import torch, torchvision, diffusers, transformers
from diffusers import QwenImage21Pipeline
print(torch.__version__, torch.cuda.is_available(), diffusers.__version__,
      transformers.__version__); print('QwenImage21Pipeline OK')"
```

## 4. Reference data — the two variants differ here

- **GPU variant:** `reference_file: reference_gpu.json`,
  `ref_tensors_dir: /tmp/qwen_image_local/tensors_gpu`. The shipped
  `taskdata/tensors_gpu/` + `reference_gpu.json` **matched a fresh GPU rebuild
  as-is** (no rebase needed). Copy `taskdata/tensors_gpu` to
  `/tmp/qwen_image_local/tensors_gpu`; `reference_gpu.json` is read from
  `private/taskdata/` automatically.
- **CPU variant:** `ref_tensors_dir` omitted → defaults to
  `private/taskdata/tensors`. **The shipped CPU tensors did NOT match a fresh
  rebuild** (16-step off-spec RMSE 2.923 > 2.55): tiny per-step numerical drift
  from transitive deps / torch build accumulates with step count. Fix: verify
  reproducibility (`_gen_one.py` twice → same sha256), then rebase with
  `make_refdata.py` (~50 min; back up originals first). GPU did not need this.

If a stock `--check` fails the RMSE gate on a fresh rebuild: confirm the engine
is reproducible, then rebase references with the matching `make_refdata*.py`.
Do not chase transitive versions (numpy was ruled out).

## 5. Wire task.yaml (already set in each task file)

- GPU: `worker_python=/tmp/qwen_image_local/venv/bin/python`,
  `pipeline_dir=/tmp/qwen_image_local/model`, `device=cuda`,
  `ref_tensors_dir=/tmp/qwen_image_local/tensors_gpu`,
  `reference_file=reference_gpu.json`
- CPU: `worker_python=/tmp/qwenimage_venv/bin/python`,
  `pipeline_dir=/tmp/speccomp_models/Qwen-Image-2.1`, `device=cpu`

## 6. Verify (acceptance gate)

```bash
# GPU (evolution path):
python3 -m speccomp.driver --task examples/qwen_image/task_gpu.yaml \
    --run-dir /tmp/qimg-gpu-check --check
# CPU:
python3 -m speccomp.driver --task examples/qwen_image/task.yaml \
    --run-dir /tmp/qimg-cpu-check --check
```

Pass: stock graded ~1.00x (GPU 0.987x / CPU 0.998x observed), RMSE within
budget, off-spec checked. GPU takes a few minutes; CPU ~1–2 h (normal). Run on
an idle device.

## 7. Evolution-ready checklist

- [ ] correct variant chosen (GPU for evolution)
- [ ] `--check` ~1.00x within budget
- [ ] torchvision present; weights staged locally
- [ ] references match the engine build (rebase if RMSE gate fails on rebuild)
- [ ] device idle during grading
- [ ] any version change → re-freeze the variant's lock + re-run `--check`

> **Hardware note:** the ~1.00x gate is relative and transfers; the 0.987x /
> 0.998x figures and all absolute times are specific to the reference GB200 /
> CPU. Different hardware → different timings and speedups, and possibly a
> reference rebase. See [`../ENGINE_ENV.md`](../ENGINE_ENV.md) → "Measurements
> are hardware-specific".
