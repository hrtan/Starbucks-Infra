# Qwen-Image-2.1 specialisation (tier 3, quality budget)

> **Rebuild the engine env on a new machine: [`ENV.md`](ENV.md)** (qualified
> versions incl. the mandatory torchvision, pinned
> [`engine-requirements.lock.txt`](engine-requirements.lock.txt), build/verify).
> Generic process: [`../ENGINE_ENV.md`](../ENGINE_ENV.md).

Specialise the diffusers `QwenImage21Pipeline` for a fixed target: generate
visual-lossless images (pixel RMSE ≤ 2.55 gray levels ≈ 40 dB PSNR) faster
than stock, on a CPU.

## Layout

```
seed/qispec/overlay/   the patch: diffusers modules shadowed over upstream
seed/bench.py          local A/B harness (byte-identity + timing)
grader/                tier-3 RMSE grader (worker + coordinator)
taskdata/prompts.json  private prompt pool (graded)
taskdata/tensors/      frozen .npy stock images for the RMSE gate
task.yaml              the task the driver compiles against
```

## Environment

The engine lives in a dedicated venv (the host `PYTHONPATH` shadows the broken
system stack, so every engine invocation clears it):

```
/tmp/qwenimage_venv          diffusers 0.41, transformers 5.20, torch 2.14
```

The checkpoint is `/tmp/speccomp_models/Qwen-Image-2.1` (31 GB, downloaded from
HuggingFace Qwen/Qwen-Image-2.1).

## Build the reference data (once)

```
cd examples/qwen_image
PYTHONPATH= HF_HUB_DISABLE_PROGRESS_BARS=1 \
  /tmp/qwenimage_venv/bin/python make_refdata.py
```

This freezes every scored + off-spec shape x every private prompt (~50 min on
this CPU). Stock Qwen-Image-2.1 is bit-exact reproducible here (two runs, RMSE
0.0), so the frozen answers are authoritative.

## Check the baseline

```
cd /mnt/workspace/tanhaoru_thr/agentcompiler/speccompiler
python3 -m speccomp.driver --task examples/qwen_image/task.yaml \
  --run-dir /tmp/speccomp_runs/qwen-image-check --check
```

## Run the evolution

```
python3 -m speccomp.driver --task examples/qwen_image/task.yaml \
  --run-dir /tmp/speccomp_runs/qwen-image-t3 \
  --generations 50 --n-children 5 --top-k 1 --workers 1 --num-parents 1
```

## Timing (measured on this host, 4 CPU threads, bf16)

| shape      | wall |
|------------|------|
| 256x256, 2 steps | ~43 s |
| 256x256, 4 steps | ~85 s |
| 256x256, 8 steps | ~2.5 min |

The scored set is fixed at 256x256 and varies the denoise step count, because
this container's 32 GB cgroup ceiling OOMs any larger resolution (see STATUS.md).