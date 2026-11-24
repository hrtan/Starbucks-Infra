# FastWAM on GB200 (aarch64) — setup notes

Date: 2026-11-21. Machine: NVIDIA GB200 (189GB, sm_100), Ubuntu 24.04 container,
aarch64, 144 cores visible (cgroup quota 8 cores), driver 580.105.08 / CUDA 13.0.

## Environment

- Dedicated venv: `/root/venvs/fastwam` (CPython 3.10.20 via uv). The shared
  `/opt/venv` (py3.12, torch 2.9.1) was NOT modified.
- `torch==2.7.1+cu128` aarch64 wheel from https://download.pytorch.org/whl/cu128
  (sm_100 supported). `torchvision==0.22.1` from PyPI (aarch64 CPU build —
  torchvision has no cu128 aarch64 wheel; only CPU transforms are used here).
- `torchcodec==0.4.0` skipped: no aarch64 wheel; optional at runtime
  (`video_utils.py` falls back to pyav). Only affects training-data video decode.
- All other pins from `pyproject.toml` installed as-is (deepspeed 0.18.7 built
  with `--no-build-isolation`).
- IMPORTANT: the machine sets `PYTHONPATH=/opt/venv/lib/python3.12/site-packages`
  globally; it must be unset for this venv (see `env.sh`).

## LIBERO

- Clone: `/root/fastwam_setup/LIBERO` (upstream main, shallow), installed
  editable with `--no-deps`. Added empty `libero/__init__.py` (upstream relies
  on legacy develop-mode namespace imports; uv's editable finder needs it).
- `~/.libero/config.yaml` pre-created with default paths (avoids interactive
  first-import prompt).
- Runtime deps installed manually (upstream requirements.txt pins are ancient):
  robosuite==1.4.1 (--no-deps), mujoco==3.3.2, bddl==1.0.1, future, easydict,
  h5py, gym==0.25.2, cloudpickle, opencv-python-headless, matplotlib, numba,
  scipy, pynput, toml, pyyaml, networkx.

## Headless rendering (EGL)

Container ships NVIDIA compute libs only, no GL/EGL userspace. Extracted
matching-version libs from
`libnvidia-gl-580_580.105.08-0ubuntu1_arm64.deb` (CUDA repo ubuntu2404/sbsa)
into `/root/fastwam_setup/nvidia-libs/` (project-local, no system dirs touched):

```
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
export LD_LIBRARY_PATH=/root/fastwam_setup/nvidia-libs
export __EGL_VENDOR_LIBRARY_FILENAMES=/root/fastwam_setup/nvidia-libs/10_nvidia.json
```

Verified: mujoco 3.3.2 offscreen render + LIBERO env reset/step on GPU EGL.

## Models / checkpoints (all under ./checkpoints)

- `fastwam_release/libero_uncond_2cam224.pt` (12GB) + dataset_stats.json — HF
  `yuanty/fastwam`.
- `Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth` (11.4GB) +
  `Wan2.2_VAE.pth` (2.8GB) — HF originals (ModelScope was ~68KB/s from here;
  the DiffSynth converted-safetensors repo is ModelScope-only).
  => run eval with `model.redirect_common_files=false` so the loader uses these
  originals. Registry hashes are key/shape-based, format-independent.
- `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/*` tokenizer — HF.
- `DIFFSYNTH_MODEL_BASE_PATH=$(pwd)/checkpoints`.
- Wan2.2 DiT weights + ActionDiT backbone preprocessing NOT needed for released
  ckpt eval (`skip_dit_load_from_pretrain=true`, `action_dit_pretrained_path=null`
  in configs/sim_libero.yaml).

## Running

```bash
source /root/fastwam_setup/env.sh
cd /mnt/workspace/tanhaoru_thr/iterate/v3/FastWAM
# full LIBERO benchmark (40 tasks x 50 episodes), 1 GPU:
python experiments/libero/run_libero_manager.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 \
  MULTIRUN.num_gpus=1 \
  model.redirect_common_files=false
```

## Benchmark run (2026-11-21)

- Smoke test: libero_spatial task 0, 2 trials -> **2/2 success**
  (`evaluate_results/smoke_test/`), ~13s/episode steady-state on GB200
  (first episode includes ~60s torch.compile).
- Full LIBERO benchmark: 4 suites x 10 tasks x 50 episodes = 2000 episodes.
  The stock manager assumes 1 worker/GPU (8 GPUs by default); this box has 1
  GPU, so `/root/fastwam_setup/run_libero_parallel.py` runs 4 persistent
  workers of the repo's UNCHANGED `eval_libero_single.py` on GPU 0 (distinct
  LIBERO_WORKER_IDs, same file-backed task queue, ~26GB VRAM each).
  Results: `evaluate_results/libero_full_uncond/` (per-task JSONs, rollout
  videos, summary.csv / task_success_rates.csv / summary.json at the end).
  Resume: rerun the same command; completed tasks are skipped.
- Model assets also copied to local NVMe `/root/fastwam_assets/checkpoints`
  (NAS single-stream reads ~77MB/s); env.sh points DIFFSYNTH_MODEL_BASE_PATH
  there. Pass the local ckpt path via --ckpt for fast worker startup.
- Workers must start STAGGERED (--stagger-seconds 75): container memory
  cgroup is ~108GB (host shows 955GB); 4 simultaneous model loads OOM-killed
  a worker. Steady-state worker RSS is only ~4.5GB.

### Final results (2026-11-21, completed)

`libero_uncond_2cam224.pt`, sigma_shift=5.0, 40 tasks x 50 episodes = 2000,
wall time ~75 min with 4 workers on 1 GB200:

| Suite | Success | Rate |
| --- | --- | --- |
| libero_spatial | 486/500 | 97.20% |
| libero_object | 499/500 | 99.80% |
| libero_goal | 478/500 | 95.60% |
| libero_10 (Long) | 471/500 | 94.20% |
| **Average** | 1934/2000 | **96.70%** |

(README's 97.75%/98.55% table is the newer optional-IDM checkpoint, not this
base uncond ckpt.) Outputs: summary.json / summary.csv /
task_success_rates.csv + 2000 rollout mp4s under
`evaluate_results/libero_full_uncond/`.

## RoboTwin: NOT feasible on this machine

RoboTwin requires `sapien` (Vulkan/PhysX simulator) which publishes **x86_64
wheels only**; no aarch64 support upstream. Also needs RoboTwin assets +
mplib (x86-only). LIBERO is the benchmark runnable here.