# ENV — h3_video (MiniMax-H3 FL2VA on vLLM-Omni)

> Spec card for rebuilding this example's engine environment on a new machine.
> Follow the generic process in [`../ENGINE_ENV.md`](../ENGINE_ENV.md); this
> file supplies the h3-specific values. Every version below was captured from
> a **verified-working** environment (`--check` grades the stock seed at
> ~1.006x with the quality budget passed). The full pinned set is in
> [`engine-requirements.lock.txt`](engine-requirements.lock.txt) (261 packages).

## 0. Hardware / OS requirements (hard gates)

| requirement | value | why |
|---|---|---|
| GPU | NVIDIA **GB200** (sm_100 / Blackwell datacenter), ≥185 GiB HBM | engine holds ~116 GiB; TRTLLM-gen cubins target sm_100a |
| GPU driver | **580.105.08** (verified) | CUDA 13 runtime |
| CUDA toolkit | **13.0** (V13.0.88) | torch `+cu130` wheels |
| Python | **3.12.3** | engine + grader venvs |
| Local disk | ≥160 GiB free | 135 GiB weights staged off NAS |
| Network | reach PyPI (or mirror) **and** `edge.urm.nvidia.com` | flashinfer downloads cubins at runtime |

A different GPU arch (e.g. H100 sm_90) is **not** covered by this card: the
TRTLLM-gen attention cubins and the `+cu130` wheel set are Blackwell/CUDA-13
specific. Re-qualify before attempting.

## 1. Key versions (the qualified set)

Engine venv (runs the model; `grader.args.worker_python`):

| package | version |
|---|---|
| vllm | **0.30.0** |
| vllm-omni | **0.30.0** |
| torch | **2.13.0+cu130** |
| torchaudio | 2.11.0+cu130 |
| torchvision | 0.28.0+cu130 |
| torchcodec | 0.17.0+cu130 |
| flashinfer-python | **0.6.18.post1** (pinned by vllm 0.30.0) |
| triton | 3.7.1 |
| transformers | 5.14.1 |
| diffusers | 0.40.0 |
| janus | 2.0.0 |
| numpy | 2.3.5 |
| fa3_fwd | 0.0.3 |
| nvidia-cudnn-cu13 | 9.20.0.48 |

The vllm / vllm-omni / torch triple is **not negotiable**: the task's frozen
references and quality budgets were qualified against exactly this stack.
Everything else is pinned in the lock file — install from it to avoid
transitive drift (see ENGINE_ENV.md, "freeze when it works").

Grader venv (auto-built by the framework from `grader/pyproject.toml`; do NOT
hand-build): torch 2.15.0, torchaudio 2.11.1, torchvision 0.29.2, lpips 0.1.4,
numpy 2.5.5, scipy 1.18.1. Its torch is deliberately independent of the
engine's; `torchaudio` is declared in `grader/pyproject.toml` so it pairs with
the grader's own torch (see Pitfalls in README).

Framework venv: `uv sync --group dev` at repo root (pyyaml / numpy /
scikit-learn; see repo `pyproject.toml` + `uv.lock`).

## 2. Model weights

MiniMax-H3 **FL2VA**, 135 GiB, diffusers-0.32.2 layout (`MiniMaxH3Pipeline`:
text_encoder / tokenizer / transformer / video_vae / audio_vae / processor).
DiT: hidden 5376, 50 layers, 56 heads × head_dim 128. Stage it to **local
disk** (NAS reads turn one engine load into ~45 min; local ~90 s):

```bash
SRC=<your FL2VA source>  DST=/root/models/MiniMax-H3/FL2VA
mkdir -p "$DST" && cd "$SRC"
find . -type d | while read -r d; do mkdir -p "$DST/$d"; done
find . -type f -print0 | xargs -0 -P 16 -I{} cp -f "{}" "$DST/{}"
```

## 3. Build the engine venv

```bash
uv venv /root/h3/.venv --python 3.12 --seed --clear
# Exact repro (preferred): install the captured pin set.
uv pip install --python /root/h3/.venv/bin/python \
    -r examples/h3_video/engine-requirements.lock.txt --torch-backend=auto
# Minimal alternative (resolves transitive deps fresh — may drift):
#   uv pip install --python /root/h3/.venv/bin/python \
#       vllm==0.30.0 vllm-omni==0.30.0 --torch-backend=auto
```

`--torch-backend=auto` selects the `+cu130` wheels matching the host CUDA.
If the lock file's `+cu130` pins cannot resolve on your index, fall back to the
minimal command and then **re-freeze and re-qualify** (`--check` must still
grade ~1.00x).

Verify the engine imports (strip the host's PYTHONPATH — see ENGINE_ENV.md):

```bash
env -u VIRTUAL_ENV -u PYTHONPATH /root/h3/.venv/bin/python -c "
import torch, vllm, vllm_omni
from importlib.metadata import version
print(torch.__version__, torch.version.cuda, version('vllm'),
      version('vllm-omni'), torch.cuda.is_available())"
# expect: 2.13.0+cu130 13.0 0.30.0 0.30.0 True
```

## 4. Wire task.yaml

- `grader.args.worker_python` → `/root/h3/.venv/bin/python`
- `grader.args.pipeline_dir` → `/root/models/MiniMax-H3/FL2VA`
- `spec.audit.upstream` (two entries) → the venv's `vllm_omni/` and `vllm/`
  site-packages dirs (overlay diff baseline)

## 5. Warm the flashinfer JIT cache (required before first run)

flashinfer downloads TRTLLM attention cubins from `edge.urm.nvidia.com` at
runtime. Cold cache makes the first step of each new kernel shape cost tens of
seconds and blows the 180 s request timeout (looks like a wedge, isn't). Warm
once with the local bench (uses local prompts + public refdata, never the
graded pool):

```bash
cd examples/h3_video/seed && env -u VIRTUAL_ENV -u PYTHONPATH \
    /root/h3/.venv/bin/python bench.py
```

Cache lands in `/root/.cache/flashinfer` (instance-local; re-warm after a
container restart).

## 6. The two code fixes (already in the repo — do not re-apply)

Both are required for `--check` to pass; they ship in the grader code, so a
fresh checkout gets them automatically:

1. **Postprocess D2H wedge fix** — `grader/src/h3_video_grader/_worker.py`
   replaces the pageable `video.cpu()` with a pinned-memory copy on a
   dedicated CUDA stream (`H3_POST_PIN`, default on; `=0` reproduces the bug).
   Without it the worker wedges at ~request 44 of the interleaved schedule.
2. **torchaudio dependency** — declared in `grader/pyproject.toml` so the
   audio quality gate loads a torchaudio paired with the grader venv's torch.

Full root-cause analysis and the ruled-out hypotheses: README → Pitfalls.

## 7. Verify (the acceptance gate)

```bash
python3 -m speccomp.driver --task examples/h3_video/task.yaml \
    --run-dir examples/h3_video/results/check --check
```

**Pass criteria:** `CHECK score≈1.00x` (stock self-eval; 1.006x observed),
`within the declared quality budget`, all off-spec shapes ≥~1.0x, `overlay: 0
module(s)`. If it wedges (`_EngineWedge`), confirm `H3_POST_PIN` is on and the
flashinfer cache is warm; if the audio gate errors on torchaudio, confirm the
grader venv installed it.

> **Hardware note:** the ~1.00x gate is a *relative* stock-vs-stock check and
> transfers to any box where the engine runs. But the 1.006x figure, all
> absolute times, and any evolution speedup are **GB200-specific** — expect
> different numbers elsewhere. This card's kernels/wheels are sm_100a/CUDA-13
> only; a different GPU arch needs re-qualification (different backend/wheels),
> and the frozen quality references may need rebasing. See
> [`../ENGINE_ENV.md`](../ENGINE_ENV.md) → "Measurements are hardware-specific".

## 8. Evolution-ready checklist

- [ ] `--check` grades ~1.00x (section 7)
- [ ] flashinfer cache warm (section 5)
- [ ] weights on local disk, `pipeline_dir` points there
- [ ] GPU exclusive during grading (the framework's `gpu_lock_path` flock)
- [ ] engine venv freeze saved (if you changed any version, re-freeze into
      `engine-requirements.lock.txt` and re-run `--check`)
