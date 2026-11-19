# ENV — qwen_cpp_llama (llama.cpp on CPU, Qwen2.5-0.5B)

> Spec card for rebuilding this example's environment. Follow
> [`../ENGINE_ENV.md`](../ENGINE_ENV.md). **No pip engine venv here**: the
> engine is the llama.cpp C++ source tree shipped in `seed/cpp/`, compiled to
> `libllama.so` at engine-construction time. The reproducibility anchors are
> the **C++ toolchain** and the **shipped source + GGUF weights**, not a Python
> lock file. Verified: `task_t1_cpu.yaml --check` passes (llama.cpp builds and
> the baseline grades cleanly). The sibling `qwen_cpp_llama_decode` uses the
> same engine/model and differs only in the scored metric (decode-step geomean).

## 0. Hardware / OS gates

| requirement | value | why |
|---|---|---|
| CPU | x86-64 or aarch64, ≥4 cores (task pins **1 thread** for scoring) | tier-1 CPU decode |
| RAM | ≥8 GiB | 0.5B fp32 weights + KV |
| OS / compiler | Ubuntu 24.04, **g++/gcc 13.3.0** | builds llama.cpp + ggml |
| cmake | **3.28.3** | llama.cpp build system |
| Python | 3.12 (framework + grader venvs only) | engine itself is C++ |
| GPU | **not required** | pure CPU task |

## 1. Toolchain (the qualified build set)

| tool | version |
|---|---|
| g++ / gcc | 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04) |
| cmake | 3.28.3 |
| make / ninja | as shipped with the distro |

The engine wrapper builds `seed/cpp/` with CMake at construction. Compiler
flags / arch matter for a lossless tier-1 build: the grader reads the live
engine's precision switches and weight-dtype census and refuses a build that
flips them (see `_worker.py`). Keep the default fp32 / no-fast-math build.

## 2. Model weights

Qwen2.5-0.5B. `grader.args.model_dir` points at a directory containing the
**GGUF** file `qwen2.5-0.5b-f16.gguf` (f16 weights; the engine dequantises to
fp32 for the tier-1 contract). On the reference box it lives at
`/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B/` alongside the HF files. If
you only have HF safetensors, convert with llama.cpp's `convert_hf_to_gguf.py`
to f16. Both ref and cand roles read the **same** GGUF.

## 3. Build / wire

Nothing to pip-install for the engine. Ensure the toolchain (§1) is present,
then:

- `grader.args.model_dir` → dir holding `qwen2.5-0.5b-f16.gguf`
- `seed/cpp/` is the engine source (shipped; do not replace it — the candidate
  edits it via the overlay and the grader rebuilds)
- framework + grader venvs: `uv sync` at repo root; the grader venv is built
  from `grader/pyproject.toml` (stdlib-only worker; the engine is reached via
  the compiled `libllama.so`, not a Python engine venv)

## 4. Verify (acceptance gate)

```bash
python3 -m speccomp.driver --task examples/qwen_cpp_llama/task_t1_cpu.yaml \
    --run-dir /tmp/qcl-check --check
```

Pass: llama.cpp compiles, baseline graded, tier-1 precision/dtype gates pass,
no crash. Note the stock self-check can read **>1.00x** here: the `ref` role
uses a bundled prebuilt `libllama.so` while `cand` rebuilds from source with
the local toolchain, so a faster local build legitimately scores above 1. That
is expected, not a bug. Run on an otherwise-idle CPU (the decode metric is
timing-sensitive; co-running another bench inflates/deflates it).

> **Hardware note:** CPU-portable (no GPU arch gate), but **absolute times and
> achieved speedups depend on the CPU** (core count, SIMD width, memory
> bandwidth). The reference numbers are from the reference CPU; a different CPU
> gives different timings and possibly a different speedup for the same patch.
> The ~1.00x stock self-check gate itself is relative and transfers. Re-run
> `--check` on the new box. See [`../ENGINE_ENV.md`](../ENGINE_ENV.md) →
> "Measurements are hardware-specific".

## 5. Evolution-ready checklist

- [ ] `--check` passes (build + tier-1 gates)
- [ ] GGUF present at `model_dir`
- [ ] toolchain matches §1 (or re-qualify after any compiler change)
- [ ] CPU idle during grading (1-thread scoring)
- [ ] for `qwen_cpp_llama_decode`: same env, `task_decode_50g.yaml` /
      `task_t1_cpu.yaml` — decode-step geomean metric
