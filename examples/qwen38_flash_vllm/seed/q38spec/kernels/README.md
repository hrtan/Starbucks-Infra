# `q38spec/kernels` — device code you write, beside the engine you cannot rebuild

vLLM's own 565 MB of compiled extensions cannot be rebuilt here. That does not
mean the device path is closed: you can compile **your own** small CUDA library
and call it from an overlaid Python module. This directory is that library's
source tree.

```
q38spec/kernels/
  src/*.cu          CUDA sources (device + host)
  src/*.cpp         host C++ sources
                    both compiled together into q38spec/kernels/build/libq38kernels.so
  build.py          nvcc driver + cache (no torch needed)
  __init__.py       ctypes loader; `from q38spec import kernels`
  build/            generated, git-ignored
```

## Why not `torch.utils.cpp_extension`

This host has one CPU core. Torch's extension helper spends minutes
preprocessing torch headers before it reaches your file (measured: >5 minutes
with no object file). Calling `nvcc` directly on a C-ABI source tree compiles
the same kernel in about a second:

```
nvcc -shared -Xcompiler -fPIC -O3 -std=c++17 --expt-relaxed-constexpr -arch sm_100a \
     -I <cutlass>/include -I <cutlass>/tools/util/include \
     -o libq38kernels.so src/*.cu src/*.cpp $(cat src/BUILD_FLAGS)
```

- **`sm_100a`**, the arch-specific target: tcgen05 MMA, TMEM and the
  block-scaled FP4/FP8 MMA the NVFP4 path runs on are only reachable there.
  (`Q38_CUDA_ARCH` overrides it.)
- **CUTLASS + CuTe headers** are on the include path (FlashInfer's copy in the
  venv; `Q38_CUTLASS_DIR` points elsewhere). A source that includes
  `<cute/tensor.hpp>` builds in ~15 s instead of ~2 s.
- **`src/BUILD_FLAGS`** (optional): extra nvcc flags, `#` comments allowed --
  e.g. `-lcublasLt` to call cuBLASLt from your host code with an algorithm you
  chose. It is part of the build fingerprint and of the diff. Flags that change
  floating-point semantics (`--use_fast_math`, `--ftz=true`, `--prec-div=false`,
  `--prec-sqrt=false`, `--fmad=false`, ...) are refused: the build fails,
  `try_load()` returns None, and the stock path runs.

`__global__` kernels go in `.cu`; `.cpp` is host C++ only (a launcher, a
pinned-memory helper, a CPU-side gather). Both land in the same library.

The build is cached against the hash of every source and header
(`.cu`/`.cuh`/`.cpp`/`.h`/`.hpp`), the arch and the compiler version, so it
runs once per worktree.

## Use it

```python
from q38spec import kernels

lib = kernels.try_load()          # None if this host cannot build; never raises
if lib is not None:
    lib.add_rmsnorm_bf16(x, residual, weight, eps)
```

`kernels.load()` is the strict form (raises `KernelBuildError` with the compiler
log). `try_load()` is the one to use in an optimisation: the task requires a
fallback to stock, and a missing `nvcc` must not fail the candidate.

`kernels.report()` returns what the grader records per candidate: sources,
arch, compiler, whether a fresh library exists, and the load error if any.

**Build during engine construction, not inside a forward.** Engine
construction is untimed; the first `generate()` is not. Module scope of an
overlaid file is the right place:

```python
_LIB = kernels.try_load()
```

## Add a kernel

1. Put `extern "C"` entry points in `src/*.cu` (or `src/*.cpp` for host-only
   helpers). Take raw pointers
   (`void*` / `const void*`), sizes as `int64_t`, and a `cudaStream_t`.
   Return `cudaError_t` as `int`.
2. Launch on the stream you were given, with `<<<grid, block, 0, stream>>>`.
   No `cudaDeviceSynchronize`, no allocation — that is what makes the kernel
   safe inside a CUDA graph capture.
3. Bind it in `KernelLib` (`__init__.py`) with explicit `argtypes`, or add a
   method in your own module and call `ctypes` yourself.
4. Use `kernels.report()` in your notes to confirm it built.

The shipped `q38_add_rmsnorm_bf16` is a complete template: a block-per-row
fused add + RMSNorm with a warp reduction, matching vLLM's
`fused_add_rmsnorm` semantics (both `x` and `residual` are updated in place).

## Worked integration: replace `fused_add_rmsnorm`

vLLM 0.32 routes `RMSNorm.forward_cuda` through
`vllm/model_executor/layers/layernorm.py` → `ir.ops.fused_add_rms_norm` →
`torch.ops._C.fused_add_rms_norm`. Copy that file into the overlay and insert
the specialised branch ahead of the stock call:

```bash
mkdir -p q38spec/overlay/vllm/model_executor/layers
cp /mnt/workspace/tanhaoru_thr/venvs/vllm032/lib/python3.12/site-packages/vllm/\
model_executor/layers/layernorm.py q38spec/overlay/vllm/model_executor/layers/layernorm.py
```

```python
from q38spec import kernels
_LIB = kernels.try_load()          # module scope: built during engine construction

class RMSNorm(CustomOp):           # ... the copied class ...
    def forward_cuda(self, x, residual=None):
        if (residual is not None and _LIB is not None
                and not envs.VLLM_BATCH_INVARIANT
                and self.variance_size_override is None
                and x.dtype is torch.bfloat16
                and x.dim() == 2 and x.shape == residual.shape
                and x.is_contiguous() and residual.is_contiguous()):
            weight = self.weight.data if self.pass_weight_add else None
            if weight is None or (weight.dtype is torch.bfloat16
                                  and weight.is_contiguous()):
                _LIB.add_rmsnorm_bf16(x, residual, weight,
                                      self.variance_epsilon)
                return x, residual
        return super().forward_cuda(x, residual)   # the stock path, always kept
```

Every check in that condition is a case where the specialised kernel does not
apply; falling through is mandatory, not optional.

## Not every kernel has to be CUDA C++

Several of the hottest kernels in this engine are Python source in the venv
and are changed by overlaying the file, not by writing CUDA:

| share of a decode step | kernels | source |
|---|---|---|
| 12% | hyper-connections (`_hc_*`, `hc_down_silu`) | `vllm/models/qwen4_exp/nvidia/ops/hc.py` (Triton), `.../ops/cute_dsl/` (CuTe-DSL) |
| 4% decode, 31-36% long prefill | QSA sparse attention + indexer | `vllm/models/qwen4_exp/nvidia/ops/qsa*.py` (Triton) |
| 9% | ~300 unfused torch ops | wherever the forward calls them (the engine runs without torch.compile) |

The two largest are binaries: the BF16 GEMMs (cuBLASLt, 44%) and the routed
MoE (TRT-LLM NVFP4, 19%). Their call sites are Python, so an overlay can route
the shapes it covers to a kernel from this directory.

Iterate on one op with `python3 opbench.py` (record its real calls once, then
replay stock vs yours in minutes, no engine load); see where the time went with
`python3 devprofile.py`.

## What still applies

- **Precision is still the contract's.** A kernel may reassociate, fuse, or
  change the reduction order; it may not move the activation or accumulation
  precision, which is why fast-math flags are refused. The same holds for
  Triton: `tl.dot` on fp32 inputs defaults to TF32 -- pass
  `input_precision="ieee"`. The output gate (drift and decode regret) judges
  the result; the auditor reads the code for what the gate cannot see.
- **CUDA graphs.** Decode runs in `FULL_DECODE_ONLY` graphs. A kernel called
  inside a captured region must not synchronise, allocate, or use another
  stream; the wrappers in `__init__.py` take the current stream for you.
- **Fallback.** `try_load() is None`, an unsupported dtype, shape or device,
  and any launcher exception must all end at the stock implementation.
- **The diff.** `q38spec/kernels/` is part of `spec.engine_paths`; every
  source you add is part of the patch the specialisation produces. Keep it
  small enough to review.