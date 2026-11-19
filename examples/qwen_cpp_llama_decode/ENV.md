# ENV — qwen_cpp_llama_decode

**Same engine environment as [`../qwen_cpp_llama/ENV.md`](../qwen_cpp_llama/ENV.md).**
Read that card for the toolchain (g++ 13.3.0 / cmake 3.28.3), the llama.cpp
source in `seed/cpp/`, and the Qwen2.5-0.5B GGUF (`qwen2.5-0.5b-f16.gguf`).
Nothing additional to install.

The only difference is the **scored metric**: decode-step speedup geomean over
a (context × output-length) grid, instead of end-to-end wall-time ratio.

## Verify

```bash
python3 -m speccomp.driver --task examples/qwen_cpp_llama_decode/task_t1_cpu.yaml \
    --run-dir /tmp/qcld-check --check
```

Verified passing on an idle CPU (`CHECK … status=improved`). The stock
self-check can read >1.00x because `ref` uses a bundled prebuilt `libllama.so`
while `cand` rebuilds from source with the local toolchain — expected.

**Run on an idle CPU.** An earlier `task_decode_50g.yaml` attempt timed out
only because it co-ran with another GPU/CPU bench; the clean rerun passes.
The decode metric is timing-sensitive, so exclusive CPU matters more here than
for the end-to-end variant.

**Hardware note:** the 1.357x and all decode-step times are from the reference
CPU; a different CPU gives different timings/speedups. The ~1.00x stock gate is
relative and transfers. See [`../ENGINE_ENV.md`](../ENGINE_ENV.md) →
"Measurements are hardware-specific".

Task files: `task_t1_cpu.yaml`, `task_t1_cpu_50g.yaml`, `task_decode_50g.yaml`
(same env, different shape grids / metric emphasis).
