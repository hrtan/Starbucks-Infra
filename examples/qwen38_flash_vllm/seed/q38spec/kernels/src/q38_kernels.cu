// q38_kernels.cu -- the kernel surface's template, and one working kernel.
//
// Compiled by q38spec/kernels/build.py with
//   nvcc -shared -Xcompiler -fPIC -O3 -std=c++17 -arch sm_100
// and loaded through ctypes.  Every entry point is `extern "C"`, takes raw
// pointers (never torch types), a stream, and returns a cudaError_t as int so
// the Python launcher can raise instead of failing silently.
//
// The two rules that matter:
//   * launch on the stream you are given -- never the legacy default stream;
//   * no synchronisation and no allocation, so the same function is safe to
//     call from inside a CUDA graph capture.
//
// Replace or extend this file.  Anything in src/*.cu is compiled into the one
// library the candidate ships, and it is part of the diff like every overlay
// file.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#define Q38_EXPORT extern "C" __attribute__((visibility("default")))

// ---------------------------------------------------------------------------
// Identity and error decoding
// ---------------------------------------------------------------------------

Q38_EXPORT const char* q38_build_tag(void) {
    return "q38-kernels/1";
}

Q38_EXPORT const char* q38_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

// ---------------------------------------------------------------------------
// ABI self-test: writes 42 from the device.  Proves compile + launch + stream.
// ---------------------------------------------------------------------------

__global__ void q38_selftest_kernel(int* out) {
    out[0] = 42;
}

Q38_EXPORT int q38_selftest(void* out, cudaStream_t stream) {
    if (out == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    q38_selftest_kernel<<<1, 1, 0, stream>>>(static_cast<int*>(out));
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Fused residual-add + RMSNorm (vLLM `fused_add_rmsnorm` semantics):
//
//     residual <- residual + x          (stored back in bfloat16)
//     x        <- residual * rsqrt(mean(residual^2) + eps) * weight
//
// Both x and residual are updated in place, one CUDA block per row.  The
// reduction order differs from vLLM's kernel, which is the point: it is a
// different implementation of the same function, and the task's output gate
// -- not the arithmetic -- decides whether it is equivalent.
// ---------------------------------------------------------------------------

template <int BLOCK>
__device__ __forceinline__ float block_sum(float v) {
    // A warp reduce alone is not a block reduce: a shuffle only reaches
    // within one warp, so the total has to be published in shared memory and
    // read back by every warp after a barrier.
    __shared__ float scratch[BLOCK / 32];
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < BLOCK / 32) ? scratch[lane] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
}

template <int BLOCK>
__global__ void q38_add_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    int64_t hidden,
    float eps,
    float inv_hidden)
{
    const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < hidden; i += BLOCK) {
        const float v = __bfloat162float(residual[base + i])
                      + __bfloat162float(x[base + i]);
        residual[base + i] = __float2bfloat16(v);
        ss = fmaf(v, v, ss);
    }
    const float scale = rsqrtf(block_sum<BLOCK>(ss) * inv_hidden + eps);
    for (int64_t i = threadIdx.x; i < hidden; i += BLOCK) {
        const float v = __bfloat162float(residual[base + i]);
        const float g = (weight != nullptr) ? __bfloat162float(weight[i]) : 1.0f;
        x[base + i] = __float2bfloat16(v * scale * g);
    }
}

Q38_EXPORT int q38_add_rmsnorm_bf16(
    void* x,
    void* residual,
    const void* weight,
    int64_t rows,
    int64_t hidden,
    float eps,
    cudaStream_t stream)
{
    if (x == nullptr || residual == nullptr || rows <= 0 || hidden <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int BLOCK = 256;
    q38_add_rmsnorm_bf16_kernel<BLOCK><<<static_cast<unsigned int>(rows), BLOCK, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(weight),
        hidden,
        eps,
        1.0f / static_cast<float>(hidden));
    return static_cast<int>(cudaGetLastError());
}