#pragma once

#include "ggml.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

// Tiled flash-attention tile shapes. The Q tile was raised from 64 to 128 so
// that each cached KV tile (see ggml_fa_tiled_wdata_floats below) is consumed
// by twice as many query rows per pass over the attention scores. The dispatch
// threshold that decides whether a ubatch uses the tiled path at all stays at
// the original 64 (GGML_FA_TILE_MIN_ROWS) so path selection -- and therefore
// which arithmetic a given request sees -- is unchanged from the reference
// build; shorter tiles simply run as one zero-padded 128-row tile.
#define GGML_FA_TILE_Q  128
#define GGML_FA_TILE_KV 64
#define GGML_FA_TILE_MIN_ROWS 64

// Per-thread f32 scratch (in floats, without the inter-thread cache-line pad)
// used by ggml_compute_forward_flash_attn_ext_tiled:
//   Kcache  DK * KV * n_icb   transposed f32 pack of all K tiles of the current
//                             (kv-head, sequence), n_icb = ceil(NEQ1 / KV)
//   Vcache  DV * KV * n_icb   row-major f32 pack of all V tiles
//   Q_q     Q  * DK           current query tile, f32, zero-padded
//   VKQ32   Q  * DV           output accumulator
//   S, M    Q  * 2            online-softmax state
//   KQ      Q  * KV           attention scores, mask32 Q * KV
// The pack is keyed by (kv-head, KV tile, sequence) and shared by every query
// tile of the rk2 heads that broadcast from that kv-head, so the whole K/V span
// is widened from f16 to f32 once per ubatch per kv-head instead of once per
// (Q tile, KV tile). Must stay in sync with the buffer layout in
// ggml_compute_forward_flash_attn_ext_tiled.
static inline size_t ggml_fa_tiled_wdata_floats(int64_t DK, int64_t DV, int64_t NEQ1) {
    const int64_t n_icb = (NEQ1 + GGML_FA_TILE_KV - 1) / GGML_FA_TILE_KV;
    return (size_t) ((DK + DV) * GGML_FA_TILE_KV * n_icb
                     + (int64_t)GGML_FA_TILE_Q * (DK + DV + 2)
                     + 2 * (int64_t)GGML_FA_TILE_Q * GGML_FA_TILE_KV);
}

#ifdef __cplusplus

#include <utility>

// convenience functions/macros for use in template calls
// note: these won't be required after the 'traits' lookup table is used.
static inline ggml_fp16_t f32_to_f16(float x) {
    return GGML_CPU_FP32_TO_FP16(x);
}

static inline float f16_to_f32(ggml_fp16_t x) {
    return GGML_CPU_FP16_TO_FP32(x);
}

static inline ggml_bf16_t f32_to_bf16(float x) {
    return GGML_FP32_TO_BF16(x);
}

static inline float bf16_to_f32(ggml_bf16_t x) {
    return GGML_BF16_TO_FP32(x);
}

static inline float i32_to_f32(int32_t x) {
    return x;
}

static inline int32_t f32_to_i32(float x) {
    return x;
}

static inline float f32_to_f32(float x) {
    return x;
}

// TODO - merge this into the traits table, after using row-based conversions
template <class T>
struct type_conversion_table;

template <>
struct type_conversion_table<ggml_fp16_t> {
    static constexpr float (*to_f32)(ggml_fp16_t) = f16_to_f32;
    static constexpr ggml_fp16_t (*from_f32)(float) = f32_to_f16;
};

template <>
struct type_conversion_table<float> {
    static constexpr float (*to_f32)(float) = f32_to_f32;
    static constexpr float (*from_f32)(float) = f32_to_f32;
};

template <>
struct type_conversion_table<ggml_bf16_t> {
    static constexpr float (*to_f32)(ggml_bf16_t) = bf16_to_f32;
    static constexpr ggml_bf16_t (*from_f32)(float) = f32_to_bf16;
};

template <>
struct type_conversion_table<int32_t> {
    static constexpr float (*to_f32)(int32_t) = i32_to_f32;
    static constexpr int32_t (*from_f32)(float) = f32_to_i32;
};

static std::pair<int64_t, int64_t> get_thread_range(const struct ggml_compute_params * params, const struct ggml_tensor * src0) {
    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nr  = ggml_nrows(src0);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    return {ir0, ir1};
}

struct ggml_fa_tile_config {
    static constexpr size_t Q   = GGML_FA_TILE_Q;
    static constexpr size_t KV  = GGML_FA_TILE_KV;
    static constexpr size_t MIN = GGML_FA_TILE_MIN_ROWS;
};

#endif
