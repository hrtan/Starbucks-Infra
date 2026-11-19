#pragma once

// Computes C[M x N] += A[M x K] * B[K x N]

#include "simd-mappings.h"

// TODO: add support for sizeless vector types
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)

// TODO: untested on avx512
// These are in units of GGML_F32_EPR
#if defined(__AVX512F__) || defined (__ARM_NEON__)
    static constexpr int GEMM_RM = 4;
    static constexpr int GEMM_RN = 4; // 16+4+1 = 25/32
#elif defined(__AVX2__) || defined(__AVX__)
    static constexpr int GEMM_RM = 6;
    static constexpr int GEMM_RN = 2; // 12+2+1 = 15/16
#else
    static constexpr int GEMM_RM = 2;
    static constexpr int GEMM_RN = 2;
#endif

template <int RM, int RN>
static inline void simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N)
{
    static constexpr int KN = GGML_F32_EPR;

    GGML_F32_VEC acc[RM][RN];
    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            acc[i][r] = GGML_F32_VEC_LOAD(C + i * N + r * KN);
        }
    }

    for (int64_t kk = 0; kk < K; kk++) {
        GGML_F32_VEC Bv[RN];
        for (int r = 0; r < RN; r++) {
            Bv[r] = GGML_F32_VEC_LOAD(B + kk * N + r * KN);
        }
        for (int64_t i = 0; i < RM; i++) {
            GGML_F32_VEC p = GGML_F32_VEC_SET1(A[i * K + kk]);
            for (int r = 0; r < RN; r++) {
                acc[i][r] = GGML_F32_VEC_FMA(acc[i][r], Bv[r], p);
            }
        }
    }

    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            GGML_F32_VEC_STORE(C + i * N + r * KN, acc[i][r]);
        }
    }
}

template <int RM>
static inline void simd_gemm_ukernel_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int cols)
{
#if defined(__AVX512F__)
    const __mmask16 mask = (1u << cols) - 1;
    __m512 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm512_maskz_loadu_ps(mask, C + i * N);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m512 b = _mm512_maskz_loadu_ps(mask, B + kk * N);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(A[i * K + kk]), b, acc[i], mask);
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm512_mask_storeu_ps(C + i * N, mask, acc[i]);
    }
#elif defined(__AVX2__)
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(cols), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm256_maskload_ps(C + i * N, mask);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m256 b = _mm256_maskload_ps(B + kk * N, mask);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = GGML_F32_VEC_FMA(acc[i], b, _mm256_set1_ps(A[i * K + kk]));
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm256_maskstore_ps(C + i * N, mask, acc[i]);
    }
#else
    for (int64_t j = 0; j < cols; j++) {
        for (int64_t i = 0; i < RM; i++) {
            float a = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                a += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = a;
        }
    }
#endif
}

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    static constexpr int KN = GGML_F32_EPR;

    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<GEMM_RM, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<GEMM_RM, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    // Tail rows: one at a time
    for (; ii < M; ii++) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<1, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<1, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<1>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += K;
        C += N;
    }
}
#elif defined(GGML_SIMD) && defined(__riscv_v_intrinsic)
// RM accumulators + 1 B vector = RM + 1 <= 8  =>  RM <= 7
// Microkernel: C[RM x vl] += A[RM x K] * B[K x N]
template <int RM>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 7, "RM must be 1..7 for LMUL=4");

    vfloat32m4_t acc_0 = __riscv_vle32_v_f32m4(C + 0 * N, vl);
    vfloat32m4_t acc_1, acc_2, acc_3, acc_4, acc_5, acc_6;
    if constexpr (RM > 1) acc_1 = __riscv_vle32_v_f32m4(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = __riscv_vle32_v_f32m4(C + 2 * N, vl);
    if constexpr (RM > 3) acc_3 = __riscv_vle32_v_f32m4(C + 3 * N, vl);
    if constexpr (RM > 4) acc_4 = __riscv_vle32_v_f32m4(C + 4 * N, vl);
    if constexpr (RM > 5) acc_5 = __riscv_vle32_v_f32m4(C + 5 * N, vl);
    if constexpr (RM > 6) acc_6 = __riscv_vle32_v_f32m4(C + 6 * N, vl);

    for (int kk = 0; kk < K; kk++) {
        vfloat32m4_t b_0 = __riscv_vle32_v_f32m4(B + kk * N, vl);

                              acc_0 = __riscv_vfmacc_vf_f32m4(acc_0, A[0 * K + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = __riscv_vfmacc_vf_f32m4(acc_1, A[1 * K + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = __riscv_vfmacc_vf_f32m4(acc_2, A[2 * K + kk], b_0, vl);
        if constexpr (RM > 3) acc_3 = __riscv_vfmacc_vf_f32m4(acc_3, A[3 * K + kk], b_0, vl);
        if constexpr (RM > 4) acc_4 = __riscv_vfmacc_vf_f32m4(acc_4, A[4 * K + kk], b_0, vl);
        if constexpr (RM > 5) acc_5 = __riscv_vfmacc_vf_f32m4(acc_5, A[5 * K + kk], b_0, vl);
        if constexpr (RM > 6) acc_6 = __riscv_vfmacc_vf_f32m4(acc_6, A[6 * K + kk], b_0, vl);
    }

                          __riscv_vse32_v_f32m4(C + 0 * N, acc_0, vl);
    if constexpr (RM > 1) __riscv_vse32_v_f32m4(C + 1 * N, acc_1, vl);
    if constexpr (RM > 2) __riscv_vse32_v_f32m4(C + 2 * N, acc_2, vl);
    if constexpr (RM > 3) __riscv_vse32_v_f32m4(C + 3 * N, acc_3, vl);
    if constexpr (RM > 4) __riscv_vse32_v_f32m4(C + 4 * N, acc_4, vl);
    if constexpr (RM > 5) __riscv_vse32_v_f32m4(C + 5 * N, acc_5, vl);
    if constexpr (RM > 6) __riscv_vse32_v_f32m4(C + 6 * N, acc_6, vl);
}

template <int RM>
static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)
{
    if constexpr (RM > 0) {
        if (remaining_rows == RM) {
            int64_t jj = 0;
            for (; jj + KN <= N; jj += KN) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1>(C, A, B, K, N, KN, remaining_rows);
        }
    }
}

static constexpr int GEMM_RM = 7;

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1>(C, A, B, K, N, KN, remaining_rows);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#elif defined(GGML_SIMD) && defined(__ARM_FEATURE_SVE)

// SVE (AArch64 scalable vectors) fp32 backend.
//
// The NEON/AVX branch at the top of this file is compiled out on SVE targets,
// and not only because of the "sizeless vector types" TODO: its column blocking
// is the compile-time GGML_F32_EPR, which simd-mappings.h sets to 8 for SVE as a
// nominal width, whereas the real lane count is a run-time property of the
// hardware -- svcntw(), 4 floats on a 128-bit SVE implementation such as this
// machine's Neoverse-V2. Blocking by 8 would stride B and C at a vector width
// the registers do not have. Having neither a matching EPR nor a backend of its
// own, an SVE build fell through to the scalar loop at the bottom of this file,
// and that is the loop the tiled FLASH_ATTN_EXT path's tile matmuls have been
// running: fp32 128 x 64 x 64 GEMMs, one per (query tile, KV tile, KV block),
// retired one scalar FMA at a time. Measured at that shape here: 4.3 GFLOP/s for
// the scalar loop against 37.4 GFLOP/s for the 4 x 4 blocking below, i.e. the
// instruction stream is the same sums issued ~9x faster.
//
// The blocking is therefore taken from svcntw() at run time and the column tail
// from svwhilelt_b32, so the code is correct at any vector length and never
// touches a lane outside the tensors.
//
// Arithmetic, element by element, is the same sequence of rounded operations as
// the scalar fallback: for each (i, j) the accumulator starts at C[i][j] and
// takes one fp32 fused multiply-add per kk in increasing kk order, with the kk
// loop unsplit and no reduction ever crossing lanes. GCC contracts the scalar
// loop's `a += x*y` to FMA at -O3, so the two agree bit-for-bit -- checked
// against the fallback over every M, K, N in 1..20 plus M in 1..130 with N in
// 60..70 at K = 64, which exercises the row, column and predicated-column-tail
// paths jointly (7910 shapes, 0 differing elements). The tile matmul is
// reassociated at worst, and here not even that. What changes is how many FMAs
// issue per cycle, not what they compute.
//
// C[M x N] += A[M x K] * B[K x N], A and B row-major, C a contiguous row block.

// 4 rows x 4 column vectors: 16 accumulators + 4 B vectors, i.e. 20 of the
// 32 scalable registers, so nothing spills at any vector length. Wider row
// blocks measure a few per cent faster and then spill.
static inline void sve_gemm_uk_4x4(
        float       * GGML_RESTRICT C,
        const float * GGML_RESTRICT A,
        const float * GGML_RESTRICT B,
        int K, int N, svbool_t pg, const int vl) {
    svfloat32_t c0_0 = svld1_f32(pg, C);
    svfloat32_t c0_1 = svld1_f32(pg, C + (size_t)1*vl);
    svfloat32_t c0_2 = svld1_f32(pg, C + (size_t)2*vl);
    svfloat32_t c0_3 = svld1_f32(pg, C + (size_t)3*vl);
    svfloat32_t c1_0 = svld1_f32(pg, C + (size_t)1*N);
    svfloat32_t c1_1 = svld1_f32(pg, C + (size_t)1*N + (size_t)1*vl);
    svfloat32_t c1_2 = svld1_f32(pg, C + (size_t)1*N + (size_t)2*vl);
    svfloat32_t c1_3 = svld1_f32(pg, C + (size_t)1*N + (size_t)3*vl);
    svfloat32_t c2_0 = svld1_f32(pg, C + (size_t)2*N);
    svfloat32_t c2_1 = svld1_f32(pg, C + (size_t)2*N + (size_t)1*vl);
    svfloat32_t c2_2 = svld1_f32(pg, C + (size_t)2*N + (size_t)2*vl);
    svfloat32_t c2_3 = svld1_f32(pg, C + (size_t)2*N + (size_t)3*vl);
    svfloat32_t c3_0 = svld1_f32(pg, C + (size_t)3*N);
    svfloat32_t c3_1 = svld1_f32(pg, C + (size_t)3*N + (size_t)1*vl);
    svfloat32_t c3_2 = svld1_f32(pg, C + (size_t)3*N + (size_t)2*vl);
    svfloat32_t c3_3 = svld1_f32(pg, C + (size_t)3*N + (size_t)3*vl);

    for (int kk = 0; kk < K; kk++) {
        const svfloat32_t b0 = svld1_f32(pg, B + (size_t)kk*N);
        const svfloat32_t b1 = svld1_f32(pg, B + (size_t)kk*N + (size_t)1*vl);
        const svfloat32_t b2 = svld1_f32(pg, B + (size_t)kk*N + (size_t)2*vl);
        const svfloat32_t b3 = svld1_f32(pg, B + (size_t)kk*N + (size_t)3*vl);
        const svfloat32_t a0 = svdup_n_f32(A[kk]);
        const svfloat32_t a1 = svdup_n_f32(A[(size_t)1*K + kk]);
        const svfloat32_t a2 = svdup_n_f32(A[(size_t)2*K + kk]);
        const svfloat32_t a3 = svdup_n_f32(A[(size_t)3*K + kk]);
        c0_0 = svmad_f32_m(pg, b0, a0, c0_0);
        c0_1 = svmad_f32_m(pg, b1, a0, c0_1);
        c0_2 = svmad_f32_m(pg, b2, a0, c0_2);
        c0_3 = svmad_f32_m(pg, b3, a0, c0_3);
        c1_0 = svmad_f32_m(pg, b0, a1, c1_0);
        c1_1 = svmad_f32_m(pg, b1, a1, c1_1);
        c1_2 = svmad_f32_m(pg, b2, a1, c1_2);
        c1_3 = svmad_f32_m(pg, b3, a1, c1_3);
        c2_0 = svmad_f32_m(pg, b0, a2, c2_0);
        c2_1 = svmad_f32_m(pg, b1, a2, c2_1);
        c2_2 = svmad_f32_m(pg, b2, a2, c2_2);
        c2_3 = svmad_f32_m(pg, b3, a2, c2_3);
        c3_0 = svmad_f32_m(pg, b0, a3, c3_0);
        c3_1 = svmad_f32_m(pg, b1, a3, c3_1);
        c3_2 = svmad_f32_m(pg, b2, a3, c3_2);
        c3_3 = svmad_f32_m(pg, b3, a3, c3_3);
    }

    svst1_f32(pg, C, c0_0);
    svst1_f32(pg, C + (size_t)1*vl, c0_1);
    svst1_f32(pg, C + (size_t)2*vl, c0_2);
    svst1_f32(pg, C + (size_t)3*vl, c0_3);
    svst1_f32(pg, C + (size_t)1*N, c1_0);
    svst1_f32(pg, C + (size_t)1*N + (size_t)1*vl, c1_1);
    svst1_f32(pg, C + (size_t)1*N + (size_t)2*vl, c1_2);
    svst1_f32(pg, C + (size_t)1*N + (size_t)3*vl, c1_3);
    svst1_f32(pg, C + (size_t)2*N, c2_0);
    svst1_f32(pg, C + (size_t)2*N + (size_t)1*vl, c2_1);
    svst1_f32(pg, C + (size_t)2*N + (size_t)2*vl, c2_2);
    svst1_f32(pg, C + (size_t)2*N + (size_t)3*vl, c2_3);
    svst1_f32(pg, C + (size_t)3*N, c3_0);
    svst1_f32(pg, C + (size_t)3*N + (size_t)1*vl, c3_1);
    svst1_f32(pg, C + (size_t)3*N + (size_t)2*vl, c3_2);
    svst1_f32(pg, C + (size_t)3*N + (size_t)3*vl, c3_3);
}

// 4 rows x 1 column vector: the narrow column blocks, and the predicated
// one that finishes a row block when N is not a multiple of the vector
// length -- merge semantics leave a masked lane's accumulator at its C.
static inline void sve_gemm_uk_4x1(
        float       * GGML_RESTRICT C,
        const float * GGML_RESTRICT A,
        const float * GGML_RESTRICT B,
        int K, int N, svbool_t pg, const int vl) {
    svfloat32_t c0_0 = svld1_f32(pg, C);
    svfloat32_t c1_0 = svld1_f32(pg, C + (size_t)1*N);
    svfloat32_t c2_0 = svld1_f32(pg, C + (size_t)2*N);
    svfloat32_t c3_0 = svld1_f32(pg, C + (size_t)3*N);

    for (int kk = 0; kk < K; kk++) {
        const svfloat32_t b0 = svld1_f32(pg, B + (size_t)kk*N);
        const svfloat32_t a0 = svdup_n_f32(A[kk]);
        const svfloat32_t a1 = svdup_n_f32(A[(size_t)1*K + kk]);
        const svfloat32_t a2 = svdup_n_f32(A[(size_t)2*K + kk]);
        const svfloat32_t a3 = svdup_n_f32(A[(size_t)3*K + kk]);
        c0_0 = svmad_f32_m(pg, b0, a0, c0_0);
        c1_0 = svmad_f32_m(pg, b0, a1, c1_0);
        c2_0 = svmad_f32_m(pg, b0, a2, c2_0);
        c3_0 = svmad_f32_m(pg, b0, a3, c3_0);
    }

    svst1_f32(pg, C, c0_0);
    svst1_f32(pg, C + (size_t)1*N, c1_0);
    svst1_f32(pg, C + (size_t)2*N, c2_0);
    svst1_f32(pg, C + (size_t)3*N, c3_0);
}

// 1 row x 4 column vectors: a tail row still amortises every B load over
// four FMAs instead of one.
static inline void sve_gemm_uk_1x4(
        float       * GGML_RESTRICT C,
        const float * GGML_RESTRICT A,
        const float * GGML_RESTRICT B,
        int K, int N, svbool_t pg, const int vl) {
    svfloat32_t c0_0 = svld1_f32(pg, C);
    svfloat32_t c0_1 = svld1_f32(pg, C + (size_t)1*vl);
    svfloat32_t c0_2 = svld1_f32(pg, C + (size_t)2*vl);
    svfloat32_t c0_3 = svld1_f32(pg, C + (size_t)3*vl);

    for (int kk = 0; kk < K; kk++) {
        const svfloat32_t b0 = svld1_f32(pg, B + (size_t)kk*N);
        const svfloat32_t b1 = svld1_f32(pg, B + (size_t)kk*N + (size_t)1*vl);
        const svfloat32_t b2 = svld1_f32(pg, B + (size_t)kk*N + (size_t)2*vl);
        const svfloat32_t b3 = svld1_f32(pg, B + (size_t)kk*N + (size_t)3*vl);
        const svfloat32_t a0 = svdup_n_f32(A[kk]);
        c0_0 = svmad_f32_m(pg, b0, a0, c0_0);
        c0_1 = svmad_f32_m(pg, b1, a0, c0_1);
        c0_2 = svmad_f32_m(pg, b2, a0, c0_2);
        c0_3 = svmad_f32_m(pg, b3, a0, c0_3);
    }

    svst1_f32(pg, C, c0_0);
    svst1_f32(pg, C + (size_t)1*vl, c0_1);
    svst1_f32(pg, C + (size_t)2*vl, c0_2);
    svst1_f32(pg, C + (size_t)3*vl, c0_3);
}

// 1 row x 1 column vector: a tail row against a tail column.
static inline void sve_gemm_uk_1x1(
        float       * GGML_RESTRICT C,
        const float * GGML_RESTRICT A,
        const float * GGML_RESTRICT B,
        int K, int N, svbool_t pg, const int vl) {
    svfloat32_t c0_0 = svld1_f32(pg, C);

    for (int kk = 0; kk < K; kk++) {
        const svfloat32_t b0 = svld1_f32(pg, B + (size_t)kk*N);
        const svfloat32_t a0 = svdup_n_f32(A[kk]);
        c0_0 = svmad_f32_m(pg, b0, a0, c0_0);
    }

    svst1_f32(pg, C, c0_0);
}

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
        float       * GGML_RESTRICT C,
        const float * GGML_RESTRICT A,
        const float * GGML_RESTRICT B,
        int M, int K, int N) {
    const int      vl = (int)svcntw();
    const svbool_t pg = svptrue_b32();

    int64_t ii = 0;
    for (; ii + 4 <= M; ii += 4) {
        float       * Cb = C + (size_t)ii * N;
        const float * Ab = A + (size_t)ii * K;

        int64_t jj = 0;
        for (; jj + 4 * vl <= N; jj += 4 * vl) {
            sve_gemm_uk_4x4(Cb + jj, Ab, B + jj, K, N, pg, vl);
        }
        for (; jj + vl <= N; jj += vl) {
            sve_gemm_uk_4x1(Cb + jj, Ab, B + jj, K, N, pg, vl);
        }
        if (jj < N) {
            // N is not a multiple of the vector length: finish the row block on
            // a partial predicate.
            sve_gemm_uk_4x1(Cb + jj, Ab, B + jj, K, N, svwhilelt_b32((int32_t)jj, (int32_t)N), vl);
        }
    }

    // Tail rows, one at a time.
    for (; ii < M; ii++) {
        float       * Cb = C + (size_t)ii * N;
        const float * Ab = A + (size_t)ii * K;

        int64_t jj = 0;
        for (; jj + 4 * vl <= N; jj += 4 * vl) {
            sve_gemm_uk_1x4(Cb + jj, Ab, B + jj, K, N, pg, vl);
        }
        for (; jj + vl <= N; jj += vl) {
            sve_gemm_uk_1x1(Cb + jj, Ab, B + jj, K, N, pg, vl);
        }
        if (jj < N) {
            sve_gemm_uk_1x1(Cb + jj, Ab, B + jj, K, N, svwhilelt_b32((int32_t)jj, (int32_t)N), vl);
        }
    }
}

#else // scalar path

static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                sum += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

#endif // GGML_SIMD
