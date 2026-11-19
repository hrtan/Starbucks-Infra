// panel-f16.h
//
// Register-blocked SVE2 panel for the f16 x f16(packed) -> f32 weight matmul, i.e. the
// ggml_vec_dot_f16 that ggml_compute_forward_mul_mat_one_chunk retires one output at a
// time. Each tile is 2 weight rows x 2 tokens; a cell keeps 8 fp32 accumulator
// vectors, which are exactly ggml_vec_dot_f16's SVE accumulators: 4 sub-step groups
// (k % 32/E) x {even lanes, odd lanes}. The k order inside a group, the funneling of the
// ragged tail into group 0, the (g0+g1)+(g2+g3) combine per half and the final
// svaddv(lo) + svaddv(hi) all follow vec.cpp, so every element written here is
// bit-identical to the element the reference dot would have written -- same products
// (f16 x f16 -> f32, so each product is exact), same summation tree.
//
// 4 cells x 8 vectors = 32 accumulator registers, which is the whole SVE register file,
// so 2 x 2 is the widest tile that runs in one pass; coarser group maps (fewer
// accumulators per cell) trade bit-exactness for ~8-10% more rate, and the bar here is a
// bit-identical output. What is not negotiable is which chains get *added*, not which
// ones get *lived*, so the wide tile can go wider than one pass's register budget by
// walking k as many times as it has groups and keeping one group live per walk, with the
// four partials folded from stack slots in the reference's ((g0+g1)+(g2+g3)) order: that
// is ggml_mul_mat_f16_panel_2x4_1g, the shape that ships for 4-column quads. Its
// ancestor, ggml_mul_mat_f16_panel_2x4, is the same tile in two walks with two groups live
// and only the folded pair spilled; it stays reachable through SPEC_PANEL_1G=0 because the
// two are bit-identical and it is the A/B arm. ggml_mul_mat_f16_panel picks between them,
// the 2 x 2 and the 1-column tile per column range.

#pragma once

#include "ggml-impl.h"

#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE2)

#include <arm_sve.h>
#include <stdlib.h>
#include <string.h>

// Below this many tokens in the column range the panel tile stops paying for
// itself. The tile's win is that one sweep of a weight-row block serves 2 token
// columns instead of 1: the general path retires one ggml_vec_dot_f16 per output,
// so every extra column re-reads the row block and re-pays the dot's per-output
// accumulator setup and vector-load stream, whereas a tile issues 2 FMAs per
// loaded weight vector for 4 outputs. Since the tiles learned to retire a
// partial column pair (and a partial row) with predicated activation/weight
// loads and masked stores, there is no column count left for which the panel
// does strictly less work per byte than the per-output dot: a 1-column range
// (a batch-1 decode step, the 1-column residue of a merged prefill block)
// runs a dedicated 2 x 1 tile -- the dot's own accumulator chains, but with
// the two weight rows sharing one activation load, and one walk and one
// epilogue fold per row pair instead of an indirect call and fold per row --
// so the floor is 1 and no column of a block ever falls out of the panel.
#define GGML_PANEL_F16_MIN_NC 1

// Below this many tokens in the column range the 2 x 4 tile is not issued and the range
// goes to the 2 x 2 tile alone. The wide tile's extra width is what halves the weight
// re-reads, so 4 is the first column count it can be asked about; a range of 3 is still
// worth one predicated quad (one sweep) over two pair sweeps, and the entry point gives
// it one, so this is the threshold for the *plain* quads only.
#define GGML_PANEL_F16_MIN_NC4 4

// Per-tile stack buffer of the 2 x 4 tile: one slot per live folded vector -- 8 cells
// x {even lanes, odd lanes} = 16 -- each a full SVE vector wide, but no wider than the
// MAX_W below, which the entry point tests before calling. The buffer exists so that the
// thing which leaves the register file between the two passes is the folded pair and not
// the pass-2 accumulators; see ggml_mul_mat_f16_panel_2x4.
// 16 x 16 floats = 1 KB, on a machine whose svcntw() is 4 (16 x 16 B = 256 B used).
#define GGML_PANEL_F16_SPILL_W    16
#define GGML_PANEL_F16_SPILL_MAX_W 16

// The 2 x 4 tile wants the whole register file to itself: it is a two-pass kernel whose
// register demand is already at the limit, and inlined into
// ggml_compute_forward_mul_mat_one_chunk it competes with that function's own live state
// (graph pointers, loop bounds, the vec_dot fallback), which is where the allocator's
// spill choices went wrong. One call per 16 x 16 column/row chunk, so the call is free
// against the tiles it runs inside.
#if defined(__GNUC__)
#define GGML_PANEL_NOINLINE __attribute__((noinline))
#else
#define GGML_PANEL_NOINLINE
#endif

// Kill switch for the wide tile's walk shape, read once per process (an int store of the
// same value from two threads is benign here, and this engine runs one thread by
// contract). 1 = ggml_mul_mat_f16_panel_2x4_1g, four walks with one group live; 0 = the
// two-pass ggml_mul_mat_f16_panel_2x4 it replaced. The two are bit-identical to each
// other by construction, so this only picks a schedule -- it exists to let one build A/B
// the two shapes on the same machine instead of building the ancestor again.
static int ggml_panel_f16_1g = -1;

static inline int ggml_panel_f16_1g_get(void) {
    if (ggml_panel_f16_1g < 0) {
        const char * env = getenv("SPEC_PANEL_1G");
        ggml_panel_f16_1g = (env && strcmp(env, "0") == 0) ? 0 : 1;
    }
    return ggml_panel_f16_1g;
}

// W: 2 row-major weight rows of n elements, stride sw.
// A: 2 token rows of n elements, stride sa.  D: row stride 1, column stride sd.
// Writes rows [0, nr) x columns [0, nc) in full. A leftover row and a leftover
// column -- an odd nr or nc -- are retired by the same tile: the second weight
// row's and the second token row's loads take an all-false predicate (an SVE
// load whose predicate is entirely false is zeroed without touching memory), so
// their products are exact zeros that land only in accumulator chains nothing
// stores, and the stores for the missing row/column are skipped. Every element
// the tile writes is bit-identical to what ggml_vec_dot_f16 would have written
// for it, whether it came from a full or a predicated tile.
static inline void ggml_mul_mat_f16_panel_2x2(
        const ggml_fp16_t * GGML_RESTRICT W, int64_t sw,
        const ggml_fp16_t * GGML_RESTRICT A, int64_t sa,
        float * GGML_RESTRICT D, int64_t sd,
        int64_t nr, int64_t nc, int n) {

    const int E = svcnth();
    const int STEP = 8 * E;
    const int np = n - (n % STEP);

    const svbool_t p16 = svptrue_b16();
    const svbool_t p32 = svptrue_b32();

    for (int64_t j0 = 0; j0 < nc; j0 += 2) {
        const bool c1 = j0 + 1 < nc;
        svbool_t pA1;
        if (c1) { pA1 = p16; } else { pA1 = svpfalse_b(); }

        const ggml_fp16_t * A0 = A + j0 * sa;
        const ggml_fp16_t * A1 = A0 + sa;

        for (int64_t i0 = 0; i0 < nr; i0 += 2) {
            const bool r1 = i0 + 1 < nr;
            svbool_t pW1;
            if (r1) { pW1 = p16; } else { pW1 = svpfalse_b(); }

            const ggml_fp16_t * W0 = W + i0 * sw;
            const ggml_fp16_t * W1 = W0 + sw;

            svfloat32_t a00_0 = svdup_n_f32(0.0f);
            svfloat32_t a00_1 = svdup_n_f32(0.0f);
            svfloat32_t a00_2 = svdup_n_f32(0.0f);
            svfloat32_t a00_3 = svdup_n_f32(0.0f);
            svfloat32_t a00_4 = svdup_n_f32(0.0f);
            svfloat32_t a00_5 = svdup_n_f32(0.0f);
            svfloat32_t a00_6 = svdup_n_f32(0.0f);
            svfloat32_t a00_7 = svdup_n_f32(0.0f);
            svfloat32_t a01_0 = svdup_n_f32(0.0f);
            svfloat32_t a01_1 = svdup_n_f32(0.0f);
            svfloat32_t a01_2 = svdup_n_f32(0.0f);
            svfloat32_t a01_3 = svdup_n_f32(0.0f);
            svfloat32_t a01_4 = svdup_n_f32(0.0f);
            svfloat32_t a01_5 = svdup_n_f32(0.0f);
            svfloat32_t a01_6 = svdup_n_f32(0.0f);
            svfloat32_t a01_7 = svdup_n_f32(0.0f);
            svfloat32_t a10_0 = svdup_n_f32(0.0f);
            svfloat32_t a10_1 = svdup_n_f32(0.0f);
            svfloat32_t a10_2 = svdup_n_f32(0.0f);
            svfloat32_t a10_3 = svdup_n_f32(0.0f);
            svfloat32_t a10_4 = svdup_n_f32(0.0f);
            svfloat32_t a10_5 = svdup_n_f32(0.0f);
            svfloat32_t a10_6 = svdup_n_f32(0.0f);
            svfloat32_t a10_7 = svdup_n_f32(0.0f);
            svfloat32_t a11_0 = svdup_n_f32(0.0f);
            svfloat32_t a11_1 = svdup_n_f32(0.0f);
            svfloat32_t a11_2 = svdup_n_f32(0.0f);
            svfloat32_t a11_3 = svdup_n_f32(0.0f);
            svfloat32_t a11_4 = svdup_n_f32(0.0f);
            svfloat32_t a11_5 = svdup_n_f32(0.0f);
            svfloat32_t a11_6 = svdup_n_f32(0.0f);
            svfloat32_t a11_7 = svdup_n_f32(0.0f);

            for (int k = 0; k < np; k += STEP) {

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 0 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 0 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 0 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 0 * E);
                a00_0 = svmlalb_f32(a00_0, x0, y0);
                a00_1 = svmlalt_f32(a00_1, x0, y0);
                a01_0 = svmlalb_f32(a01_0, x0, y1);
                a01_1 = svmlalt_f32(a01_1, x0, y1);
                a10_0 = svmlalb_f32(a10_0, x1, y0);
                a10_1 = svmlalt_f32(a10_1, x1, y0);
                a11_0 = svmlalb_f32(a11_0, x1, y1);
                a11_1 = svmlalt_f32(a11_1, x1, y1);
                }

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 1 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 1 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 1 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 1 * E);
                a00_2 = svmlalb_f32(a00_2, x0, y0);
                a00_3 = svmlalt_f32(a00_3, x0, y0);
                a01_2 = svmlalb_f32(a01_2, x0, y1);
                a01_3 = svmlalt_f32(a01_3, x0, y1);
                a10_2 = svmlalb_f32(a10_2, x1, y0);
                a10_3 = svmlalt_f32(a10_3, x1, y0);
                a11_2 = svmlalb_f32(a11_2, x1, y1);
                a11_3 = svmlalt_f32(a11_3, x1, y1);
                }

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 2 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 2 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 2 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 2 * E);
                a00_4 = svmlalb_f32(a00_4, x0, y0);
                a00_5 = svmlalt_f32(a00_5, x0, y0);
                a01_4 = svmlalb_f32(a01_4, x0, y1);
                a01_5 = svmlalt_f32(a01_5, x0, y1);
                a10_4 = svmlalb_f32(a10_4, x1, y0);
                a10_5 = svmlalt_f32(a10_5, x1, y0);
                a11_4 = svmlalb_f32(a11_4, x1, y1);
                a11_5 = svmlalt_f32(a11_5, x1, y1);
                }

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 3 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 3 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 3 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 3 * E);
                a00_6 = svmlalb_f32(a00_6, x0, y0);
                a00_7 = svmlalt_f32(a00_7, x0, y0);
                a01_6 = svmlalb_f32(a01_6, x0, y1);
                a01_7 = svmlalt_f32(a01_7, x0, y1);
                a10_6 = svmlalb_f32(a10_6, x1, y0);
                a10_7 = svmlalt_f32(a10_7, x1, y0);
                a11_6 = svmlalb_f32(a11_6, x1, y1);
                a11_7 = svmlalt_f32(a11_7, x1, y1);
                }

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 4 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 4 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 4 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 4 * E);
                a00_0 = svmlalb_f32(a00_0, x0, y0);
                a00_1 = svmlalt_f32(a00_1, x0, y0);
                a01_0 = svmlalb_f32(a01_0, x0, y1);
                a01_1 = svmlalt_f32(a01_1, x0, y1);
                a10_0 = svmlalb_f32(a10_0, x1, y0);
                a10_1 = svmlalt_f32(a10_1, x1, y0);
                a11_0 = svmlalb_f32(a11_0, x1, y1);
                a11_1 = svmlalt_f32(a11_1, x1, y1);
                }

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 5 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 5 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 5 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 5 * E);
                a00_2 = svmlalb_f32(a00_2, x0, y0);
                a00_3 = svmlalt_f32(a00_3, x0, y0);
                a01_2 = svmlalb_f32(a01_2, x0, y1);
                a01_3 = svmlalt_f32(a01_3, x0, y1);
                a10_2 = svmlalb_f32(a10_2, x1, y0);
                a10_3 = svmlalt_f32(a10_3, x1, y0);
                a11_2 = svmlalb_f32(a11_2, x1, y1);
                a11_3 = svmlalt_f32(a11_3, x1, y1);
                }

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 6 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 6 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 6 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 6 * E);
                a00_4 = svmlalb_f32(a00_4, x0, y0);
                a00_5 = svmlalt_f32(a00_5, x0, y0);
                a01_4 = svmlalb_f32(a01_4, x0, y1);
                a01_5 = svmlalt_f32(a01_5, x0, y1);
                a10_4 = svmlalb_f32(a10_4, x1, y0);
                a10_5 = svmlalt_f32(a10_5, x1, y0);
                a11_4 = svmlalb_f32(a11_4, x1, y1);
                a11_5 = svmlalt_f32(a11_5, x1, y1);
                }

                {
                const svfloat16_t x0 = svld1_f16(p16, W0 + k + 7 * E);
                const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 7 * E);
                const svfloat16_t y0 = svld1_f16(p16, A0 + k + 7 * E);
                const svfloat16_t y1 = svld1_f16(pA1, A1 + k + 7 * E);
                a00_6 = svmlalb_f32(a00_6, x0, y0);
                a00_7 = svmlalt_f32(a00_7, x0, y0);
                a01_6 = svmlalb_f32(a01_6, x0, y1);
                a01_7 = svmlalt_f32(a01_7, x0, y1);
                a10_6 = svmlalb_f32(a10_6, x1, y0);
                a10_7 = svmlalt_f32(a10_7, x1, y0);
                a11_6 = svmlalb_f32(a11_6, x1, y1);
                a11_7 = svmlalt_f32(a11_7, x1, y1);
                }
            }

            // the ragged tail, exactly like the reference: whole vectors and the masked
            // remainder both land in group 0, in increasing k
            for (int k = np; k < n; k += E) {
                const svbool_t pg = svwhilelt_b16(k, n);
                svbool_t pW1t; if (r1) { pW1t = pg; } else { pW1t = svpfalse_b(); }
                svbool_t pA1t; if (c1) { pA1t = pg; } else { pA1t = svpfalse_b(); }
                const svfloat16_t x0 = svld1_f16(pg, W0 + k);
                const svfloat16_t x1 = svld1_f16(pW1t, W1 + k);
                const svfloat16_t y0 = svld1_f16(pg, A0 + k);
                const svfloat16_t y1 = svld1_f16(pA1t, A1 + k);
                a00_0 = svmlalb_f32(a00_0, x0, y0);
                a00_1 = svmlalt_f32(a00_1, x0, y0);
                a01_0 = svmlalb_f32(a01_0, x0, y1);
                a01_1 = svmlalt_f32(a01_1, x0, y1);
                a10_0 = svmlalb_f32(a10_0, x1, y0);
                a10_1 = svmlalt_f32(a10_1, x1, y0);
                a11_0 = svmlalb_f32(a11_0, x1, y1);
                a11_1 = svmlalt_f32(a11_1, x1, y1);
            }

            D[i0 + 0 + (j0 + 0) * sd] = (float) (svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a00_0, a00_2), svadd_f32_m(p32, a00_4, a00_6))) + svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a00_1, a00_3), svadd_f32_m(p32, a00_5, a00_7))));
            if (c1) {
                D[i0 + 0 + (j0 + 1) * sd] = (float) (svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a01_0, a01_2), svadd_f32_m(p32, a01_4, a01_6))) + svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a01_1, a01_3), svadd_f32_m(p32, a01_5, a01_7))));
            }
            if (r1) {
                D[i0 + 1 + (j0 + 0) * sd] = (float) (svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a10_0, a10_2), svadd_f32_m(p32, a10_4, a10_6))) + svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a10_1, a10_3), svadd_f32_m(p32, a10_5, a10_7))));
                if (c1) {
                    D[i0 + 1 + (j0 + 1) * sd] = (float) (svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a11_0, a11_2), svadd_f32_m(p32, a11_4, a11_6))) + svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a11_1, a11_3), svadd_f32_m(p32, a11_5, a11_7))));
                }
            }
        }
    }
}

// 2 weight rows x 1 token column -- the tile for a column range of one: the stray tail
// block of a ragged prefill (an 18-token prompt's last 2, an 17-token's last 1) and every
// batch-1 decode step. Structurally the 2x2 with the second column's chains deleted, not
// predicated: the predicated form would issue 8 widening FMAs per slice where the dot
// issues 2 per row, this one issues 4 for both rows plus the shared activation load --
// the same products as two ggml_vec_dot_f16 calls, in the tile's register-blocked walk,
// with one epilogue fold per row pair instead of one indirect call and fold per row. The
// kept chains are exactly the 2x2's column-0 cells (a00_*, a10_*), so the tree is the
// reference tree, term for term; an odd leftover row is predicated the way the 2x2 does.
static inline void ggml_mul_mat_f16_panel_1col(
        const ggml_fp16_t * GGML_RESTRICT W, int64_t sw,
        const ggml_fp16_t * GGML_RESTRICT A, int64_t sa,
        float * GGML_RESTRICT D, int64_t sd,
        int64_t nr, int n) {

    const int E = svcnth();
    const int STEP = 8 * E;
    const int np = n - (n % STEP);

    const svbool_t p16 = svptrue_b16();
    const svbool_t p32 = svptrue_b32();

    for (int64_t i0 = 0; i0 < nr; i0 += 2) {
        const bool r1 = i0 + 1 < nr;
        svbool_t pW1;
        if (r1) { pW1 = p16; } else { pW1 = svpfalse_b(); }

        const ggml_fp16_t * W0 = W + i0 * sw;
        const ggml_fp16_t * W1 = W0 + sw;
        const ggml_fp16_t * A0 = A;

        svfloat32_t a00_0 = svdup_n_f32(0.0f);
        svfloat32_t a00_1 = svdup_n_f32(0.0f);
        svfloat32_t a00_2 = svdup_n_f32(0.0f);
        svfloat32_t a00_3 = svdup_n_f32(0.0f);
        svfloat32_t a00_4 = svdup_n_f32(0.0f);
        svfloat32_t a00_5 = svdup_n_f32(0.0f);
        svfloat32_t a00_6 = svdup_n_f32(0.0f);
        svfloat32_t a00_7 = svdup_n_f32(0.0f);
        svfloat32_t a10_0 = svdup_n_f32(0.0f);
        svfloat32_t a10_1 = svdup_n_f32(0.0f);
        svfloat32_t a10_2 = svdup_n_f32(0.0f);
        svfloat32_t a10_3 = svdup_n_f32(0.0f);
        svfloat32_t a10_4 = svdup_n_f32(0.0f);
        svfloat32_t a10_5 = svdup_n_f32(0.0f);
        svfloat32_t a10_6 = svdup_n_f32(0.0f);
        svfloat32_t a10_7 = svdup_n_f32(0.0f);

        for (int k = 0; k < np; k += STEP) {
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 0 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 0 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 0 * E);
            a00_0 = svmlalb_f32(a00_0, x0, y0);
            a00_1 = svmlalt_f32(a00_1, x0, y0);
            a10_0 = svmlalb_f32(a10_0, x1, y0);
            a10_1 = svmlalt_f32(a10_1, x1, y0);
            }
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 1 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 1 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 1 * E);
            a00_2 = svmlalb_f32(a00_2, x0, y0);
            a00_3 = svmlalt_f32(a00_3, x0, y0);
            a10_2 = svmlalb_f32(a10_2, x1, y0);
            a10_3 = svmlalt_f32(a10_3, x1, y0);
            }
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 2 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 2 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 2 * E);
            a00_4 = svmlalb_f32(a00_4, x0, y0);
            a00_5 = svmlalt_f32(a00_5, x0, y0);
            a10_4 = svmlalb_f32(a10_4, x1, y0);
            a10_5 = svmlalt_f32(a10_5, x1, y0);
            }
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 3 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 3 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 3 * E);
            a00_6 = svmlalb_f32(a00_6, x0, y0);
            a00_7 = svmlalt_f32(a00_7, x0, y0);
            a10_6 = svmlalb_f32(a10_6, x1, y0);
            a10_7 = svmlalt_f32(a10_7, x1, y0);
            }
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 4 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 4 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 4 * E);
            a00_0 = svmlalb_f32(a00_0, x0, y0);
            a00_1 = svmlalt_f32(a00_1, x0, y0);
            a10_0 = svmlalb_f32(a10_0, x1, y0);
            a10_1 = svmlalt_f32(a10_1, x1, y0);
            }
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 5 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 5 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 5 * E);
            a00_2 = svmlalb_f32(a00_2, x0, y0);
            a00_3 = svmlalt_f32(a00_3, x0, y0);
            a10_2 = svmlalb_f32(a10_2, x1, y0);
            a10_3 = svmlalt_f32(a10_3, x1, y0);
            }
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 6 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 6 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 6 * E);
            a00_4 = svmlalb_f32(a00_4, x0, y0);
            a00_5 = svmlalt_f32(a00_5, x0, y0);
            a10_4 = svmlalb_f32(a10_4, x1, y0);
            a10_5 = svmlalt_f32(a10_5, x1, y0);
            }
            {
            const svfloat16_t x0 = svld1_f16(p16, W0 + k + 7 * E);
            const svfloat16_t x1 = svld1_f16(pW1, W1 + k + 7 * E);
            const svfloat16_t y0 = svld1_f16(p16, A0 + k + 7 * E);
            a00_6 = svmlalb_f32(a00_6, x0, y0);
            a00_7 = svmlalt_f32(a00_7, x0, y0);
            a10_6 = svmlalb_f32(a10_6, x1, y0);
            a10_7 = svmlalt_f32(a10_7, x1, y0);
            }
        }

        // the ragged tail, group 0, in increasing k -- the reference's map
        for (int k = np; k < n; k += E) {
            const svbool_t pg = svwhilelt_b16(k, n);
            svbool_t pW1t; if (r1) { pW1t = pg; } else { pW1t = svpfalse_b(); }
            const svfloat16_t x0 = svld1_f16(pg, W0 + k);
            const svfloat16_t x1 = svld1_f16(pW1t, W1 + k);
            const svfloat16_t y0 = svld1_f16(pg, A0 + k);
            a00_0 = svmlalb_f32(a00_0, x0, y0);
            a00_1 = svmlalt_f32(a00_1, x0, y0);
            a10_0 = svmlalb_f32(a10_0, x1, y0);
            a10_1 = svmlalt_f32(a10_1, x1, y0);
        }

        D[i0 + 0] = (float) (svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a00_0, a00_2), svadd_f32_m(p32, a00_4, a00_6))) + svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a00_1, a00_3), svadd_f32_m(p32, a00_5, a00_7))));
        if (r1) {
            D[i0 + 1] = (float) (svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a10_0, a10_2), svadd_f32_m(p32, a10_4, a10_6))) + svaddv_f32(p32, svadd_f32_m(p32, svadd_f32_m(p32, a10_1, a10_3), svadd_f32_m(p32, a10_5, a10_7))));
        }
    }
}

// One sub-block of the 2 x 4 tile: the two weight rows and the four token rows of one
// E-element slice of k, retired as 16 widening FMAs into the 16 accumulators of the
// group this slice belongs to. Cell naming follows the 2x2 kernel: a<row><col>.
// pW1/pA1/pA2/pA3 are the per-tile validity predicates of the second weight row and of
// token columns 1..3: true on a full tile, all-false on the predicated one that retires
// a leftover row or leftover columns. A false-predicated load is zeroed without touching
// memory, so the padded operand contributes exact zero products to chains nothing stores
// and the stored cells' trees are untouched.
#define GGML_PANEL_2X4_BLOCK(C00L, C00H, C01L, C01H, C02L, C02H, C03L, C03H,           \
                             C10L, C10H, C11L, C11H, C12L, C12H, C13L, C13H, ko)       \
    {                                                                                  \
        const svfloat16_t x0 = svld1_f16(p16, W0 + (ko));                              \
        const svfloat16_t x1 = svld1_f16(pW1, W1 + (ko));                              \
        const svfloat16_t y0 = svld1_f16(p16, A0 + (ko));                              \
        const svfloat16_t y1 = svld1_f16(pA1, A1 + (ko));                              \
        const svfloat16_t y2 = svld1_f16(pA2, A2 + (ko));                              \
        const svfloat16_t y3 = svld1_f16(pA3, A3 + (ko));                              \
        C00L = svmlalb_f32(C00L, x0, y0);  C00H = svmlalt_f32(C00H, x0, y0);          \
        C01L = svmlalb_f32(C01L, x0, y1);  C01H = svmlalt_f32(C01H, x0, y1);          \
        C02L = svmlalb_f32(C02L, x0, y2);  C02H = svmlalt_f32(C02H, x0, y2);          \
        C03L = svmlalb_f32(C03L, x0, y3);  C03H = svmlalt_f32(C03H, x0, y3);          \
        C10L = svmlalb_f32(C10L, x1, y0);  C10H = svmlalt_f32(C10H, x1, y0);          \
        C11L = svmlalb_f32(C11L, x1, y1);  C11H = svmlalt_f32(C11H, x1, y1);          \
        C12L = svmlalb_f32(C12L, x1, y2);  C12H = svmlalt_f32(C12H, x1, y2);          \
        C13L = svmlalb_f32(C13L, x1, y3);  C13H = svmlalt_f32(C13H, x1, y3);          \
    }

// The same tile, ragged: one masked E-element slice of the tail, folded into group 0
// exactly where ggml_vec_dot_f16 puts every element past the last whole STEP.
#define GGML_PANEL_2X4_TAIL(C00L, C00H, C01L, C01H, C02L, C02H, C03L, C03H,            \
                            C10L, C10H, C11L, C11H, C12L, C12H, C13L, C13H, ko, klen)  \
    {                                                                                  \
        const svbool_t pg = svwhilelt_b16(ko, klen);                                   \
        svbool_t pW1t; if (r1) { pW1t = pg; } else { pW1t = svpfalse_b(); }              \
        svbool_t pA1t; if (v1) { pA1t = pg; } else { pA1t = svpfalse_b(); }              \
        svbool_t pA2t; if (v2) { pA2t = pg; } else { pA2t = svpfalse_b(); }              \
        svbool_t pA3t; if (v3) { pA3t = pg; } else { pA3t = svpfalse_b(); }              \
        const svfloat16_t x0 = svld1_f16(pg, W0 + (ko));                               \
        const svfloat16_t x1 = svld1_f16(pW1t, W1 + (ko));                             \
        const svfloat16_t y0 = svld1_f16(pg, A0 + (ko));                               \
        const svfloat16_t y1 = svld1_f16(pA1t, A1 + (ko));                             \
        const svfloat16_t y2 = svld1_f16(pA2t, A2 + (ko));                             \
        const svfloat16_t y3 = svld1_f16(pA3t, A3 + (ko));                             \
        C00L = svmlalb_f32(C00L, x0, y0);  C00H = svmlalt_f32(C00H, x0, y0);          \
        C01L = svmlalb_f32(C01L, x0, y1);  C01H = svmlalt_f32(C01H, x0, y1);          \
        C02L = svmlalb_f32(C02L, x0, y2);  C02H = svmlalt_f32(C02H, x0, y2);          \
        C03L = svmlalb_f32(C03L, x0, y3);  C03H = svmlalt_f32(C03H, x0, y3);          \
        C10L = svmlalb_f32(C10L, x1, y0);  C10H = svmlalt_f32(C10H, x1, y0);          \
        C11L = svmlalb_f32(C11L, x1, y1);  C11H = svmlalt_f32(C11H, x1, y1);          \
        C12L = svmlalb_f32(C12L, x1, y2);  C12H = svmlalt_f32(C12H, x1, y2);          \
        C13L = svmlalb_f32(C13L, x1, y3);  C13H = svmlalt_f32(C13H, x1, y3);          \
    }

// 2 weight rows x 4 tokens, issued as two passes over k.
//
// The 2x2 tile is the widest tile that fits one pass: 4 cells x 8 accumulator vectors is
// the entire SVE register file, and the four-group map is not negotiable -- ggml_vec_dot_f16's
// groups are four separate chains and folding them earlier changes the tree. But the groups
// do not all have to be *live* at once. The epilogue combines them pairwise, ((g0+g1)+(g2+g3))
// per half, so a tile can walk k twice: pass 1 keeps only the group-0 and group-1 chains of
// all eight cells (16 vectors) and folds them into one vector per cell half; those 16 folded
// vectors stay live across pass 2, so they are what spills -- a per-tile stack buffer, which
// is where a single-pass 2x4 would have had to put them too. Pass 2 walks k again with the
// group-2 and group-3 chains, and the epilogue adds the folded pair to (g2+g3).
//
// The tree is the single-pass one, term for term: inside a group the sub-blocks still arrive
// in increasing k (pass 1 takes sub-blocks {0,1,4,5} of every STEP, pass 2 takes {2,3,6,7},
// which is ggml_vec_dot_f16's own g <- {s, s+4} map), the ragged tail folds into group 0 in
// pass 1 where the reference puts it (pass 2 has no tail at all), and the fold is the same
// svadd the epilogue would have done anyway.
//
// What it buys: a sub-block carries 2 weight + 4 activation loads for 16 widening FMAs
// instead of 4 loads for 8 -- a quarter of the load stream is gone for the same FMA work --
// and one sweep of a weight-row block now serves 4 token columns instead of 2.
//
// Writes rows [0, nr) x columns [0, nc) in full: a tile whose second row or whose 1..3
// later columns are past the range takes the matching all-false load predicates and skips
// the matching stores, so the leftover of a non-multiple-of-4 column count (the third
// quad of an 11-column block, say) is retired here rather than falling out into the
// per-output dot. nc is the number of valid columns; the entry point calls this with a
// whole number of quads for the fast sweep and once more with nc in {3} to mop up.
//
// The spill is done by hand, into sp, rather than left to the register allocator: named as
// C locals the 16 folded vectors are live across pass 2's k loop, and measured in the
// engine's own build of this file the allocator chose to keep part of *them* in registers
// and spill the pass-2 accumulators instead -- 47 vector reloads per inner-loop iteration,
// which is the load stream this tile exists to shrink. The buffer puts the folded pair
// where it belongs and leaves pass 2 the 16 accumulator registers plus 6 operands it needs.
// 16 slots x VL/4 floats, sized for the widest SVE vector this can be asked about, which
// the entry point tests before calling (GGML_PANEL_F16_SPILL_MAX_W).
static GGML_PANEL_NOINLINE void ggml_mul_mat_f16_panel_2x4(
        const ggml_fp16_t * GGML_RESTRICT W, int64_t sw,
        const ggml_fp16_t * GGML_RESTRICT A, int64_t sa,
        float * GGML_RESTRICT D, int64_t sd,
        int64_t nr, int64_t nc, int n) {

    const int E = svcnth();
    const int STEP = 8 * E;
    const int np = n - (n % STEP);
    const int NW = svcntw();

    const svbool_t p16 = svptrue_b16();
    const svbool_t p32 = svptrue_b32();

    __attribute__((aligned(64))) float sp[GGML_PANEL_F16_SPILL_W * GGML_PANEL_F16_SPILL_MAX_W];

    for (int64_t j0 = 0; j0 < nc; j0 += 4) {
        const bool v1 = j0 + 1 < nc, v2 = j0 + 2 < nc, v3 = j0 + 3 < nc;
        svbool_t pA1, pA2, pA3;
        if (v1) { pA1 = p16; } else { pA1 = svpfalse_b(); }
        if (v2) { pA2 = p16; } else { pA2 = svpfalse_b(); }
        if (v3) { pA3 = p16; } else { pA3 = svpfalse_b(); }

        const ggml_fp16_t * A0 = A + j0 * sa;
        const ggml_fp16_t * A1 = A0 + sa;
        const ggml_fp16_t * A2 = A1 + sa;
        const ggml_fp16_t * A3 = A2 + sa;

        for (int64_t i0 = 0; i0 < nr; i0 += 2) {
            const bool r1 = i0 + 1 < nr;
            svbool_t pW1;
            if (r1) { pW1 = p16; } else { pW1 = svpfalse_b(); }

            const ggml_fp16_t * W0 = W + i0 * sw;
            const ggml_fp16_t * W1 = W0 + sw;

            // ---- pass 1: groups 0 and 1 of all eight cells ----
            svfloat32_t a00_0 = svdup_n_f32(0.0f), a00_1 = svdup_n_f32(0.0f);
            svfloat32_t a01_0 = svdup_n_f32(0.0f), a01_1 = svdup_n_f32(0.0f);
            svfloat32_t a02_0 = svdup_n_f32(0.0f), a02_1 = svdup_n_f32(0.0f);
            svfloat32_t a03_0 = svdup_n_f32(0.0f), a03_1 = svdup_n_f32(0.0f);
            svfloat32_t a10_0 = svdup_n_f32(0.0f), a10_1 = svdup_n_f32(0.0f);
            svfloat32_t a11_0 = svdup_n_f32(0.0f), a11_1 = svdup_n_f32(0.0f);
            svfloat32_t a12_0 = svdup_n_f32(0.0f), a12_1 = svdup_n_f32(0.0f);
            svfloat32_t a13_0 = svdup_n_f32(0.0f), a13_1 = svdup_n_f32(0.0f);
            svfloat32_t a00_2 = svdup_n_f32(0.0f), a00_3 = svdup_n_f32(0.0f);
            svfloat32_t a01_2 = svdup_n_f32(0.0f), a01_3 = svdup_n_f32(0.0f);
            svfloat32_t a02_2 = svdup_n_f32(0.0f), a02_3 = svdup_n_f32(0.0f);
            svfloat32_t a03_2 = svdup_n_f32(0.0f), a03_3 = svdup_n_f32(0.0f);
            svfloat32_t a10_2 = svdup_n_f32(0.0f), a10_3 = svdup_n_f32(0.0f);
            svfloat32_t a11_2 = svdup_n_f32(0.0f), a11_3 = svdup_n_f32(0.0f);
            svfloat32_t a12_2 = svdup_n_f32(0.0f), a12_3 = svdup_n_f32(0.0f);
            svfloat32_t a13_2 = svdup_n_f32(0.0f), a13_3 = svdup_n_f32(0.0f);

            for (int k = 0; k < np; k += STEP) {
                GGML_PANEL_2X4_BLOCK(a00_0, a00_1, a01_0, a01_1, a02_0, a02_1, a03_0, a03_1,
                                     a10_0, a10_1, a11_0, a11_1, a12_0, a12_1, a13_0, a13_1, k + 0 * E)
                GGML_PANEL_2X4_BLOCK(a00_2, a00_3, a01_2, a01_3, a02_2, a02_3, a03_2, a03_3,
                                     a10_2, a10_3, a11_2, a11_3, a12_2, a12_3, a13_2, a13_3, k + 1 * E)
                GGML_PANEL_2X4_BLOCK(a00_0, a00_1, a01_0, a01_1, a02_0, a02_1, a03_0, a03_1,
                                     a10_0, a10_1, a11_0, a11_1, a12_0, a12_1, a13_0, a13_1, k + 4 * E)
                GGML_PANEL_2X4_BLOCK(a00_2, a00_3, a01_2, a01_3, a02_2, a02_3, a03_2, a03_3,
                                     a10_2, a10_3, a11_2, a11_3, a12_2, a12_3, a13_2, a13_3, k + 5 * E)
            }

            for (int k = np; k < n; k += E) {
                GGML_PANEL_2X4_TAIL(a00_0, a00_1, a01_0, a01_1, a02_0, a02_1, a03_0, a03_1,
                                    a10_0, a10_1, a11_0, a11_1, a12_0, a12_1, a13_0, a13_1, k, n)
            }

            // fold (g0+g1) per cell half and put the result on the stack: these 16 vectors
            // are live across pass 2's whole k loop, so they, not the accumulators, are
            // what should leave the register file. Slot 2*c is cell c's even-lane half,
            // slot 2*c+1 its odd-lane half, cell order (row-major) a00 a01 a02 a03 a10 ..
#define GGML_PANEL_2X4_SPILL(SLOT, L0, L1, H0, H1)                                       \
            do {                                                                         \
                svst1_f32(p32, sp + (SLOT + 0) * NW, svadd_f32_m(p32, L0, L1));           \
                svst1_f32(p32, sp + (SLOT + 1) * NW, svadd_f32_m(p32, H0, H1));           \
            } while (0)

            GGML_PANEL_2X4_SPILL( 0, a00_0, a00_2, a00_1, a00_3);
            GGML_PANEL_2X4_SPILL( 2, a01_0, a01_2, a01_1, a01_3);
            GGML_PANEL_2X4_SPILL( 4, a02_0, a02_2, a02_1, a02_3);
            GGML_PANEL_2X4_SPILL( 6, a03_0, a03_2, a03_1, a03_3);
            GGML_PANEL_2X4_SPILL( 8, a10_0, a10_2, a10_1, a10_3);
            GGML_PANEL_2X4_SPILL(10, a11_0, a11_2, a11_1, a11_3);
            GGML_PANEL_2X4_SPILL(12, a12_0, a12_2, a12_1, a12_3);
            GGML_PANEL_2X4_SPILL(14, a13_0, a13_2, a13_1, a13_3);
#undef GGML_PANEL_2X4_SPILL

            // ---- pass 2: groups 2 and 3, which have no tail ----
            svfloat32_t a00_4 = svdup_n_f32(0.0f), a00_5 = svdup_n_f32(0.0f);
            svfloat32_t a01_4 = svdup_n_f32(0.0f), a01_5 = svdup_n_f32(0.0f);
            svfloat32_t a02_4 = svdup_n_f32(0.0f), a02_5 = svdup_n_f32(0.0f);
            svfloat32_t a03_4 = svdup_n_f32(0.0f), a03_5 = svdup_n_f32(0.0f);
            svfloat32_t a10_4 = svdup_n_f32(0.0f), a10_5 = svdup_n_f32(0.0f);
            svfloat32_t a11_4 = svdup_n_f32(0.0f), a11_5 = svdup_n_f32(0.0f);
            svfloat32_t a12_4 = svdup_n_f32(0.0f), a12_5 = svdup_n_f32(0.0f);
            svfloat32_t a13_4 = svdup_n_f32(0.0f), a13_5 = svdup_n_f32(0.0f);
            svfloat32_t a00_6 = svdup_n_f32(0.0f), a00_7 = svdup_n_f32(0.0f);
            svfloat32_t a01_6 = svdup_n_f32(0.0f), a01_7 = svdup_n_f32(0.0f);
            svfloat32_t a02_6 = svdup_n_f32(0.0f), a02_7 = svdup_n_f32(0.0f);
            svfloat32_t a03_6 = svdup_n_f32(0.0f), a03_7 = svdup_n_f32(0.0f);
            svfloat32_t a10_6 = svdup_n_f32(0.0f), a10_7 = svdup_n_f32(0.0f);
            svfloat32_t a11_6 = svdup_n_f32(0.0f), a11_7 = svdup_n_f32(0.0f);
            svfloat32_t a12_6 = svdup_n_f32(0.0f), a12_7 = svdup_n_f32(0.0f);
            svfloat32_t a13_6 = svdup_n_f32(0.0f), a13_7 = svdup_n_f32(0.0f);

            for (int k = 0; k < np; k += STEP) {
                GGML_PANEL_2X4_BLOCK(a00_4, a00_5, a01_4, a01_5, a02_4, a02_5, a03_4, a03_5,
                                     a10_4, a10_5, a11_4, a11_5, a12_4, a12_5, a13_4, a13_5, k + 2 * E)
                GGML_PANEL_2X4_BLOCK(a00_6, a00_7, a01_6, a01_7, a02_6, a02_7, a03_6, a03_7,
                                     a10_6, a10_7, a11_6, a11_7, a12_6, a12_7, a13_6, a13_7, k + 3 * E)
                GGML_PANEL_2X4_BLOCK(a00_4, a00_5, a01_4, a01_5, a02_4, a02_5, a03_4, a03_5,
                                     a10_4, a10_5, a11_4, a11_5, a12_4, a12_5, a13_4, a13_5, k + 6 * E)
                GGML_PANEL_2X4_BLOCK(a00_6, a00_7, a01_6, a01_7, a02_6, a02_7, a03_6, a03_7,
                                     a10_6, a10_7, a11_6, a11_7, a12_6, a12_7, a13_6, a13_7, k + 7 * E)
            }

            // ((g0+g1) + (g2+g3)) per half, then the same two svaddv -- the 2x2 epilogue,
            // with the folded pair read back out of sp
#define GGML_PANEL_2X4_STORE(SLOT, G2L, G2H, G3L, G3H, cell)                             \
            D[cell] = (float) (                                                           \
                svaddv_f32(p32, svadd_f32_m(p32, svld1_f32(p32, sp + (SLOT + 0) * NW),     \
                                            svadd_f32_m(p32, G2L, G3L))) +                \
                svaddv_f32(p32, svadd_f32_m(p32, svld1_f32(p32, sp + (SLOT + 1) * NW),     \
                                            svadd_f32_m(p32, G2H, G3H))));

            GGML_PANEL_2X4_STORE( 0, a00_4, a00_5, a00_6, a00_7, i0 + 0 + (j0 + 0) * sd)
            if (v1) { GGML_PANEL_2X4_STORE( 2, a01_4, a01_5, a01_6, a01_7, i0 + 0 + (j0 + 1) * sd) }
            if (v2) { GGML_PANEL_2X4_STORE( 4, a02_4, a02_5, a02_6, a02_7, i0 + 0 + (j0 + 2) * sd) }
            if (v3) { GGML_PANEL_2X4_STORE( 6, a03_4, a03_5, a03_6, a03_7, i0 + 0 + (j0 + 3) * sd) }
            if (r1) {
                GGML_PANEL_2X4_STORE( 8, a10_4, a10_5, a10_6, a10_7, i0 + 1 + (j0 + 0) * sd)
                if (v1) { GGML_PANEL_2X4_STORE(10, a11_4, a11_5, a11_6, a11_7, i0 + 1 + (j0 + 1) * sd) }
                if (v2) { GGML_PANEL_2X4_STORE(12, a12_4, a12_5, a12_6, a12_7, i0 + 1 + (j0 + 2) * sd) }
                if (v3) { GGML_PANEL_2X4_STORE(14, a13_4, a13_5, a13_6, a13_7, i0 + 1 + (j0 + 3) * sd) }
            }
#undef GGML_PANEL_2X4_STORE
        }
    }
}

// 2 weight rows x 4 tokens, issued as four walks over k with ONE accumulator group live
// in each.
//
// Same products, same tree, same tile as ggml_mul_mat_f16_panel_2x4 above -- the only
// thing that moves is which chains are *live*. The two-pass form walks k twice with two
// groups up at a time, so its body carries 32 accumulator vectors plus the 6 operands a
// sub-block loads: the whole SVE register file and a spill the allocator chooses. A walk
// of a single group needs 16 + 6 and has slack, which is where the ~8-10% rate lives.
// What the wider split costs is the fold: both partners of a pair are never in registers
// at the same time, so the pairs are folded through stack slots instead:
//
//   walk 0 (groups' chains = sum1's) stores its 16 partials into slot 4c+0 (even lanes)
//   and 4c+1 (odd) of each cell c, in row-major cell order a00 a01 a02 a03 a10 a11 a12
//   a13 -- the two-pass tile's SPILL order;
//   walk 1 (sum2) reads those two back and writes svadd(g0, g1) into 4c+2 / 4c+3, which
//   is the folded pair the two-pass tile spills;
//   walk 2 (sum3) reuses 4c+0/4c+1, which nothing needs any more, for its own partials;
//   walk 3 (sum4) ends the tile: per cell half, svadd(4c+2, svadd(4c+0, g3)) -- that is
//   ((g0+g1) + (g2+g3)), the three svadd_f32_m of vec.cpp's epilogue (sum1 += sum2,
//   sum3 += sum4, sum1 += sum3) over the same three operands, then the same
//   svaddv(even) + svaddv(odd).
//
// A store or a load of a value never changes that value, and slot (group, cell, half)
// holds precisely the chain that group would have ended its walk with, so every element
// written here is bit-identical to what the two-pass tile writes -- and to the dot. Only
// the schedule differs.
//
// The sub-block map is vec.cpp's own: group g (0..3 for sum1..sum4) takes sub-blocks
// {g, g+4} of every STEP, in increasing k; the ragged tail rides in walk 0, where
// ggml_vec_dot_f16 folds every element past the last whole STEP, and walks 1..3 have no
// tail at all. Together the four walks visit each of the 8 sub-blocks of every STEP
// exactly once, as the two-pass form does -- the same FMAs, split four ways instead of
// two, at the price of re-reading each tile's 2 x n weight block from L1 twice more (it
// is 3.5 KB at n=896, 19.5 KB at n=4864: L1-resident either way) and of 32 stores + 32
// loads of stack against the two-pass tile's 16 + 16.
//
// Writes rows [0, nr) x columns [0, nc) in full, predicated like the two-pass tile: the
// leftover row and the leftover columns load exact zeros into chains nothing stores.
// The entry point calls it with a whole number of quads and once more with nc == 3.
#define GGML_PANEL_F16_SPILL_1G_SLOTS 32   // 8 cells x {even raw, odd raw, even g0+g1, odd g0+g1}

static GGML_PANEL_NOINLINE void ggml_mul_mat_f16_panel_2x4_1g(
        const ggml_fp16_t * GGML_RESTRICT W, int64_t sw,
        const ggml_fp16_t * GGML_RESTRICT A, int64_t sa,
        float * GGML_RESTRICT D, int64_t sd,
        int64_t nr, int64_t nc, int n) {

    const int E = svcnth();
    const int STEP = 8 * E;
    const int np = n - (n % STEP);
    const int NW = svcntw();

    const svbool_t p16 = svptrue_b16();
    const svbool_t p32 = svptrue_b32();

    __attribute__((aligned(64))) float sp[GGML_PANEL_F16_SPILL_1G_SLOTS * GGML_PANEL_F16_SPILL_MAX_W];

    for (int64_t j0 = 0; j0 < nc; j0 += 4) {
        const bool v1 = j0 + 1 < nc, v2 = j0 + 2 < nc, v3 = j0 + 3 < nc;
        svbool_t pA1, pA2, pA3;
        if (v1) { pA1 = p16; } else { pA1 = svpfalse_b(); }
        if (v2) { pA2 = p16; } else { pA2 = svpfalse_b(); }
        if (v3) { pA3 = p16; } else { pA3 = svpfalse_b(); }

        const ggml_fp16_t * A0 = A + j0 * sa;
        const ggml_fp16_t * A1 = A0 + sa;
        const ggml_fp16_t * A2 = A1 + sa;
        const ggml_fp16_t * A3 = A2 + sa;

        for (int64_t i0 = 0; i0 < nr; i0 += 2) {
            const bool r1 = i0 + 1 < nr;
            svbool_t pW1;
            if (r1) { pW1 = p16; } else { pW1 = svpfalse_b(); }

            const ggml_fp16_t * W0 = W + i0 * sw;
            const ggml_fp16_t * W1 = W0 + sw;

            // the 16 chains of whichever group is in flight: {even, odd} per cell, cells
            // in row-major order. Zeroed at the head of each walk, live only inside it.
            svfloat32_t c00L, c00H, c01L, c01H, c02L, c02H, c03L, c03H;
            svfloat32_t c10L, c10H, c11L, c11H, c12L, c12H, c13L, c13H;

#define GGML_PANEL_1G_ZERO                                                                 \
            do {                                                                           \
                c00L = svdup_n_f32(0.0f); c00H = svdup_n_f32(0.0f);                        \
                c01L = svdup_n_f32(0.0f); c01H = svdup_n_f32(0.0f);                        \
                c02L = svdup_n_f32(0.0f); c02H = svdup_n_f32(0.0f);                        \
                c03L = svdup_n_f32(0.0f); c03H = svdup_n_f32(0.0f);                        \
                c10L = svdup_n_f32(0.0f); c10H = svdup_n_f32(0.0f);                        \
                c11L = svdup_n_f32(0.0f); c11H = svdup_n_f32(0.0f);                        \
                c12L = svdup_n_f32(0.0f); c12H = svdup_n_f32(0.0f);                        \
                c13L = svdup_n_f32(0.0f); c13H = svdup_n_f32(0.0f);                        \
            } while (0)

            // one walk: sub-blocks s0 and s1 of every STEP into the 16 chains, plus the
            // ragged tail when this is group 0's walk. GGML_PANEL_2X4_{BLOCK,TAIL} are the
            // two-pass tile's own sub-blocks -- same 6 loads, same 16 widening FMAs.
#define GGML_PANEL_1G_WALK(s0, s1, TAIL)                                                   \
            do {                                                                           \
                GGML_PANEL_1G_ZERO;                                                        \
                for (int k = 0; k < np; k += STEP) {                                       \
                    GGML_PANEL_2X4_BLOCK(c00L, c00H, c01L, c01H, c02L, c02H, c03L, c03H,    \
                                         c10L, c10H, c11L, c11H, c12L, c12H, c13L, c13H,    \
                                         k + (s0) * E)                                     \
                    GGML_PANEL_2X4_BLOCK(c00L, c00H, c01L, c01H, c02L, c02H, c03L, c03H,    \
                                         c10L, c10H, c11L, c11H, c12L, c12H, c13L, c13H,    \
                                         k + (s1) * E)                                     \
                }                                                                          \
                if (TAIL) {                                                                \
                    for (int k = np; k < n; k += E) {                                      \
                        GGML_PANEL_2X4_TAIL(c00L, c00H, c01L, c01H, c02L, c02H, c03L, c03H, \
                                            c10L, c10H, c11L, c11H, c12L, c12H, c13L, c13H, \
                                            k, n)                                          \
                    }                                                                      \
                }                                                                          \
            } while (0)

            // park the walk's 16 partials in the cell's raw slots (4c+0 even, 4c+1 odd)
#define GGML_PANEL_1G_PARK                                                                 \
            do {                                                                           \
                svst1_f32(p32, sp + ( 0 + 0) * NW, c00L); svst1_f32(p32, sp + ( 0 + 1) * NW, c00H); \
                svst1_f32(p32, sp + ( 4 + 0) * NW, c01L); svst1_f32(p32, sp + ( 4 + 1) * NW, c01H); \
                svst1_f32(p32, sp + ( 8 + 0) * NW, c02L); svst1_f32(p32, sp + ( 8 + 1) * NW, c02H); \
                svst1_f32(p32, sp + (12 + 0) * NW, c03L); svst1_f32(p32, sp + (12 + 1) * NW, c03H); \
                svst1_f32(p32, sp + (16 + 0) * NW, c10L); svst1_f32(p32, sp + (16 + 1) * NW, c10H); \
                svst1_f32(p32, sp + (20 + 0) * NW, c11L); svst1_f32(p32, sp + (20 + 1) * NW, c11H); \
                svst1_f32(p32, sp + (24 + 0) * NW, c12L); svst1_f32(p32, sp + (24 + 1) * NW, c12H); \
                svst1_f32(p32, sp + (28 + 0) * NW, c13L); svst1_f32(p32, sp + (28 + 1) * NW, c13H); \
            } while (0)

            // the walk just retired is group 1's: fold it into the parked group 0 and park
            // the pair in the cell's folded slots (4c+2 even, 4c+3 odd)
#define GGML_PANEL_1G_FOLD                                                                 \
            do {                                                                           \
                svst1_f32(p32, sp + ( 0 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + ( 0 + 0) * NW), c00L)); \
                svst1_f32(p32, sp + ( 0 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + ( 0 + 1) * NW), c00H)); \
                svst1_f32(p32, sp + ( 4 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + ( 4 + 0) * NW), c01L)); \
                svst1_f32(p32, sp + ( 4 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + ( 4 + 1) * NW), c01H)); \
                svst1_f32(p32, sp + ( 8 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + ( 8 + 0) * NW), c02L)); \
                svst1_f32(p32, sp + ( 8 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + ( 8 + 1) * NW), c02H)); \
                svst1_f32(p32, sp + (12 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (12 + 0) * NW), c03L)); \
                svst1_f32(p32, sp + (12 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (12 + 1) * NW), c03H)); \
                svst1_f32(p32, sp + (16 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (16 + 0) * NW), c10L)); \
                svst1_f32(p32, sp + (16 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (16 + 1) * NW), c10H)); \
                svst1_f32(p32, sp + (20 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (20 + 0) * NW), c11L)); \
                svst1_f32(p32, sp + (20 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (20 + 1) * NW), c11H)); \
                svst1_f32(p32, sp + (24 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (24 + 0) * NW), c12L)); \
                svst1_f32(p32, sp + (24 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (24 + 1) * NW), c12H)); \
                svst1_f32(p32, sp + (28 + 2) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (28 + 0) * NW), c13L)); \
                svst1_f32(p32, sp + (28 + 3) * NW, svadd_f32_m(p32, svld1_f32(p32, sp + (28 + 1) * NW), c13H)); \
            } while (0)

            // group 3's chains are the tile's last words: ((g0+g1) + (g2+g3)) per half out
            // of sp, then svaddv(even) + svaddv(odd) -- the two-pass tile's STORE epilogue
            // with the folded pair read from the slot the walk above wrote. CSLOT is the
            // cell's slot base (4c).
#define GGML_PANEL_1G_STORE(CSLOT, L, H, cell)                                             \
            do {                                                                           \
                const svfloat32_t lo = svadd_f32_m(p32, svld1_f32(p32, sp + (CSLOT + 2) * NW), \
                                                   svadd_f32_m(p32, svld1_f32(p32, sp + (CSLOT + 0) * NW), (L))); \
                const svfloat32_t hi = svadd_f32_m(p32, svld1_f32(p32, sp + (CSLOT + 3) * NW), \
                                                   svadd_f32_m(p32, svld1_f32(p32, sp + (CSLOT + 1) * NW), (H))); \
                D[cell] = (float) (svaddv_f32(p32, lo) + svaddv_f32(p32, hi));              \
            } while (0)

            GGML_PANEL_1G_WALK(0, 4, 1); GGML_PANEL_1G_PARK;   // group 0 (sum1) + tail
            GGML_PANEL_1G_WALK(1, 5, 0); GGML_PANEL_1G_FOLD;   // group 1 (sum2) -> (g0+g1)
            GGML_PANEL_1G_WALK(2, 6, 0); GGML_PANEL_1G_PARK;   // group 2 (sum3), raw slots
            GGML_PANEL_1G_WALK(3, 7, 0);                       // group 3 (sum4), folded below

            GGML_PANEL_1G_STORE( 0, c00L, c00H, i0 + 0 + (j0 + 0) * sd);            if (v1) { GGML_PANEL_1G_STORE( 4, c01L, c01H, i0 + 0 + (j0 + 1) * sd); }
            if (v2) { GGML_PANEL_1G_STORE( 8, c02L, c02H, i0 + 0 + (j0 + 2) * sd); }
            if (v3) { GGML_PANEL_1G_STORE(12, c03L, c03H, i0 + 0 + (j0 + 3) * sd); }
            if (r1) {
                GGML_PANEL_1G_STORE(16, c10L, c10H, i0 + 1 + (j0 + 0) * sd);                if (v1) { GGML_PANEL_1G_STORE(20, c11L, c11H, i0 + 1 + (j0 + 1) * sd); }
                if (v2) { GGML_PANEL_1G_STORE(24, c12L, c12H, i0 + 1 + (j0 + 2) * sd); }
                if (v3) { GGML_PANEL_1G_STORE(28, c13L, c13H, i0 + 1 + (j0 + 3) * sd); }
            }
#undef GGML_PANEL_1G_STORE
#undef GGML_PANEL_1G_FOLD
#undef GGML_PANEL_1G_PARK
#undef GGML_PANEL_1G_WALK
#undef GGML_PANEL_1G_ZERO
        }
    }
}

// The panel entry point used by ggml_compute_forward_mul_mat_one_chunk. It now covers
// the whole block: a lone column (a batch-1 decode step, the last column of a ragged
// prefill) goes to the 1col tile; 4-column quads while they last, then the leftover of
// the column count retired inside a tile -- a 3-column leftover as one predicated quad
// (one weight sweep, not the pair-plus-dot two), a 2-column leftover as the 2x2 -- and
// the kernels walk rows [0, nr) too, so an odd row is a predicated half-tile rather
// than a dot. Writes rows [0, nr) x columns [0, nc); the caller has nothing left to
// retire. Any nc >= 1 is in-domain, which is what lets the caller widen its column
// blocks and ride a stray residue on the sweep of the block it trails.
static inline void ggml_mul_mat_f16_panel(
        const ggml_fp16_t * GGML_RESTRICT W, int64_t sw,
        const ggml_fp16_t * GGML_RESTRICT A, int64_t sa,
        float * GGML_RESTRICT D, int64_t sd,
        int64_t nr, int64_t nc, int n) {

    // the wide tile's per-tile spill buffer is sized for vectors up to MAX_W floats wide
    // (the 1-group walk's buffer is 4x as many slots of the same width, and the entry
    // point tests the width once, here)
    const bool quad_ok = svcntw() <= GGML_PANEL_F16_SPILL_MAX_W;
    const int  wide = ggml_panel_f16_1g_get();
    int64_t  ncq = 0;

    if (nc == 1) {
        ggml_mul_mat_f16_panel_1col(W, sw, A, sa, D, sd, nr, n);
        return;
    }

    if (nc >= GGML_PANEL_F16_MIN_NC4 && quad_ok) {
        ncq = nc & ~3LL;
        if (wide) {
            ggml_mul_mat_f16_panel_2x4_1g(W, sw, A, sa, D, sd, nr, ncq, n);
        } else {
            ggml_mul_mat_f16_panel_2x4(W, sw, A, sa, D, sd, nr, ncq, n);
        }
    }

    const int64_t r = nc - ncq;
    if (r > 0) {
        const ggml_fp16_t * Ar = A + ncq * sa;
        float * GGML_RESTRICT Dr = D + ncq * sd;

        if (r == 1) {
            ggml_mul_mat_f16_panel_1col(W, sw, Ar, sa, Dr, sd, nr, n);
        } else if (r == 3 && quad_ok) {
            if (wide) {
                ggml_mul_mat_f16_panel_2x4_1g(W, sw, Ar, sa, Dr, sd, nr, 3, n);
            } else {
                ggml_mul_mat_f16_panel_2x4(W, sw, Ar, sa, Dr, sd, nr, 3, n);
            }
        } else {
            ggml_mul_mat_f16_panel_2x2(W, sw, Ar, sa, Dr, sd, nr, r, n);
        }
    }
}

#endif // __ARM_FEATURE_SVE && __ARM_FEATURE_SVE2
