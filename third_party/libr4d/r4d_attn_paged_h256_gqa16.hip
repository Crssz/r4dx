// R4D attention dispatch: head_dim 256, 16 queries per KV head, paged block 16, fp8-e4m3 KV, bf16 query -- the full-attention
// layers of the Qwen3.5 MoE family (Ornith-1.5-122B: 32 q heads / 2 KV heads; docs/qwen35moe-plan.md, task M3).
//
// This is the gqa6 family's own kernel code (r4d_attn_prefill_h256_gqa6.hip and r4d_attn_decode_h256_gqa6.hip, included
// below) instantiated at another GQA: HEAD_DIM, GQA and the KV dtype are template arguments of those kernels, so nothing in
// them changes and the Qwen / Gemma / LFM2 instantiations compile to the same code (third_party/check_qwen_attn_isa.cmake).
// A row is (query position, head) = (row / GQA, row % GQA); at GQA 16 a 16-row MMA band is exactly one query position.
//
// Option sets: the gqa6 ones (r4d_attn_paged_h256_gqa6.hip) unchanged. Prefill keeps its 24 warps (the wide K fetch needs
// 24 * 32 threads to cover a 48-key tile in whole passes), i.e. 24 query positions per workgroup (24 warps x 16 rows / 16);
// decode serves q_len <= 4 (q_len * gqa <= 64). There is no exact-wide variant here (its q-block arithmetic assumes the
// 64-row block of gqa 6): the exact-wide request maps to the plain prefill launch, which is the same bits by definition.
//
// Entry points (r4d.h): r4d_attn_{prefill,prefill_splitkv,decode}_h256_gqa16_fp8kv and the two scratch_bytes queries.
#include "r4d.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define CHK() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define G_HEAD_DIM   256
#define G_GQA         16
#define G_BLOCK_SIZE  16
#define G_MAX_DECODE_ROWS 64        // q_len * gqa a single decode workgroup can hold -> q_len <= 4

static int g16_check(const R4DArgs* a) {
    if (a->head_dim != G_HEAD_DIM || a->block_size != G_BLOCK_SIZE) return -1;
    if (a->kv_heads <= 0 || a->q_heads % a->kv_heads != 0 || a->q_heads / a->kv_heads != G_GQA) return -2;
    return 0;
}

// ---- prefill ---------------------------------------------------------------------------------
// FA4 native FP8 E4M3FN prefill: 8 warps x 16 rows / gqa 16 = 8 query positions per workgroup, TILE 32.
// F16 fallback (R4DX_ATTN_FP8=off): 24 warps = 24 query positions per workgroup, TILE 48.
#define G_P_NWARPS_FP8 8
#define G_P_TILE_FP8   32
#define G_P_OPT_FP8    (3955211 | O_FA4_FP8)

#define G_P_NWARPS_F16 24
#define G_P_TILE_F16   48
#define G_P_OPT_F16    3955211

template <int NW, int TL, int OPT, int SPLIT, int FUSED = 0>
static void prefill_launch_g16(const R4DArgs* a, int splits, hipStream_t s, int tslot = 0) {
    constexpr int BQ = (NW * 16) / G_GQA;
    dim3 grid(((a->q_len + BQ - 1) / BQ) * splits, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<NW, TL, G_HEAD_DIM, G_GQA, G_BLOCK_SIZE, 0, OPT, SPLIT, 1, 0, 0, FUSED>),
                       grid, dim3(NW * 32), 0, s, *a, splits, tslot);
}

extern "C" int r4d_attn_prefill_h256_gqa16_fp8kv(const R4DArgs* a, hipStream_t s) {
    if (const int rc = g16_check(a)) return rc;
    if (r4d_use_fa4_fp8_prefill()) {
        prefill_launch_g16<G_P_NWARPS_FP8, G_P_TILE_FP8, G_P_OPT_FP8, 0>(a, 1, s);
    } else {
        prefill_launch_g16<G_P_NWARPS_F16, G_P_TILE_F16, G_P_OPT_F16, 0>(a, 1, s);
    }
    CHK();
    return 0;
}

#define G_P_MAX_SPLITS 64
static int prefill_splits_g16(const R4DArgs* a) {
    return a->splits < 1 ? 1 : (a->splits > G_P_MAX_SPLITS ? G_P_MAX_SPLITS : a->splits);
}

extern "C" int64_t r4d_attn_prefill_splitkv_h256_gqa16_scratch_bytes(const R4DArgs* a) {
    const int splits = prefill_splits_g16(a);
    if (splits <= 1) return 0;
    const int64_t rows = (int64_t)a->num_seqs * a->q_len * a->q_heads;
    return rows * splits * (int64_t)(a->head_dim + 2) * 4;    // f32 O partials + m + l
}

template <int NW, int TL, int OPT>
static int prefill_splitkv_g16_impl(const R4DArgs* a, int splits, hipStream_t s) {
    constexpr int BQ = (NW * 16) / G_GQA;
    const int q_blocks = (a->q_len + BQ - 1) / BQ;
    const int num_tiles = a->num_seqs * a->kv_heads * q_blocks;
    const int tslot = (r4d_use_fused_comb_prefill() &&
                       num_tiles <= kR4dFusedMaxTickets && splits <= kR4dFusedPrefillMaxSplits)
                    ? r4d_fused_ticket_slot(s) : -1;
    if (tslot >= 0) {
        prefill_launch_g16<NW, TL, OPT, 1, 1>(a, splits, s, tslot);
        CHK();
        return 0;
    }
    prefill_launch_g16<NW, TL, OPT, 1>(a, splits, s);
    CHK();
    const int jobs = a->num_seqs * a->q_len * a->q_heads;
    hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<G_HEAD_DIM, 4, 0>), dim3(jobs), dim3(256), splits * sizeof(float), s,
                       *a, splits, TL);
    CHK();
    return 0;
}

extern "C" int r4d_attn_prefill_splitkv_h256_gqa16_fp8kv(const R4DArgs* a, hipStream_t s) {
    if (const int rc = g16_check(a)) return rc;
    const int splits = prefill_splits_g16(a);
    if (splits <= 1) return r4d_attn_prefill_h256_gqa16_fp8kv(a, s);
    if (a->scratch == nullptr) return -5;
    return r4d_use_fa4_fp8_prefill()
         ? prefill_splitkv_g16_impl<G_P_NWARPS_FP8, G_P_TILE_FP8, G_P_OPT_FP8>(a, splits, s)
         : prefill_splitkv_g16_impl<G_P_NWARPS_F16, G_P_TILE_F16, G_P_OPT_F16>(a, splits, s);
}

// ---- decode ----------------------------------------------------------------------------------
#define G_D_TILE    16
#define G_D_OPT_F16 3430971
#define G_D_OPT_FP8 (3430971 | O_FA4_FP8)

static int decode_splits_g16(const R4DArgs* a) {
    if (a->splits > 0) return a->splits;
    const int tiles = (a->max_ctx + G_D_TILE - 1) / G_D_TILE;
    const int units = max(1, a->kv_heads * a->num_seqs);
    const int raw   = 192 / units;
    int s = 128;
    while (s > 16 && s > raw) s >>= 1;
    const int cap = tiles / 2;
    while (s > 16 && s > cap) s >>= 1;
    if (s > tiles) s = tiles;
    if (s < 1) s = 1;
    return s;
}

extern "C" int64_t r4d_attn_decode_h256_gqa16_scratch_bytes(const R4DArgs* a) {
    const int splits = decode_splits_g16(a);
    const int64_t rows = (int64_t)a->num_seqs * a->q_len * a->q_heads;
    return (G_D_OPT_F16 & 32) ? rows * splits * (int64_t)(a->head_dim * 2 + 8)       // f16 O/l + m + l
                              : rows * splits * (int64_t)(a->head_dim + 2) * 4L;     // f32 O partials + m + l
}

template <int OPT>
static int decode_g16_impl(const R4DArgs* a, int nw, int splits, hipStream_t s) {
    const int num_tiles = a->num_seqs * a->kv_heads;
    const int tslot = (r4d_use_fused_comb_decode() &&
                       num_tiles <= kR4dFusedMaxTickets && splits <= kR4dFusedDecodeMaxSplits)
                    ? r4d_fused_ticket_slot(s) : -1;

    if (tslot >= 0) {
#define D_LAUNCH_FUSED(NW)                                                                        \
    hipLaunchKernelGGL((r4d_attn_decode_kernel<NW, G_D_TILE, G_HEAD_DIM, G_GQA, G_BLOCK_SIZE,      \
                                               0, OPT, 0, 1>),                                    \
                       dim3(splits, a->kv_heads, a->num_seqs), dim3(NW * 32), 0, s, *a, splits, tslot)
        if      (nw == 1) D_LAUNCH_FUSED(1);
        else if (nw == 2) D_LAUNCH_FUSED(2);
        else if (nw == 3) D_LAUNCH_FUSED(3);
        else              D_LAUNCH_FUSED(4);
#undef D_LAUNCH_FUSED
        CHK();
        return 0;
    }

#define D_LAUNCH(NW)                                                                              \
    hipLaunchKernelGGL((r4d_attn_decode_kernel<NW, G_D_TILE, G_HEAD_DIM, G_GQA, G_BLOCK_SIZE,      \
                                               0, OPT>),                                          \
                       dim3(splits, a->kv_heads, a->num_seqs), dim3(NW * 32), 0, s, *a, splits)
    if      (nw == 1) D_LAUNCH(1);
    else if (nw == 2) D_LAUNCH(2);
    else if (nw == 3) D_LAUNCH(3);
    else              D_LAUNCH(4);
#undef D_LAUNCH
    CHK();

    const int jobs = a->num_seqs * a->q_len * a->q_heads;
    if (OPT & 32)
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<G_HEAD_DIM, 4, 1>), dim3(jobs), dim3(256),
                           splits * sizeof(float), s, *a, splits, G_D_TILE);
    else
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<G_HEAD_DIM, 4, 0>), dim3(jobs), dim3(256),
                           splits * sizeof(float), s, *a, splits, G_D_TILE);
    CHK();
    return 0;
}

extern "C" int r4d_attn_decode_h256_gqa16_fp8kv(const R4DArgs* a, hipStream_t s) {
    if (const int rc = g16_check(a)) return rc;
    const int rows = a->q_len * G_GQA;
    if (a->q_len < 1 || rows > G_MAX_DECODE_ROWS) return -4;    // verify width <= 4 at gqa 16
    if (a->scratch == nullptr) return -5;
    const int nw = (rows + 15) / 16;            // gqa-aligned height; no dead m-tiles issued
    const int splits = decode_splits_g16(a);
    return r4d_use_fa4_fp8_decode() ? decode_g16_impl<G_D_OPT_FP8>(a, nw, splits, s)
                                    : decode_g16_impl<G_D_OPT_F16>(a, nw, splits, s);
}
