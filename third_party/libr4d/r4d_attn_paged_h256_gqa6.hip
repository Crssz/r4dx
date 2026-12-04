// R4D attention dispatch. One translation unit so the KV-dtype variants share the device code:
// each is a template instantiation, not a copy. The entry points are named for the geometry they
// are compiled for (head_dim 256, 6 queries per KV head, paged block 16) because that geometry is
// a hard gate -- everything else is rejected below rather than run.
//
// The query is bf16 in every variant. Quantising it measured an order of magnitude worse against
// the fp32 oracle (2.58e-02 vs ~2.3e-03), and the two-term e4m3 form that DOES reach f16 accuracy
// is 4-10% slower end to end -- so the 8-bit query arms are gone rather than kept behind a flag.
// What ships is the fp8 KV family (16/8 mixed, the production configuration). The bf16-KV entry
// points that used to sit beside it (KVP = 1 below) were removed from r4dx: nothing called them.
//
// `opt` is a bitmask of the measured optimisation steps, all of them on:
//     prefill 3955211 = f16 operands | mask skip | folded query scale | contiguous-k fragments
//                     | prefetch 4 + scheduling barrier | dot2 row sum | block table in SGPRs
//                     | wide K fetch | V prefetch across the m-tile loop | LDS-scoped barrier
//     decode  3430971 = the same, minus the wide K fetch (its K never reaches LDS), plus reading
//                       K straight from the paged cache (bit 16) and f16 split-KV partials (32).
// Each bit is defined and justified where it is used, in r4d_attn_prefill_h256_gqa6.hip and
// r4d_attn_decode_h256_gqa6.hip.
// They are kept separable so any one of them can be ablated again after a geometry change.
#include "r4d.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define CHK() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

// The geometry every kernel in this translation unit is compiled for. HEAD_DIM and GQA appear in
// the entry-point names; BLOCK_SIZE does not, because it is 16 for the whole library and so
// discriminates nothing between them.
#define A_HEAD_DIM   256
#define A_GQA          6
#define A_BLOCK_SIZE  16
#define A_MAX_DECODE_ROWS 64        // q_len * gqa a single decode workgroup can hold

extern "C" void r4d_attn_dims(int* head_dim, int* gqa, int* block_size, int* max_decode_rows) {
    if (head_dim)        *head_dim        = A_HEAD_DIM;
    if (gqa)             *gqa             = A_GQA;
    if (block_size)      *block_size      = A_BLOCK_SIZE;
    if (max_decode_rows) *max_decode_rows = A_MAX_DECODE_ROWS;
}

// ---- prefill ---------------------------------------------------------------------------------
// FA4 native FP8 E4M3FN prefill: 12 warps x 16 rows / gqa 6 = 32 query rows per workgroup, TILE 32.
// F16 fallback (R4DX_ATTN_FP8=off): 24 warps = 64 query rows per workgroup, TILE 48 (54016 B LDS).
#define P_NWARPS_FP8 12
#define P_TILE_FP8   32
#define P_OPT_FP8    (3955211 | O_FA4_FP8)

#define P_NWARPS_F16 24
#define P_TILE_F16   48
#define P_OPT_F16    3955211

template <int KVP, int NW, int TL, int OPT>
static int prefill_launch_cfg(const R4DArgs* a, hipStream_t s) {
    constexpr int BQ = (NW * 16) / A_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<NW, TL, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, KVP, OPT, 0>),
                       grid, dim3(NW * 32), 0, s, *a, 1);
    CHK();
    return 0;
}

// KVP: 0 = fp8 e4m3 cache, 1 = bf16 cache.
template <int KVP>
static int prefill_launch(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != A_HEAD_DIM || a->block_size != A_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != A_GQA) return -2;
    if (!KVP && r4d_use_fa4_fp8_prefill()) {
        return prefill_launch_cfg<KVP, P_NWARPS_FP8, P_TILE_FP8, P_OPT_FP8>(a, s);
    }
    return prefill_launch_cfg<KVP, P_NWARPS_F16, P_TILE_F16, P_OPT_F16>(a, s);
}

extern "C" int r4d_attn_prefill_h256_gqa6_fp8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch<0>(a, s);
}

// ---- exact-wide prefill ----------------------------------------------------------------------
template <int NW, int DS, int TL, int OPT>
static int prefill_exact_launch_g(const R4DArgs* a, hipStream_t s) {
    constexpr int BQ = (NW * 16) / A_GQA;
    static_assert(BQ * A_GQA == NW * 16 && 64 % BQ == 0, "q-blocks must tile the 24-warp block");
    dim3 grid(((a->q_len + BQ - 1) / BQ) * DS, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<NW, TL, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, 0,
                                                OPT, 0, DS>),
                       grid, dim3(NW * 32), 0, s, *a, 1);
    CHK();
    return 0;
}

extern "C" int r4d_attn_prefill_exact_h256_gqa6_fp8kv(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != A_HEAD_DIM || a->block_size != A_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != A_GQA) return -2;
    const bool fp8 = r4d_use_fa4_fp8_prefill();
#define EXACT_SW(NW, DS) (fp8 ? prefill_exact_launch_g<NW, DS, P_TILE_FP8, P_OPT_FP8>(a, s) \
                              : prefill_exact_launch_g<NW, DS, P_TILE_F16, P_OPT_F16>(a, s))
#define EXACT_96(NW, DS) (fp8 ? prefill_exact_launch_g<NW, DS, 96, P_OPT_FP8>(a, s) \
                              : prefill_exact_launch_g<NW, DS, 96, P_OPT_F16>(a, s))
    switch (a->splits) {
        case 1:   return prefill_launch<0>(a, s);
        case 242: return EXACT_SW(24, 2);
        case 244: return EXACT_SW(24, 4);
        case 121: return EXACT_SW(12, 1);
        case 122: return EXACT_SW(12, 2);
        case 124: return EXACT_SW(12, 4);
        case 62:  return EXACT_SW(6, 2);
        case 64:  return EXACT_SW(6, 4);
        case 0:
        case 1124: return EXACT_96(12, 4);
        case 1244: return EXACT_96(24, 4);
        case 1064: return EXACT_96(6, 4);
        default:  return -3;
    }
#undef EXACT_SW
#undef EXACT_96
}

// ---- split-KV prefill ------------------------------------------------------------------------
#define P_MAX_SPLITS 64

static int prefill_splits(const R4DArgs* a) {
    return a->splits < 1 ? 1 : (a->splits > P_MAX_SPLITS ? P_MAX_SPLITS : a->splits);
}

extern "C" int64_t r4d_attn_prefill_splitkv_h256_gqa6_scratch_bytes(const R4DArgs* a) {
    const int splits = prefill_splits(a);
    if (splits <= 1) return 0;
    const int64_t rows = (int64_t)a->num_seqs * a->q_len * a->q_heads;
    return rows * splits * (int64_t)(a->head_dim + 2) * 4;    // f32 O partials + m + l
}

template <int KVP, int NW, int TL, int OPT>
static int prefill_splitkv_impl(const R4DArgs* a, int splits, hipStream_t s) {
    constexpr int BQ = (NW * 16) / A_GQA;
    const int q_blocks = (a->q_len + BQ - 1) / BQ;
    const int num_tiles = a->num_seqs * a->kv_heads * q_blocks;
    dim3 grid(q_blocks * splits, a->kv_heads, a->num_seqs);
    const int tslot = (r4d_use_fused_comb_prefill() &&
                       num_tiles <= kR4dFusedMaxTickets && splits <= kR4dFusedPrefillMaxSplits)
                    ? r4d_fused_ticket_slot(s) : -1;
    if (tslot >= 0) {
        hipLaunchKernelGGL((r4d_attn_prefill_kernel<NW, TL, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE,
                                                    KVP, OPT, 1, 1, 0, 0, 1>),
                           grid, dim3(NW * 32), 0, s, *a, splits, tslot);
        CHK();
        return 0;
    }
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<NW, TL, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE,
                                                KVP, OPT, 1>),
                       grid, dim3(NW * 32), 0, s, *a, splits);
    CHK();
    const int jobs = a->num_seqs * a->q_len * a->q_heads;
    hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<A_HEAD_DIM, 4, 0>), dim3(jobs),
                       dim3(256), splits * sizeof(float), s, *a, splits, TL);
    CHK();
    return 0;
}

template <int KVP>
static int prefill_splitkv_launch(const R4DArgs* a, hipStream_t s) {
    const int splits = prefill_splits(a);
    if (splits <= 1) return prefill_launch<KVP>(a, s);
    if (a->head_dim != A_HEAD_DIM || a->block_size != A_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != A_GQA) return -2;
    if (a->scratch == nullptr) return -5;
    if (!KVP && r4d_use_fa4_fp8_prefill()) {
        return prefill_splitkv_impl<KVP, P_NWARPS_FP8, P_TILE_FP8, P_OPT_FP8>(a, splits, s);
    }
    return prefill_splitkv_impl<KVP, P_NWARPS_F16, P_TILE_F16, P_OPT_F16>(a, splits, s);
}

extern "C" int r4d_attn_prefill_splitkv_h256_gqa6_fp8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_splitkv_launch<0>(a, s);
}

// ---- decode ----------------------------------------------------------------------------------
#define D_TILE    16
#define D_OPT_F16 3430971
#define D_OPT_FP8 (3430971 | O_FA4_FP8)

static int decode_splits(const R4DArgs* a) {
    if (a->splits > 0) return a->splits;
    const int tiles = (a->max_ctx + D_TILE - 1) / D_TILE;
    const int units = max(1, a->kv_heads * a->num_seqs);
    const int raw   = 192 / units;              // CU-fill target over the non-segment grid units
    int s = 128;                                // ceiling: 256 measured worse at head_dim 256
    while (s > 16 && s > raw) s >>= 1;
    const int cap = tiles / 2;                  // >= 2 tiles per segment
    while (s > 16 && s > cap) s >>= 1;
    if (s > tiles) s = tiles;
    if (s < 1) s = 1;
    return s;
}

extern "C" int64_t r4d_attn_decode_h256_gqa6_scratch_bytes(const R4DArgs* a) {
    const int  splits = decode_splits(a);
    const int64_t rows = (int64_t)a->num_seqs * a->q_len * a->q_heads;
    return (D_OPT_F16 & 32) ? rows * splits * (int64_t)(a->head_dim * 2 + 8)       // f16 O/l + m + l
                            : rows * splits * (int64_t)(a->head_dim + 2) * 4L;     // f32 O partials + m + l
}

template <int KVP, int OPT>
static int decode_impl(const R4DArgs* a, int nw, int splits, hipStream_t s) {
    const int num_tiles = a->num_seqs * a->kv_heads;
    const int tslot = (r4d_use_fused_comb_decode() &&
                       num_tiles <= kR4dFusedMaxTickets && splits <= kR4dFusedDecodeMaxSplits)
                    ? r4d_fused_ticket_slot(s) : -1;

    if (tslot >= 0) {
#define D_LAUNCH_FUSED(NW)                                                                    \
    hipLaunchKernelGGL((r4d_attn_decode_kernel<NW, D_TILE, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE,    \
                                               KVP, OPT, 0, 1>),                              \
                       dim3(splits, a->kv_heads, a->num_seqs), dim3(NW * 32), 0, s, *a, splits, tslot)
        if      (nw == 1) D_LAUNCH_FUSED(1);
        else if (nw == 2) D_LAUNCH_FUSED(2);
        else if (nw == 3) D_LAUNCH_FUSED(3);
        else              D_LAUNCH_FUSED(4);
#undef D_LAUNCH_FUSED
        CHK();
        return 0;
    }

#define D_LAUNCH(NW)                                                                          \
    hipLaunchKernelGGL((r4d_attn_decode_kernel<NW, D_TILE, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE,    \
                                               KVP, OPT>),                                    \
                       dim3(splits, a->kv_heads, a->num_seqs), dim3(NW * 32), 0, s, *a, splits)
    if      (nw == 1) D_LAUNCH(1);
    else if (nw == 2) D_LAUNCH(2);
    else if (nw == 3) D_LAUNCH(3);
    else              D_LAUNCH(4);
#undef D_LAUNCH
    CHK();

    const int jobs3 = a->num_seqs * a->q_len * a->q_heads;
    if (OPT & 32)
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<A_HEAD_DIM, 4, 1>), dim3(jobs3),
                           dim3(256), splits * sizeof(float), s, *a, splits, D_TILE);
    else
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<A_HEAD_DIM, 4, 0>), dim3(jobs3),
                           dim3(256), splits * sizeof(float), s, *a, splits, D_TILE);
    CHK();
    return 0;
}

template <int KVP>
static int decode_launch(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != A_HEAD_DIM || a->block_size != A_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != A_GQA) return -2;
    const int rows = a->q_len * A_GQA;
    if (rows > A_MAX_DECODE_ROWS) return -4;    // verify width <= 10 at gqa 6
    const int nw = (rows + 15) / 16;            // gqa-aligned height; no dead m-tiles issued
    const int splits = decode_splits(a);
    if (!KVP && r4d_use_fa4_fp8_decode()) return decode_impl<KVP, D_OPT_FP8>(a, nw, splits, s);
    return decode_impl<KVP, D_OPT_F16>(a, nw, splits, s);
}

extern "C" int r4d_attn_decode_h256_gqa6_fp8kv(const R4DArgs* a, hipStream_t s) {
    return decode_launch<0>(a, s);
}
