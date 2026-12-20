// R4D sliding-window attention dispatch: head_dim 128, 16 queries per KV head, paged block 16,
// bf16 KV, bf16 query -- the sliding layers of Muse Glimmer 1.5 (window 2048, RoPE), docs/glimmer.md.
//
// This is the gqa6 family's own kernel code (r4d_attn_prefill_h256_gqa6.hip and
// r4d_attn_decode_h256_gqa6.hip, included below) instantiated with WIN = 1, as
// r4d_attn_paged_h256_gqa2.hip does for Gemma 4: the geometry (GQA, NWARPS) is a template argument,
// and the window is the WIN argument those files document.
//
// No KV ring here (v1 has no sliding ring): the kernels address keys as block_table[kpos / 16] and the
// window arithmetic (kpos <= qpos, kpos > qpos - W, r4d_attn_window.h) is in tile ranges, so a plain
// identity block table works -- the gqa2 file's zero-init requirement is about ring aliasing, which an
// identity table has none of. A sliding layer's split law is a function of min(max_ctx, W + q_len + 16)
// (r4d_win_decode_max_ctx), never of the full context.
//
// Entry points: r4d_attn_{prefill,decode}_h128_gqa16w_bf16kv (R4DArgsW, r4d.h) and
// r4d_attn_decode_h128_gqa16w_scratch_bytes.
#include "r4d.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define CHK() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define W_HEAD_DIM   128
#define W_GQA          16
#define W_BLOCK_SIZE  16
#define W_MAX_DECODE_ROWS 64        // q_len * gqa a single decode workgroup can hold -> q_len <= 4

// ---- prefill ---------------------------------------------------------------------------------
// 8 warps x 16 rows / gqa 16 = 8 queries per workgroup. LDS at head_dim 128, bf16 KV, TILE 48:
// sK = 48*136*2 = 13056 B, sV = 128*72*2 = 18432 B.
#ifndef W_P_NWARPS
#define W_P_NWARPS 8
#endif
#ifndef W_P_TILE_F16
#define W_P_TILE_F16 48
#endif
#ifndef W_P_OPT_F16
#define W_P_OPT_F16 3430923            // the gqa6 prefill set (3955211) minus O_KWIDE (524288): 8 warps do not
#endif                                 // cover the wide K fetch's passes of a 48-key tile in whole rounds
static_assert((W_P_NWARPS * 16) % W_GQA == 0, "a prefill workgroup must hold whole queries (rows = NWARPS*16)");

extern "C" int r4d_attn_prefill_h128_gqa16w_bf16kv(const R4DArgsW* a, hipStream_t s) {
    if (a->head_dim != W_HEAD_DIM || a->block_size != W_BLOCK_SIZE) return -1;
    if (a->kv_heads <= 0 || a->q_heads / a->kv_heads != W_GQA || a->q_heads % a->kv_heads != 0) return -2;
    if (a->window < 1) return -6;
    constexpr int BQ = (W_P_NWARPS * 16) / W_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<W_P_NWARPS, W_P_TILE_F16, W_HEAD_DIM, W_GQA, W_BLOCK_SIZE,
                                                1, W_P_OPT_F16, 0, 1, 1, 1>),
                       grid, dim3(W_P_NWARPS * 32), 0, s, *a, 1);
    CHK();
    return 0;
}

// ---- decode ----------------------------------------------------------------------------------
#define W_D_TILE 16
#ifndef W_D_OPT_F16
#define W_D_OPT_F16 3430971
#endif

// The gqa6 split law fed the WINDOW's context bound: a sliding layer's work is the window, however long
// the sequence, so the segment count is a function of min(max_ctx, W + q_len + 16) (r4d_win_decode_max_ctx)
// and q_len, never of the full context.
static int decode_splits_win16(const R4DArgsW* a) {
    if (a->splits > 0) return a->splits;
    const int ctx_eff = r4d_win_decode_max_ctx(a->max_ctx, a->window, a->q_len);
    const int tiles = (ctx_eff + W_D_TILE - 1) / W_D_TILE;
    const int units = max(1, a->kv_heads * a->num_seqs);
    const int raw   = 192 / units;              // CU-fill target over the non-segment grid units
    int s = 128;
    while (s > 16 && s > raw) s >>= 1;
    const int cap = tiles / 2;                  // >= 2 tiles per segment
    while (s > 16 && s > cap) s >>= 1;
    if (s > tiles) s = tiles;
    if (s < 1) s = 1;
    return s;
}

extern "C" int64_t r4d_attn_decode_h128_gqa16w_scratch_bytes(const R4DArgsW* a) {
    const int splits = decode_splits_win16(a);
    const int64_t rows = (int64_t)a->num_seqs * a->q_len * a->q_heads;
    return (W_D_OPT_F16 & 32) ? rows * splits * (int64_t)(a->head_dim * 2 + 8)       // f16 O/l + m + l
                              : rows * splits * (int64_t)(a->head_dim + 2) * 4L;     // f32 O partials + m + l
}

template <int OPT>
static int decode_win16_impl(const R4DArgsW* a, int nw, int splits, hipStream_t s) {
    const int num_tiles = a->num_seqs * a->kv_heads;
    const int tslot = (r4d_use_fused_comb_decode() &&
                       num_tiles <= kR4dFusedMaxTickets && splits <= kR4dFusedDecodeMaxSplits)
                    ? r4d_fused_ticket_slot(s) : -1;

    if (tslot >= 0) {
#define D_LAUNCH_FUSED(NW)                                                                    \
    hipLaunchKernelGGL((r4d_attn_decode_kernel<NW, W_D_TILE, W_HEAD_DIM, W_GQA, W_BLOCK_SIZE,  \
                                               1, OPT, 1, 1>),                                \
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
    hipLaunchKernelGGL((r4d_attn_decode_kernel<NW, W_D_TILE, W_HEAD_DIM, W_GQA, W_BLOCK_SIZE,  \
                                               1, OPT, 1>),                                   \
                       dim3(splits, a->kv_heads, a->num_seqs), dim3(NW * 32), 0, s, *a, splits)
    if      (nw == 1) D_LAUNCH(1);
    else if (nw == 2) D_LAUNCH(2);
    else if (nw == 3) D_LAUNCH(3);
    else              D_LAUNCH(4);
#undef D_LAUNCH
    CHK();

    const int jobs = a->num_seqs * a->q_len * a->q_heads;
    if (OPT & 32)
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<W_HEAD_DIM, 4, 1, 1>), dim3(jobs),
                           dim3(W_HEAD_DIM), splits * sizeof(float), s, *a, splits, W_D_TILE);
    else
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<W_HEAD_DIM, 4, 0, 1>), dim3(jobs),
                           dim3(W_HEAD_DIM), splits * sizeof(float), s, *a, splits, W_D_TILE);
    CHK();
    return 0;
}

extern "C" int r4d_attn_decode_h128_gqa16w_bf16kv(const R4DArgsW* a, hipStream_t s) {
    if (a->head_dim != W_HEAD_DIM || a->block_size != W_BLOCK_SIZE) return -1;
    if (a->kv_heads <= 0 || a->q_heads / a->kv_heads != W_GQA || a->q_heads % a->kv_heads != 0) return -2;
    if (a->window < 1) return -6;
    const int rows = a->q_len * W_GQA;
    if (rows > W_MAX_DECODE_ROWS) return -4;    // verify width <= 4 at gqa 16
    if (a->scratch == nullptr) return -5;
    const int nw = (rows + 15) / 16;            // gqa-aligned height; no dead m-tiles issued
    const int splits = decode_splits_win16(a);
    return decode_win16_impl<W_D_OPT_F16>(a, nw, splits, s);
}
