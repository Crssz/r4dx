// R4D decode (FlashAttention-4 for gfx1201). Transposed core with split-KV over context:
//
//   1. Native FP8 E4M3FN WMMA (KVP == 0 && (OPT & O_FA4_FP8)):
//      - Per-row dynamic BF16 Q -> FP8 E4M3FN quantization once at entry (halves Q VGPRs: 0 spills at HD=256).
//      - Direct FP8 K loads straight from the paged cache (KLDS0 = 1) with zero widening VALU.
//      - Raw FP8 sV8[HEAD_DIM * VSTR8] (half LDS -> higher occupancy), 4-deep V ring buffer in GEMM2.
//      - Strictly per-row FA4 FP8 online softmax (max_offset = 8.0, v_cvt_pk_fp8_f32, v_dot4_f32_fp8_fp8)
//        so verify windows (q_len > 1) stay bit-identical to q_len = 1 decode steps.
//   2. F16/BF16 WMMA (KVP == 1, bf16 KV):
//      - Preserves KLDS0, PF16, CONTIG, PF, SGB, DOT2, BTS, GPREV, LDSB and per-row lazy rescale.
//   3. Single-launch atomic-ticket fused Split-KV combine (FUSED == 1):
//      - Active splits write partials to scratch, release-fence, increment tickets[tile_id] at agent scope,
//        and the last finishing split combines in fixed 4-chain index order using an LDS union.
#include "r4d.h"
#include "r4d_attn_window.h"
#include "r4d_common.h"
#include "r4d_dt16.h"

#define O_F16     1
#define O_MSKIP   2
#define O_FOLDQ   8
#define O_KLDS0  16
#define O_PF16   32
#define O_CONTIG 512
#define O_PF2   1024
#define O_PF4   2048
#define O_PF8   3072
#define O_SGB   4096
#define O_DOT2 16384
#define O_BTS   262144
#define O_GPREV 1048576
#define O_LDSB  2097152
#define O_FA4_FP8 4194304

__host__ __device__ __forceinline__ int r4d_attn_tiles(int ctx, int tile) { return (ctx + tile - 1) / tile; }
__host__ __device__ __forceinline__ int r4d_attn_tps(int ctx, int tile, int splits) {
    int t = r4d_attn_tiles(ctx, tile); return (t + splits - 1) / splits;
}
__host__ __device__ __forceinline__ int r4d_attn_used(int ctx, int tile, int splits) {
    int t = r4d_attn_tiles(ctx, tile), tps = r4d_attn_tps(ctx, tile, splits); return (t + tps - 1) / tps;
}

__device__ __forceinline__ float r4d_dec_bf16_lo_f32(uint32_t w) {
    return __builtin_bit_cast(float, w << 16);
}

__device__ __forceinline__ float r4d_dec_bf16_hi_f32(uint32_t w) {
    return __builtin_bit_cast(float, w & 0xffff0000u);
}

template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT, int WIN = 0, int FUSED = 0>
__global__ __launch_bounds__(NWARPS * 32)
void r4d_attn_decode_kernel(const typename R4DKernelArgs<WIN != 0>::type a, int splits,
                            int ticket_slot = 0)
{
    constexpr int F16     = (OPT & O_F16)   ? 1 : 0;
    constexpr int MSKIP   = (OPT & O_MSKIP) ? 1 : 0;
    constexpr int FOLDQ   = (OPT & O_FOLDQ) ? 1 : 0;
    constexpr int KLDS    = (OPT & O_KLDS0) ? 0 : 1;
    constexpr int PF16    = (OPT & O_PF16)  ? 1 : 0;
    constexpr int CTG     = (OPT & O_CONTIG) ? 1 : 0;
    constexpr int PF      = 1 << ((OPT >> 10) & 3);
    constexpr int SGB     = (OPT & O_SGB) ? 1 : 0;
    constexpr int DOT2    = ((OPT & O_DOT2) && (OPT & O_F16)) ? 1 : 0;
    constexpr int BTS     = (OPT & O_BTS)  ? 1 : 0;
    constexpr int LDSB    = (OPT & O_LDSB) ? 1 : 0;
    constexpr int FA4_FP8 = (KVP == 0 && (OPT & O_FA4_FP8)) ? 1 : 0;

    typedef DT16<F16> D;
    typedef typename D::frag frag16;

    constexpr int NKS   = HEAD_DIM / 16;
    constexpr int MT    = TILE / 16;
    constexpr int KSTR  = HEAD_DIM + (CTG ? 8 : 4);
    constexpr int VSTR  = TILE + (CTG ? 8 : 4);
    constexpr int VSTR8 = TILE + 8;
    constexpr int NTHR  = NWARPS * 32;
    constexpr int NB    = TILE / BS;
    constexpr int NTR   = (TILE / 8) * (HEAD_DIM / (KVP ? 32 : 64));
    constexpr int VREGS = (NTR + NWARPS - 1) / NWARPS;
    constexpr int NKG8  = TILE / 8;
    constexpr int NDG8  = HEAD_DIM / 16;
    constexpr int NTR8  = NKG8 * NDG8;
    constexpr int LGRP8 = NWARPS * 4;
    constexpr int VPASS8 = (NTR8 + LGRP8 - 1) / LGRP8;
    constexpr int GPREV = FA4_FP8 ? (((OPT & O_GPREV) && VPASS8 <= 2) ? 1 : 0)
                                  : (((OPT & O_GPREV) && VREGS <= 2) ? 1 : 0);
    constexpr int Q_IN_LDS = (FA4_FP8 && HEAD_DIM >= 256) ? 1 : 0;
    constexpr float PSHIFT = D::SHIFT;
    constexpr float PGROW  = D::GROW;

    __shared__ alignas(16) union {
        struct {
            uint8_t sV8[FA4_FP8 ? HEAD_DIM * VSTR8 : 1];
            uint2 sQ8[Q_IN_LDS ? (NWARPS * NKS * 32) : 1];
        } fp8;
        struct {
            uint16_t sK[(!FA4_FP8 && KLDS) ? TILE * KSTR : 1];
            uint16_t sV16[!FA4_FP8 ? HEAD_DIM * VSTR : 1];
        } bf16;
        struct {
            float sw[NWARPS][kR4dFusedDecodeMaxSplits];
            int is_last;
        } comb;
    } smem;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = lane & 15, h = lane >> 4;

    const int sp = blockIdx.x, kvh = blockIdx.y, seq = blockIdx.z;
    const int ctx = a.seqused_k[seq];
    auto zero_seq_out = [&]() {
        const int tot_elems = a.q_len * GQA * HEAD_DIM;
        const int n_dwords  = tot_elems / 2;
        for (int idx = tid; idx < n_dwords; idx += NTHR) {
            const int row_i   = idx / (HEAD_DIM / 2);
            const int d2      = idx - row_i * (HEAD_DIM / 2);
            const int qi_z    = row_i / GQA;
            const int hi_z    = row_i - qi_z * GQA;
            const int qhead_z = kvh * GQA + hi_z;
            uint32_t* op = (uint32_t*)((uint16_t*)a.out
                         + ((size_t)(seq * a.q_len + qi_z) * a.q_heads + qhead_z) * HEAD_DIM);
            op[d2] = 0u;
        }
    };
    if (ctx <= 0) {
        if (FUSED && sp == 0) zero_seq_out();
        return;
    }

    const int ntl = r4d_attn_tiles(ctx, TILE);
    int t0 = 0, tps = r4d_attn_tps(ctx, TILE, splits);
    if constexpr (WIN) {
        t0  = r4d_win_decode_t0(ctx, a.q_len, a.window, TILE);
        tps = r4d_win_decode_tps(ctx, a.q_len, a.window, TILE, splits);
    }
    const int active_tiles = max(0, ntl - t0);
    const int used_splits  = (active_tiles <= 0) ? 0 : min(splits, (active_tiles + tps - 1) / tps);
    if (used_splits <= 0) {
        if (FUSED && sp == 0) zero_seq_out();
        return;
    }
    if (sp >= used_splits) return;

    const int t_lo = t0 + sp * tps;
    const int t_hi = min(t_lo + tps, ntl);

    const int row = warp * 16 + c;
    const int qi = row / GQA, hi = row - qi * GQA;
    const bool live = (qi < a.q_len);
    const int qrow = live ? qi : (a.q_len - 1);
    const int qhead = kvh * GQA + hi;

    const int* __restrict__ bt = a.block_table + (size_t)seq * a.max_blocks;
    const float kdesc = a.k_descale ? a.k_descale[seq * a.kv_heads + kvh] : 1.0f;
    const float vdesc = a.v_descale ? a.v_descale[seq * a.kv_heads + kvh] : 1.0f;
    const int klimit = ctx - a.q_len + qrow;
    int klow = 0;
    if constexpr (WIN) klow = klimit - a.window + 1;

    auto do_fused_combine = [&]() {
        const size_t nrow = (size_t)a.num_seqs * a.q_len * a.q_heads * splits;
        const int live_rows = a.q_len * GQA;
        const float* sm;
        const float* sl;
        if constexpr (PF16) {
            const uint16_t* so = (const uint16_t*)a.scratch;
            sm = (const float*)(so + nrow * HEAD_DIM);
            sl = sm + nrow;
        } else {
            const float* so = (const float*)a.scratch;
            sm = so + nrow * HEAD_DIM;
            sl = sm + nrow;
        }
        for (int r = warp; r < live_rows; r += NWARPS) {
            const int qrow_r  = r / GQA;
            const int hi_r    = r - qrow_r * GQA;
            const int qhead_r = kvh * GQA + hi_r;
            const int tok_r   = seq * a.q_len + qrow_r;
            const int job_r   = tok_r * a.q_heads + qhead_r;
            int u;
            if constexpr (WIN) {
                u = min(used_splits, r4d_win_decode_row_used(ctx, a.q_len, qrow_r, a.window, TILE, splits));
            } else {
                const int rtps = r4d_attn_tps(ctx, TILE, splits);
                const int n_vis = ctx - a.q_len + 1 + qrow_r;
                u = (n_vis <= 0) ? 0 : min(used_splits, (r4d_attn_tiles(n_vis, TILE) + rtps - 1) / rtps);
            }
            const size_t base = (size_t)job_r * splits;

            float gmax = -INFINITY;
            for (int s = lane; s < u; s += 32) gmax = fmaxf(gmax, sm[base + s]);
            for (int mask = 16; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor(gmax, mask, 32));

            float tot = 0.0f;
            for (int s = lane; s < u; s += 32) {
                const float mm = sm[base + s];
                float w = (mm <= -1.0e29f) ? 0.0f : ex2(mm - gmax);
                if constexpr (PF16) {
                    w *= sl[base + s];
                    smem.comb.sw[warp][s] = w;
                    tot += w;
                } else {
                    smem.comb.sw[warp][s] = w;
                    tot += w * sl[base + s];
                }
            }
            for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor(tot, mask, 32);
            __syncwarp();

            uint16_t* outp = (uint16_t*)a.out + (size_t)job_r * HEAD_DIM;
            const float scale_out = (tot > 0.0f) ? (vdesc / tot) : 0.0f;
            if constexpr (PF16) {
                const uint16_t* op_base = (const uint16_t*)a.scratch + base * HEAD_DIM;
                #pragma unroll 1
                for (int dc = 0; dc < HEAD_DIM / 32; ++dc) {
                    const int d = lane + dc * 32;
                    float ch0 = 0.0f, ch1 = 0.0f, ch2 = 0.0f, ch3 = 0.0f;
                    int s = 0;
                    for (; s + 4 <= u; s += 4) {
                        ch0 = fmaf(smem.comb.sw[warp][s + 0], (float)__builtin_bit_cast(__fp16, op_base[(size_t)(s + 0) * HEAD_DIM + d]), ch0);
                        ch1 = fmaf(smem.comb.sw[warp][s + 1], (float)__builtin_bit_cast(__fp16, op_base[(size_t)(s + 1) * HEAD_DIM + d]), ch1);
                        ch2 = fmaf(smem.comb.sw[warp][s + 2], (float)__builtin_bit_cast(__fp16, op_base[(size_t)(s + 2) * HEAD_DIM + d]), ch2);
                        ch3 = fmaf(smem.comb.sw[warp][s + 3], (float)__builtin_bit_cast(__fp16, op_base[(size_t)(s + 3) * HEAD_DIM + d]), ch3);
                    }
                    for (; s < u; ++s) {
                        ch0 = fmaf(smem.comb.sw[warp][s], (float)__builtin_bit_cast(__fp16, op_base[(size_t)s * HEAD_DIM + d]), ch0);
                    }
                    const float av = ch0 + ch1 + ch2 + ch3;
                    outp[d] = f32_to_bf16(tot > 0.0f ? av * scale_out : 0.0f);
                }
            } else {
                const float* op_base = (const float*)a.scratch + base * HEAD_DIM;
                #pragma unroll 1
                for (int dc = 0; dc < HEAD_DIM / 32; ++dc) {
                    const int d = lane + dc * 32;
                    float ch0 = 0.0f, ch1 = 0.0f, ch2 = 0.0f, ch3 = 0.0f;
                    int s = 0;
                    for (; s + 4 <= u; s += 4) {
                        ch0 = fmaf(smem.comb.sw[warp][s + 0], op_base[(size_t)(s + 0) * HEAD_DIM + d], ch0);
                        ch1 = fmaf(smem.comb.sw[warp][s + 1], op_base[(size_t)(s + 1) * HEAD_DIM + d], ch1);
                        ch2 = fmaf(smem.comb.sw[warp][s + 2], op_base[(size_t)(s + 2) * HEAD_DIM + d], ch2);
                        ch3 = fmaf(smem.comb.sw[warp][s + 3], op_base[(size_t)(s + 3) * HEAD_DIM + d], ch3);
                    }
                    for (; s < u; ++s) {
                        ch0 = fmaf(smem.comb.sw[warp][s], op_base[(size_t)s * HEAD_DIM + d], ch0);
                    }
                    const float av = ch0 + ch1 + ch2 + ch3;
                    outp[d] = f32_to_bf16(tot > 0.0f ? av * scale_out : 0.0f);
                }
            }
        }
    };

    if constexpr (FA4_FP8) {
        // ---- Native FA4 FP8 E4M3FN decode core -------------------------------------------------
        const uint16_t* qp = (const uint16_t*)a.q
                           + ((size_t)(seq * a.q_len + qrow) * a.q_heads + qhead) * HEAD_DIM;
        v2i qf[Q_IN_LDS ? 1 : NKS];
        float q_max = 0.0f;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_lo_f32(u.x)));
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_hi_f32(u.x)));
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_lo_f32(u.y)));
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_hi_f32(u.y)));
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_lo_f32(u.z)));
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_hi_f32(u.z)));
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_lo_f32(u.w)));
            q_max = fmaxf(q_max, fabsf(r4d_dec_bf16_hi_f32(u.w)));
        }
        q_max = fmaxf(q_max, swap16(q_max));
        const float q_scale = fmaxf(q_max, 1e-12f) * (1.0f / 448.0f);
        const float q_inv   = (q_max > 0.0f) ? (448.0f / q_max) : 0.0f;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            const uint32_t w0 = r4d_pack4_fp8(
                r4d_dec_bf16_lo_f32(u.x) * q_inv, r4d_dec_bf16_hi_f32(u.x) * q_inv,
                r4d_dec_bf16_lo_f32(u.y) * q_inv, r4d_dec_bf16_hi_f32(u.y) * q_inv);
            const uint32_t w1 = r4d_pack4_fp8(
                r4d_dec_bf16_lo_f32(u.z) * q_inv, r4d_dec_bf16_hi_f32(u.z) * q_inv,
                r4d_dec_bf16_lo_f32(u.w) * q_inv, r4d_dec_bf16_hi_f32(u.w) * q_inv);
            if constexpr (Q_IN_LDS) {
                smem.fp8.sQ8[(warp * NKS + t) * 32 + lane] = make_uint2(w0, w1);
            } else {
                qf[t] = v2i{(int)w0, (int)w1};
            }
        }
        auto load_qf = [&](int ks) -> v2i {
            if constexpr (Q_IN_LDS) {
                const uint2 u = smem.fp8.sQ8[(warp * NKS + ks) * 32 + lane];
                return v2i{(int)u.x, (int)u.y};
            } else {
                return qf[ks];
            }
        };
        const float eff_scale_log2 = a.scale * kdesc * q_scale * 1.44269504089f;

        float m_run = -3.0e38f;
        float l_i   = 0.0f;
        v8f acc[NKS];
        #pragma unroll
        for (int t = 0; t < NKS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

        const int lgi8 = tid >> 3, vj8 = tid & 7;
        constexpr bool GPREV8 = GPREV && (HEAD_DIM < 256);
        uint4 vreg8[GPREV8 ? VPASS8 : 1];

        auto fetchV8 = [&](int k0, const int* blks) {
            if constexpr (GPREV8) {
                #pragma unroll
                for (int r = 0; r < VPASS8; ++r) {
                    const int u = lgi8 + r * LGRP8;
                    if (NTR8 % LGRP8 == 0 || u < NTR8) {
                        const int dg  = u / NKG8;
                        const int kg  = u - dg * NKG8;
                        const int kk  = min(k0 + kg * 8 + vj8, ctx - 1);
                        const int d0  = dg * 16;
                        const int blk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                        const size_t o = (size_t)blk * a.kv_block_stride
                                       + (size_t)kvh * a.kv_head_stride
                                       + (size_t)(kk % BS) * (2 * HEAD_DIM) + HEAD_DIM + d0;
                        vreg8[r] = __builtin_bit_cast(uint4, load_tr_b128((const uint8_t*)a.kv + o));
                    }
                }
            }
        };

        auto storeV8 = [&]() {
            if constexpr (GPREV8) {
                #pragma unroll
                for (int r = 0; r < VPASS8; ++r) {
                    const int u = lgi8 + r * LGRP8;
                    if (NTR8 % LGRP8 == 0 || u < NTR8) {
                        const int dg = u / NKG8;
                        const int kg = u - dg * NKG8;
                        const int d0 = dg * 16;
                        const uint4 v = vreg8[r];
                        const uint2 lo = make_uint2(byte_gather(v.x, v.y, 0), byte_gather(v.z, v.w, 0));
                        const uint2 hi = make_uint2(byte_gather(v.x, v.y, 1), byte_gather(v.z, v.w, 1));
                        *(uint2*)&smem.fp8.sV8[(d0 + 2 * vj8)     * VSTR8 + kg * 8] = lo;
                        *(uint2*)&smem.fp8.sV8[(d0 + 2 * vj8 + 1) * VSTR8 + kg * 8] = hi;
                    }
                }
            }
        };

        auto loadAndStoreV8 = [&](int k0, const int* blks) {
            #pragma unroll 2
            for (int r = 0; r < VPASS8; ++r) {
                const int u = lgi8 + r * LGRP8;
                if (NTR8 % LGRP8 == 0 || u < NTR8) {
                    const int dg  = u / NKG8;
                    const int kg  = u - dg * NKG8;
                    const int kk  = min(k0 + kg * 8 + vj8, ctx - 1);
                    const int d0  = dg * 16;
                    const int blk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                    const size_t o = (size_t)blk * a.kv_block_stride
                                   + (size_t)kvh * a.kv_head_stride
                                   + (size_t)(kk % BS) * (2 * HEAD_DIM) + HEAD_DIM + d0;
                    const uint4 v = __builtin_bit_cast(uint4, load_tr_b128((const uint8_t*)a.kv + o));
                    const uint2 lo = make_uint2(byte_gather(v.x, v.y, 0), byte_gather(v.z, v.w, 0));
                    const uint2 hi = make_uint2(byte_gather(v.x, v.y, 1), byte_gather(v.z, v.w, 1));
                    *(uint2*)&smem.fp8.sV8[(d0 + 2 * vj8)     * VSTR8 + kg * 8] = lo;
                    *(uint2*)&smem.fp8.sV8[(d0 + 2 * vj8 + 1) * VSTR8 + kg * 8] = hi;
                }
            }
        };

        int blk[NB];
        if (BTS) {
            #pragma unroll
            for (int i = 0; i < NB; ++i) blk[i] = bt[t_lo * NB + i];
        }
        if constexpr (GPREV8) fetchV8(t_lo * TILE, blk);

        for (int ti = t_lo; ti < t_hi; ++ti) {
            const int k0 = ti * TILE;
            int blkn[NB];
            if (BTS && ti + 1 < t_hi) {
                const int tb = (ti + 1) * NB;
                #pragma unroll
                for (int i = 0; i < NB; ++i) blkn[i] = bt[tb + i];
            }
            if (ti > t_lo) {
                if (LDSB) lds_barrier(); else __syncthreads();
            }
            if constexpr (GPREV8) {
                storeV8();
            } else {
                loadAndStoreV8(k0, blk);
            }
            if (LDSB) lds_barrier(); else __syncthreads();
            if constexpr (GPREV8) {
                if (ti + 1 < t_hi) fetchV8(k0 + TILE, blkn);
            }

            #pragma unroll 1
            for (int mt = 0; mt < MT; ++mt) {
                const int kk = min(k0 + mt * 16 + c, ctx - 1);
                const int kb = BTS ? blk[(kk - k0) / BS] : bt[kk / BS];
                const uint8_t* grow = (const uint8_t*)a.kv + ((size_t)kb * a.kv_block_stride
                                    + (size_t)kvh * a.kv_head_stride + (size_t)(kk % BS) * (2 * HEAD_DIM));

                v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
                constexpr int K_PF = (HEAD_DIM >= 256) ? 2 : PF;
                #pragma unroll
                for (int g = 0; g < NKS; g += K_PF) {
                    v2i kb_f[K_PF];
                    #pragma unroll
                    for (int j = 0; j < K_PF; ++j) {
                        const uint2 raw = *(const uint2*)(grow + 16 * (g + j) + 8 * h);
                        kb_f[j] = v2i{(int)raw.x, (int)raw.y};
                    }
                    if (SGB) sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < K_PF; ++j) s = r4d_wmma_fp8(kb_f[j], load_qf(g + j), s);
                }

                float sc[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) sc[e] = s[e] * eff_scale_log2;
                const int kbase = k0 + mt * 16 + 8 * h;
                if (!MSKIP || wave_any(kbase + 7 > klimit) || (WIN && wave_any(kbase < klow))) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        sc[e] = (kbase + e <= klimit && (!WIN || kbase + e >= klow)) ? sc[e] : -1.0e30f;
                }

                float smax = sc[0];
                #pragma unroll
                for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
                const float rmax  = fmaxf(smax, swap16(smax));
                const float m_new = fmaxf(m_run, rmax);
                const bool row_active = (m_new > -1.0e29f);

                float corr = 1.0f;
                v2i p_frag = {0, 0};
                if (row_active) {
                    const bool was_empty = (m_run <= -1.0e29f);
                    corr = was_empty ? 0.0f : ex2(m_run - m_new);
                    const float neg_m_lifted = kR4dFp8MaxOffset - m_new;
                    const uint32_t p_lo = r4d_pack4_fp8(
                        ex2(sc[0] + neg_m_lifted), ex2(sc[1] + neg_m_lifted),
                        ex2(sc[2] + neg_m_lifted), ex2(sc[3] + neg_m_lifted));
                    const uint32_t p_hi = r4d_pack4_fp8(
                        ex2(sc[4] + neg_m_lifted), ex2(sc[5] + neg_m_lifted),
                        ex2(sc[6] + neg_m_lifted), ex2(sc[7] + neg_m_lifted));
                    float lsum = r4d_dot4_fp8(p_lo, kR4dFp8Ones4, 0.0f);
                    lsum = r4d_dot4_fp8(p_hi, kR4dFp8Ones4, lsum);
                    p_frag = v2i{(int)p_lo, (int)p_hi};
                    m_run = m_new;
                    l_i = corr * l_i + lsum;
                }

                if (wave_any(corr != 1.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < NKS; ++dt) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[dt][e] *= corr;
                    }
                }

                const uint8_t* vbase = &smem.fp8.sV8[c * VSTR8 + mt * 16 + 8 * h];
                auto load_v8_frag = [&](int dt) -> v2i {
                    const uint2 u = *(const uint2*)(vbase + dt * 16 * VSTR8);
                    return v2i{(int)u.x, (int)u.y};
                };
                constexpr int PREF_DEPTH = (HEAD_DIM >= 256) ? 2 : ((NKS < 4) ? NKS : 4);
                v2i v_ring[PREF_DEPTH];
                #pragma unroll
                for (int i = 0; i < PREF_DEPTH; ++i) v_ring[i] = load_v8_frag(i);
                #pragma unroll
                for (int i = 0; i < NKS; ++i) {
                    acc[i] = r4d_wmma_fp8(v_ring[i % PREF_DEPTH], p_frag, acc[i]);
                    if (i + PREF_DEPTH < NKS) v_ring[i % PREF_DEPTH] = load_v8_frag(i + PREF_DEPTH);
                    if (SGB && ((i & 1) == 1 || i + 1 == NKS)) sched_barrier();
                }
            }
            if (BTS) {
                #pragma unroll
                for (int i = 0; i < NB; ++i) blk[i] = blkn[i];
            }
        }

        if (FUSED && used_splits == 1) {
            if (!live) return;
            const float lrow = l_i + swap16(l_i);
            const float inv  = (lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
            uint16_t* op = (uint16_t*)a.out
                         + ((size_t)(seq * a.q_len + qrow) * a.q_heads + qhead) * HEAD_DIM;
            const float scale_out = (lrow > 0.0f) ? (vdesc / lrow) : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < NKS; ++dt) {
                uint32_t tw[4];
                if constexpr (PF16) {
                    #pragma unroll
                    for (int e = 0; e < 8; e += 2) {
                        const uint32_t pk = DT16<1>::pk(acc[dt][e] * inv, acc[dt][e + 1] * inv);
                        const __fp16 h0 = __builtin_bit_cast(__fp16, (uint16_t)(pk & 0xFFFFu));
                        const __fp16 h1 = __builtin_bit_cast(__fp16, (uint16_t)(pk >> 16));
                        const float v0 = (lrow > 0.0f) ? ((lrow * (float)h0) * scale_out) : 0.0f;
                        const float v1 = (lrow > 0.0f) ? ((lrow * (float)h1) * scale_out) : 0.0f;
                        tw[e >> 1] = (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; e += 2)
                        tw[e >> 1] = (uint32_t)f32_to_bf16(acc[dt][e] * scale_out)
                                   | ((uint32_t)f32_to_bf16(acc[dt][e + 1] * scale_out) << 16);
                }
                *(uint4*)(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
            }
            return;
        }

        if (live) {
            const float lrow = l_i + swap16(l_i);
            const int tok = seq * a.q_len + qrow;
            const size_t idx  = (size_t)(tok * a.q_heads + qhead) * splits + sp;
            const size_t nrow = (size_t)a.num_seqs * a.q_len * a.q_heads * splits;
            if constexpr (PF16) {
                uint16_t* so = (uint16_t*)a.scratch;
                float* sm    = (float*)(so + nrow * HEAD_DIM);
                float* sl    = sm + nrow;
                uint16_t* op = so + idx * HEAD_DIM;
                const float inv = (lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
                #pragma unroll
                for (int dt = 0; dt < NKS; ++dt) {
                    uint32_t tw[4];
                    #pragma unroll
                    for (int e = 0; e < 8; e += 2)
                        tw[e >> 1] = DT16<1>::pk(acc[dt][e] * inv, acc[dt][e + 1] * inv);
                    *(uint4*)(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
                }
                if (h == 0) { sm[idx] = m_run; sl[idx] = lrow; }
            } else {
                float* so = (float*)a.scratch;
                float* sm = so + nrow * HEAD_DIM;
                float* sl = sm + nrow;
                float* op = so + idx * HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < NKS; ++dt) *(v8f*)(op + dt * 16 + 8 * h) = acc[dt];
                if (h == 0) { sm[idx] = m_run; sl[idx] = lrow; }
            }
        }
        if constexpr (FUSED) {
            r4d_agent_release_fence();
            if (LDSB) lds_barrier(); else __syncthreads();
            uint32_t* tk = g_r4d_split_tickets[ticket_slot];
            const int tile_id = seq * a.kv_heads + kvh;
            if (tid == 0) {
                const uint32_t old = r4d_ticket_inc(&tk[tile_id]);
                const bool last = (old == (uint32_t)(used_splits - 1));
                if (last) r4d_ticket_reset(&tk[tile_id]);
                smem.comb.is_last = last ? 1 : 0;
            }
            if (LDSB) lds_barrier(); else __syncthreads();
            if (!smem.comb.is_last) return;
            r4d_agent_acquire_fence();
            do_fused_combine();
        }
        return;
    }

    // ---- F16/BF16 decode core (KVP == 1, or legacy KVP == 0) -----------------------------------
    const float mul = a.scale * kdesc * 1.44269504089f;
    frag16 qf[NKS];
    {
        const uint16_t* qp = (const uint16_t*)a.q
                           + ((size_t)(seq * a.q_len + qrow) * a.q_heads + qhead) * HEAD_DIM;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            const uint2 l0 = *(const uint2*)(qp + 16 * t + (CTG ? 8 * h : 4 * h));
            const uint2 h0 = *(const uint2*)(qp + 16 * t + (CTG ? 8 * h + 4 : 8 + 4 * h));
            qf[t] = D::mk(make_uint2(r4d_qcvt<D, FOLDQ, F16>(l0.x, mul),
                                     r4d_qcvt<D, FOLDQ, F16>(l0.y, mul)),
                          make_uint2(r4d_qcvt<D, FOLDQ, F16>(h0.x, mul),
                                     r4d_qcvt<D, FOLDQ, F16>(h0.y, mul)));
        }
    }

    float m_ref = -3.0e38f;
    float off   = PSHIFT + 3.0e38f;
    float l_i   = 0.0f;
    v8f acc[NKS];
    #pragma unroll
    for (int t = 0; t < NKS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

    const int vg = lane >> 3, vj = lane & 7;
    uint4 vreg[VREGS];

    auto fetchV = [&](int k0, const int* blks) {
        #pragma unroll
        for (int r = 0; r < VREGS; ++r) {
            const int idx = warp + r * NWARPS;
            if (NTR % NWARPS == 0 || idx < NTR) {
                constexpr int DG = HEAD_DIM / (KVP ? 32 : 64);
                const int kg = idx / DG, dg = idx - kg * DG;
                const int kk = min(k0 + kg * 8 + vj, ctx - 1);
                const int d0 = dg * (KVP ? 32 : 64) + vg * (KVP ? 8 : 16);
                const int blk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                const size_t o = (size_t)blk * a.kv_block_stride
                               + (size_t)kvh * a.kv_head_stride
                               + (size_t)(kk % BS) * (2 * HEAD_DIM) + HEAD_DIM + d0;
                const void* p = KVP ? (const void*)((const uint16_t*)a.kv + o)
                                    : (const void*)((const uint8_t*)a.kv + o);
                vreg[r] = __builtin_bit_cast(uint4, load_tr_b128(p));
            }
        }
    };

    auto storeV = [&]() {
        #pragma unroll
        for (int r = 0; r < VREGS; ++r) {
            const int idx = warp + r * NWARPS;
            if (NTR % NWARPS == 0 || idx < NTR) {
                constexpr int DG = HEAD_DIM / (KVP ? 32 : 64);
                const int kg = idx / DG, dg = idx - kg * DG;
                const int d0 = dg * (KVP ? 32 : 64) + vg * (KVP ? 8 : 16);
                const uint4 v = vreg[r];
                if (KVP) {
                    uint16_t* dst = &smem.bf16.sV16[(d0 + vj) * VSTR + kg * 8];
                    *(uint2*)(dst)     = make_uint2(D::from_bf16w(v.x), D::from_bf16w(v.y));
                    *(uint2*)(dst + 4) = make_uint2(D::from_bf16w(v.z), D::from_bf16w(v.w));
                } else {
                    const uint32_t lo0 = byte_gather(v.x, v.y, 0), lo1 = byte_gather(v.z, v.w, 0);
                    const uint32_t hi0 = byte_gather(v.x, v.y, 1), hi1 = byte_gather(v.z, v.w, 1);
                    uint32_t wl[4], wh[4];
                    fp8x8_to_16x4w<D>(make_uint2(lo0, lo1), wl);
                    fp8x8_to_16x4w<D>(make_uint2(hi0, hi1), wh);
                    uint16_t* a0 = &smem.bf16.sV16[(d0 + 2 * vj)     * VSTR + kg * 8];
                    uint16_t* a1 = &smem.bf16.sV16[(d0 + 2 * vj + 1) * VSTR + kg * 8];
                    *(uint2*)(a0)     = make_uint2(wl[0], wl[1]);
                    *(uint2*)(a0 + 4) = make_uint2(wl[2], wl[3]);
                    *(uint2*)(a1)     = make_uint2(wh[0], wh[1]);
                    *(uint2*)(a1 + 4) = make_uint2(wh[2], wh[3]);
                }
            }
        }
    };

    int blk[NB];
    if (BTS) {
        #pragma unroll
        for (int i = 0; i < NB; ++i) blk[i] = bt[t_lo * NB + i];
    }
    if (GPREV) fetchV(t_lo * TILE, blk);

    for (int ti = t_lo; ti < t_hi; ++ti) {
        const int k0 = ti * TILE;
        int blkn[NB];
        if (BTS && ti + 1 < t_hi) {
            const int tb = (ti + 1) * NB;
            #pragma unroll
            for (int i = 0; i < NB; ++i) blkn[i] = bt[tb + i];
        }
        if (ti > t_lo) {
            if (LDSB) lds_barrier(); else __syncthreads();
        }

        if (KLDS) {
            #pragma unroll 1
            for (int i = tid; i < TILE * (HEAD_DIM / 8); i += NTHR) {
                const int key = i / (HEAD_DIM / 8), ch = i - key * (HEAD_DIM / 8);
                const int kk = min(k0 + key, ctx - 1);
                const int kb = BTS ? blk[(kk - k0) / BS] : bt[kk / BS];
                const size_t o = (size_t)kb * a.kv_block_stride
                               + (size_t)kvh * a.kv_head_stride + (size_t)(kk % BS) * (2 * HEAD_DIM);
                uint16_t* kd = &smem.bf16.sK[key * KSTR];
                uint32_t w4[4];
                if (KVP) {
                    const uint4 r = *(const uint4*)((const uint16_t*)a.kv + o + ch * 8);
                    w4[0] = D::from_bf16w(r.x); w4[1] = D::from_bf16w(r.y);
                    w4[2] = D::from_bf16w(r.z); w4[3] = D::from_bf16w(r.w);
                } else {
                    fp8x8_to_16x4w<D>(*(const uint2*)((const uint8_t*)a.kv + o + ch * 8), w4);
                }
                *(uint2*)(kd + ch * 8)     = make_uint2(w4[0], w4[1]);
                *(uint2*)(kd + ch * 8 + 4) = make_uint2(w4[2], w4[3]);
            }
        }
        if (!GPREV) fetchV(k0, blk);
        storeV();
        if (LDSB) lds_barrier(); else __syncthreads();
        if (GPREV && ti + 1 < t_hi) fetchV(k0 + TILE, blkn);

        #pragma unroll 1
        for (int mt = 0; mt < MT; ++mt) {
            const uint8_t* grow = nullptr;
            if (!KLDS) {
                const int kk = min(k0 + mt * 16 + c, ctx - 1);
                const int kb = BTS ? blk[(kk - k0) / BS] : bt[kk / BS];
                grow = (const uint8_t*)a.kv + ((size_t)kb * a.kv_block_stride
                     + (size_t)kvh * a.kv_head_stride + (size_t)(kk % BS) * (2 * HEAD_DIM))
                     * (KVP ? 2 : 1);
            }
            v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int g = 0; g < NKS; g += PF) {
                frag16 kb[PF];
                #pragma unroll
                for (int j = 0; j < PF; ++j) {
                    const int t = g + j;
                    if (KLDS) {
                        const uint16_t* kp = &smem.bf16.sK[(mt * 16 + c) * KSTR + 16 * t];
                        if (CTG) {
                            const uint4 u = *(const uint4*)(kp + 8 * h);
                            kb[j] = D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                        } else {
                            kb[j] = D::mk(*(const uint2*)(kp + 4 * h), *(const uint2*)(kp + 8 + 4 * h));
                        }
                    } else if (KVP) {
                        const uint16_t* kp = (const uint16_t*)grow + 16 * t;
                        const uint2 l0 = *(const uint2*)(kp + (CTG ? 8 * h : 4 * h));
                        const uint2 h0 = *(const uint2*)(kp + (CTG ? 8 * h + 4 : 8 + 4 * h));
                        kb[j] = D::mk(make_uint2(D::from_bf16w(l0.x), D::from_bf16w(l0.y)),
                                      make_uint2(D::from_bf16w(h0.x), D::from_bf16w(h0.y)));
                    } else {
                        const uint8_t* kp = grow + 16 * t;
                        uint32_t w4[4];
                        const uint2 raw = CTG ? *(const uint2*)(kp + 8 * h)
                                              : make_uint2(*(const uint32_t*)(kp + 4 * h),
                                                           *(const uint32_t*)(kp + 8 + 4 * h));
                        fp8x8_to_16x4w<D>(raw, w4);
                        kb[j] = D::mk(make_uint2(w4[0], w4[1]), make_uint2(w4[2], w4[3]));
                    }
                }
                if (SGB) sched_barrier();
                #pragma unroll
                for (int j = 0; j < PF; ++j) s = D::wmma(kb[j], qf[g + j], s);
            }
            float sc[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) sc[e] = FOLDQ ? s[e] : s[e] * mul;

            const int kbase = k0 + mt * 16 + 8 * h;
            if (!MSKIP || wave_any(kbase + 7 > klimit) || (WIN && wave_any(kbase < klow))) {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    sc[e] = (kbase + e <= klimit && (!WIN || kbase + e >= klow)) ? sc[e] : -INFINITY;
            }
            float smax = sc[0];
            #pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

            const uint32_t grows = (uint32_t)wave_any(smax > m_ref + PGROW);
            if (grows) {
                const bool  grow  = ((grows | (grows >> 16)) >> c) & 1u;
                const float rmax  = fmaxf(smax, swap16(smax));
                const float mnew  = grow ? fmaxf(fmaxf(m_ref, rmax), -3.0e38f) : m_ref;
                const float alpha = grow ? ex2(m_ref - mnew) : 1.0f;
                #pragma unroll
                for (int dt = 0; dt < NKS; ++dt)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                off   = PSHIFT - mnew;
            }

            float pf[8], lsum = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = ex2(sc[e] + off); pf[e] = p;
                if (!DOT2) lsum += p;
            }
            if (!DOT2) l_i += lsum;

            {
                uint32_t pw[4];
                #pragma unroll
                for (int e = 0; e < 8; e += 2) pw[e >> 1] = D::pk(pf[e], pf[e + 1]);
                if (DOT2) {
                    const v2hf one = {(__fp16)1.0f, (__fp16)1.0f};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                        l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf, pw[e]), one, l_i, false);
                }
                const uint2 lo  = make_uint2(pw[0], pw[1]);
                const uint2 hi2 = make_uint2(pw[2], pw[3]);
                frag16 p16;
                if (CTG) {
                    p16 = D::mk(lo, hi2);
                } else {
                    const uint2 y = swap16_u2p((h == 0) ? hi2 : lo);
                    p16 = (h == 0) ? D::mk(lo, y) : D::mk(y, hi2);
                }
                const uint16_t* vbase = &smem.bf16.sV16[c * VSTR + mt * 16] + (CTG ? 8 * h : 0);
                #pragma unroll
                for (int g = 0; g < NKS; g += PF) {
                    frag16 vb[PF];
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        const uint16_t* vp = vbase + (g + j) * 16 * VSTR;
                        if (CTG) {
                            const uint4 u = *(const uint4*)vp;
                            vb[j] = D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                        } else {
                            vb[j] = D::mk(*(const uint2*)(vp + 4 * h),
                                          *(const uint2*)(vp + 8 + 4 * h));
                        }
                    }
                    if (SGB) sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) acc[g + j] = D::wmma(vb[j], p16, acc[g + j]);
                }
            }
        }
        if (BTS) {
            #pragma unroll
            for (int i = 0; i < NB; ++i) blk[i] = blkn[i];
        }
    }

    if (FUSED && used_splits == 1) {
        if (!live) return;
        const float lrow = l_i + swap16(l_i);
        const float inv  = (lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
        uint16_t* op = (uint16_t*)a.out
                     + ((size_t)(seq * a.q_len + qrow) * a.q_heads + qhead) * HEAD_DIM;
        const float scale_out = (lrow > 0.0f) ? (vdesc / lrow) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < NKS; ++dt) {
            uint32_t tw[4];
            if constexpr (PF16) {
                #pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    const uint32_t pk = DT16<1>::pk(acc[dt][e] * inv, acc[dt][e + 1] * inv);
                    const __fp16 h0 = __builtin_bit_cast(__fp16, (uint16_t)(pk & 0xFFFFu));
                    const __fp16 h1 = __builtin_bit_cast(__fp16, (uint16_t)(pk >> 16));
                    const float v0 = (lrow > 0.0f) ? ((lrow * (float)h0) * scale_out) : 0.0f;
                    const float v1 = (lrow > 0.0f) ? ((lrow * (float)h1) * scale_out) : 0.0f;
                    tw[e >> 1] = (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 8; e += 2)
                    tw[e >> 1] = (uint32_t)f32_to_bf16(acc[dt][e] * scale_out)
                               | ((uint32_t)f32_to_bf16(acc[dt][e + 1] * scale_out) << 16);
            }
            *(uint4*)(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
        }
        return;
    }

    if (live) {
        const float lrow = l_i + swap16(l_i);
        const int tok = seq * a.q_len + qrow;
        const size_t idx = (size_t)(tok * a.q_heads + qhead) * splits + sp;
        const size_t nrow = (size_t)a.num_seqs * a.q_len * a.q_heads * splits;
        if (PF16) {
            uint16_t* so = (uint16_t*)a.scratch;
            float* sm = (float*)(so + nrow * HEAD_DIM);
            float* sl = sm + nrow;
            uint16_t* op = so + idx * HEAD_DIM;
            const float inv = (lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < NKS; ++dt) {
                uint32_t tw[4];
                #pragma unroll
                for (int e = 0; e < 8; e += 2) tw[e >> 1] = DT16<1>::pk(acc[dt][e] * inv,
                                                                        acc[dt][e + 1] * inv);
                *(uint4*)(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
            }
            if (h == 0) { sm[idx] = m_ref; sl[idx] = lrow; }
        } else {
            float* so = (float*)a.scratch;
            float* sm = so + nrow * HEAD_DIM;
            float* sl = sm + nrow;
            float* op = so + idx * HEAD_DIM;
            #pragma unroll
            for (int dt = 0; dt < NKS; ++dt) *(v8f*)(op + dt * 16 + 8 * h) = acc[dt];
            if (h == 0) { sm[idx] = m_ref; sl[idx] = lrow; }
        }
    }
    if constexpr (FUSED) {
        r4d_agent_release_fence();
        if (LDSB) lds_barrier(); else __syncthreads();
        uint32_t* tk = g_r4d_split_tickets[ticket_slot];
        const int tile_id = seq * a.kv_heads + kvh;
        if (tid == 0) {
            const uint32_t old = r4d_ticket_inc(&tk[tile_id]);
            const bool last = (old == (uint32_t)(used_splits - 1));
            if (last) r4d_ticket_reset(&tk[tile_id]);
            smem.comb.is_last = last ? 1 : 0;
        }
        if (LDSB) lds_barrier(); else __syncthreads();
        if (!smem.comb.is_last) return;
        r4d_agent_acquire_fence();
        do_fused_combine();
    }
}

// Fallback merge kernel when grid tiles > kR4dFusedMaxTickets or splits > kR4dFusedDecodeMaxSplits.
template<int HEAD_DIM, int CHAINS, int PF16, int WIN = 0>
__global__ __launch_bounds__(HEAD_DIM)
void r4d_attn_splitkv_combine_kernel(const typename R4DKernelArgs<WIN != 0>::type a, int splits, int tile)
{
    extern __shared__ float sw[];
    __shared__ float red[HEAD_DIM];
    const int job = blockIdx.x, d = threadIdx.x;
    const int tok = job / a.q_heads, seq = tok / a.q_len;
    const int ctx = a.seqused_k[seq];
    if (ctx <= 0) { ((uint16_t*)a.out)[(size_t)job * HEAD_DIM + d] = 0; return; }
    const int qrow = tok - seq * a.q_len;
    int u;
    if constexpr (WIN) {
        u = r4d_win_decode_row_used(ctx, a.q_len, qrow, a.window, tile, splits);
    } else {
        const int rtps = r4d_attn_tps(ctx, tile, splits);
        u = (r4d_attn_tiles(ctx - a.q_len + 1 + qrow, tile) + rtps - 1) / rtps;
    }
    const size_t nrow = (size_t)a.num_seqs * a.q_len * a.q_heads * splits;
    const size_t base = (size_t)job * splits;

    const float* sm; const float* sl;
    if (PF16) { const uint16_t* so = (const uint16_t*)a.scratch;
                sm = (const float*)(so + nrow * HEAD_DIM); sl = sm + nrow; }
    else      { const float* so = (const float*)a.scratch;
                sm = so + nrow * HEAD_DIM; sl = sm + nrow; }

    float gmax = -INFINITY;
    for (int s = d; s < u; s += HEAD_DIM) gmax = fmaxf(gmax, sm[base + s]);
    red[d] = gmax; __syncthreads();
    for (int off = HEAD_DIM / 2; off; off >>= 1) {
        if (d < off) red[d] = fmaxf(red[d], red[d + off]);
        __syncthreads();
    }
    gmax = red[0]; __syncthreads();

    float tot = 0.0f;
    for (int s = d; s < u; s += HEAD_DIM) {
        const float mm = sm[base + s];
        float w = (mm <= -1.0e29f) ? 0.0f : ex2(mm - gmax);
        if (PF16) { w *= sl[base + s]; sw[s] = w; tot += w; }
        else      { sw[s] = w;         tot += w * sl[base + s]; }
    }
    red[d] = tot; __syncthreads();
    for (int off = HEAD_DIM / 2; off; off >>= 1) {
        if (d < off) red[d] += red[d + off];
        __syncthreads();
    }
    tot = red[0]; __syncthreads();

    float ch[CHAINS];
    #pragma unroll
    for (int i = 0; i < CHAINS; ++i) ch[i] = 0.0f;
    int s = 0;
    if (PF16) {
        const uint16_t* op = (const uint16_t*)a.scratch + base * HEAD_DIM + d;
        for (; s + CHAINS <= u; s += CHAINS) {
            #pragma unroll
            for (int i = 0; i < CHAINS; ++i)
                ch[i] = fmaf(sw[s + i], (float)__builtin_bit_cast(
                    __fp16, op[(size_t)(s + i) * HEAD_DIM]), ch[i]);
        }
        for (; s < u; ++s)
            ch[0] = fmaf(sw[s], (float)__builtin_bit_cast(__fp16, op[(size_t)s * HEAD_DIM]), ch[0]);
    } else {
        const float* op = (const float*)a.scratch + base * HEAD_DIM + d;
        for (; s + CHAINS <= u; s += CHAINS) {
            #pragma unroll
            for (int i = 0; i < CHAINS; ++i)
                ch[i] = fmaf(sw[s + i], op[(size_t)(s + i) * HEAD_DIM], ch[i]);
        }
        for (; s < u; ++s) ch[0] = fmaf(sw[s], op[(size_t)s * HEAD_DIM], ch[0]);
    }
    float av = 0.0f;
    #pragma unroll
    for (int i = 0; i < CHAINS; ++i) av += ch[i];

    const int kvh = (job % a.q_heads) / (a.q_heads / a.kv_heads);
    const float vd = a.v_descale ? a.v_descale[seq * a.kv_heads + kvh] : 1.0f;
    ((uint16_t*)a.out)[(size_t)job * HEAD_DIM + d] =
        f32_to_bf16(tot > 0.0f ? av * vd / tot : 0.0f);
}
