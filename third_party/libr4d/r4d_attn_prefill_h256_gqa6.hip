// R4D prefill (FlashAttention-4 for gfx1201). Transposed core: S^T = K.Q^T and O^T = V^T.P^T,
// one lane owns one query row (c = lane & 15, h = lane >> 4).
//
// Two families share this file:
//   1. Native FP8 E4M3FN WMMA (KVP == 0 && (OPT & O_FA4_FP8)):
//      - Per-row dynamic BF16 Q -> FP8 E4M3FN quantization in registers (scale folded into eff_scale_log2).
//      - Bank-conflict-free raw FP8 K and transposed V_T in LDS (half the LDS and 2x WMMA peak).
//      - FA4 FP8 online softmax: max_offset = 8.0 (2^8 = 256 < 448), hardware v_exp2f,
//        v_cvt_pk_fp8_f32 packing, and v_dot4_f32_fp8_fp8 unbiased quantized-P rowsum.
//      - Async K/V overlap + 32-key sub-tiles + 4-deep cross-boundary V ring buffer in GEMM2.
//      - Reverse causal Q-block scheduling when SPLIT == 0.
//   2. F16/BF16 WMMA (KVP == 1, bf16 KV):
//      - FA4 async K/V pipeline + 32-key sub-tiles + 2-deep cross-boundary V ring buffer,
//        per-row lazy reference-max softmax (DT16::GROW), and v_dot2_f32_f16 rowsum.
//
// Single-launch atomic-ticket fused Split-KV combine (SPLIT == 1 && FUSED == 1):
//   - Splits write unnormalised fp32 O partials + m + l into scratch, release-fence, increment
//     tickets[tile_id] at agent scope, and the last finishing split combines in fixed 4-chain index
//     order using an LDS union (zero extra LDS).
#include "r4d.h"
#include "r4d_attn_window.h"
#include "r4d_common.h"
#include "r4d_dt16.h"

#define O_F16     1
#define O_MSKIP   2
#define O_FOLDQ   8
#define O_CONTIG  512
#define O_PF2    1024
#define O_PF4    2048
#define O_PF8    3072
#define O_SGB    4096
#define O_DOT2  16384
#define O_BTS   262144
#define O_KWIDE 524288
#define O_GPREV 1048576
#define O_LDSB  2097152
#define O_FA4_FP8 4194304

template<class D, int FOLDQ, int F16>
__device__ __forceinline__ uint32_t r4d_qcvt(uint32_t w, float s) {
    if (!FOLDQ) return F16 ? D::from_bf16w(w) : w;
    return D::pk(__builtin_bit_cast(float, w << 16) * s,
                 __builtin_bit_cast(float, w & 0xffff0000u) * s);
}

__device__ __forceinline__ float r4d_bf16_lo_f32(uint32_t w) {
    return __builtin_bit_cast(float, w << 16);
}

__device__ __forceinline__ float r4d_bf16_hi_f32(uint32_t w) {
    return __builtin_bit_cast(float, w & 0xffff0000u);
}

__host__ __device__ __forceinline__ int r4d_prefill_tiles(int ctx, int tile) {
    return (ctx + tile - 1) / tile;
}

template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT, int SPLIT, int DSPLIT = 1,
         int WIN = 0, int EXT = 0, int FUSED = 0>
__global__ __launch_bounds__(NWARPS * 32)
void r4d_attn_prefill_kernel(const typename R4DKernelArgs<(WIN || EXT) != 0>::type a, int splits,
                             int ticket_slot = 0)
{
    constexpr int F16     = (OPT & O_F16)   ? 1 : 0;
    constexpr int MSKIP   = (OPT & O_MSKIP) ? 1 : 0;
    constexpr int FOLDQ   = (OPT & O_FOLDQ) ? 1 : 0;
    constexpr int CTG     = (OPT & O_CONTIG) ? 1 : 0;
    constexpr int PF      = 1 << ((OPT >> 10) & 3);
    constexpr int SGB     = (OPT & O_SGB) ? 1 : 0;
    constexpr int DOT2    = ((OPT & O_DOT2) && (OPT & O_F16)) ? 1 : 0;
    constexpr int BTS     = (OPT & O_BTS)   ? 1 : 0;
    constexpr int LDSB    = (OPT & O_LDSB)  ? 1 : 0;
    constexpr int KWIDE   = (OPT & O_KWIDE) ? 1 : 0;
    constexpr int FA4_FP8 = (KVP == 0 && (OPT & O_FA4_FP8)) ? 1 : 0;

    typedef DT16<F16> D;
    typedef typename D::frag frag16;

    constexpr int ROWS    = NWARPS * 16;
    constexpr int BLOCK_Q = ROWS / GQA;
    constexpr int NKS     = HEAD_DIM / 16;
    constexpr int NKD     = NKS / DSPLIT;
    constexpr int PFV     = PF < NKD ? PF : NKD;
    constexpr int N_SUB   = (TILE >= 32 && TILE % 32 == 0) ? (TILE / 32) : 1;
    constexpr int K_SUB_N = TILE / N_SUB;
    constexpr int MT_SUB  = K_SUB_N / 16;
    constexpr int KSTR    = HEAD_DIM + (CTG ? 8 : 4);
    constexpr int VSTR    = TILE + (CTG ? 8 : 4);
    constexpr int KSTR8   = HEAD_DIM + 8;
    constexpr int VSTR8   = TILE + 8;
    constexpr int HD_V    = HEAD_DIM / DSPLIT;
    constexpr int NTHR    = NWARPS * 32;
    constexpr int NB      = TILE / BS;
    constexpr int KEL     = KWIDE ? 16 : 8;
    constexpr int KITEMS  = TILE * (HEAD_DIM / KEL);
    constexpr int KPASS   = (KITEMS + NTHR - 1) / NTHR;
    constexpr int KREGS   = KPASS * (KVP ? 2 : 1);
    constexpr int DGA     = HEAD_DIM / (KVP ? 32 : 64);
    constexpr int DGW     = DGA / DSPLIT;
    constexpr int NTR     = (TILE / 8) * DGW;
    constexpr int VREGS   = (NTR + NWARPS - 1) / NWARPS;
    constexpr float PSHIFT = D::SHIFT;
    constexpr float PGROW  = D::GROW;

    // FA4 FP8 staging geometry (16-byte K chunks, 8x16-byte load_tr_b128 V chunks).
    constexpr int KITEMS8 = TILE * (HEAD_DIM / 16);
    constexpr int KPASS8  = (KITEMS8 + NTHR - 1) / NTHR;
    constexpr int NKG8    = TILE / 8;
    constexpr int NDG8    = HD_V / 16;
    constexpr int NTR8    = NKG8 * NDG8;
    constexpr int LGRP8   = NWARPS * 4;
    constexpr int VPASS8  = (NTR8 + LGRP8 - 1) / LGRP8;
    constexpr int Q_IN_LDS   = (FA4_FP8 && HEAD_DIM >= 256 && DSPLIT == 1) ? 1 : 0;
    constexpr int KV_SHARED8 = (Q_IN_LDS && N_SUB == 1) ? 1 : 0;
    constexpr int KV8_BYTES  = (TILE * KSTR8 > HD_V * VSTR8) ? (TILE * KSTR8) : (HD_V * VSTR8);

    static_assert(FA4_FP8 || !KWIDE || KITEMS % NTHR == 0, "the wide K fetch covers the tile in whole passes");
    static_assert(!FA4_FP8 || (TILE >= 32 && TILE % 32 == 0), "FA4 FP8 requires TILE to be a multiple of 32");
    static_assert(!FA4_FP8 || (HEAD_DIM % 16 == 0 && HD_V % 16 == 0), "FA4 FP8 requires 16-aligned head dims");
    static_assert(ROWS % GQA == 0, "NWARPS * 16 must be a multiple of GQA");
    static_assert(DSPLIT == 1 || SPLIT == 0, "DSPLIT is a variant of the unsplit kernel only");
    static_assert(!(WIN || EXT) || (SPLIT == 0 && DSPLIT == 1), "WIN / EXT are the plain kernel only");
    static_assert(DGW * DSPLIT == DGA && NKD * DSPLIT == NKS && NKD % PFV == 0,
                  "DSPLIT divides the head into whole V d-groups");
    static_assert(!FUSED || SPLIT == 1, "FUSED combine requires SPLIT == 1");

    __shared__ alignas(16) union {
        struct {
            uint8_t sKV8[FA4_FP8 ? (KV_SHARED8 ? KV8_BYTES : (TILE * KSTR8 + HD_V * VSTR8)) : 1];
            uint2 sQ8[Q_IN_LDS ? (NWARPS * NKS * 32) : 1];
        } fp8;
        struct {
            uint16_t sK[!FA4_FP8 ? TILE * KSTR : 1];
            uint16_t sV16[!FA4_FP8 ? HD_V * VSTR : 1];
        } bf16;
        struct {
            float sw[NWARPS][kR4dFusedPrefillMaxSplits];
            int is_last;
        } comb;
    } smem;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = lane & 15, h = lane >> 4;

    int qb, ds = 0, sp = 0;
    if (SPLIT) {
        qb = (int)blockIdx.x / splits;
        sp = (int)blockIdx.x - qb * splits;
    } else {
        const int qb_raw = (int)blockIdx.x / DSPLIT;
        ds = (DSPLIT > 1) ? (int)blockIdx.x - qb_raw * DSPLIT : 0;
        const int num_qb = (a.q_len + BLOCK_Q - 1) / BLOCK_Q;
        // Reverse causal Q-block scheduling: launch long tail blocks first to reduce wave tail imbalance.
        qb = num_qb - 1 - qb_raw;
    }
    const int kvh = blockIdx.y, seq = blockIdx.z;
    const int ctx = a.seqused_k[seq];
    const int live_q = max(0, min(BLOCK_Q, a.q_len - qb * BLOCK_Q));
    const int live_rows = live_q * GQA;

    if (ctx <= 0) {
        if (FUSED && sp == 0) {
            for (int r = tid; r < live_rows * (HEAD_DIM / 2); r += NTHR) {
                const int row_i = r / (HEAD_DIM / 2);
                const int d2 = r - row_i * (HEAD_DIM / 2);
                const int qi = row_i / GQA, hi = row_i - qi * GQA;
                const int qpos = qb * BLOCK_Q + qi, qhead = kvh * GQA + hi;
                uint32_t* op = (uint32_t*)((uint16_t*)a.out + ((size_t)(seq * a.q_len + qpos) * a.q_heads + qhead) * HEAD_DIM);
                op[d2] = 0u;
            }
        }
        return;
    }

    const int row = warp * 16 + c;
    const int qi = row / GQA, hi = row - qi * GQA;
    const int qpos = qb * BLOCK_Q + qi;
    const bool live = (qpos < a.q_len);
    const int qrow = live ? qpos : (a.q_len - 1);
    const int qhead = kvh * GQA + hi;

    const int* __restrict__ bt = a.block_table + (size_t)seq * a.max_blocks;
    const float kdesc = a.k_descale ? a.k_descale[seq * a.kv_heads + kvh] : 1.0f;
    const float vdesc = a.v_descale ? a.v_descale[seq * a.kv_heads + kvh] : 1.0f;

    const int qabs = ctx - a.q_len + qpos;
    int klimit = qabs;
    int klow = 0;
    if constexpr (WIN) klow = qabs - a.window + 1;
    if constexpr (EXT) {
        if (live && a.klimit_ext != nullptr) {
            const int e = a.klimit_ext[(size_t)seq * a.q_len + qpos];
            klimit = min(r4d_win_khigh(qabs, e), ctx - 1);
        }
    }

    const int qmax_cta = min(qb * BLOCK_Q + BLOCK_Q - 1, a.q_len - 1);
    int klimit_cta = ctx - a.q_len + qmax_cta;
    if constexpr (EXT) {
        if (a.klimit_ext != nullptr)
            klimit_cta = r4d_win_khigh(klimit_cta, a.klimit_ext[(size_t)seq * a.q_len + qmax_cta]);
    }
    const int kvis_cta = max(0, min(klimit_cta + 1, ctx));
    const int ntiles = (kvis_cta + TILE - 1) / TILE;
    int t_lo = 0, t_hi = ntiles;
    int tps = ntiles;
    int used_splits = 1;
    if constexpr (WIN) t_lo = r4d_win_first_tile(ctx - a.q_len + qb * BLOCK_Q, a.window, TILE);
    if (SPLIT) {
        tps = (r4d_prefill_tiles(ctx, TILE) + splits - 1) / splits;
        used_splits = (ntiles <= 0) ? 0 : min(splits, (ntiles + tps - 1) / tps);
        if (used_splits <= 0) {
            if (FUSED && sp == 0) {
                for (int r = tid; r < live_rows * (HEAD_DIM / 2); r += NTHR) {
                    const int row_i = r / (HEAD_DIM / 2);
                    const int d2 = r - row_i * (HEAD_DIM / 2);
                    const int qi_z = row_i / GQA, hi_z = row_i - qi_z * GQA;
                    const int qpos_z = qb * BLOCK_Q + qi_z, qhead_z = kvh * GQA + hi_z;
                    uint32_t* op = (uint32_t*)((uint16_t*)a.out + ((size_t)(seq * a.q_len + qpos_z) * a.q_heads + qhead_z) * HEAD_DIM);
                    op[d2] = 0u;
                }
            }
            return;
        }
        if (sp >= used_splits) return;
        t_lo = sp * tps;
        t_hi = min(t_lo + tps, ntiles);
        if (t_lo >= t_hi) return;
    }

    auto do_fused_combine = [&]() {
        const size_t nrow = (size_t)a.num_seqs * a.q_len * a.q_heads * splits;
        const float* so = (const float*)a.scratch;
        const float* sm = so + nrow * HEAD_DIM;
        const float* sl = sm + nrow;
        for (int r = warp; r < live_rows; r += NWARPS) {
            const int qi_r = r / GQA, hi_r = r - qi_r * GQA;
            const int qpos_r = qb * BLOCK_Q + qi_r;
            const int qhead_r = kvh * GQA + hi_r;
            const int tok_r = seq * a.q_len + qpos_r;
            const int job_r = tok_r * a.q_heads + qhead_r;
            const int n_vis = ctx - a.q_len + 1 + qpos_r;
            const int u = (n_vis <= 0) ? 0 : min(used_splits, (r4d_prefill_tiles(n_vis, TILE) + tps - 1) / tps);
            const size_t base = (size_t)job_r * splits;

            float gmax = -INFINITY;
            for (int s = lane; s < u; s += 32) gmax = fmaxf(gmax, sm[base + s]);
            for (int mask = 16; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor(gmax, mask, 32));

            float tot = 0.0f;
            for (int s = lane; s < u; s += 32) {
                const float mm = sm[base + s];
                const float w = (mm <= -1.0e29f) ? 0.0f : ex2(mm - gmax);
                smem.comb.sw[warp][s] = w;
                tot += w * sl[base + s];
            }
            for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor(tot, mask, 32);
            __syncwarp();

            const float* op_base = so + base * HEAD_DIM;
            uint16_t* outp = (uint16_t*)a.out + (size_t)job_r * HEAD_DIM;
            const float scale_out = (tot > 0.0f) ? (vdesc / tot) : 0.0f;
            #pragma unroll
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
                const float av = (ch0 + ch1) + (ch2 + ch3);
                outp[d] = f32_to_bf16(av * scale_out);
            }
        }
    };

    if constexpr (FA4_FP8) {
        // ---- Native FA4 FP8 E4M3FN prefill core ------------------------------------------------
        uint8_t* const sK8 = smem.fp8.sKV8;
        uint8_t* const sV8 = KV_SHARED8 ? smem.fp8.sKV8 : (smem.fp8.sKV8 + TILE * KSTR8);
        const uint16_t* qp = (const uint16_t*)a.q
                           + ((size_t)(seq * a.q_len + qrow) * a.q_heads + qhead) * HEAD_DIM;
        v2i qf[Q_IN_LDS ? 1 : NKS];
        float q_max = 0.0f;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            q_max = fmaxf(q_max, fabsf(r4d_bf16_lo_f32(u.x)));
            q_max = fmaxf(q_max, fabsf(r4d_bf16_hi_f32(u.x)));
            q_max = fmaxf(q_max, fabsf(r4d_bf16_lo_f32(u.y)));
            q_max = fmaxf(q_max, fabsf(r4d_bf16_hi_f32(u.y)));
            q_max = fmaxf(q_max, fabsf(r4d_bf16_lo_f32(u.z)));
            q_max = fmaxf(q_max, fabsf(r4d_bf16_hi_f32(u.z)));
            q_max = fmaxf(q_max, fabsf(r4d_bf16_lo_f32(u.w)));
            q_max = fmaxf(q_max, fabsf(r4d_bf16_hi_f32(u.w)));
        }
        q_max = fmaxf(q_max, swap16(q_max));
        const float q_scale = fmaxf(q_max, 1e-12f) * (1.0f / 448.0f);
        const float q_inv   = (q_max > 0.0f) ? (448.0f / q_max) : 0.0f;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            const uint32_t w0 = r4d_pack4_fp8(
                r4d_bf16_lo_f32(u.x) * q_inv, r4d_bf16_hi_f32(u.x) * q_inv,
                r4d_bf16_lo_f32(u.y) * q_inv, r4d_bf16_hi_f32(u.y) * q_inv);
            const uint32_t w1 = r4d_pack4_fp8(
                r4d_bf16_lo_f32(u.z) * q_inv, r4d_bf16_hi_f32(u.z) * q_inv,
                r4d_bf16_lo_f32(u.w) * q_inv, r4d_bf16_hi_f32(u.w) * q_inv);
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
        v8f acc[NKD];
        #pragma unroll
        for (int t = 0; t < NKD; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

        const int lgi8 = tid >> 3, vj8 = tid & 7;
        uint4 kreg8[KPASS8], vreg8[VPASS8];

        auto fetchK8 = [&](int k0, const int* blks) {
            #pragma unroll
            for (int p = 0; p < KPASS8; ++p) {
                const int i = tid + p * NTHR;
                if (KITEMS8 % NTHR == 0 || i < KITEMS8) {
                    const int key = i / (HEAD_DIM / 16);
                    const int ch  = i - key * (HEAD_DIM / 16);
                    const int kk  = min(k0 + key, ctx - 1);
                    const int blk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                    const size_t o = (size_t)blk * a.kv_block_stride
                                   + (size_t)kvh * a.kv_head_stride + (size_t)(kk % BS) * (2 * HEAD_DIM);
                    kreg8[p] = *(const uint4*)((const uint8_t*)a.kv + o + ch * 16);
                }
            }
        };

        auto storeK8 = [&]() {
            #pragma unroll
            for (int p = 0; p < KPASS8; ++p) {
                const int i = tid + p * NTHR;
                if (KITEMS8 % NTHR == 0 || i < KITEMS8) {
                    const int key = i / (HEAD_DIM / 16);
                    const int ch  = i - key * (HEAD_DIM / 16);
                    const uint4 r = kreg8[p];
                    uint8_t* kd = &sK8[key * KSTR8 + ch * 16];
                    *(uint2*)(kd + 0) = make_uint2(r.x, r.y);
                    *(uint2*)(kd + 8) = make_uint2(r.z, r.w);
                }
            }
        };

        auto fetchV8 = [&](int k0, const int* blks) {
            #pragma unroll
            for (int r = 0; r < VPASS8; ++r) {
                const int u = lgi8 + r * LGRP8;
                if (NTR8 % LGRP8 == 0 || u < NTR8) {
                    const int dg  = u / NKG8;
                    const int kg  = u - dg * NKG8;
                    const int kk  = min(k0 + kg * 8 + vj8, ctx - 1);
                    const int d0  = ds * HD_V + dg * 16;
                    const int blk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                    const size_t o = (size_t)blk * a.kv_block_stride
                                   + (size_t)kvh * a.kv_head_stride
                                   + (size_t)(kk % BS) * (2 * HEAD_DIM) + HEAD_DIM + d0;
                    vreg8[r] = __builtin_bit_cast(uint4, load_tr_b128((const uint8_t*)a.kv + o));
                }
            }
        };

        auto storeV8 = [&]() {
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
                    *(uint2*)&sV8[(d0 + 2 * vj8)     * VSTR8 + kg * 8] = lo;
                    *(uint2*)&sV8[(d0 + 2 * vj8 + 1) * VSTR8 + kg * 8] = hi;
                }
            }
        };

        int blk[NB];
        if (BTS) {
            #pragma unroll
            for (int i = 0; i < NB; ++i) blk[i] = bt[t_lo * NB + i];
        }
        fetchK8(t_lo * TILE, blk);

        for (int ti = t_lo; ti < t_hi; ++ti) {
            const int k0 = ti * TILE;
            int blkn[NB];
            if (BTS && ti + 1 < t_hi) {
                const int tb = (ti + 1) * NB;
                #pragma unroll
                for (int i = 0; i < NB; ++i) blkn[i] = bt[tb + i];
            }
            storeK8();
            fetchV8(k0, blk);
            if (LDSB) lds_barrier(); else __syncthreads();

            #pragma unroll 1
            for (int st = 0; st < N_SUB; ++st) {
                const int ksub = k0 + st * 32;
                const uint8_t* kbase0 = &sK8[(st * 32 + c) * KSTR8 + 8 * h];
                const uint8_t* kbase1 = &sK8[(st * 32 + 16 + c) * KSTR8 + 8 * h];

                v8f s0 = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
                v8f s1 = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
                auto load_k8_frag = [&](const uint8_t* p) -> v2i {
                    const uint2 u = *(const uint2*)p;
                    return v2i{(int)u.x, (int)u.y};
                };
                v2i cur_k0 = load_k8_frag(kbase0);
                v2i cur_k1 = load_k8_frag(kbase1);
                #pragma unroll
                for (int ks = 0; ks < NKS; ++ks) {
                    v2i nxt_k0, nxt_k1;
                    if (ks + 1 < NKS) {
                        nxt_k0 = load_k8_frag(kbase0 + 16 * (ks + 1));
                        nxt_k1 = load_k8_frag(kbase1 + 16 * (ks + 1));
                    }
                    const v2i qv = load_qf(ks);
                    s0 = r4d_wmma_fp8(cur_k0, qv, s0);
                    s1 = r4d_wmma_fp8(cur_k1, qv, s1);
                    if (SGB) sched_barrier();
                    if (ks + 1 < NKS) {
                        cur_k0 = nxt_k0;
                        cur_k1 = nxt_k1;
                    }
                }

                float sc0[8], sc1[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sc0[e] = s0[e] * eff_scale_log2;
                    sc1[e] = s1[e] * eff_scale_log2;
                }
                const int kb0 = ksub + 8 * h;
                const int kb1 = ksub + 16 + 8 * h;
                if (!MSKIP || wave_any(kb1 + 7 > klimit) || (WIN && wave_any(kb0 < klow))) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sc0[e] = (kb0 + e <= klimit && (!WIN || kb0 + e >= klow)) ? sc0[e] : -1.0e30f;
                        sc1[e] = (kb1 + e <= klimit && (!WIN || kb1 + e >= klow)) ? sc1[e] : -1.0e30f;
                    }
                }

                float smax = sc0[0];
                #pragma unroll
                for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc0[e]);
                #pragma unroll
                for (int e = 0; e < 8; ++e) smax = fmaxf(smax, sc1[e]);
                const float rmax  = fmaxf(smax, swap16(smax));
                const float m_new = fmaxf(m_run, rmax);
                const bool row_active = (m_new > -1.0e29f);

                float corr = 1.0f;
                v2i p_frag0 = {0, 0}, p_frag1 = {0, 0};
                if (row_active) {
                    const bool was_empty = (m_run <= -1.0e29f);
                    corr = was_empty ? 0.0f : ex2(m_run - m_new);
                    const float neg_m_lifted = kR4dFp8MaxOffset - m_new;

                    const uint32_t p0_lo = r4d_pack4_fp8(
                        ex2(sc0[0] + neg_m_lifted), ex2(sc0[1] + neg_m_lifted),
                        ex2(sc0[2] + neg_m_lifted), ex2(sc0[3] + neg_m_lifted));
                    const uint32_t p0_hi = r4d_pack4_fp8(
                        ex2(sc0[4] + neg_m_lifted), ex2(sc0[5] + neg_m_lifted),
                        ex2(sc0[6] + neg_m_lifted), ex2(sc0[7] + neg_m_lifted));
                    const uint32_t p1_lo = r4d_pack4_fp8(
                        ex2(sc1[0] + neg_m_lifted), ex2(sc1[1] + neg_m_lifted),
                        ex2(sc1[2] + neg_m_lifted), ex2(sc1[3] + neg_m_lifted));
                    const uint32_t p1_hi = r4d_pack4_fp8(
                        ex2(sc1[4] + neg_m_lifted), ex2(sc1[5] + neg_m_lifted),
                        ex2(sc1[6] + neg_m_lifted), ex2(sc1[7] + neg_m_lifted));
                    float lsum = r4d_dot4_fp8(p0_lo, kR4dFp8Ones4, 0.0f);
                    lsum = r4d_dot4_fp8(p0_hi, kR4dFp8Ones4, lsum);
                    lsum = r4d_dot4_fp8(p1_lo, kR4dFp8Ones4, lsum);
                    lsum = r4d_dot4_fp8(p1_hi, kR4dFp8Ones4, lsum);

                    p_frag0 = v2i{(int)p0_lo, (int)p0_hi};
                    p_frag1 = v2i{(int)p1_lo, (int)p1_hi};
                    m_run = m_new;
                    l_i = corr * l_i + lsum;
                }

                if (st == 0) {
                    if constexpr (KV_SHARED8) {
                        if (LDSB) lds_barrier(); else __syncthreads();
                    }
                    storeV8();
                }
                if (st == N_SUB - 1 && ti + 1 < t_hi) fetchK8(k0 + TILE, blkn);

                if (wave_any(corr != 1.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < NKD; ++dt) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[dt][e] *= corr;
                    }
                }

                if (st == 0) {
                    if (LDSB) lds_barrier(); else __syncthreads();
                }

                const uint8_t* vbase = &sV8[c * VSTR8 + st * 32 + 8 * h];
                auto load_v8_frag = [&](int pks, int dt) -> v2i {
                    const uint2 u = *(const uint2*)(vbase + dt * 16 * VSTR8 + pks * 16);
                    return v2i{(int)u.x, (int)u.y};
                };
                constexpr int TOTAL_STEPS = 2 * NKD;
                constexpr int PREF_DEPTH  = (HEAD_DIM >= 256 && DSPLIT == 1) ? 2 : ((TOTAL_STEPS < 4) ? TOTAL_STEPS : 4);
                v2i v_ring[PREF_DEPTH];
                #pragma unroll
                for (int i = 0; i < PREF_DEPTH; ++i) {
                    v_ring[i] = load_v8_frag(i / NKD, i % NKD);
                }
                #pragma unroll
                for (int i = 0; i < TOTAL_STEPS; ++i) {
                    const int pks = i / NKD;
                    const int dt  = i - pks * NKD;
                    acc[dt] = r4d_wmma_fp8(v_ring[i % PREF_DEPTH], pks ? p_frag1 : p_frag0, acc[dt]);
                    if (i + PREF_DEPTH < TOTAL_STEPS) {
                        const int ni   = i + PREF_DEPTH;
                        const int npks = ni / NKD;
                        const int ndt  = ni - npks * NKD;
                        v_ring[i % PREF_DEPTH] = load_v8_frag(npks, ndt);
                    }
                    if (SGB && ((i & 1) == 1 || i + 1 == TOTAL_STEPS)) sched_barrier();
                }
            }

            if (ti + 1 < t_hi) {
                if (LDSB) lds_barrier(); else __syncthreads();
                if (BTS) {
                    #pragma unroll
                    for (int i = 0; i < NB; ++i) blk[i] = blkn[i];
                }
            }
        }

        if (SPLIT && used_splits > 1) {
            if (live) {
                const float lrow = l_i + swap16(l_i);
                const int tok = seq * a.q_len + qpos;
                const size_t idx  = ((size_t)tok * a.q_heads + qhead) * splits + sp;
                const size_t nrow = (size_t)a.num_seqs * a.q_len * a.q_heads * splits;
                float* so = (float*)a.scratch;
                float* sm = so + nrow * HEAD_DIM;
                float* sl = sm + nrow;
                float* op = so + idx * HEAD_DIM;
                #pragma unroll
                for (int dt = 0; dt < NKD; ++dt) *(v8f*)(op + dt * 16 + 8 * h) = acc[dt];
                if (h == 0) { sm[idx] = m_run; sl[idx] = lrow; }
            }
            if constexpr (FUSED) {
                r4d_agent_release_fence();
                if (LDSB) lds_barrier(); else __syncthreads();
                uint32_t* tk = g_r4d_split_tickets[ticket_slot];
                const int q_blocks = (a.q_len + BLOCK_Q - 1) / BLOCK_Q;
                const int tile_id  = (seq * a.kv_heads + kvh) * q_blocks + qb;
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

        if (!live) return;
        const float lrow = l_i + swap16(l_i);
        const float inv  = (lrow > 0.0f) ? (vdesc / lrow) : 0.0f;
        uint16_t* op = (uint16_t*)a.out
                     + ((size_t)(seq * a.q_len + qpos) * a.q_heads + qhead) * HEAD_DIM + ds * NKD * 16;
        #pragma unroll
        for (int dt = 0; dt < NKD; ++dt) {
            uint32_t tw[4];
            #pragma unroll
            for (int e = 0; e < 8; e += 2)
                tw[e >> 1] = (uint32_t)f32_to_bf16(acc[dt][e] * inv)
                           | ((uint32_t)f32_to_bf16(acc[dt][e + 1] * inv) << 16);
            *(uint4*)(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
        }
        return;
    }

    // ---- FA4 BF16/F16 prefill core (KVP == 1, or legacy KVP == 0) -------------------------------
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
    v8f acc[NKD];
    #pragma unroll
    for (int t = 0; t < NKD; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

    const int vg = lane >> 3, vj = lane & 7;
    uint4 kreg[KREGS], vreg[VREGS];

    auto fetchK = [&](int k0, const int* blks) {
        #pragma unroll
        for (int p = 0; p < KPASS; ++p) {
            const int i = tid + p * NTHR;
            if (KITEMS % NTHR == 0 || i < KITEMS) {
                const int key = KWIDE ? (2 * (i >> 5) + (i & 1)) : (i / (HEAD_DIM / KEL));
                const int ch  = KWIDE ? ((i & 31) >> 1) : (i - key * (HEAD_DIM / KEL));
                if (KWIDE && key >= TILE) continue;
                const int kk  = min(k0 + key, ctx - 1);
                const int blk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                const size_t o = (size_t)blk * a.kv_block_stride
                               + (size_t)kvh * a.kv_head_stride + (size_t)(kk % BS) * (2 * HEAD_DIM);
                if (KVP) {
                    const uint16_t* g = (const uint16_t*)a.kv + o + ch * KEL;
                    #pragma unroll
                    for (int q = 0; q < (KVP ? (KEL / 8) : 1); ++q)
                        kreg[p * (KEL / 8) + q] = *(const uint4*)(g + 8 * q);
                } else if (KWIDE) {
                    kreg[p] = *(const uint4*)((const uint8_t*)a.kv + o + ch * 16);
                } else {
                    const uint2 r = *(const uint2*)((const uint8_t*)a.kv + o + ch * 8);
                    kreg[p] = make_uint4(r.x, r.y, 0, 0);
                }
            }
        }
    };

    auto fetchV = [&](int k0, const int* blks) {
        #pragma unroll
        for (int r = 0; r < VREGS; ++r) {
            const int idx = warp + r * NWARPS;
            if (NTR % NWARPS == 0 || idx < NTR) {
                const int kg = idx / DGW, dg = ds * DGW + (idx - kg * DGW);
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

    auto storeK = [&]() {
        #pragma unroll
        for (int p = 0; p < KPASS; ++p) {
            const int i = tid + p * NTHR;
            if (KITEMS % NTHR == 0 || i < KITEMS) {
                const int key = KWIDE ? (2 * (i >> 5) + (i & 1)) : (i / (HEAD_DIM / KEL));
                const int ch  = KWIDE ? ((i & 31) >> 1) : (i - key * (HEAD_DIM / KEL));
                if (KWIDE && key >= TILE) continue;
                uint16_t* kd = &smem.bf16.sK[key * KSTR + ch * KEL];
                #pragma unroll
                for (int q = 0; q < KEL / 8; ++q) {
                    uint32_t w4[4];
                    if (KVP) {
                        const uint4 r = kreg[p * (KEL / 8) + q];
                        w4[0] = D::from_bf16w(r.x); w4[1] = D::from_bf16w(r.y);
                        w4[2] = D::from_bf16w(r.z); w4[3] = D::from_bf16w(r.w);
                    } else {
                        const uint4 r = kreg[p];
                        fp8x8_to_16x4w<D>(q ? make_uint2(r.z, r.w) : make_uint2(r.x, r.y), w4);
                    }
                    *(uint2*)(kd + 8 * q)     = make_uint2(w4[0], w4[1]);
                    *(uint2*)(kd + 8 * q + 4) = make_uint2(w4[2], w4[3]);
                }
            }
        }
    };

    auto storeV = [&]() {
        #pragma unroll
        for (int r = 0; r < VREGS; ++r) {
            const int idx = warp + r * NWARPS;
            if (NTR % NWARPS == 0 || idx < NTR) {
                const int kg = idx / DGW, dg = idx - kg * DGW;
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
    fetchK(t_lo * TILE, blk);

    for (int ti = t_lo; ti < t_hi; ++ti) {
        const int k0 = ti * TILE;
        int blkn[NB];
        if (BTS && ti + 1 < t_hi) {
            const int tb = (ti + 1) * NB;
            #pragma unroll
            for (int i = 0; i < NB; ++i) blkn[i] = bt[tb + i];
        }
        storeK();
        fetchV(k0, blk);
        if (LDSB) lds_barrier(); else __syncthreads();

        constexpr int F16_N_SUB   = (KVP == 0) ? (TILE / 16) : N_SUB;
        constexpr int F16_K_SUB_N = TILE / F16_N_SUB;
        constexpr int F16_MT_SUB  = F16_K_SUB_N / 16;

        #pragma unroll 1
        for (int st = 0; st < F16_N_SUB; ++st) {
            const int ksub = k0 + st * F16_K_SUB_N;
            auto load_k16 = [&](int mt_local, int t_ks) -> frag16 {
                const uint16_t* kp = &smem.bf16.sK[(st * F16_K_SUB_N + mt_local * 16 + c) * KSTR] + 16 * t_ks;
                if (CTG) {
                    const uint4 u = *(const uint4*)(kp + 8 * h);
                    return D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                }
                return D::mk(*(const uint2*)(kp + 4 * h), *(const uint2*)(kp + 8 + 4 * h));
            };

            v8f s_sub[F16_MT_SUB];
            #pragma unroll
            for (int m = 0; m < F16_MT_SUB; ++m) s_sub[m] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

            if constexpr (CTG && F16_MT_SUB == 2) {
                frag16 cur0 = load_k16(0, 0), cur1 = load_k16(1, 0);
                #pragma unroll
                for (int ks = 0; ks < NKS; ++ks) {
                    frag16 nxt0, nxt1;
                    if (ks + 1 < NKS) {
                        nxt0 = load_k16(0, ks + 1);
                        nxt1 = load_k16(1, ks + 1);
                    }
                    s_sub[0] = D::wmma(cur0, qf[ks], s_sub[0]);
                    s_sub[1] = D::wmma(cur1, qf[ks], s_sub[1]);
                    if (SGB) sched_barrier();
                    if (ks + 1 < NKS) { cur0 = nxt0; cur1 = nxt1; }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < F16_MT_SUB; ++m) {
                    #pragma unroll
                    for (int g = 0; g < NKS; g += PF) {
                        frag16 kb[PF];
                        #pragma unroll
                        for (int j = 0; j < PF; ++j) kb[j] = load_k16(m, g + j);
                        if (SGB) sched_barrier();
                        #pragma unroll
                        for (int j = 0; j < PF; ++j) s_sub[m] = D::wmma(kb[j], qf[g + j], s_sub[m]);
                    }
                }
            }

            float sc[F16_MT_SUB][8];
            #pragma unroll
            for (int m = 0; m < F16_MT_SUB; ++m) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) sc[m][e] = FOLDQ ? s_sub[m][e] : s_sub[m][e] * mul;
            }
            const int kb_lo = ksub + 8 * h;
            const int kb_hi = ksub + (F16_MT_SUB - 1) * 16 + 8 * h;
            if (!MSKIP || wave_any(kb_hi + 7 > klimit) || (WIN && wave_any(kb_lo < klow))) {
                #pragma unroll
                for (int m = 0; m < F16_MT_SUB; ++m) {
                    const int kbase = ksub + m * 16 + 8 * h;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        sc[m][e] = (kbase + e <= klimit && (!WIN || kbase + e >= klow)) ? sc[m][e] : -INFINITY;
                }
            }

            float smax = sc[0][0];
            #pragma unroll
            for (int m = 0; m < F16_MT_SUB; ++m) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) smax = fmaxf(smax, sc[m][e]);
            }
            const uint32_t grows = (uint32_t)wave_any(smax > m_ref + PGROW);
            float alpha = 1.0f;
            if (grows) {
                const bool  grow = ((grows | (grows >> 16)) >> c) & 1u;
                const float rmax = fmaxf(smax, swap16(smax));
                const float mnew = grow ? fmaxf(fmaxf(m_ref, rmax), -3.0e38f) : m_ref;
                alpha = grow ? ex2(m_ref - mnew) : 1.0f;
                l_i *= alpha;
                m_ref = mnew;
                off   = PSHIFT - mnew;
            }

            frag16 p16_arr[F16_MT_SUB];
            #pragma unroll
            for (int m = 0; m < F16_MT_SUB; ++m) {
                float pf[8], lsum = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p = ex2(sc[m][e] + off);
                    pf[e] = p;
                    if (!DOT2) lsum += p;
                }
                if (!DOT2) l_i += lsum;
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
                if (CTG) {
                    p16_arr[m] = D::mk(lo, hi2);
                } else {
                    const uint2 y = swap16_u2p((h == 0) ? hi2 : lo);
                    p16_arr[m] = (h == 0) ? D::mk(lo, y) : D::mk(y, hi2);
                }
            }

            if (st == 0) storeV();
            if (st == F16_N_SUB - 1 && ti + 1 < t_hi) fetchK(k0 + TILE, blkn);

            if (grows && wave_any(alpha != 1.0f)) {
                #pragma unroll
                for (int dt = 0; dt < NKD; ++dt) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                }
            }

            if (st == 0) {
                if (LDSB) lds_barrier(); else __syncthreads();
            }

            const uint16_t* vbase = &smem.bf16.sV16[c * VSTR + st * F16_K_SUB_N] + (CTG ? 8 * h : 0);
            auto load_v16 = [&](int pks, int dt) -> frag16 {
                const uint16_t* vp = vbase + dt * 16 * VSTR + pks * 16;
                if (CTG) {
                    const uint4 u = *(const uint4*)vp;
                    return D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                }
                return D::mk(*(const uint2*)(vp + 4 * h), *(const uint2*)(vp + 8 + 4 * h));
            };
            constexpr int TOTAL_STEPS = F16_MT_SUB * NKD;
            constexpr int PREF_DEPTH  = (TOTAL_STEPS < 2) ? TOTAL_STEPS : 2;
            frag16 v_ring[PREF_DEPTH];
            #pragma unroll
            for (int i = 0; i < PREF_DEPTH; ++i) v_ring[i] = load_v16(i / NKD, i % NKD);
            #pragma unroll
            for (int i = 0; i < TOTAL_STEPS; ++i) {
                const int pks = i / NKD;
                const int dt  = i - pks * NKD;
                acc[dt] = D::wmma(v_ring[i % PREF_DEPTH], p16_arr[pks], acc[dt]);
                if (i + PREF_DEPTH < TOTAL_STEPS) {
                    const int ni = i + PREF_DEPTH;
                    v_ring[i % PREF_DEPTH] = load_v16(ni / NKD, ni % NKD);
                }
                if (SGB && ((i & 1) == 1 || i + 1 == TOTAL_STEPS)) sched_barrier();
            }
        }

        if (ti + 1 < t_hi) {
            if (LDSB) lds_barrier(); else __syncthreads();
            if (BTS) {
                #pragma unroll
                for (int i = 0; i < NB; ++i) blk[i] = blkn[i];
            }
        }
    }

    if (SPLIT && used_splits > 1) {
        if (live) {
            const float lrow = l_i + swap16(l_i);
            const int tok = seq * a.q_len + qpos;
            const size_t idx  = ((size_t)tok * a.q_heads + qhead) * splits + sp;
            const size_t nrow = (size_t)a.num_seqs * a.q_len * a.q_heads * splits;
            float* so = (float*)a.scratch;
            float* sm = so + nrow * HEAD_DIM;
            float* sl = sm + nrow;
            float* op = so + idx * HEAD_DIM;
            #pragma unroll
            for (int dt = 0; dt < NKD; ++dt) *(v8f*)(op + dt * 16 + 8 * h) = acc[dt];
            if (h == 0) { sm[idx] = m_ref; sl[idx] = lrow; }
        }
        if constexpr (FUSED) {
            r4d_agent_release_fence();
            if (LDSB) lds_barrier(); else __syncthreads();
            uint32_t* tk = g_r4d_split_tickets[ticket_slot];
            const int q_blocks = (a.q_len + BLOCK_Q - 1) / BLOCK_Q;
            const int tile_id  = (seq * a.kv_heads + kvh) * q_blocks + qb;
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

    if (!live) return;
    l_i += swap16(l_i);
    const float inv = (l_i > 0.0f) ? (vdesc / l_i) : 0.0f;
    uint16_t* op = (uint16_t*)a.out
                 + ((size_t)(seq * a.q_len + qpos) * a.q_heads + qhead) * HEAD_DIM + ds * NKD * 16;
    #pragma unroll
    for (int dt = 0; dt < NKD; ++dt) {
        uint32_t tw[4];
        #pragma unroll
        for (int e = 0; e < 8; e += 2)
            tw[e >> 1] = (uint32_t)f32_to_bf16(acc[dt][e] * inv)
                       | ((uint32_t)f32_to_bf16(acc[dt][e + 1] * inv) << 16);
        *(uint4*)(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
    }
}
