// src/model/qwen4moe/kernels/moe_trellis_decode_w4a4.hip -- w4a4 row-batched grouped-MoE decode:
// int4 weights x int4 activations on the gfx12 iu4 K=32 WMMA, the grouped-MoE decode structure of
// moe_trellis_decode.hip (plan-sorted (token, expert) pairs, groups of <= 16 rows per expert, one
// workgroup per (group, 128-col N tile, K split)), int32 accumulate -> fp32 epilogue per the w4a4
// contract, bf16 row output like the existing decode kernel's finish path.
//
// CONTRACT PINS (binding on converter / prefill / decode):
//   - B.w4a4.wq: uint32[N*K/8]. Per (16-col tile t, K=32 block kb) the iu4 fragment map lives in
//     lane-major v2i order: word index = ((t * (K/32) + kb) * 32 + lane) * 2 + reg. Lane holds
//     col c = t*16 + (lane & 15); within a lane, VGPR reg = k[3], nibble n = k[2:0] at bits
//     [4n+3:4n] (LSB first): reg 0 = k 0..7, reg 1 = k 8..15 for lanes 0..15, and k 16..23 /
//     24..31 for lanes 16..31 (lane r+16 carries k 16..31 of col c). The iu4 WMMA reads nibbles
//     two's-complement signed (measured on gfx1201), so the stored nibble is q ^ 8 -- the
//     two's-complement representation of the q - 8 in [-8, 7] the epilogue wants, q the 0..15
//     offset-binary code of the asymmetric weight quantizer.
//   - B.w4a4.wsz: uint32[N*K/128], group 128, order (tile t, group g, row-in-tile r) exactly like
//     PackW4A16Scales: index = ((t * (K/128) + g) * 16 + r). Dword = f16(scale) | (f16(zoff) << 16),
//     zoff = zp - 8 (integer -8..7 stored as f16).
//   - ACTIVATIONS ARRIVE PRE-QUANTIZED (pinned choice): one r4d_w4a4_quant_act launch per expert
//     GEMM quantizes the M pair rows once, and the kernel reads that producer's buffers -- the
//     same contract as the dense small-M decode GEMM (r4d.h "w4a4: dense small-M decode GEMM"):
//       a4 uint32[M/16-tiles][K/32][64]: the iu4 K=32 fragment map, word (tile = r >> 4, kb,
//         lane = (r & 15) + 16 * half, reg) holding row r's 8 codes of k = 32*kb + 16*half + 8*reg,
//         nibble j at bits [4j+3:4j]; the stored nibble is q & 15 -- the hardware reads iu4
//         nibbles two's-complement signed (measured on gfx1201), so the signed read gives q
//         directly (no activation zero point). Rows past M keep whatever the producer left; the
//         kernel only reads pair rows.
//       sa float[K/128][M]: s = amax/8 per (row, 128-K block) over the bf16 values (1.0 for an
//         all-zero block), the quantizer's symmetric [-8, 7] codes matching the map above. Row r of
//         block g is sa[g * M + r].
//     The old in-kernel quantizer is deleted: with A4/SA read straight out of the map, the only
//     per-row reduction left in the kernel is the code-sum fold's qa_sum, recomputed from the A4
//     nibbles lane by lane (the hardware's two's-complement read gives q, summed over the group's
//     128 K by the lane-half shuffle below).
//   - Epilogue per K=128 group g, output (row, col): with acc_int the exact int32 sum of
//     (qw - 8) * qa over the group's 32 K, and qa_sum = sum of qa over the group:
//       out += sw * sa * acc_int + sw * sa * (8 - zp) * qa_sum      (8 - zp = -zoff)
//     accumulated in fp32 (fmaf(p, acc, fmaf(p * -zoff, qa_sum, fp)), p = sw * sa) in group order.
//   - w4a4 finish (the output side, as the prefill GEMM's): the 128-column
//     group's fp32 sums go through one FWHT-128 (the 7-stage butterfly, v[r] = col lane + 32*r),
//     then * svh[col] (svh_base + expert * N, fp32[N] per expert, container row order), then one
//     bf16 rounding. out_scale is 1.0 -- the converter's output-side fold
//     (Q' = (1/128) * H_N(diag(1/svh) * W)) carries 1/128 into the stored weights. The CPU emu test mirrors this
//     arithmetic bit for bit and checks it against an exact fp64 reference of the same formulas.
//
// Entry: r4d_moe_w4a4_decode (declaration in include/r4dx/model/qwen4moe/moe_w4a4_decode.h).
// a4 / sa are one r4d_w4a4_quant_act launch over the M pair rows (see above); M is both the row
// count and SA's row stride. ws floats >= max_groups * skg * (N / 128) * 16 * 128,
// tickets u32 >= max_groups * (N / 128), zeroed once; a launch that completes leaves the tickets
// zero again. skg in {1, 2, 4}; K % (128 * skg) == 0; N % 128 == 0. grid.z is launched with M
// (an upper bound on the group count): blocks past plan[kMoePlanNGroups] return at once.
#ifdef R4DX_W4A4_EMU
#include "moe_w4a4_host_emu.h"
#else
#include <hip/hip_runtime.h>

#include "r4dx/model/qwen4moe/moe_trellis_grouped.h"
#endif

#include <cstdint>

namespace r4dx {
namespace model {
namespace qwen4moe {
namespace {

#ifdef R4DX_W4A4_EMU
// The plan offsets of moe_trellis_grouped.h (the emu path cannot include it: it pulls hip_runtime).
namespace mr {
constexpr int kMoePlanNGroups = 0;
constexpr int kMoePlanPairExpert = 16;
constexpr int kMoePlanPairToken = kMoePlanPairExpert + 8192;
constexpr int kMoePlanPosOfSrc = kMoePlanPairToken + 8192;
constexpr int kMoePlanGrpExpert = kMoePlanPosOfSrc + 8192;
constexpr int kMoePlanGrpStart = kMoePlanGrpExpert + 8192;
constexpr int kMoePlanGrpCount = kMoePlanGrpStart + 8192;
}  // namespace mr
#else
namespace mr = r4dx::model::qwen4moe;
#endif

#ifdef R4DX_W4A4_EMU
#define R4A4_LDS_DECL float* red = (float*)emu::t_group->lds;
#else
#define R4A4_LDS_DECL extern __shared__ float red[];
#endif

typedef int r4a4_v2i __attribute__((ext_vector_type(2)));
typedef int r4a4_v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ r4a4_v8i R4A4Wmma(r4a4_v2i a, r4a4_v2i b, r4a4_v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, c, false);
}

__device__ __forceinline__ uint16_t R4A4Bf16Rn(float f) {
  const unsigned u = __builtin_bit_cast(unsigned, f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// f16 -> f32 by bit manipulation (no hip_fp16 dependency; identical on device and in the emu).
__device__ __forceinline__ float R4A4F16ToFloat(uint16_t h) {
  const unsigned sign = (unsigned)(h >> 15) & 1u;
  const int exp = (int)((h >> 10) & 0x1Fu);
  const unsigned mant = (unsigned)(h & 0x3FFu);
  unsigned f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign << 31;
    } else {
      unsigned m = mant;
      int s = 0;
      while (!(m & 0x400u)) {
        m <<= 1;
        ++s;
      }
      f = (sign << 31) | ((unsigned)(113 - s) << 23) | ((m & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    f = (sign << 31) | 0x7F800000u | (mant << 13);
  } else {
    f = (sign << 31) | ((unsigned)(exp - 15 + 127) << 23) | (mant << 13);
  }
  return __builtin_bit_cast(float, f);
}

// The 128-point FWHT of one row, the wave's v[r] = col lane + 32*r (its 4 strided quarters): the
// 7 butterfly stages, h < 32 across lanes (l ^ h), h >= 32 across the wave's own r pairs. The
// unnormalised Sylvester transform, exactly the prefill GEMM's epilogue stage and the trellis
// decode's r4d_fwht128_wave.
__device__ __forceinline__ void R4A4Fwht128(float (&v)[4], int lane) {
#pragma unroll
  for (int lg = 0; lg < 7; ++lg) {
    const int h = 1 << lg;
    if (h < 32) {
      float o[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) o[r] = __shfl_xor(v[r], h, 32);
      const bool lo = (lane & h) == 0;
#pragma unroll
      for (int r = 0; r < 4; ++r) v[r] = lo ? v[r] + o[r] : o[r] - v[r];
    } else {
      const int r2 = h >> 5;
#pragma unroll
      for (int r = 0; r < 4; ++r)
        if ((r & r2) == 0) {
          const float a = v[r], b = v[r ^ r2];
          v[r] = a + b;
          v[r ^ r2] = a - b;
        }
    }
  }
}

// The word of an A4 fragment element's lane / reg inside one (row tile, K=32 block) tile of the
// fragment-map buffer: 64 words per tile, lane-major, reg-major -- the r4d_w4a4_quant_act layout.
__device__ __forceinline__ size_t R4A4FragWord(int tile, int kb, int nkb32, int lane, int reg) {
  return ((size_t)tile * (size_t)nkb32 + (size_t)kb) * 64 + (size_t)lane * 2 + (size_t)reg;
}

// One workgroup: group g (blockIdx.z), 128-col N tile (blockIdx.x), K split (blockIdx.y). 4 waves,
// each owning 32 cols (two 16-col B sub-tiles). Per 128-K block: read the group's A4 fragments and
// SA scales (one r4d_w4a4_quant_act launch per GEMM covers every pair row once -- the dense decode
// path's A4-reading pattern), run the 4 K=32 iu4 WMMA per sub-tile into int32 acc, then fold the
// group's exact int32 sum into the fp32 accumulator with the contract's two offset corrections. The
// finish is the group's FWHT-128 + svh over the tile's 128 columns (LDS-staged, one wave per 4 rows).
__global__ __launch_bounds__(128) void MoeW4a4DecodeKernel(const unsigned* __restrict__ wq,
                                                           const unsigned* __restrict__ wsz,
                                                           const float* __restrict__ svh_base,
                                                           const unsigned* __restrict__ a4,
                                                           const float* __restrict__ sa,
                                                           const int32_t* __restrict__ plan,
                                                           uint16_t* __restrict__ out,
                                                           float* __restrict__ ws,
                                                           unsigned* __restrict__ tickets, int M, int K, int N,
                                                           int skg) {
  const int g = static_cast<int>(blockIdx.z);
  if (g >= plan[mr::kMoePlanNGroups]) return;  // uniform across the workgroup: before any barrier

  const int expert = plan[mr::kMoePlanGrpExpert + g];
  const int start = plan[mr::kMoePlanGrpStart + g];
  const int count = plan[mr::kMoePlanGrpCount + g];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const int nt = static_cast<int>(blockIdx.x);
  const int sy = static_cast<int>(blockIdx.y);
  const int Ks = K / skg;
  const int kbase = sy * Ks;
  const int nkb = K / 32;   // K=32 blocks per row
  const int gpr = K / 128;  // scale groups per row
  const int nblk = Ks / 128;

  const unsigned* Wq = wq + (size_t)expert * ((size_t)N * K >> 3);
  const unsigned* Wsz = wsz + (size_t)expert * ((size_t)N * K >> 7);
  const float* svh = svh_base + (size_t)expert * N;

  R4A4_LDS_DECL
  // Per-wave shared slots: the group's per-row activation scale and code sum; then the finish's
  // 16 x 128 fp32 staging (red's 64 floats + 64 ints = 128 floats come first).
  float* s_sa = red;
  int* s_qa = (int*)(red + 64);
  float* fw = red + 128;

  float fp[2][8];
#pragma unroll
  for (int st = 0; st < 2; ++st)
#pragma unroll
    for (int e = 0; e < 8; ++e) fp[st][e] = 0.0f;

  for (int gb = 0; gb < nblk; ++gb) {
    const int gk = kbase / 128 + gb;  // global 128-block
    // The group's activation scales for this 128-K block, straight out of the quant_act launch's
    // SA ([K/128][M] scales): one coalesced load per wave; rows past count get sa = 0, so their
    // fold contribution is exactly 0.
    if (lane < 16) {
      const int r = lane;
      s_sa[wave * 16 + r] = r < count ? sa[(size_t)gk * M + start + r] : 0.0f;
    }

    // Padded rows (lane & 15 >= count) read the group's last real row's words but feed zeros, so
    // their fragment codes are zero; the pair-row clamp keeps the read in range.
    const int rr = lane & 15;
    const bool real = rr < count;
    const int pr = start + (real ? rr : count - 1);  // pair row
    const int rt = pr >> 4, rl = pr & 15;            // its A4 row tile and row-in-tile
    const int half = lane >> 4;
    r4a4_v8i acc[2];
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      acc[st][0] = 0;
      acc[st][1] = 0;
      acc[st][2] = 0;
      acc[st][3] = 0;
      acc[st][4] = 0;
      acc[st][5] = 0;
      acc[st][6] = 0;
      acc[st][7] = 0;
    }
    int ns_acc = 0;  // this lane's signed-nibble sum over the group's 64 codes (one K half)
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int kb = gk * 4 + b;
      r4a4_v2i a;
      a[0] = (int)a4[R4A4FragWord(rt, kb, nkb, rl + 16 * half, 0)];
      a[1] = (int)a4[R4A4FragWord(rt, kb, nkb, rl + 16 * half, 1)];
      if (!real) {
        a[0] = 0;
        a[1] = 0;
      }
      // The lane's row sum of q over this block's 16 codes: the hardware's two's-complement
      // nibble read gives q directly (the quantizer's [-8, 7] code, q & 15 stored).
      const unsigned* aw = (const unsigned*)&a;
      int ns = 0;
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int nib = (int)((aw[r] >> (4 * n)) & 15u);
          ns += nib < 8 ? nib : nib - 16;
        }
      ns_acc += ns;
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        const int t = nt * 8 + wave * 2 + st;  // 16-col tile (global)
        const size_t wi = (((size_t)t * nkb + (gk * 4 + b)) * 32 + lane) * 2;
        r4a4_v2i bfrag;
        bfrag[0] = (int)Wq[wi];
        bfrag[1] = (int)Wq[wi + 1];
        acc[st] = R4A4Wmma(a, bfrag, acc[st]);
      }
    }

    // The row's code sum over the group's 128 K: this lane's half plus the other half's (every
    // lane runs the shuffle; lanes < 16 write their row's combined sum).
    const int ns_peer = __shfl_xor(ns_acc, 16, 32);
    if (lane < 16) s_qa[wave * 16 + lane] = ns_acc + ns_peer;
    __syncwarp();  // the wave's shared sa / qa_sum slots are written; the fold reads them

    // Fold this group's int32 sums into fp: per element (row = 8*(lane>>4)+e, col), the contract's
    // out += sw*sa*acc_int + sw*sa*(8-zp)*qa_sum, in one fmaf chain so the emu mirror is exact.
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const int col = nt * 128 + wave * 32 + st * 16 + (lane & 15);  // global col
      const unsigned z = Wsz[(((size_t)(col >> 4) * gpr + gk) * 16 + (col & 15))];
      const float sc = R4A4F16ToFloat((uint16_t)(z & 0xFFFFu));
      const float zoff = R4A4F16ToFloat((uint16_t)(z >> 16));
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = 8 * (lane >> 4) + e;
        const float sa_row = s_sa[wave * 16 + row];
        const float qa_r = (float)s_qa[wave * 16 + row];
        const float p = sc * sa_row;
        fp[st][e] = fmaf(p, (float)acc[st][e], fmaf(p * -zoff, qa_r, fp[st][e]));
      }
    }
    // The next 128-block overwrites the wave's shared sa / qa_sum slots: hold every lane here so
    // no write overtakes a still-reading lane (converged hardware never splits, the host emu does).
    __syncwarp();
  }

  if (skg == 1) {
    // Stage the tile's 16 x 128 fp32 sums, then each wave finishes 4 rows: FWHT-128, * svh, bf16.
#pragma unroll
    for (int st = 0; st < 2; ++st)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = 8 * (lane >> 4) + e;
        fw[row * 128 + wave * 32 + st * 16 + (lane & 15)] = fp[st][e];
      }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int row = wave * 4 + rr;
      if (row >= count) break;
      float v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) v[r] = fw[row * 128 + lane + 32 * r];
      R4A4Fwht128(v, lane);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        out[(size_t)(start + row) * N + nt * 128 + col] = R4A4Bf16Rn(v[r] * svh[nt * 128 + col]);
      }
    }
  } else {
    float* w = ws + (((size_t)g * skg + sy) * (N / 128) + nt) * 2048;
#pragma unroll
    for (int st = 0; st < 2; ++st)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        w[(8 * (lane >> 4) + e) * 128 + wave * 32 + st * 16 + (lane & 15)] = fp[st][e];
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      unsigned* tk = tickets + (size_t)g * (N / 128) + nt;
      const unsigned old = atomicAdd(tk, 1u);
      const bool last = (old == (unsigned)skg - 1);
      if (last) *tk = 0u;
      red[0] = last ? 1.f : 0.f;
    }
    __syncthreads();
    if (red[0] == 0.f) return;
    __threadfence();
    // Sum the splits into the same 16 x 128 staging, then the same FWHT-128 + svh finish.
    for (int idx = tid; idx < 2048; idx += 128) {
      const int m = idx >> 7, c = idx & 127;
      if (m < count) {
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < skg; ++s) v += ws[(((size_t)g * skg + s) * (N / 128) + nt) * 2048 + idx];
        fw[m * 128 + c] = v;
      }
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int row = wave * 4 + rr;
      if (row >= count) break;
      float v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) v[r] = fw[row * 128 + lane + 32 * r];
      R4A4Fwht128(v, lane);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        out[(size_t)(start + row) * N + nt * 128 + col] = R4A4Bf16Rn(v[r] * svh[nt * 128 + col]);
      }
    }
  }
}

}  // namespace

hipError_t r4d_moe_w4a4_decode(const uint32_t* wq, const uint32_t* wsz, const float* svh, const uint32_t* a4,
                               const float* sa, const int32_t* plan, uint16_t* out, float* ws, unsigned* tickets,
                               int M, int K, int N, int skg, void* stream) {
  if (M <= 0) return hipSuccess;
  if (K <= 0 || N <= 0 || N % 128 != 0 || skg < 1 || skg > 4 || K % (128 * skg) != 0) return hipErrorInvalidValue;
  // 512 B of the contract's s_sa / s_qa slots + the finish's 16 x 128 fp32 staging.
  hipLaunchKernelGGL(MoeW4a4DecodeKernel, dim3((unsigned)(N / 128), (unsigned)skg, (unsigned)M), dim3(128), 8704,
                     static_cast<hipStream_t>(stream), wq, wsz, svh, a4, sa, plan, out, ws, tickets, M, K, N,
                     skg);
  return hipGetLastError();
}

// The decode's activation gather: act[p] = x[plan[kMoePlanPairToken + p]] (one 256-thread block per
// sorted pair). r4d_w4a4_quant_act consumes the gathered bf16 pairs into the decode kernel's A4/SA.
__global__ __launch_bounds__(256) void MoeW4a4GatherKernel(const uint16_t* __restrict__ x,
                                                           const int32_t* __restrict__ plan,
                                                           uint16_t* __restrict__ out, int K) {
  const int p = static_cast<int>(blockIdx.x);
  const int tok = plan[mr::kMoePlanPairToken + p];
  const uint16_t* src = x + static_cast<size_t>(tok) * K;
  uint16_t* dst = out + static_cast<size_t>(p) * K;
  for (int k = threadIdx.x; k < K; k += 256) dst[k] = src[k];
}

hipError_t r4d_moe_w4a4_gather(const uint16_t* x, const int32_t* plan, uint16_t* act, int pairs, int K,
                               void* stream) {
  if (pairs <= 0) return hipSuccess;
  if (K <= 0) return hipErrorInvalidValue;
  hipLaunchKernelGGL(MoeW4a4GatherKernel, dim3((unsigned)pairs), dim3(256), 0,
                     static_cast<hipStream_t>(stream), x, plan, act, K);
  return hipGetLastError();
}

}  // namespace qwen4moe
}  // namespace model
}  // namespace r4dx