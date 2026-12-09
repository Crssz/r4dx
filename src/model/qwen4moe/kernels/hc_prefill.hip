// src/model/qwen4moe/kernels/hc_prefill.hip -- see include/r4dx/model/qwen4moe/hc_prefill.h for the contract.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include "r4d_gdn_wmma.h"  // third_party/libr4d: v8bf / v8f, mma, fragP
#include "r4dx/model/qwen4moe/hc_device.h"
#include "r4dx/model/qwen4moe/hc_prefill.h"

namespace dev = r4dx::model::qwen4moe::dev;
using dev::Bf16ToFloat;
using dev::FloatToBf16;
using dev::Rb;

namespace {

constexpr int kHc = 4;

// global-space 8-byte scalar pointer (see r4d_gemm_bf16_nt_m64.hip: keeps the loads global_load_b64, not flat)
typedef __attribute__((address_space(1))) const unsigned long long* gu2;

__device__ __forceinline__ v8bf FragU(gu2 p, int u) {
  union { unsigned long long w[2]; v8bf f; } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  return x.f;
}

// the GEMM kernel's output conversion (RNE)
__device__ __forceinline__ float RoundOut(float v) {
  const __hip_bfloat16 b = (__hip_bfloat16)v;
  return Bf16ToFloat(__builtin_bit_cast(unsigned short, b));
}

__device__ __forceinline__ unsigned short RoundBits(float v) {
  return __builtin_bit_cast(unsigned short, (__hip_bfloat16)v);
}

__device__ __forceinline__ float Lo(unsigned d) { return __uint_as_float(d << 16); }
__device__ __forceinline__ float Hi(unsigned d) { return __uint_as_float(d & 0xffff0000u); }

// two normed channels packed as bf16: n = bf16(v * inv * (1 + w)), the exact expression of GroupedRmsNormKernel
__device__ __forceinline__ unsigned NormPair(unsigned hv, unsigned wv, float inv) {
  const unsigned a = FloatToBf16(Lo(hv) * inv * (1.0f + Lo(wv)));
  const unsigned b = FloatToBf16(Hi(hv) * inv * (1.0f + Hi(wv)));
  return a | (b << 16);
}

// ---------------------------------------------------------------------------------------------------------------------
// inv[row, g]: the same per-(row, group) block reduction as GroupedRmsNormKernel (so the value is bit-identical).
constexpr int kMaxPerThread = 16;

template <int kHidden>
__global__ __launch_bounds__(dev::kBlock) void StatsKernel(const unsigned short* __restrict__ x, float* __restrict__ inv,
                                                           float eps) {
  __shared__ float scratch[dev::kBlockWaves];
  const int64_t row = blockIdx.x;
  const int g = blockIdx.y;
  const int64_t base = (row * kHc + g) * kHidden;
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < kMaxPerThread; ++j) {
    const int d = threadIdx.x + j * dev::kBlock;
    const float v = d < kHidden ? Bf16ToFloat(x[base + d]) : 0.0f;
    ss += v * v;
  }
  const float total = dev::BlockSum(ss, scratch);
  if (threadIdx.x == 0) inv[row * kHc + g] = 1.0f / sqrtf(total / static_cast<float>(kHidden) + eps);
}

// ---------------------------------------------------------------------------------------------------------------------
// BIT-EXACTNESS. The legacy chain runs the three GEMMs through r4d_gemm_bf16_nt_m64 with k splits SK (fp32 WMMA chain per split from
// 0, splits summed in ascending order from 0.f, one bf16 rounding). The kernels below reproduce those chains exactly:
//   down   [N = lowrank, K = hc*hidden]  SK 4  -> split s is stream group s (K slice = hidden)
//   inject [N = hc,      K = hc*hidden]  SK 16 -> K slice = hc*hidden/16
//   up     [N = hc*hidden, K = lowrank]  SK 4  -> K slice = lowrank/4
// so the results are bit-identical to R4DX_Q4_HC_LEGACY=1 (test_gpu_hc_prefill). The WMMA operands are swapped w.r.t. the legacy
// kernel (weights are the A operand, activations the B operand): the products and their k order are the same, and the D tile then
// has the ROW in the lane index and 8 consecutive COLUMNS in the register index, which makes every epilogue access a 16-byte vector.

#ifndef HC_G1_MT
#define HC_G1_MT 4  // 16-row tiles per GEMM1 block
#endif
#ifndef HC_UM_RI
#define HC_UM_RI 2  // block-row iterations per up/mix block (the LDS-staged W tile is reused); 2: hc.up -27% (same bits)
#endif
#ifndef HC_UM_WAVES
#define HC_UM_WAVES 8  // waves per up/mix block, 32 rows each, sharing one W tile: 225 -> 175 us at 1024 rows (same bits)
#endif

constexpr int kApitch = 72;  // 64 + 8 pad (u16)
constexpr int kKt = 64;
constexpr int kTpw = 2;      // n tiles per wave

template <int kHidden, int kLowrank>
struct G1 {
  static constexpr int kWide = kHc * kHidden;
  static constexpr int kDown = kLowrank / 16;
  static constexpr int kNTiles = kDown + 1;
  static constexpr int kWaves = (kNTiles + kTpw - 1) / kTpw;
  static constexpr int kThreads = kWaves * 32;
  static constexpr int kDownKt = kHidden / kKt;    // k tiles per down split == per block (one stream group)
  static constexpr int kInjKt = kWide / 16 / kKt;  // k tiles per inject split
  static constexpr int kInjSplits = kHc * (kDownKt / kInjKt);
};

// GEMM1 split-K by stream group: grid (row blocks, hc); block (b, g) computes the K slice of stream g for kMt * 16 rows and all
// (lowrank + 16) columns and writes fp32 partials (down: one per group; inject: one per 1/16 slice). g1_finish sums them in
// order. Wave w owns n tiles 2w, 2w+1. The n tile is staged through LDS in 64-wide K slices, formed from h on the way; W
// fragments come straight from global (L2 resident), one step ahead.
template <int kHidden, int kLowrank, int kMt>
__global__ __launch_bounds__((G1<kHidden, kLowrank>::kThreads)) void Gemm1Kernel(
    const unsigned short* __restrict__ h, const float* __restrict__ inv, const unsigned short* __restrict__ wn,
    const unsigned short* __restrict__ wd, const unsigned short* __restrict__ wi, float* __restrict__ part_dn,
    float* __restrict__ part_inj, int64_t rows) {
  using C = G1<kHidden, kLowrank>;
  constexpr int kWide = C::kWide;
  constexpr int kRowsB = kMt * 16;
  constexpr int kChunks = kRowsB * 8;  // 8 chunks of 8 channels per row per k tile
  constexpr int kIters = (kChunks + C::kThreads - 1) / C::kThreads;
  __shared__ __attribute__((aligned(16))) unsigned short As[2][kRowsB * kApitch];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * kRowsB;
  const int g = blockIdx.y;
  const int kt0 = g * C::kDownKt;

  int64_t srow[kIters];
  int skc[kIters];
  bool sval[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const int c = tid + i * C::kThreads;
    sval[i] = c < kChunks;
    const int64_t r = row0 + (c >> 3);
    srow[i] = r < rows ? r : rows - 1;
    skc[i] = (c & 7) * 8;
  }
  uint4 hv[kIters], wv[kIters];
  float ivs[kIters];
  auto load = [&](int kt) {
    const int k0 = (kt0 + kt) * kKt;
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      if (sval[i]) {
        hv[i] = *reinterpret_cast<const uint4*>(h + srow[i] * kWide + k0 + skc[i]);
        wv[i] = *reinterpret_cast<const uint4*>(wn + k0 + skc[i]);
        ivs[i] = inv[srow[i] * kHc + g];
      }
    }
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      if (sval[i]) {
        uint4 o;
        o.x = NormPair(hv[i].x, wv[i].x, ivs[i]);
        o.y = NormPair(hv[i].y, wv[i].y, ivs[i]);
        o.z = NormPair(hv[i].z, wv[i].z, ivs[i]);
        o.w = NormPair(hv[i].w, wv[i].w, ivs[i]);
        const int c = tid + i * C::kThreads;
        *reinterpret_cast<uint4*>(&As[buf][(c >> 3) * kApitch + skc[i]]) = o;
      }
    }
  };

  gu2 pw[kTpw];
  bool tile_inj[kTpw], tile_on[kTpw];
#pragma unroll
  for (int t = 0; t < kTpw; ++t) {
    const int nt = wave * kTpw + t;
    const unsigned short* base;
    tile_inj[t] = nt == C::kDown;
    tile_on[t] = nt < C::kDown || (nt == C::kDown && wi != nullptr);
    if (nt < C::kDown) {
      base = wd + static_cast<int64_t>(nt * 16 + (lane & 15)) * kWide;
    } else {
      const int r = (lane & 15) < kHc ? (lane & 15) : kHc - 1;
      base = (wi != nullptr ? wi : wd) + static_cast<int64_t>(r) * kWide;
    }
    pw[t] = (gu2)(const unsigned long long*)(base + static_cast<int64_t>(kt0) * kKt + 4 * (lane >> 4));
  }

  v8f acc[kMt][kTpw];
#pragma unroll
  for (int m = 0; m < kMt; ++m)
#pragma unroll
    for (int t = 0; t < kTpw; ++t) acc[m][t] = (v8f)(0.f);

  load(0);
  store(0);
  __syncthreads();
  v8bf bcur[kTpw];
#pragma unroll
  for (int t = 0; t < kTpw; ++t) bcur[t] = FragU(pw[t], 0);
  for (int kt = 0; kt < C::kDownKt; ++kt) {
    const int buf = kt & 1;
    if (kt + 1 < C::kDownKt) load(kt + 1);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      v8bf bnext[kTpw];
#pragma unroll
      for (int t = 0; t < kTpw; ++t) {
        if (u < 3) {
          bnext[t] = FragU(pw[t], u + 1);
        } else if (kt + 1 < C::kDownKt) {
          bnext[t] = FragU(pw[t] + kKt / 4, 0);
        } else {
          bnext[t] = bcur[t];
        }
      }
#pragma unroll
      for (int m = 0; m < kMt; ++m) {
        const v8bf a = fragP(&As[buf][(m * 16 + (lane & 15)) * kApitch + 4 * (lane >> 4) + 16 * u]);
#pragma unroll
        for (int t = 0; t < kTpw; ++t) acc[m][t] = mma(bcur[t], a, acc[m][t]);
      }
#pragma unroll
      for (int t = 0; t < kTpw; ++t) bcur[t] = bnext[t];
    }
#pragma unroll
    for (int t = 0; t < kTpw; ++t) {
      pw[t] += kKt / 4;
      // inject tile: a split boundary -> store the partial, restart the chain
      if (tile_inj[t] && tile_on[t] && (kt + 1) % C::kInjKt == 0) {
        const int j = g * (C::kDownKt / C::kInjKt) + (kt + 1) / C::kInjKt - 1;
#pragma unroll
        for (int m = 0; m < kMt; ++m) {
          const int64_t row = row0 + m * 16 + (lane & 15);
          if ((lane >> 4) == 0 && row < rows) {
            *reinterpret_cast<float4*>(part_inj + (static_cast<int64_t>(j) * rows + row) * kHc) =
                make_float4(acc[m][t][0], acc[m][t][1], acc[m][t][2], acc[m][t][3]);
          }
          acc[m][t] = (v8f)(0.f);
        }
      }
    }
    if (kt + 1 < C::kDownKt) store(buf ^ 1);
    __syncthreads();
  }

  // down tiles: one partial per group; D layout: row = lane & 15, 8 consecutive columns 8 * (lane >> 4) + e
#pragma unroll
  for (int t = 0; t < kTpw; ++t) {
    const int nt = wave * kTpw + t;
    if (nt >= C::kDown) continue;
#pragma unroll
    for (int m = 0; m < kMt; ++m) {
      const int64_t row = row0 + m * 16 + (lane & 15);
      if (row >= rows) continue;
      float* p = part_dn + (static_cast<int64_t>(g) * rows + row) * kLowrank + nt * 16 + 8 * (lane >> 4);
      *reinterpret_cast<float4*>(p) = make_float4(acc[m][t][0], acc[m][t][1], acc[m][t][2], acc[m][t][3]);
      *reinterpret_cast<float4*>(p + 4) = make_float4(acc[m][t][4], acc[m][t][5], acc[m][t][6], acc[m][t][7]);
    }
  }
}

// sums the partials in the legacy order and applies the silu / inject-gate epilogues
template <int kLowrank, int kInjSplits>
__global__ void Gemm1Finish(const float* __restrict__ part_dn, const float* __restrict__ part_inj,
                            unsigned short* __restrict__ mid, unsigned short* __restrict__ inj, int64_t rows, bool has_inj) {
  constexpr int kPer = kLowrank / 8 + 1;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * kPer) return;
  const int64_t row = i / kPer;
  const int c8 = static_cast<int>(i - row * kPer);
  const float scale = 1.0f / static_cast<float>(kHc);
  if (c8 < kLowrank / 8) {
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = 0.0f;
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
      const float* p = part_dn + (static_cast<int64_t>(s) * rows + row) * kLowrank + c8 * 8;
      const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
      v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
      v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w;
    }
    unsigned o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const unsigned lo = FloatToBf16(dev::Silu(Rb(RoundOut(v[2 * e]) * scale)));
      const unsigned hi = FloatToBf16(dev::Silu(Rb(RoundOut(v[2 * e + 1]) * scale)));
      o[e] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4*>(mid + row * kLowrank + c8 * 8) = make_uint4(o[0], o[1], o[2], o[3]);
  } else if (has_inj) {
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kInjSplits; ++s) {
      const float4 a = *reinterpret_cast<const float4*>(part_inj + (static_cast<int64_t>(s) * rows + row) * kHc);
      v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
    }
    unsigned short r4[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float s = Rb(dev::Sigmoid(Rb(RoundOut(v[e]) / static_cast<float>(kHc))));
      r4[e] = FloatToBf16(2.0f * s);
    }
    *reinterpret_cast<uint2*>(inj + row * kHc) = make_uint2(r4[0] | (static_cast<unsigned>(r4[1]) << 16),
                                                             r4[2] | (static_cast<unsigned>(r4[3]) << 16));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// up GEMM + mix. Block = kWaves waves, each 32 rows (two 16-row tiles) x kRi iterations, x 16 channels d0 .. d0 + 15 of all four
// streams (a 64 x lowrank W tile staged once in LDS, reused by the iterations). Weights are the A operand, mid the B operand, so a
// lane owns one row and 8 consecutive channels of the D tile: h / norm weight loads and the x store are 16-byte vectors, and the
// four stream accumulators of a (row, d) become x without ever storing up.
template <int kHidden, int kLowrank, int kRi, int kWaves>
__global__ __launch_bounds__(kWaves * 32) void UpMixKernel(const unsigned short* __restrict__ mid,
                                                   const unsigned short* __restrict__ wup,
                                                   const unsigned short* __restrict__ h,
                                                   const float* __restrict__ inv,
                                                   const unsigned short* __restrict__ wn,
                                                   unsigned short* __restrict__ x, int64_t rows) {
  constexpr int kWide = kHc * kHidden;
  constexpr int kWpitch = kLowrank + 8;
  constexpr int kSteps = kLowrank / 16;
  constexpr int kSplitSteps = kSteps / 4;  // SK 4
  __shared__ __attribute__((aligned(16))) unsigned short Ws[64 * kWpitch];
  __shared__ uint4 Us[kWaves][4][32];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  // x = channel tile (fastest): the neighbouring blocks read the same 128-byte lines of h
  const int d0 = blockIdx.x * 16;

  for (int c = tid; c < 64 * (kLowrank / 8); c += kWaves * 32) {
    const int r = c / (kLowrank / 8), kc = (c % (kLowrank / 8)) * 8;
    const int64_t srow = static_cast<int64_t>(r >> 4) * kHidden + d0 + (r & 15);
    *reinterpret_cast<uint4*>(&Ws[r * kWpitch + kc]) = *reinterpret_cast<const uint4*>(wup + srow * kLowrank + kc);
  }
  __syncthreads();

  const int dl = d0 + 8 * (lane >> 4);  // this lane's first channel

  for (int it = 0; it < kRi; ++it) {
    const int64_t rb = (static_cast<int64_t>(blockIdx.y) * kRi + it) * (kWaves * 32) + wave * 32;
    if (rb >= rows) break;
#pragma unroll 1
    for (int m = 0; m < 2; ++m) {
      const int64_t row = rb + m * 16 + (lane & 15);
      int64_t rc = row < rows ? row : rows - 1;
      gu2 pa = (gu2)(const unsigned long long*)(mid + rc * kLowrank + 4 * (lane >> 4));
      v8f tot[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) tot[g] = (v8f)(0.f);
#ifndef HC_UM_SPU
#define HC_UM_SPU 1  // unroll of the k-split loop; 4 (the old full unroll) hoisted fragments that spilled 80 VGPRs at hidden 2048
#endif
#pragma unroll HC_UM_SPU
      for (int sp = 0; sp < 4; ++sp) {
        v8f acc[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) acc[g] = (v8f)(0.f);
#pragma unroll
        for (int st = 0; st < kSplitSteps; ++st) {
          const int s = sp * kSplitSteps + st;
          const v8bf a0 = FragU(pa, s);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const v8bf b = fragP(&Ws[(g * 16 + (lane & 15)) * kWpitch + 4 * (lane >> 4) + 16 * s]);
            acc[g] = mma(b, a0, acc[g]);
          }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) tot[g] += acc[g];
      }
      // The accumulators are packed to bf16 (the GEMM output rounding) into LDS so the epilogue is a rolled loop: unrolled over
      // (g, e) it thrashes the instruction cache.
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        unsigned o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          o[j] = static_cast<unsigned>(RoundBits(tot[g][2 * j])) | (static_cast<unsigned>(RoundBits(tot[g][2 * j + 1])) << 16);
        }
        Us[wave][g][lane] = make_uint4(o[0], o[1], o[2], o[3]);
      }
      if (row >= rows) continue;
      float sum[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) sum[e] = 0.0f;
#pragma unroll 1
      for (int g = 0; g < 4; ++g) {
        const uint4 uv = Us[wave][g][lane];
        const uint4 hv = *reinterpret_cast<const uint4*>(h + row * kWide + g * kHidden + dl);
        const uint4 wv = *reinterpret_cast<const uint4*>(wn + g * kHidden + dl);
        const float iv = inv[row * kHc + g];
        const unsigned uw[4] = {uv.x, uv.y, uv.z, uv.w}, hw[4] = {hv.x, hv.y, hv.z, hv.w}, ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float n0 = Bf16ToFloat(FloatToBf16(Lo(hw[j]) * iv * (1.0f + Lo(ww[j]))));
          const float n1 = Bf16ToFloat(FloatToBf16(Hi(hw[j]) * iv * (1.0f + Hi(ww[j]))));
          const float m0 = Rb(dev::Sigmoid(Lo(uw[j])));
          const float m1 = Rb(dev::Sigmoid(Hi(uw[j])));
          sum[2 * j] += Rb(m0 * n0);
          sum[2 * j + 1] += Rb(m1 * n1);
        }
      }
      unsigned o[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        o[j] = static_cast<unsigned>(FloatToBf16(sum[2 * j] / static_cast<float>(kHc))) |
               (static_cast<unsigned>(FloatToBf16(sum[2 * j + 1] / static_cast<float>(kHc))) << 16);
      }
      *reinterpret_cast<uint4*>(x + row * kHidden + dl) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}
// ---------------------------------------------------------------------------------------------------------------------
template <int kHidden>
__global__ void InjectKernel(const unsigned short* h, const unsigned short* __restrict__ bo,
                             const unsigned short* __restrict__ inj, unsigned short* h_out, int64_t chunks) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= chunks) return;
  constexpr int kWide = kHc * kHidden;
  constexpr int kPerRow = kWide / 8;
  const int64_t r = i / kPerRow;
  const int c = static_cast<int>(i - r * kPerRow) * 8;
  const int g = c / kHidden, d = c - g * kHidden;
  const float iv = Bf16ToFloat(inj[r * kHc + g]);
  const uint4 hv = *reinterpret_cast<const uint4*>(h + r * kWide + c);
  const uint4 bv = *reinterpret_cast<const uint4*>(bo + r * kHidden + d);
  const unsigned hw[4] = {hv.x, hv.y, hv.z, hv.w}, bw[4] = {bv.x, bv.y, bv.z, bv.w};
  unsigned o[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = Lo(hw[j]) + Rb(Lo(bw[j]) * iv);
    const float b = Hi(hw[j]) + Rb(Hi(bw[j]) * iv);
    o[j] = static_cast<unsigned>(FloatToBf16(a)) | (static_cast<unsigned>(FloatToBf16(b)) << 16);
  }
  *reinterpret_cast<uint4*>(h_out + r * kWide + c) = make_uint4(o[0], o[1], o[2], o[3]);
}

template <int kHidden>
__global__ __launch_bounds__(dev::kBlock) void InjectStatsKernel(const unsigned short* h,
                                                                 const unsigned short* __restrict__ bo,
                                                                 const unsigned short* __restrict__ inj,
                                                                 unsigned short* h_out, float* __restrict__ inv_out,
                                                                 float eps) {
  __shared__ float scratch[dev::kBlockWaves];
  const int64_t row = blockIdx.x;
  const int g = blockIdx.y;
  const int64_t h_base = (row * kHc + g) * kHidden;
  const int64_t b_base = row * kHidden;
  const float iv = Bf16ToFloat(inj[row * kHc + g]);
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < kMaxPerThread; ++j) {
    const int d = threadIdx.x + j * dev::kBlock;
    if (d < kHidden) {
      const float hv = Bf16ToFloat(h[h_base + d]);
      const float bv = Bf16ToFloat(bo[b_base + d]);
      const unsigned short out_bits = FloatToBf16(hv + Rb(bv * iv));
      h_out[h_base + d] = out_bits;
      const float v = Bf16ToFloat(out_bits);
      ss += v * v;
    }
  }
  const float total = dev::BlockSum(ss, scratch);
  if (threadIdx.x == 0) inv_out[row * kHc + g] = 1.0f / sqrtf(total / static_cast<float>(kHidden) + eps);
}

}  // namespace

extern "C" int q4x_hc_pf_supported(int hc, int hidden, int lowrank) {
  return (hc == kHc && ((hidden == 2560 && lowrank == 320) || (hidden == 2048 && lowrank == 256))) ? 1 : 0;
}

// fp32 scratch of q4x_hc_pf_gemm1: down partials [hc, rows, lowrank] + inject partials [hc * splits, rows, hc]
extern "C" int64_t q4x_hc_pf_scratch_floats(int64_t rows, int hidden) {
  const int lowrank = hidden == 2560 ? 320 : 256;
  const int inj_splits = 16;
  return rows * (static_cast<int64_t>(kHc) * lowrank + static_cast<int64_t>(inj_splits) * kHc);
}

extern "C" int q4x_hc_pf_stats(const void* h, void* inv, int64_t rows, float eps, int hidden, void* stream) {
  if (rows <= 0) return 0;
  const dim3 grid(static_cast<unsigned>(rows), kHc);
  if (hidden == 2560) {
    hipLaunchKernelGGL(StatsKernel<2560>, grid, dim3(dev::kBlock), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(h), static_cast<float*>(inv), eps);
  } else if (hidden == 2048) {
    hipLaunchKernelGGL(StatsKernel<2048>, grid, dim3(dev::kBlock), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(h), static_cast<float*>(inv), eps);
  } else {
    return hipErrorInvalidValue;
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_hc_pf_gemm1(const void* h, const void* inv, const void* w_norm, const void* w_down, const void* w_inject,
                               void* mid, void* inj, void* scratch, int64_t rows, int hidden, void* stream) {
  if (rows <= 0) return 0;
  const dim3 grid(static_cast<unsigned>((rows + HC_G1_MT * 16 - 1) / (HC_G1_MT * 16)), kHc);
  float* part_dn = static_cast<float*>(scratch);
  float* part_inj = part_dn + static_cast<int64_t>(kHc) * rows * (hidden == 2560 ? 320 : 256);
  const bool has_inj = w_inject != nullptr;
#define PF_G1(H, L)                                                                                                       \
  hipLaunchKernelGGL((Gemm1Kernel<H, L, HC_G1_MT>), grid, dim3(G1<H, L>::kThreads), 0, static_cast<hipStream_t>(stream), \
                     static_cast<const unsigned short*>(h), static_cast<const float*>(inv),                               \
                     static_cast<const unsigned short*>(w_norm), static_cast<const unsigned short*>(w_down),              \
                     static_cast<const unsigned short*>(w_inject), part_dn, part_inj, rows);                              \
  hipLaunchKernelGGL((Gemm1Finish<L, G1<H, L>::kInjSplits>),                                                              \
                     dim3(static_cast<unsigned>((rows * (L / 8 + 1) + 255) / 256)), dim3(256), 0,                         \
                     static_cast<hipStream_t>(stream), part_dn, part_inj, static_cast<unsigned short*>(mid),              \
                     static_cast<unsigned short*>(inj), rows, has_inj)
  if (hidden == 2560) {
    PF_G1(2560, 320);
  } else if (hidden == 2048) {
    PF_G1(2048, 256);
  } else {
    return hipErrorInvalidValue;
  }
#undef PF_G1
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_hc_pf_up_mix(const void* mid, const void* w_up, const void* h, const void* inv, const void* w_norm, void* x,
                                int64_t rows, int hidden, void* stream) {
  if (rows <= 0) return 0;
#define PF_UM(H, L)                                                                                                       \
  hipLaunchKernelGGL((UpMixKernel<H, L, HC_UM_RI, HC_UM_WAVES>),                                                          \
                     dim3(H / 16, static_cast<unsigned>((rows + HC_UM_WAVES * 32 * HC_UM_RI - 1) /                      \
                                                        (HC_UM_WAVES * 32 * HC_UM_RI))),                                   \
                     dim3(HC_UM_WAVES * 32), 0,                                                                           \
                     static_cast<hipStream_t>(stream), static_cast<const unsigned short*>(mid),                           \
                     static_cast<const unsigned short*>(w_up), static_cast<const unsigned short*>(h),                     \
                     static_cast<const float*>(inv), static_cast<const unsigned short*>(w_norm),                          \
                     static_cast<unsigned short*>(x), rows)
  if (hidden == 2560) {
    PF_UM(2560, 320);
  } else if (hidden == 2048) {
    PF_UM(2048, 256);
  } else {
    return hipErrorInvalidValue;
  }
#undef PF_UM
  return static_cast<int>(hipGetLastError());
}
extern "C" int q4x_hc_pf_inject(const void* h, const void* block_out, const void* inj, void* h_out, int64_t rows, int hidden,
                                void* stream) {
  if (rows <= 0) return 0;
  if (hidden != 2560 && hidden != 2048) return hipErrorInvalidValue;
  const int64_t chunks = rows * (kHc * hidden / 8);
  const dim3 grid(static_cast<unsigned>((chunks + 255) / 256));
  if (hidden == 2560) {
    hipLaunchKernelGGL(InjectKernel<2560>, grid, dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(h), static_cast<const unsigned short*>(block_out),
                       static_cast<const unsigned short*>(inj), static_cast<unsigned short*>(h_out), chunks);
  } else {
    hipLaunchKernelGGL(InjectKernel<2048>, grid, dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(h), static_cast<const unsigned short*>(block_out),
                       static_cast<const unsigned short*>(inj), static_cast<unsigned short*>(h_out), chunks);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_hc_pf_inject_stats(const void* h, const void* block_out, const void* inj, void* h_out, void* inv_out,
                                      int64_t rows, float eps, int hidden, void* stream) {
  if (rows <= 0) return 0;
  const dim3 grid(static_cast<unsigned>(rows), kHc);
  if (hidden == 2560) {
    hipLaunchKernelGGL(InjectStatsKernel<2560>, grid, dim3(dev::kBlock), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(h), static_cast<const unsigned short*>(block_out),
                       static_cast<const unsigned short*>(inj), static_cast<unsigned short*>(h_out),
                       static_cast<float*>(inv_out), eps);
  } else if (hidden == 2048) {
    hipLaunchKernelGGL(InjectStatsKernel<2048>, grid, dim3(dev::kBlock), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(h), static_cast<const unsigned short*>(block_out),
                       static_cast<const unsigned short*>(inj), static_cast<unsigned short*>(h_out),
                       static_cast<float*>(inv_out), eps);
  } else {
    return hipErrorInvalidValue;
  }
  return static_cast<int>(hipGetLastError());
}
