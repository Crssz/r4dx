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
// so the results are bit-identical to R4DX_Q4_HC_LEGACY=1 (test_gpu_hc_prefill). A split's partial is accumulated in `acc`,
// folded into `tot` at the split boundary.

// GEMM1: [64 rows] x [(lowrank + 16) cols = down tiles + one inject tile] over K = hc*hidden. Wave w owns n tiles 2w, 2w+1 for all
// four 16-row tiles. The A operand (n) is staged through LDS in 64-wide K slices, formed from h on the way; W fragments come
// straight from global (L2 resident), one frag ahead.
constexpr int kApitch = 72;  // 64 + 8 pad (u16)
constexpr int kKt = 64;
constexpr int kTpw = 2;      // n tiles per wave

template <int kHidden, int kLowrank>
struct G1 {
  static constexpr int kWide = kHc * kHidden;
  static constexpr int kNumKt = kWide / kKt;
  static constexpr int kDown = kLowrank / 16;
  static constexpr int kNTiles = kDown + 1;
  static constexpr int kWaves = (kNTiles + kTpw - 1) / kTpw;
  static constexpr int kThreads = kWaves * 32;
  static constexpr int kIters = (512 + kThreads - 1) / kThreads;  // staging chunks per thread
  static constexpr int kDownKt = kHidden / kKt;                   // k tiles per down split
  static constexpr int kInjKt = kWide / 16 / kKt;                 // k tiles per inject split
};

template <int kHidden, int kLowrank>
__global__ __launch_bounds__((G1<kHidden, kLowrank>::kThreads)) void Gemm1Kernel(
    const unsigned short* __restrict__ h, const float* __restrict__ inv, const unsigned short* __restrict__ wn,
    const unsigned short* __restrict__ wd, const unsigned short* __restrict__ wi, unsigned short* __restrict__ mid,
    unsigned short* __restrict__ inj, int64_t rows) {
  using C = G1<kHidden, kLowrank>;
  constexpr int kWide = C::kWide;
  __shared__ __attribute__((aligned(16))) unsigned short As[2][64 * kApitch];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * 64;

  // staging assignment: chunk c = tid + kThreads i (< 512): row c >> 3, 8 channels at (c & 7) * 8
  int64_t srow[C::kIters];
  int skc[C::kIters];
  bool sval[C::kIters];
#pragma unroll
  for (int i = 0; i < C::kIters; ++i) {
    const int c = tid + i * C::kThreads;
    sval[i] = c < 512;
    const int64_t r = row0 + (c >> 3);
    srow[i] = r < rows ? r : rows - 1;
    skc[i] = (c & 7) * 8;
  }
  uint4 hv[C::kIters], wv[C::kIters];
  float ivs[C::kIters];
  auto load = [&](int kt) {
    const int k0 = kt * kKt;
    const int g = k0 / kHidden;
#pragma unroll
    for (int i = 0; i < C::kIters; ++i) {
      if (sval[i]) {
        hv[i] = *reinterpret_cast<const uint4*>(h + srow[i] * kWide + k0 + skc[i]);
        wv[i] = *reinterpret_cast<const uint4*>(wn + k0 + skc[i]);
        ivs[i] = inv[srow[i] * kHc + g];
      }
    }
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int i = 0; i < C::kIters; ++i) {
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

  // W fragment sources of this wave's n tiles
  gu2 pw[kTpw];
  bool tile_on[kTpw], tile_inj[kTpw];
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
    pw[t] = (gu2)(const unsigned long long*)(base + 4 * (lane >> 4));
  }

  v8f acc[4][kTpw], tot[4][kTpw];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int t = 0; t < kTpw; ++t) {
      acc[m][t] = (v8f)(0.f);
      tot[m][t] = (v8f)(0.f);
    }

  load(0);
  store(0);
  __syncthreads();
  v8bf bcur[kTpw];
#pragma unroll
  for (int t = 0; t < kTpw; ++t) bcur[t] = FragU(pw[t], 0);
  for (int kt = 0; kt < C::kNumKt; ++kt) {
    const int buf = kt & 1;
    if (kt + 1 < C::kNumKt) load(kt + 1);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      // prefetch the next step's W fragments (the next k tile's first step for u == 3)
      v8bf bnext[kTpw];
#pragma unroll
      for (int t = 0; t < kTpw; ++t) {
        if (u < 3) {
          bnext[t] = FragU(pw[t], u + 1);
        } else if (kt + 1 < C::kNumKt) {
          bnext[t] = FragU(pw[t] + kKt / 4, 0);
        } else {
          bnext[t] = bcur[t];
        }
      }
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const v8bf a = fragP(&As[buf][(m * 16 + (lane & 15)) * kApitch + 4 * (lane >> 4) + 16 * u]);
#pragma unroll
        for (int t = 0; t < kTpw; ++t) acc[m][t] = mma(a, bcur[t], acc[m][t]);
      }
#pragma unroll
      for (int t = 0; t < kTpw; ++t) bcur[t] = bnext[t];
    }
#pragma unroll
    for (int t = 0; t < kTpw; ++t) {
      pw[t] += kKt / 4;
      const int period = tile_inj[t] ? C::kInjKt : C::kDownKt;
      if ((kt + 1) % period == 0) {  // split boundary (wave-uniform)
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          tot[m][t] += acc[m][t];
          acc[m][t] = (v8f)(0.f);
        }
      }
    }
    if (kt + 1 < C::kNumKt) store(buf ^ 1);
    __syncthreads();
  }

  // epilogue: D layout col = lane & 15, row = 8 * (lane >> 4) + e
  const float scale = 1.0f / static_cast<float>(kHc);
#pragma unroll
  for (int t = 0; t < kTpw; ++t) {
    const int nt = wave * kTpw + t;
    if (!tile_on[t]) continue;
    const int col = nt * 16 + (lane & 15);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int64_t row = row0 + m * 16 + 8 * (lane >> 4) + e;
        if (row >= rows) continue;
        const float v = tot[m][t][e];
        if (nt < C::kDown) {
          mid[row * kLowrank + col] = FloatToBf16(dev::Silu(Rb(RoundOut(v) * scale)));
        } else if ((lane & 15) < kHc) {
          const float s = Rb(dev::Sigmoid(Rb(RoundOut(v) / static_cast<float>(kHc))));
          inj[row * kHc + (lane & 15)] = FloatToBf16(2.0f * s);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// up GEMM + mix. Block = 4 waves x 32 rows (two 16-row tiles) x 16 channels d0 .. d0 + 15 of all four streams (a 64 x lowrank W
// tile staged once in LDS). The epilogue turns the four stream accumulators of a (row, d) into x without ever storing up.
template <int kHidden, int kLowrank>
__global__ __launch_bounds__(128) void UpMixKernel(const unsigned short* __restrict__ mid,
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
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  // x = channel tile (fastest): the neighbouring blocks read the same 128-byte lines of h, so each line is fetched once
  const int d0 = blockIdx.x * 16;
  const int64_t rb = static_cast<int64_t>(blockIdx.y) * 128 + wave * 32;

  for (int c = tid; c < 64 * (kLowrank / 8); c += 128) {
    const int r = c / (kLowrank / 8), kc = (c % (kLowrank / 8)) * 8;
    const int64_t srow = static_cast<int64_t>(r >> 4) * kHidden + d0 + (r & 15);
    *reinterpret_cast<uint4*>(&Ws[r * kWpitch + kc]) = *reinterpret_cast<const uint4*>(wup + srow * kLowrank + kc);
  }
  __syncthreads();

  gu2 pa[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    int64_t r = rb + m * 16 + (lane & 15);
    r = r < rows ? r : rows - 1;
    pa[m] = (gu2)(const unsigned long long*)(mid + r * kLowrank + 4 * (lane >> 4));
  }
  v8f tot[2][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int g = 0; g < 4; ++g) tot[m][g] = (v8f)(0.f);

#pragma unroll
  for (int sp = 0; sp < 4; ++sp) {
    v8f acc[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int g = 0; g < 4; ++g) acc[m][g] = (v8f)(0.f);
#pragma unroll
    for (int st = 0; st < kSplitSteps; ++st) {
      const int s = sp * kSplitSteps + st;
      const v8bf a0 = FragU(pa[0], s);
      const v8bf a1 = FragU(pa[1], s);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const v8bf b = fragP(&Ws[(g * 16 + (lane & 15)) * kWpitch + 4 * (lane >> 4) + 16 * s]);
        acc[0][g] = mma(a0, b, acc[0][g]);
        acc[1][g] = mma(a1, b, acc[1][g]);
      }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int g = 0; g < 4; ++g) tot[m][g] += acc[m][g];
  }

  const int d = d0 + (lane & 15);
  float wg[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) wg[g] = 1.0f + Bf16ToFloat(wn[g * kHidden + d]);
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int64_t row = rb + m * 16 + 8 * (lane >> 4) + e;
      if (row >= rows) continue;
      float sum = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float mg = Rb(dev::Sigmoid(RoundOut(tot[m][g][e])));
        const float hv = Bf16ToFloat(h[row * kWide + g * kHidden + d]);
        const float n = Bf16ToFloat(FloatToBf16(hv * inv[row * kHc + g] * wg[g]));
        sum += Rb(mg * n);
      }
      x[row * kHidden + d] = FloatToBf16(sum / static_cast<float>(kHc));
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

}  // namespace

extern "C" int q4x_hc_pf_supported(int hc, int hidden, int lowrank) {
  return (hc == kHc && ((hidden == 2560 && lowrank == 320) || (hidden == 2048 && lowrank == 256))) ? 1 : 0;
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
                               void* mid, void* inj, int64_t rows, int hidden, void* stream) {
  if (rows <= 0) return 0;
  const dim3 grid(static_cast<unsigned>((rows + 63) / 64));
#define PF_G1(H, L, T)                                                                                                    \
  hipLaunchKernelGGL((Gemm1Kernel<H, L>), grid, dim3(T), 0, static_cast<hipStream_t>(stream),                            \
                     static_cast<const unsigned short*>(h), static_cast<const float*>(inv),                               \
                     static_cast<const unsigned short*>(w_norm), static_cast<const unsigned short*>(w_down),              \
                     static_cast<const unsigned short*>(w_inject), static_cast<unsigned short*>(mid),                     \
                     static_cast<unsigned short*>(inj), rows)
  if (hidden == 2560) {
    PF_G1(2560, 320, 352);
  } else if (hidden == 2048) {
    PF_G1(2048, 256, 288);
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
  hipLaunchKernelGGL((UpMixKernel<H, L>), dim3(H / 16, static_cast<unsigned>((rows + 127) / 128)), dim3(128), 0,         \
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