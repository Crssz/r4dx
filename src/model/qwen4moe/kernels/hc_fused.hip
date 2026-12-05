// src/model/qwen4moe/kernels/hc_fused.hip -- see include/r4dx/model/qwen4moe/hc_fused.h for the contract.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdlib>

#include "r4d_gdn_wmma.h"  // third_party/libr4d: v8bf / v8f, mma, rowGo (the GEMM's own helpers)
#include "r4dx/model/qwen4moe/hc_device.h"
#include "r4dx/model/qwen4moe/hc_fused.h"

namespace dev = r4dx::model::qwen4moe::dev;
using dev::Bf16ToFloat;
using dev::FloatToBf16;
using dev::Rb;

namespace {

constexpr int kHc = 4;
constexpr int kSkDown = 4;     // r4d_gemm_bf16_nt_m64 split of the down GEMM (ApplyLinear fallback: K % 256 == 0)
constexpr int kSkInject = 16;  // ... of the N = 4 inject GEMM (ApplyBf16Linear narrow path)
constexpr int kSkUp = 4;       // ... of the K = lowrank up GEMM

// The GEMM kernel's fragment load: an 8-byte scalar through a global-space pointer (see r4d_gemm_bf16_nt_m64.hip).
typedef __attribute__((address_space(1))) const unsigned long long* gu2;

__device__ __forceinline__ v8bf FragU(gu2 p, int u) {
  union { unsigned long long w[2]; v8bf f; } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  return x.f;
}

// One wave's partial 16 x 16 tile of C[0, n0 .. n0 + 15] = A[0, :] . W[n0 .., :]^T over the K slice [kbase, kbase + 16 * steps):
// exactly the accumulation chain of one (column tile, k split) wave of r4d_gemm_bf16_nt_m64_kernel at M = 1. Row 0 of the tile
// is acc[0] of lanes 0..15. Rows past `nlim` are clamped (re-read, never stored).
template <int KU>
__device__ __forceinline__ float SliceRow0(const unsigned short* A, const unsigned short* W, unsigned K, int n0, int nlim,
                                            int kbase, int steps, int lane) {
  v8f acc = (v8f)(0.f);
  const unsigned woff = rowGo(K, n0, nlim, lane) + static_cast<unsigned>(kbase);
  const unsigned aoff = rowGo(K, 0, 0, lane) + static_cast<unsigned>(kbase);
  gu2 pw = (gu2)(const unsigned long long*)(W + woff);
  gu2 pa = (gu2)(const unsigned long long*)(A + aoff);
  int s = 0;
  for (; s + KU <= steps; s += KU) {
#pragma unroll
    for (int u = 0; u < KU; u++) {
      const v8bf b = FragU(pw, u);
      acc = mma(FragU(pa, u), b, acc);
    }
    pw += KU * 4;
    pa += KU * 4;
  }
  for (; s < steps; s++) {
    const v8bf b = FragU(pw, 0);
    pw += 4;
    acc = mma(FragU(pa, 0), b, acc);
    pa += 4;
  }
  return acc[0];
}

// SliceRow0 for up to 16 activation rows at once: lane l's A fragment is row min(l & 15, rlim) instead of row 0, so the
// one MMA chain that SliceRow0 runs for row 0 runs for every row of the tile, and the weight slice is read ONCE for all of
// them (the per-row kernels above re-read it per row). Each element of a WMMA result depends only on its own A row and B
// column, with the same k order, so row r of this tile is bitwise the value SliceRow0 gives when row r is alone.
// Returns the whole 16 x 16 accumulator: element (row i + 8 * (lane >> 4), column lane & 15) is acc[i].
template <int KU>
__device__ __forceinline__ v8f SliceTile(const unsigned short* A, const unsigned short* W, unsigned K, int n0, int nlim,
                                         int rlim, int kbase, int steps, int lane) {
  v8f acc = (v8f)(0.f);
  const unsigned woff = rowGo(K, n0, nlim, lane) + static_cast<unsigned>(kbase);
  const unsigned aoff = rowGo(K, 0, rlim, lane) + static_cast<unsigned>(kbase);
  gu2 pw = (gu2)(const unsigned long long*)(W + woff);
  gu2 pa = (gu2)(const unsigned long long*)(A + aoff);
  int s = 0;
  for (; s + KU <= steps; s += KU) {
#pragma unroll
    for (int u = 0; u < KU; u++) {
      const v8bf b = FragU(pw, u);
      acc = mma(FragU(pa, u), b, acc);
    }
    pw += KU * 4;
    pa += KU * 4;
  }
  for (; s < steps; s++) {
    const v8bf b = FragU(pw, 0);
    pw += 4;
    acc = mma(FragU(pa, 0), b, acc);
    pa += 4;
  }
  return acc;
}

// Stores the rows < `rows` of a SliceTile accumulator into dst[row][16] (row stride 16 floats).
__device__ __forceinline__ void StoreTile(const v8f& acc, float* dst, int rows, int lane) {
  const int col = lane & 15, rbase = 8 * (lane >> 4);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = rbase + i;
    if (r < rows) dst[r * 16 + col] = acc[i];
  }
}

// the GEMM kernel's output conversion
__device__ __forceinline__ float RoundOut(float v) {
  const __hip_bfloat16 b = (__hip_bfloat16)v;
  return Bf16ToFloat(__builtin_bit_cast(unsigned short, b));
}

// grid = (lowrank / 16 down tiles [+ 1 inject block], rows).
template <int kHidden, int kLowrank, int kKu>
__global__ __launch_bounds__(128) void HcPrepGemm1Kernel(const unsigned short* __restrict__ n,
                                                         const unsigned short* __restrict__ w_down,
                                                         const unsigned short* __restrict__ w_inject,
                                                         unsigned short* mid, unsigned short* inj, float silu_scale) {
  __shared__ float part[kSkInject][16];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  constexpr unsigned K = kHc * kHidden;
  n += static_cast<int64_t>(row) * K;
  mid += static_cast<int64_t>(row) * kLowrank;
  if (inj != nullptr) inj += static_cast<int64_t>(row) * kHc;
  if (blockIdx.x < kLowrank / 16) {
    const int n0 = blockIdx.x * 16;
    const float p = SliceRow0<kKu>(n, w_down, K, n0, kLowrank - 1, wave * (K / kSkDown), (K / kSkDown) / 16, lane);
    if (lane < 16) part[wave][lane] = p;
    __syncthreads();
    if (threadIdx.x < 16) {
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < kSkDown; s++) v += part[s][threadIdx.x];
      mid[n0 + threadIdx.x] = FloatToBf16(dev::Silu(Rb(RoundOut(v) * silu_scale)));
    }
  } else {
#pragma unroll
    for (int i = 0; i < kSkInject / 4; i++) {
      const int s = wave + 4 * i;
      const float p = SliceRow0<kKu>(n, w_inject, K, 0, kHc - 1, s * (K / kSkInject), (K / kSkInject) / 16, lane);
      if (lane < 16) part[s][lane] = p;
    }
    __syncthreads();
    if (threadIdx.x < kHc) {
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < kSkInject; s++) v += part[s][threadIdx.x];
      const float g = Rb(dev::Sigmoid(Rb(RoundOut(v) / static_cast<float>(kHc))));
      inj[threadIdx.x] = FloatToBf16(2.0f * g);
    }
  }
}

// grid = (hidden / 16, rows) blocks of 16 waves: wave = g * 4 + s is (stream g's column tile d0 .. d0 + 15, k split s).
template <int kHidden, int kLowrank, int kUpKu>
__global__ __launch_bounds__(512) void HcPrepUpMixKernel(const unsigned short* __restrict__ mid,
                                                         const unsigned short* __restrict__ w_up,
                                                         const unsigned short* __restrict__ n, unsigned short* x) {
  __shared__ float part[kHc][kSkUp][16];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  mid += static_cast<int64_t>(row) * kLowrank;
  n += static_cast<int64_t>(row) * kHc * kHidden;
  x += static_cast<int64_t>(row) * kHidden;
  const int g = wave / kSkUp, s = wave % kSkUp;
  const int d0 = blockIdx.x * 16;
  const float p = SliceRow0<kUpKu>(mid, w_up, kLowrank, g * kHidden + d0, kHc * kHidden - 1, s * (kLowrank / kSkUp),
                                   (kLowrank / kSkUp) / 16, lane);
  if (lane < 16) part[g][s][lane] = p;
  __syncthreads();
  if (threadIdx.x < 16) {
    const int d = d0 + threadIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (int gg = 0; gg < kHc; gg++) {
      float v = 0.f;
#pragma unroll
      for (int ss = 0; ss < kSkUp; ss++) v += part[gg][ss][threadIdx.x];
      const float m = Rb(dev::Sigmoid(RoundOut(v)));
      acc += Rb(m * Bf16ToFloat(n[gg * kHidden + d]));
    }
    x[d] = FloatToBf16(acc / static_cast<float>(kHc));
  }
}

// HcPrepGemm1Kernel for 2..16 rows per block: grid = (lowrank / 16 down tiles [+ 1 inject block], ceil(rows / 16)). Every
// row's value is bitwise HcPrepGemm1Kernel's (SliceTile, then the same split-K sum order and rounding points).
template <int kHidden, int kLowrank, int kKu>
__global__ __launch_bounds__(128) void HcPrepGemm1TileKernel(const unsigned short* __restrict__ n,
                                                             const unsigned short* __restrict__ w_down,
                                                             const unsigned short* __restrict__ w_inject,
                                                             unsigned short* mid, unsigned short* inj, float silu_scale,
                                                             int rows_total) {
  __shared__ float part[kSkInject][16 * 16];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.y * 16;
  const int rows = min(16, rows_total - r0);
  constexpr unsigned K = kHc * kHidden;
  n += static_cast<int64_t>(r0) * K;
  mid += static_cast<int64_t>(r0) * kLowrank;
  if (inj != nullptr) inj += static_cast<int64_t>(r0) * kHc;
  if (blockIdx.x < kLowrank / 16) {
    const int n0 = blockIdx.x * 16;
    const v8f acc =
        SliceTile<kKu>(n, w_down, K, n0, kLowrank - 1, rows - 1, wave * (K / kSkDown), (K / kSkDown) / 16, lane);
    StoreTile(acc, part[wave], rows, lane);
    __syncthreads();
    for (int t = threadIdx.x; t < rows * 16; t += blockDim.x) {
      const int r = t >> 4, c = t & 15;
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < kSkDown; s++) v += part[s][r * 16 + c];
      mid[static_cast<int64_t>(r) * kLowrank + n0 + c] = FloatToBf16(dev::Silu(Rb(RoundOut(v) * silu_scale)));
    }
  } else {
#pragma unroll
    for (int i = 0; i < kSkInject / 4; i++) {
      const int s = wave + 4 * i;
      const v8f acc =
          SliceTile<kKu>(n, w_inject, K, 0, kHc - 1, rows - 1, s * (K / kSkInject), (K / kSkInject) / 16, lane);
      StoreTile(acc, part[s], rows, lane);
    }
    __syncthreads();
    for (int t = threadIdx.x; t < rows * kHc; t += blockDim.x) {
      const int r = t / kHc, c = t % kHc;
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < kSkInject; s++) v += part[s][r * 16 + c];
      const float g = Rb(dev::Sigmoid(Rb(RoundOut(v) / static_cast<float>(kHc))));
      inj[static_cast<int64_t>(r) * kHc + c] = FloatToBf16(2.0f * g);
    }
  }
}

// HcPrepUpMixKernel for 2..16 rows per block: grid = (hidden / 16, ceil(rows / 16)), 16 waves (stream g, k split s).
template <int kHidden, int kLowrank, int kUpKu>
__global__ __launch_bounds__(512) void HcPrepUpMixTileKernel(const unsigned short* __restrict__ mid,
                                                             const unsigned short* __restrict__ w_up,
                                                             const unsigned short* __restrict__ n, unsigned short* x,
                                                             int rows_total) {
  __shared__ float part[kHc][kSkUp][16 * 16];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.y * 16;
  const int rows = min(16, rows_total - r0);
  mid += static_cast<int64_t>(r0) * kLowrank;
  n += static_cast<int64_t>(r0) * kHc * kHidden;
  x += static_cast<int64_t>(r0) * kHidden;
  const int g = wave / kSkUp, s = wave % kSkUp;
  const int d0 = blockIdx.x * 16;
  const v8f acc = SliceTile<kUpKu>(mid, w_up, kLowrank, g * kHidden + d0, kHc * kHidden - 1, rows - 1,
                                   s * (kLowrank / kSkUp), (kLowrank / kSkUp) / 16, lane);
  StoreTile(acc, part[g][s], rows, lane);
  __syncthreads();
  if (threadIdx.x < rows * 16) {
    const int r = threadIdx.x >> 4, c = threadIdx.x & 15;
    const int d = d0 + c;
    const unsigned short* nr = n + static_cast<int64_t>(r) * kHc * kHidden;
    float acc2 = 0.0f;
#pragma unroll
    for (int gg = 0; gg < kHc; gg++) {
      float v = 0.f;
#pragma unroll
      for (int ss = 0; ss < kSkUp; ss++) v += part[gg][ss][r * 16 + c];
      const float m = Rb(dev::Sigmoid(RoundOut(v)));
      acc2 += Rb(m * Bf16ToFloat(nr[gg * kHidden + d]));
    }
    x[static_cast<int64_t>(r) * kHidden + d] = FloatToBf16(acc2 / static_cast<float>(kHc));
  }
}

// R4DX_Q4_HC_MULTIROW=0 keeps the one-row-per-block kernels for 2+ rows (A/B; both are bit-identical).
bool MultiRow() {
  static const bool on = [] {
    const char* e = std::getenv("R4DX_Q4_HC_MULTIROW");
    return !(e != nullptr && e[0] == '0' && e[1] == 0);
  }();
  return on;
}

}  // namespace

extern "C" int q4x_hc_fused_supported(int hc, int hidden, int lowrank) {
  if (hc != kHc) return 0;
  return ((hidden == 2560 && lowrank == 320) || (hidden == 2048 && lowrank == 256)) ? 1 : 0;
}

extern "C" int q4x_hc_prep_gemm1_rows_bf16(const void* n, const void* w_down, const void* w_inject, void* mid, void* inj,
                                            int hc, int hidden, int lowrank, int rows, float silu_scale, void* stream) {
  if (rows <= 0) return 0;
  if (!q4x_hc_fused_supported(hc, hidden, lowrank)) return hipErrorInvalidValue;
  const unsigned blocks = static_cast<unsigned>(lowrank / 16) + (w_inject != nullptr ? 1u : 0u);
  if (rows >= 2 && MultiRow()) {
    const dim3 tgrid(blocks, static_cast<unsigned>((rows + 15) / 16));
    if (hidden == 2560) {
      hipLaunchKernelGGL((HcPrepGemm1TileKernel<2560, 320, 20>), tgrid, dim3(128), 0, static_cast<hipStream_t>(stream),
                         static_cast<const unsigned short*>(n), static_cast<const unsigned short*>(w_down),
                         static_cast<const unsigned short*>(w_inject), static_cast<unsigned short*>(mid),
                         static_cast<unsigned short*>(inj), silu_scale, rows);
    } else {
      hipLaunchKernelGGL((HcPrepGemm1TileKernel<2048, 256, 16>), tgrid, dim3(128), 0, static_cast<hipStream_t>(stream),
                         static_cast<const unsigned short*>(n), static_cast<const unsigned short*>(w_down),
                         static_cast<const unsigned short*>(w_inject), static_cast<unsigned short*>(mid),
                         static_cast<unsigned short*>(inj), silu_scale, rows);
    }
    return static_cast<int>(hipGetLastError());
  }
  const dim3 grid(blocks, static_cast<unsigned>(rows));
  if (hidden == 2560) {
    hipLaunchKernelGGL((HcPrepGemm1Kernel<2560, 320, 20>), grid, dim3(128), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(n), static_cast<const unsigned short*>(w_down),
                       static_cast<const unsigned short*>(w_inject), static_cast<unsigned short*>(mid),
                       static_cast<unsigned short*>(inj), silu_scale);
  } else {
    hipLaunchKernelGGL((HcPrepGemm1Kernel<2048, 256, 16>), grid, dim3(128), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(n), static_cast<const unsigned short*>(w_down),
                       static_cast<const unsigned short*>(w_inject), static_cast<unsigned short*>(mid),
                       static_cast<unsigned short*>(inj), silu_scale);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_hc_prep_gemm1_bf16(const void* n, const void* w_down, const void* w_inject, void* mid, void* inj, int hc,
                                       int hidden, int lowrank, float silu_scale, void* stream) {
  return q4x_hc_prep_gemm1_rows_bf16(n, w_down, w_inject, mid, inj, hc, hidden, lowrank, 1, silu_scale, stream);
}

extern "C" int q4x_hc_prep_up_mix_rows_bf16(const void* mid, const void* w_up, const void* n, void* x, int hc, int hidden,
                                             int lowrank, int rows, void* stream) {
  if (rows <= 0) return 0;
  if (!q4x_hc_fused_supported(hc, hidden, lowrank)) return hipErrorInvalidValue;
  if (rows >= 2 && MultiRow()) {
    const dim3 tgrid(static_cast<unsigned>(hidden / 16), static_cast<unsigned>((rows + 15) / 16));
    if (hidden == 2560) {
      hipLaunchKernelGGL((HcPrepUpMixTileKernel<2560, 320, 5>), tgrid, dim3(512), 0, static_cast<hipStream_t>(stream),
                         static_cast<const unsigned short*>(mid), static_cast<const unsigned short*>(w_up),
                         static_cast<const unsigned short*>(n), static_cast<unsigned short*>(x), rows);
    } else {
      hipLaunchKernelGGL((HcPrepUpMixTileKernel<2048, 256, 4>), tgrid, dim3(512), 0, static_cast<hipStream_t>(stream),
                         static_cast<const unsigned short*>(mid), static_cast<const unsigned short*>(w_up),
                         static_cast<const unsigned short*>(n), static_cast<unsigned short*>(x), rows);
    }
    return static_cast<int>(hipGetLastError());
  }
  const dim3 grid(static_cast<unsigned>(hidden / 16), static_cast<unsigned>(rows));
  if (hidden == 2560) {
    hipLaunchKernelGGL((HcPrepUpMixKernel<2560, 320, 5>), grid, dim3(512), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(mid), static_cast<const unsigned short*>(w_up),
                       static_cast<const unsigned short*>(n), static_cast<unsigned short*>(x));
  } else {
    hipLaunchKernelGGL((HcPrepUpMixKernel<2048, 256, 4>), grid, dim3(512), 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned short*>(mid), static_cast<const unsigned short*>(w_up),
                       static_cast<const unsigned short*>(n), static_cast<unsigned short*>(x));
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_hc_prep_up_mix_bf16(const void* mid, const void* w_up, const void* n, void* x, int hc, int hidden,
                                        int lowrank, void* stream) {
  return q4x_hc_prep_up_mix_rows_bf16(mid, w_up, n, x, hc, hidden, lowrank, 1, stream);
}
