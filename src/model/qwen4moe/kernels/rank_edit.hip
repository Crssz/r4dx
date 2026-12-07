// src/model/qwen4moe/kernels/rank_edit.hip -- see include/r4dx/model/qwen4moe/rank_edit.h for the contract.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include "r4dx/model/qwen4moe/rank_edit.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxK = 4;

__device__ __forceinline__ float Bf(unsigned short v) { return __uint_as_float(static_cast<unsigned>(v) << 16); }
__device__ __forceinline__ unsigned short ToBf(float v) {
  const __hip_bfloat16 b = (__hip_bfloat16)v;  // RNE
  return __builtin_bit_cast(unsigned short, b);
}

// One block per row; thread t owns elements t, t + 256, ... (coalesced). Pass 1: B^T y; pass 2: y -= s B (B^T y).
template <int K>
__global__ void __launch_bounds__(kThreads) RankEditKernel(unsigned short* __restrict__ y, int hidden,
                                                           const float* __restrict__ basis, float strength) {
  __shared__ float part[kThreads / 32][K];
  __shared__ float coef[K];
  unsigned short* row = y + static_cast<int64_t>(blockIdx.x) * hidden;
  const int t = threadIdx.x;
  float acc[K];
#pragma unroll
  for (int j = 0; j < K; ++j) acc[j] = 0.0f;
  for (int i = t; i < hidden; i += kThreads) {
    const float v = Bf(row[i]);
#pragma unroll
    for (int j = 0; j < K; ++j) acc[j] = fmaf(basis[i * K + j], v, acc[j]);
  }
  // wave32 reduction, then across the 8 waves
#pragma unroll
  for (int j = 0; j < K; ++j) {
    float a = acc[j];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
    acc[j] = a;
  }
  const int lane = t & 31, wave = t >> 5;
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < K; ++j) part[wave][j] = acc[j];
  }
  __syncthreads();
  if (t < K) {
    float s = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) s += part[w][t];
    coef[t] = strength * s;
  }
  __syncthreads();
  float c[K];
#pragma unroll
  for (int j = 0; j < K; ++j) c[j] = coef[j];
  for (int i = t; i < hidden; i += kThreads) {
    float v = Bf(row[i]);
#pragma unroll
    for (int j = 0; j < K; ++j) v = fmaf(-basis[i * K + j], c[j], v);
    row[i] = ToBf(v);
  }
}

}  // namespace

extern "C" int q4x_rank_edit_bf16(void* y, int64_t rows, int hidden, const float* basis, int k, float strength,
                                  void* stream) {
  if (rows <= 0) return 0;
  if (y == nullptr || basis == nullptr || hidden <= 0 || hidden % kThreads != 0 || k < 1 || k > kMaxK ||
      rows > 0x7fffffff) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(static_cast<unsigned>(rows));
  const hipStream_t s = static_cast<hipStream_t>(stream);
  auto* yp = static_cast<unsigned short*>(y);
  switch (k) {
    case 1: hipLaunchKernelGGL(RankEditKernel<1>, grid, dim3(kThreads), 0, s, yp, hidden, basis, strength); break;
    case 2: hipLaunchKernelGGL(RankEditKernel<2>, grid, dim3(kThreads), 0, s, yp, hidden, basis, strength); break;
    case 3: hipLaunchKernelGGL(RankEditKernel<3>, grid, dim3(kThreads), 0, s, yp, hidden, basis, strength); break;
    default: hipLaunchKernelGGL(RankEditKernel<4>, grid, dim3(kThreads), 0, s, yp, hidden, basis, strength); break;
  }
  return static_cast<int>(hipGetLastError());
}
