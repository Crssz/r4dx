// src/model/qwen4moe/kernels/moe_w4a16_grouped.hip -- contracts in include/r4dx/model/qwen4moe/moe_w4a16_grouped.h.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#include "r4d_gdn_wmma.h"
#include "r4dx/model/qwen4moe/hc_device.h"
#include "r4dx/model/qwen4moe/moe_trellis_grouped.h"
#include "r4dx/model/qwen4moe/moe_w4a16_grouped.h"

namespace r4dx::model::qwen4moe {

using dev::Bf16ToFloat;
using dev::FloatToBf16;
using dev::Rb;

namespace {

constexpr int kWave32 = 32;
constexpr int kW4Kpb = 64;

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const uint4v* gw4_t;
typedef __attribute__((address_space(1))) const unsigned long long* gu2_t;
typedef __attribute__((address_space(1))) const unsigned* gu1_t;

__device__ __forceinline__ v8h FragA(gu2_t p, int u) {
  union {
    unsigned long long w[2];
    v8h f;
  } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  return x.f;
}

// Identical to r4d_gemm_w4a16_nt_m64.hip::dequant with R4D_GEMM_W4_TWOS == 1.
__device__ __forceinline__ v8h DequantW4(unsigned w, __half2 nz) {
  constexpr unsigned kK64 = 0x64646464u;
  const unsigned t0 = (w & 0x0F0F0F0Fu) ^ 0x08080808u;
  const unsigned t1 = ((w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
  union {
    unsigned u[4];
    __half2 h2[4];
    v8h f;
  } x;
  x.u[0] = __builtin_amdgcn_perm(kK64, t0, 0x05010400u);
  x.u[1] = __builtin_amdgcn_perm(kK64, t0, 0x05030402u);
  x.u[2] = __builtin_amdgcn_perm(kK64, t1, 0x05010400u);
  x.u[3] = __builtin_amdgcn_perm(kK64, t1, 0x05030402u);
#pragma unroll
  for (int i = 0; i < 4; ++i) x.h2[i] = __hadd2(x.h2[i], nz);
  return x.f;
}

__device__ __forceinline__ v8f MmaH(v8h a, v8h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

template <int G, bool SK_GT_1>
__device__ __forceinline__ v8f RunW4KLoop(gu2_t pa, gw4_t pw, gu1_t ps, int groups) {
  v8f acc = (v8f)(0.f);
  if constexpr (G >= kW4Kpb) {
    constexpr int kBpg = G / kW4Kpb;
    for (int g = 0; g < groups; ++g) {
      const unsigned sz = ps[static_cast<size_t>(g) * 16];
      const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(sz & 0xFFFFu)));
      const __half2 nz = __half2half2(__ushort_as_half(static_cast<unsigned short>(sz >> 16)));
      v8f g_acc;
#pragma unroll
      for (int b = 0; b < kBpg; ++b) {
        const size_t o = static_cast<size_t>(g * kBpg + b) * kWave32;
        const uint4v wv = __builtin_nontemporal_load(&pw[o]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int u = b * 4 + s;
          const v8h afrag = FragA(pa, u);
          const v8h bfrag = DequantW4(wv[s], nz);
          g_acc = (u == 0) ? MmaH(afrag, bfrag, (v8f)(0.f)) : MmaH(afrag, bfrag, g_acc);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = fmaf(g_acc[e], sc, acc[e]);
      pa += (G / 16) * 4;
    }
  } else {
    constexpr int kGpb = kW4Kpb / G;
    constexpr int kSpg = G / 16;
    const int blocks = groups / kGpb;
    for (int b = 0; b < blocks; ++b) {
      const uint4v wv = __builtin_nontemporal_load(&pw[static_cast<size_t>(b) * kWave32]);
#pragma unroll
      for (int h = 0; h < kGpb; ++h) {
        const int g = b * kGpb + h;
        const unsigned sz = ps[static_cast<size_t>(g) * 16];
        const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(sz & 0xFFFFu)));
        const __half2 nz = __half2half2(__ushort_as_half(static_cast<unsigned short>(sz >> 16)));
        v8f g_acc;
#pragma unroll
        for (int u = 0; u < kSpg; ++u) {
          const int s = h * kSpg + u;
          const v8h afrag = FragA(pa, u);
          const v8h bfrag = DequantW4(wv[s], nz);
          g_acc = (u == 0) ? MmaH(afrag, bfrag, (v8f)(0.f)) : MmaH(afrag, bfrag, g_acc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(g_acc[e], sc, acc[e]);
        pa += kSpg * 4;
      }
    }
  }
  return acc;
}

__global__ __launch_bounds__(dev::kBlock) void CastBf16ToF16Kernel(const uint16_t* __restrict__ in_bf16,
                                                                   uint16_t* __restrict__ out_f16, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * dev::kBlock + threadIdx.x;
  if (idx >= n) return;
  const __half h = __float2half_rn(Bf16ToFloat(in_bf16[idx]));
  out_f16[idx] = __half_as_ushort(h);
}

template <int G, int WV, int SK>
__global__ __launch_bounds__(WV * SK * kWave32) void GroupedW4a16GemmM1Kernel(
    const unsigned short* __restrict__ A, const int32_t* __restrict__ ids, const unsigned* __restrict__ all_wq,
    const unsigned* __restrict__ all_wsz, uint16_t* __restrict__ C, int K, int N, bool per_slot_a) {
  extern __shared__ float red[];
  const int tid = threadIdx.x;
  const int wave = tid / kWave32;
  const int lane = tid & (kWave32 - 1);
  const int col_local = wave / SK;
  const int ksplit = wave % SK;
  const int slot = blockIdx.y;
  const int expert = ids[slot];

  const int nt = blockIdx.x * WV + col_local;
  const int n0 = nt * 16;
  const int Ks = K / SK;
  const int groups = Ks / G;
  const int kbase = ksplit * Ks;

  v8f acc = (v8f)(0.f);
  if (n0 < N) {
    const unsigned aoff =
        (per_slot_a ? static_cast<unsigned>(slot) * static_cast<unsigned>(K) : 0u) +
        4u * static_cast<unsigned>(lane >> 4) + static_cast<unsigned>(kbase);
    gu2_t pa = (gu2_t)(const unsigned long long*)(A + aoff);

    const size_t wq_stride_u32 = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 3;
    const size_t wsz_stride_u32 = static_cast<size_t>(N) * static_cast<size_t>(K / G);
    const unsigned* Wq = all_wq + static_cast<size_t>(expert) * wq_stride_u32;
    const unsigned* Wsz = all_wsz + static_cast<size_t>(expert) * wsz_stride_u32;

    const int kpb = K / kW4Kpb;
    const int nsz = K / G;
    gw4_t pw = (gw4_t)(const uint4v*)(Wq) + static_cast<size_t>(nt * kpb + kbase / kW4Kpb) * kWave32 + lane;
    gu1_t ps = (gu1_t)(Wsz) + static_cast<size_t>(nt * nsz + kbase / G) * 16 + (lane & 15);
    acc = RunW4KLoop<G, (SK > 1)>(pa, pw, ps, groups);
  }

  if constexpr (SK == 1) {
    const int n = n0 + lane;
    if (lane < 16 && n < N) {
      C[static_cast<size_t>(slot) * static_cast<size_t>(N) + n] = FloatToBf16(acc[0]);
    }
  } else {
    if (lane < 16) red[(col_local * SK + ksplit) * 16 + lane] = acc[0];
    __syncthreads();
    if (tid < WV * 16) {
      const int col = tid >> 4;
      const int l = tid & 15;
      const int n = (blockIdx.x * WV + col) * 16 + l;
      if (n < N) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < SK; ++s) v += red[(col * SK + s) * 16 + l];
        C[static_cast<size_t>(slot) * static_cast<size_t>(N) + n] = FloatToBf16(v);
      }
    }
  }
}

template <int G, int WV, int SK>
__global__ __launch_bounds__(WV * SK * kWave32) void GroupedW4a16GemmRowsKernel(
    const unsigned short* __restrict__ A, const int32_t* __restrict__ plan, const unsigned* __restrict__ all_wq,
    const unsigned* __restrict__ all_wsz, uint16_t* __restrict__ C, int K, int N, bool index_by_token) {
  const int g = blockIdx.y;
  if (g >= plan[kMoePlanNGroups]) return;  // uniform across the workgroup: before any __syncthreads()

  extern __shared__ float red[];
  const int tid = threadIdx.x;
  const int wave = tid / kWave32;
  const int lane = tid & (kWave32 - 1);
  const int col_local = wave / SK;
  const int ksplit = wave % SK;

  const int expert = plan[kMoePlanGrpExpert + g];
  const int start = plan[kMoePlanGrpStart + g];
  const int count = plan[kMoePlanGrpCount + g];

  const int nt = blockIdx.x * WV + col_local;
  const int n0 = nt * 16;
  const int Ks = K / SK;
  const int groups = Ks / G;
  const int kbase = ksplit * Ks;

  v8f acc = (v8f)(0.f);
  if (n0 < N) {
    const int row_in_grp = (lane & 15) < count ? (lane & 15) : (count - 1);
    const int a_row = index_by_token ? plan[kMoePlanPairToken + start + row_in_grp] : (start + row_in_grp);
    const unsigned aoff =
        static_cast<unsigned>(a_row) * static_cast<unsigned>(K) + 4u * static_cast<unsigned>(lane >> 4) +
        static_cast<unsigned>(kbase);
    gu2_t pa = (gu2_t)(const unsigned long long*)(A + aoff);

    const size_t wq_stride_u32 = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 3;
    const size_t wsz_stride_u32 = static_cast<size_t>(N) * static_cast<size_t>(K / G);
    const unsigned* Wq = all_wq + static_cast<size_t>(expert) * wq_stride_u32;
    const unsigned* Wsz = all_wsz + static_cast<size_t>(expert) * wsz_stride_u32;

    const int kpb = K / kW4Kpb;
    const int nsz = K / G;
    gw4_t pw = (gw4_t)(const uint4v*)(Wq) + static_cast<size_t>(nt * kpb + kbase / kW4Kpb) * kWave32 + lane;
    gu1_t ps = (gu1_t)(Wsz) + static_cast<size_t>(nt * nsz + kbase / G) * 16 + (lane & 15);
    acc = RunW4KLoop<G, (SK > 1)>(pa, pw, ps, groups);
  }

  if constexpr (SK == 1) {
    const int n = n0 + (lane & 15);
    if (n < N) {
      const int m0 = 8 * (lane >> 4);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = m0 + e;
        if (m < count) {
          C[static_cast<size_t>(start + m) * static_cast<size_t>(N) + n] = FloatToBf16(acc[e]);
        }
      }
    }
  } else {
    const int slot = (col_local * SK + ksplit) * 256;
#pragma unroll
    for (int e = 0; e < 8; ++e) red[slot + e * kWave32 + lane] = acc[e];
    __syncthreads();
    constexpr int kNthreads = WV * SK * kWave32;
    for (int idx = tid; idx < WV * 256; idx += kNthreads) {
      const int col = idx >> 8;
      const int off = idx & 255;
      const int l = off & 31;
      const int n = (blockIdx.x * WV + col) * 16 + (l & 15);
      const int m = 8 * (l >> 4) + (off >> 5);
      if (n < N && m < count) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < SK; ++s) v += red[(col * SK + s) * 256 + off];
        C[static_cast<size_t>(start + m) * static_cast<size_t>(N) + n] = FloatToBf16(v);
      }
    }
  }
}

__global__ __launch_bounds__(dev::kBlock) void SiluMulToF16Kernel(const uint16_t* __restrict__ gu_bf16,
                                                                  uint16_t* __restrict__ out_f16, int inter) {
  const int64_t p = blockIdx.x;
  const int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= inter) return;
  const uint16_t* row = gu_bf16 + p * static_cast<int64_t>(2 * inter);
  const float g = Bf16ToFloat(row[i]);
  const float u = Bf16ToFloat(row[inter + i]);
  const float v = Rb(Rb(dev::Silu(g)) * u);
  out_f16[p * static_cast<int64_t>(inter) + i] = __half_as_ushort(__float2half_rn(v));
}

__global__ __launch_bounds__(dev::kBlock) void CombineRowsKernel(
    const uint16_t* __restrict__ yp_bf16, const int32_t* __restrict__ pos_of_src, const float* __restrict__ weights,
    const uint16_t* __restrict__ shared_y, const uint16_t* __restrict__ shared_gate_logit,
    uint16_t* __restrict__ out_bf16, int top_k, int hidden, int64_t gate_ld) {
  const int r = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  float acc = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const int src = r * top_k + j;
    const int p = (pos_of_src != nullptr) ? pos_of_src[src] : src;
    acc += Bf16ToFloat(yp_bf16[static_cast<size_t>(p) * static_cast<size_t>(hidden) + d]) * weights[src];
  }
  if (shared_y != nullptr) {
    const float gate = Rb(dev::Sigmoid(Bf16ToFloat(shared_gate_logit[r * gate_ld])));
    acc += Rb(gate * Bf16ToFloat(shared_y[static_cast<size_t>(r) * static_cast<size_t>(hidden) + d]));
  }
  out_bf16[static_cast<size_t>(r) * static_cast<size_t>(hidden) + d] = FloatToBf16(acc);
}

// 16-byte vectorized combine (8 bf16/thread): for hidden = 2048 this is one 256-thread block per row,
// reading pos_of_src / weights / shared_gate_logit once uniformly per row. Bit-identical to CombineRowsKernel.
__global__ __launch_bounds__(dev::kBlock) void CombineRowsVec8Kernel(
    const uint16_t* __restrict__ yp_bf16, const int32_t* __restrict__ pos_of_src, const float* __restrict__ weights,
    const uint16_t* __restrict__ shared_y, const uint16_t* __restrict__ shared_gate_logit,
    uint16_t* __restrict__ out_bf16, int top_k, int hidden, int64_t gate_ld) {
  const int r = blockIdx.x;
  const int d8 = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
  if (d8 >= hidden) return;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < top_k; ++j) {
    const int src = r * top_k + j;
    const int p = (pos_of_src != nullptr) ? pos_of_src[src] : src;
    const float w = weights[src];
    const uint4 v = *reinterpret_cast<const uint4*>(yp_bf16 + static_cast<size_t>(p) * static_cast<size_t>(hidden) + d8);
    const unsigned uw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc[2 * q] += __uint_as_float(uw[q] << 16) * w;
      acc[2 * q + 1] += __uint_as_float(uw[q] & 0xffff0000u) * w;
    }
  }
  if (shared_y != nullptr) {
    const float gate = Rb(dev::Sigmoid(Bf16ToFloat(shared_gate_logit[r * gate_ld])));
    const uint4 sv = *reinterpret_cast<const uint4*>(shared_y + static_cast<size_t>(r) * static_cast<size_t>(hidden) + d8);
    const unsigned sw[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc[2 * q] += Rb(gate * __uint_as_float(sw[q] << 16));
      acc[2 * q + 1] += Rb(gate * __uint_as_float(sw[q] & 0xffff0000u));
    }
  }
  unsigned o[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    o[q] = static_cast<unsigned>(FloatToBf16(acc[2 * q])) | (static_cast<unsigned>(FloatToBf16(acc[2 * q + 1])) << 16);
  }
  *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(hidden) + d8) =
      make_uint4(o[0], o[1], o[2], o[3]);
}

int PickSplitK(int group, int K) {
  const int kdiv = (group > kW4Kpb) ? group : kW4Kpb;
  int sk = (K % (4 * kdiv) == 0) ? 4 : (K % (2 * kdiv) == 0) ? 2 : 1;
  while (sk > 1 && K % (sk * kdiv) != 0) sk /= 2;
  return sk;
}

template <int G, int WV, int SK>
void LaunchM1(const uint16_t* a_f16, const int32_t* ids, const uint8_t* all_wq, const uint32_t* all_wsz,
              uint16_t* out_bf16, int K, int N, int top_k, bool per_slot_a, hipStream_t st) {
  const int ntiles = N / 16;
  dim3 grid((ntiles + WV - 1) / WV, top_k);
  dim3 block(WV * SK * kWave32);
  size_t smem = (SK > 1) ? static_cast<size_t>(WV) * SK * 16 * sizeof(float) : 0;
  hipLaunchKernelGGL((GroupedW4a16GemmM1Kernel<G, WV, SK>), grid, block, smem, st,
                     reinterpret_cast<const unsigned short*>(a_f16), ids, reinterpret_cast<const unsigned*>(all_wq),
                     reinterpret_cast<const unsigned*>(all_wsz), out_bf16, K, N, per_slot_a);
}

template <int G, int WV, int SK>
void LaunchRows(const uint16_t* a_f16, const int32_t* plan, const uint8_t* all_wq, const uint32_t* all_wsz,
                uint16_t* out_bf16, int K, int N, int max_groups, bool index_by_token, hipStream_t st) {
  const int ntiles = N / 16;
  dim3 grid((ntiles + WV - 1) / WV, max_groups);
  dim3 block(WV * SK * kWave32);
  size_t smem = (SK > 1) ? static_cast<size_t>(WV) * SK * 256 * sizeof(float) : 0;
  hipLaunchKernelGGL((GroupedW4a16GemmRowsKernel<G, WV, SK>), grid, block, smem, st,
                     reinterpret_cast<const unsigned short*>(a_f16), plan, reinterpret_cast<const unsigned*>(all_wq),
                     reinterpret_cast<const unsigned*>(all_wsz), out_bf16, K, N, index_by_token);
}

template <int G>
hipError_t DispatchM1(const uint16_t* a_f16, const int32_t* ids, const uint8_t* all_wq, const uint32_t* all_wsz,
                      uint16_t* out_bf16, int K, int N, int top_k, bool per_slot_a, hipStream_t st) {
  const int sk = PickSplitK(G, K);
  switch (sk) {
    case 4: LaunchM1<G, 2, 4>(a_f16, ids, all_wq, all_wsz, out_bf16, K, N, top_k, per_slot_a, st); break;
    case 2: LaunchM1<G, 4, 2>(a_f16, ids, all_wq, all_wsz, out_bf16, K, N, top_k, per_slot_a, st); break;
    default: LaunchM1<G, 4, 1>(a_f16, ids, all_wq, all_wsz, out_bf16, K, N, top_k, per_slot_a, st); break;
  }
  return hipGetLastError();
}

template <int G>
hipError_t DispatchRows(const uint16_t* a_f16, const int32_t* plan, const uint8_t* all_wq, const uint32_t* all_wsz,
                        uint16_t* out_bf16, int K, int N, int max_groups, bool index_by_token, hipStream_t st) {
  const int sk = PickSplitK(G, K);
  switch (sk) {
    case 4: LaunchRows<G, 2, 4>(a_f16, plan, all_wq, all_wsz, out_bf16, K, N, max_groups, index_by_token, st); break;
    case 2: LaunchRows<G, 4, 2>(a_f16, plan, all_wq, all_wsz, out_bf16, K, N, max_groups, index_by_token, st); break;
    default: LaunchRows<G, 4, 1>(a_f16, plan, all_wq, all_wsz, out_bf16, K, N, max_groups, index_by_token, st); break;
  }
  return hipGetLastError();
}

}  // namespace

hipError_t GroupedW4a16CastBf16ToF16(const uint16_t* in_bf16, uint16_t* out_f16, int64_t n, void* stream) {
  if (n <= 0) return hipSuccess;
  const unsigned blocks = static_cast<unsigned>((n + dev::kBlock - 1) / dev::kBlock);
  hipLaunchKernelGGL(CastBf16ToF16Kernel, dim3(blocks), dim3(dev::kBlock), 0, static_cast<hipStream_t>(stream),
                     in_bf16, out_f16, n);
  return hipGetLastError();
}

hipError_t GroupedW4a16GemmM1(int group, const uint16_t* a_f16, const int32_t* ids, const uint8_t* all_wq,
                              const uint32_t* all_wsz, uint16_t* out_bf16, int K, int N, int top_k,
                              bool per_slot_a, void* stream) {
  if (top_k <= 0) return hipSuccess;
  if ((group != 32 && group != 64) || (N % 16) != 0 || (K % kW4Kpb) != 0) return hipErrorInvalidValue;
  hipStream_t st = static_cast<hipStream_t>(stream);
  if (group == 32) return DispatchM1<32>(a_f16, ids, all_wq, all_wsz, out_bf16, K, N, top_k, per_slot_a, st);
  return DispatchM1<64>(a_f16, ids, all_wq, all_wsz, out_bf16, K, N, top_k, per_slot_a, st);
}

hipError_t GroupedW4a16GemmRows(int group, const uint16_t* a_f16, const int32_t* plan, const uint8_t* all_wq,
                                const uint32_t* all_wsz, uint16_t* out_bf16, int K, int N, int max_groups,
                                bool index_by_token, void* stream) {
  if (max_groups <= 0) return hipSuccess;
  if ((group != 32 && group != 64) || (N % 16) != 0 || (K % kW4Kpb) != 0) return hipErrorInvalidValue;
  hipStream_t st = static_cast<hipStream_t>(stream);
  if (group == 32) return DispatchRows<32>(a_f16, plan, all_wq, all_wsz, out_bf16, K, N, max_groups, index_by_token, st);
  return DispatchRows<64>(a_f16, plan, all_wq, all_wsz, out_bf16, K, N, max_groups, index_by_token, st);
}

hipError_t GroupedW4a16SiluMulToF16(const uint16_t* gu_bf16, uint16_t* out_f16, int64_t pairs, int inter,
                                   void* stream) {
  if (pairs <= 0) return hipSuccess;
  const unsigned chunks = static_cast<unsigned>((inter + dev::kBlock - 1) / dev::kBlock);
  hipLaunchKernelGGL(SiluMulToF16Kernel, dim3(static_cast<unsigned>(pairs), chunks), dim3(dev::kBlock), 0,
                     static_cast<hipStream_t>(stream), gu_bf16, out_f16, inter);
  return hipGetLastError();
}

hipError_t GroupedW4a16CombineRows(const uint16_t* yp_bf16, const int32_t* pos_of_src, const float* weights,
                                   const uint16_t* shared_y, const uint16_t* shared_gate_logit,
                                   uint16_t* out_bf16, int rows, int top_k, int hidden, void* stream,
                                   int64_t gate_ld) {
  if (rows <= 0) return hipSuccess;
  if ((shared_y == nullptr) != (shared_gate_logit == nullptr)) return hipErrorInvalidValue;
  if (hidden % 8 == 0) {
    const unsigned chunks = static_cast<unsigned>((hidden / 8 + dev::kBlock - 1) / dev::kBlock);
    hipLaunchKernelGGL(CombineRowsVec8Kernel, dim3(static_cast<unsigned>(rows), chunks), dim3(dev::kBlock), 0,
                       static_cast<hipStream_t>(stream), yp_bf16, pos_of_src, weights, shared_y, shared_gate_logit,
                       out_bf16, top_k, hidden, gate_ld);
  } else {
    const unsigned chunks = static_cast<unsigned>((hidden + dev::kBlock - 1) / dev::kBlock);
    hipLaunchKernelGGL(CombineRowsKernel, dim3(static_cast<unsigned>(rows), chunks), dim3(dev::kBlock), 0,
                       static_cast<hipStream_t>(stream), yp_bf16, pos_of_src, weights, shared_y, shared_gate_logit,
                       out_bf16, top_k, hidden, gate_ld);
  }
  return hipGetLastError();
}

}  // namespace r4dx::model::qwen4moe
