// src/model/qwen4moe/kernels/moe_trellis_decode.hip
#include "r4dx/model/qwen4moe/moe_trellis_grouped.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "r4d.h"
#include "r4d_fwht128.h"
#include "r4d_gdn_wmma.h"
#include "r4d_trellis_dq.h"

#define WAVE32 32

namespace {

typedef __attribute__((address_space(1))) const unsigned char* r4d_gbyte;

template <typename T, bool NT>
__device__ __forceinline__ T r4d_tq_load(r4d_gbyte base, unsigned off, int imm) {
  auto p = (__attribute__((address_space(1))) const T*)(base + off + imm);
  if constexpr (NT) return __builtin_nontemporal_load(p);
  else return *p;
}

template <int KB, int NP, int U, int MT>
struct r4d_tq_stage;

template <int NP, int U, int MT>
struct r4d_tq_stage<4, NP, U, MT> {
  unsigned long long ab[NP][U];
  unsigned p[NP][U];
  v8h af[MT][U];
};

template <int NP, int U, int MT>
struct r4d_tq_stage<5, NP, U, MT> {
  unsigned w[NP][U][5];
  v8h af[MT][U];
};

template <int NP, int U, int MT>
struct r4d_tq_stage<3, NP, U, MT> {
  unsigned w[NP][U][4];
  v8h af[MT][U];
};

__device__ __forceinline__ void r4d_tq_opaque(r4d_gbyte& p) {
  unsigned long long v = (unsigned long long)p;
  asm("" : "+s"(v));
  p = (r4d_gbyte)v;
}

__device__ __forceinline__ void r4d_tq_opaque_v(unsigned& v) {
  asm("" : "+v"(v));
}

__device__ __forceinline__ v8f r4d_tq_mma(v8h a, v8h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ unsigned short r4d_tq_bf16_rn(float f) {
  const unsigned u = __builtin_bit_cast(unsigned, f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x40u);
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ void r4d_tq_sync_lds() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ float Bf16BitsToFloat(uint16_t b) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float TqSigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void r4d_tq_finish(float (&v)[4], int lane, const float (&sv)[4],
                                              unsigned short* __restrict__ crow, int n0,
                                              float out_scale) {
  r4d_fwht128_wave(v, lane);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    crow[n0 + lane + 32 * r] = r4d_tq_bf16_rn((v[r] * sv[r]) * out_scale);
  }
}
__global__ void GroupedMoeDecodeSortKernel(
    const int32_t* __restrict__ ids_in,
    const float* __restrict__ weights_in,
    int32_t* __restrict__ ids_sorted_out,
    float* __restrict__ weights_sorted_out,
    int32_t* __restrict__ rank_out,  // nullable: rank_out[j] = where input j landed in the sorted order
    int k) {
  __shared__ int32_t s_ids[16];
  __shared__ float s_w[16];
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < k) {
    s_ids[lane] = ids_in[lane];
    s_w[lane] = weights_in != nullptr ? weights_in[lane] : 0.0f;
  }
  __syncthreads();
  if (lane < k) {
    const int32_t my_id = s_ids[lane];
    const float my_w = s_w[lane];
    int rank = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (i >= k) break;
      const int32_t other_id = s_ids[i];
      if (other_id < my_id || (other_id == my_id && i < lane)) {
        ++rank;
      }
    }
    ids_sorted_out[rank] = my_id;
    if (weights_sorted_out != nullptr) weights_sorted_out[rank] = my_w;
    if (rank_out != nullptr) rank_out[lane] = rank;
  }
}

// ------------------------------------------------------------------------------------------------
// 2. Grouped Trellis Input Transform for gate_up (K=2560, parts=2)
// ------------------------------------------------------------------------------------------------
template <int K>
__global__ __launch_bounds__(32) void GroupedTrellisInputGateUpKernel(
    const uint16_t* __restrict__ x,
    const int32_t* __restrict__ ids_sorted,
    const float* __restrict__ all_suh,
    uint16_t* __restrict__ out_a0,
    uint16_t* __restrict__ out_a1,
    float scale) {
  const int lane = static_cast<int>(threadIdx.x);
  const int k_blk = static_cast<int>(blockIdx.x);  // 0..K/128-1
  const int slot = static_cast<int>(blockIdx.y);   // 0..top_k-1
  const int expert = ids_sorted[slot];

  const int64_t k_off = static_cast<int64_t>(k_blk) * 128 + lane;
  const uint16_t* x_blk = x + k_off;

  float xv[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) xv[r] = Bf16BitsToFloat(x_blk[32 * r]);

  const float* suh0 = all_suh + ((size_t)expert * (2 * K) + k_off);
  const float* suh1 = suh0 + K;

  uint16_t* dst0 = out_a0 + ((size_t)slot * K + k_off);
  uint16_t* dst1 = out_a1 + ((size_t)slot * K + k_off);

  float v0[4], v1[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    v0[r] = xv[r] * suh0[32 * r];
    v1[r] = xv[r] * suh1[32 * r];
  }
  r4d_fwht128_wave(v0, lane);
  r4d_fwht128_wave(v1, lane);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float p0 = v0[r] * scale;
    float p1 = v1[r] * scale;
    asm("" : "+v"(p0));
    asm("" : "+v"(p1));
    dst0[32 * r] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(p0));
    dst1[32 * r] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(p1));
  }
}

// ------------------------------------------------------------------------------------------------
// 3. Fused silu_mul + Trellis Input Transform for down (K=640, parts=1)
// ------------------------------------------------------------------------------------------------
// ROUND_SILU: silu(gate) is rounded to bf16 before the multiply by up (HF and the host-routed path: two roundings); false
// keeps qwen4_moe's single rounding of gate * sigmoid(gate) * up.
template <int INTER, bool ROUND_SILU>
__global__ __launch_bounds__(32) void GroupedSiluMulTrellisInputDownKernel(
    const uint16_t* __restrict__ gu,
    const int32_t* __restrict__ ids_sorted,
    const float* __restrict__ all_suh_down,
    uint16_t* __restrict__ out_a0,
    float scale) {
  const int lane = static_cast<int>(threadIdx.x);
  const int k_blk = static_cast<int>(blockIdx.x);  // 0..INTER/128-1
  const int slot = static_cast<int>(blockIdx.y);   // 0..top_k-1
  const int expert = ids_sorted[slot];

  const int64_t k_off = static_cast<int64_t>(k_blk) * 128 + lane;
  const uint16_t* gu_expert = gu + ((size_t)slot * (2 * INTER) + k_off);

  float xv[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float g = Bf16BitsToFloat(gu_expert[32 * r]);
    const float u = Bf16BitsToFloat(gu_expert[INTER + 32 * r]);
    const float h = ROUND_SILU ? Bf16BitsToFloat(r4d_tq_bf16_rn(Bf16BitsToFloat(r4d_tq_bf16_rn(g / (1.0f + expf(-g)))) * u))
                               : Bf16BitsToFloat(r4d_tq_bf16_rn(g * TqSigmoid(g) * u));
    xv[r] = h;
  }

  const float* suh = all_suh_down + ((size_t)expert * INTER + k_off);
  uint16_t* dst = out_a0 + ((size_t)slot * INTER + k_off);

  float v[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) v[r] = xv[r] * suh[32 * r];
  r4d_fwht128_wave(v, lane);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float p = v[r] * scale;
    asm("" : "+v"(p));
    dst[32 * r] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(p));
  }
}

// ------------------------------------------------------------------------------------------------
// 4. Grouped Trellis GEMV M=1 Kernel template
// ------------------------------------------------------------------------------------------------
template <int KB, int K, int N, int n_split, int SK, int SKG, int U,
          size_t w_per, size_t svh_per, size_t ws_per, size_t tickets_per>
__global__ __launch_bounds__(256) void GroupedGemmTrellisM1Kernel(
    const unsigned short* __restrict__ A0_base,
    const unsigned short* __restrict__ A1_base,
    const unsigned* __restrict__ W_base,
    const float* __restrict__ svh_base,
    const int32_t* __restrict__ expert_ids,
    uint16_t* __restrict__ Cv_base,
    float* __restrict__ ws_base,
    unsigned* __restrict__ tickets_base,
    float out_scale) {

  constexpr int WV = 4;
  constexpr int NP = 1;
  constexpr int MT = 1;
  constexpr int BLK = 64 * KB;
  constexpr int Wc = WV * NP * 32;  // 128
  constexpr int kt_total = K / 16;
  constexpr int ktw = kt_total / (SK * SKG);
  constexpr int steps = ktw / U;

  extern __shared__ float red[];
  const int tid = threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int col_local = wave / SK, ksplit = wave - col_local * SK;

  const int expert_slot = blockIdx.z;
  const int expert = expert_ids[expert_slot];

  const int n0 = blockIdx.x * Wc;
  const int pair0 = n0 / 32 + col_local * NP;
  const int kt0 = ((int)blockIdx.y * SK + ksplit) * ktw;

  const unsigned* W = W_base + (size_t)expert * w_per;
  const float* svh = svh_base + (size_t)expert * svh_per;
  uint16_t* Cv = Cv_base + (size_t)expert_slot * N;
  float* ws = ws_base + (size_t)expert_slot * ws_per;
  unsigned* tickets = tickets_base + (size_t)expert * tickets_per;

  const unsigned short* A_part = (n0 >= n_split && A1_base != nullptr) ? (A1_base + (size_t)expert_slot * K)
                                                                      : (A0_base + (size_t)expert_slot * K);

  v8f acc[2];
  acc[0] = (v8f)(0.f);
  acc[1] = (v8f)(0.f);

  {
    r4d_gbyte wb = (r4d_gbyte)(const unsigned char*)W + ((size_t)pair0 * kt_total + kt0) * BLK;
    r4d_gbyte abase = (r4d_gbyte)(const unsigned char*)A_part + (size_t)kt0 * 32;

    constexpr int NOFF = KB == 4 ? 2 : KB == 3 ? 4 : 5;
    unsigned woff[NOFF];
    if constexpr (KB == 4) {
      woff[0] = r4d_trellis_k4_off_ab(lane);
      woff[1] = r4d_trellis_k4_off_p(lane);
    } else if constexpr (KB == 3) {
#pragma unroll
      for (int i = 0; i < 4; ++i) woff[i] = r4d_trellis_k3_word(lane, i) * 4u;
    } else {
#pragma unroll
      for (int i = 0; i < 5; ++i) woff[i] = r4d_trellis_k5_word(lane, i) * 4u;
    }

    const unsigned k5sh = r4d_trellis_k5_shift(lane);
    unsigned aoff = (4u * (unsigned)(lane >> 4)) * 2u;

    auto load = [&](r4d_tq_stage<KB, 1, U, 1>& s, int ahead) {
      const size_t wo = (size_t)ahead * (U * BLK), ao = (size_t)ahead * (U * 32);
      r4d_gbyte b = wb + wo;
      r4d_tq_opaque(b);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if constexpr (KB == 4) {
          s.ab[0][u] = r4d_tq_load<unsigned long long, true>(b, woff[0], u * BLK);
          s.p[0][u] = r4d_tq_load<unsigned, true>(b, woff[1], u * BLK);
        } else if constexpr (KB == 3) {
#pragma unroll
          for (int i = 0; i < 4; ++i) s.w[0][u][i] = r4d_tq_load<unsigned, true>(b, woff[i], u * BLK);
        } else {
#pragma unroll
          for (int i = 0; i < 5; ++i) s.w[0][u][i] = r4d_tq_load<unsigned, true>(b, woff[i], u * BLK);
        }
      }
      r4d_gbyte a = abase + ao;
      r4d_tq_opaque(a);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        union { unsigned long long w[2]; v8h f; } x;
        x.w[0] = r4d_tq_load<unsigned long long, false>(a, aoff, u * 32);
        x.w[1] = r4d_tq_load<unsigned long long, false>(a, aoff, u * 32 + 16);
        s.af[0][u] = x.f;
      }
    };

    auto advance = [&](int steps_done) {
      wb += (size_t)steps_done * (U * BLK);
      r4d_tq_opaque(wb);
      abase += (size_t)steps_done * (U * 32);
      r4d_tq_opaque(abase);
#pragma unroll
      for (int i = 0; i < NOFF; ++i) r4d_tq_opaque_v(woff[i]);
      r4d_tq_opaque_v(aoff);
    };

    auto compute = [&](r4d_tq_stage<KB, 1, U, 1>& s) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        v8h f0, f1;
        if constexpr (KB == 4)
          r4d_trellis_k4_decode(s.p[0][u], (unsigned)s.ab[0][u], (unsigned)(s.ab[0][u] >> 32), f0, f1);
        else if constexpr (KB == 3)
          r4d_trellis_k3_decode(s.w[0][u], k5sh, f0, f1);
        else
          r4d_trellis_k5_decode(s.w[0][u], k5sh, f0, f1);

        acc[0] = r4d_tq_mma(s.af[0][u], f0, acc[0]);
        acc[1] = r4d_tq_mma(s.af[0][u], f1, acc[1]);
      }
    };

    r4d_tq_stage<KB, 1, U, 1> s0, s1;
    load(s0, 0);
    int st = 0;
    for (; st + 1 < steps; st += 2) {
      load(s1, 1);
      __builtin_amdgcn_sched_barrier(0);
      compute(s0);
      load(s0, __builtin_amdgcn_readfirstlane(st + 2 < steps ? 2 : 1));
      __builtin_amdgcn_sched_barrier(0);
      compute(s1);
      advance(2);
    }
    if (st < steps) compute(s0);
  }

  // Epilogue for M = 1:
  const int nthreads = WV * SK * WAVE32;
  const int pair_col = col_local * 32;

  if (lane < 16) {
    const int t = (lane >> 3) & 1, c = lane & 7;
    red[(ksplit * 8 + 0) * Wc + pair_col + 16 * t + c] = acc[0][0];
    red[(ksplit * 8 + 0) * Wc + pair_col + 16 * t + 8 + c] = acc[1][0];
  }
  r4d_tq_sync_lds();

  for (int idx = tid; idx < Wc; idx += nthreads) {
    float v = red[(0 * 8 + 0) * Wc + idx] + red[(1 * 8 + 0) * Wc + idx];
    ws[(size_t)blockIdx.y * N + n0 + idx] = v;
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned old = atomicAdd(&tickets[n0 / 128], 1u);
    const bool last = (old == (unsigned)SKG - 1);
    if (last) tickets[n0 / 128] = 0u;
    red[0] = last ? 1.f : 0.f;
  }
  __syncthreads();
  if (red[0] == 0.f) return;

  __threadfence();

  if (wave == 0) {
    float v[4];
    float sv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int n = n0 + lane + 32 * q;
      float x = 0.f;
#pragma unroll
      for (int y = 0; y < SKG; ++y) x += ws[(size_t)y * N + n];
      v[q] = x;
      sv[q] = svh[n];
    }
    r4d_tq_finish(v, lane, sv, Cv, n0, out_scale);
  }
}

// ------------------------------------------------------------------------------------------------
// 5. Grouped Combine Kernel
// ------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void GroupedMoeDecodeCombineKernel(
    const uint16_t* __restrict__ yp,
    const float* __restrict__ weights_sorted,
    const uint16_t* __restrict__ shared_y,
    const uint16_t* __restrict__ shared_gate_logit,
    uint16_t* __restrict__ out,
    int top_k, int hidden) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j >= top_k) break;
    acc += Bf16BitsToFloat(yp[(size_t)j * hidden + d]) * weights_sorted[j];
  }
  if (shared_y != nullptr) {
    const float gate = Bf16BitsToFloat(r4d_tq_bf16_rn(TqSigmoid(Bf16BitsToFloat(shared_gate_logit[0]))));
    acc += Bf16BitsToFloat(r4d_tq_bf16_rn(gate * Bf16BitsToFloat(shared_y[d])));
  }
  out[d] = r4d_tq_bf16_rn(acc);
}

// Router-order combine (qwen3_5_moe): sums the experts in the order the router ranked them (j = 0 the highest score), exactly like the
// host-routed q4x_moe_combine_bf16, so the fp32 sum -- and its single bf16 rounding -- is bit-identical to that path. yp rows are in
// SORTED-expert order; rank[j] says where router slot j sits there.
__global__ __launch_bounds__(256) void GroupedMoeDecodeCombineRouterOrderKernel(
    const uint16_t* __restrict__ yp, const float* __restrict__ weights, const int32_t* __restrict__ rank,
    const uint16_t* __restrict__ shared_y, const uint16_t* __restrict__ shared_gate_logit, uint16_t* __restrict__ out, int top_k,
    int hidden) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j >= top_k) break;
    acc += Bf16BitsToFloat(yp[(size_t)rank[j] * hidden + d]) * weights[j];
  }
  if (shared_y != nullptr) {
    const float gate = Bf16BitsToFloat(r4d_tq_bf16_rn(TqSigmoid(Bf16BitsToFloat(shared_gate_logit[0]))));
    acc += Bf16BitsToFloat(r4d_tq_bf16_rn(gate * Bf16BitsToFloat(shared_y[d])));
  }
  out[d] = r4d_tq_bf16_rn(acc);
}

// ------------------------------------------------------------------------------------------------
// 6. M-row grouped MoE (a speculative verify window): see moe_trellis_grouped.h
// ------------------------------------------------------------------------------------------------
namespace mr = r4dx::model::qwen4moe;

// One workgroup: sorts the n = rows * top_k (token, expert) pairs by (expert, source slot) and writes the plan.
__global__ __launch_bounds__(256) void MoePlanRowsKernel(const int32_t* __restrict__ ids, int32_t* __restrict__ plan, int n,
                                                         int top_k) {
  __shared__ int s_key[256];
  __shared__ int s_exp[256];
  __shared__ int s_flag[256];
  const int p = static_cast<int>(threadIdx.x);
  s_key[p] = p < n ? ids[p] * 256 + p : 0x7FFFFFFF;
  __syncthreads();
  int r = 0;
  if (p < n) {
    const int my = s_key[p];
    for (int q = 0; q < n; ++q) r += (s_key[q] < my) ? 1 : 0;
    s_exp[r] = ids[p];
    plan[mr::kMoePlanPairExpert + r] = ids[p];
    plan[mr::kMoePlanPairToken + r] = p / top_k;
    plan[mr::kMoePlanPosOfSrc + p] = r;
  }
  __syncthreads();
  // p is now a SORTED position
  const bool is_start = p < n && (p == 0 || s_exp[p] != s_exp[p - 1]);
  s_flag[p] = is_start ? 1 : 0;
  __syncthreads();
  if (p < n) {
    int gid = -1;
    for (int q = 0; q <= p; ++q) gid += s_flag[q];
    if (is_start) {
      const int e = s_exp[p];
      int cnt = 1;
      while (p + cnt < n && s_exp[p + cnt] == e) ++cnt;
      plan[mr::kMoePlanGrpExpert + gid] = e;
      plan[mr::kMoePlanGrpStart + gid] = p;
      plan[mr::kMoePlanGrpCount + gid] = cnt;
    }
    if (p == n - 1) plan[mr::kMoePlanNGroups] = gid + 1;
  }
}

// Large plan (prefill chunks): two launches, each expert's pairs found by scanning the ids, no sort.
//   1. MoePlanCountKernel, grid = experts: counts[e] = number of pairs routed to e.
//   2. MoePlanBuildKernel, grid = experts: block e takes the counts of the experts before it (start of its pairs in the sorted order, first
//      of its groups), then walks the ids in source order with a block scan and writes its pairs; group g of an expert holds sorted pairs
//      [16 g, 16 g + 16). Block 0 also writes the group total. Sorted order = (expert, source slot), as MoePlanRowsKernel's.
__global__ __launch_bounds__(256) void MoePlanCountKernel(const int32_t* __restrict__ ids, int32_t* __restrict__ counts, int n) {
  __shared__ int s_part[8];
  const int e = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  int c = 0;
  for (int p = tid; p < n; p += 256) c += ids[p] == e ? 1 : 0;
  for (int o = 16; o; o >>= 1) c += __shfl_xor(c, o, 32);
  if ((tid & 31) == 0) s_part[tid >> 5] = c;
  __syncthreads();
  if (tid == 0) {
    int t = 0;
    for (int i = 0; i < 8; ++i) t += s_part[i];
    counts[e] = t;
  }
}

__global__ __launch_bounds__(256) void MoePlanBuildKernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ counts,
                                                          int32_t* __restrict__ plan, int n, int top_k, int experts,
                                                          int group_rows) {
  __shared__ int s_wave[8];
  __shared__ int s_red[2];
  const int e = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), lane = tid & 31, wave = tid >> 5;
  if (tid == 0) {
    int start = 0, grp = 0, total = 0;
    for (int i = 0; i < experts; ++i) {
      const int ci = counts[i];
      const int ng = (ci + group_rows - 1) / group_rows;
      if (i < e) {
        start += ci;
        grp += ng;
      }
      total += ng;
    }
    s_red[0] = start;
    s_red[1] = grp;
    if (e == 0) plan[mr::kMoePlanNGroups] = total;
  }
  __syncthreads();
  const int start = s_red[0], grp = s_red[1], cnt = counts[e];
  int run = 0;
  for (int base = 0; base < n; base += 256) {
    const int p = base + tid;
    const bool m = p < n && ids[p] == e;
    const unsigned mask = static_cast<unsigned>(__builtin_amdgcn_ballot_w32(m));  // wave32 (the 64-bit __ballot is wrong here)
    const int rank_in_wave = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_wave[wave] = __popc(mask);
    __syncthreads();
    int before = 0, total = 0;
    for (int w = 0; w < 8; ++w) {
      if (w < wave) before += s_wave[w];
      total += s_wave[w];
    }
    if (m) {
      const int r = start + run + before + rank_in_wave;
      plan[mr::kMoePlanPairExpert + r] = e;
      plan[mr::kMoePlanPairToken + r] = p / top_k;
      plan[mr::kMoePlanPosOfSrc + p] = r;
    }
    run += total;
    __syncthreads();
  }
  for (int g = tid; g * group_rows < cnt; g += 256) {
    plan[mr::kMoePlanGrpExpert + grp + g] = e;
    plan[mr::kMoePlanGrpStart + grp + g] = start + group_rows * g;
    plan[mr::kMoePlanGrpCount + grp + g] = min(group_rows, cnt - group_rows * g);
  }
}
template <int K, int KWAVES = 1>
__global__ __launch_bounds__(32 * KWAVES) void GroupedTrellisInputGateUpRowsKernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ plan, const float* __restrict__ all_suh,
    uint16_t* __restrict__ out_a0, uint16_t* __restrict__ out_a1, float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int k_blk = static_cast<int>(blockIdx.x) * KWAVES + wave;
  const int p = static_cast<int>(blockIdx.y);  // sorted pair
  const int expert = plan[mr::kMoePlanPairExpert + p];
  const int tok = plan[mr::kMoePlanPairToken + p];
  const int64_t k_off = static_cast<int64_t>(k_blk) * 128 + lane;
  const uint16_t* x_blk = x + static_cast<size_t>(tok) * K + k_off;
  float xv[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) xv[r] = Bf16BitsToFloat(x_blk[32 * r]);
  const float* suh0 = all_suh + ((size_t)expert * (2 * K) + k_off);
  const float* suh1 = suh0 + K;
  uint16_t* dst0 = out_a0 + ((size_t)p * K + k_off);
  uint16_t* dst1 = out_a1 + ((size_t)p * K + k_off);
  float v0[4], v1[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    v0[r] = xv[r] * suh0[32 * r];
    v1[r] = xv[r] * suh1[32 * r];
  }
  r4d_fwht128_wave(v0, lane);
  r4d_fwht128_wave(v1, lane);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float p0 = v0[r] * scale;
    float p1 = v1[r] * scale;
    asm("" : "+v"(p0));
    asm("" : "+v"(p1));
    dst0[32 * r] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(p0));
    dst1[32 * r] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(p1));
  }
}

template <int INTER, int KWAVES = 1>
__global__ __launch_bounds__(32 * KWAVES) void GroupedSiluMulTrellisInputDownRowsKernel(
    const uint16_t* __restrict__ gu, const int32_t* __restrict__ plan, const float* __restrict__ all_suh_down,
    uint16_t* __restrict__ out_a0, float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int k_blk = static_cast<int>(blockIdx.x) * KWAVES + wave;
  const int p = static_cast<int>(blockIdx.y);
  const int expert = plan[mr::kMoePlanPairExpert + p];
  const int64_t k_off = static_cast<int64_t>(k_blk) * 128 + lane;
  const uint16_t* gu_row = gu + ((size_t)p * (2 * INTER) + k_off);
  float xv[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float g = Bf16BitsToFloat(gu_row[32 * r]);
    const float u = Bf16BitsToFloat(gu_row[INTER + 32 * r]);
    xv[r] = Bf16BitsToFloat(r4d_tq_bf16_rn(Bf16BitsToFloat(r4d_tq_bf16_rn(g / (1.0f + expf(-g)))) * u));
  }
  const float* suh = all_suh_down + ((size_t)expert * INTER + k_off);
  uint16_t* dst = out_a0 + ((size_t)p * INTER + k_off);
  float v[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) v[r] = xv[r] * suh[32 * r];
  r4d_fwht128_wave(v, lane);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float q = v[r] * scale;
    asm("" : "+v"(q));
    dst[32 * r] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(q));
  }
}

template <int KB, int K, int N, int SK, int U, int ACTIVE_MT>
__device__ __forceinline__ void GroupedTrellisSkg1RunMt(
    const unsigned short* __restrict__ A_part, const unsigned* __restrict__ W, const float* __restrict__ svh,
    uint16_t* __restrict__ Cv, float* red, int nrows, int n0, int kt0, int pair0, int col_local, int ksplit, int wave,
    int lane, float out_scale) {
  constexpr int WV = 4;
  constexpr int NP = 1;
  constexpr int BLK = 64 * KB;
  constexpr int Wc = WV * NP * 32;  // 128
  constexpr int kt_total = K / 16;
  constexpr int ktw = kt_total / SK;
  constexpr int steps = ktw / U;

  v8f acc[ACTIVE_MT][2];
#pragma unroll
  for (int m = 0; m < ACTIVE_MT; ++m) {
    acc[m][0] = (v8f)(0.f);
    acc[m][1] = (v8f)(0.f);
  }
  {
    r4d_gbyte wb = (r4d_gbyte)(const unsigned char*)W + ((size_t)pair0 * kt_total + kt0) * BLK;
    r4d_gbyte abase = (r4d_gbyte)(const unsigned char*)A_part + (size_t)kt0 * 32;

    constexpr int NOFF = KB == 4 ? 2 : KB == 3 ? 4 : 5;
    unsigned woff[NOFF];
    if constexpr (KB == 4) {
      woff[0] = r4d_trellis_k4_off_ab(lane);
      woff[1] = r4d_trellis_k4_off_p(lane);
    } else if constexpr (KB == 3) {
#pragma unroll
      for (int i = 0; i < 4; ++i) woff[i] = r4d_trellis_k3_word(lane, i) * 4u;
    } else {
#pragma unroll
      for (int i = 0; i < 5; ++i) woff[i] = r4d_trellis_k5_word(lane, i) * 4u;
    }

    const unsigned k5sh = r4d_trellis_k5_shift(lane);
    unsigned aoff[ACTIVE_MT];
#pragma unroll
    for (int m = 0; m < ACTIVE_MT; ++m) {
      const int m_rows = min(16, nrows - m * 16);
      const int arow = m * 16 + min(lane & 15, m_rows - 1);
      aoff[m] = (unsigned)arow * (unsigned)(K * 2) + (4u * (unsigned)(lane >> 4)) * 2u;
    }

    auto load = [&](r4d_tq_stage<KB, 1, U, ACTIVE_MT>& s, int ahead) {
      const size_t wo = (size_t)ahead * (U * BLK), ao = (size_t)ahead * (U * 32);
      r4d_gbyte b = wb + wo;
      r4d_tq_opaque(b);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if constexpr (KB == 4) {
          s.ab[0][u] = r4d_tq_load<unsigned long long, true>(b, woff[0], u * BLK);
          s.p[0][u] = r4d_tq_load<unsigned, true>(b, woff[1], u * BLK);
        } else if constexpr (KB == 3) {
#pragma unroll
          for (int i = 0; i < 4; ++i) s.w[0][u][i] = r4d_tq_load<unsigned, true>(b, woff[i], u * BLK);
        } else {
#pragma unroll
          for (int i = 0; i < 5; ++i) s.w[0][u][i] = r4d_tq_load<unsigned, true>(b, woff[i], u * BLK);
        }
      }
      r4d_gbyte a = abase + ao;
      r4d_tq_opaque(a);
#pragma unroll
      for (int m = 0; m < ACTIVE_MT; ++m) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
          union { unsigned long long w[2]; v8h f; } x;
          x.w[0] = r4d_tq_load<unsigned long long, false>(a, aoff[m], u * 32);
          x.w[1] = r4d_tq_load<unsigned long long, false>(a, aoff[m], u * 32 + 16);
          s.af[m][u] = x.f;
        }
      }
    };

    auto advance = [&](int steps_done) {
      wb += (size_t)steps_done * (U * BLK);
      r4d_tq_opaque(wb);
      abase += (size_t)steps_done * (U * 32);
      r4d_tq_opaque(abase);
#pragma unroll
      for (int i = 0; i < NOFF; ++i) r4d_tq_opaque_v(woff[i]);
#pragma unroll
      for (int m = 0; m < ACTIVE_MT; ++m) r4d_tq_opaque_v(aoff[m]);
    };

    auto compute = [&](r4d_tq_stage<KB, 1, U, ACTIVE_MT>& s) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        v8h f0, f1;
        if constexpr (KB == 4)
          r4d_trellis_k4_decode(s.p[0][u], (unsigned)s.ab[0][u], (unsigned)(s.ab[0][u] >> 32), f0, f1);
        else if constexpr (KB == 3)
          r4d_trellis_k3_decode(s.w[0][u], k5sh, f0, f1);
        else
          r4d_trellis_k5_decode(s.w[0][u], k5sh, f0, f1);
#pragma unroll
        for (int m = 0; m < ACTIVE_MT; ++m) {
          acc[m][0] = r4d_tq_mma(s.af[m][u], f0, acc[m][0]);
          acc[m][1] = r4d_tq_mma(s.af[m][u], f1, acc[m][1]);
        }
      }
    };

    r4d_tq_stage<KB, 1, U, ACTIVE_MT> s0, s1;
    load(s0, 0);
    int st = 0;
    for (; st + 1 < steps; st += 2) {
      load(s1, 1);
      __builtin_amdgcn_sched_barrier(0);
      compute(s0);
      load(s0, __builtin_amdgcn_readfirstlane(st + 2 < steps ? 2 : 1));
      __builtin_amdgcn_sched_barrier(0);
      compute(s1);
      advance(2);
    }
    if (st < steps) compute(s0);
  }

  float sv[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) sv[q] = svh[n0 + lane + 32 * q];

  const int pair_col = col_local * 32;
  const int l16 = lane & 15, half = lane >> 4;
  const int t = (l16 >> 3) & 1, c = l16 & 7;
#pragma unroll
  for (int m = 0; m < ACTIVE_MT; ++m) {
    const int m_rows = min(16, nrows - m * 16);
    if (m > 0) r4d_tq_sync_lds();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = 8 * half + i;
      if (row < m_rows) {
        red[(ksplit * 16 + row) * Wc + pair_col + 16 * t + c] = acc[m][0][i];
        red[(ksplit * 16 + row) * Wc + pair_col + 16 * t + 8 + c] = acc[m][1][i];
      }
    }
    r4d_tq_sync_lds();
    for (int r = wave; r < m_rows; r += 8) {
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col = lane + 32 * q;
        v[q] = red[(0 * 16 + r) * Wc + col] + red[(1 * 16 + r) * Wc + col];
      }
      r4d_tq_finish(v, lane, sv, Cv + (size_t)(m * 16 + r) * N, n0, out_scale);
    }
  }
}

// The M = 1 grouped GEMV (GroupedGemmTrellisM1Kernel) with the WMMA tile's 16 rows carrying the group's pairs instead of 16 copies
// of one: lane l of an A fragment reads row min(l % 16, count - 1) of the group, so each routed expert's weights are decoded and
// streamed once for all of its rows. Per row the arithmetic is the M = 1 kernel's (same k order, same split-group sums), so a row's
// result does not depend on the other rows. Block = 128 columns x (SK = 2 k-split waves) x 4 column waves, as there.
//   grid (N / 128, SKG, max_groups); blocks of a group past the plan's n_groups return at once.
template <int KB, int K, int N, int n_split, int SK, int SKG, int U, size_t w_per, size_t svh_per, int MAX_MT = 1>
__global__ __launch_bounds__(256) void GroupedGemmTrellisMRKernel(
    const unsigned short* __restrict__ A0_base, const unsigned short* __restrict__ A1_base,
    const unsigned* __restrict__ W_base, const float* __restrict__ svh_base, const int32_t* __restrict__ plan,
    uint16_t* __restrict__ Cv_base, float* __restrict__ ws_base, unsigned* __restrict__ tickets_base, float out_scale) {
  static_assert(SK == 2, "the in-block k-split sum below adds exactly two waves");
  static_assert(MAX_MT == 1 || SKG == 1, "MAX_MT > 1 is only supported at SKG == 1");
  constexpr int WV = 4;
  constexpr int NP = 1;
  constexpr int BLK = 64 * KB;
  constexpr int Wc = WV * NP * 32;  // 128
  constexpr int kt_total = K / 16;
  constexpr int ktw = kt_total / (SK * SKG);
  constexpr int steps = ktw / U;

  extern __shared__ float red[];  // [SK][16 rows][Wc]
  const int g = static_cast<int>(blockIdx.z);
  if (g >= plan[mr::kMoePlanNGroups]) return;  // uniform per block: before any barrier
  const int tid = threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int col_local = wave / SK, ksplit = wave - col_local * SK;

  const int expert = plan[mr::kMoePlanGrpExpert + g];
  const int p0 = plan[mr::kMoePlanGrpStart + g];
  const int nrows = plan[mr::kMoePlanGrpCount + g];

  const int n0 = blockIdx.x * Wc;
  const int pair0 = n0 / 32 + col_local * NP;
  const int kt0 = ((int)blockIdx.y * SK + ksplit) * ktw;

  const unsigned* W = W_base + (size_t)expert * w_per;
  const float* svh = svh_base + (size_t)expert * svh_per;
  uint16_t* Cv = Cv_base + (size_t)p0 * N;
  float* ws = ws_base + (size_t)g * (size_t)SKG * 16 * N;
  unsigned* tickets = tickets_base + (size_t)g * (N / 128);

  const unsigned short* A_part = ((n0 >= n_split && A1_base != nullptr) ? A1_base : A0_base) + (size_t)p0 * K;

  if constexpr (SKG == 1) {
    if constexpr (MAX_MT == 1) {
      GroupedTrellisSkg1RunMt<KB, K, N, SK, U, 1>(A_part, W, svh, Cv, red, nrows, n0, kt0, pair0, col_local, ksplit,
                                                  wave, lane, out_scale);
    } else if constexpr (MAX_MT == 2) {
      if (nrows <= 16) {
        GroupedTrellisSkg1RunMt<KB, K, N, SK, U, 1>(A_part, W, svh, Cv, red, nrows, n0, kt0, pair0, col_local, ksplit,
                                                    wave, lane, out_scale);
      } else {
        GroupedTrellisSkg1RunMt<KB, K, N, SK, U, 2>(A_part, W, svh, Cv, red, nrows, n0, kt0, pair0, col_local, ksplit,
                                                    wave, lane, out_scale);
      }
    } else {
      if (nrows <= 16) {
        GroupedTrellisSkg1RunMt<KB, K, N, SK, U, 1>(A_part, W, svh, Cv, red, nrows, n0, kt0, pair0, col_local, ksplit,
                                                    wave, lane, out_scale);
      } else if (nrows <= 32) {
        GroupedTrellisSkg1RunMt<KB, K, N, SK, U, 2>(A_part, W, svh, Cv, red, nrows, n0, kt0, pair0, col_local, ksplit,
                                                    wave, lane, out_scale);
      } else if (nrows <= 48) {
        GroupedTrellisSkg1RunMt<KB, K, N, SK, U, 3>(A_part, W, svh, Cv, red, nrows, n0, kt0, pair0, col_local, ksplit,
                                                    wave, lane, out_scale);
      } else {
        GroupedTrellisSkg1RunMt<KB, K, N, SK, U, 4>(A_part, W, svh, Cv, red, nrows, n0, kt0, pair0, col_local, ksplit,
                                                    wave, lane, out_scale);
      }
    }
    return;
  }

  v8f acc[2];
  acc[0] = (v8f)(0.f);
  acc[1] = (v8f)(0.f);

  {
    r4d_gbyte wb = (r4d_gbyte)(const unsigned char*)W + ((size_t)pair0 * kt_total + kt0) * BLK;
    r4d_gbyte abase = (r4d_gbyte)(const unsigned char*)A_part + (size_t)kt0 * 32;

    constexpr int NOFF = KB == 4 ? 2 : KB == 3 ? 4 : 5;
    unsigned woff[NOFF];
    if constexpr (KB == 4) {
      woff[0] = r4d_trellis_k4_off_ab(lane);
      woff[1] = r4d_trellis_k4_off_p(lane);
    } else if constexpr (KB == 3) {
#pragma unroll
      for (int i = 0; i < 4; ++i) woff[i] = r4d_trellis_k3_word(lane, i) * 4u;
    } else {
#pragma unroll
      for (int i = 0; i < 5; ++i) woff[i] = r4d_trellis_k5_word(lane, i) * 4u;
    }

    const unsigned k5sh = r4d_trellis_k5_shift(lane);
    const int arow = min(lane & 15, nrows - 1);
    unsigned aoff = (unsigned)arow * (unsigned)(K * 2) + (4u * (unsigned)(lane >> 4)) * 2u;

    auto load = [&](r4d_tq_stage<KB, 1, U, 1>& s, int ahead) {
      const size_t wo = (size_t)ahead * (U * BLK), ao = (size_t)ahead * (U * 32);
      r4d_gbyte b = wb + wo;
      r4d_tq_opaque(b);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if constexpr (KB == 4) {
          s.ab[0][u] = r4d_tq_load<unsigned long long, true>(b, woff[0], u * BLK);
          s.p[0][u] = r4d_tq_load<unsigned, true>(b, woff[1], u * BLK);
        } else if constexpr (KB == 3) {
#pragma unroll
          for (int i = 0; i < 4; ++i) s.w[0][u][i] = r4d_tq_load<unsigned, true>(b, woff[i], u * BLK);
        } else {
#pragma unroll
          for (int i = 0; i < 5; ++i) s.w[0][u][i] = r4d_tq_load<unsigned, true>(b, woff[i], u * BLK);
        }
      }
      r4d_gbyte a = abase + ao;
      r4d_tq_opaque(a);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        union { unsigned long long w[2]; v8h f; } x;
        x.w[0] = r4d_tq_load<unsigned long long, false>(a, aoff, u * 32);
        x.w[1] = r4d_tq_load<unsigned long long, false>(a, aoff, u * 32 + 16);
        s.af[0][u] = x.f;
      }
    };

    auto advance = [&](int steps_done) {
      wb += (size_t)steps_done * (U * BLK);
      r4d_tq_opaque(wb);
      abase += (size_t)steps_done * (U * 32);
      r4d_tq_opaque(abase);
#pragma unroll
      for (int i = 0; i < NOFF; ++i) r4d_tq_opaque_v(woff[i]);
      r4d_tq_opaque_v(aoff);
    };

    auto compute = [&](r4d_tq_stage<KB, 1, U, 1>& s) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        v8h f0, f1;
        if constexpr (KB == 4)
          r4d_trellis_k4_decode(s.p[0][u], (unsigned)s.ab[0][u], (unsigned)(s.ab[0][u] >> 32), f0, f1);
        else if constexpr (KB == 3)
          r4d_trellis_k3_decode(s.w[0][u], k5sh, f0, f1);
        else
          r4d_trellis_k5_decode(s.w[0][u], k5sh, f0, f1);
        acc[0] = r4d_tq_mma(s.af[0][u], f0, acc[0]);
        acc[1] = r4d_tq_mma(s.af[0][u], f1, acc[1]);
      }
    };

    r4d_tq_stage<KB, 1, U, 1> s0, s1;
    load(s0, 0);
    int st = 0;
    for (; st + 1 < steps; st += 2) {
      load(s1, 1);
      __builtin_amdgcn_sched_barrier(0);
      compute(s0);
      load(s0, __builtin_amdgcn_readfirstlane(st + 2 < steps ? 2 : 1));
      __builtin_amdgcn_sched_barrier(0);
      compute(s1);
      advance(2);
    }
    if (st < steps) compute(s0);
  }

  // Epilogue. C tile (16 x 16, one per half pair): lane l holds column l % 16 of rows 8 * (l / 16) + i in element i; the trellis
  // decode's column order within the pair is the one the M = 1 epilogue writes (16t + c / 16t + 8 + c).
  const int nthreads = WV * SK * WAVE32;
  const int pair_col = col_local * 32;
  {
    const int l16 = lane & 15, half = lane >> 4;
    const int t = (l16 >> 3) & 1, c = l16 & 7;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = 8 * half + i;
      if (row < nrows) {
        red[(ksplit * 16 + row) * Wc + pair_col + 16 * t + c] = acc[0][i];
        red[(ksplit * 16 + row) * Wc + pair_col + 16 * t + 8 + c] = acc[1][i];
      }
    }
  }
  r4d_tq_sync_lds();

  for (int idx = tid; idx < nrows * Wc; idx += nthreads) {
    const int r = idx / Wc, col = idx - r * Wc;
    ws[((size_t)blockIdx.y * 16 + r) * N + n0 + col] = red[(0 * 16 + r) * Wc + col] + red[(1 * 16 + r) * Wc + col];
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned old = atomicAdd(&tickets[n0 / 128], 1u);
    const bool last = (old == (unsigned)SKG - 1);
    if (last) tickets[n0 / 128] = 0u;
    red[0] = last ? 1.f : 0.f;
  }
  __syncthreads();
  if (red[0] == 0.f) return;
  __threadfence();

  for (int r = wave; r < nrows; r += 8) {
    float v[4], sv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int n = n0 + lane + 32 * q;
      float x = 0.f;
#pragma unroll
      for (int y = 0; y < SKG; ++y) x += ws[((size_t)y * 16 + r) * N + n];
      v[q] = x;
      sv[q] = svh[n];
    }
    r4d_tq_finish(v, lane, sv, Cv + (size_t)r * N, n0, out_scale);
  }
}

__global__ __launch_bounds__(256) void GroupedMoeCombineRowsRouterOrderKernel(
    const uint16_t* __restrict__ yp, const float* __restrict__ weights, const int32_t* __restrict__ plan,
    const uint16_t* __restrict__ shared_y, const uint16_t* __restrict__ shared_gate_logit, uint16_t* __restrict__ out,
    int top_k, int hidden) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (d >= hidden) return;
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j >= top_k) break;
    const int pos = plan[mr::kMoePlanPosOfSrc + t * top_k + j];
    acc += Bf16BitsToFloat(yp[(size_t)pos * hidden + d]) * weights[t * top_k + j];
  }
  if (shared_y != nullptr) {
    const float gate = Bf16BitsToFloat(r4d_tq_bf16_rn(TqSigmoid(Bf16BitsToFloat(shared_gate_logit[t]))));
    acc += Bf16BitsToFloat(r4d_tq_bf16_rn(gate * Bf16BitsToFloat(shared_y[(size_t)t * hidden + d])));
  }
  out[(size_t)t * hidden + d] = r4d_tq_bf16_rn(acc);
}

}  // namespace

namespace r4dx {
namespace model {
namespace qwen4moe {

hipError_t GroupedMoeDecodeSort(const int32_t* ids_in, const float* weights_in,
                                int32_t* ids_sorted_out, float* weights_sorted_out,
                                int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  if (top_k > 16) return hipErrorInvalidValue;  // s_ids[16] / one lane per selected expert
  hipLaunchKernelGGL(GroupedMoeDecodeSortKernel, dim3(1), dim3(32), 0, static_cast<hipStream_t>(stream),
                     ids_in, weights_in, ids_sorted_out, weights_sorted_out, static_cast<int32_t*>(nullptr), top_k);
  return hipGetLastError();
}

hipError_t GroupedTrellisInputGateUp(const uint16_t* x, const int32_t* ids_sorted,
                                     const float* all_suh, uint16_t* out_a0, uint16_t* out_a1,
                                     int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL(GroupedTrellisInputGateUpKernel<2560>, dim3(20, static_cast<unsigned>(top_k)), dim3(32), 0,
                     static_cast<hipStream_t>(stream), x, ids_sorted, all_suh, out_a0, out_a1, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvGateUp(int kb, const uint16_t* in_a0, const uint16_t* in_a1,
                                    const int32_t* ids_sorted,
                                    const uint32_t* all_w, const float* all_svh,
                                    uint16_t* out_c, float* ws, unsigned* all_tickets,
                                    int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 128 * 8 * sizeof(float);
  const dim3 grid(10, 4, static_cast<unsigned>(top_k));
  const dim3 block(256);
  const auto st = static_cast<hipStream_t>(stream);

  if (kb == 3) {
    constexpr size_t w_per = 307200;
    constexpr size_t svh_per = 1280;
    constexpr size_t ws_per = 5120;
    constexpr size_t tickets_per = 10;
    hipLaunchKernelGGL((GroupedGemmTrellisM1Kernel<3, 2560, 1280, 640, 2, 4, 2, w_per, svh_per, ws_per, tickets_per>),
                       grid, block, smem, st,
                       (const unsigned short*)in_a0, (const unsigned short*)in_a1,
                       all_w, all_svh, ids_sorted, out_c, ws, all_tickets, out_scale);
  } else if (kb == 4) {
    constexpr size_t w_per = 409600;
    constexpr size_t svh_per = 1280;
    constexpr size_t ws_per = 5120;
    constexpr size_t tickets_per = 10;
    hipLaunchKernelGGL((GroupedGemmTrellisM1Kernel<4, 2560, 1280, 640, 2, 4, 2, w_per, svh_per, ws_per, tickets_per>),
                       grid, block, smem, st,
                       (const unsigned short*)in_a0, (const unsigned short*)in_a1,
                       all_w, all_svh, ids_sorted, out_c, ws, all_tickets, out_scale);
  } else {
    return hipErrorInvalidValue;  // only 3 / 4 bit trellis is instantiated
  }
  return hipGetLastError();
}

hipError_t GroupedSiluMulTrellisInputDown(const uint16_t* gu, const int32_t* ids_sorted,
                                          const float* all_suh_down, uint16_t* out_a0,
                                          int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownKernel<640, false>), dim3(5, static_cast<unsigned>(top_k)), dim3(32), 0,
                     static_cast<hipStream_t>(stream), gu, ids_sorted, all_suh_down, out_a0, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvDown(int kb, const uint16_t* in_a0,
                                  const int32_t* ids_sorted,
                                  const uint32_t* all_w_down, const float* all_svh_down,
                                  uint16_t* out_yp, float* ws, unsigned* all_tickets_down,
                                  int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 128 * 8 * sizeof(float);
  const dim3 grid(20, 2, static_cast<unsigned>(top_k));
  const dim3 block(256);
  const auto st = static_cast<hipStream_t>(stream);

  if (kb == 3) {
    constexpr size_t w_per = 153600;
    constexpr size_t svh_per = 2560;
    constexpr size_t ws_per = 5120;
    constexpr size_t tickets_per = 20;
    hipLaunchKernelGGL((GroupedGemmTrellisM1Kernel<3, 640, 2560, 2560, 2, 2, 2, w_per, svh_per, ws_per, tickets_per>),
                       grid, block, smem, st,
                       (const unsigned short*)in_a0, nullptr,
                       all_w_down, all_svh_down, ids_sorted, out_yp, ws, all_tickets_down, out_scale);
  } else if (kb == 4) {
    constexpr size_t w_per = 204800;
    constexpr size_t svh_per = 2560;
    constexpr size_t ws_per = 5120;
    constexpr size_t tickets_per = 20;
    hipLaunchKernelGGL((GroupedGemmTrellisM1Kernel<4, 640, 2560, 2560, 2, 2, 2, w_per, svh_per, ws_per, tickets_per>),
                       grid, block, smem, st,
                       (const unsigned short*)in_a0, nullptr,
                       all_w_down, all_svh_down, ids_sorted, out_yp, ws, all_tickets_down, out_scale);
  } else {
    return hipErrorInvalidValue;  // only 3 / 4 bit trellis is instantiated
  }
  return hipGetLastError();
}

// ------------------------------------------------------------------------------------------------
// qwen4_moe geometry (Qwen4-35B-A3B): hidden 2048, expert intermediate 512 (gate_up N 1024, two parts of 512).
// ------------------------------------------------------------------------------------------------
hipError_t GroupedTrellisInputGateUpQ4Moe(const uint16_t* x, const int32_t* ids_sorted, const float* all_suh,
                                          uint16_t* out_a0, uint16_t* out_a1, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL(GroupedTrellisInputGateUpKernel<2048>, dim3(2048 / 128, static_cast<unsigned>(top_k)), dim3(32),
                     0, static_cast<hipStream_t>(stream), x, ids_sorted, all_suh, out_a0, out_a1, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvGateUpQ4Moe(int kb, const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* ids_sorted,
                                         const uint32_t* all_w, const float* all_svh, uint16_t* out_c, float* ws,
                                         unsigned* all_tickets, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 128 * 8 * sizeof(float);
  const dim3 grid(1024 / 128, kGroupedQ4MoeGuSkg, static_cast<unsigned>(top_k));
  const dim3 block(256);
  const auto st = static_cast<hipStream_t>(stream);
  constexpr size_t svh_per = 1024, ws_per = kGroupedQ4MoeGuWsPerSlot, tickets_per = kGroupedQ4MoeGuTickets;
  if (kb == 3) {
    constexpr size_t w_per = static_cast<size_t>(1024) * 2048 * 3 / 32;
    hipLaunchKernelGGL(
        (GroupedGemmTrellisM1Kernel<3, 2048, 1024, 512, 2, kGroupedQ4MoeGuSkg, 2, w_per, svh_per, ws_per, tickets_per>),
        grid, block, smem, st, (const unsigned short*)in_a0, (const unsigned short*)in_a1, all_w, all_svh, ids_sorted,
        out_c, ws, all_tickets, out_scale);
  } else if (kb == 4) {
    constexpr size_t w_per = static_cast<size_t>(1024) * 2048 * 4 / 32;
    hipLaunchKernelGGL(
        (GroupedGemmTrellisM1Kernel<4, 2048, 1024, 512, 2, kGroupedQ4MoeGuSkg, 2, w_per, svh_per, ws_per, tickets_per>),
        grid, block, smem, st, (const unsigned short*)in_a0, (const unsigned short*)in_a1, all_w, all_svh, ids_sorted,
        out_c, ws, all_tickets, out_scale);
  } else {
    return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

hipError_t GroupedSiluMulTrellisInputDownQ4Moe(const uint16_t* gu, const int32_t* ids_sorted, const float* all_suh_down,
                                               uint16_t* out_a0, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownKernel<512, true>), dim3(512 / 128, static_cast<unsigned>(top_k)),
                     dim3(32), 0, static_cast<hipStream_t>(stream), gu, ids_sorted, all_suh_down, out_a0, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvDownQ4Moe(int kb, const uint16_t* in_a0, const int32_t* ids_sorted, const uint32_t* all_w_down,
                                       const float* all_svh_down, uint16_t* out_yp, float* ws, unsigned* all_tickets_down,
                                       int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 128 * 8 * sizeof(float);
  const dim3 grid(2048 / 128, kGroupedQ4MoeDownSkg, static_cast<unsigned>(top_k));
  const dim3 block(256);
  const auto st = static_cast<hipStream_t>(stream);
  constexpr size_t svh_per = 2048, ws_per = kGroupedQ4MoeDownWsPerSlot, tickets_per = kGroupedQ4MoeDownTickets;
  if (kb == 3) {
    constexpr size_t w_per = static_cast<size_t>(2048) * 512 * 3 / 32;
    hipLaunchKernelGGL(
        (GroupedGemmTrellisM1Kernel<3, 512, 2048, 2048, 2, kGroupedQ4MoeDownSkg, 2, w_per, svh_per, ws_per, tickets_per>),
        grid, block, smem, st, (const unsigned short*)in_a0, nullptr, all_w_down, all_svh_down, ids_sorted, out_yp,
        ws, all_tickets_down, out_scale);
  } else if (kb == 4) {
    constexpr size_t w_per = static_cast<size_t>(2048) * 512 * 4 / 32;
    hipLaunchKernelGGL(
        (GroupedGemmTrellisM1Kernel<4, 512, 2048, 2048, 2, kGroupedQ4MoeDownSkg, 2, w_per, svh_per, ws_per, tickets_per>),
        grid, block, smem, st, (const unsigned short*)in_a0, nullptr, all_w_down, all_svh_down, ids_sorted, out_yp,
        ws, all_tickets_down, out_scale);
  } else {
    return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

// ------------------------------------------------------------------------------------------------
// qwen3_5_moe geometry: hidden 3072, expert intermediate 1024 (gate_up N 2048, two parts of 1024), the same kernels.
//   gate_up: K 3072 = 192 k-tiles over SK 2 waves x kQ35GuSkg split groups; down: K 1024 = 64 k-tiles over SK 2 x kQ35DownSkg.
// ------------------------------------------------------------------------------------------------
namespace {
constexpr int kQ35Hidden = 3072;
constexpr int kQ35Inter = 1024;
constexpr int kQ35GuSkg = kGroupedQ35GuSkg;
constexpr int kQ35DownSkg = kGroupedQ35DownSkg;
}  // namespace

hipError_t GroupedTrellisInputGateUpQ35(const uint16_t* x, const int32_t* ids_sorted, const float* all_suh,
                                        uint16_t* out_a0, uint16_t* out_a1, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL(GroupedTrellisInputGateUpKernel<kQ35Hidden>, dim3(kQ35Hidden / 128, static_cast<unsigned>(top_k)),
                     dim3(32), 0, static_cast<hipStream_t>(stream), x, ids_sorted, all_suh, out_a0, out_a1, scale);
  return hipGetLastError();
}

namespace {
int g_q35_gu_skg = kQ35GuSkg;
int g_q35_down_skg = kQ35DownSkg;

template <int INTER, int KB, int SKG>
hipError_t LaunchGuQ35(const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* ids_sorted, const uint32_t* all_w,
                       const float* all_svh, uint16_t* out_c, float* ws, unsigned* all_tickets, int top_k, hipStream_t st) {
  constexpr int N = 2 * INTER;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 128 * 8 * sizeof(float);
  constexpr size_t w_per = static_cast<size_t>(N) * kQ35Hidden * KB / 32;
  constexpr size_t svh_per = N, ws_per = SKG * N, tickets_per = N / 128;
  hipLaunchKernelGGL((GroupedGemmTrellisM1Kernel<KB, kQ35Hidden, N, INTER, 2, SKG, 2, w_per, svh_per, ws_per, tickets_per>),
                     dim3(N / 128, SKG, static_cast<unsigned>(top_k)), dim3(256), smem, st, (const unsigned short*)in_a0,
                     (const unsigned short*)in_a1, all_w, all_svh, ids_sorted, out_c, ws, all_tickets, out_scale);
  return hipGetLastError();
}

template <int INTER, int KB>
hipError_t DispatchGuQ35(int skg, const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* ids_sorted, const uint32_t* all_w,
                         const float* all_svh, uint16_t* out_c, float* ws, unsigned* all_tickets, int top_k, hipStream_t st) {
  switch (skg) {
    case 2: return LaunchGuQ35<INTER, KB, 2>(in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
    case 3: return LaunchGuQ35<INTER, KB, 3>(in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
    case 4: return LaunchGuQ35<INTER, KB, 4>(in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
    case 6: return LaunchGuQ35<INTER, KB, 6>(in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
    case 8: return LaunchGuQ35<INTER, KB, 8>(in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
    case 12: return LaunchGuQ35<INTER, KB, 12>(in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
    default: return hipErrorInvalidValue;
  }
}

template <int INTER, int KB, int SKG>
hipError_t LaunchDownQ35(const uint16_t* in_a0, const int32_t* ids_sorted, const uint32_t* all_w_down, const float* all_svh_down,
                         uint16_t* out_yp, float* ws, unsigned* all_tickets_down, int top_k, hipStream_t st) {
  constexpr int N = kQ35Hidden;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 128 * 8 * sizeof(float);
  constexpr size_t w_per = static_cast<size_t>(N) * INTER * KB / 32;
  constexpr size_t svh_per = N, ws_per = SKG * N, tickets_per = N / 128;
  hipLaunchKernelGGL((GroupedGemmTrellisM1Kernel<KB, INTER, N, N, 2, SKG, 2, w_per, svh_per, ws_per, tickets_per>),
                     dim3(N / 128, SKG, static_cast<unsigned>(top_k)), dim3(256), smem, st, (const unsigned short*)in_a0, nullptr,
                     all_w_down, all_svh_down, ids_sorted, out_yp, ws, all_tickets_down, out_scale);
  return hipGetLastError();
}

template <int INTER, int KB>
hipError_t DispatchDownQ35(int skg, const uint16_t* in_a0, const int32_t* ids_sorted, const uint32_t* all_w_down,
                           const float* all_svh_down, uint16_t* out_yp, float* ws, unsigned* all_tickets_down, int top_k,
                           hipStream_t st) {
  switch (skg) {
    case 1: return LaunchDownQ35<INTER, KB, 1>(in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
    case 2: return LaunchDownQ35<INTER, KB, 2>(in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
    case 4: return LaunchDownQ35<INTER, KB, 4>(in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
    case 8: return LaunchDownQ35<INTER, KB, 8>(in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
    default: return hipErrorInvalidValue;
  }
}
}  // namespace

hipError_t GroupedQ35SetSplits(int gate_up_skg, int down_skg) {
  const bool gu_ok = gate_up_skg == 2 || gate_up_skg == 3 || gate_up_skg == 4 || gate_up_skg == 6 || gate_up_skg == 8 || gate_up_skg == 12;
  const bool dn_ok = down_skg == 1 || down_skg == 2 || down_skg == 4 || down_skg == 8;
  if (!gu_ok || !dn_ok) return hipErrorInvalidValue;
  g_q35_gu_skg = gate_up_skg;
  g_q35_down_skg = down_skg;
  return hipSuccess;
}

hipError_t GroupedTrellisGemvGateUpQ35(int kb, const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* ids_sorted,
                                       const uint32_t* all_w, const float* all_svh, uint16_t* out_c, float* ws,
                                       unsigned* all_tickets, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  if (kb == 3) return DispatchGuQ35<kQ35Inter, 3>(g_q35_gu_skg, in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
  if (kb == 4) return DispatchGuQ35<kQ35Inter, 4>(g_q35_gu_skg, in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
  return hipErrorInvalidValue;
}
hipError_t GroupedSiluMulTrellisInputDownQ35(const uint16_t* gu, const int32_t* ids_sorted, const float* all_suh_down,
                                             uint16_t* out_a0, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownKernel<kQ35Inter, true>), dim3(kQ35Inter / 128, static_cast<unsigned>(top_k)),
                     dim3(32), 0, static_cast<hipStream_t>(stream), gu, ids_sorted, all_suh_down, out_a0, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvDownQ35(int kb, const uint16_t* in_a0, const int32_t* ids_sorted, const uint32_t* all_w_down,
                                     const float* all_svh_down, uint16_t* out_yp, float* ws, unsigned* all_tickets_down,
                                     int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  if (kb == 3) return DispatchDownQ35<kQ35Inter, 3>(g_q35_down_skg, in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
  if (kb == 4) return DispatchDownQ35<kQ35Inter, 4>(g_q35_down_skg, in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
  return hipErrorInvalidValue;
}
// ------------------------------------------------------------------------------------------------
// qwen3_5_moe at TP=2 (docs/qwen35moe-tp-design.md 3.4): every expert TP-split, so a rank's expert width is 512: gate_up K 3072 / N 1024
// (two parts of 512), silu*up + down input transform INTER 512, down K 512 / N 3072. The same kernels, instantiated for INTER 512; the
// input transform of x (K 3072, both parts' sign vectors replicated), the sort and the combine are the TP=1 launchers unchanged.
// ------------------------------------------------------------------------------------------------
namespace {
constexpr int kQ35Tp2Inter = kGroupedQ35Tp2Inter;
int g_q35tp2_gu_skg = kGroupedQ35Tp2GuSkg;
int g_q35tp2_down_skg = kGroupedQ35Tp2DownSkg;
}  // namespace

hipError_t GroupedQ35Tp2SetSplits(int gate_up_skg, int down_skg) {
  const bool gu_ok = gate_up_skg == 2 || gate_up_skg == 3 || gate_up_skg == 4 || gate_up_skg == 6 || gate_up_skg == 8 || gate_up_skg == 12;
  const bool dn_ok = down_skg == 1 || down_skg == 2 || down_skg == 4 || down_skg == 8;
  if (!gu_ok || !dn_ok) return hipErrorInvalidValue;
  g_q35tp2_gu_skg = gate_up_skg;
  g_q35tp2_down_skg = down_skg;
  return hipSuccess;
}

hipError_t GroupedTrellisGemvGateUpQ35Tp2(int kb, const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* ids_sorted,
                                          const uint32_t* all_w, const float* all_svh, uint16_t* out_c, float* ws,
                                          unsigned* all_tickets, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  if (kb == 3) return DispatchGuQ35<kQ35Tp2Inter, 3>(g_q35tp2_gu_skg, in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
  if (kb == 4) return DispatchGuQ35<kQ35Tp2Inter, 4>(g_q35tp2_gu_skg, in_a0, in_a1, ids_sorted, all_w, all_svh, out_c, ws, all_tickets, top_k, st);
  return hipErrorInvalidValue;
}

hipError_t GroupedSiluMulTrellisInputDownQ35Tp2(const uint16_t* gu, const int32_t* ids_sorted, const float* all_suh_down,
                                                uint16_t* out_a0, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownKernel<kQ35Tp2Inter, true>), dim3(kQ35Tp2Inter / 128, static_cast<unsigned>(top_k)),
                     dim3(32), 0, static_cast<hipStream_t>(stream), gu, ids_sorted, all_suh_down, out_a0, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvDownQ35Tp2(int kb, const uint16_t* in_a0, const int32_t* ids_sorted, const uint32_t* all_w_down,
                                        const float* all_svh_down, uint16_t* out_yp, float* ws, unsigned* all_tickets_down,
                                        int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  if (kb == 3) return DispatchDownQ35<kQ35Tp2Inter, 3>(g_q35tp2_down_skg, in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
  if (kb == 4) return DispatchDownQ35<kQ35Tp2Inter, 4>(g_q35tp2_down_skg, in_a0, ids_sorted, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, top_k, st);
  return hipErrorInvalidValue;
}
hipError_t GroupedMoeDecodeSortRanked(const int32_t* ids_in, int32_t* ids_sorted_out, int32_t* rank_out, int top_k, void* stream) {
  if (top_k <= 0) return hipSuccess;
  if (top_k > 16) return hipErrorInvalidValue;
  hipLaunchKernelGGL(GroupedMoeDecodeSortKernel, dim3(1), dim3(32), 0, static_cast<hipStream_t>(stream), ids_in,
                     static_cast<const float*>(nullptr)  /* weights are not reordered */, ids_sorted_out,
                     static_cast<float*>(nullptr), rank_out, top_k);
  return hipGetLastError();
}

hipError_t GroupedMoeDecodeCombineRouterOrder(const uint16_t* yp, const float* weights, const int32_t* rank, const uint16_t* shared_y,
                                              const uint16_t* shared_gate_logit, uint16_t* out, int top_k, int hidden,
                                              void* stream) {
  if (top_k <= 0 || hidden <= 0) return hipSuccess;
  if (top_k > 16) return hipErrorInvalidValue;
  const unsigned blocks = static_cast<unsigned>((hidden + 255) / 256);
  hipLaunchKernelGGL(GroupedMoeDecodeCombineRouterOrderKernel, dim3(blocks), dim3(256), 0, static_cast<hipStream_t>(stream), yp,
                     weights, rank, shared_y, shared_gate_logit, out, top_k, hidden);
  return hipGetLastError();
}

hipError_t GroupedMoeDecodeCombine(const uint16_t* yp, const float* weights_sorted,
                                   const uint16_t* shared_y, const uint16_t* shared_gate_logit,
                                   uint16_t* out, int top_k, int hidden, void* stream) {
  if (top_k <= 0 || hidden <= 0) return hipSuccess;
  const unsigned blocks = static_cast<unsigned>((hidden + 255) / 256);
  hipLaunchKernelGGL(GroupedMoeDecodeCombineKernel, dim3(blocks), dim3(256), 0, static_cast<hipStream_t>(stream),
                     yp, weights_sorted, shared_y, shared_gate_logit, out, top_k, hidden);
  return hipGetLastError();
}

// ------------------------------------------------------------------------------------------------
// M-row launchers (qwen3_5_moe geometry)
// ------------------------------------------------------------------------------------------------
hipError_t GroupedMoePlanLargeGrouped(const int32_t* ids, int32_t* plan, int32_t* counts, int rows, int top_k, int experts,
                                      int group_rows, void* stream) {
  if (rows <= 0) return hipSuccess;
  if (top_k < 1 || top_k > 16 || experts < 1 || experts > 1024 || rows * top_k > kMoePlanMaxPairs) return hipErrorInvalidValue;
  if (group_rows != 16 && group_rows != 32 && group_rows != 64) return hipErrorInvalidValue;
  const int n = rows * top_k;
  const auto st = static_cast<hipStream_t>(stream);
  hipLaunchKernelGGL(MoePlanCountKernel, dim3(static_cast<unsigned>(experts)), dim3(256), 0, st, ids, counts, n);
  hipLaunchKernelGGL(MoePlanBuildKernel, dim3(static_cast<unsigned>(experts)), dim3(256), 0, st, ids, counts, plan, n, top_k,
                     experts, group_rows);
  return hipGetLastError();
}

hipError_t GroupedMoePlanLarge(const int32_t* ids, int32_t* plan, int32_t* counts, int rows, int top_k, int experts, void* stream) {
  return GroupedMoePlanLargeGrouped(ids, plan, counts, rows, top_k, experts, 16, stream);
}

hipError_t GroupedMoePlanRows(const int32_t* ids, int32_t* plan, int rows, int top_k, void* stream) {
  if (rows <= 0 || top_k <= 0) return hipSuccess;
  if (rows > kMoeRowsMax || top_k > 16 || rows * top_k > kMoePlanDecodePairs) return hipErrorInvalidValue;
  hipLaunchKernelGGL(MoePlanRowsKernel, dim3(1), dim3(256), 0, static_cast<hipStream_t>(stream), ids, plan, rows * top_k, top_k);
  return hipGetLastError();
}

hipError_t GroupedTrellisInputGateUpQ35Rows(const uint16_t* x, const int32_t* plan, const float* all_suh, uint16_t* out_a0,
                                            uint16_t* out_a1, int n_pairs, void* stream) {
  if (n_pairs <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL(GroupedTrellisInputGateUpRowsKernel<kQ35Hidden>, dim3(kQ35Hidden / 128, static_cast<unsigned>(n_pairs)),
                     dim3(32), 0, static_cast<hipStream_t>(stream), x, plan, all_suh, out_a0, out_a1, scale);
  return hipGetLastError();
}

namespace {
template <int INTER, int KB, int SKG>
hipError_t LaunchGuQ35Rows(const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* plan, const uint32_t* all_w,
                           const float* all_svh, uint16_t* out_c, float* ws, unsigned* all_tickets, int max_groups, hipStream_t st) {
  constexpr int N = 2 * INTER;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 16 * 128 * sizeof(float);
  constexpr size_t w_per = static_cast<size_t>(N) * kQ35Hidden * KB / 32;
  hipLaunchKernelGGL((GroupedGemmTrellisMRKernel<KB, kQ35Hidden, N, INTER, 2, SKG, 2, w_per, static_cast<size_t>(N)>),
                     dim3(N / 128, SKG, static_cast<unsigned>(max_groups)), dim3(256), smem, st, (const unsigned short*)in_a0,
                     (const unsigned short*)in_a1, all_w, all_svh, plan, out_c, ws, all_tickets, out_scale);
  return hipGetLastError();
}

template <int INTER, int KB, int SKG>
hipError_t LaunchDownQ35Rows(const uint16_t* in_a0, const int32_t* plan, const uint32_t* all_w_down, const float* all_svh_down,
                             uint16_t* out_yp, float* ws, unsigned* all_tickets_down, int max_groups, hipStream_t st) {
  constexpr int N = kQ35Hidden;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 16 * 128 * sizeof(float);
  constexpr size_t w_per = static_cast<size_t>(N) * INTER * KB / 32;
  hipLaunchKernelGGL((GroupedGemmTrellisMRKernel<KB, INTER, N, N, 2, SKG, 2, w_per, static_cast<size_t>(N)>),
                     dim3(N / 128, SKG, static_cast<unsigned>(max_groups)), dim3(256), smem, st, (const unsigned short*)in_a0,
                     nullptr, all_w_down, all_svh_down, plan, out_yp, ws, all_tickets_down, out_scale);
  return hipGetLastError();
}
}  // namespace

hipError_t GroupedTrellisGemvGateUpQ35Rows(int kb, const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* plan,
                                           const uint32_t* all_w, const float* all_svh, uint16_t* out_c, float* ws,
                                           unsigned* all_tickets, int max_groups, int skg, void* stream) {
  if (max_groups <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  if (kb == 3 && skg == 1) return LaunchGuQ35Rows<kQ35Inter, 3, 1>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 3 && skg == 2) return LaunchGuQ35Rows<kQ35Inter, 3, 2>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 3 && skg == 4) return LaunchGuQ35Rows<kQ35Inter, 3, 4>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 4 && skg == 4) return LaunchGuQ35Rows<kQ35Inter, 4, 4>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 4 && skg == 1) return LaunchGuQ35Rows<kQ35Inter, 4, 1>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 4 && skg == 2) return LaunchGuQ35Rows<kQ35Inter, 4, 2>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  return hipErrorInvalidValue;
}

hipError_t GroupedSiluMulTrellisInputDownQ35Rows(const uint16_t* gu, const int32_t* plan, const float* all_suh_down,
                                                 uint16_t* out_a0, int n_pairs, void* stream) {
  if (n_pairs <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL(GroupedSiluMulTrellisInputDownRowsKernel<kQ35Inter>, dim3(kQ35Inter / 128, static_cast<unsigned>(n_pairs)),
                     dim3(32), 0, static_cast<hipStream_t>(stream), gu, plan, all_suh_down, out_a0, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvDownQ35Rows(int kb, const uint16_t* in_a0, const int32_t* plan, const uint32_t* all_w_down,
                                         const float* all_svh_down, uint16_t* out_yp, float* ws, unsigned* all_tickets_down,
                                         int max_groups, int skg, void* stream) {
  if (max_groups <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  if (kb == 3 && skg == 1) return LaunchDownQ35Rows<kQ35Inter, 3, 1>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 3 && skg == 2) return LaunchDownQ35Rows<kQ35Inter, 3, 2>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 3 && skg == 4) return LaunchDownQ35Rows<kQ35Inter, 3, 4>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 4 && skg == 4) return LaunchDownQ35Rows<kQ35Inter, 4, 4>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 4 && skg == 1) return LaunchDownQ35Rows<kQ35Inter, 4, 1>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 4 && skg == 2) return LaunchDownQ35Rows<kQ35Inter, 4, 2>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  return hipErrorInvalidValue;
}

// ---- qwen3_5_moe at TP=2, M ROWS (a speculative verify window under --tp 2): expert width 512, the same M-row kernels --------------------
hipError_t GroupedTrellisGemvGateUpQ35Tp2Rows(int kb, const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* plan,
                                              const uint32_t* all_w, const float* all_svh, uint16_t* out_c, float* ws,
                                              unsigned* all_tickets, int max_groups, int skg, void* stream) {
  if (max_groups <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  constexpr int I = kGroupedQ35Tp2Inter;
  if (kb == 3 && skg == 1) return LaunchGuQ35Rows<I, 3, 1>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 3 && skg == 2) return LaunchGuQ35Rows<I, 3, 2>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 3 && skg == 4) return LaunchGuQ35Rows<I, 3, 4>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 4 && skg == 4) return LaunchGuQ35Rows<I, 4, 4>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 4 && skg == 1) return LaunchGuQ35Rows<I, 4, 1>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  if (kb == 4 && skg == 2) return LaunchGuQ35Rows<I, 4, 2>(in_a0, in_a1, plan, all_w, all_svh, out_c, ws, all_tickets, max_groups, st);
  return hipErrorInvalidValue;
}

hipError_t GroupedSiluMulTrellisInputDownQ35Tp2Rows(const uint16_t* gu, const int32_t* plan, const float* all_suh_down, uint16_t* out_a0,
                                                    int n_pairs, void* stream) {
  if (n_pairs <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  hipLaunchKernelGGL(GroupedSiluMulTrellisInputDownRowsKernel<kGroupedQ35Tp2Inter>, dim3(kGroupedQ35Tp2Inter / 128, static_cast<unsigned>(n_pairs)),
                     dim3(32), 0, static_cast<hipStream_t>(stream), gu, plan, all_suh_down, out_a0, scale);
  return hipGetLastError();
}

hipError_t GroupedTrellisGemvDownQ35Tp2Rows(int kb, const uint16_t* in_a0, const int32_t* plan, const uint32_t* all_w_down,
                                            const float* all_svh_down, uint16_t* out_yp, float* ws, unsigned* all_tickets_down,
                                            int max_groups, int skg, void* stream) {
  if (max_groups <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  constexpr int I = kGroupedQ35Tp2Inter;
  if (kb == 3 && skg == 1) return LaunchDownQ35Rows<I, 3, 1>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 3 && skg == 2) return LaunchDownQ35Rows<I, 3, 2>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 3 && skg == 4) return LaunchDownQ35Rows<I, 3, 4>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 4 && skg == 4) return LaunchDownQ35Rows<I, 4, 4>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 4 && skg == 1) return LaunchDownQ35Rows<I, 4, 1>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  if (kb == 4 && skg == 2) return LaunchDownQ35Rows<I, 4, 2>(in_a0, plan, all_w_down, all_svh_down, out_yp, ws, all_tickets_down, max_groups, st);
  return hipErrorInvalidValue;
}
// ---- qwen4_moe geometry, M ROWS (docs/qwen4moe-trellis425.md): hidden 2048, expert width 512 (TP1) or 256 (a TP2 rank), trellis
// bits 3 / 4 / 5. One path for every row count: decode (1 row), verify windows, batched decode and prefill chunks.
namespace {
constexpr int kQ4Hidden = 2048;

template <int I, int KB, int SKG, int MAX_MT = 1>
hipError_t LaunchGuQ4Rows(const uint16_t* in_a0, const uint16_t* in_a1, const int32_t* plan, const uint32_t* all_w,
                          const float* all_svh, uint16_t* out_c, float* ws, unsigned* all_tickets, int max_groups, hipStream_t st) {
  constexpr int N = 2 * I;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 16 * 128 * sizeof(float);
  constexpr size_t w_per = static_cast<size_t>(N) * kQ4Hidden * KB / 32;
  hipLaunchKernelGGL((GroupedGemmTrellisMRKernel<KB, kQ4Hidden, N, I, 2, SKG, 2, w_per, static_cast<size_t>(N), MAX_MT>),
                     dim3(N / 128, SKG, static_cast<unsigned>(max_groups)), dim3(256), smem, st, (const unsigned short*)in_a0,
                     (const unsigned short*)in_a1, all_w, all_svh, plan, out_c, ws, all_tickets, out_scale);
  return hipGetLastError();
}

template <int I, int KB, int SKG, int MAX_MT = 1>
hipError_t LaunchDownQ4Rows(const uint16_t* in_a0, const int32_t* plan, const uint32_t* all_w_down, const float* all_svh_down,
                            uint16_t* out_yp, float* ws, unsigned* all_tickets_down, int max_groups, hipStream_t st) {
  constexpr int N = kQ4Hidden;
  const float out_scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const size_t smem = 2 * 16 * 128 * sizeof(float);
  constexpr size_t w_per = static_cast<size_t>(N) * I * KB / 32;
  hipLaunchKernelGGL((GroupedGemmTrellisMRKernel<KB, I, N, N, 2, SKG, 2, w_per, static_cast<size_t>(N), MAX_MT>),
                     dim3(N / 128, SKG, static_cast<unsigned>(max_groups)), dim3(256), smem, st, (const unsigned short*)in_a0,
                     nullptr, all_w_down, all_svh_down, plan, out_yp, ws, all_tickets_down, out_scale);
  return hipGetLastError();
}

template <int I, int KB>
hipError_t DispatchQ4Rows(bool gate_up, int skg, int group_rows, const uint16_t* a0, const uint16_t* a1, const int32_t* plan,
                          const uint32_t* w, const float* svh, uint16_t* out, float* ws, unsigned* tickets, int max_groups,
                          hipStream_t st) {
  if (gate_up) {
    if (skg == 1) {
      if (group_rows == 64) return LaunchGuQ4Rows<I, KB, 1, 4>(a0, a1, plan, w, svh, out, ws, tickets, max_groups, st);
      if (group_rows == 32) return LaunchGuQ4Rows<I, KB, 1, 2>(a0, a1, plan, w, svh, out, ws, tickets, max_groups, st);
      if (group_rows == 16) return LaunchGuQ4Rows<I, KB, 1, 1>(a0, a1, plan, w, svh, out, ws, tickets, max_groups, st);
      return hipErrorInvalidValue;
    }
    if (skg == 4 && group_rows == 16) return LaunchGuQ4Rows<I, KB, 4, 1>(a0, a1, plan, w, svh, out, ws, tickets, max_groups, st);
  } else {
    if (skg == 1) {
      if (group_rows == 64) return LaunchDownQ4Rows<I, KB, 1, 4>(a0, plan, w, svh, out, ws, tickets, max_groups, st);
      if (group_rows == 32) return LaunchDownQ4Rows<I, KB, 1, 2>(a0, plan, w, svh, out, ws, tickets, max_groups, st);
      if (group_rows == 16) return LaunchDownQ4Rows<I, KB, 1, 1>(a0, plan, w, svh, out, ws, tickets, max_groups, st);
      return hipErrorInvalidValue;
    }
    if (skg == 4 && group_rows == 16) return LaunchDownQ4Rows<I, KB, 4, 1>(a0, plan, w, svh, out, ws, tickets, max_groups, st);
  }
  return hipErrorInvalidValue;
}

template <int I>
hipError_t DispatchQ4RowsKb(int kb, bool gate_up, int skg, int group_rows, const uint16_t* a0, const uint16_t* a1,
                            const int32_t* plan, const uint32_t* w, const float* svh, uint16_t* out, float* ws,
                            unsigned* tickets, int max_groups, hipStream_t st) {
  if (kb == 3) return DispatchQ4Rows<I, 3>(gate_up, skg, group_rows, a0, a1, plan, w, svh, out, ws, tickets, max_groups, st);
  if (kb == 4) return DispatchQ4Rows<I, 4>(gate_up, skg, group_rows, a0, a1, plan, w, svh, out, ws, tickets, max_groups, st);
  if (kb == 5) return DispatchQ4Rows<I, 5>(gate_up, skg, group_rows, a0, a1, plan, w, svh, out, ws, tickets, max_groups, st);
  return hipErrorInvalidValue;
}
}  // namespace

hipError_t GroupedTrellisInputGateUpQ4MoeRows(const uint16_t* x, const int32_t* plan, const float* all_suh, uint16_t* out_a0,
                                              uint16_t* out_a1, int n_pairs, void* stream) {
  if (n_pairs <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const auto st = static_cast<hipStream_t>(stream);
  if (n_pairs >= 32) {
    hipLaunchKernelGGL((GroupedTrellisInputGateUpRowsKernel<kQ4Hidden, 8>),
                       dim3(kQ4Hidden / 128 / 8, static_cast<unsigned>(n_pairs)), dim3(256), 0, st, x, plan, all_suh,
                       out_a0, out_a1, scale);
  } else {
    hipLaunchKernelGGL((GroupedTrellisInputGateUpRowsKernel<kQ4Hidden, 1>),
                       dim3(kQ4Hidden / 128, static_cast<unsigned>(n_pairs)), dim3(32), 0, st, x, plan, all_suh,
                       out_a0, out_a1, scale);
  }
  return hipGetLastError();
}

hipError_t GroupedTrellisGemmQ4MoeRows(int inter, int kb, bool gate_up, const uint16_t* in_a0, const uint16_t* in_a1,
                                       const int32_t* plan, const uint32_t* all_w, const float* all_svh, uint16_t* out, float* ws,
                                       unsigned* all_tickets, int max_groups, int skg, void* stream, int group_rows) {
  if (max_groups <= 0) return hipSuccess;
  const auto st = static_cast<hipStream_t>(stream);
  if (inter == 512)
    return DispatchQ4RowsKb<512>(kb, gate_up, skg, group_rows, in_a0, in_a1, plan, all_w, all_svh, out, ws, all_tickets,
                                 max_groups, st);
  if (inter == 256)
    return DispatchQ4RowsKb<256>(kb, gate_up, skg, group_rows, in_a0, in_a1, plan, all_w, all_svh, out, ws, all_tickets,
                                 max_groups, st);
  return hipErrorInvalidValue;
}

hipError_t GroupedSiluMulTrellisInputDownQ4MoeRows(int inter, const uint16_t* gu, const int32_t* plan, const float* all_suh_down,
                                                   uint16_t* out_a0, int n_pairs, void* stream) {
  if (n_pairs <= 0) return hipSuccess;
  const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
  const auto st = static_cast<hipStream_t>(stream);
  if (inter == 512) {
    if (n_pairs >= 64) {
      hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownRowsKernel<512, 4>), dim3(1, static_cast<unsigned>(n_pairs)),
                         dim3(128), 0, st, gu, plan, all_suh_down, out_a0, scale);
    } else {
      hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownRowsKernel<512, 1>), dim3(512 / 128, static_cast<unsigned>(n_pairs)),
                         dim3(32), 0, st, gu, plan, all_suh_down, out_a0, scale);
    }
  } else if (inter == 256) {
    if (n_pairs >= 128) {
      hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownRowsKernel<256, 2>), dim3(1, static_cast<unsigned>(n_pairs)),
                         dim3(64), 0, st, gu, plan, all_suh_down, out_a0, scale);
    } else {
      hipLaunchKernelGGL((GroupedSiluMulTrellisInputDownRowsKernel<256, 1>), dim3(256 / 128, static_cast<unsigned>(n_pairs)),
                         dim3(32), 0, st, gu, plan, all_suh_down, out_a0, scale);
    }
  } else {
    return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

hipError_t GroupedMoeCombineRowsRouterOrder(const uint16_t* yp, const float* weights, const int32_t* plan, const uint16_t* shared_y,
                                            const uint16_t* shared_gate_logit, uint16_t* out, int rows, int top_k, int hidden,
                                            void* stream) {
  if (rows <= 0 || top_k <= 0 || hidden <= 0) return hipSuccess;
  if (top_k > 16) return hipErrorInvalidValue;
  const unsigned blocks = static_cast<unsigned>((hidden + 255) / 256);
  hipLaunchKernelGGL(GroupedMoeCombineRowsRouterOrderKernel, dim3(blocks, static_cast<unsigned>(rows)), dim3(256), 0,
                     static_cast<hipStream_t>(stream), yp, weights, plan, shared_y, shared_gate_logit, out, top_k, hidden);
  return hipGetLastError();
}

}  // namespace qwen4moe
}  // namespace model
}  // namespace r4dx

