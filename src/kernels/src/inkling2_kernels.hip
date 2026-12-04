// inkling2_kernels.hip -- implements include/r4dx/kernels/inkling2_kernels.h (docs/inkling2-plan.md 3.3, 5). The spec
// of each entry point is include/r4dx/kernels/inkling2_ref.hpp; the expressions below are the same, term for term,
// with sums over long axes done by block reductions (different association, so the GPU tests use a tolerance).
// Built with r4dx_kernels.hip's flags (-ffp-contract=off: every a * b + c is two roundings, as in the reference).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "r4d_attn_window.h"
#include "r4d_gdn_wmma.h"
#include "r4dx/core/dtype.hpp"
#include "r4dx/kernels/inkling2_kernels.h"
#include "r4dx/kernels/kernels.h"  // r4dx_kernel_launch_counter_add

namespace {

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;

[[noreturn]] void Fail(const char* fn, const std::string& what) { throw std::runtime_error(std::string(fn) + ": " + what); }

void CheckLaunch(const char* fn) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) Fail(fn, std::string("launch failed: ") + hipGetErrorString(e));
  r4dx_kernel_launch_counter_add(1);
}

__device__ __forceinline__ float LoadF(const void* p, int64_t i, int bf16) {
  return bf16 ? r4dx::core::Bf16ToFloat(static_cast<const uint16_t*>(p)[i]) : static_cast<const float*>(p)[i];
}

__device__ __forceinline__ float WaveSum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}

__device__ __forceinline__ float WaveMax(float v) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
  return v;
}

// Sum over the 256-thread block; `red` holds kWaves floats. Every thread gets the total.
__device__ __forceinline__ float BlockSum(float v, float* red) {
  v = WaveSum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float out = red[0];
  for (int i = 1; i < kWaves; ++i) out += red[i];
  __syncthreads();
  return out;
}

// Max over the 256-thread block; `red` holds kWaves floats. Every thread gets the max.
__device__ __forceinline__ float BlockMax(float v, float* red) {
  v = WaveMax(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float out = red[0];
  for (int i = 1; i < kWaves; ++i) out = fmaxf(out, red[i]);
  __syncthreads();
  return out;
}

// Uses word_sel=true on both calls to avoid the LLVM gfx12 _e32/_e64 assembler bug (#224032).
__device__ __forceinline__ uint32_t Pack4Fp8Hw(float f0, float f1, float f2, float f3) {
  const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, true)) >> 16;
  return static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, static_cast<int>(lo), true));
}
__device__ __forceinline__ uint8_t Pack1Fp8Hw(float f0) {
  const uint32_t w = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(f0, 0.0f, 0, true)) >> 16;
  return static_cast<uint8_t>(w & 0xFFu);
}
__device__ __forceinline__ float Bf16LoF(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float Bf16HiF(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// exp2 on the hardware transcendental (v_exp_f32, 1 issue slot) instead of the IEEE-accurate software expf.
__device__ __forceinline__ float FastExp2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
  return __builtin_amdgcn_exp2f(x);
#else
  return exp2f(x);
#endif
}

// LDS-only workgroup barrier (fence(workgroup, local) + s_barrier): avoids global_inv emitted by __syncthreads().
__device__ __forceinline__ void Ink2LdsBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float Ink2Dot4Fp8(uint32_t a, uint32_t b, float acc) {
#if __has_builtin(__builtin_amdgcn_dot4_f32_fp8_fp8)
  return __builtin_amdgcn_dot4_f32_fp8_fp8(a, b, acc);
#else
  float out = acc;
  asm("v_dot4_f32_fp8_fp8 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(out));
  return out;
#endif
}

__device__ __forceinline__ void Ink2Transpose4x4Bytes(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, uint32_t& t0,
                                                      uint32_t& t1, uint32_t& t2, uint32_t& t3) {
  const uint32_t a01 = __builtin_amdgcn_perm(v1, v0, 0x05010400u);
  const uint32_t a23 = __builtin_amdgcn_perm(v3, v2, 0x05010400u);
  const uint32_t b01 = __builtin_amdgcn_perm(v1, v0, 0x07030602u);
  const uint32_t b23 = __builtin_amdgcn_perm(v3, v2, 0x07030602u);
  t0 = __builtin_amdgcn_perm(a23, a01, 0x05040100u);
  t1 = __builtin_amdgcn_perm(a23, a01, 0x07060302u);
  t2 = __builtin_amdgcn_perm(b23, b01, 0x05040100u);
  t3 = __builtin_amdgcn_perm(b23, b01, 0x07060302u);
}

__device__ __forceinline__ uint8_t FloatToFp8E4m3Fn(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const float ax = fabsf(x);
  if (!(ax > 0.0f)) return static_cast<uint8_t>(sign);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  const uint32_t abits = __float_as_uint(ax);
  const int exp = static_cast<int>((abits >> 23) & 0xFFu) - 127;
  const uint32_t mant = abits & 0x7FFFFFu;
  if (exp < -6) {
    const int m = __float2int_rn(ax * 512.0f);
    if (m <= 0) return static_cast<uint8_t>(sign);
    if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
  }
  const int e4 = exp + 7;
  const uint32_t m3 = (mant + 0x7FFFFu + ((mant >> 20) & 1u)) >> 20;
  const uint32_t code = (static_cast<uint32_t>(e4) << 3) + m3;
  return static_cast<uint8_t>(sign | (code > 0x7Eu ? 0x7Eu : code));
}

__device__ __forceinline__ float Fp8E4m3FnToFloat(uint8_t c) {
  const uint32_t sign = (static_cast<uint32_t>(c) & 0x80u) << 24;
  const uint32_t e = (c >> 3) & 0xFu;
  const uint32_t m = c & 0x7u;
  if (e == 0u) {
    const float v = static_cast<float>(m) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  if (e == 15u && m == 7u) return 0.0f;
  return __uint_as_float(sign | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void Unpack4Fp8(uint32_t p, float& f0, float& f1, float& f2, float& f3) {
  f0 = Fp8E4m3FnToFloat(static_cast<uint8_t>(p & 0xFFu));
  f1 = Fp8E4m3FnToFloat(static_cast<uint8_t>((p >> 8) & 0xFFu));
  f2 = Fp8E4m3FnToFloat(static_cast<uint8_t>((p >> 16) & 0xFFu));
  f3 = Fp8E4m3FnToFloat(static_cast<uint8_t>((p >> 24) & 0xFFu));
}

__device__ __forceinline__ float SigmoidF(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- attnres ---------------------------------------------------------------------------------------------------
constexpr int kMaxStates = 6;
constexpr int kMaxQueries = 4;
struct AttnResPtrs {
  const float* s[kMaxStates];
  const float* inv[kMaxStates];
};

// Fast pre-normalized AttnRes (+ optional fused RMSNorm -> bf16 / fp8 when nq == 1 and norm_w != nullptr):
// When `st.inv[i] != nullptr`, `inv[i] = st.inv[i][t]` is already pre-computed once when state S_i was produced,
// eliminating the sum-of-squares reduction across all states and the barrier before softmax.
__global__ __launch_bounds__(kThreads) void AttnResPrenormKernel(
    AttnResPtrs st, int n_states, int all_prenorm, const float* __restrict__ q, int nq, float* __restrict__ out,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out_bf16, uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale, int T, int H, float eps) {
  __shared__ float red[kWaves * (kMaxStates + kMaxStates * kMaxQueries)];
  __shared__ float inv[kMaxStates];
  __shared__ float p[kMaxQueries][kMaxStates];
  __shared__ float lg_s[kMaxQueries][kMaxStates];
  const int t = blockIdx.x;
  const int64_t row_off = static_cast<int64_t>(t) * H;
  float ss[kMaxStates];
  float d[kMaxQueries][kMaxStates];
#pragma unroll
  for (int i = 0; i < kMaxStates; ++i) {
    ss[i] = 0.0f;
#pragma unroll
    for (int qi = 0; qi < kMaxQueries; ++qi) d[qi][i] = 0.0f;
  }
  const bool vec4 = (H & 3) == 0;
  if (vec4) {
    const int H4 = H >> 2;
    const int64_t row4 = row_off >> 2;
    if (all_prenorm) {
      for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
        float4 qv[kMaxQueries];
#pragma unroll
        for (int qi = 0; qi < kMaxQueries; ++qi) {
          if (qi < nq) qv[qi] = reinterpret_cast<const float4*>(q)[static_cast<int64_t>(qi) * H4 + h4];
        }
#pragma unroll
        for (int i = 0; i < kMaxStates; ++i) {
          if (i < n_states) {
            const float4 x = reinterpret_cast<const float4*>(st.s[i])[row4 + h4];
#pragma unroll
            for (int qi = 0; qi < kMaxQueries; ++qi) {
              if (qi < nq) {
                d[qi][i] += (qv[qi].x * x.x + qv[qi].y * x.y) + (qv[qi].z * x.z + qv[qi].w * x.w);
              }
            }
          }
        }
      }
    } else {
      for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
        float4 qv[kMaxQueries];
#pragma unroll
        for (int qi = 0; qi < kMaxQueries; ++qi) {
          if (qi < nq) qv[qi] = reinterpret_cast<const float4*>(q)[static_cast<int64_t>(qi) * H4 + h4];
        }
#pragma unroll
        for (int i = 0; i < kMaxStates; ++i) {
          if (i < n_states) {
            const float4 x = reinterpret_cast<const float4*>(st.s[i])[row4 + h4];
            if (st.inv[i] == nullptr) ss[i] += (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
#pragma unroll
            for (int qi = 0; qi < kMaxQueries; ++qi) {
              if (qi < nq) {
                d[qi][i] += (qv[qi].x * x.x + qv[qi].y * x.y) + (qv[qi].z * x.z + qv[qi].w * x.w);
              }
            }
          }
        }
      }
    }
  } else {
    for (int h = threadIdx.x; h < H; h += kThreads) {
      float qv[kMaxQueries];
#pragma unroll
      for (int qi = 0; qi < kMaxQueries; ++qi) {
        if (qi < nq) qv[qi] = q[static_cast<int64_t>(qi) * H + h];
      }
#pragma unroll
      for (int i = 0; i < kMaxStates; ++i) {
        if (i < n_states) {
          const float x = st.s[i][row_off + h];
          if (st.inv[i] == nullptr) ss[i] += x * x;
#pragma unroll
          for (int qi = 0; qi < kMaxQueries; ++qi) {
            if (qi < nq) d[qi][i] += qv[qi] * x;
          }
        }
      }
    }
  }
  if (!all_prenorm) {
#pragma unroll
    for (int i = 0; i < kMaxStates; ++i) {
      if (i < n_states && st.inv[i] == nullptr) {
        const float v = WaveSum(ss[i]);
        if ((threadIdx.x & 31) == 0) red[i * kWaves + (threadIdx.x >> 5)] = v;
      }
    }
  }
  float* red2 = red + kWaves * kMaxStates;
#pragma unroll
  for (int qi = 0; qi < kMaxQueries; ++qi) {
    if (qi < nq) {
#pragma unroll
      for (int i = 0; i < kMaxStates; ++i) {
        if (i < n_states) {
          const float v = WaveSum(d[qi][i]);
          if ((threadIdx.x & 31) == 0) red2[(qi * kMaxStates + i) * kWaves + (threadIdx.x >> 5)] = v;
        }
      }
    }
  }
  if (all_prenorm && threadIdx.x < n_states) {
    inv[threadIdx.x] = st.inv[threadIdx.x][t];
  }
  __syncthreads();
  if (!all_prenorm) {
    if (threadIdx.x < n_states) {
      if (st.inv[threadIdx.x] != nullptr) {
        inv[threadIdx.x] = st.inv[threadIdx.x][t];
      } else {
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) a += red[threadIdx.x * kWaves + w];
        inv[threadIdx.x] = rsqrtf(a / static_cast<float>(H) + eps);
      }
    }
    __syncthreads();
  }
  if (threadIdx.x < nq) {
    const int qi = threadIdx.x;
    const float scale = rsqrtf(static_cast<float>(H));
    float m = -INFINITY;
    for (int i = 0; i < n_states; ++i) {
      float a = 0.0f;
#pragma unroll
      for (int w = 0; w < kWaves; ++w) a += red2[(qi * kMaxStates + i) * kWaves + w];
      const float v = (a * inv[i]) * scale;
      lg_s[qi][i] = v;
      m = fmaxf(m, v);
    }
    float l = 0.0f;
    for (int i = 0; i < n_states; ++i) {
      const float e = expf(lg_s[qi][i] - m);
      lg_s[qi][i] = e;
      l += e;
    }
    const float inv_l = 1.0f / l;
    for (int i = 0; i < n_states; ++i) p[qi][i] = (lg_s[qi][i] * inv_l) * inv[i];
  }
  __syncthreads();
  // Pass 2: mix of states (p[qi][i] already folded inv[i]), optionally fused with plain RMSNorm -> bf16/fp8 (when nq == 1).
  const bool fuse_fp8 = (out_fp8 != nullptr && out_scale != nullptr);
  if (norm_w != nullptr && (out_bf16 != nullptr || fuse_fp8) && nq == 1) {
    float ss_out = 0.0f;
    if (vec4 && H <= 4096) {
      const int H4 = H >> 2;
      const int64_t row4 = row_off >> 2;
      float4 acc_reg[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int h4 = threadIdx.x + k * kThreads;
        if (h4 < H4) {
          float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
          for (int i = 0; i < kMaxStates; ++i) {
            if (i < n_states) {
              const float4 sv = reinterpret_cast<const float4*>(st.s[i])[row4 + h4];
              const float w = p[0][i];
              a.x += w * sv.x;
              a.y += w * sv.y;
              a.z += w * sv.z;
              a.w += w * sv.w;
            }
          }
          acc_reg[k] = a;
          if (out != nullptr) reinterpret_cast<float4*>(out)[row4 + h4] = a;
          ss_out += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
        }
      }
      ss_out = BlockSum(ss_out, red);
      const float rstd = rsqrtf(ss_out / static_cast<float>(H) + eps);
      uint16_t* dst = out_bf16 != nullptr ? (out_bf16 + row_off) : nullptr;
      float4 y_reg[4];
      float lmax = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int h4 = threadIdx.x + k * kThreads;
        if (h4 < H4) {
          const int h = h4 << 2;
          const uint2 w01 = *reinterpret_cast<const uint2*>(norm_w + h);
          const float w0 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.x & 0xFFFFu));
          const float w1 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.x >> 16));
          const float w2 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.y & 0xFFFFu));
          const float w3 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.y >> 16));
          const float4 y = make_float4(acc_reg[k].x * rstd * w0, acc_reg[k].y * rstd * w1,
                                       acc_reg[k].z * rstd * w2, acc_reg[k].w * rstd * w3);
          y_reg[k] = y;
          if (dst != nullptr) {
            const uint32_t o01 = static_cast<uint32_t>(r4dx::core::FloatToBf16(y.x)) |
                                 (static_cast<uint32_t>(r4dx::core::FloatToBf16(y.y)) << 16);
            const uint32_t o23 = static_cast<uint32_t>(r4dx::core::FloatToBf16(y.z)) |
                                 (static_cast<uint32_t>(r4dx::core::FloatToBf16(y.w)) << 16);
            *reinterpret_cast<uint2*>(dst + h) = make_uint2(o01, o23);
          }
          if (fuse_fp8) {
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
          }
        }
      }
      if (fuse_fp8) {
        const float rmax = BlockMax(lmax, red);
        const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
        const float inv = 1.0f / sc;
        if (threadIdx.x == 0) out_scale[t] = sc;
        uint8_t* dst8 = out_fp8 + row_off;
        const bool aligned4 = (reinterpret_cast<uintptr_t>(dst8) & 3) == 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int h4 = threadIdx.x + k * kThreads;
          if (h4 < H4) {
            const uint32_t pk = Pack4Fp8Hw(y_reg[k].x * inv, y_reg[k].y * inv, y_reg[k].z * inv, y_reg[k].w * inv);
            if (aligned4) {
              reinterpret_cast<uint32_t*>(dst8)[h4] = pk;
            } else {
              const int h = h4 << 2;
              dst8[h + 0] = static_cast<uint8_t>(pk & 0xFFu);
              dst8[h + 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
              dst8[h + 2] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
              dst8[h + 3] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
            }
          }
        }
      }
    } else if (vec4) {
      const int H4 = H >> 2;
      const int64_t row4 = row_off >> 2;
      for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < kMaxStates; ++i) {
          if (i < n_states) {
            const float4 sv = reinterpret_cast<const float4*>(st.s[i])[row4 + h4];
            const float w = p[0][i];
            a.x += w * sv.x;
            a.y += w * sv.y;
            a.z += w * sv.z;
            a.w += w * sv.w;
          }
        }
        if (out != nullptr) reinterpret_cast<float4*>(out)[row4 + h4] = a;
        ss_out += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
      }
      ss_out = BlockSum(ss_out, red);
      const float rstd = rsqrtf(ss_out / static_cast<float>(H) + eps);
      uint16_t* dst = out_bf16 != nullptr ? (out_bf16 + row_off) : nullptr;
      float lmax = 0.0f;
      for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
        float4 a;
        if (out != nullptr) {
          a = reinterpret_cast<const float4*>(out)[row4 + h4];
        } else {
          a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
          for (int i = 0; i < kMaxStates; ++i) {
            if (i < n_states) {
              const float4 sv = reinterpret_cast<const float4*>(st.s[i])[row4 + h4];
              const float w = p[0][i];
              a.x += w * sv.x;
              a.y += w * sv.y;
              a.z += w * sv.z;
              a.w += w * sv.w;
            }
          }
        }
        const int h = h4 << 2;
        const uint2 w01 = *reinterpret_cast<const uint2*>(norm_w + h);
        const float w0 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.x & 0xFFFFu));
        const float w1 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.x >> 16));
        const float w2 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.y & 0xFFFFu));
        const float w3 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.y >> 16));
        const float y0 = a.x * rstd * w0, y1 = a.y * rstd * w1, y2 = a.z * rstd * w2, y3 = a.w * rstd * w3;
        if (dst != nullptr) {
          const uint32_t o01 = static_cast<uint32_t>(r4dx::core::FloatToBf16(y0)) |
                               (static_cast<uint32_t>(r4dx::core::FloatToBf16(y1)) << 16);
          const uint32_t o23 = static_cast<uint32_t>(r4dx::core::FloatToBf16(y2)) |
                               (static_cast<uint32_t>(r4dx::core::FloatToBf16(y3)) << 16);
          *reinterpret_cast<uint2*>(dst + h) = make_uint2(o01, o23);
        }
        if (fuse_fp8) {
          lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        }
      }
      if (fuse_fp8) {
        const float rmax = BlockMax(lmax, red);
        const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
        const float inv = 1.0f / sc;
        if (threadIdx.x == 0) out_scale[t] = sc;
        uint8_t* dst8 = out_fp8 + row_off;
        const bool aligned4 = (reinterpret_cast<uintptr_t>(dst8) & 3) == 0;
        for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
          float4 a;
          if (out != nullptr) {
            a = reinterpret_cast<const float4*>(out)[row4 + h4];
          } else {
            a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < kMaxStates; ++i) {
              if (i < n_states) {
                const float4 sv = reinterpret_cast<const float4*>(st.s[i])[row4 + h4];
                const float w = p[0][i];
                a.x += w * sv.x;
                a.y += w * sv.y;
                a.z += w * sv.z;
                a.w += w * sv.w;
              }
            }
          }
          const int h = h4 << 2;
          const uint2 w01 = *reinterpret_cast<const uint2*>(norm_w + h);
          const float w0 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.x & 0xFFFFu));
          const float w1 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.x >> 16));
          const float w2 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.y & 0xFFFFu));
          const float w3 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(w01.y >> 16));
          const uint32_t pk = Pack4Fp8Hw(a.x * rstd * w0 * inv, a.y * rstd * w1 * inv,
                                         a.z * rstd * w2 * inv, a.w * rstd * w3 * inv);
          if (aligned4) {
            reinterpret_cast<uint32_t*>(dst8)[h4] = pk;
          } else {
            dst8[h + 0] = static_cast<uint8_t>(pk & 0xFFu);
            dst8[h + 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
            dst8[h + 2] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
            dst8[h + 3] = static_cast<uint8_t>((pk >> 24) & 0xFFu);
          }
        }
      }
    } else {
      for (int h = threadIdx.x; h < H; h += kThreads) {
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxStates; ++i) {
          if (i < n_states) a += p[0][i] * st.s[i][row_off + h];
        }
        if (out != nullptr) out[row_off + h] = a;
        ss_out += a * a;
      }
      ss_out = BlockSum(ss_out, red);
      const float rstd = rsqrtf(ss_out / static_cast<float>(H) + eps);
      uint16_t* dst = out_bf16 != nullptr ? (out_bf16 + row_off) : nullptr;
      float lmax = 0.0f;
      for (int h = threadIdx.x; h < H; h += kThreads) {
        float a = 0.0f;
        if (out != nullptr) {
          a = out[row_off + h];
        } else {
#pragma unroll
          for (int i = 0; i < kMaxStates; ++i) {
            if (i < n_states) a += p[0][i] * st.s[i][row_off + h];
          }
        }
        const float y = a * rstd * r4dx::core::Bf16ToFloat(norm_w[h]);
        if (dst != nullptr) dst[h] = r4dx::core::FloatToBf16(y);
        if (fuse_fp8) lmax = fmaxf(lmax, fabsf(y));
      }
      if (fuse_fp8) {
        const float rmax = BlockMax(lmax, red);
        const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
        const float inv = 1.0f / sc;
        if (threadIdx.x == 0) out_scale[t] = sc;
        uint8_t* dst8 = out_fp8 + row_off;
        for (int h = threadIdx.x; h < H; h += kThreads) {
          float a = 0.0f;
          if (out != nullptr) {
            a = out[row_off + h];
          } else {
#pragma unroll
            for (int i = 0; i < kMaxStates; ++i) {
              if (i < n_states) a += p[0][i] * st.s[i][row_off + h];
            }
          }
          const float y = a * rstd * r4dx::core::Bf16ToFloat(norm_w[h]);
          dst8[h] = Pack1Fp8Hw(y * inv);
        }
      }
    }
    return;
  }

  if (vec4) {
    const int H4 = H >> 2;
    const int64_t row4 = row_off >> 2;
    for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
      float4 s_v[kMaxStates];
#pragma unroll
      for (int i = 0; i < kMaxStates; ++i) {
        if (i < n_states) s_v[i] = reinterpret_cast<const float4*>(st.s[i])[row4 + h4];
      }
      for (int qi = 0; qi < nq; ++qi) {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < kMaxStates; ++i) {
          if (i < n_states) {
            const float w = p[qi][i];
            a.x += w * s_v[i].x;
            a.y += w * s_v[i].y;
            a.z += w * s_v[i].z;
            a.w += w * s_v[i].w;
          }
        }
        reinterpret_cast<float4*>(out)[(static_cast<int64_t>(qi) * T + t) * H4 + h4] = a;
      }
    }
  } else {
    for (int h = threadIdx.x; h < H; h += kThreads) {
      float s_v[kMaxStates];
#pragma unroll
      for (int i = 0; i < kMaxStates; ++i) s_v[i] = i < n_states ? st.s[i][row_off + h] : 0.0f;
      for (int qi = 0; qi < nq; ++qi) {
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxStates; ++i) {
          if (i < n_states) a += p[qi][i] * s_v[i];
        }
        out[(static_cast<int64_t>(qi) * T + t) * H + h] = a;
      }
    }
  }
}

__global__ __launch_bounds__(kThreads) void RowInvRmsKernel(const float* __restrict__ x, float* __restrict__ inv_out,
                                                            int H, float eps) {
  __shared__ float red[kWaves];
  const int t = blockIdx.x;
  const float* xr = x + static_cast<int64_t>(t) * H;
  float ss = 0.0f;
  if ((H & 3) == 0) {
    const int H4 = H >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
      const float4 v = xr4[h4];
      ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
  } else {
    for (int h = threadIdx.x; h < H; h += kThreads) {
      const float v = xr[h];
      ss += v * v;
    }
  }
  ss = WaveSum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = red[0];
#pragma unroll
    for (int i = 1; i < kWaves; ++i) total += red[i];
    inv_out[t] = rsqrtf(total / static_cast<float>(H) + eps);
  }
}

// Fused decode (T == 1) static short convolution + residual add + row inverse RMS in a single 256-thread block.
// Vectorized with float4 when C % 4 == 0 (cuts global load/store instructions by 4x).
__global__ __launch_bounds__(kThreads) void SconvStaticDecodeNormKernel(
    const void* __restrict__ x, int x_bf16, const float* __restrict__ w, float* __restrict__ state,
    const float* residual, float* out, float* hist, float* __restrict__ inv_out, int C, float eps) {
  __shared__ float red[kWaves];
  const float inv5 = sqrtf(5.0f);
  float ss = 0.0f;
  if ((C & 3) == 0 && (reinterpret_cast<uintptr_t>(state) & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0 &&
      (residual == nullptr || (reinterpret_cast<uintptr_t>(residual) & 15) == 0) &&
      (hist == nullptr || (reinterpret_cast<uintptr_t>(hist) & 15) == 0)) {
    const int C4 = C >> 2;
    float4* st0 = reinterpret_cast<float4*>(state);
    float4* st1 = reinterpret_cast<float4*>(state + C);
    float4* st2 = reinterpret_cast<float4*>(state + 2 * C);
    const float4* res4 = residual != nullptr ? reinterpret_cast<const float4*>(residual) : nullptr;
    float4* out4 = reinterpret_cast<float4*>(out);
    float4* hist4 = hist != nullptr ? reinterpret_cast<float4*>(hist) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    for (int c4 = threadIdx.x; c4 < C4; c4 += kThreads) {
      const float4 h0 = st0[c4], h1 = st1[c4], h2 = st2[c4];
      float4 xt;
      if (x_bf16) {
        const uint2 xb = reinterpret_cast<const uint2*>(x)[c4];
        xt.x = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.x & 0xFFFFu));
        xt.y = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.x >> 16));
        xt.z = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.y & 0xFFFFu));
        xt.w = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.y >> 16));
      } else {
        xt = reinterpret_cast<const float4*>(x)[c4];
      }
      if (hist4 != nullptr) hist4[c4] = xt;
      const int c0 = c4 << 2;
      const float4 wv0 = w4[c0 + 0], wv1 = w4[c0 + 1], wv2 = w4[c0 + 2], wv3 = w4[c0 + 3];
      float4 y;
      y.x = ((wv0.x * h0.x + wv0.y * h1.x + wv0.z * h2.x + wv0.w * xt.x) + xt.x) / inv5;
      y.y = ((wv1.x * h0.y + wv1.y * h1.y + wv1.z * h2.y + wv1.w * xt.y) + xt.y) / inv5;
      y.z = ((wv2.x * h0.z + wv2.y * h1.z + wv2.z * h2.z + wv2.w * xt.z) + xt.z) / inv5;
      y.w = ((wv3.x * h0.w + wv3.y * h1.w + wv3.z * h2.w + wv3.w * xt.w) + xt.w) / inv5;
      if (res4 != nullptr) {
        const float4 rv = res4[c4];
        y.x = rv.x + y.x;
        y.y = rv.y + y.y;
        y.z = rv.z + y.z;
        y.w = rv.w + y.w;
      }
      out4[c4] = y;
      st0[c4] = h1;
      st1[c4] = h2;
      st2[c4] = xt;
      ss += (y.x * y.x + y.y * y.y) + (y.z * y.z + y.w * y.w);
    }
  } else {
    for (int c = threadIdx.x; c < C; c += kThreads) {
      const float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
      const float4 wv = reinterpret_cast<const float4*>(w)[c];
      const float xt = LoadF(x, c, x_bf16);
      if (hist != nullptr) hist[c] = xt;
      const float conv = wv.x * h0 + wv.y * h1 + wv.z * h2 + wv.w * xt;
      float y = (conv + xt) / inv5;
      if (residual != nullptr) y = residual[c] + y;
      out[c] = y;
      state[c] = h1;
      state[C + c] = h2;
      state[2 * C + c] = xt;
      ss += y * y;
    }
  }
  ss = WaveSum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = red[0];
#pragma unroll
    for (int i = 1; i < kWaves; ++i) total += red[i];
    inv_out[0] = rsqrtf(total / static_cast<float>(C) + eps);
  }
}

// Paired K and V static short convolution in a single launch: blockIdx.y == 0 -> K, blockIdx.y == 1 -> V.
__global__ __launch_bounds__(kThreads) void SconvStaticPairKernel(
    const void* __restrict__ xk, const void* __restrict__ xv, int x_bf16, const float* __restrict__ wk,
    const float* __restrict__ wv, float* __restrict__ state_k, float* __restrict__ state_v, float* __restrict__ out_k,
    float* __restrict__ out_v, float* __restrict__ hist_k, float* __restrict__ hist_v, int T, int C) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const bool is_v = (blockIdx.y != 0);
  const void* x = is_v ? xv : xk;
  const float* w = is_v ? wv : wk;
  float* state = is_v ? state_v : state_k;
  float* out = is_v ? out_v : out_k;
  float* hist = is_v ? hist_v : hist_k;
  const float inv = sqrtf(5.0f);
  float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
  const float4 wc = reinterpret_cast<const float4*>(w)[c];
  for (int t = 0; t < T; ++t) {
    const int64_t i = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, i, x_bf16);
    if (hist != nullptr) hist[i] = xt;
    const float conv = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * xt;
    out[i] = (conv + xt) / inv;
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
  state[c] = h0;
  state[C + c] = h1;
  state[2 * C + c] = h2;
}

// Fused sliding KV static short-conv + K head_clip + V head_rms + paged bf16 KV cache write.
// Grid: (kv_heads, 2) where blockIdx.y == 0 is K (clip, col_offset 0) and blockIdx.y == 1 is V (rms, col_offset 128).
// Block: 32 threads (1 wave per head, 4 channels/lane: i = lane + 32*j), exact same WaveSum reduction order as HeadKernel.
__global__ __launch_bounds__(32) void SconvKvPagedBf16Kernel(
    const uint16_t* __restrict__ xk, const uint16_t* __restrict__ xv, const float* __restrict__ wk,
    const float* __restrict__ wv, float* __restrict__ state_k, float* __restrict__ state_v,
    float* __restrict__ hist_k, float* __restrict__ hist_v, float qk_clip, float eps, int64_t pos0_host,
    const int32_t* __restrict__ pos_dev, uint16_t* __restrict__ kv_out, const int32_t* __restrict__ block_table,
    int block_size, int64_t kv_block_stride, int64_t kv_head_stride, int T, int kv_heads) {
  constexpr int kHd = 128;
  const int h = static_cast<int>(blockIdx.x);
  const bool is_v = (blockIdx.y != 0);
  const int lane = threadIdx.x;
  const int C = kv_heads * kHd;
  const uint16_t* x = is_v ? xv : xk;
  const float4* w4 = reinterpret_cast<const float4*>(is_v ? wv : wk);
  float* state = is_v ? state_v : state_k;
  float* hist = is_v ? hist_v : hist_k;
  const int64_t pos0 = (pos_dev != nullptr) ? static_cast<int64_t>(*pos_dev) : pos0_host;
  const int col_offset = is_v ? kHd : 0;
  const float inv_s5 = sqrtf(5.0f);

  float h0[4], h1[4], h2[4];
  float4 wc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    h0[j] = state[c];
    h1[j] = state[C + c];
    h2[j] = state[2 * C + c];
    wc[j] = w4[c];
  }
  for (int t = 0; t < T; ++t) {
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = h * kHd + lane + 32 * j;
      const int64_t idx = static_cast<int64_t>(t) * C + c;
      const float xt = r4dx::core::Bf16ToFloat(x[idx]);
      if (hist != nullptr) hist[idx] = xt;
      const float conv = wc[j].x * h0[j] + wc[j].y * h1[j] + wc[j].z * h2[j] + wc[j].w * xt;
      const float y = (conv + xt) / inv_s5;
      v[j] = y;
      ss += y * y;
      h0[j] = h1[j];
      h1[j] = h2[j];
      h2[j] = xt;
    }
    ss = WaveSum(ss);
    const float f = is_v ? (1.0f / sqrtf(ss / static_cast<float>(kHd) + eps))
                         : fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    const int64_t p = pos0 + t;
    const int64_t base = static_cast<int64_t>(block_table[p / block_size]) * kv_block_stride +
                         static_cast<int64_t>(h) * kv_head_stride + (p % block_size) * (2 * kHd) + col_offset;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      kv_out[base + lane + 32 * j] = r4dx::core::FloatToBf16(v[j] * f);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    state[c] = h0[j];
    state[C + c] = h1[j];
    state[2 * C + c] = h2[j];
  }
}

// Batched 2-way small dense GEMM (for full-layer K/V dynamic conv projections): blockIdx.z == 0 -> K, 1 -> V.
__global__ __launch_bounds__(32) void Dense2Bf16DecodeKernel(
    const uint16_t* __restrict__ x0, const uint16_t* __restrict__ x1, const uint16_t* __restrict__ w0,
    const uint16_t* __restrict__ w1, float* __restrict__ out0, float* __restrict__ out1, int N, int K) {
  const int n = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const bool is_v = (blockIdx.z != 0);
  const int lane = threadIdx.x;
  const uint16_t* xr = (is_v ? x1 : x0) + static_cast<int64_t>(m) * K;
  const uint16_t* wr = (is_v ? w1 : w0) + static_cast<int64_t>(n) * K;
  float a = 0.0f;
  for (int k = lane; k < K; k += 32) {
    a += r4dx::core::Bf16ToFloat(xr[k]) * r4dx::core::Bf16ToFloat(wr[k]);
  }
  a = WaveSum(a);
  if (lane == 0) (is_v ? out1 : out0)[static_cast<int64_t>(m) * N + n] = a;
}

// Fused full-layer dynamic KV short-conv + K head_clip + V head_rms + paged KV write (bf16 or fp8).
__global__ __launch_bounds__(32) void SconvDynKvPagedKernel(
    const uint16_t* __restrict__ xk, const uint16_t* __restrict__ xv, const float* __restrict__ dyn_k,
    const float* __restrict__ dyn_v, const float* __restrict__ sw_k, const float* __restrict__ sw_v,
    float* __restrict__ state_k, float* __restrict__ state_v, float* __restrict__ hist_k, float* __restrict__ hist_v,
    float qk_clip, float eps, int64_t pos0_host, const int32_t* __restrict__ pos_dev, void* __restrict__ kv_out,
    int out_fp8, const int32_t* __restrict__ block_table, int block_size, int64_t kv_block_stride,
    int64_t kv_head_stride, int T, int kv_heads) {
  constexpr int kHd = 128;
  const int h = static_cast<int>(blockIdx.x);
  const bool is_v = (blockIdx.y != 0);
  const int lane = threadIdx.x;
  const int C = kv_heads * kHd;
  const uint16_t* x = is_v ? xv : xk;
  const float* dyn = is_v ? dyn_v : dyn_k;
  const float* sw = is_v ? sw_v : sw_k;
  float* state = is_v ? state_v : state_k;
  float* hist = is_v ? hist_v : hist_k;
  const int64_t pos0 = (pos_dev != nullptr) ? static_cast<int64_t>(*pos_dev) : pos0_host;
  const int col_offset = is_v ? kHd : 0;

  float h0[4], h1[4], h2[4];
  float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    h0[j] = state[c];
    h1[j] = state[C + c];
    h2[j] = state[2 * C + c];
    s0[j] = sw[c];
    s1[j] = sw[C + c];
    s2[j] = sw[2 * C + c];
    s3[j] = sw[3 * C + c];
  }
  for (int t = 0; t < T; ++t) {
    const int64_t di = static_cast<int64_t>(t) * kv_heads * 4 + h * 4;
    const float d0 = dyn[di + 0], d1 = dyn[di + 1], d2 = dyn[di + 2], d3 = dyn[di + 3];
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = h * kHd + lane + 32 * j;
      const int64_t idx = static_cast<int64_t>(t) * C + c;
      const float xt = r4dx::core::Bf16ToFloat(x[idx]);
      if (hist != nullptr) hist[idx] = xt;
      const float sum = xt * (s0[j] + d0) + h2[j] * (s1[j] + d1) + h1[j] * (s2[j] + d2) + h0[j] * (s3[j] + d3);
      const float y = (sum + xt) / 3.0f;
      v[j] = y;
      ss += y * y;
      h0[j] = h1[j];
      h1[j] = h2[j];
      h2[j] = xt;
    }
    ss = WaveSum(ss);
    const float f = is_v ? (1.0f / sqrtf(ss / static_cast<float>(kHd) + eps))
                         : fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    const int64_t p = pos0 + t;
    const int64_t base = static_cast<int64_t>(block_table[p / block_size]) * kv_block_stride +
                         static_cast<int64_t>(h) * kv_head_stride + (p % block_size) * (2 * kHd) + col_offset;
    if (out_fp8) {
      uint8_t* dst = reinterpret_cast<uint8_t*>(kv_out) + base;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = FloatToFp8E4m3Fn(v[j] * f);
    } else {
      uint16_t* dst = reinterpret_cast<uint16_t*>(kv_out) + base;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = r4dx::core::FloatToBf16(v[j] * f);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    state[c] = h0[j];
    state[C + c] = h1[j];
    state[2 * C + c] = h2[j];
  }
}

__global__ __launch_bounds__(kThreads) void DsparkFillMaskKernel(uint16_t* __restrict__ resid,
                                                                 const uint16_t* __restrict__ mask_embed, int B,
                                                                 int H) {
  const int r = static_cast<int>(blockIdx.y) + 1;
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  if (r >= B || h >= H) return;
  resid[static_cast<int64_t>(r) * H + h] = mask_embed[h];
}

// Fused Q (bf16 out) + R (fp32 out) HeadClip: blockIdx.y == 0 -> Q, blockIdx.y == 1 -> R.
__global__ __launch_bounds__(kThreads) void HeadClipQRKernel(
    const uint16_t* __restrict__ q_in, int64_t q_in_stride, const float* __restrict__ q_scale, float q_thresh,
    uint16_t* __restrict__ q_out, int q_d, const uint16_t* __restrict__ r_in, int64_t r_in_stride,
    const float* __restrict__ r_scale, float r_thresh, float* __restrict__ r_out, int r_d, int64_t pos0_host,
    const int32_t* __restrict__ pos_dev, float log_alpha, float log_floor, int T, int heads) {
  const int wave = (blockIdx.x * kThreads + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wave >= T * heads) return;
  const int t = wave / heads;
  const int h = wave % heads;
  const bool is_r = (blockIdx.y != 0);
  const uint16_t* xin = is_r ? r_in : q_in;
  const int64_t stride = is_r ? r_in_stride : q_in_stride;
  const float* sc = is_r ? r_scale : q_scale;
  const float thresh = is_r ? r_thresh : q_thresh;
  const int d = is_r ? r_d : q_d;

  float v[4];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    v[j] = 0.0f;
    if (i < d) {
      float xv = r4dx::core::Bf16ToFloat(xin[static_cast<int64_t>(t) * stride + static_cast<int64_t>(h) * d + i]);
      if (sc != nullptr) xv = xv * sc[static_cast<int64_t>(h) * d + i];
      v[j] = xv;
      ss += xv * xv;
    }
  }
  const int64_t pos0 = (pos_dev != nullptr) ? static_cast<int64_t>(*pos_dev) : pos0_host;
  ss = WaveSum(ss);
  const float f = fminf(1.0f, thresh / (sqrtf(ss) + 1e-6f));
  float tau = 1.0f;
  if (log_alpha != 0.0f) {
    const float r = static_cast<float>(pos0 + t + 1) / log_floor;
    tau = 1.0f + log_alpha * logf(fmaxf(r, 1.0f));
  }
  const int64_t out_base = (static_cast<int64_t>(t) * heads + h) * d;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    if (i >= d) continue;
    float y = v[j] * f;
    if (log_alpha != 0.0f) y = y * tau;
    if (is_r) {
      r_out[out_base + i] = y;
    } else {
      q_out[out_base + i] = r4dx::core::FloatToBf16(y);
    }
  }
}

// ---- short convolutions -----------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void SconvStaticKernel(const void* __restrict__ x, int x_bf16,
                                                              const float* __restrict__ w, float* __restrict__ state,
                                                              const float* residual, float* out, float* hist, int T,
                                                              int C) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const float inv = sqrtf(5.0f);
  float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
  const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  for (int t = 0; t < T; ++t) {
    const int64_t i = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, i, x_bf16);
    if (hist != nullptr) hist[i] = xt;
    const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt;
    float y = (conv + xt) / inv;
    if (residual != nullptr) y = residual[i] + y;
    out[i] = y;
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
  state[c] = h0;
  state[C + c] = h1;
  state[2 * C + c] = h2;
}

__global__ __launch_bounds__(kThreads) void SconvDynamicKernel(const void* __restrict__ x, int x_bf16,
                                                               const void* __restrict__ dyn, int dyn_bf16,
                                                               const float* __restrict__ sw, float* __restrict__ state,
                                                               float* __restrict__ out, float* hist, int T, int C,
                                                               int heads) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const int hd = c / (C / heads);
  float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
  const float s0 = sw[c], s1 = sw[C + c], s2 = sw[2 * C + c], s3 = sw[3 * C + c];
  for (int t = 0; t < T; ++t) {
    const int64_t di = static_cast<int64_t>(t) * heads * 4 + hd * 4;
    const float t0 = s0 + LoadF(dyn, di + 0, dyn_bf16), t1 = s1 + LoadF(dyn, di + 1, dyn_bf16);
    const float t2 = s2 + LoadF(dyn, di + 2, dyn_bf16), t3 = s3 + LoadF(dyn, di + 3, dyn_bf16);
    const int64_t i = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, i, x_bf16);
    if (hist != nullptr) hist[i] = xt;
    const float sum = xt * t0 + h2 * t1 + h1 * t2 + h0 * t3;
    out[i] = (sum + xt) / 3.0f;
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
  state[c] = h0;
  state[C + c] = h1;
  state[2 * C + c] = h2;
}

__global__ __launch_bounds__(kThreads) void SconvStateUpdateKernel(const void* __restrict__ x, int64_t xs,
                                                                   int x_bf16, float* __restrict__ state, int T,
                                                                   int C) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  state[c] = LoadF(x, static_cast<int64_t>(T - 3) * xs + c, x_bf16);
  state[C + c] = LoadF(x, static_cast<int64_t>(T - 2) * xs + c, x_bf16);
  state[2 * C + c] = LoadF(x, static_cast<int64_t>(T - 1) * xs + c, x_bf16);
}

__global__ __launch_bounds__(kThreads) void SconvPairStateUpdateKernel(
    const void* __restrict__ xk, int64_t xk_stride, const void* __restrict__ xv, int64_t xv_stride, int x_bf16,
    float* __restrict__ state_k, float* __restrict__ state_v, int T, int C) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const bool is_v = (blockIdx.y != 0);
  const void* x = is_v ? xv : xk;
  const int64_t xs = is_v ? xv_stride : xk_stride;
  float* state = is_v ? state_v : state_k;
  state[c] = LoadF(x, static_cast<int64_t>(T - 3) * xs + c, x_bf16);
  state[C + c] = LoadF(x, static_cast<int64_t>(T - 2) * xs + c, x_bf16);
  state[2 * C + c] = LoadF(x, static_cast<int64_t>(T - 1) * xs + c, x_bf16);
}

__global__ __launch_bounds__(kThreads) void SconvStaticPrefillNormKernel(
    const void* __restrict__ x, int x_bf16, const float* __restrict__ w, const float* __restrict__ state,
    const float* __restrict__ residual, float* __restrict__ out, float* __restrict__ hist,
    float* __restrict__ inv_out, int T, int C, float eps) {
  __shared__ float red[kWaves];
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const float inv = sqrtf(5.0f);
  float ss = 0.0f;
  for (int c = threadIdx.x; c < C; c += kThreads) {
    const int64_t i = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, i, x_bf16);
    const float h2 = (t >= 1) ? LoadF(x, static_cast<int64_t>(t - 1) * C + c, x_bf16) : state[2 * C + c];
    const float h1 = (t >= 2) ? LoadF(x, static_cast<int64_t>(t - 2) * C + c, x_bf16) : state[(1 + t) * C + c];
    const float h0 = (t >= 3) ? LoadF(x, static_cast<int64_t>(t - 3) * C + c, x_bf16) : state[t * C + c];
    if (hist != nullptr) hist[i] = xt;
    const float conv = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * xt;
    float y = (conv + xt) / inv;
    if (residual != nullptr) y = residual[i] + y;
    out[i] = y;
    if (inv_out != nullptr) ss += y * y;
  }
  if (inv_out != nullptr) {
    ss = BlockSum(ss, red);
    if (threadIdx.x == 0) inv_out[t] = rsqrtf(ss / static_cast<float>(C) + eps);
  }
}

__global__ __launch_bounds__(kThreads) void SconvStaticPairPrefillKernel(
    const void* __restrict__ xk, int64_t xk_stride, const void* __restrict__ xv, int64_t xv_stride, int x_bf16,
    const float* __restrict__ wk, const float* __restrict__ wv, const float* __restrict__ state_k,
    const float* __restrict__ state_v, float* __restrict__ out_k, float* __restrict__ out_v,
    float* __restrict__ hist_k, float* __restrict__ hist_v, int T, int C) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const bool is_v = (blockIdx.y != 0);
  const void* x = is_v ? xv : xk;
  const int64_t xs = is_v ? xv_stride : xk_stride;
  const float* w = is_v ? wv : wk;
  const float* state = is_v ? state_v : state_k;
  float* out = is_v ? out_v : out_k;
  float* hist = is_v ? hist_v : hist_k;
  const float inv = sqrtf(5.0f);
  for (int c = threadIdx.x; c < C; c += kThreads) {
    const int64_t oi = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, static_cast<int64_t>(t) * xs + c, x_bf16);
    const float h2 = (t >= 1) ? LoadF(x, static_cast<int64_t>(t - 1) * xs + c, x_bf16) : state[2 * C + c];
    const float h1 = (t >= 2) ? LoadF(x, static_cast<int64_t>(t - 2) * xs + c, x_bf16) : state[(1 + t) * C + c];
    const float h0 = (t >= 3) ? LoadF(x, static_cast<int64_t>(t - 3) * xs + c, x_bf16) : state[t * C + c];
    if (hist != nullptr) hist[oi] = xt;
    const float4 wc = reinterpret_cast<const float4*>(w)[c];
    const float conv = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * xt;
    out[oi] = (conv + xt) / inv;
  }
}

__global__ __launch_bounds__(kThreads) void SconvDynamicPrefillKernel(
    const void* __restrict__ x, int64_t xs, int x_bf16, const void* __restrict__ dyn, int dyn_bf16,
    const float* __restrict__ sw, const float* __restrict__ state, float* __restrict__ out, float* __restrict__ hist,
    int T, int C, int heads) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int hd_dim = C / heads;
  for (int c = threadIdx.x; c < C; c += kThreads) {
    const int hd = c / hd_dim;
    const int64_t di = static_cast<int64_t>(t) * heads * 4 + hd * 4;
    const float t0 = sw[c] + LoadF(dyn, di + 0, dyn_bf16), t1 = sw[C + c] + LoadF(dyn, di + 1, dyn_bf16);
    const float t2 = sw[2 * C + c] + LoadF(dyn, di + 2, dyn_bf16), t3 = sw[3 * C + c] + LoadF(dyn, di + 3, dyn_bf16);
    const int64_t oi = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, static_cast<int64_t>(t) * xs + c, x_bf16);
    const float h2 = (t >= 1) ? LoadF(x, static_cast<int64_t>(t - 1) * xs + c, x_bf16) : state[2 * C + c];
    const float h1 = (t >= 2) ? LoadF(x, static_cast<int64_t>(t - 2) * xs + c, x_bf16) : state[(1 + t) * C + c];
    const float h0 = (t >= 3) ? LoadF(x, static_cast<int64_t>(t - 3) * xs + c, x_bf16) : state[t * C + c];
    if (hist != nullptr) hist[oi] = xt;
    const float sum = xt * t0 + h2 * t1 + h1 * t2 + h0 * t3;
    out[oi] = (sum + xt) / 3.0f;
  }
}

// ---- per-head ops: one wave per (t, head), d / 32 elements per lane (d <= 512) ------------------------------------
constexpr int kMaxHeadDim = 512;
struct HeadArgs {
  const void* x;
  int x_bf16;
  int64_t x_row_stride;
  const float* scale;
  float threshold, log_alpha, log_floor, eps;
  int64_t pos0;
  int mode;  // 0 clip, 1 rms
  R4dxInkling2HeadOut o;
  int T, heads, d;
};

__global__ __launch_bounds__(kThreads) void HeadKernel(HeadArgs a) {
  const int wave = (blockIdx.x * kThreads + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (wave >= a.T * a.heads) return;
  const int t = wave / a.heads, h = wave % a.heads;
  constexpr int kPer = kMaxHeadDim / 32;
  float v[kPer];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = lane + 32 * j;
    v[j] = 0.0f;
    if (i < a.d) {
      float xv = LoadF(a.x, static_cast<int64_t>(t) * a.x_row_stride + static_cast<int64_t>(h) * a.d + i, a.x_bf16);
      if (a.mode == 0 && a.scale != nullptr) xv = xv * a.scale[static_cast<int64_t>(h) * a.d + i];
      v[j] = xv;
      ss += xv * xv;
    }
  }
  const int64_t pos0 = (a.o.pos_dev != 0) ? static_cast<int64_t>(*reinterpret_cast<const int32_t*>(a.o.pos_dev)) : a.pos0;
  ss = WaveSum(ss);
  float f;
  float tau = 1.0f;
  if (a.mode == 0) {
    f = fminf(1.0f, a.threshold / (sqrtf(ss) + 1e-6f));
    if (a.log_alpha != 0.0f) {
      const float r = static_cast<float>(pos0 + t + 1) / a.log_floor;
      tau = 1.0f + a.log_alpha * logf(fmaxf(r, 1.0f));
    }
  } else {
    f = 1.0f / sqrtf(ss / static_cast<float>(a.d) + a.eps);
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = lane + 32 * j;
    if (i >= a.d) continue;
    float y = v[j] * f;
    if (a.mode == 0 && a.log_alpha != 0.0f) y = y * tau;
    if (a.o.kind == 0) {
      const int64_t idx = static_cast<int64_t>(t) * a.o.out_row_stride + static_cast<int64_t>(h) * a.d + i;
      if (a.o.out_bf16)
        if (a.o.out_fp8) {
        reinterpret_cast<uint8_t*>(a.o.out)[idx] = FloatToFp8E4m3Fn(y);
      } else {
        reinterpret_cast<uint16_t*>(a.o.out)[idx] = r4dx::core::FloatToBf16(y);
      }
      else
        reinterpret_cast<float*>(a.o.out)[idx] = y;
    } else {
      const int64_t p = pos0 + t;
      const int* bt = reinterpret_cast<const int*>(a.o.block_table);
      const int64_t idx = static_cast<int64_t>(bt[p / a.o.block_size]) * a.o.kv_block_stride +
                          static_cast<int64_t>(h) * a.o.kv_head_stride + (p % a.o.block_size) * 2 * a.d +
                          a.o.col_offset + i;
      if (a.o.out_fp8) {
        reinterpret_cast<uint8_t*>(a.o.out)[idx] = FloatToFp8E4m3Fn(y);
      } else {
        reinterpret_cast<uint16_t*>(a.o.out)[idx] = r4dx::core::FloatToBf16(y);
      }
    }
  }
}

// ---- rel logits: one block per row, threads over the extent --------------------------------------------------------
__global__ __launch_bounds__(kThreads) void RelLogitsKernel(const float* __restrict__ r, const float* __restrict__ proj,
                                                            float* __restrict__ rel, int d_rel, int extent) {
  __shared__ float rs[64];
  const int64_t row = blockIdx.x;
  if (threadIdx.x < d_rel) rs[threadIdx.x] = r[row * d_rel + threadIdx.x];
  __syncthreads();
  for (int e = threadIdx.x; e < extent; e += kThreads) {
    float a = 0.0f;
    for (int j = 0; j < d_rel; ++j) a += rs[j] * proj[static_cast<int64_t>(j) * extent + e];
    rel[row * extent + e] = a;
  }
}

__global__ __launch_bounds__(kThreads) void SigmoidGateMulKernel(const uint16_t* o, const uint16_t* __restrict__ g,
                                                                 uint16_t* out, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= n) return;
  const float ov = r4dx::core::Bf16ToFloat(o[i]);
  const float gv = r4dx::core::Bf16ToFloat(g[i]);
  out[i] = r4dx::core::FloatToBf16(ov * SigmoidF(gv));
}

// ---- message gate --------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void MsgPrepKernel(const float* __restrict__ x, const float* __restrict__ m,
                                                          uint16_t* __restrict__ out, int H, float eps) {
  __shared__ float red[kWaves];
  const int64_t t = blockIdx.x;
  const float* xr = x + t * H;
  const float* mr = m + t * H;
  float sx = 0.0f, sm = 0.0f;
  if ((H & 3) == 0) {
    const int H4 = H >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    const float4* mr4 = reinterpret_cast<const float4*>(mr);
    for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
      const float4 xv = xr4[h4];
      const float4 mv = mr4[h4];
      sx += (xv.x * xv.x + xv.y * xv.y) + (xv.z * xv.z + xv.w * xv.w);
      sm += (mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w);
    }
  } else {
    for (int h = threadIdx.x; h < H; h += kThreads) {
      sx += xr[h] * xr[h];
      sm += mr[h] * mr[h];
    }
  }
  sx = BlockSum(sx, red);
  sm = BlockSum(sm, red);
  const float ix = 1.0f / sqrtf(sx / static_cast<float>(H) + eps);
  const float im = 1.0f / sqrtf(sm / static_cast<float>(H) + eps);
  uint16_t* o = out + t * 2 * H;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    o[h] = r4dx::core::FloatToBf16(xr[h] * ix);
    o[H + h] = r4dx::core::FloatToBf16(mr[h] * im);
  }
}

constexpr int kMaxRank = 256;
// Coalesced, bit-exact MsgApply: each block handles 32 output channels h0..h0+31 across 4 waves (128 threads),
// loading [32][32] tiles of forget/gain coalesced along R into LDS and summing r = 0..R-1 in exact order.
// Fast zero-LDS-tile float4 MsgApply (R % 4 == 0): 16 lanes per output channel h (8 channels per
// 128-thread block), 100% of waves active, coalesced float4 loads along R.
__device__ __forceinline__ float HalfWaveSum(float v) {
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 1, 32);
  return v;
}

__device__ __forceinline__ float HalfWaveMax(float v) {
  v = fmaxf(v, __shfl_xor(v, 8, 32));
  v = fmaxf(v, __shfl_xor(v, 4, 32));
  v = fmaxf(v, __shfl_xor(v, 2, 32));
  v = fmaxf(v, __shfl_xor(v, 1, 32));
  return v;
}

// Batched 3-gate (Q, K, V) MsgGate kernels: grid.z = 3 (gates 0, 1, 2) -> 288 blocks across 64 WGPs instead of 1!
struct Ptr3F32 {
  const float* p[3];
};
struct Ptr3U16 {
  const uint16_t* p[3];
};
struct OutPtr3U16 {
  uint16_t* p[3];
};
struct OutPtr3U8 {
  uint8_t* p[3];
};
struct OutPtr3F32 {
  float* p[3];
};

__global__ __launch_bounds__(kThreads) void MsgPrep3Kernel(const float* __restrict__ x, int64_t x_gate_stride,
                                                           const float* __restrict__ m_all,
                                                           uint16_t* __restrict__ out_cat, int T, int H, float eps) {
  __shared__ float red[kWaves];
  const int64_t t = blockIdx.x;
  const int gate = static_cast<int>(blockIdx.y);
  const float* xr = x + static_cast<int64_t>(gate) * x_gate_stride + t * H;
  const float* mr = m_all + (static_cast<int64_t>(gate) * T + t) * H;
  float sx = 0.0f, sm = 0.0f;
  if ((H & 3) == 0) {
    const int H4 = H >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    const float4* mr4 = reinterpret_cast<const float4*>(mr);
    for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
      const float4 xv = xr4[h4];
      const float4 mv = mr4[h4];
      sx += (xv.x * xv.x + xv.y * xv.y) + (xv.z * xv.z + xv.w * xv.w);
      sm += (mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w);
    }
  } else {
    for (int h = threadIdx.x; h < H; h += kThreads) {
      sx += xr[h] * xr[h];
      sm += mr[h] * mr[h];
    }
  }
  sx = BlockSum(sx, red);
  sm = BlockSum(sm, red);
  const float ix = 1.0f / sqrtf(sx / static_cast<float>(H) + eps);
  const float im = 1.0f / sqrtf(sm / static_cast<float>(H) + eps);
  uint16_t* o = out_cat + (static_cast<int64_t>(gate) * T + t) * (2 * H);
  for (int h = threadIdx.x; h < H; h += kThreads) {
    o[h] = r4dx::core::FloatToBf16(xr[h] * ix);
    o[H + h] = r4dx::core::FloatToBf16(mr[h] * im);
  }
}

__global__ __launch_bounds__(128) void MsgApply3Vec4Kernel(
    const float* __restrict__ x, int64_t x_gate_stride, const float* __restrict__ m_all,
    const float* __restrict__ g_all, Ptr3F32 forget, Ptr3F32 gain, float* __restrict__ out_all, int T, int H, int R) {
  __shared__ float gs[kMaxRank];
  const int64_t t = blockIdx.y;
  const int gate = static_cast<int>(blockIdx.z);
  const int tid = threadIdx.x;
  const int64_t gt_row = static_cast<int64_t>(gate) * T + t;
  for (int r = tid; r < R; r += 128) gs[r] = g_all[gt_row * R + r];
  __syncthreads();
  const int sub = tid >> 4;
  const int lane16 = tid & 15;
  const int h = static_cast<int>(blockIdx.x) * 8 + sub;
  if (h >= H) return;
  const int R4 = R >> 2;
  const float4* fr = reinterpret_cast<const float4*>(forget.p[gate] + static_cast<int64_t>(h) * R);
  const float4* gr = reinterpret_cast<const float4*>(gain.p[gate] + static_cast<int64_t>(h) * R);
  const float4* g4 = reinterpret_cast<const float4*>(gs);
  float f = 0.0f, a = 0.0f;
  for (int r4 = lane16; r4 < R4; r4 += 16) {
    const float4 gv = g4[r4];
    const float4 fv = fr[r4];
    const float4 av = gr[r4];
    f += gv.x * fv.x; f += gv.y * fv.y; f += gv.z * fv.z; f += gv.w * fv.w;
    a += gv.x * av.x; a += gv.y * av.y; a += gv.z * av.z; a += gv.w * av.w;
  }
  f = HalfWaveSum(f);
  a = HalfWaveSum(a);
  if (lane16 == 0) {
    const float xv = x[static_cast<int64_t>(gate) * x_gate_stride + t * H + h];
    const float mv = m_all[gt_row * H + h];
    out_all[gt_row * H + h] = (1.0f - tanhf(f)) * xv + tanhf(a) * mv;
  }
}

__global__ __launch_bounds__(kThreads) void RmsNorm3F32InBf16Kernel(
    const float* __restrict__ x_all, Ptr3U16 nw, OutPtr3U16 out, int T, int H, float eps) {
  __shared__ float red[kWaves];
  const int64_t t = blockIdx.x;
  const int gate = static_cast<int>(blockIdx.y);
  const float* xr = x_all + (static_cast<int64_t>(gate) * T + t) * H;
  const uint16_t* w = nw.p[gate];
  uint16_t* dst = out.p[gate] + t * H;
  float ss = 0.0f;
  if ((H & 3) == 0) {
    const int H4 = H >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int h4 = threadIdx.x; h4 < H4; h4 += kThreads) {
      const float4 v = xr4[h4];
      ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
  } else {
    for (int h = threadIdx.x; h < H; h += kThreads) {
      const float v = xr[h];
      ss += v * v;
    }
  }
  ss = BlockSum(ss, red);
  const float rstd = rsqrtf(ss / static_cast<float>(H) + eps);
  for (int h = threadIdx.x; h < H; h += kThreads) {
    dst[h] = r4dx::core::FloatToBf16(xr[h] * rstd * r4dx::core::Bf16ToFloat(w[h]));
  }
}

template <bool kInBf16>
__global__ __launch_bounds__(kThreads) void RmsNorm3Bf16Fp8Kernel(
    const void* __restrict__ x_all, Ptr3U16 nw, OutPtr3U16 out_bf16, OutPtr3U8 out_fp8, OutPtr3F32 out_sc,
    int T, int H, float eps) {
  __shared__ float red[kWaves];
  const int64_t t = blockIdx.x;
  const int gate = static_cast<int>(blockIdx.y);
  const int64_t row_off = (static_cast<int64_t>(gate) * T + t) * H;
  const uint16_t* w = nw.p[gate];
  uint16_t* dst_bf = out_bf16.p[gate] != nullptr ? (out_bf16.p[gate] + t * H) : nullptr;
  uint8_t* dst_f8 = out_fp8.p[gate] + t * H;
  float* dst_sc = out_sc.p[gate];

  const uintptr_t xr_addr = kInBf16
      ? reinterpret_cast<uintptr_t>(static_cast<const uint16_t*>(x_all) + row_off)
      : reinterpret_cast<uintptr_t>(static_cast<const float*>(x_all) + row_off);
  const uintptr_t xr_align = kInBf16 ? 7u : 15u;
  if ((H & 3) == 0 && H <= 4096 && (xr_addr & xr_align) == 0 && (reinterpret_cast<uintptr_t>(w) & 7) == 0 &&
      (dst_bf == nullptr || (reinterpret_cast<uintptr_t>(dst_bf) & 7) == 0) &&
      (reinterpret_cast<uintptr_t>(dst_f8) & 3) == 0) {
    const int H4 = H >> 2;
    float4 vals[4];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int h4 = threadIdx.x + k * kThreads;
      if (h4 < H4) {
        float4 v;
        if constexpr (kInBf16) {
          const uint2 b = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x_all) + row_off)[h4];
          v = make_float4(Bf16LoF(b.x), Bf16HiF(b.x), Bf16LoF(b.y), Bf16HiF(b.y));
        } else {
          v = reinterpret_cast<const float4*>(static_cast<const float*>(x_all) + row_off)[h4];
        }
        vals[k] = v;
        ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
    }
    ss = BlockSum(ss, red);
    const float rstd = rsqrtf(ss / static_cast<float>(H) + eps);
    float lmax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int h4 = threadIdx.x + k * kThreads;
      if (h4 < H4) {
        const int h = h4 << 2;
        const uint2 w01 = *reinterpret_cast<const uint2*>(w + h);
        const float w0 = Bf16LoF(w01.x), w1 = Bf16HiF(w01.x), w2 = Bf16LoF(w01.y), w3 = Bf16HiF(w01.y);
        const float4 y = make_float4(vals[k].x * rstd * w0, vals[k].y * rstd * w1,
                                     vals[k].z * rstd * w2, vals[k].w * rstd * w3);
        vals[k] = y;
        if (dst_bf != nullptr) {
          const uint32_t o01 = static_cast<uint32_t>(r4dx::core::FloatToBf16(y.x)) |
                               (static_cast<uint32_t>(r4dx::core::FloatToBf16(y.y)) << 16);
          const uint32_t o23 = static_cast<uint32_t>(r4dx::core::FloatToBf16(y.z)) |
                               (static_cast<uint32_t>(r4dx::core::FloatToBf16(y.w)) << 16);
          *reinterpret_cast<uint2*>(dst_bf + h) = make_uint2(o01, o23);
        }
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
      }
    }
    const float rmax = BlockMax(lmax, red);
    const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) dst_sc[t] = sc;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int h4 = threadIdx.x + k * kThreads;
      if (h4 < H4) {
        reinterpret_cast<uint32_t*>(dst_f8)[h4] =
            Pack4Fp8Hw(vals[k].x * inv, vals[k].y * inv, vals[k].z * inv, vals[k].w * inv);
      }
    }
    return;
  }

  float ss = 0.0f;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float v = kInBf16 ? r4dx::core::Bf16ToFloat(static_cast<const uint16_t*>(x_all)[row_off + h])
                            : static_cast<const float*>(x_all)[row_off + h];
    ss += v * v;
  }
  ss = BlockSum(ss, red);
  const float rstd = rsqrtf(ss / static_cast<float>(H) + eps);
  float lmax = 0.0f;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float vx = kInBf16 ? r4dx::core::Bf16ToFloat(static_cast<const uint16_t*>(x_all)[row_off + h])
                             : static_cast<const float*>(x_all)[row_off + h];
    const float y = vx * rstd * r4dx::core::Bf16ToFloat(w[h]);
    if (dst_bf != nullptr) dst_bf[h] = r4dx::core::FloatToBf16(y);
    lmax = fmaxf(lmax, fabsf(y));
  }
  const float rmax = BlockMax(lmax, red);
  const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
  const float inv = 1.0f / sc;
  if (threadIdx.x == 0) dst_sc[t] = sc;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float vx = kInBf16 ? r4dx::core::Bf16ToFloat(static_cast<const uint16_t*>(x_all)[row_off + h])
                             : static_cast<const float*>(x_all)[row_off + h];
    const float y = vx * rstd * r4dx::core::Bf16ToFloat(w[h]);
    dst_f8[h] = Pack1Fp8Hw(y * inv);
  }
}

__global__ __launch_bounds__(128) void MsgApplyVec4Kernel(
    const float* __restrict__ x, const float* __restrict__ m, const void* __restrict__ g, int g_bf16,
    const float* __restrict__ forget, const float* __restrict__ gain, float* __restrict__ out, int H, int R) {
  __shared__ float gs[kMaxRank];
  const int64_t t = blockIdx.y;
  const int tid = threadIdx.x;
  for (int r = tid; r < R; r += 128) gs[r] = LoadF(g, t * R + r, g_bf16);
  __syncthreads();
  const int sub = tid >> 4;   // 0..7
  const int lane16 = tid & 15;
  const int h = static_cast<int>(blockIdx.x) * 8 + sub;
  if (h >= H) return;
  const int R4 = R >> 2;
  const float4* fr = reinterpret_cast<const float4*>(forget + static_cast<int64_t>(h) * R);
  const float4* gr = reinterpret_cast<const float4*>(gain + static_cast<int64_t>(h) * R);
  const float4* g4 = reinterpret_cast<const float4*>(gs);
  float f = 0.0f, a = 0.0f;
  for (int r4 = lane16; r4 < R4; r4 += 16) {
    const float4 gv = g4[r4];
    const float4 fv = fr[r4];
    const float4 av = gr[r4];
    f += gv.x * fv.x; f += gv.y * fv.y; f += gv.z * fv.z; f += gv.w * fv.w;
    a += gv.x * av.x; a += gv.y * av.y; a += gv.z * av.z; a += gv.w * av.w;
  }
  f = HalfWaveSum(f);
  a = HalfWaveSum(a);
  if (lane16 == 0) {
    const int64_t i = t * H + h;
    out[i] = (1.0f - tanhf(f)) * x[i] + tanhf(a) * m[i];
  }
}

// 4-token-tiled float4 MsgApply for prefill (T >= 4, R % 4 == 0): reads forget/gain ONCE per 4 tokens.
__global__ __launch_bounds__(128) void MsgApplyTiled4Kernel(
    const float* __restrict__ x, const float* __restrict__ m, const void* __restrict__ g, int g_bf16,
    const float* __restrict__ forget, const float* __restrict__ gain, float* __restrict__ out, int T, int H, int R) {
  __shared__ float gs[4][kMaxRank];
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int tid = threadIdx.x;
  const int nt = (T - t0 < 4) ? (T - t0) : 4;
  for (int idx = tid; idx < nt * R; idx += 128) {
    const int dt = idx / R;
    const int r = idx - dt * R;
    gs[dt][r] = LoadF(g, static_cast<int64_t>(t0 + dt) * R + r, g_bf16);
  }
  __syncthreads();
  const int sub = tid >> 4;
  const int lane16 = tid & 15;
  const int h = static_cast<int>(blockIdx.x) * 8 + sub;
  if (h >= H) return;
  const int R4 = R >> 2;
  const float4* fr = reinterpret_cast<const float4*>(forget + static_cast<int64_t>(h) * R);
  const float4* gr = reinterpret_cast<const float4*>(gain + static_cast<int64_t>(h) * R);
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int r4 = lane16; r4 < R4; r4 += 16) {
    const float4 fv = fr[r4];
    const float4 av = gr[r4];
    const float4 g0 = reinterpret_cast<const float4*>(gs[0])[r4];
    f0 += g0.x * fv.x; f0 += g0.y * fv.y; f0 += g0.z * fv.z; f0 += g0.w * fv.w;
    a0 += g0.x * av.x; a0 += g0.y * av.y; a0 += g0.z * av.z; a0 += g0.w * av.w;
    if (nt > 1) {
      const float4 g1 = reinterpret_cast<const float4*>(gs[1])[r4];
      f1 += g1.x * fv.x; f1 += g1.y * fv.y; f1 += g1.z * fv.z; f1 += g1.w * fv.w;
      a1 += g1.x * av.x; a1 += g1.y * av.y; a1 += g1.z * av.z; a1 += g1.w * av.w;
    }
    if (nt > 2) {
      const float4 g2 = reinterpret_cast<const float4*>(gs[2])[r4];
      f2 += g2.x * fv.x; f2 += g2.y * fv.y; f2 += g2.z * fv.z; f2 += g2.w * fv.w;
      a2 += g2.x * av.x; a2 += g2.y * av.y; a2 += g2.z * av.z; a2 += g2.w * av.w;
    }
    if (nt > 3) {
      const float4 g3 = reinterpret_cast<const float4*>(gs[3])[r4];
      f3 += g3.x * fv.x; f3 += g3.y * fv.y; f3 += g3.z * fv.z; f3 += g3.w * fv.w;
      a3 += g3.x * av.x; a3 += g3.y * av.y; a3 += g3.z * av.z; a3 += g3.w * av.w;
    }
  }
  f0 = HalfWaveSum(f0); a0 = HalfWaveSum(a0);
  if (nt > 1) { f1 = HalfWaveSum(f1); a1 = HalfWaveSum(a1); }
  if (nt > 2) { f2 = HalfWaveSum(f2); a2 = HalfWaveSum(a2); }
  if (nt > 3) { f3 = HalfWaveSum(f3); a3 = HalfWaveSum(a3); }
  if (lane16 == 0) {
    const int64_t i0 = static_cast<int64_t>(t0) * H + h;
    out[i0] = (1.0f - tanhf(f0)) * x[i0] + tanhf(a0) * m[i0];
    if (nt > 1) { const int64_t i1 = i0 + H; out[i1] = (1.0f - tanhf(f1)) * x[i1] + tanhf(a1) * m[i1]; }
    if (nt > 2) { const int64_t i2 = i0 + 2 * H; out[i2] = (1.0f - tanhf(f2)) * x[i2] + tanhf(a2) * m[i2]; }
    if (nt > 3) { const int64_t i3 = i0 + 3 * H; out[i3] = (1.0f - tanhf(f3)) * x[i3] + tanhf(a3) * m[i3]; }
  }
}

constexpr int kMsgTile = 32;
constexpr int kMsgWaves = 4;
__global__ __launch_bounds__(kMsgWaves * 32) void MsgApplyKernel(
    const float* x, const float* m, const void* __restrict__ g, int g_bf16,
    const float* __restrict__ forget, const float* __restrict__ gain, float* out, int H, int R) {
  __shared__ float gs[kMaxRank];
  __shared__ float sf[kMsgTile][kMsgTile + 1];
  __shared__ float sg[kMsgTile][kMsgTile + 1];
  const int64_t t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  for (int r = tid; r < R; r += kMsgWaves * 32) gs[r] = LoadF(g, t * R + r, g_bf16);
  __syncthreads();
  const int h0 = static_cast<int>(blockIdx.x) * kMsgTile;
  float f = 0.0f, a = 0.0f;
  for (int r0 = 0; r0 < R; r0 += kMsgTile) {
    const int rlen = (R - r0 < kMsgTile) ? (R - r0) : kMsgTile;
    for (int lh = wave; lh < kMsgTile; lh += kMsgWaves) {
      const int h = h0 + lh;
      if (h < H && lane < rlen) {
        const int64_t off = static_cast<int64_t>(h) * R + (r0 + lane);
        sf[lh][lane] = forget[off];
        sg[lh][lane] = gain[off];
      }
    }
    __syncthreads();
    if (wave == 0 && h0 + lane < H) {
      for (int j = 0; j < rlen; ++j) {
        const float gj = gs[r0 + j];
        f += gj * sf[lane][j];
        a += gj * sg[lane][j];
      }
    }
    __syncthreads();
  }
  if (wave == 0 && h0 + lane < H) {
    const int h = h0 + lane;
    f = tanhf(f);
    a = tanhf(a);
    const int64_t i = t * H + h;
    const float xv = x[i], mv = m[i];
    out[i] = (1.0f - f) * xv + a * mv;
  }
}

// ---- router: one block per token; wave w computes experts w, w + 8, ...; thread 0 selects ---------------------------
constexpr int kMaxExperts = 256;
constexpr int kMaxTopK = 16;
__global__ __launch_bounds__(kThreads) void RouterKernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ gw,
                                                         const float* __restrict__ bias, int32_t* __restrict__ ids,
                                                         float* __restrict__ wout, int H, int E, int K, float scale,
                                                         int64_t x_row_stride, float* __restrict__ logits_out) {
  __shared__ float s[kMaxExperts], sc[kMaxExperts];
  const int64_t t = blockIdx.x;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint16_t* xr = x + t * x_row_stride;
  for (int e = wave; e < E; e += kWaves) {
    const uint16_t* wr = gw + static_cast<int64_t>(e) * H;
    float a = 0.0f;
    for (int h = lane; h < H; h += 32) a += r4dx::core::Bf16ToFloat(xr[h]) * r4dx::core::Bf16ToFloat(wr[h]);
    a = WaveSum(a);
    if (lane == 0) {
      if (logits_out != nullptr) logits_out[t * E + e] = a;
      const float sv = SigmoidF(a);
      s[e] = sv;
      sc[e] = sv + (bias != nullptr ? bias[e] : 0.0f);
    }
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  int sel[kMaxTopK];
  float sum = 0.0f;
  for (int j = 0; j < K; ++j) {
    int best = -1;
    for (int e = 0; e < E; ++e) {
      bool taken = false;
      for (int q = 0; q < j; ++q) taken = taken || sel[q] == e;
      if (taken) continue;
      if (best < 0 || sc[e] > sc[best]) best = e;  // strict >: ties keep the lower index
    }
    sel[j] = best;
    sum += s[best];
  }
  for (int j = 0; j < K; ++j) {
    ids[t * K + j] = sel[j];
    wout[t * K + j] = s[sel[j]] / (sum + 1e-20f) * scale;
  }
}

// Dot product of 8 packed bf16s (uint4) in fp32.
__device__ __forceinline__ float Dot8Bf16(const uint4& a, const uint4& b) {
  float s = 0.0f;
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.x & 0xFFFFu)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.x & 0xFFFFu));
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.x >> 16)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.x >> 16));
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.y & 0xFFFFu)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.y & 0xFFFFu));
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.y >> 16)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.y >> 16));
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.z & 0xFFFFu)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.z & 0xFFFFu));
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.z >> 16)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.z >> 16));
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.w & 0xFFFFu)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.w & 0xFFFFu));
  s += r4dx::core::Bf16ToFloat(static_cast<uint16_t>(a.w >> 16)) * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(b.w >> 16));
  return s;
}

// Multi-block decode router (uint4 vectorized when H % 8 == 0): 4 waves/block, 1 wave per expert.
constexpr int kRouterWavesPerBlock = 4;
__global__ __launch_bounds__(kRouterWavesPerBlock * 32) void RouterDotsKernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ gw, float* __restrict__ logits_out,
    int H, int E, int64_t x_row_stride) {
  const int64_t t = blockIdx.y;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = static_cast<int>(blockIdx.x) * kRouterWavesPerBlock + wave;
  if (e >= E) return;
  const uint16_t* xr = x + t * x_row_stride;
  const uint16_t* wr = gw + static_cast<int64_t>(e) * H;
  float a = 0.0f;
  if ((H & 7) == 0 && (x_row_stride & 7) == 0) {
    const int H8 = H >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xr);
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    for (int h = lane; h < H8; h += 32) a += Dot8Bf16(x8[h], w8[h]);
  } else {
    for (int h = lane; h < H; h += 32) a += r4dx::core::Bf16ToFloat(xr[h]) * r4dx::core::Bf16ToFloat(wr[h]);
  }
  a = WaveSum(a);
  if (lane == 0) logits_out[t * E + e] = a;
}

// 8-token-tiled prefill router (H % 8 == 0): reads gw[e] ONCE per 8 tokens (8x less weight traffic).
__global__ __launch_bounds__(kRouterWavesPerBlock * 32) void RouterDotsTiled8Kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ gw, float* __restrict__ logits_out,
    int T, int H, int E, int64_t x_row_stride) {
  const int t0 = static_cast<int>(blockIdx.y) * 8;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = static_cast<int>(blockIdx.x) * kRouterWavesPerBlock + wave;
  if (e >= E) return;
  const int nt = (T - t0 < 8) ? (T - t0) : 8;
  const int H8 = H >> 3;
  const int64_t s8 = x_row_stride >> 3;
  const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0) * x_row_stride);
  const uint4* w8 = reinterpret_cast<const uint4*>(gw + static_cast<int64_t>(e) * H);
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int h = lane; h < H8; h += 32) {
    const uint4 wv = w8[h];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      if (dt < nt) a[dt] += Dot8Bf16(x8[dt * s8 + h], wv);
    }
  }
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    if (dt < nt) {
      const float v = WaveSum(a[dt]);
      if (lane == 0) logits_out[static_cast<int64_t>(t0 + dt) * E + e] = v;
    }
  }
}

// Parallel wave32 top-k (bit-identical to RouterKernel: strict >, ties keep lower index; zero local array / scratch spill).
__global__ __launch_bounds__(32) void RouterTopkKernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int32_t* __restrict__ ids,
    float* __restrict__ wout, int E, int K, float scale) {
  const int64_t t = blockIdx.x;
  const int lane = threadIdx.x;
  float sv[8], sc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    if (e < E) {
      sv[i] = SigmoidF(logits[t * E + e]);
      sc[i] = sv[i] + (bias != nullptr ? bias[e] : 0.0f);
    } else {
      sv[i] = 0.0f;
      sc[i] = 0.0f;
    }
  }
  unsigned taken = 0u;
  __shared__ int sel_id[kMaxTopK];
  __shared__ float sel_s[kMaxTopK];
  float sum = 0.0f;
  for (int j = 0; j < K; ++j) {
    float best_v = 0.0f;
    int best_e = E;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + i * 32;
      if (e < E && !(taken & (1u << i)) && (best_e >= E || sc[i] > best_v)) {
        best_v = sc[i];
        best_e = e;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(best_v, o, 32);
      const int oe = __shfl_xor(best_e, o, 32);
      if (oe < E && (best_e >= E || ov > best_v || (ov == best_v && oe < best_e))) {
        best_v = ov;
        best_e = oe;
      }
    }
    const int win_lane = best_e & 31;
    const int win_slot = best_e >> 5;
    float my_s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i == win_slot) my_s = sv[i];
    }
    if (lane == win_lane) taken |= (1u << win_slot);
    const float win_s = __shfl(my_s, win_lane, 32);
    if (lane == 0) {
      sel_id[j] = best_e;
      sel_s[j] = win_s;
      sum += win_s;
    }
  }
  if (lane < K) {
    const float tot = __shfl(sum, 0, 32);
    ids[t * K + lane] = sel_id[lane];
    wout[t * K + lane] = sel_s[lane] / (tot + 1e-20f) * scale;
  }
}

// ---- dedicated Inkling2 MoE sort, uint4 gather, and uint2 combine -------------------------------------------------
constexpr int kInkSortMaxExperts = 256;
constexpr int kInkSortMaxPairs = 65536;
constexpr int kInkSort1BlkMaxPairs = 2048;
constexpr int kInkSortBlocks = 64;

std::mutex g_moe_sort_ws_mu;
int32_t* g_moe_sort_ws[16] = {};
int32_t* GetMoeSortWorkspace(const char* fn) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) Fail(fn, "invalid HIP device");
  std::lock_guard<std::mutex> lk(g_moe_sort_ws_mu);
  if (g_moe_sort_ws[dev] == nullptr) {
    void* ptr = nullptr;
    const hipError_t e =
        hipMalloc(&ptr, static_cast<size_t>(2 * kInkSortBlocks * kInkSortMaxExperts) * sizeof(int32_t));
    if (e != hipSuccess || ptr == nullptr) {
      Fail(fn, std::string("hipMalloc sort workspace failed: ") + hipGetErrorString(e));
    }
    g_moe_sort_ws[dev] = static_cast<int32_t*>(ptr);
  }
  return g_moe_sort_ws[dev];
}

__global__ __launch_bounds__(kInkSortMaxExperts) void Inkling2MoeSortHistKernel(
    const int32_t* __restrict__ ids, int P, int n_experts, int32_t* __restrict__ pos_of_pair,
    int32_t* __restrict__ ws_cnt) {
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int seg_len = (P + kInkSortBlocks - 1) / kInkSortBlocks;
  const int p0 = b * seg_len;
  const int p1 = (p0 + seg_len < P) ? (p0 + seg_len) : P;
  __shared__ int32_t h[kInkSortMaxExperts];
  h[tid] = 0;
  __syncthreads();
  for (int p = p0 + tid; p < p1; p += kInkSortMaxExperts) {
    const int32_t e = ids[p];
    if (e >= 0 && e < n_experts) atomicAdd(&h[e], 1);
    else pos_of_pair[p] = -1;
  }
  __syncthreads();
  ws_cnt[b * kInkSortMaxExperts + tid] = h[tid];
}

__global__ __launch_bounds__(kInkSortMaxExperts) void Inkling2MoeSortScanKernel(
    int n_experts, const int32_t* __restrict__ ws_cnt, int32_t* __restrict__ ws_off, int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets) {
  __shared__ int32_t s_tot[kInkSortMaxExperts];
  __shared__ int32_t s_off[kInkSortMaxExperts + 1];
  const int e = static_cast<int>(threadIdx.x);
  if (e < n_experts) {
    int run = 0;
    for (int b = 0; b < kInkSortBlocks; ++b) {
      const int c = ws_cnt[b * kInkSortMaxExperts + e];
      ws_off[b * kInkSortMaxExperts + e] = run;
      run += c;
    }
    counts[e] = run;
    s_tot[e] = run;
  }
  __syncthreads();
  if (e == 0) {
    int run = 0;
    for (int i = 0; i < n_experts; ++i) {
      const int c = s_tot[i];
      s_off[i] = run;
      offsets[i] = run;
      run += c;
    }
    s_off[n_experts] = run;
    offsets[n_experts] = run;
  }
  __syncthreads();
  if (e < n_experts) {
    const int base = s_off[e];
    for (int b = 0; b < kInkSortBlocks; ++b) ws_off[b * kInkSortMaxExperts + e] += base;
  }
}

__global__ __launch_bounds__(kInkSortMaxExperts) void Inkling2MoeSortScatterKernel(
    const int32_t* __restrict__ ids, int P, int n_experts, const int32_t* __restrict__ ws_cnt,
    const int32_t* __restrict__ ws_off, int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ pos_of_pair) {
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int seg_len = (P + kInkSortBlocks - 1) / kInkSortBlocks;
  const int p0 = b * seg_len;
  const int p1 = (p0 + seg_len < P) ? (p0 + seg_len) : P;
  const int len = (p1 > p0) ? (p1 - p0) : 0;
  __shared__ int16_t seg_id[1024];
  for (int i = tid; i < len; i += kInkSortMaxExperts) {
    const int32_t e = ids[p0 + i];
    seg_id[i] = (e >= 0 && e < n_experts) ? static_cast<int16_t>(e) : static_cast<int16_t>(-1);
  }
  __syncthreads();
  if (tid < n_experts) {
    const int cnt = ws_cnt[b * kInkSortMaxExperts + tid];
    if (cnt > 0) {
      int pos = ws_off[b * kInkSortMaxExperts + tid];
      int rem = cnt;
      const int16_t eb = static_cast<int16_t>(tid);
      for (int i = 0; i < len; ++i) {
        if (seg_id[i] == eb) {
          const int p = p0 + i;
          sorted_pairs[pos] = p;
          pos_of_pair[p] = pos;
          ++pos;
          if (--rem == 0) break;
        }
      }
    }
  }
}

// Segmented parallel deterministic counting sort (256 threads):
// When n_experts <= 128 and P >= 32, assigns 2 threads per expert (seg 0 = [0, P/2), seg 1 = [P/2, P))
// so all 256 threads are active and scan half the array in uint32 chunks (4x fewer LDS reads per thread).
__global__ __launch_bounds__(kInkSortMaxExperts) void Inkling2MoeSortKernel(
    const int32_t* __restrict__ ids, int P, int n_experts, int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets, int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ pos_of_pair) {
  __shared__ uint8_t id_s[kInkSort1BlkMaxPairs];
  __shared__ int32_t seg_cnt[2][kInkSortMaxExperts];
  __shared__ int32_t off_s[kInkSortMaxExperts + 1];
  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    const int32_t e = ids[p];
    const bool ok = e >= 0 && e < n_experts;
    id_s[p] = ok ? static_cast<uint8_t>(e) : static_cast<uint8_t>(255);
    if (!ok) pos_of_pair[p] = -1;
  }
  __syncthreads();

  if (n_experts <= 128 && P >= 32) {
    const int e = threadIdx.x & 127;
    const int seg = threadIdx.x >> 7;  // 0 or 1
    const int mid = (P >> 1) & ~3;
    const int p0 = (seg == 0) ? 0 : mid;
    const int p1 = (seg == 0) ? mid : P;
    int cnt = 0;
    if (e < n_experts) {
      const uint8_t eb = static_cast<uint8_t>(e);
      int p = p0;
      for (; p + 4 <= p1; p += 4) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(&id_s[p]);
        cnt += ((w & 0xFFu) == eb) + (((w >> 8) & 0xFFu) == eb) + (((w >> 16) & 0xFFu) == eb) + ((w >> 24) == eb);
      }
      for (; p < p1; ++p) cnt += (id_s[p] == eb);
      seg_cnt[seg][e] = cnt;
    }
    __syncthreads();
    if (seg == 0 && e < n_experts) {
      const int total_e = seg_cnt[0][e] + seg_cnt[1][e];
      counts[e] = total_e;
      off_s[e] = total_e;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int run = 0;
      for (int i = 0; i < n_experts; ++i) {
        const int c = off_s[i];
        off_s[i] = run;
        run += c;
      }
      off_s[n_experts] = run;
    }
    __syncthreads();
    if (e < n_experts) {
      if (seg == 0) offsets[e] = off_s[e];
      int pos = off_s[e] + (seg == 1 ? seg_cnt[0][e] : 0);
      const uint8_t eb = static_cast<uint8_t>(e);
      for (int p = p0; p < p1; ++p) {
        if (id_s[p] == eb) {
          sorted_pairs[pos] = p;
          pos_of_pair[p] = pos;
          ++pos;
        }
      }
    }
    if (threadIdx.x == 0) offsets[n_experts] = off_s[n_experts];
    return;
  }

  const int e = threadIdx.x;
  int cnt = 0;
  if (e < n_experts) {
    for (int p = 0; p < P; ++p) cnt += (id_s[p] == e) ? 1 : 0;
    counts[e] = cnt;
    off_s[e] = cnt;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int run = 0;
    for (int i = 0; i < n_experts; ++i) {
      const int c = off_s[i];
      off_s[i] = run;
      run += c;
    }
    off_s[n_experts] = run;
  }
  __syncthreads();
  if (e < n_experts) {
    offsets[e] = off_s[e];
    int pos = off_s[e];
    for (int p = 0; p < P; ++p) {
      if (id_s[p] == e) {
        sorted_pairs[pos] = p;
        pos_of_pair[p] = pos;
        ++pos;
      }
    }
  }
  if (e == 0) offsets[n_experts] = off_s[n_experts];
}

// uint4-vectorized (128-bit, 8x bf16 per load/store) MoE gather.
__global__ __launch_bounds__(256) void Inkling2MoeGatherKernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ sorted_pairs, uint16_t* __restrict__ out, int n_pairs,
    int top_k, int hidden, int64_t x_stride, const int32_t* __restrict__ valid_pairs) {
  const int64_t i = blockIdx.x;
  const int n_valid = valid_pairs ? valid_pairs[0] : n_pairs;
  if (i >= n_valid) return;
  const int64_t tok = sorted_pairs[i] / top_k;
  const uint16_t* src = x + tok * x_stride;
  uint16_t* dst = out + i * hidden;
  if ((hidden & 7) == 0 && (x_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int H8 = hidden >> 3;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    uint4* dst8 = reinterpret_cast<uint4*>(dst);
    for (int k8 = threadIdx.x; k8 < H8; k8 += 256) dst8[k8] = src8[k8];
  } else {
    for (int k = threadIdx.x; k < hidden; k += 256) dst[k] = src[k];
  }
}

__global__ __launch_bounds__(256) void Inkling2MoeGatherFp8Kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ x_scale, const int32_t* __restrict__ sorted_pairs,
    uint8_t* __restrict__ out, float* __restrict__ out_scale, int n_pairs, int top_k, int hidden, int64_t x_stride,
    const int32_t* __restrict__ valid_pairs) {
  const int64_t i = blockIdx.x;
  const int n_valid = valid_pairs ? valid_pairs[0] : n_pairs;
  if (i >= n_valid) return;
  const int64_t tok = sorted_pairs[i] / top_k;
  if (threadIdx.x == 0) out_scale[i] = x_scale[tok];
  const uint8_t* src = x + tok * x_stride;
  uint8_t* dst = out + i * hidden;
  if ((hidden & 15) == 0 && (x_stride & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int H16 = hidden >> 4;
    const uint4* src16 = reinterpret_cast<const uint4*>(src);
    uint4* dst16 = reinterpret_cast<uint4*>(dst);
    for (int k16 = threadIdx.x; k16 < H16; k16 += 256) dst16[k16] = src16[k16];
  } else {
    for (int k = threadIdx.x; k < hidden; k += 256) dst[k] = src[k];
  }
}

// uint2-vectorized (4x bf16 per thread) MoE combine.
__global__ __launch_bounds__(256) void Inkling2MoeCombineKernel(
    const uint16_t* __restrict__ y, const int32_t* __restrict__ pos_of_pair, const float* __restrict__ w,
    uint16_t* __restrict__ out, int top_k, int hidden) {
  const int64_t t = blockIdx.x;
  if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(y) & 7) == 0 && (reinterpret_cast<uintptr_t>(out) & 7) == 0) {
    const int H4 = hidden >> 2;
    const int k4 = blockIdx.y * 256 + threadIdx.x;
    if (k4 >= H4) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < top_k; ++s) {
      const int64_t p = t * top_k + s;
      const int64_t row = pos_of_pair ? static_cast<int64_t>(pos_of_pair[p]) : p;
      if (row < 0) continue;
      const float wp = w[p];
      const uint2 yv = reinterpret_cast<const uint2*>(y + row * hidden)[k4];
      a0 += wp * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(yv.x & 0xFFFFu));
      a1 += wp * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(yv.x >> 16));
      a2 += wp * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(yv.y & 0xFFFFu));
      a3 += wp * r4dx::core::Bf16ToFloat(static_cast<uint16_t>(yv.y >> 16));
    }
    const uint32_t o01 =
        static_cast<uint32_t>(r4dx::core::FloatToBf16(a0)) | (static_cast<uint32_t>(r4dx::core::FloatToBf16(a1)) << 16);
    const uint32_t o23 =
        static_cast<uint32_t>(r4dx::core::FloatToBf16(a2)) | (static_cast<uint32_t>(r4dx::core::FloatToBf16(a3)) << 16);
    reinterpret_cast<uint2*>(out + t * hidden)[k4] = make_uint2(o01, o23);
    return;
  }
  for (int k = blockIdx.y * 256 + threadIdx.x; k < hidden; k += gridDim.y * 256) {
    float acc = 0.0f;
    for (int s = 0; s < top_k; ++s) {
      const int64_t p = t * top_k + s;
      const int64_t row = pos_of_pair ? static_cast<int64_t>(pos_of_pair[p]) : p;
      if (row < 0) continue;
      acc += w[p] * r4dx::core::Bf16ToFloat(y[row * hidden + k]);
    }
    out[t * hidden + k] = r4dx::core::FloatToBf16(acc);
  }
}

__global__ __launch_bounds__(kThreads) void SwigluSoftcapKernel(const uint16_t* __restrict__ gu, uint16_t* __restrict__ out,
                                                                int64_t inter, int64_t in_row_stride) {
  const int64_t r = blockIdx.y;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= inter) return;
  const float g = r4dx::core::Bf16ToFloat(gu[r * in_row_stride + i]);
  const float u = r4dx::core::Bf16ToFloat(gu[r * in_row_stride + inter + i]);
  const float y = tanhf(g / 4.0f) * 4.0f * SigmoidF(g) * (tanhf(u / 25.0f) * 25.0f);
  out[r * inter + i] = r4dx::core::FloatToBf16(y);
}

__global__ __launch_bounds__(128) void SwigluSoftcapFp8WaveKernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ out_fp8, float* __restrict__ out_scale, int64_t rows,
    int64_t inter, int64_t in_row_stride) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int64_t r = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (r >= rows) return;
  const uint16_t* grow = gu + r * in_row_stride;
  uint8_t* orow = out_fp8 + r * inter;
  const int N4 = static_cast<int>(inter >> 2);
  const uint2* g2 = reinterpret_cast<const uint2*>(grow);
  const uint2* u2 = reinterpret_cast<const uint2*>(grow + inter);
  float4 vals[5];
  float lmax = 0.0f;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int n4 = lane + k * 32;
    if (n4 < N4) {
      const uint2 gv = g2[n4];
      const uint2 uv = u2[n4];
      const float g0 = Bf16LoF(gv.x), g1 = Bf16HiF(gv.x), g2v = Bf16LoF(gv.y), g3 = Bf16HiF(gv.y);
      const float u0 = Bf16LoF(uv.x), u1 = Bf16HiF(uv.x), u2v = Bf16LoF(uv.y), u3 = Bf16HiF(uv.y);
      const float4 y = make_float4(tanhf(g0 / 4.0f) * 4.0f * SigmoidF(g0) * (tanhf(u0 / 25.0f) * 25.0f),
                                   tanhf(g1 / 4.0f) * 4.0f * SigmoidF(g1) * (tanhf(u1 / 25.0f) * 25.0f),
                                   tanhf(g2v / 4.0f) * 4.0f * SigmoidF(g2v) * (tanhf(u2v / 25.0f) * 25.0f),
                                   tanhf(g3 / 4.0f) * 4.0f * SigmoidF(g3) * (tanhf(u3 / 25.0f) * 25.0f));
      vals[k] = y;
      lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
  }
  const float rmax = WaveMax(lmax);
  const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
  const float inv = 1.0f / sc;
  if (lane == 0) out_scale[r] = sc;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int n4 = lane + k * 32;
    if (n4 < N4) {
      reinterpret_cast<uint32_t*>(orow)[n4] =
          Pack4Fp8Hw(vals[k].x * inv, vals[k].y * inv, vals[k].z * inv, vals[k].w * inv);
    }
  }
}

__global__ __launch_bounds__(128) void SwigluSoftcapFp8Blk128Kernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ out_fp8, float* __restrict__ out_scale, int64_t inter,
    int64_t in_row_stride) {
  __shared__ float red[4];
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const uint16_t* grow = gu + r * in_row_stride;
  uint8_t* orow = out_fp8 + r * inter;
  const int N4 = static_cast<int>(inter >> 2);
  const uint2* g2 = reinterpret_cast<const uint2*>(grow);
  const uint2* u2 = reinterpret_cast<const uint2*>(grow + inter);
  float4 vals[4];
  float lmax = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int n4 = tid + k * 128;
    if (n4 < N4) {
      const uint2 gv = g2[n4];
      const uint2 uv = u2[n4];
      const float g0 = Bf16LoF(gv.x), g1 = Bf16HiF(gv.x), g2v = Bf16LoF(gv.y), g3 = Bf16HiF(gv.y);
      const float u0 = Bf16LoF(uv.x), u1 = Bf16HiF(uv.x), u2v = Bf16LoF(uv.y), u3 = Bf16HiF(uv.y);
      const float4 y = make_float4(tanhf(g0 / 4.0f) * 4.0f * SigmoidF(g0) * (tanhf(u0 / 25.0f) * 25.0f),
                                   tanhf(g1 / 4.0f) * 4.0f * SigmoidF(g1) * (tanhf(u1 / 25.0f) * 25.0f),
                                   tanhf(g2v / 4.0f) * 4.0f * SigmoidF(g2v) * (tanhf(u2v / 25.0f) * 25.0f),
                                   tanhf(g3 / 4.0f) * 4.0f * SigmoidF(g3) * (tanhf(u3 / 25.0f) * 25.0f));
      vals[k] = y;
      lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
  }
  const float wmax = WaveMax(lmax);
  if ((tid & 31) == 0) red[tid >> 5] = wmax;
  __syncthreads();
  const float rmax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
  const float inv = 1.0f / sc;
  if (tid == 0) out_scale[r] = sc;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int n4 = tid + k * 128;
    if (n4 < N4) {
      reinterpret_cast<uint32_t*>(orow)[n4] =
          Pack4Fp8Hw(vals[k].x * inv, vals[k].y * inv, vals[k].z * inv, vals[k].w * inv);
    }
  }
}

__global__ __launch_bounds__(kThreads) void SwigluSoftcapFp8Kernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ out_fp8, float* __restrict__ out_scale, int64_t inter,
    int64_t in_row_stride) {
  __shared__ float red[kWaves];
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const uint16_t* grow = gu + r * in_row_stride;
  uint8_t* orow = out_fp8 + r * inter;

  if (inter <= 4096 && (inter & 3) == 0 && (in_row_stride & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(gu) & 7) == 0 && (reinterpret_cast<uintptr_t>(out_fp8) & 3) == 0) {
    const int N4 = static_cast<int>(inter >> 2);
    const uint2* g2 = reinterpret_cast<const uint2*>(grow);
    const uint2* u2 = reinterpret_cast<const uint2*>(grow + inter);
    float4 vals[4];
    float lmax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n4 = tid + k * kThreads;
      if (n4 < N4) {
        const uint2 gv = g2[n4];
        const uint2 uv = u2[n4];
        const float g0 = Bf16LoF(gv.x), g1 = Bf16HiF(gv.x), g2v = Bf16LoF(gv.y), g3 = Bf16HiF(gv.y);
        const float u0 = Bf16LoF(uv.x), u1 = Bf16HiF(uv.x), u2v = Bf16LoF(uv.y), u3 = Bf16HiF(uv.y);
        const float4 y = make_float4(tanhf(g0 / 4.0f) * 4.0f * SigmoidF(g0) * (tanhf(u0 / 25.0f) * 25.0f),
                                     tanhf(g1 / 4.0f) * 4.0f * SigmoidF(g1) * (tanhf(u1 / 25.0f) * 25.0f),
                                     tanhf(g2v / 4.0f) * 4.0f * SigmoidF(g2v) * (tanhf(u2v / 25.0f) * 25.0f),
                                     tanhf(g3 / 4.0f) * 4.0f * SigmoidF(g3) * (tanhf(u3 / 25.0f) * 25.0f));
        vals[k] = y;
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
      }
    }
    const float rmax = BlockMax(lmax, red);
    const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
    const float inv = 1.0f / sc;
    if (tid == 0) out_scale[r] = sc;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n4 = tid + k * kThreads;
      if (n4 < N4) {
        reinterpret_cast<uint32_t*>(orow)[n4] =
            Pack4Fp8Hw(vals[k].x * inv, vals[k].y * inv, vals[k].z * inv, vals[k].w * inv);
      }
    }
    return;
  }

  float lmax = 0.0f;
  for (int64_t i = tid; i < inter; i += kThreads) {
    const float g = r4dx::core::Bf16ToFloat(grow[i]);
    const float u = r4dx::core::Bf16ToFloat(grow[inter + i]);
    const float y = tanhf(g / 4.0f) * 4.0f * SigmoidF(g) * (tanhf(u / 25.0f) * 25.0f);
    lmax = fmaxf(lmax, fabsf(y));
  }
  const float rmax = BlockMax(lmax, red);
  const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
  const float inv = 1.0f / sc;
  if (tid == 0) out_scale[r] = sc;
  for (int64_t i = tid; i < inter; i += kThreads) {
    const float g = r4dx::core::Bf16ToFloat(grow[i]);
    const float u = r4dx::core::Bf16ToFloat(grow[inter + i]);
    const float y = tanhf(g / 4.0f) * 4.0f * SigmoidF(g) * (tanhf(u / 25.0f) * 25.0f);
    orow[i] = Pack1Fp8Hw(y * inv);
  }
}

__global__ __launch_bounds__(kThreads) void LogitSoftcapKernel(const void* x, int x_bf16, int64_t xs, float* out,
                                                               int64_t os, int n, float cap) {
  const int64_t r = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const float v = LoadF(x, r * xs + i, x_bf16);
  out[r * os + i] = tanhf(v / cap) * cap;
}

// ---- reference attention with rel bias and sinks (r4dx_gemma_attn_ref_bf16kv + two terms) --------------------------
constexpr int kAttnMaxHeadDim = 512;

__device__ __forceinline__ float BlockReduce(float v, bool is_max, float* red) {
  for (int o = 16; o; o >>= 1) {
    const float w = __shfl_xor(v, o, 32);
    v = is_max ? fmaxf(v, w) : v + w;
  }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float out = red[0];
  for (int i = 1; i < kWaves; ++i) out = is_max ? fmaxf(out, red[i]) : out + red[i];
  __syncthreads();
  return out;
}

__global__ __launch_bounds__(kThreads) void Inkling2AttnRefKernel(const R4dxInkling2AttnRefArgs a) {
  __shared__ float sq[kAttnMaxHeadDim];
  __shared__ float sp[kThreads];
  __shared__ float red[kWaves];

  const int h = blockIdx.x, t = blockIdx.y;
  const int hd = a.head_dim, bs = a.block_size;
  const int kvh = h / (a.q_heads / a.kv_heads);
  const int qpos = a.ctx - a.q_len + t;
  const int* bt = reinterpret_cast<const int*>(a.block_table);
  const uint16_t* kv = reinterpret_cast<const uint16_t*>(a.kv);
  const float* rel = a.rel ? reinterpret_cast<const float*>(a.rel) + (static_cast<int64_t>(t) * a.q_heads + h) * a.rel_extent
                           : nullptr;
  const bool has_sink = a.sink != 0;
  const float sink = has_sink ? reinterpret_cast<const float*>(a.sink)[static_cast<int64_t>(t) * a.q_heads + h] : 0.0f;

  const int klow = r4d_win_klow(qpos, a.window);
  int khigh = qpos;
  if (khigh > a.ctx - 1) khigh = a.ctx - 1;

  const uint16_t* qrow = reinterpret_cast<const uint16_t*>(a.q) + (static_cast<int64_t>(t) * a.q_heads + h) * hd;
  for (int d = threadIdx.x; d < hd; d += kThreads) sq[d] = r4dx::core::Bf16ToFloat(qrow[d]);
  __syncthreads();

  auto key_base = [&](int k) -> int64_t {
    return static_cast<int64_t>(bt[k / bs]) * a.kv_block_stride + static_cast<int64_t>(kvh) * a.kv_head_stride +
           static_cast<int64_t>(k % bs) * 2 * hd;
  };
  auto score = [&](int k) -> float {
    const int64_t base = key_base(k);
    float acc = 0.0f;
    for (int d = 0; d < hd; ++d) acc += sq[d] * r4dx::core::Bf16ToFloat(kv[base + d]);
    acc = acc * a.scale;
    const int dist = qpos - k;
    if (rel != nullptr && dist < a.rel_extent) acc = acc + rel[dist];
    return acc;
  };

  float m = -INFINITY;
  for (int k0 = klow; k0 <= khigh; k0 += kThreads) {
    const int k = k0 + static_cast<int>(threadIdx.x);
    if (k <= khigh) m = fmaxf(m, score(k));
  }
  m = BlockReduce(m, true, red);
  if (has_sink) m = fmaxf(m, sink);

  float l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
  for (int k0 = klow; k0 <= khigh; k0 += kThreads) {
    const int k = k0 + static_cast<int>(threadIdx.x);
    float p = 0.0f;
    if (k <= khigh) p = expf(score(k) - m);
    sp[threadIdx.x] = p;
    l += p;
    __syncthreads();
    const int n = (khigh - k0 + 1 < kThreads) ? (khigh - k0 + 1) : kThreads;
    const int d0 = threadIdx.x, d1 = threadIdx.x + kThreads;
    for (int j = 0; j < n; ++j) {
      const int64_t vb = key_base(k0 + j) + hd;
      const float pj = sp[j];
      if (d0 < hd) acc0 += pj * r4dx::core::Bf16ToFloat(kv[vb + d0]);
      if (d1 < hd) acc1 += pj * r4dx::core::Bf16ToFloat(kv[vb + d1]);
    }
    __syncthreads();
  }
  l = BlockReduce(l, false, red);
  if (has_sink) l = l + expf(sink - m);

  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  uint16_t* orow = reinterpret_cast<uint16_t*>(a.out) + (static_cast<int64_t>(t) * a.q_heads + h) * hd;
  if (threadIdx.x < hd) orow[threadIdx.x] = r4dx::core::FloatToBf16(acc0 * inv);
  if (threadIdx.x + kThreads < hd) orow[threadIdx.x + kThreads] = r4dx::core::FloatToBf16(acc1 * inv);
}

// ---- fused h128 attention with on-the-fly relative bias, sink, window, paged bf16 KV (S3) --------------------------
constexpr int kFusedHd = 128;
constexpr int kFusedMaxGqa = 8;
constexpr int kFusedMaxDrel = 32;
constexpr int kFusedWaves = 4;  // 128 threads = 4 wave32s

__device__ __forceinline__ void Unpack4Bf16(uint2 v, float& f0, float& f1, float& f2, float& f3) {
  f0 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(v.x & 0xFFFFu));
  f1 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(v.x >> 16));
  f2 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(v.y & 0xFFFFu));
  f3 = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(v.y >> 16));
}

__device__ __forceinline__ uint2 Pack4Bf16(float f0, float f1, float f2, float f3) {
  const uint32_t lo = static_cast<uint32_t>(r4dx::core::FloatToBf16(f0)) |
                      (static_cast<uint32_t>(r4dx::core::FloatToBf16(f1)) << 16);
  const uint32_t hi = static_cast<uint32_t>(r4dx::core::FloatToBf16(f2)) |
                      (static_cast<uint32_t>(r4dx::core::FloatToBf16(f3)) << 16);
  return make_uint2(lo, hi);
}

// Decode kernel (q_len == 1): grid = (kv_heads, n_splits), block = (128) = 4 waves.
// Exact two-pass softmax per 256-key tile in LDS: K is read once (Pass 1 writes scores[GQA][256] and finds exact
// tile max), V is read once (Pass 2 accumulates exp(s - m) * V with zero per-key rescaling).
// If n_splits == 1, merges waves in LDS, applies sink, and writes bf16 out directly.
// If n_splits > 1, merges waves in LDS and writes (m, l, o[128]) per (q_head, split) to workspace.
constexpr int kDecTile = 128;
template <int GQA>
__global__ __launch_bounds__(kFusedWaves * 32) void Inkling2AttnDecodeSplitKernel(
    const R4dxInkling2AttnFusedArgs a, int n_splits) {
  __shared__ float s_tile[GQA][kDecTile];
  __shared__ float sm[GQA][kFusedWaves];
  __shared__ float sl[kFusedWaves];
  __shared__ float so[kFusedWaves][kFusedHd];

  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(blockIdx.z);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qh0 = kvh * GQA;
  const int64_t t_qoff = static_cast<int64_t>(t) * a.q_heads;
  const int qpos = (a.pos_dev != 0) ? (*reinterpret_cast<const int32_t*>(a.pos_dev) + t) : (a.ctx - a.q_len + t);
  const int klow = r4d_win_klow(qpos, a.window);
  const int klen = qpos - klow + 1;
  int active_splits = (klen > kDecTile && n_splits > 1) ? ((klen + kDecTile - 1) / kDecTile) : 1;
  if (active_splits > n_splits) active_splits = n_splits;
  if (split >= active_splits) {
    return;
  }
  const int per_split = (klen + active_splits - 1) / active_splits;
  const int s_begin = klow + split * per_split;
  const int s_end = (s_begin + per_split < qpos + 1) ? (s_begin + per_split) : (qpos + 1);

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(a.q);
  const uint16_t* kv_ptr = reinterpret_cast<const uint16_t*>(a.kv);
  const int* bt = reinterpret_cast<const int*>(a.block_table);
  const float* r_ptr = a.r ? reinterpret_cast<const float*>(a.r) : nullptr;
  const float* proj_ptr = a.rel_proj ? reinterpret_cast<const float*>(a.rel_proj) : nullptr;
  const bool has_rel = (r_ptr != nullptr && proj_ptr != nullptr && a.d_rel > 0 && a.rel_extent > 0);
  const int64_t q_stride = a.q_row_stride > 0 ? a.q_row_stride : static_cast<int64_t>(a.q_heads) * kFusedHd;
  const int64_t g_stride = a.gate_row_stride > 0 ? a.gate_row_stride : static_cast<int64_t>(a.q_heads) * kFusedHd;

  float q0[GQA], q1[GQA], q2[GQA], q3[GQA];
  float o0[GQA], o1[GQA], o2[GQA], o3[GQA];
  float mv[GQA], lv[GQA];
  float rv[GQA];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    const uint2 qv = *reinterpret_cast<const uint2*>(q_ptr + static_cast<int64_t>(t) * q_stride +
                                                       static_cast<int64_t>(qh0 + g) * kFusedHd + lane * 4);
    Unpack4Bf16(qv, q0[g], q1[g], q2[g], q3[g]);
    o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    mv[g] = -INFINITY;
    lv[g] = 0.0f;
    rv[g] = (has_rel && lane < a.d_rel) ? r_ptr[(t_qoff + qh0 + g) * a.d_rel + lane] : 0.0f;
  }

  const int bs = a.block_size;
  for (int tb = s_begin; tb < s_end; tb += kDecTile) {
    const int tlen = (s_end - tb < kDecTile) ? (s_end - tb) : kDecTile;
    // Pass 1: read K once, compute scores and tile max per wave.
    float tm[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) tm[g] = -INFINITY;
    for (int j = wave; j < tlen; j += kFusedWaves) {
      const int k = tb + j;
      const int64_t base = static_cast<int64_t>(bt[k / bs]) * a.kv_block_stride +
                           static_cast<int64_t>(kvh) * a.kv_head_stride +
                           static_cast<int64_t>(k % bs) * (2 * kFusedHd);
      float k0, k1, k2, k3;
      if (a.kv_fp8) {
        const uint32_t p = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(a.kv) + base + lane * 4);
        Unpack4Fp8(p, k0, k1, k2, k3);
      } else {
        const uint2 kv_k = *reinterpret_cast<const uint2*>(kv_ptr + base + lane * 4);
        Unpack4Bf16(kv_k, k0, k1, k2, k3);
      }
      const int dist = qpos - k;
      const bool use_rel = has_rel && dist < a.rel_extent;
      const float pj = (use_rel && lane < a.d_rel) ? proj_ptr[static_cast<int64_t>(lane) * a.rel_extent + dist] : 0.0f;
#pragma unroll
      for (int g = 0; g < GQA; ++g) {
        float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
        dot = WaveSum(dot) * a.scale;
        if (use_rel) {
          float rb = rv[g] * pj;
          rb = WaveSum(rb);
          dot += rb;
        }
        if (lane == 0) s_tile[g][j] = dot;
        tm[g] = fmaxf(tm[g], dot);
      }
    }
    // Reduce tile max across the 4 waves via sm[][] in one barrier.
    if (lane == 0) {
#pragma unroll
      for (int g = 0; g < GQA; ++g) sm[g][wave] = tm[g];
    }
    Ink2LdsBarrier();
    float tile_m[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      float mg = sm[g][0];
#pragma unroll
      for (int w = 1; w < kFusedWaves; ++w) mg = fmaxf(mg, sm[g][w]);
      tile_m[g] = mg;
    }
    // Pass 2: read V once, accumulate exp(s - tile_m) * V with zero per-key rescaling.
    float tl[GQA], to0[GQA], to1[GQA], to2[GQA], to3[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      tl[g] = 0.0f;
      to0[g] = to1[g] = to2[g] = to3[g] = 0.0f;
    }
    for (int j = wave; j < tlen; j += kFusedWaves) {
      const int k = tb + j;
      const int64_t base = static_cast<int64_t>(bt[k / bs]) * a.kv_block_stride +
                           static_cast<int64_t>(kvh) * a.kv_head_stride +
                           static_cast<int64_t>(k % bs) * (2 * kFusedHd);
      float v0, v1, v2, v3;
      if (a.kv_fp8) {
        const uint32_t p =
            *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(a.kv) + base + kFusedHd + lane * 4);
        Unpack4Fp8(p, v0, v1, v2, v3);
      } else {
        const uint2 kv_v = *reinterpret_cast<const uint2*>(kv_ptr + base + kFusedHd + lane * 4);
        Unpack4Bf16(kv_v, v0, v1, v2, v3);
      }
#pragma unroll
      for (int g = 0; g < GQA; ++g) {
        const float p = expf(s_tile[g][j] - tile_m[g]);
        tl[g] += p;
        to0[g] += p * v0;
        to1[g] += p * v1;
        to2[g] += p * v2;
        to3[g] += p * v3;
      }
    }
    // Fold this tile into (mv, lv, o) (only happens >1 time if s_end - s_begin > 256).
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      if (mv[g] == -INFINITY) {
        mv[g] = tile_m[g];
        lv[g] = tl[g];
        o0[g] = to0[g];
        o1[g] = to1[g];
        o2[g] = to2[g];
        o3[g] = to3[g];
      } else {
        const float mn = fmaxf(mv[g], tile_m[g]);
        const float a0 = expf(mv[g] - mn);
        const float a1 = expf(tile_m[g] - mn);
        lv[g] = lv[g] * a0 + tl[g] * a1;
        o0[g] = o0[g] * a0 + to0[g] * a1;
        o1[g] = o1[g] * a0 + to1[g] * a1;
        o2[g] = o2[g] * a0 + to2[g] * a1;
        o3[g] = o3[g] * a0 + to3[g] * a1;
        mv[g] = mn;
      }
    }
    Ink2LdsBarrier();
  }

  const float* sink_ptr = a.sink ? reinterpret_cast<const float*>(a.sink) : nullptr;
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(a.out);
  float* ws_ptr = reinterpret_cast<float*>(a.workspace);

#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    if (lane == 0) {
      sm[0][wave] = mv[g];
      sl[wave] = lv[g];
    }
    so[wave][lane * 4 + 0] = o0[g];
    so[wave][lane * 4 + 1] = o1[g];
    so[wave][lane * 4 + 2] = o2[g];
    so[wave][lane * 4 + 3] = o3[g];
    Ink2LdsBarrier();

    if (wave == 0) {
      float m_all = -INFINITY;
#pragma unroll
      for (int w = 0; w < kFusedWaves; ++w) m_all = fmaxf(m_all, sm[0][w]);
      float l_all = 0.0f;
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
      for (int w = 0; w < kFusedWaves; ++w) {
        if (sl[w] > 0.0f) {
          const float scale_w = expf(sm[0][w] - m_all);
          l_all += sl[w] * scale_w;
          r0 += so[w][lane * 4 + 0] * scale_w;
          r1 += so[w][lane * 4 + 1] * scale_w;
          r2 += so[w][lane * 4 + 2] * scale_w;
          r3 += so[w][lane * 4 + 3] * scale_w;
        }
      }
      const int64_t th = t_qoff + qh0 + g;
      if (n_splits == 1) {
        if (sink_ptr != nullptr) {
          const float sv = sink_ptr[th];
          const float mn = fmaxf(m_all, sv);
          const float alpha = (m_all == -INFINITY) ? 0.0f : expf(m_all - mn);
          l_all = l_all * alpha + expf(sv - mn);
          r0 *= alpha;
          r1 *= alpha;
          r2 *= alpha;
          r3 *= alpha;
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float y0 = r0 * inv, y1 = r1 * inv, y2 = r2 * inv, y3 = r3 * inv;
        if (a.gate != 0) {
          const uint2 gv = *reinterpret_cast<const uint2*>(
              reinterpret_cast<const uint16_t*>(a.gate) + static_cast<int64_t>(t) * g_stride +
              static_cast<int64_t>(qh0 + g) * kFusedHd + lane * 4);
          float g0, g1, g2, g3;
          Unpack4Bf16(gv, g0, g1, g2, g3);
          y0 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y0)) * SigmoidF(g0);
          y1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y1)) * SigmoidF(g1);
          y2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y2)) * SigmoidF(g2);
          y3 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y3)) * SigmoidF(g3);
        }
        *reinterpret_cast<uint2*>(out_ptr + th * kFusedHd + lane * 4) = Pack4Bf16(y0, y1, y2, y3);
      } else {
        // Workspace layout per (t, h, split): [m, l, o[0..127]] (130 floats).
        float* dst = ws_ptr + (th * n_splits + split) * (kFusedHd + 2);
        if (lane == 0) {
          dst[0] = m_all;
          dst[1] = l_all;
        }
        dst[2 + lane * 4 + 0] = r0;
        dst[2 + lane * 4 + 1] = r1;
        dst[2 + lane * 4 + 2] = r2;
        dst[2 + lane * 4 + 3] = r3;
      }
    }
    Ink2LdsBarrier();
  }
}

// Combine kernel for split-K decode: grid = (q_heads, q_len), block = (32).
__global__ __launch_bounds__(32) void Inkling2AttnDecodeCombineKernel(
    const float* __restrict__ ws, const float* __restrict__ sink, const uint16_t* __restrict__ gate,
    int64_t gate_row_stride, uint16_t* __restrict__ out, int q_heads, int q_len, int ctx_host,
    const int32_t* __restrict__ pos_dev, int window, int n_splits) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int64_t th = static_cast<int64_t>(t) * q_heads + h;
  const int lane = threadIdx.x;
  const int qpos = (pos_dev != nullptr) ? (*pos_dev + t) : (ctx_host - q_len + t);
  const int klen = qpos - r4d_win_klow(qpos, window) + 1;
  int active_splits = (klen > kDecTile && n_splits > 1) ? ((klen + kDecTile - 1) / kDecTile) : 1;
  if (active_splits > n_splits) active_splits = n_splits;

  const float* base = ws + th * n_splits * (kFusedHd + 2);
  float m_all = (sink != nullptr) ? sink[th] : -INFINITY;
  for (int s = 0; s < active_splits; ++s) {
    const float ms = base[static_cast<int64_t>(s) * (kFusedHd + 2) + 0];
    m_all = fmaxf(m_all, ms);
  }
  float l_all = (sink != nullptr) ? expf(sink[th] - m_all) : 0.0f;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  for (int s = 0; s < active_splits; ++s) {
    const float* src = base + static_cast<int64_t>(s) * (kFusedHd + 2);
    const float ls = src[1];
    if (ls > 0.0f) {
      const float sc = expf(src[0] - m_all);
      l_all += ls * sc;
      r0 += src[2 + lane * 4 + 0] * sc;
      r1 += src[2 + lane * 4 + 1] * sc;
      r2 += src[2 + lane * 4 + 2] * sc;
      r3 += src[2 + lane * 4 + 3] * sc;
    }
  }
  const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  float y0 = r0 * inv, y1 = r1 * inv, y2 = r2 * inv, y3 = r3 * inv;
  if (gate != nullptr) {
    const int64_t g_stride = gate_row_stride > 0 ? gate_row_stride : static_cast<int64_t>(q_heads) * kFusedHd;
    const uint2 gv = *reinterpret_cast<const uint2*>(gate + static_cast<int64_t>(t) * g_stride +
                                                      static_cast<int64_t>(h) * kFusedHd + lane * 4);
    float g0, g1, g2, g3;
    Unpack4Bf16(gv, g0, g1, g2, g3);
    y0 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y0)) * SigmoidF(g0);
    y1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y1)) * SigmoidF(g1);
    y2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y2)) * SigmoidF(g2);
    y3 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y3)) * SigmoidF(g3);
  }
  *reinterpret_cast<uint2*>(out + th * kFusedHd + lane * 4) = Pack4Bf16(y0, y1, y2, y3);
}

// Prefill kernel (q_len > 1): grid = (kv_heads, ceil(q_len / 4)), block = (128) = 4 waves.
// Wave w handles query row t = t0 + w across all GQA query heads; all 4 waves cooperatively load BK = 16
// K/V rows into LDS (8 KiB total) so every K/V load is reused across 4 * GQA = 12 query vectors.
constexpr int kPrefillBK = 16;
template <int GQA>
__global__ __launch_bounds__(kFusedWaves * 32) void Inkling2AttnPrefillKernel(const R4dxInkling2AttnFusedArgs a) {
  __shared__ uint2 sk[kPrefillBK][32];  // 16 x 128 bf16 = 4 KiB
  __shared__ uint2 sv[kPrefillBK][32];  // 16 x 128 bf16 = 4 KiB

  const int kvh = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * kFusedWaves;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = t0 + wave;
  const bool valid_t = t < a.q_len;
  const int qh0 = kvh * GQA;
  const int ctx = (a.pos_dev != 0) ? (*reinterpret_cast<const int32_t*>(a.pos_dev) + a.q_len) : a.ctx;
  const int qpos = ctx - a.q_len + t;
  const int klow = valid_t ? r4d_win_klow(qpos, a.window) : ctx;
  const int khigh = valid_t ? (qpos < ctx - 1 ? qpos : ctx - 1) : -1;

  // Tile K range covering all valid queries in this block [t0 .. min(t0+3, q_len-1)].
  const int t_last = (t0 + kFusedWaves - 1 < a.q_len) ? (t0 + kFusedWaves - 1) : (a.q_len - 1);
  const int k_tile_begin = r4d_win_klow(ctx - a.q_len + t0, a.window);
  const int k_tile_end_raw = ctx - a.q_len + t_last;
  const int k_tile_end = (k_tile_end_raw < ctx - 1 ? k_tile_end_raw : ctx - 1) + 1;

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(a.q);
  const uint16_t* kv_ptr = reinterpret_cast<const uint16_t*>(a.kv);
  const int* bt = reinterpret_cast<const int*>(a.block_table);
  const float* r_ptr = a.r ? reinterpret_cast<const float*>(a.r) : nullptr;
  const float* proj_ptr = a.rel_proj ? reinterpret_cast<const float*>(a.rel_proj) : nullptr;
  const bool has_rel = (r_ptr != nullptr && proj_ptr != nullptr && a.d_rel > 0 && a.rel_extent > 0);
  const int64_t q_stride = a.q_row_stride > 0 ? a.q_row_stride : static_cast<int64_t>(a.q_heads) * kFusedHd;

  float q0[GQA], q1[GQA], q2[GQA], q3[GQA];
  float o0[GQA], o1[GQA], o2[GQA], o3[GQA];
  float mv[GQA], lv[GQA];
  float rv[GQA];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    if (valid_t) {
      const int64_t qoff = static_cast<int64_t>(t) * q_stride + static_cast<int64_t>(qh0 + g) * kFusedHd + lane * 4;
      Unpack4Bf16(*reinterpret_cast<const uint2*>(q_ptr + qoff), q0[g], q1[g], q2[g], q3[g]);
      rv[g] = (has_rel && lane < a.d_rel)
                  ? r_ptr[(static_cast<int64_t>(t) * a.q_heads + qh0 + g) * a.d_rel + lane]
                  : 0.0f;
    } else {
      q0[g] = q1[g] = q2[g] = q3[g] = 0.0f;
      rv[g] = 0.0f;
    }
    o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    mv[g] = -INFINITY;
    lv[g] = 0.0f;
  }

  const int bs = a.block_size;
  for (int kb = k_tile_begin; kb < k_tile_end; kb += kPrefillBK) {
    const int n_tile = (k_tile_end - kb < kPrefillBK) ? (k_tile_end - kb) : kPrefillBK;
    // Cooperative load of n_tile K and V rows into LDS (4 waves x 32 lanes = 128 threads; 4 rows per wave).
    for (int j = wave; j < n_tile; j += kFusedWaves) {
      const int k = kb + j;
      const int64_t base = static_cast<int64_t>(bt[k / bs]) * a.kv_block_stride +
                           static_cast<int64_t>(kvh) * a.kv_head_stride +
                           static_cast<int64_t>(k % bs) * (2 * kFusedHd);
      if (a.kv_fp8) {
        const uint8_t* kv8 = reinterpret_cast<const uint8_t*>(a.kv);
        sk[j][lane].x = *reinterpret_cast<const uint32_t*>(kv8 + base + lane * 4);
        sv[j][lane].x = *reinterpret_cast<const uint32_t*>(kv8 + base + kFusedHd + lane * 4);
      } else {
        sk[j][lane] = *reinterpret_cast<const uint2*>(kv_ptr + base + lane * 4);
        sv[j][lane] = *reinterpret_cast<const uint2*>(kv_ptr + base + kFusedHd + lane * 4);
      }
    }
    Ink2LdsBarrier();

    if (valid_t) {
      for (int j = 0; j < n_tile; ++j) {
        const int k = kb + j;
        if (k < klow || k > khigh) continue;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (a.kv_fp8) {
          Unpack4Fp8(sk[j][lane].x, k0, k1, k2, k3);
          Unpack4Fp8(sv[j][lane].x, v0, v1, v2, v3);
        } else {
          Unpack4Bf16(sk[j][lane], k0, k1, k2, k3);
          Unpack4Bf16(sv[j][lane], v0, v1, v2, v3);
        }

        const int dist = qpos - k;
        const bool use_rel = has_rel && dist < a.rel_extent;
        const float pj = (use_rel && lane < a.d_rel) ? proj_ptr[static_cast<int64_t>(lane) * a.rel_extent + dist] : 0.0f;

#pragma unroll
        for (int g = 0; g < GQA; ++g) {
          float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
          dot = WaveSum(dot) * a.scale;
          if (use_rel) {
            float rb = rv[g] * pj;
            rb = WaveSum(rb);
            dot += rb;
          }
          const float mn = fmaxf(mv[g], dot);
          const float alpha = (mv[g] == -INFINITY) ? 0.0f : expf(mv[g] - mn);
          const float p = expf(dot - mn);
          lv[g] = lv[g] * alpha + p;
          o0[g] = o0[g] * alpha + p * v0;
          o1[g] = o1[g] * alpha + p * v1;
          o2[g] = o2[g] * alpha + p * v2;
          o3[g] = o3[g] * alpha + p * v3;
          mv[g] = mn;
        }
      }
    }
    Ink2LdsBarrier();
  }

  if (!valid_t) return;
  const float* sink_ptr = a.sink ? reinterpret_cast<const float*>(a.sink) : nullptr;
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(a.out);
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    const int h = qh0 + g;
    if (sink_ptr != nullptr) {
      const float sv_s = sink_ptr[static_cast<int64_t>(t) * a.q_heads + h];
      const float mn = fmaxf(mv[g], sv_s);
      const float alpha = (mv[g] == -INFINITY) ? 0.0f : expf(mv[g] - mn);
      lv[g] = lv[g] * alpha + expf(sv_s - mn);
      o0[g] *= alpha;
      o1[g] *= alpha;
      o2[g] *= alpha;
      o3[g] *= alpha;
    }
    const float inv = (lv[g] > 0.0f) ? (1.0f / lv[g]) : 0.0f;
    const int64_t ooff = (static_cast<int64_t>(t) * a.q_heads + h) * kFusedHd + lane * 4;
    *reinterpret_cast<uint2*>(out_ptr + ooff) = Pack4Bf16(o0[g] * inv, o1[g] * inv, o2[g] * inv, o3[g] * inv);
  }
}

// WMMA BF16 FlashAttention prefill kernel (gfx1201, head_dim == 128, d_rel <= 16):
// Grid = (q_heads, ceil(q_len / (16 * kWavesPerBlk))), Block = (kWavesPerBlk * 32) (16 query rows per wave).
// Uses 16x16x16 bf16 WMMA for both Q*K^T (8 ops) and P*V (16 ops, 2-term P) per 16-key tile.
template <int kWavesPerBlk>
__global__ __launch_bounds__(kWavesPerBlk * 32) void Inkling2AttnPrefillWmmaKernel(
    const R4dxInkling2AttnFusedArgs a) {
  constexpr int kQRows = kWavesPerBlk * 16;
  constexpr int kWmmaKPitch = 132;  // +4 bf16 (66 dwords) avoids 16-way LDS bank conflicts on frag()
  __shared__ alignas(16) unsigned short sk[16][kWmmaKPitch];     // ~4.1 KiB: K[16][128]
  __shared__ alignas(16) unsigned short sv_t[128][20];            // 5 KiB: V^T[128][16] (stride 20 avoids LDS bank conflicts)
  __shared__ alignas(16) unsigned short sp_hi[kWavesPerBlk][16][20];  // <=5 KiB: P_hi[wave][16][16] (bf16)
  __shared__ alignas(16) unsigned short sp_lo[kWavesPerBlk][16][20];  // <=5 KiB: P_lo[wave][16][16] (bf16 residual)
  __shared__ float sr[kWavesPerBlk][16][16];                      // <=8 KiB: r[wave][16][d_rel]
  __shared__ float s_proj[16][kQRows + 16];                       // <=9 KiB: cached rel_proj slice per K-tile

  const int h = static_cast<int>(blockIdx.x);
  const int gqa = a.q_heads / a.kv_heads;
  const int kvh = h / gqa;
  // Reverse causal Q-block scheduling: longest blocks start first.
  const int t0 = static_cast<int>(gridDim.y - 1 - blockIdx.y) * kQRows;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tw = t0 + wave * 16;
  const int n = lane & 15;
  const int m_hi = (lane >> 4) * 8;

  const int ctx = (a.pos_dev != 0) ? (*reinterpret_cast<const int32_t*>(a.pos_dev) + a.q_len) : a.ctx;
  const int t_last = (t0 + kQRows - 1 < a.q_len) ? (t0 + kQRows - 1) : (a.q_len - 1);
  const int k_tile_begin = r4d_win_klow(ctx - a.q_len + t0, a.window);
  const int k_tile_end_raw = ctx - a.q_len + t_last;
  const int k_tile_end = (k_tile_end_raw < ctx - 1 ? k_tile_end_raw : ctx - 1) + 1;

  const unsigned short* q_ptr = reinterpret_cast<const unsigned short*>(a.q);
  const uint16_t* kv_ptr = reinterpret_cast<const uint16_t*>(a.kv);
  const uint8_t* kv8_ptr = reinterpret_cast<const uint8_t*>(a.kv);
  const int* bt = reinterpret_cast<const int*>(a.block_table);
  const float* r_ptr = a.r ? reinterpret_cast<const float*>(a.r) : nullptr;
  const float* proj_ptr = a.rel_proj ? reinterpret_cast<const float*>(a.rel_proj) : nullptr;
  const bool has_rel = (r_ptr != nullptr && proj_ptr != nullptr && a.d_rel > 0 && a.rel_extent > 0);

  // Load Q[16][128] into 8 v8bf fragments (32 VGPRs).
  const int64_t q_stride = a.q_row_stride > 0 ? a.q_row_stride : static_cast<int64_t>(a.q_heads) * 128;
  v8bf q_frag[8];
  const int qr = tw + n;
  if (qr < a.q_len) {
    const unsigned short* qrow = q_ptr + static_cast<size_t>(qr) * q_stride + static_cast<size_t>(h) * 128 +
                                 4 * (lane >> 4);
#pragma unroll
    for (int s = 0; s < 8; ++s) q_frag[s] = fragP(qrow + s * 16);
  } else {
#pragma unroll
    for (int s = 0; s < 8; ++s) q_frag[s] = v8bf{};
  }

  // Load r[16][d_rel] into LDS once per wave.
  if (has_rel) {
    for (int idx = lane; idx < 16 * 16; idx += 32) {
      const int rm = idx >> 4;
      const int rd = idx & 15;
      const int rt = tw + rm;
      sr[wave][rm][rd] =
          (rt < a.q_len && rd < a.d_rel) ? r_ptr[(static_cast<int64_t>(rt) * a.q_heads + h) * a.d_rel + rd] : 0.0f;
    }
  }

  v8f o_frag[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) o_frag[d] = v8f{};
  float m_row[8], l_row[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    m_row[e] = -INFINITY;
    l_row[e] = 0.0f;
  }

  const int bs = a.block_size;
  const int w_t_last = (tw + 15 < a.q_len) ? (tw + 15) : (a.q_len - 1);
  const int w_klow = (tw < a.q_len) ? r4d_win_klow(ctx - a.q_len + tw, a.window) : ctx;
  const int w_khigh = (tw < a.q_len) ? ((ctx - a.q_len + w_t_last < ctx - 1) ? (ctx - a.q_len + w_t_last) : (ctx - 1)) : -1;
  const int w_klow_max = (tw < a.q_len) ? r4d_win_klow(ctx - a.q_len + w_t_last, a.window) : ctx;
  const int w_qpos_min = ctx - a.q_len + tw;
  const int w_qpos_max = ctx - a.q_len + w_t_last;

  for (int kb = k_tile_begin; kb < k_tile_end; kb += 16) {
    const int n_tile = (k_tile_end - kb < 16) ? (k_tile_end - kb) : 16;
    const int d0 = (ctx - a.q_len + t0) - (kb + n_tile - 1);
    const int d1 = (ctx - a.q_len + t_last) - kb;
    const int n_dist = d1 - d0 + 1;
    const bool has_rel_tile = has_rel && (d1 >= 0) && (d0 < a.rel_extent);
    if (has_rel_tile) {
      for (int rd = wave; rd < a.d_rel; rd += kWavesPerBlk) {
        const float* pr = proj_ptr + static_cast<int64_t>(rd) * a.rel_extent;
        for (int di = lane; di < n_dist; di += 32) {
          const int dist = d0 + di;
          s_proj[rd][di] = (dist >= 0 && dist < a.rel_extent) ? pr[dist] : 0.0f;
        }
      }
    }
    // Cooperative load of K[16][128] and V^T[128][16].
    for (int j = wave; j < 16; j += kWavesPerBlk) {
      if (j < n_tile) {
        const int k = kb + j;
        const int64_t base = static_cast<int64_t>(bt[k / bs]) * a.kv_block_stride +
                             static_cast<int64_t>(kvh) * a.kv_head_stride +
                             static_cast<int64_t>(k % bs) * (2 * kFusedHd);
        uint2 kv_k, kv_v;
        if (a.kv_fp8) {
          float f0, f1, f2, f3;
          Unpack4Fp8(*reinterpret_cast<const uint32_t*>(kv8_ptr + base + lane * 4), f0, f1, f2, f3);
          kv_k = Pack4Bf16(f0, f1, f2, f3);
          Unpack4Fp8(*reinterpret_cast<const uint32_t*>(kv8_ptr + base + kFusedHd + lane * 4), f0, f1, f2, f3);
          kv_v = Pack4Bf16(f0, f1, f2, f3);
        } else {
          kv_k = *reinterpret_cast<const uint2*>(kv_ptr + base + lane * 4);
          kv_v = *reinterpret_cast<const uint2*>(kv_ptr + base + kFusedHd + lane * 4);
        }
        *reinterpret_cast<uint2*>(&sk[j][lane * 4]) = kv_k;
        sv_t[lane * 4 + 0][j] = static_cast<unsigned short>(kv_v.x & 0xFFFFu);
        sv_t[lane * 4 + 1][j] = static_cast<unsigned short>(kv_v.x >> 16);
        sv_t[lane * 4 + 2][j] = static_cast<unsigned short>(kv_v.y & 0xFFFFu);
        sv_t[lane * 4 + 3][j] = static_cast<unsigned short>(kv_v.y >> 16);
      } else {
        *reinterpret_cast<uint2*>(&sk[j][lane * 4]) = make_uint2(0u, 0u);
        sv_t[lane * 4 + 0][j] = 0;
        sv_t[lane * 4 + 1][j] = 0;
        sv_t[lane * 4 + 2][j] = 0;
        sv_t[lane * 4 + 3][j] = 0;
      }
    }
    Ink2LdsBarrier();

    if (tw < a.q_len && w_khigh >= kb && w_klow < kb + n_tile) {
      // 1. Q * K^T (8 WMMA ops)
      v8f sc = {};
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        sc = mma(q_frag[s], frag(&sk[0][0], kWmmaKPitch, 0, s * 16, lane), sc);
      }
      // 2. Scale, rel bias (via LDS-cached rel_proj), causal/window mask, online softmax -> sp_hi/sp_lo
      const int k = kb + n;
      const bool valid_k = (n < n_tile) && (k < ctx);
      const bool wave_interior = (n_tile == 16) && (kb + 15 <= w_qpos_min) &&
                                 (kb >= w_klow_max) && (tw + 15 < a.q_len);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = m_hi + e;
        const int t = tw + m;
        const int qpos = ctx - a.q_len + t;
        float val = -INFINITY;
        if (wave_interior && !has_rel_tile) {
          val = sc[e] * a.scale;
        } else if (wave_interior && has_rel_tile && (w_qpos_max - kb < a.rel_extent)) {
          val = sc[e] * a.scale;
          const int di = (qpos - k) - d0;
          float rb = 0.0f;
          for (int rd = 0; rd < a.d_rel; ++rd) {
            rb = fmaf(sr[wave][m][rd], s_proj[rd][di], rb);
          }
          val += rb;
        } else {
          const bool valid = valid_k && (t < a.q_len) && (k >= r4d_win_klow(qpos, a.window)) && (k <= qpos);
          if (valid) {
            val = sc[e] * a.scale;
            if (has_rel_tile) {
              const int dist = qpos - k;
              if (dist < a.rel_extent) {
                const int di = dist - d0;
                float rb = 0.0f;
                for (int rd = 0; rd < a.d_rel; ++rd) {
                  rb = fmaf(sr[wave][m][rd], s_proj[rd][di], rb);
                }
                val += rb;
              }
            }
          }
        }
        const float tm = HalfWaveMax(val);
        if (tm != -INFINITY) {
          const bool rescale = (tm > m_row[e]);
          const float mn = rescale ? tm : m_row[e];
          const float alpha = rescale ? ((m_row[e] == -INFINITY) ? 0.0f : expf(m_row[e] - mn)) : 1.0f;
          const float pv = (val == -INFINITY) ? 0.0f : expf(val - mn);
          l_row[e] = l_row[e] * alpha + HalfWaveSum(pv);
          m_row[e] = mn;
          const uint16_t p_hi_u = r4dx::core::FloatToBf16(pv);
          const uint16_t p_lo_u = r4dx::core::FloatToBf16(pv - r4dx::core::Bf16ToFloat(p_hi_u));
          sp_hi[wave][m][n] = p_hi_u;
          sp_lo[wave][m][n] = p_lo_u;
          if (rescale && alpha != 1.0f) {
#pragma unroll
            for (int d = 0; d < 8; ++d) o_frag[d][e] *= alpha;
          }
        } else {
          sp_hi[wave][m][n] = 0;
          sp_lo[wave][m][n] = 0;
        }
      }
      asm volatile("s_wait_dscnt 0x0" ::: "memory");
      // 3. P * V (2-term bf16 split for 14-bit P precision -> <= 1-2 bf16 ULP, zero extra V loads), 2-deep V prefetch.
      const v8bf p_hi_f = frag(&sp_hi[wave][0][0], 20, 0, 0, lane);
      const v8bf p_lo_f = frag(&sp_lo[wave][0][0], 20, 0, 0, lane);
      v8bf vf0 = frag(&sv_t[0][0], 20, 0, 0, lane);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const v8bf vf1 = (d + 1 < 8) ? frag(&sv_t[0][0], 20, (d + 1) * 16, 0, lane) : v8bf{};
        __builtin_amdgcn_sched_barrier(0);
        o_frag[d] = mma(p_hi_f, vf0, o_frag[d]);
        o_frag[d] = mma(p_lo_f, vf0, o_frag[d]);
        vf0 = vf1;
      }
    }
    Ink2LdsBarrier();
  }

  // Epilogue: sink + normalize + store bf16.
  const float* sink_ptr = a.sink ? reinterpret_cast<const float*>(a.sink) : nullptr;
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(a.out);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int m = m_hi + e;
    const int t = tw + m;
    if (t >= a.q_len) continue;
    float scale_o;
    if (sink_ptr != nullptr) {
      const float sv_s = sink_ptr[static_cast<int64_t>(t) * a.q_heads + h];
      const float mn = fmaxf(m_row[e], sv_s);
      const float alpha = (m_row[e] == -INFINITY) ? 0.0f : expf(m_row[e] - mn);
      const float l_tot = l_row[e] * alpha + expf(sv_s - mn);
      scale_o = (l_tot > 0.0f) ? (alpha / l_tot) : 0.0f;
    } else {
      scale_o = (l_row[e] > 0.0f) ? (1.0f / l_row[e]) : 0.0f;
    }
    uint16_t* orow = out_ptr + (static_cast<int64_t>(t) * a.q_heads + h) * 128;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      orow[d * 16 + n] = r4dx::core::FloatToBf16(o_frag[d][e] * scale_o);
    }
  }
}

typedef int v2i __attribute__((ext_vector_type(2)));
__device__ __forceinline__ v8f mma8(v2i a, v2i b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

// Contiguous 8-byte fragment at kbase + 8 * (lane >> 4) -> single ds_load_b64 with zero bank conflicts at +8 padding.
__device__ __forceinline__ v2i frag8c(const uint8_t* src, int pitch, int base, int kbase, int lane) {
  return *reinterpret_cast<const v2i*>(src + (base + (lane & 15)) * pitch + kbase + 8 * (lane >> 4));
}

// Native FA4 FP8 WMMA FlashAttention prefill kernel (gfx1201, head_dim == 128, d_rel <= 16, K-tile = 64):
// - Contiguous frag8c ds_load_b64 on both K and V^T (bank-conflict-free +8 byte LDS padding)
// - 32-key sub-tiles (2x16 keys) reusing Q fragments across sub-tile halves
// - Direct FP8 KV path uses FA4 max_offset=8.0f + v_dot4_f32_fp8_fp8 unbiased rowsum + direct mma8 into o_frag
// - 4-deep V-fragment ring buffer + sched_barrier, LDS-only barriers, reverse causal Q-block scheduling, async K/V
//   register prefetch overlap across tiles (kWavesPerBlk == 8).
template <int kWavesPerBlk, bool kKvFp8Direct = false>
__global__ __launch_bounds__(kWavesPerBlk * 32) void Inkling2AttnPrefillFp8WmmaKernel(
    const R4dxInkling2AttnFusedArgs a,
    const uint8_t* __restrict__ kv8_ptr,
    const int* __restrict__ bt,
    const uint8_t* __restrict__ kv8_s,
    const float2* __restrict__ kv_sc_s) {
  constexpr int kQRows = kWavesPerBlk * 16;
  constexpr int kKTile = 64;
  constexpr int kKPitch = 136;  // 128 + 8 bytes: 8-byte aligned, zero bank conflicts on ds_load_b64
  constexpr int kVPitch = 72;   // 64 + 8 bytes: 8-byte aligned, zero bank conflicts on ds_load_b64
  constexpr int kGroups = kKTile / (kWavesPerBlk * 4);
  constexpr float kLog2E = 1.4426950408889634f;
  __shared__ alignas(16) uint8_t sk[kKTile][kKPitch];   // 8,704 B: K[64][128] fp8
  __shared__ alignas(16) uint8_t sv_t[128][kVPitch];    // 9,216 B: V^T[128][64] fp8
  __shared__ float s_proj[16][kQRows + kKTile];         // <=12,288 B: cached rel_proj slice per 64-K tile
  __shared__ float sk_scale[kKTile];
  __shared__ float sv_scale[kKTile];

  const int h = static_cast<int>(blockIdx.x);
  const int gqa = a.q_heads / a.kv_heads;
  const int kvh = h / gqa;
  // Reverse causal Q-block scheduling: longest causal blocks start first to avoid tail wave starvation.
  const int t0 = static_cast<int>(gridDim.y - 1 - blockIdx.y) * kQRows;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tw = t0 + wave * 16;
  const int c = lane & 15;   // this lane's query row within the wave
  const int hh = lane >> 4;  // keys 8*hh..8*hh+7 of an S^T half, dims 8*hh..8*hh+7 of an O^T tile

  const int ctx = (a.pos_dev != 0) ? (*reinterpret_cast<const int32_t*>(a.pos_dev) + a.q_len) : a.ctx;
  const int t_last = (t0 + kQRows - 1 < a.q_len) ? (t0 + kQRows - 1) : (a.q_len - 1);
  const int k_tile_begin = r4d_win_klow(ctx - a.q_len + t0, a.window);
  const int k_tile_end_raw = ctx - a.q_len + t_last;
  const int k_tile_end = (k_tile_end_raw < ctx - 1 ? k_tile_end_raw : ctx - 1) + 1;

  const unsigned short* q_ptr = reinterpret_cast<const unsigned short*>(a.q);
  const uint16_t* kv_ptr = reinterpret_cast<const uint16_t*>(a.kv);
  const float* r_ptr = a.r ? reinterpret_cast<const float*>(a.r) : nullptr;
  const float* proj_ptr = a.rel_proj ? reinterpret_cast<const float*>(a.rel_proj) : nullptr;
  const bool has_rel = (r_ptr != nullptr && proj_ptr != nullptr && a.d_rel > 0 && a.rel_extent > 0);

  // 2-pass L0-cached Q[16][128] -> 8 v2i FP8 fragments with contiguous 8-element layout matching frag8c (0 spills).
  const int64_t q_stride = a.q_row_stride > 0 ? a.q_row_stride : static_cast<int64_t>(a.q_heads) * 128;
  v2i q_frag[8];
  float q_sc = 0.0f;
  const int qr = tw + c;
  if (qr < a.q_len) {
    const unsigned short* qrow =
        q_ptr + static_cast<size_t>(qr) * q_stride + static_cast<size_t>(h) * 128 + 8 * hh;
    float q_max = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint2 q0 = *reinterpret_cast<const uint2*>(qrow + s * 16);
      const uint2 q1 = *reinterpret_cast<const uint2*>(qrow + s * 16 + 4);
      q_max = fmaxf(q_max, fabsf(Bf16LoF(q0.x)));
      q_max = fmaxf(q_max, fabsf(Bf16HiF(q0.x)));
      q_max = fmaxf(q_max, fabsf(Bf16LoF(q0.y)));
      q_max = fmaxf(q_max, fabsf(Bf16HiF(q0.y)));
      q_max = fmaxf(q_max, fabsf(Bf16LoF(q1.x)));
      q_max = fmaxf(q_max, fabsf(Bf16HiF(q1.x)));
      q_max = fmaxf(q_max, fabsf(Bf16LoF(q1.y)));
      q_max = fmaxf(q_max, fabsf(Bf16HiF(q1.y)));
    }
    q_max = fmaxf(q_max, __shfl_xor(q_max, 16, 32));
    q_sc = fmaxf(q_max, 1e-6f) * (1.0f / 256.0f);
    const float q_inv = 1.0f / q_sc;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint2 q0 = *reinterpret_cast<const uint2*>(qrow + s * 16);
      const uint2 q1 = *reinterpret_cast<const uint2*>(qrow + s * 16 + 4);
      const uint32_t w0 = Pack4Fp8Hw(Bf16LoF(q0.x) * q_inv, Bf16HiF(q0.x) * q_inv,
                                     Bf16LoF(q0.y) * q_inv, Bf16HiF(q0.y) * q_inv);
      const uint32_t w1 = Pack4Fp8Hw(Bf16LoF(q1.x) * q_inv, Bf16HiF(q1.x) * q_inv,
                                     Bf16LoF(q1.y) * q_inv, Bf16HiF(q1.y) * q_inv);
      q_frag[s] = v2i{static_cast<int>(w0), static_cast<int>(w1)};
    }
  } else {
#pragma unroll
    for (int s = 0; s < 8; ++s) q_frag[s] = v2i{0, 0};
  }
  const float q_sc_l2 = q_sc * a.scale * kLog2E;

  float r_reg[16];
#pragma unroll
  for (int rd = 0; rd < 16; ++rd) r_reg[rd] = 0.0f;
  if (has_rel && qr < a.q_len) {
    const float* rp = r_ptr + (static_cast<int64_t>(qr) * a.q_heads + h) * a.d_rel;
#pragma unroll
    for (int rd = 0; rd < 16; ++rd) {
      if (rd < a.d_rel) r_reg[rd] = rp[rd] * kLog2E;
    }
  }

  v8f o_frag[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) o_frag[d] = v8f{};
  float m_row = -INFINITY, l_row = 0.0f;

  const int bs = a.block_size;
  const int w_t_last = (tw + 15 < a.q_len) ? (tw + 15) : (a.q_len - 1);
  const int w_klow = (tw < a.q_len) ? r4d_win_klow(ctx - a.q_len + tw, a.window) : ctx;
  const int w_khigh = (tw < a.q_len) ? ((ctx - a.q_len + w_t_last < ctx - 1) ? (ctx - a.q_len + w_t_last) : (ctx - 1)) : -1;
  const int w_klow_max = (tw < a.q_len) ? r4d_win_klow(ctx - a.q_len + w_t_last, a.window) : ctx;
  const int w_qpos_min = ctx - a.q_len + tw;
  const int w_qpos_max = ctx - a.q_len + w_t_last;
  const int qpos_c = ctx - a.q_len + qr;
  const int klow_c = (qr < a.q_len) ? r4d_win_klow(qpos_c, a.window) : ctx;

  if (k_tile_begin < k_tile_end) {
    const bool fast_blk16_base = (bs == 16) && ((k_tile_begin & 3) == 0);
    for (int kb = k_tile_begin; kb < k_tile_end; kb += kKTile) {
      const int n_tile = (k_tile_end - kb < kKTile) ? (k_tile_end - kb) : kKTile;
      const int d0 = (ctx - a.q_len + t0) - (kb + n_tile - 1);
      const int d1 = (ctx - a.q_len + t_last) - kb;
      const int n_dist = d1 - d0 + 1;
      const bool has_rel_tile = has_rel && (d1 >= 0) && (d0 < a.rel_extent);

      if (has_rel_tile) {
        for (int rd = wave; rd < a.d_rel; rd += kWavesPerBlk) {
          const float* pr = proj_ptr + static_cast<int64_t>(rd) * a.rel_extent;
          for (int di = lane; di < n_dist; di += 32) {
            const int dist = d0 + di;
            s_proj[rd][di] = (dist >= 0 && dist < a.rel_extent) ? pr[dist] : 0.0f;
          }
        }
      }
#pragma unroll 1
      for (int grp = 0; grp < kGroups; ++grp) {
        const int j0 = wave * 4 + grp * (kWavesPerBlk * 4);
        uint32_t k4[4], v4[4];
        float ksc[4], vsc[4];
        if constexpr (kKvFp8Direct) {
          if (kv8_s != nullptr && j0 + 3 < n_tile) {
            const int64_t kv_stride = static_cast<int64_t>(a.kv_heads) * (2 * kFusedHd);
            const int64_t ks0 = static_cast<int64_t>(kb + j0 - a.kv_fp8_k0);
            const uint8_t* p = kv8_s + (ks0 * a.kv_heads + kvh) * (2 * kFusedHd) + lane * 4;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              k4[g] = *reinterpret_cast<const uint32_t*>(p + g * kv_stride);
              v4[g] = *reinterpret_cast<const uint32_t*>(p + g * kv_stride + kFusedHd);
            }
          } else if (fast_blk16_base && kv8_s == nullptr && j0 + 3 < n_tile) {
            const int k0 = kb + j0;
            const int blk_idx = __builtin_amdgcn_readfirstlane(k0 >> 4);
            const int blk_id = a.kv_identity_table ? blk_idx : __builtin_amdgcn_readfirstlane(bt[blk_idx]);
            const int64_t blk_base = static_cast<int64_t>(blk_id) * a.kv_block_stride +
                                     static_cast<int64_t>(kvh) * a.kv_head_stride +
                                     static_cast<int64_t>(k0 & 15) * (2 * kFusedHd);
            const uint8_t* p = kv8_ptr + blk_base + lane * 4;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              k4[g] = *reinterpret_cast<const uint32_t*>(p + g * (2 * kFusedHd));
              v4[g] = *reinterpret_cast<const uint32_t*>(p + g * (2 * kFusedHd) + kFusedHd);
            }
          } else {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int j = j0 + g;
              uint32_t kv = 0u, vv = 0u;
              if (j < n_tile) {
                const int k = kb + j;
                if (kv8_s != nullptr) {
                  const int64_t sbase =
                      (static_cast<int64_t>(k - a.kv_fp8_k0) * a.kv_heads + kvh) * (2 * kFusedHd);
                  kv = *reinterpret_cast<const uint32_t*>(kv8_s + sbase + lane * 4);
                  vv = *reinterpret_cast<const uint32_t*>(kv8_s + sbase + kFusedHd + lane * 4);
                } else {
                  const int blk_idx = k / bs;
                  const int blk_id = a.kv_identity_table ? blk_idx : bt[blk_idx];
                  const int64_t base = static_cast<int64_t>(blk_id) * a.kv_block_stride +
                                       static_cast<int64_t>(kvh) * a.kv_head_stride +
                                       static_cast<int64_t>(k % bs) * (2 * kFusedHd);
                  kv = *reinterpret_cast<const uint32_t*>(kv8_ptr + base + lane * 4);
                  vv = *reinterpret_cast<const uint32_t*>(kv8_ptr + base + kFusedHd + lane * 4);
                }
              }
              k4[g] = kv;
              v4[g] = vv;
            }
          }
        } else {
          if (kv8_s != nullptr && j0 + 3 < n_tile) {
            const int64_t kv_stride = static_cast<int64_t>(a.kv_heads) * (2 * kFusedHd);
            const int64_t ks0 = static_cast<int64_t>(kb + j0 - a.kv_fp8_k0);
            const uint8_t* p = kv8_s + (ks0 * a.kv_heads + kvh) * (2 * kFusedHd) + lane * 4;
            const float2* sp = kv_sc_s + ks0 * a.kv_heads + kvh;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              k4[g] = *reinterpret_cast<const uint32_t*>(p + g * kv_stride);
              v4[g] = *reinterpret_cast<const uint32_t*>(p + g * kv_stride + kFusedHd);
              const float2 sc = sp[g * a.kv_heads];
              ksc[g] = sc.x;
              vsc[g] = sc.y;
            }
          } else {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int j = j0 + g;
              uint32_t kv = 0u, vv = 0u;
              float ks_v = 0.0f, vs_v = 0.0f;
              if (j < n_tile) {
                const int k = kb + j;
                if (kv8_s != nullptr) {
                  const int ks = k - a.kv_fp8_k0;
                  const int64_t sbase = (static_cast<int64_t>(ks) * a.kv_heads + kvh) * (2 * kFusedHd);
                  kv = *reinterpret_cast<const uint32_t*>(kv8_s + sbase + lane * 4);
                  vv = *reinterpret_cast<const uint32_t*>(kv8_s + sbase + kFusedHd + lane * 4);
                  const float2 sc = kv_sc_s[static_cast<int64_t>(ks) * a.kv_heads + kvh];
                  ks_v = sc.x;
                  vs_v = sc.y;
                } else {
                  const int64_t base = static_cast<int64_t>(bt[k / bs]) * a.kv_block_stride +
                                       static_cast<int64_t>(kvh) * a.kv_head_stride +
                                       static_cast<int64_t>(k % bs) * (2 * kFusedHd);
                  if (a.kv_fp8) {
                    kv = *reinterpret_cast<const uint32_t*>(kv8_ptr + base + lane * 4);
                    vv = *reinterpret_cast<const uint32_t*>(kv8_ptr + base + kFusedHd + lane * 4);
                    ks_v = 1.0f;
                    vs_v = 1.0f;
                  } else {
                    const uint2 kv_k = *reinterpret_cast<const uint2*>(kv_ptr + base + lane * 4);
                    const uint2 kv_v = *reinterpret_cast<const uint2*>(kv_ptr + base + kFusedHd + lane * 4);
                    const float kf0 = Bf16LoF(kv_k.x), kf1 = Bf16HiF(kv_k.x);
                    const float kf2 = Bf16LoF(kv_k.y), kf3 = Bf16HiF(kv_k.y);
                    const float vf0 = Bf16LoF(kv_v.x), vf1 = Bf16HiF(kv_v.x);
                    const float vf2 = Bf16LoF(kv_v.y), vf3 = Bf16HiF(kv_v.y);
                    const float k_max = WaveMax(fmaxf(fmaxf(fabsf(kf0), fabsf(kf1)), fmaxf(fabsf(kf2), fabsf(kf3))));
                    const float v_max = WaveMax(fmaxf(fmaxf(fabsf(vf0), fabsf(vf1)), fmaxf(fabsf(vf2), fabsf(vf3))));
                    ks_v = fmaxf(k_max, 1e-6f) * (1.0f / 256.0f);
                    vs_v = fmaxf(v_max, 1e-6f) * (1.0f / 256.0f);
                    const float k_inv = 1.0f / ks_v, v_inv = 1.0f / vs_v;
                    kv = Pack4Fp8Hw(kf0 * k_inv, kf1 * k_inv, kf2 * k_inv, kf3 * k_inv);
                    vv = Pack4Fp8Hw(vf0 * v_inv, vf1 * v_inv, vf2 * v_inv, vf3 * v_inv);
                  }
                }
              }
              k4[g] = kv;
              v4[g] = vv;
              ksc[g] = ks_v;
              vsc[g] = vs_v;
            }
          }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          *reinterpret_cast<uint32_t*>(&sk[j0 + g][lane * 4]) = k4[g];
          if constexpr (!kKvFp8Direct) {
            if (lane == 0) {
              sk_scale[j0 + g] = ksc[g];
              sv_scale[j0 + g] = vsc[g];
            }
          }
        }
        uint32_t tv0, tv1, tv2, tv3;
        Ink2Transpose4x4Bytes(v4[0], v4[1], v4[2], v4[3], tv0, tv1, tv2, tv3);
        *reinterpret_cast<uint32_t*>(&sv_t[lane * 4 + 0][j0]) = tv0;
        *reinterpret_cast<uint32_t*>(&sv_t[lane * 4 + 1][j0]) = tv1;
        *reinterpret_cast<uint32_t*>(&sv_t[lane * 4 + 2][j0]) = tv2;
        *reinterpret_cast<uint32_t*>(&sv_t[lane * 4 + 3][j0]) = tv3;
      }
      Ink2LdsBarrier();

      if (tw < a.q_len && w_khigh >= kb && w_klow < kb + n_tile) {
#pragma unroll 1
        for (int mt = 0; mt < kKTile / 16; ++mt) {
          const int mt_off = mt * 16;
          if (mt_off >= n_tile) break;
          const int mt_k0 = kb + mt_off;
          if (mt_k0 > w_khigh) break;
          if (mt_k0 + 16 <= w_klow) continue;

          // 1. S^T = K * Q^T over 16 keys (8 FP8 WMMAs, two independent accumulation chains, frag8c ds_load_b64).
          v8f s_a = {}, s_b = {};
#pragma unroll
          for (int s = 0; s < 8; s += 2) {
            const v2i kf0 = frag8c(&sk[0][0], kKPitch, mt_off, s * 16, lane);
            const v2i kf1 = frag8c(&sk[0][0], kKPitch, mt_off, (s + 1) * 16, lane);
            s_a = mma8(kf0, q_frag[s], s_a);
            s_b = mma8(kf1, q_frag[s + 1], s_b);
          }
          const v8f s_acc = s_a + s_b;

          // 2. Scale into the log2 domain, mask, relative bias.
          const int kl = mt_off + 8 * hh;
          const bool wave_interior = (mt_off + 16 <= n_tile) && (mt_k0 + 15 <= w_qpos_min) &&
                                     (mt_k0 >= w_klow_max) && (tw + 15 < a.q_len);
          float sc[8];
          if (wave_interior && !has_rel_tile) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              sc[e] = kKvFp8Direct ? (s_acc[e] * q_sc_l2) : (s_acc[e] * (q_sc_l2 * sk_scale[kl + e]));
            }
          } else if (wave_interior && has_rel_tile && (w_qpos_max - mt_k0 < a.rel_extent)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              sc[e] = kKvFp8Direct ? (s_acc[e] * q_sc_l2) : (s_acc[e] * (q_sc_l2 * sk_scale[kl + e]));
            }
            const int di0 = (qpos_c - (kb + kl)) - d0;
#pragma unroll
            for (int rd = 0; rd < 16; ++rd) {
              if (rd < a.d_rel) {
                const float rr = r_reg[rd];
                const float* sp = &s_proj[rd][di0 - 7];
#pragma unroll
                for (int e = 0; e < 8; ++e) sc[e] = fmaf(rr, sp[7 - e], sc[e]);
              }
            }
          } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int k = kb + kl + e;
              const bool valid = (qr < a.q_len) && (kl + e < n_tile) && (k >= klow_c) && (k <= qpos_c);
              float v = -INFINITY;
              if (valid) {
                v = kKvFp8Direct ? (s_acc[e] * q_sc_l2) : (s_acc[e] * (q_sc_l2 * sk_scale[kl + e]));
                if (has_rel_tile) {
                  const int dist = qpos_c - k;
                  if (dist < a.rel_extent) {
                    const int di = dist - d0;
#pragma unroll
                    for (int rd = 0; rd < 16; ++rd) {
                      if (rd < a.d_rel) v = fmaf(r_reg[rd], s_proj[rd][di], v);
                    }
                  }
                }
              }
              sc[e] = v;
            }
          }

          // 3. Online softmax (log2 domain, hardware exp2) -> FP8 P fragment registers.
          float smax = sc[0];
#pragma unroll
          for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
          const float rmax = fmaxf(smax, __shfl_xor(smax, 16, 32));
          float p_sc = 0.0f;
          uint32_t p_lo = 0u, p_hi = 0u;
          if (rmax != -INFINITY) {
            if (rmax > m_row) {
              const float alpha = (m_row == -INFINITY) ? 0.0f : FastExp2(m_row - rmax);
#pragma unroll
              for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int e = 0; e < 8; ++e) o_frag[d][e] *= alpha;
              }
              l_row *= alpha;
              m_row = rmax;
            }
            if constexpr (kKvFp8Direct) {
              const float m_off = m_row - 8.0f;
              p_lo = Pack4Fp8Hw(FastExp2(sc[0] - m_off), FastExp2(sc[1] - m_off),
                                FastExp2(sc[2] - m_off), FastExp2(sc[3] - m_off));
              p_hi = Pack4Fp8Hw(FastExp2(sc[4] - m_off), FastExp2(sc[5] - m_off),
                                FastExp2(sc[6] - m_off), FastExp2(sc[7] - m_off));
              l_row = Ink2Dot4Fp8(p_lo, 0x38383838u, l_row);
              l_row = Ink2Dot4Fp8(p_hi, 0x38383838u, l_row);
            } else {
              float lsum = 0.0f;
              float lpmax = 0.0f;
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                const float pv = FastExp2(sc[e] - m_row);
                lsum += pv;
                const float wv = pv * sv_scale[kl + e];
                sc[e] = wv;
                lpmax = fmaxf(lpmax, wv);
              }
              l_row += lsum;
              const float pmax = fmaxf(lpmax, __shfl_xor(lpmax, 16, 32));
              p_sc = pmax * (1.0f / 256.0f);
              const float p_inv = (pmax > 0.0f) ? (256.0f / pmax) : 0.0f;
              p_lo = Pack4Fp8Hw(sc[0] * p_inv, sc[1] * p_inv, sc[2] * p_inv, sc[3] * p_inv);
              p_hi = Pack4Fp8Hw(sc[4] * p_inv, sc[5] * p_inv, sc[6] * p_inv, sc[7] * p_inv);
            }
          }
          const v2i p_frag = v2i{static_cast<int>(p_lo), static_cast<int>(p_hi)};

          // 4. O^T += V^T * P^T using 4-deep V-fragment ring buffer + sched_barrier.
          if (__any(rmax != -INFINITY)) {
            v2i vf[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) vf[d] = frag8c(&sv_t[0][0], kVPitch, d * 16, mt_off, lane);
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (kKvFp8Direct) {
#pragma unroll
              for (int d = 0; d < 4; ++d) {
                o_frag[d] = mma8(vf[d], p_frag, o_frag[d]);
                vf[d] = frag8c(&sv_t[0][0], kVPitch, (d + 4) * 16, mt_off, lane);
              }
              __builtin_amdgcn_sched_barrier(0);
#pragma unroll
              for (int d = 0; d < 4; ++d) o_frag[d + 4] = mma8(vf[d], p_frag, o_frag[d + 4]);
            } else {
#pragma unroll
              for (int d = 0; d < 4; ++d) {
                const v8f acc = mma8(vf[d], p_frag, v8f{});
#pragma unroll
                for (int e = 0; e < 8; ++e) o_frag[d][e] = fmaf(acc[e], p_sc, o_frag[d][e]);
                vf[d] = frag8c(&sv_t[0][0], kVPitch, (d + 4) * 16, mt_off, lane);
              }
              __builtin_amdgcn_sched_barrier(0);
#pragma unroll
              for (int d = 0; d < 4; ++d) {
                const v8f acc = mma8(vf[d], p_frag, v8f{});
#pragma unroll
                for (int e = 0; e < 8; ++e) o_frag[d + 4][e] = fmaf(acc[e], p_sc, o_frag[d + 4][e]);
              }
            }
          }
        }
      }
      Ink2LdsBarrier();
    }
  }

  // Epilogue: merge the two key halves' row sums, apply the sink, normalize, store bf16 (one uint4 per O^T tile).
  if (qr < a.q_len) {
    const float l_sum = l_row + __shfl_xor(l_row, 16, 32);
    const float* sink_ptr = a.sink ? reinterpret_cast<const float*>(a.sink) : nullptr;
    float scale_o;
    if (sink_ptr != nullptr) {
      const float sv_s = sink_ptr[static_cast<int64_t>(qr) * a.q_heads + h] * kLog2E;
      const float mn = fmaxf(m_row, sv_s);
      const float alpha = (m_row == -INFINITY) ? 0.0f : FastExp2(m_row - mn);
      const float sink_term = kKvFp8Direct ? FastExp2(sv_s - mn + 8.0f) : FastExp2(sv_s - mn);
      const float l_tot = l_sum * alpha + sink_term;
      scale_o = (l_tot > 0.0f) ? (alpha / l_tot) : 0.0f;
    } else {
      scale_o = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    uint16_t* orow = reinterpret_cast<uint16_t*>(a.out) + (static_cast<int64_t>(qr) * a.q_heads + h) * 128;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      uint32_t w[4];
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        w[e >> 1] = static_cast<uint32_t>(r4dx::core::FloatToBf16(o_frag[d][e] * scale_o)) |
                    (static_cast<uint32_t>(r4dx::core::FloatToBf16(o_frag[d][e + 1] * scale_o)) << 16);
      }
      *reinterpret_cast<uint4*>(orow + d * 16 + 8 * hh) = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
}

// ---- small dense GEMM: uint4 vectorized (8x bf16/load) + 4-row prefill tiling ----------
__global__ __launch_bounds__(32) void Dense3Bf16DecodeKernel(const uint16_t* __restrict__ x_all, Ptr3U16 w,
                                                             float* __restrict__ out_all, int M, int N, int K) {
  const int64_t m = blockIdx.y;
  const int gate = static_cast<int>(blockIdx.z);
  const int n = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x;
  if (n >= N) return;
  const int64_t gm = static_cast<int64_t>(gate) * M + m;
  const uint16_t* xr = x_all + gm * K;
  const uint16_t* wr = w.p[gate] + static_cast<int64_t>(n) * K;
  float a = 0.0f;
  if ((K & 7) == 0) {
    const int K8 = K >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xr);
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    for (int k = lane; k < K8; k += 32) a += Dot8Bf16(x8[k], w8[k]);
  } else {
    for (int k = lane; k < K; k += 32) a += r4dx::core::Bf16ToFloat(xr[k]) * r4dx::core::Bf16ToFloat(wr[k]);
  }
  a = WaveSum(a);
  if (lane == 0) out_all[gm * N + n] = a;
}

__global__ __launch_bounds__(32) void DenseBf16DecodeKernel(const uint16_t* __restrict__ x, int64_t xs,
                                                            const uint16_t* __restrict__ w, void* __restrict__ out,
                                                            int out_bf16, int64_t os, int N, int K) {
  const int64_t m = blockIdx.y;
  const int n = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x;
  if (n >= N) return;
  const uint16_t* xr = x + m * xs;
  const uint16_t* wr = w + static_cast<int64_t>(n) * K;
  float a = 0.0f;
  if ((K & 7) == 0 && (xs & 7) == 0) {
    const int K8 = K >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xr);
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    for (int k = lane; k < K8; k += 32) a += Dot8Bf16(x8[k], w8[k]);
  } else {
    for (int k = lane; k < K; k += 32) a += r4dx::core::Bf16ToFloat(xr[k]) * r4dx::core::Bf16ToFloat(wr[k]);
  }
  a = WaveSum(a);
  if (lane != 0) return;
  if (out_bf16) {
    static_cast<uint16_t*>(out)[m * os + n] = r4dx::core::FloatToBf16(a);
  } else {
    static_cast<float*>(out)[m * os + n] = a;
  }
}

__global__ __launch_bounds__(128) void DenseBf16Tiled4Kernel(const uint16_t* __restrict__ x, int64_t xs,
                                                             const uint16_t* __restrict__ w, void* __restrict__ out,
                                                             int out_bf16, int64_t os, int M, int N, int K) {
  const int m0 = static_cast<int>(blockIdx.y) * 4;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = static_cast<int>(blockIdx.x) * 4 + wave;
  if (n >= N) return;
  const int nm = (M - m0 < 4) ? (M - m0) : 4;
  const int K8 = K >> 3;
  const int64_t xs8 = xs >> 3;
  const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m0) * xs);
  const uint4* w8 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int k = lane; k < K8; k += 32) {
    const uint4 wv = w8[k];
    a0 += Dot8Bf16(x8[k], wv);
    if (nm > 1) a1 += Dot8Bf16(x8[xs8 + k], wv);
    if (nm > 2) a2 += Dot8Bf16(x8[2 * xs8 + k], wv);
    if (nm > 3) a3 += Dot8Bf16(x8[3 * xs8 + k], wv);
  }
  a0 = WaveSum(a0);
  if (nm > 1) a1 = WaveSum(a1);
  if (nm > 2) a2 = WaveSum(a2);
  if (nm > 3) a3 = WaveSum(a3);
  if (lane != 0) return;
  auto store = [&](int dm, float v) {
    const int64_t idx = static_cast<int64_t>(m0 + dm) * os + n;
    if (out_bf16) static_cast<uint16_t*>(out)[idx] = r4dx::core::FloatToBf16(v);
    else static_cast<float*>(out)[idx] = v;
  };
  store(0, a0);
  if (nm > 1) store(1, a1);
  if (nm > 2) store(2, a2);
  if (nm > 3) store(3, a3);
}

__global__ __launch_bounds__(kThreads) void DenseBf16Kernel(const uint16_t* __restrict__ x, int64_t xs,
                                                            const uint16_t* __restrict__ w, void* __restrict__ out,
                                                            int out_bf16, int64_t os, int N, int K) {
  const int64_t m = blockIdx.y;
  const int n = blockIdx.x * kWaves + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  const uint16_t* xr = x + m * xs;
  const uint16_t* wr = w + static_cast<int64_t>(n) * K;
  float a = 0.0f;
  for (int k = lane; k < K; k += 32) a += r4dx::core::Bf16ToFloat(xr[k]) * r4dx::core::Bf16ToFloat(wr[k]);
  a = WaveSum(a);
  if (lane != 0) return;
  if (out_bf16) {
    static_cast<uint16_t*>(out)[m * os + n] = r4dx::core::FloatToBf16(a);
  } else {
    static_cast<float*>(out)[m * os + n] = a;
  }
}

template <int BN_TILES, int BK>
__global__ __launch_bounds__(128) void DenseBf16WmmaKernel(
    const uint16_t* __restrict__ x_all, int64_t x_gate_stride, int64_t xs, Ptr3U16 w, void* __restrict__ out_all,
    int64_t out_gate_stride, int out_bf16, int64_t os, int M, int N, int K) {
  constexpr int kBn = BN_TILES * 16;
  constexpr int kU4PerRow = BK / 8;
  __shared__ alignas(16) unsigned short sA[64][BK];
  __shared__ alignas(16) unsigned short sB[kBn][BK];
  const int gate = static_cast<int>(blockIdx.z);
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  const int n0 = static_cast<int>(blockIdx.x) * kBn;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* x_gate = x_all + static_cast<int64_t>(gate) * x_gate_stride;
  const uint16_t* w_gate = w.p[gate];

  v8f acc[BN_TILES];
#pragma unroll
  for (int nt = 0; nt < BN_TILES; ++nt) acc[nt] = v8f{};

  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int idx = tid; idx < 64 * kU4PerRow; idx += 128) {
      const int r = idx / kU4PerRow;
      const int k8 = (idx & (kU4PerRow - 1)) * 8;
      *reinterpret_cast<uint4*>(&sA[r][k8]) =
          (m0 + r < M) ? *reinterpret_cast<const uint4*>(x_gate + static_cast<int64_t>(m0 + r) * xs + k0 + k8)
                       : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int idx = tid; idx < kBn * kU4PerRow; idx += 128) {
      const int rn = idx / kU4PerRow;
      const int k8 = (idx & (kU4PerRow - 1)) * 8;
      *reinterpret_cast<uint4*>(&sB[rn][k8]) =
          *reinterpret_cast<const uint4*>(w_gate + static_cast<int64_t>(n0 + rn) * K + k0 + k8);
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < BN_TILES; ++nt) {
      acc[nt] = gemm<BK / 16>(&sA[0][0], BK, wave, &sB[0][0], BK, nt, lane, acc[nt]);
    }
    __syncthreads();
  }

  const int m_hi = m0 + wave * 16 + (lane >> 4) * 8;
  const int n_col = lane & 15;
  const int64_t og = static_cast<int64_t>(gate) * out_gate_stride;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int m = m_hi + e;
    if (m >= M) continue;
    const int64_t row = og + static_cast<int64_t>(m) * os;
#pragma unroll
    for (int nt = 0; nt < BN_TILES; ++nt) {
      const int n = n0 + nt * 16 + n_col;
      const float v = acc[nt][e];
      if (out_bf16) static_cast<uint16_t*>(out_all)[row + n] = r4dx::core::FloatToBf16(v);
      else static_cast<float*>(out_all)[row + n] = v;
    }
  }
}

void RunHead(const char* fn, HeadArgs a, int64_t stream) {
  if (a.T <= 0 || a.heads <= 0) return;
  if (a.x == nullptr) Fail(fn, "null x");
  if (a.d < 4 || a.d > kMaxHeadDim || a.d % 4 != 0) Fail(fn, "d must be a multiple of 4 in 4..512");
  if (a.x_row_stride < static_cast<int64_t>(a.heads) * a.d) Fail(fn, "x_row_stride < heads * d");
  if (a.o.out == 0) Fail(fn, "null output");
  if (a.o.kind == 0) {
    if (a.o.out_row_stride < static_cast<int64_t>(a.heads) * a.d) Fail(fn, "out_row_stride < heads * d");
  } else if (a.o.kind == 1) {
    if (a.o.block_table == 0 || a.o.block_size <= 0 || (a.o.pos_dev == 0 && a.pos0 < 0))
      Fail(fn, "paged output needs a block table, block_size > 0, pos0 >= 0");
    if (a.o.col_offset != 0 && a.o.col_offset != a.d) Fail(fn, "col_offset must be 0 (K) or d (V)");
  } else {
    Fail(fn, "out kind must be 0 (dense) or 1 (paged KV)");
  }
  const int64_t waves = static_cast<int64_t>(a.T) * a.heads;
  const unsigned blocks = static_cast<unsigned>((waves + kWaves - 1) / kWaves);
  hipLaunchKernelGGL(HeadKernel, dim3(blocks), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), a);
  CheckLaunch(fn);
}

}  // namespace

extern "C" {

void r4dx_inkling2_attnres_prenorm_fp8_f32(const int64_t* states, const int64_t* inv_rms, int n_states,
                                           int64_t queries, int nq, int64_t out, int64_t norm_weight, int64_t out_bf16,
                                           int64_t out_fp8, int64_t out_scale, int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_attnres_f32";
  if (T <= 0) return;
  if (states == nullptr || n_states < 1 || n_states > kMaxStates) Fail(fn, "n_states must be 1..6 with a pointer array");
  if (nq < 1 || nq > kMaxQueries) Fail(fn, "nq must be 1..4");
  if (H < 1 || H > 8192) Fail(fn, "H must be 1..8192");
  const bool fuse_norm =
      (norm_weight != 0 && (out_bf16 != 0 || (out_fp8 != 0 && out_scale != 0)) && nq == 1);
  if (queries == 0 || (out == 0 && !fuse_norm)) Fail(fn, "null queries / out");
  AttnResPtrs p{};
  int all_prenorm = 1;
  for (int i = 0; i < n_states; ++i) {
    if (states[i] == 0) Fail(fn, "null state pointer");
    p.s[i] = reinterpret_cast<const float*>(states[i]);
    p.inv[i] = (inv_rms != nullptr && inv_rms[i] != 0) ? reinterpret_cast<const float*>(inv_rms[i]) : nullptr;
    if (p.inv[i] == nullptr) all_prenorm = 0;
  }
  hipLaunchKernelGGL(AttnResPrenormKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), p, n_states, all_prenorm,
                     reinterpret_cast<const float*>(queries), nq, reinterpret_cast<float*>(out),
                     fuse_norm ? reinterpret_cast<const uint16_t*>(norm_weight) : nullptr,
                     fuse_norm ? reinterpret_cast<uint16_t*>(out_bf16) : nullptr,
                     (fuse_norm && out_fp8 != 0 && out_scale != 0) ? reinterpret_cast<uint8_t*>(out_fp8) : nullptr,
                     (fuse_norm && out_fp8 != 0 && out_scale != 0) ? reinterpret_cast<float*>(out_scale) : nullptr, T,
                     H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_attnres_prenorm_f32(const int64_t* states, const int64_t* inv_rms, int n_states, int64_t queries,
                                       int nq, int64_t out, int64_t norm_weight, int64_t out_bf16, int T, int H,
                                       float eps, int64_t stream) {
  r4dx_inkling2_attnres_prenorm_fp8_f32(states, inv_rms, n_states, queries, nq, out, norm_weight, out_bf16, 0, 0, T, H,
                                        eps, stream);
}

void r4dx_inkling2_attnres_f32(const int64_t* states, int n_states, int64_t queries, int nq, int64_t out, int T,
                               int H, float eps, int64_t stream) {
  r4dx_inkling2_attnres_prenorm_f32(states, nullptr, n_states, queries, nq, out, 0, 0, T, H, eps, stream);
}

void r4dx_inkling2_row_inv_rms_f32(int64_t x, int64_t inv_out, int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_row_inv_rms_f32";
  if (T <= 0) return;
  if (x == 0 || inv_out == 0 || H < 1) Fail(fn, "null pointer or H < 1");
  hipLaunchKernelGGL(RowInvRmsKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x),
                     reinterpret_cast<float*>(inv_out), H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_static_hist_norm_f32(int64_t x, int x_bf16, int64_t weight, int64_t state, int64_t residual,
                                              int64_t out, int64_t hist, int64_t inv_out, int T, int C, float eps,
                                              int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_static_hist_norm_f32";
  if (T <= 0 || C <= 0) return;
  if (x == 0 || weight == 0 || state == 0 || out == 0) Fail(fn, "null pointer");
  if (x == out) Fail(fn, "out must not alias x");
  if (T == 1 && inv_out != 0) {
    hipLaunchKernelGGL(SconvStaticDecodeNormKernel, dim3(1), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
                       reinterpret_cast<const void*>(x), x_bf16, reinterpret_cast<const float*>(weight),
                       reinterpret_cast<float*>(state), reinterpret_cast<const float*>(residual),
                       reinterpret_cast<float*>(out), reinterpret_cast<float*>(hist),
                       reinterpret_cast<float*>(inv_out), C, eps);
    CheckLaunch(fn);
    return;
  }
  if (T >= 32) {
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(SconvStaticPrefillNormKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0, sr,
                       reinterpret_cast<const void*>(x), x_bf16, reinterpret_cast<const float*>(weight),
                       reinterpret_cast<const float*>(state), reinterpret_cast<const float*>(residual),
                       reinterpret_cast<float*>(out), reinterpret_cast<float*>(hist),
                       reinterpret_cast<float*>(inv_out), T, C, eps);
    CheckLaunch(fn);
    hipLaunchKernelGGL(SconvStateUpdateKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, sr, reinterpret_cast<const void*>(x), static_cast<int64_t>(C), x_bf16,
                       reinterpret_cast<float*>(state), T, C);
    CheckLaunch(fn);
    return;
  }
  r4dx_inkling2_sconv_static_hist_f32(x, x_bf16, weight, state, residual, out, hist, T, C, stream);
  if (inv_out != 0) r4dx_inkling2_row_inv_rms_f32(out, inv_out, T, C, eps, stream);
}

void r4dx_inkling2_sconv_static_hist_f32(int64_t x, int x_bf16, int64_t weight, int64_t state, int64_t residual,
                                         int64_t out, int64_t hist, int T, int C, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_static_f32";
  if (T <= 0 || C <= 0) return;
  if (x == 0 || weight == 0 || state == 0 || out == 0) Fail(fn, "null pointer");
  if (x == out) Fail(fn, "out must not alias x");
  if (T >= 32) {
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(SconvStaticPrefillNormKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0, sr,
                       reinterpret_cast<const void*>(x), x_bf16, reinterpret_cast<const float*>(weight),
                       reinterpret_cast<const float*>(state), reinterpret_cast<const float*>(residual),
                       reinterpret_cast<float*>(out), reinterpret_cast<float*>(hist), nullptr, T, C, 0.0f);
    CheckLaunch(fn);
    hipLaunchKernelGGL(SconvStateUpdateKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, sr, reinterpret_cast<const void*>(x), static_cast<int64_t>(C), x_bf16,
                       reinterpret_cast<float*>(state), T, C);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(SconvStaticKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x), x_bf16,
                     reinterpret_cast<const float*>(weight), reinterpret_cast<float*>(state),
                     reinterpret_cast<const float*>(residual), reinterpret_cast<float*>(out),
                     reinterpret_cast<float*>(hist), T, C);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_static_f32(int64_t x, int x_bf16, int64_t weight, int64_t state, int64_t residual,
                                    int64_t out, int T, int C, int64_t stream) {
  r4dx_inkling2_sconv_static_hist_f32(x, x_bf16, weight, state, residual, out, 0, T, C, stream);
}

void r4dx_inkling2_sconv_static_pair_hist_f32(int64_t x_k, int64_t x_v, int x_bf16, int64_t w_k, int64_t w_v,
                                              int64_t state_k, int64_t state_v, int64_t out_k, int64_t out_v,
                                              int64_t hist_k, int64_t hist_v, int T, int C, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_static_pair_hist_f32";
  if (T <= 0 || C <= 0) return;
  if (x_k == 0 || x_v == 0 || w_k == 0 || w_v == 0 || state_k == 0 || state_v == 0 || out_k == 0 || out_v == 0)
    Fail(fn, "null pointer");
  if (T >= 32) {
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(SconvStaticPairPrefillKernel, dim3(static_cast<unsigned>(T), 2u), dim3(kThreads), 0, sr,
                       reinterpret_cast<const void*>(x_k), static_cast<int64_t>(C),
                       reinterpret_cast<const void*>(x_v), static_cast<int64_t>(C), x_bf16,
                       reinterpret_cast<const float*>(w_k), reinterpret_cast<const float*>(w_v),
                       reinterpret_cast<const float*>(state_k), reinterpret_cast<const float*>(state_v),
                       reinterpret_cast<float*>(out_k), reinterpret_cast<float*>(out_v),
                       reinterpret_cast<float*>(hist_k), reinterpret_cast<float*>(hist_v), T, C);
    CheckLaunch(fn);
    hipLaunchKernelGGL(SconvPairStateUpdateKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads), 2u),
                       dim3(kThreads), 0, sr, reinterpret_cast<const void*>(x_k), static_cast<int64_t>(C),
                       reinterpret_cast<const void*>(x_v), static_cast<int64_t>(C), x_bf16,
                       reinterpret_cast<float*>(state_k), reinterpret_cast<float*>(state_v), T, C);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(SconvStaticPairKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads), 2u),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x_k),
                     reinterpret_cast<const void*>(x_v), x_bf16, reinterpret_cast<const float*>(w_k),
                     reinterpret_cast<const float*>(w_v), reinterpret_cast<float*>(state_k),
                     reinterpret_cast<float*>(state_v), reinterpret_cast<float*>(out_k),
                     reinterpret_cast<float*>(out_v), reinterpret_cast<float*>(hist_k),
                     reinterpret_cast<float*>(hist_v), T, C);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_kv_paged_bf16(int64_t x_k, int64_t x_v, int64_t w_k, int64_t w_v, int64_t state_k,
                                       int64_t state_v, int64_t hist_k, int64_t hist_v, float qk_clip, float eps,
                                       int64_t pos0, int64_t pos_dev, int64_t kv_out, int64_t block_table,
                                       int block_size, int64_t kv_block_stride, int64_t kv_head_stride, int T,
                                       int kv_heads, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_kv_paged_bf16";
  if (T <= 0 || kv_heads <= 0) return;
  if (x_k == 0 || x_v == 0 || w_k == 0 || w_v == 0 || state_k == 0 || state_v == 0 || kv_out == 0 || block_table == 0 ||
      block_size <= 0)
    Fail(fn, "null pointer or invalid block_size");
  hipLaunchKernelGGL(SconvKvPagedBf16Kernel, dim3(static_cast<unsigned>(kv_heads), 2u), dim3(32), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x_k),
                     reinterpret_cast<const uint16_t*>(x_v), reinterpret_cast<const float*>(w_k),
                     reinterpret_cast<const float*>(w_v), reinterpret_cast<float*>(state_k),
                     reinterpret_cast<float*>(state_v), reinterpret_cast<float*>(hist_k),
                     reinterpret_cast<float*>(hist_v), qk_clip, eps, pos0, reinterpret_cast<const int32_t*>(pos_dev),
                     reinterpret_cast<uint16_t*>(kv_out), reinterpret_cast<const int32_t*>(block_table), block_size,
                     kv_block_stride, kv_head_stride, T, kv_heads);
  CheckLaunch(fn);
}

void r4dx_inkling2_dense2_bf16(int64_t x0, int64_t x1, int64_t w0, int64_t w1, int64_t out0, int64_t out1, int M, int N,
                               int K, int64_t stream) {
  const char* fn = "r4dx_inkling2_dense2_bf16";
  if (M <= 0 || N <= 0) return;
  if (x0 == 0 || x1 == 0 || w0 == 0 || w1 == 0 || out0 == 0 || out1 == 0 || K < 1) Fail(fn, "invalid args");
  hipLaunchKernelGGL(Dense2Bf16DecodeKernel, dim3(static_cast<unsigned>(N), static_cast<unsigned>(M), 2u), dim3(32), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x0),
                     reinterpret_cast<const uint16_t*>(x1), reinterpret_cast<const uint16_t*>(w0),
                     reinterpret_cast<const uint16_t*>(w1), reinterpret_cast<float*>(out0),
                     reinterpret_cast<float*>(out1), N, K);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_dyn_kv_paged(int64_t x_k, int64_t x_v, int64_t dyn_k, int64_t dyn_v, int64_t sw_k,
                                      int64_t sw_v, int64_t state_k, int64_t state_v, int64_t hist_k, int64_t hist_v,
                                      float qk_clip, float eps, int64_t pos0, int64_t pos_dev, int64_t kv_out,
                                      int out_fp8, int64_t block_table, int block_size, int64_t kv_block_stride,
                                      int64_t kv_head_stride, int T, int kv_heads, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_dyn_kv_paged";
  if (T <= 0 || kv_heads <= 0) return;
  if (x_k == 0 || x_v == 0 || dyn_k == 0 || dyn_v == 0 || sw_k == 0 || sw_v == 0 || state_k == 0 || state_v == 0 ||
      kv_out == 0 || block_table == 0 || block_size <= 0)
    Fail(fn, "null pointer or invalid block_size");
  hipLaunchKernelGGL(SconvDynKvPagedKernel, dim3(static_cast<unsigned>(kv_heads), 2u), dim3(32), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x_k),
                     reinterpret_cast<const uint16_t*>(x_v), reinterpret_cast<const float*>(dyn_k),
                     reinterpret_cast<const float*>(dyn_v), reinterpret_cast<const float*>(sw_k),
                     reinterpret_cast<const float*>(sw_v), reinterpret_cast<float*>(state_k),
                     reinterpret_cast<float*>(state_v), reinterpret_cast<float*>(hist_k),
                     reinterpret_cast<float*>(hist_v), qk_clip, eps, pos0, reinterpret_cast<const int32_t*>(pos_dev),
                     reinterpret_cast<void*>(kv_out), out_fp8, reinterpret_cast<const int32_t*>(block_table),
                     block_size, kv_block_stride, kv_head_stride, T, kv_heads);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_fill_mask_bf16(int64_t resid, int64_t mask_embed, int B, int H, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_fill_mask_bf16";
  if (B <= 1 || H <= 0) return;
  if (resid == 0 || mask_embed == 0) Fail(fn, "null pointer");
  hipLaunchKernelGGL(DsparkFillMaskKernel,
                     dim3(static_cast<unsigned>((H + kThreads - 1) / kThreads), static_cast<unsigned>(B - 1)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<uint16_t*>(resid),
                     reinterpret_cast<const uint16_t*>(mask_embed), B, H);
  CheckLaunch(fn);
}

void r4dx_inkling2_head_clip_qr(int64_t q_in, int64_t q_in_stride, int64_t q_scale, float q_thresh, int64_t q_out,
                                int q_d, int64_t r_in, int64_t r_in_stride, int64_t r_scale, float r_thresh,
                                int64_t r_out, int r_d, int64_t pos0, int64_t pos_dev, float log_alpha, float log_floor,
                                int T, int heads, int64_t stream) {
  const char* fn = "r4dx_inkling2_head_clip_qr";
  if (T <= 0 || heads <= 0) return;
  if (q_in == 0 || q_out == 0 || r_in == 0 || r_out == 0 || q_d < 1 || q_d > 128 || r_d < 1 || r_d > 128)
    Fail(fn, "null pointer or d > 128");
  const int64_t waves = static_cast<int64_t>(T) * heads;
  const unsigned bx = static_cast<unsigned>((waves + kWaves - 1) / kWaves);
  hipLaunchKernelGGL(HeadClipQRKernel, dim3(bx, 2u), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const uint16_t*>(q_in), q_in_stride, reinterpret_cast<const float*>(q_scale),
                     q_thresh, reinterpret_cast<uint16_t*>(q_out), q_d, reinterpret_cast<const uint16_t*>(r_in),
                     r_in_stride, reinterpret_cast<const float*>(r_scale), r_thresh, reinterpret_cast<float*>(r_out), r_d,
                     pos0, reinterpret_cast<const int32_t*>(pos_dev), log_alpha, log_floor, T, heads);
  CheckLaunch(fn);
}

void r4dx_inkling2_msg_gate_prep3_bf16(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t out_cat, int T, int H,
                                       float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_prep3_bf16";
  if (T <= 0) return;
  if (x == 0 || m_all == 0 || out_cat == 0 || H < 1) Fail(fn, "null pointer or H < 1");
  hipLaunchKernelGGL(MsgPrep3Kernel, dim3(static_cast<unsigned>(T), 3u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x), x_gate_stride,
                     reinterpret_cast<const float*>(m_all), reinterpret_cast<uint16_t*>(out_cat), T, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_dense3_bf16(int64_t x_all, int64_t w0, int64_t w1, int64_t w2, int64_t out_all, int M, int N, int K,
                               int64_t stream) {
  const char* fn = "r4dx_inkling2_dense3_bf16";
  if (M <= 0 || N <= 0) return;
  if (x_all == 0 || w0 == 0 || w1 == 0 || w2 == 0 || out_all == 0) Fail(fn, "null pointer");
  if (M <= 4 && N >= 16) {
    Ptr3U16 w{{reinterpret_cast<const uint16_t*>(w0), reinterpret_cast<const uint16_t*>(w1),
               reinterpret_cast<const uint16_t*>(w2)}};
    hipLaunchKernelGGL(Dense3Bf16DecodeKernel, dim3(static_cast<unsigned>(N), static_cast<unsigned>(M), 3u), dim3(32),
                       0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x_all), w,
                       reinterpret_cast<float*>(out_all), M, N, K);
    CheckLaunch(fn);
    return;
  }
  if (M >= 16 && (N % 16) == 0 && (K % 32) == 0 && ((x_all | w0 | w1 | w2) & 15) == 0) {
    Ptr3U16 wp{{reinterpret_cast<const uint16_t*>(w0), reinterpret_cast<const uint16_t*>(w1),
                reinterpret_cast<const uint16_t*>(w2)}};
    const int64_t x_gate_stride = static_cast<int64_t>(M) * K;
    const int64_t out_gate_stride = static_cast<int64_t>(M) * N;
    const unsigned gy = static_cast<unsigned>((M + 63) / 64);
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    const auto launch = [&](auto bk_tag, auto bn_tag) {
      constexpr int kBk = decltype(bk_tag)::value;
      constexpr int kBnTiles = decltype(bn_tag)::value;
      hipLaunchKernelGGL((DenseBf16WmmaKernel<kBnTiles, kBk>), dim3(static_cast<unsigned>(N / (kBnTiles * 16)), gy, 3u),
                         dim3(128), 0, sr, reinterpret_cast<const uint16_t*>(x_all), x_gate_stride,
                         static_cast<int64_t>(K), wp, reinterpret_cast<void*>(out_all), out_gate_stride, 0,
                         static_cast<int64_t>(N), M, N, K);
    };
    const auto launch_bn = [&](auto bk_tag) {
      if ((N % 64) == 0) launch(bk_tag, std::integral_constant<int, 4>{});
      else if ((N % 32) == 0) launch(bk_tag, std::integral_constant<int, 2>{});
      else launch(bk_tag, std::integral_constant<int, 1>{});
    };
    if ((K % 64) == 0) launch_bn(std::integral_constant<int, 64>{});
    else launch_bn(std::integral_constant<int, 32>{});
    CheckLaunch(fn);
    return;
  }
  const int64_t x_step = static_cast<int64_t>(M) * K * sizeof(uint16_t);
  const int64_t o_step = static_cast<int64_t>(M) * N * sizeof(float);
  r4dx_inkling2_dense_bf16(x_all, K, w0, out_all, 0, N, M, N, K, stream);
  r4dx_inkling2_dense_bf16(x_all + x_step, K, w1, out_all + o_step, 0, N, M, N, K, stream);
  r4dx_inkling2_dense_bf16(x_all + 2 * x_step, K, w2, out_all + 2 * o_step, 0, N, M, N, K, stream);
}

void r4dx_inkling2_msg_gate_apply3_f32(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t g_all, int64_t forget0,
                                       int64_t forget1, int64_t forget2, int64_t gain0, int64_t gain1, int64_t gain2,
                                       int64_t out_all, int T, int H, int R, int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_apply3_f32";
  if (T <= 0) return;
  if (x == 0 || m_all == 0 || g_all == 0 || forget0 == 0 || forget1 == 0 || forget2 == 0 || gain0 == 0 || gain1 == 0 ||
      gain2 == 0 || out_all == 0)
    Fail(fn, "null pointer");
  if ((R & 3) == 0) {
    Ptr3F32 fg{{reinterpret_cast<const float*>(forget0), reinterpret_cast<const float*>(forget1),
                reinterpret_cast<const float*>(forget2)}};
    Ptr3F32 gn{{reinterpret_cast<const float*>(gain0), reinterpret_cast<const float*>(gain1),
                reinterpret_cast<const float*>(gain2)}};
    const unsigned bx = static_cast<unsigned>((H + 7) / 8);
    hipLaunchKernelGGL(MsgApply3Vec4Kernel, dim3(bx, static_cast<unsigned>(T), 3u), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x), x_gate_stride,
                       reinterpret_cast<const float*>(m_all), reinterpret_cast<const float*>(g_all), fg, gn,
                       reinterpret_cast<float*>(out_all), T, H, R);
    CheckLaunch(fn);
    return;
  }
  const int64_t f_step = static_cast<int64_t>(T) * H * sizeof(float);
  const int64_t g_step = static_cast<int64_t>(T) * R * sizeof(float);
  const int64_t x_step = x_gate_stride * static_cast<int64_t>(sizeof(float));
  r4dx_inkling2_msg_gate_apply_f32(x, m_all, g_all, 0, forget0, gain0, out_all, T, H, R, stream);
  r4dx_inkling2_msg_gate_apply_f32(x + x_step, m_all + f_step, g_all + g_step, 0, forget1, gain1, out_all + f_step, T,
                                   H, R, stream);
  r4dx_inkling2_msg_gate_apply_f32(x + 2 * x_step, m_all + 2 * f_step, g_all + 2 * g_step, 0, forget2, gain2,
                                   out_all + 2 * f_step, T, H, R, stream);
}

void r4dx_inkling2_rmsnorm3_f32in_bf16(int64_t x_all, int64_t w0, int64_t w1, int64_t w2, int64_t out0, int64_t out1,
                                       int64_t out2, int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_rmsnorm3_f32in_bf16";
  if (T <= 0) return;
  if (x_all == 0 || w0 == 0 || w1 == 0 || w2 == 0 || out0 == 0 || out1 == 0 || out2 == 0) Fail(fn, "null pointer");
  Ptr3U16 nw{{reinterpret_cast<const uint16_t*>(w0), reinterpret_cast<const uint16_t*>(w1),
              reinterpret_cast<const uint16_t*>(w2)}};
  OutPtr3U16 out{{reinterpret_cast<uint16_t*>(out0), reinterpret_cast<uint16_t*>(out1),
                  reinterpret_cast<uint16_t*>(out2)}};
  hipLaunchKernelGGL(RmsNorm3F32InBf16Kernel, dim3(static_cast<unsigned>(T), 3u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x_all), nw, out, T, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_moe_sort(int64_t ids, int T, int top_k, int n_experts, int64_t expert_counts,
                            int64_t expert_offsets, int64_t sorted_pairs, int64_t pos_of_pair, int64_t stream) {
  const char* fn = "r4dx_inkling2_moe_sort";
  if (T <= 0 || top_k <= 0) return;
  const int64_t P = static_cast<int64_t>(T) * top_k;
  if (n_experts < 1 || n_experts > kInkSortMaxExperts) Fail(fn, "n_experts must be 1..256");
  if (P > kInkSortMaxPairs) Fail(fn, "T * top_k must be <= 65536");
  if (P >= kInkSort1BlkMaxPairs) {
    int32_t* ws = GetMoeSortWorkspace(fn);
    int32_t* ws_cnt = ws;
    int32_t* ws_off = ws + kInkSortBlocks * kInkSortMaxExperts;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(Inkling2MoeSortHistKernel, dim3(kInkSortBlocks), dim3(kInkSortMaxExperts), 0, st,
                       reinterpret_cast<const int32_t*>(ids), static_cast<int>(P), n_experts,
                       reinterpret_cast<int32_t*>(pos_of_pair), ws_cnt);
    CheckLaunch(fn);
    hipLaunchKernelGGL(Inkling2MoeSortScanKernel, dim3(1), dim3(kInkSortMaxExperts), 0, st, n_experts, ws_cnt, ws_off,
                       reinterpret_cast<int32_t*>(expert_counts), reinterpret_cast<int32_t*>(expert_offsets));
    CheckLaunch(fn);
    hipLaunchKernelGGL(Inkling2MoeSortScatterKernel, dim3(kInkSortBlocks), dim3(kInkSortMaxExperts), 0, st,
                       reinterpret_cast<const int32_t*>(ids), static_cast<int>(P), n_experts, ws_cnt, ws_off,
                       reinterpret_cast<int32_t*>(sorted_pairs), reinterpret_cast<int32_t*>(pos_of_pair));
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(Inkling2MoeSortKernel, dim3(1), dim3(kInkSortMaxExperts), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const int32_t*>(ids), static_cast<int>(P),
                     n_experts, reinterpret_cast<int32_t*>(expert_counts), reinterpret_cast<int32_t*>(expert_offsets),
                     reinterpret_cast<int32_t*>(sorted_pairs), reinterpret_cast<int32_t*>(pos_of_pair));
  CheckLaunch(fn);
}

void r4dx_inkling2_moe_gather_bf16(int64_t x, int64_t sorted_pairs, int64_t out, int n_pairs, int top_k, int hidden,
                                   int64_t x_row_stride, int64_t valid_pairs, int64_t stream) {
  const char* fn = "r4dx_inkling2_moe_gather_bf16";
  if (n_pairs <= 0 || hidden <= 0) return;
  if (top_k <= 0) Fail(fn, "top_k must be >= 1");
  hipLaunchKernelGGL(Inkling2MoeGatherKernel, dim3(static_cast<unsigned>(n_pairs)), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x),
                     reinterpret_cast<const int32_t*>(sorted_pairs), reinterpret_cast<uint16_t*>(out), n_pairs, top_k,
                     hidden, x_row_stride, reinterpret_cast<const int32_t*>(valid_pairs));
  CheckLaunch(fn);
}

void r4dx_inkling2_moe_gather_fp8(int64_t x_fp8, int64_t x_scale, int64_t sorted_pairs, int64_t out_fp8,
                                  int64_t out_scale, int n_pairs, int top_k, int hidden, int64_t x_row_stride,
                                  int64_t valid_pairs, int64_t stream) {
  const char* fn = "r4dx_inkling2_moe_gather_fp8";
  if (n_pairs <= 0 || hidden <= 0) return;
  if (top_k <= 0 || x_row_stride < hidden || !x_fp8 || !x_scale || !sorted_pairs || !out_fp8 || !out_scale)
    Fail(fn, "invalid arguments");
  hipLaunchKernelGGL(Inkling2MoeGatherFp8Kernel, dim3(static_cast<unsigned>(n_pairs)), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint8_t*>(x_fp8),
                     reinterpret_cast<const float*>(x_scale), reinterpret_cast<const int32_t*>(sorted_pairs),
                     reinterpret_cast<uint8_t*>(out_fp8), reinterpret_cast<float*>(out_scale), n_pairs, top_k, hidden,
                     x_row_stride, reinterpret_cast<const int32_t*>(valid_pairs));
  CheckLaunch(fn);
}

void r4dx_inkling2_moe_combine_bf16(int64_t y, int64_t pos_of_pair, int64_t w, int64_t out, int T, int top_k,
                                    int hidden, int64_t stream) {
  const char* fn = "r4dx_inkling2_moe_combine_bf16";
  if (T <= 0 || hidden <= 0) return;
  if (top_k <= 0) Fail(fn, "top_k must be >= 1");
  const unsigned gy = ((hidden & 3) == 0) ? static_cast<unsigned>(((hidden >> 2) + 255) / 256)
                                          : static_cast<unsigned>((hidden + 255) / 256);
  hipLaunchKernelGGL(Inkling2MoeCombineKernel, dim3(static_cast<unsigned>(T), gy), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(y),
                     reinterpret_cast<const int32_t*>(pos_of_pair), reinterpret_cast<const float*>(w),
                     reinterpret_cast<uint16_t*>(out), top_k, hidden);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_dynamic_hist_f32(int64_t x, int x_bf16, int64_t dyn, int dyn_bf16, int64_t static_w,
                                          int64_t state, int64_t out, int64_t hist, int T, int C, int heads,
                                          int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_dynamic_f32";
  if (T <= 0 || C <= 0) return;
  if (x == 0 || dyn == 0 || static_w == 0 || state == 0 || out == 0) Fail(fn, "null pointer");
  if (heads < 1 || C % heads != 0) Fail(fn, "C must be a multiple of heads");
  if (x == out) Fail(fn, "out must not alias x");
  if (T >= 32) {
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(SconvDynamicPrefillKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0, sr,
                       reinterpret_cast<const void*>(x), static_cast<int64_t>(C), x_bf16,
                       reinterpret_cast<const void*>(dyn), dyn_bf16, reinterpret_cast<const float*>(static_w),
                       reinterpret_cast<const float*>(state), reinterpret_cast<float*>(out),
                       reinterpret_cast<float*>(hist), T, C, heads);
    CheckLaunch(fn);
    hipLaunchKernelGGL(SconvStateUpdateKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, sr, reinterpret_cast<const void*>(x), static_cast<int64_t>(C), x_bf16,
                       reinterpret_cast<float*>(state), T, C);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(SconvDynamicKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x), x_bf16,
                     reinterpret_cast<const void*>(dyn), dyn_bf16, reinterpret_cast<const float*>(static_w),
                     reinterpret_cast<float*>(state), reinterpret_cast<float*>(out), reinterpret_cast<float*>(hist), T,
                     C, heads);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_dynamic_f32(int64_t x, int x_bf16, int64_t dyn, int dyn_bf16, int64_t static_w,
                                     int64_t state, int64_t out, int T, int C, int heads, int64_t stream) {
  r4dx_inkling2_sconv_dynamic_hist_f32(x, x_bf16, dyn, dyn_bf16, static_w, state, out, 0, T, C, heads, stream);
}

void r4dx_inkling2_head_clip(int64_t x, int x_bf16, int64_t x_row_stride, int64_t scale, float threshold,
                             int64_t pos0, float log_alpha, float log_floor, const R4dxInkling2HeadOut* out, int T,
                             int heads, int d, int64_t stream) {
  const char* fn = "r4dx_inkling2_head_clip";
  if (out == nullptr) Fail(fn, "null output descriptor");
  if (log_alpha != 0.0f && !(log_floor > 0.0f)) Fail(fn, "log_floor must be > 0");
  HeadArgs a{};
  a.x = reinterpret_cast<const void*>(x);
  a.x_bf16 = x_bf16;
  a.x_row_stride = x_row_stride;
  a.scale = reinterpret_cast<const float*>(scale);
  a.threshold = threshold;
  a.log_alpha = log_alpha;
  a.log_floor = log_floor;
  a.pos0 = pos0;
  a.mode = 0;
  a.o = *out;
  a.T = T;
  a.heads = heads;
  a.d = d;
  RunHead(fn, a, stream);
}

void r4dx_inkling2_head_rms(int64_t x, int x_bf16, int64_t x_row_stride, float eps, int64_t pos0,
                            const R4dxInkling2HeadOut* out, int T, int heads, int d, int64_t stream) {
  const char* fn = "r4dx_inkling2_head_rms";
  if (out == nullptr) Fail(fn, "null output descriptor");
  HeadArgs a{};
  a.x = reinterpret_cast<const void*>(x);
  a.x_bf16 = x_bf16;
  a.x_row_stride = x_row_stride;
  a.eps = eps;
  a.pos0 = pos0;
  a.mode = 1;
  a.o = *out;
  a.T = T;
  a.heads = heads;
  a.d = d;
  RunHead(fn, a, stream);
}

void r4dx_inkling2_rel_logits_f32(int64_t r, int64_t proj, int64_t rel, int rows, int d_rel, int extent,
                                  int64_t stream) {
  const char* fn = "r4dx_inkling2_rel_logits_f32";
  if (rows <= 0) return;
  if (r == 0 || proj == 0 || rel == 0) Fail(fn, "null pointer");
  if (d_rel < 1 || d_rel > 64 || extent < 1) Fail(fn, "d_rel must be 1..64 and extent >= 1");
  hipLaunchKernelGGL(RelLogitsKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(r),
                     reinterpret_cast<const float*>(proj), reinterpret_cast<float*>(rel), d_rel, extent);
  CheckLaunch(fn);
}

void r4dx_inkling2_sigmoid_gate_mul_bf16(int64_t o, int64_t g, int64_t out, int64_t n, int64_t stream) {
  const char* fn = "r4dx_inkling2_sigmoid_gate_mul_bf16";
  if (n <= 0) return;
  if (o == 0 || g == 0 || out == 0) Fail(fn, "null pointer");
  hipLaunchKernelGGL(SigmoidGateMulKernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads),
                     0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(o),
                     reinterpret_cast<const uint16_t*>(g), reinterpret_cast<uint16_t*>(out), n);
  CheckLaunch(fn);
}

void r4dx_inkling2_msg_gate_prep_bf16(int64_t x, int64_t m, int64_t out, int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_prep_bf16";
  if (T <= 0) return;
  if (x == 0 || m == 0 || out == 0 || H < 1) Fail(fn, "null pointer or H < 1");
  hipLaunchKernelGGL(MsgPrepKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x),
                     reinterpret_cast<const float*>(m), reinterpret_cast<uint16_t*>(out), H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_msg_gate_apply_f32(int64_t x, int64_t m, int64_t g, int g_bf16, int64_t forget, int64_t gain,
                                      int64_t out, int T, int H, int R, int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_apply_f32";
  if (T <= 0) return;
  if (x == 0 || m == 0 || g == 0 || forget == 0 || gain == 0 || out == 0) Fail(fn, "null pointer");
  if (H < 1 || R < 1 || R > kMaxRank) Fail(fn, "H >= 1 and R in 1..256");
  if ((R & 3) == 0 && (forget & 15) == 0 && (gain & 15) == 0) {
    const unsigned bx = static_cast<unsigned>((H + 7) / 8);
    if (T >= 4) {
      hipLaunchKernelGGL(MsgApplyTiled4Kernel, dim3(bx, static_cast<unsigned>((T + 3) / 4)), dim3(128), 0,
                         reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x),
                         reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16,
                         reinterpret_cast<const float*>(forget), reinterpret_cast<const float*>(gain),
                         reinterpret_cast<float*>(out), T, H, R);
    } else {
      hipLaunchKernelGGL(MsgApplyVec4Kernel, dim3(bx, static_cast<unsigned>(T)), dim3(128), 0,
                         reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x),
                         reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16,
                         reinterpret_cast<const float*>(forget), reinterpret_cast<const float*>(gain),
                         reinterpret_cast<float*>(out), H, R);
    }
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(MsgApplyKernel, dim3(static_cast<unsigned>((H + kMsgTile - 1) / kMsgTile), static_cast<unsigned>(T)),
                     dim3(kMsgWaves * 32), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x),
                     reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16,
                     reinterpret_cast<const float*>(forget), reinterpret_cast<const float*>(gain),
                     reinterpret_cast<float*>(out), H, R);
  CheckLaunch(fn);
}

void r4dx_inkling2_router_f32(int64_t x, int64_t gate_w, int64_t bias, int64_t ids, int64_t w, int T, int H, int E,
                              int top_k, float route_scale, int64_t x_row_stride, int64_t logits_out, int64_t stream) {
  const char* fn = "r4dx_inkling2_router_f32";
  if (T <= 0) return;
  if (x == 0 || gate_w == 0 || ids == 0 || w == 0) Fail(fn, "null pointer");
  if (E < 1 || E > kMaxExperts) Fail(fn, "E must be 1..256");
  if (top_k < 1 || top_k > kMaxTopK || top_k > E) Fail(fn, "top_k must be 1..min(16, E)");
  if (H < 1 || H > 8192 || x_row_stride < H) Fail(fn, "H must be 1..8192 and x_row_stride >= H");
  if (logits_out != 0 && E >= 16) {
    const unsigned blocks_e = static_cast<unsigned>((E + kRouterWavesPerBlock - 1) / kRouterWavesPerBlock);
    if (T >= 8 && (H & 7) == 0 && (x_row_stride & 7) == 0 && (x & 15) == 0 && (gate_w & 15) == 0) {
      hipLaunchKernelGGL(RouterDotsTiled8Kernel, dim3(blocks_e, static_cast<unsigned>((T + 7) / 8)),
                         dim3(kRouterWavesPerBlock * 32), 0, reinterpret_cast<hipStream_t>(stream),
                         reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(gate_w),
                         reinterpret_cast<float*>(logits_out), T, H, E, x_row_stride);
    } else {
      hipLaunchKernelGGL(RouterDotsKernel, dim3(blocks_e, static_cast<unsigned>(T)), dim3(kRouterWavesPerBlock * 32), 0,
                         reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x),
                         reinterpret_cast<const uint16_t*>(gate_w), reinterpret_cast<float*>(logits_out), H, E,
                         x_row_stride);
    }
    CheckLaunch(fn);
    hipLaunchKernelGGL(RouterTopkKernel, dim3(static_cast<unsigned>(T)), dim3(32), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(logits_out),
                       reinterpret_cast<const float*>(bias), reinterpret_cast<int32_t*>(ids),
                       reinterpret_cast<float*>(w), E, top_k, route_scale);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(RouterKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x),
                     reinterpret_cast<const uint16_t*>(gate_w), reinterpret_cast<const float*>(bias),
                     reinterpret_cast<int32_t*>(ids), reinterpret_cast<float*>(w), H, E, top_k, route_scale,
                     x_row_stride, reinterpret_cast<float*>(logits_out));
  CheckLaunch(fn);
}

void r4dx_inkling2_swiglu_softcap_bf16(int64_t gate_up, int64_t out, int64_t rows, int64_t intermediate,
                                       int64_t in_row_stride, int64_t stream) {
  const char* fn = "r4dx_inkling2_swiglu_softcap_bf16";
  if (rows <= 0 || intermediate <= 0) return;
  if (gate_up == 0 || out == 0) Fail(fn, "null pointer");
  if (in_row_stride < 2 * intermediate) Fail(fn, "in_row_stride < 2 * intermediate");
  if (rows > 65535) Fail(fn, "rows > 65535");
  hipLaunchKernelGGL(SwigluSoftcapKernel,
                     dim3(static_cast<unsigned>((intermediate + kThreads - 1) / kThreads), static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(gate_up),
                     reinterpret_cast<uint16_t*>(out), intermediate, in_row_stride);
  CheckLaunch(fn);
}

void r4dx_inkling2_swiglu_softcap_fp8(int64_t gate_up, int64_t out_fp8, int64_t out_scale, int64_t rows,
                                      int64_t intermediate, int64_t in_row_stride, int64_t stream) {
  const char* fn = "r4dx_inkling2_swiglu_softcap_fp8";
  if (rows <= 0 || intermediate <= 0) return;
  if (gate_up == 0 || out_fp8 == 0 || out_scale == 0) Fail(fn, "null pointer");
  if (in_row_stride < 2 * intermediate) Fail(fn, "in_row_stride < 2 * intermediate");
  if ((intermediate & 3) == 0 && (in_row_stride & 3) == 0 && (gate_up & 7) == 0 && (out_fp8 & 3) == 0) {
    if (intermediate <= 576) {
      hipLaunchKernelGGL(SwigluSoftcapFp8WaveKernel, dim3(static_cast<unsigned>((rows + 3) / 4)), dim3(128), 0,
                         reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(gate_up),
                         reinterpret_cast<uint8_t*>(out_fp8), reinterpret_cast<float*>(out_scale), rows, intermediate,
                         in_row_stride);
      CheckLaunch(fn);
      return;
    }
    if (intermediate <= 2048) {
      hipLaunchKernelGGL(SwigluSoftcapFp8Blk128Kernel, dim3(static_cast<unsigned>(rows)), dim3(128), 0,
                         reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(gate_up),
                         reinterpret_cast<uint8_t*>(out_fp8), reinterpret_cast<float*>(out_scale), intermediate,
                         in_row_stride);
      CheckLaunch(fn);
      return;
    }
  }
  hipLaunchKernelGGL(SwigluSoftcapFp8Kernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(gate_up),
                     reinterpret_cast<uint8_t*>(out_fp8), reinterpret_cast<float*>(out_scale), intermediate,
                     in_row_stride);
  CheckLaunch(fn);
}

void r4dx_inkling2_logit_softcap_f32(int64_t x, int x_bf16, int64_t x_row_stride, int64_t out, int64_t out_row_stride,
                                     int rows, int n, float cap, int64_t stream) {
  const char* fn = "r4dx_inkling2_logit_softcap_f32";
  if (rows <= 0 || n <= 0) return;
  if (x == 0 || out == 0) Fail(fn, "null pointer");
  if (x_row_stride < n || out_row_stride < n || !(cap > 0.0f)) Fail(fn, "row strides >= n and cap > 0");
  if (rows > 65535) Fail(fn, "rows > 65535");
  hipLaunchKernelGGL(LogitSoftcapKernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads), static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x), x_bf16,
                     x_row_stride, reinterpret_cast<float*>(out), out_row_stride, n, cap);
  CheckLaunch(fn);
}

void r4dx_inkling2_dense_bf16(int64_t x, int64_t x_row_stride, int64_t w, int64_t out, int out_bf16,
                              int64_t out_row_stride, int M, int N, int K, int64_t stream) {
  const char* fn = "r4dx_inkling2_dense_bf16";
  if (M <= 0 || N <= 0) return;
  if (x == 0 || w == 0 || out == 0) Fail(fn, "null pointer");
  if (K < 1 || x_row_stride < K || out_row_stride < N) Fail(fn, "K >= 1, x_row_stride >= K, out_row_stride >= N");
  if (M > 65535) Fail(fn, "M > 65535");
  if (M <= 4 && N >= 16) {
    hipLaunchKernelGGL(DenseBf16DecodeKernel, dim3(static_cast<unsigned>(N), static_cast<unsigned>(M)), dim3(32), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x), x_row_stride,
                       reinterpret_cast<const uint16_t*>(w), reinterpret_cast<void*>(out), out_bf16, out_row_stride, N, K);
    CheckLaunch(fn);
    return;
  }
  if (M >= 16 && (N % 16) == 0 && (K % 32) == 0 && (x_row_stride % 8) == 0 && ((x | w) & 15) == 0) {
    Ptr3U16 wp{{reinterpret_cast<const uint16_t*>(w), nullptr, nullptr}};
    const unsigned gy = static_cast<unsigned>((M + 63) / 64);
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    const auto launch = [&](auto bk_tag, auto bn_tag) {
      constexpr int kBk = decltype(bk_tag)::value;
      constexpr int kBnTiles = decltype(bn_tag)::value;
      hipLaunchKernelGGL((DenseBf16WmmaKernel<kBnTiles, kBk>), dim3(static_cast<unsigned>(N / (kBnTiles * 16)), gy, 1u),
                         dim3(128), 0, sr, reinterpret_cast<const uint16_t*>(x), 0, x_row_stride, wp,
                         reinterpret_cast<void*>(out), 0, out_bf16, out_row_stride, M, N, K);
    };
    const auto launch_bn = [&](auto bk_tag) {
      if ((N % 64) == 0) launch(bk_tag, std::integral_constant<int, 4>{});
      else if ((N % 32) == 0) launch(bk_tag, std::integral_constant<int, 2>{});
      else launch(bk_tag, std::integral_constant<int, 1>{});
    };
    if ((K % 64) == 0) launch_bn(std::integral_constant<int, 64>{});
    else launch_bn(std::integral_constant<int, 32>{});
    CheckLaunch(fn);
    return;
  }
  if (M > 4 && (K & 7) == 0 && (x_row_stride & 7) == 0 && (x & 15) == 0 && (w & 15) == 0) {
    hipLaunchKernelGGL(DenseBf16Tiled4Kernel,
                       dim3(static_cast<unsigned>((N + 3) / 4), static_cast<unsigned>((M + 3) / 4)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x), x_row_stride,
                       reinterpret_cast<const uint16_t*>(w), reinterpret_cast<void*>(out), out_bf16, out_row_stride, M,
                       N, K);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(DenseBf16Kernel, dim3(static_cast<unsigned>((N + kWaves - 1) / kWaves), static_cast<unsigned>(M)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x),
                     x_row_stride, reinterpret_cast<const uint16_t*>(w), reinterpret_cast<void*>(out), out_bf16,
                     out_row_stride, N, K);
  CheckLaunch(fn);
}

int r4dx_inkling2_attn_ref_bf16kv(const R4dxInkling2AttnRefArgs* a, int64_t stream) {
  if (a == nullptr) return -1;
  if (a->q_len <= 0 || a->q_heads <= 0 || a->kv_heads <= 0 || a->block_size <= 0 || a->ctx <= 0 ||
      a->q_len > a->ctx || a->window < 0) {
    return -1;
  }
  if (a->head_dim < 8 || a->head_dim > kAttnMaxHeadDim || (a->head_dim % 8) != 0) return -2;
  if (a->q_heads % a->kv_heads != 0) return -3;
  if (a->q == 0 || a->kv == 0 || a->block_table == 0 || a->out == 0) return -4;
  if (a->rel != 0 && a->rel_extent <= 0) return -5;
  hipLaunchKernelGGL(Inkling2AttnRefKernel, dim3(static_cast<unsigned>(a->q_heads), static_cast<unsigned>(a->q_len)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), *a);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) return -100 - static_cast<int>(e);
  r4dx_kernel_launch_counter_add(1);
  return 0;
}

int r4dx_inkling2_attn_fused_bf16kv(const R4dxInkling2AttnFusedArgs* a, int64_t stream) {
  if (a == nullptr) return -1;
  if (a->q == 0 || a->kv == 0 || a->block_table == 0 || a->out == 0) return -2;
  if (a->q_len <= 0 || a->q_heads <= 0 || a->kv_heads <= 0 || a->head_dim != kFusedHd || a->block_size <= 0) return -3;
  if (a->q_heads % a->kv_heads != 0) return -4;
  const int gqa = a->q_heads / a->kv_heads;
  if (gqa < 1 || gqa > kFusedMaxGqa) return -4;
  if (a->pos_dev != 0) {
    if (a->q_len == 1 && (a->max_splits < 1 || (a->max_splits > 1 && a->workspace == 0))) return -7;
  } else {
    if (a->ctx < a->q_len) return -5;
  }
  if (a->window < 0) return -5;
  if (a->r != 0 && (a->rel_proj == 0 || a->d_rel <= 0 || a->d_rel > kFusedMaxDrel || a->rel_extent <= 0)) return -6;
  if (a->kv_fp8_scratch != 0 &&
      ((a->kv_fp8 == 0 && a->kv_fp8_scale == 0) || a->pos_dev != 0 || a->kv_fp8_k0 < 0 ||
       a->kv_fp8_k0 > r4d_win_klow(a->ctx - a->q_len, a->window))) {
    return -8;
  }
  hipStream_t st = reinterpret_cast<hipStream_t>(stream);
  if (a->q_len == 1 || (a->q_len <= 16 && a->workspace != 0)) {
    int n_splits = 1;
    if (a->pos_dev != 0) {
      if (a->max_splits > 1) {
        n_splits = a->max_splits;
        if (a->window > 0) {
          const int win_splits = (a->window + kDecTile - 1) / kDecTile;
          if (win_splits < n_splits) n_splits = win_splits;
        }
        if (n_splits < 2) n_splits = 2;
      }
    } else {
      const int qpos = a->ctx - 1;
      const int klow = r4d_win_klow(qpos, a->window);
      const int klen = qpos - klow + 1;
      if (klen > kDecTile && a->workspace != 0 && a->max_splits > 1) {
        n_splits = (klen + kDecTile - 1) / kDecTile;
        if (n_splits > a->max_splits) n_splits = a->max_splits;
      }
    }
    const dim3 grid(static_cast<unsigned>(a->kv_heads), static_cast<unsigned>(n_splits),
                    static_cast<unsigned>(a->q_len));
    const dim3 block(kFusedWaves * 32);
#define INK2_DEC_CASE(G) \
  case G: hipLaunchKernelGGL((Inkling2AttnDecodeSplitKernel<G>), grid, block, 0, st, *a, n_splits); break
    switch (gqa) {
      INK2_DEC_CASE(1);
      INK2_DEC_CASE(2);
      INK2_DEC_CASE(3);
      INK2_DEC_CASE(4);
      INK2_DEC_CASE(6);
      INK2_DEC_CASE(8);
      default: return -4;
    }
#undef INK2_DEC_CASE
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return -100 - static_cast<int>(e);
    r4dx_kernel_launch_counter_add(1);
    if (n_splits > 1) {
      hipLaunchKernelGGL(Inkling2AttnDecodeCombineKernel,
                         dim3(static_cast<unsigned>(a->q_heads), static_cast<unsigned>(a->q_len)), dim3(32), 0, st,
                         reinterpret_cast<const float*>(a->workspace), reinterpret_cast<const float*>(a->sink),
                         reinterpret_cast<const uint16_t*>(a->gate), a->gate_row_stride,
                         reinterpret_cast<uint16_t*>(a->out), a->q_heads, a->q_len, a->ctx,
                         reinterpret_cast<const int32_t*>(a->pos_dev), a->window, n_splits);
      e = hipGetLastError();
      if (e != hipSuccess) return -100 - static_cast<int>(e);
      r4dx_kernel_launch_counter_add(1);
    }
    return 0;
  }
  if (a->gate != 0) return -9;
  if (a->fp8_wmma != 0 && a->q_len >= 128 && (a->r == 0 || a->d_rel <= 16)) {
    const dim3 wgrid(static_cast<unsigned>(a->q_heads), static_cast<unsigned>((a->q_len + 127) / 128));
    const uint8_t* kv8_ptr = reinterpret_cast<const uint8_t*>(a->kv);
    const int* bt = reinterpret_cast<const int*>(a->block_table);
    const uint8_t* kv8_s = reinterpret_cast<const uint8_t*>(a->kv_fp8_scratch);
    const float2* kv_sc_s = reinterpret_cast<const float2*>(a->kv_fp8_scale);
    if (a->kv_fp8 != 0 && a->kv_fp8_scale == 0) {
      hipLaunchKernelGGL((Inkling2AttnPrefillFp8WmmaKernel<8, true>), wgrid, dim3(256), 0, st, *a, kv8_ptr, bt,
                         kv8_s, kv_sc_s);
    } else {
      hipLaunchKernelGGL((Inkling2AttnPrefillFp8WmmaKernel<8, false>), wgrid, dim3(256), 0, st, *a, kv8_ptr, bt,
                         kv8_s, kv_sc_s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) return -100 - static_cast<int>(e);
    r4dx_kernel_launch_counter_add(1);
    return 0;
  }
  if (a->fp8_wmma != 0 && a->q_len >= 16 && (a->r == 0 || a->d_rel <= 16)) {
    const dim3 wgrid(static_cast<unsigned>(a->q_heads), static_cast<unsigned>((a->q_len + 63) / 64));
    const uint8_t* kv8_ptr = reinterpret_cast<const uint8_t*>(a->kv);
    const int* bt = reinterpret_cast<const int*>(a->block_table);
    const uint8_t* kv8_s = reinterpret_cast<const uint8_t*>(a->kv_fp8_scratch);
    const float2* kv_sc_s = reinterpret_cast<const float2*>(a->kv_fp8_scale);
    if (a->kv_fp8 != 0 && a->kv_fp8_scale == 0) {
      hipLaunchKernelGGL((Inkling2AttnPrefillFp8WmmaKernel<4, true>), wgrid, dim3(128), 0, st, *a, kv8_ptr, bt,
                         kv8_s, kv_sc_s);
    } else {
      hipLaunchKernelGGL((Inkling2AttnPrefillFp8WmmaKernel<4, false>), wgrid, dim3(128), 0, st, *a, kv8_ptr, bt,
                         kv8_s, kv_sc_s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) return -100 - static_cast<int>(e);
    r4dx_kernel_launch_counter_add(1);
    return 0;
  }
  if (a->q_len >= 128 && (a->r == 0 || a->d_rel <= 16)) {
    const dim3 wgrid(static_cast<unsigned>(a->q_heads), static_cast<unsigned>((a->q_len + 127) / 128));
    hipLaunchKernelGGL(Inkling2AttnPrefillWmmaKernel<8>, wgrid, dim3(256), 0, st, *a);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) return -100 - static_cast<int>(e);
    r4dx_kernel_launch_counter_add(1);
    return 0;
  }
  if (a->q_len >= 16 && (a->r == 0 || a->d_rel <= 16)) {
    const dim3 wgrid(static_cast<unsigned>(a->q_heads), static_cast<unsigned>((a->q_len + 63) / 64));
    hipLaunchKernelGGL(Inkling2AttnPrefillWmmaKernel<4>, wgrid, dim3(128), 0, st, *a);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) return -100 - static_cast<int>(e);
    r4dx_kernel_launch_counter_add(1);
    return 0;
  }
  const dim3 grid(static_cast<unsigned>(a->kv_heads), static_cast<unsigned>((a->q_len + kFusedWaves - 1) / kFusedWaves));
  const dim3 block(kFusedWaves * 32);
#define INK2_PF_CASE(G) \
  case G: hipLaunchKernelGGL((Inkling2AttnPrefillKernel<G>), grid, block, 0, st, *a); break
  switch (gqa) {
    INK2_PF_CASE(1);
    INK2_PF_CASE(2);
    INK2_PF_CASE(3);
    INK2_PF_CASE(4);
    INK2_PF_CASE(6);
    INK2_PF_CASE(8);
    default: return -4;
  }
#undef INK2_PF_CASE
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) return -100 - static_cast<int>(e);
  r4dx_kernel_launch_counter_add(1);
  return 0;
}

}  // extern "C"

namespace {

// ---- DSpark / MTP drafter kernels ----------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void DsparkMixRmsNormKernel(
    const uint16_t* __restrict__ t0, const uint16_t* __restrict__ t1, const uint16_t* __restrict__ t2,
    const uint16_t* __restrict__ t3, float a0, float a1, float a2, float a3, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int H, float eps) {
  __shared__ float red[kWaves];
  const int64_t t = blockIdx.x;
  const int64_t off = t * H;
  float ss = 0.0f;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float m = a0 * r4dx::core::Bf16ToFloat(t0[off + h]) + a1 * r4dx::core::Bf16ToFloat(t1[off + h]) +
                    a2 * r4dx::core::Bf16ToFloat(t2[off + h]) + a3 * r4dx::core::Bf16ToFloat(t3[off + h]);
    ss += m * m;
  }
  ss = BlockSum(ss, red);
  const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
  uint16_t* dst = out + off;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float m = a0 * r4dx::core::Bf16ToFloat(t0[off + h]) + a1 * r4dx::core::Bf16ToFloat(t1[off + h]) +
                    a2 * r4dx::core::Bf16ToFloat(t2[off + h]) + a3 * r4dx::core::Bf16ToFloat(t3[off + h]);
    dst[h] = r4dx::core::FloatToBf16(m * inv * r4dx::core::Bf16ToFloat(w[h]));
  }
}

__global__ __launch_bounds__(64) void DsparkHeadNormRopeKernel(
    uint16_t* __restrict__ x, int64_t row_stride, const uint16_t* __restrict__ w, int heads, int head_dim,
    int64_t pos0, const int64_t* __restrict__ pos_dev, float rope_theta, float eps) {
  const int t = static_cast<int>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x;  // 0..head_dim/2 - 1 (64 threads for head_dim=128)
  const int half = head_dim >> 1;
  if (lane >= half) return;
  const int64_t p0 = (pos_dev != nullptr) ? *pos_dev : pos0;
  uint16_t* row = x + static_cast<int64_t>(t) * row_stride + static_cast<int64_t>(h) * head_dim;
  float x1 = r4dx::core::Bf16ToFloat(row[lane]);
  float x2 = r4dx::core::Bf16ToFloat(row[half + lane]);
  if (w != nullptr) {
    __shared__ float sm[2];
    const float sq = x1 * x1 + x2 * x2;
    float ws = WaveSum(sq);
    if ((lane & 31) == 0) sm[lane >> 5] = ws;
    __syncthreads();
    const float total = sm[0] + (half > 32 ? sm[1] : 0.0f);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(head_dim) + eps);
    x1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x1 * inv * r4dx::core::Bf16ToFloat(w[lane])));
    x2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x2 * inv * r4dx::core::Bf16ToFloat(w[half + lane])));
  }
  const float pos = static_cast<float>(p0 + t);
  const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(lane) / static_cast<float>(head_dim));
  const float angle = pos * inv_freq;
  float s, c;
  sincosf(angle, &s, &c);
  row[lane] = r4dx::core::FloatToBf16(x1 * c - x2 * s);
  row[half + lane] = r4dx::core::FloatToBf16(x2 * c + x1 * s);
}

__device__ __forceinline__ float RoundBf16F(float x) { return r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x)); }

__global__ __launch_bounds__(256) void DsparkMarkovGateKernel(
    const uint16_t* __restrict__ raw, const uint16_t* __restrict__ bias, const uint16_t* __restrict__ state_in,
    uint16_t* __restrict__ state_out, uint16_t* __restrict__ latent_out, int R) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= R) return;
  float g_in = r4dx::core::Bf16ToFloat(raw[c]);
  float cand_in = r4dx::core::Bf16ToFloat(raw[R + c]);
  float out_in = r4dx::core::Bf16ToFloat(raw[2 * R + c]);
  if (bias != nullptr) {
    g_in = RoundBf16F(g_in + r4dx::core::Bf16ToFloat(bias[c]));
    cand_in = RoundBf16F(cand_in + r4dx::core::Bf16ToFloat(bias[R + c]));
    out_in = RoundBf16F(out_in + r4dx::core::Bf16ToFloat(bias[2 * R + c]));
  }
  const float st = r4dx::core::Bf16ToFloat(state_in[c]);
  const float gate = RoundBf16F(1.0f / (1.0f + expf(-g_in)));
  const float cand = RoundBf16F(tanhf(cand_in));
  const float keep = RoundBf16F(gate * st);
  const float upd = RoundBf16F(RoundBf16F(1.0f - gate) * cand);
  state_out[c] = r4dx::core::FloatToBf16(keep + upd);
  latent_out[c] = r4dx::core::FloatToBf16(tanhf(out_in));
}

__global__ __launch_bounds__(kThreads) void DsparkAddSoftcapKernel(
    const uint16_t* __restrict__ base, const uint16_t* __restrict__ delta, const uint16_t* __restrict__ bias,
    float* __restrict__ out, int64_t n, float softcap) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= n) return;
  float x = r4dx::core::Bf16ToFloat(base[i]);
  if (delta != nullptr) x += r4dx::core::Bf16ToFloat(delta[i]);
  if (bias != nullptr) x += r4dx::core::Bf16ToFloat(bias[i]);
  out[i] = softcap * tanhf(x / softcap);
}

constexpr int kDsparkArgmaxBlocks = 256;

__global__ __launch_bounds__(kThreads) void DsparkAddArgmaxPartKernel(
    const uint16_t* __restrict__ base, const uint16_t* __restrict__ delta, const uint16_t* __restrict__ bias,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx, int64_t n) {
  float best_v = -INFINITY;
  int32_t best_i = 0x7fffffff;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n; i += stride) {
    float x = r4dx::core::Bf16ToFloat(base[i]);
    if (delta != nullptr) x += r4dx::core::Bf16ToFloat(delta[i]);
    if (bias != nullptr) x += r4dx::core::Bf16ToFloat(bias[i]);
    const int32_t idx = static_cast<int32_t>(i);
    if (x > best_v || (x == best_v && idx < best_i)) {
      best_v = x;
      best_i = idx;
    }
  }
  __shared__ float s_val[kThreads];
  __shared__ int32_t s_idx[kThreads];
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int off = kThreads / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      const float ov = s_val[threadIdx.x + off];
      const int32_t oi = s_idx[threadIdx.x + off];
      const float mv = s_val[threadIdx.x];
      const int32_t mi = s_idx[threadIdx.x];
      if (ov > mv || (ov == mv && oi < mi)) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    part_val[blockIdx.x] = s_val[0];
    part_idx[blockIdx.x] = s_idx[0];
  }
}

__global__ __launch_bounds__(kThreads) void DsparkAddArgmaxFinalKernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx, int32_t* __restrict__ out_idx,
    float* __restrict__ out_val, int nblocks) {
  __shared__ float s_val[kThreads];
  __shared__ int32_t s_idx[kThreads];
  const int tid = threadIdx.x;
  s_val[tid] = (tid < nblocks) ? part_val[tid] : -INFINITY;
  s_idx[tid] = (tid < nblocks) ? part_idx[tid] : 0x7fffffff;
  __syncthreads();
  for (int off = kThreads / 2; off > 0; off >>= 1) {
    if (tid < off) {
      const float ov = s_val[tid + off];
      const int32_t oi = s_idx[tid + off];
      const float mv = s_val[tid];
      const int32_t mi = s_idx[tid];
      if (ov > mv || (ov == mv && oi < mi)) {
        s_val[tid] = ov;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_idx[0] = s_idx[0];
    if (out_val != nullptr) out_val[0] = s_val[0];
  }
}

__global__ __launch_bounds__(kThreads) void DsparkMarkovPrepKernel(
    uint16_t* __restrict__ rnn_in, const uint16_t* __restrict__ prev_emb, const uint16_t* __restrict__ head_h,
    const uint16_t* __restrict__ f_rnn, int zero_state, int R, int H) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int total = 2 * R + 2 * H;
  if (i >= total) return;
  if (i < R) {
    if (zero_state != 0) rnn_in[i] = 0;
  } else if (i < 2 * R) {
    if (prev_emb != nullptr) rnn_in[i] = prev_emb[i - R];
  } else if (i < 2 * R + H) {
    if (head_h != nullptr) rnn_in[i] = head_h[i - 2 * R];
  } else {
    if (f_rnn != nullptr) rnn_in[i] = f_rnn[i - 2 * R - H];
  }
}

__global__ __launch_bounds__(kThreads) void DsparkMarkovPrepDevKernel(
    uint16_t* __restrict__ rnn_in, const uint16_t* __restrict__ markov_w1, const int32_t* __restrict__ prev_tok_dev,
    int64_t vocab_size, const uint16_t* __restrict__ head_h, const uint16_t* __restrict__ f_rnn, int zero_state, int R,
    int H) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int total = 2 * R + 2 * H;
  if (i >= total) return;
  if (i < R) {
    if (zero_state != 0) rnn_in[i] = 0;
  } else if (i < 2 * R) {
    int64_t tok = static_cast<int64_t>(prev_tok_dev[0]);
    if (tok < 0 || tok >= vocab_size) tok = 0;
    rnn_in[i] = markov_w1[tok * R + (i - R)];
  } else if (i < 2 * R + H) {
    if (head_h != nullptr) rnn_in[i] = head_h[i - 2 * R];
  } else {
    if (f_rnn != nullptr) rnn_in[i] = f_rnn[i - 2 * R - H];
  }
}

__global__ __launch_bounds__(kThreads) void DsparkTransposeBf16Kernel(
    const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t rows, int64_t cols) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t total = rows * cols;
  if (idx >= total) return;
  const int64_t r = idx / cols;
  const int64_t c = idx - r * cols;
  out[c * rows + r] = in[idx];
}

__global__ __launch_bounds__(kThreads) void DsparkKvWriteKernel(
    const uint16_t* __restrict__ k_in, const uint16_t* __restrict__ v_in, uint16_t* __restrict__ k_store,
    uint16_t* __restrict__ v_store, int n, int kv_heads, int head_dim, int64_t pos0, int slots) {
  const int64_t elems_per_row = static_cast<int64_t>(kv_heads) * head_dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t total = static_cast<int64_t>(n) * elems_per_row;
  if (idx >= total) return;
  const int64_t t = idx / elems_per_row;
  const int64_t rem = idx - t * elems_per_row;
  const int64_t slot = (pos0 + t) % slots;
  k_store[slot * elems_per_row + rem] = k_in[idx];
  v_store[slot * elems_per_row + rem] = v_in[idx];
}

__global__ __launch_bounds__(kThreads) void DsparkKvWriteFp8Kernel(
    const uint16_t* __restrict__ k_in, const uint16_t* __restrict__ v_in, uint8_t* __restrict__ k_store,
    uint8_t* __restrict__ v_store, int n, int kv_heads, int head_dim, int64_t pos0, int slots) {
  const int64_t elems_per_row = static_cast<int64_t>(kv_heads) * head_dim;
  const int64_t total = static_cast<int64_t>(n) * elems_per_row;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / elems_per_row;
  const int64_t rem = idx - r * elems_per_row;
  const int64_t slot = (pos0 + r) % slots;
  k_store[slot * elems_per_row + rem] = FloatToFp8E4m3Fn(r4dx::core::Bf16ToFloat(k_in[idx]));
  v_store[slot * elems_per_row + rem] = FloatToFp8E4m3Fn(r4dx::core::Bf16ToFloat(v_in[idx]));
}

// Bidirectional block attention for DSpark draft (head_dim == 128): grid = (q_heads, T), block = 128 (4 waves).
__global__ __launch_bounds__(128) void DsparkAttnKernel(
    const uint16_t* __restrict__ q_ptr, const uint16_t* __restrict__ kb_ptr, const uint16_t* __restrict__ vb_ptr,
    const void* __restrict__ ks_ptr, const void* __restrict__ vs_ptr, uint16_t* __restrict__ out_ptr,
    int T, int q_heads, int kv_heads, int n_injected, const int64_t* __restrict__ pos_dev, int window, int slots,
    float scale, int kv_fp8) {
  const int n_inj = (pos_dev != nullptr) ? static_cast<int>(*pos_dev) : n_injected;
  __shared__ float sm[4];
  __shared__ float sl[4];
  __shared__ float so[4][128];
  const int qh = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gqa = q_heads / kv_heads;
  const int kvh = qh / gqa;
  const int64_t kv_row_stride = static_cast<int64_t>(kv_heads) * 128;

  const uint2 qv = *reinterpret_cast<const uint2*>(q_ptr + (static_cast<int64_t>(t) * q_heads + qh) * 128 + lane * 4);
  float q0, q1, q2, q3;
  Unpack4Bf16(qv, q0, q1, q2, q3);

  float mv = -INFINITY, lv = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const int k_begin = (window > 0 && n_inj > window) ? (n_inj - window) : 0;
  const int ctx_len = n_inj - k_begin;
  const int total_k = ctx_len + T;

  for (int idx = wave; idx < total_k; idx += 4) {
    float k0, k1, k2, k3, v0, v1, v2, v3;
    if (idx < ctx_len) {
      const int64_t slot = (k_begin + idx) % slots;
      const int64_t off = slot * kv_row_stride + static_cast<int64_t>(kvh) * 128;
      if (kv_fp8) {
        Unpack4Fp8(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(ks_ptr) + off + lane * 4),
                   k0, k1, k2, k3);
        Unpack4Fp8(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(vs_ptr) + off + lane * 4),
                   v0, v1, v2, v3);
      } else {
        Unpack4Bf16(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ks_ptr) + off + lane * 4),
                    k0, k1, k2, k3);
        Unpack4Bf16(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(vs_ptr) + off + lane * 4),
                    v0, v1, v2, v3);
      }
    } else {
      const int64_t off = static_cast<int64_t>(idx - ctx_len) * kv_row_stride + static_cast<int64_t>(kvh) * 128;
      Unpack4Bf16(*reinterpret_cast<const uint2*>(kb_ptr + off + lane * 4), k0, k1, k2, k3);
      Unpack4Bf16(*reinterpret_cast<const uint2*>(vb_ptr + off + lane * 4), v0, v1, v2, v3);
    }
    float dot = (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    dot = WaveSum(dot) * scale;
    const float mn = fmaxf(mv, dot);
    const float alpha = (mv == -INFINITY) ? 0.0f : expf(mv - mn);
    const float p = expf(dot - mn);
    lv = lv * alpha + p;
    o0 = o0 * alpha + p * v0;
    o1 = o1 * alpha + p * v1;
    o2 = o2 * alpha + p * v2;
    o3 = o3 * alpha + p * v3;
    mv = mn;
  }

  if (lane == 0) {
    sm[wave] = mv;
    sl[wave] = lv;
  }
  so[wave][lane * 4 + 0] = o0;
  so[wave][lane * 4 + 1] = o1;
  so[wave][lane * 4 + 2] = o2;
  so[wave][lane * 4 + 3] = o3;
  __syncthreads();

  if (wave == 0) {
    float m_all = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float l_all = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sl[w] > 0.0f) {
        const float sc = expf(sm[w] - m_all);
        l_all += sl[w] * sc;
        r0 += so[w][lane * 4 + 0] * sc;
        r1 += so[w][lane * 4 + 1] * sc;
        r2 += so[w][lane * 4 + 2] * sc;
        r3 += so[w][lane * 4 + 3] * sc;
      }
    }
    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    *reinterpret_cast<uint2*>(out_ptr + (static_cast<int64_t>(t) * q_heads + qh) * 128 + lane * 4) =
        Pack4Bf16(r0 * inv, r1 * inv, r2 * inv, r3 * inv);
  }
}

}  // namespace

extern "C" {

void r4dx_inkling2_dspark_mix_rmsnorm_bf16(int64_t tap0, int64_t tap1, int64_t tap2, int64_t tap3,
                                           float a0, float a1, float a2, float a3, int64_t weight,
                                           int64_t out, int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_mix_rmsnorm_bf16";
  if (T <= 0) return;
  if (tap0 == 0 || tap1 == 0 || tap2 == 0 || tap3 == 0 || weight == 0 || out == 0 || H < 1)
    Fail(fn, "null pointer or H < 1");
  hipLaunchKernelGGL(DsparkMixRmsNormKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(tap0),
                     reinterpret_cast<const uint16_t*>(tap1), reinterpret_cast<const uint16_t*>(tap2),
                     reinterpret_cast<const uint16_t*>(tap3), a0, a1, a2, a3,
                     reinterpret_cast<const uint16_t*>(weight), reinterpret_cast<uint16_t*>(out), H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_head_norm_rope_bf16(int64_t x, int64_t x_row_stride, int64_t weight, int T, int heads,
                                              int head_dim, int64_t pos0, float rope_theta, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_head_norm_rope_bf16";
  if (T <= 0 || heads <= 0) return;
  if (x == 0 || head_dim != 128) Fail(fn, "null x or head_dim != 128");
  hipLaunchKernelGGL(DsparkHeadNormRopeKernel, dim3(static_cast<unsigned>(heads), static_cast<unsigned>(T)), dim3(64),
                     0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<uint16_t*>(x), x_row_stride,
                     reinterpret_cast<const uint16_t*>(weight), heads, head_dim, pos0,
                     static_cast<const int64_t*>(nullptr), rope_theta, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_head_norm_rope_posdev_bf16(int64_t x, int64_t x_row_stride, int64_t weight, int T, int heads,
                                                     int head_dim, int64_t pos_dev, float rope_theta, float eps,
                                                     int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_head_norm_rope_posdev_bf16";
  if (T <= 0 || heads <= 0) return;
  if (x == 0 || pos_dev == 0 || head_dim != 128) Fail(fn, "null x/pos_dev or head_dim != 128");
  hipLaunchKernelGGL(DsparkHeadNormRopeKernel, dim3(static_cast<unsigned>(heads), static_cast<unsigned>(T)), dim3(64),
                     0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<uint16_t*>(x), x_row_stride,
                     reinterpret_cast<const uint16_t*>(weight), heads, head_dim, int64_t{0},
                     reinterpret_cast<const int64_t*>(pos_dev), rope_theta, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_markov_gate_bf16(int64_t raw, int64_t bias, int64_t state_in, int64_t state_out,
                                           int64_t latent_out, int R, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_markov_gate_bf16";
  if (raw == 0 || state_in == 0 || state_out == 0 || latent_out == 0 || R < 1) Fail(fn, "null pointer or R < 1");
  hipLaunchKernelGGL(DsparkMarkovGateKernel, dim3(static_cast<unsigned>((R + 255) / 256)), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(raw),
                     reinterpret_cast<const uint16_t*>(bias), reinterpret_cast<const uint16_t*>(state_in),
                     reinterpret_cast<uint16_t*>(state_out), reinterpret_cast<uint16_t*>(latent_out), R);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_add_softcap_f32(int64_t base, int64_t delta, int64_t bias, int64_t out, int64_t n,
                                          float softcap, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_add_softcap_f32";
  if (n <= 0) return;
  if (base == 0 || out == 0) Fail(fn, "null pointer");
  hipLaunchKernelGGL(DsparkAddSoftcapKernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads),
                     0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(base),
                     reinterpret_cast<const uint16_t*>(delta), reinterpret_cast<const uint16_t*>(bias),
                     reinterpret_cast<float*>(out), n, softcap);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_add_argmax_bf16(int64_t base, int64_t delta, int64_t bias, int64_t ws, int64_t out_idx,
                                          int64_t out_val, int64_t n, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_add_argmax_bf16";
  if (n <= 0) return;
  if (base == 0 || ws == 0 || out_idx == 0) Fail(fn, "null pointer");
  const int nblocks =
      static_cast<int>(std::min<int64_t>(kDsparkArgmaxBlocks, (n + kThreads - 1) / kThreads));
  float* part_val = reinterpret_cast<float*>(ws);
  int32_t* part_idx = reinterpret_cast<int32_t*>(ws + kDsparkArgmaxBlocks * static_cast<int64_t>(sizeof(float)));
  hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
  hipLaunchKernelGGL(DsparkAddArgmaxPartKernel, dim3(static_cast<unsigned>(nblocks)), dim3(kThreads), 0, sr,
                     reinterpret_cast<const uint16_t*>(base), reinterpret_cast<const uint16_t*>(delta),
                     reinterpret_cast<const uint16_t*>(bias), part_val, part_idx, n);
  CheckLaunch(fn);
  hipLaunchKernelGGL(DsparkAddArgmaxFinalKernel, dim3(1), dim3(kThreads), 0, sr, part_val, part_idx,
                     reinterpret_cast<int32_t*>(out_idx), reinterpret_cast<float*>(out_val), nblocks);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_markov_prep_bf16(int64_t rnn_in, int64_t prev_emb, int64_t head_h, int64_t f_rnn,
                                           int zero_state, int R, int H, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_markov_prep_bf16";
  if (rnn_in == 0 || R < 1 || H < 1) Fail(fn, "invalid args");
  const int total = 2 * R + 2 * H;
  hipLaunchKernelGGL(DsparkMarkovPrepKernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<uint16_t*>(rnn_in),
                     reinterpret_cast<const uint16_t*>(prev_emb), reinterpret_cast<const uint16_t*>(head_h),
                     reinterpret_cast<const uint16_t*>(f_rnn), zero_state, R, H);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_markov_prep_dev_bf16(int64_t rnn_in, int64_t markov_w1_dev, int64_t prev_tok_dev,
                                               int64_t vocab_size, int64_t head_h, int64_t f_rnn, int zero_state, int R,
                                               int H, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_markov_prep_dev_bf16";
  if (rnn_in == 0 || markov_w1_dev == 0 || prev_tok_dev == 0 || vocab_size < 1 || R < 1 || H < 1)
    Fail(fn, "invalid args");
  const int total = 2 * R + 2 * H;
  hipLaunchKernelGGL(DsparkMarkovPrepDevKernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<uint16_t*>(rnn_in),
                     reinterpret_cast<const uint16_t*>(markov_w1_dev), reinterpret_cast<const int32_t*>(prev_tok_dev),
                     vocab_size, reinterpret_cast<const uint16_t*>(head_h), reinterpret_cast<const uint16_t*>(f_rnn),
                     zero_state, R, H);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_transpose_bf16(int64_t in, int64_t out, int64_t rows, int64_t cols, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_transpose_bf16";
  if (rows <= 0 || cols <= 0) return;
  if (in == 0 || out == 0) Fail(fn, "null pointer");
  const int64_t total = rows * cols;
  hipLaunchKernelGGL(DsparkTransposeBf16Kernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(in),
                     reinterpret_cast<uint16_t*>(out), rows, cols);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_kv_write_bf16(int64_t k_in, int64_t v_in, int64_t k_store, int64_t v_store, int n,
                                        int kv_heads, int head_dim, int64_t pos0, int slots, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_kv_write_bf16";
  if (n <= 0) return;
  if (k_in == 0 || v_in == 0 || k_store == 0 || v_store == 0 || slots <= 0) Fail(fn, "null pointer or slots <= 0");
  const int64_t total = static_cast<int64_t>(n) * kv_heads * head_dim;
  hipLaunchKernelGGL(DsparkKvWriteKernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(k_in),
                     reinterpret_cast<const uint16_t*>(v_in), reinterpret_cast<uint16_t*>(k_store),
                     reinterpret_cast<uint16_t*>(v_store), n, kv_heads, head_dim, pos0, slots);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_attn_bf16(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store, int64_t v_store,
                                    int64_t out, int T, int q_heads, int kv_heads, int head_dim, int n_injected,
                                    int window, int slots, float scale, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_attn_bf16";
  if (T <= 0) return;
  if (q == 0 || k_block == 0 || v_block == 0 || out == 0 || head_dim != 128 || kv_heads <= 0 ||
      q_heads % kv_heads != 0) {
    Fail(fn, "invalid args");
  }
  hipLaunchKernelGGL(DsparkAttnKernel, dim3(static_cast<unsigned>(q_heads), static_cast<unsigned>(T)), dim3(128), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(q),
                     reinterpret_cast<const uint16_t*>(k_block), reinterpret_cast<const uint16_t*>(v_block),
                     reinterpret_cast<const void*>(k_store), reinterpret_cast<const void*>(v_store),
                     reinterpret_cast<uint16_t*>(out), T, q_heads, kv_heads, n_injected,
                     static_cast<const int64_t*>(nullptr), window, slots, scale, 0);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_attn_posdev_bf16(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store, int64_t v_store,
                                           int64_t out, int T, int q_heads, int kv_heads, int head_dim, int64_t pos_dev,
                                           int window, int slots, float scale, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_attn_posdev_bf16";
  if (T <= 0) return;
  if (q == 0 || k_block == 0 || v_block == 0 || out == 0 || pos_dev == 0 || head_dim != 128 || kv_heads <= 0 ||
      q_heads % kv_heads != 0) {
    Fail(fn, "invalid args");
  }
  hipLaunchKernelGGL(DsparkAttnKernel, dim3(static_cast<unsigned>(q_heads), static_cast<unsigned>(T)), dim3(128), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(q),
                     reinterpret_cast<const uint16_t*>(k_block), reinterpret_cast<const uint16_t*>(v_block),
                     reinterpret_cast<const void*>(k_store), reinterpret_cast<const void*>(v_store),
                     reinterpret_cast<uint16_t*>(out), T, q_heads, kv_heads, 0,
                     reinterpret_cast<const int64_t*>(pos_dev), window, slots, scale, 0);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_kv_write_fp8(int64_t k_in, int64_t v_in, int64_t k_store_fp8, int64_t v_store_fp8, int n,
                                       int kv_heads, int head_dim, int64_t pos0, int slots, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_kv_write_fp8";
  if (n <= 0) return;
  if (k_in == 0 || v_in == 0 || k_store_fp8 == 0 || v_store_fp8 == 0 || slots <= 0) Fail(fn, "null pointer or slots <= 0");
  const int64_t total = static_cast<int64_t>(n) * kv_heads * head_dim;
  hipLaunchKernelGGL(DsparkKvWriteFp8Kernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(k_in),
                     reinterpret_cast<const uint16_t*>(v_in), reinterpret_cast<uint8_t*>(k_store_fp8),
                     reinterpret_cast<uint8_t*>(v_store_fp8), n, kv_heads, head_dim, pos0, slots);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_attn_fp8kv(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store_fp8,
                                     int64_t v_store_fp8, int64_t out, int T, int q_heads, int kv_heads, int head_dim,
                                     int n_injected, int64_t pos_dev, int window, int slots, float scale,
                                     int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_attn_fp8kv";
  if (T <= 0) return;
  if (q == 0 || k_block == 0 || v_block == 0 || out == 0 || head_dim != 128 || kv_heads <= 0 ||
      q_heads % kv_heads != 0) {
    Fail(fn, "invalid args");
  }
  hipLaunchKernelGGL(DsparkAttnKernel, dim3(static_cast<unsigned>(q_heads), static_cast<unsigned>(T)), dim3(128), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(q),
                     reinterpret_cast<const uint16_t*>(k_block), reinterpret_cast<const uint16_t*>(v_block),
                     reinterpret_cast<const void*>(k_store_fp8), reinterpret_cast<const void*>(v_store_fp8),
                     reinterpret_cast<uint16_t*>(out), T, q_heads, kv_heads, n_injected,
                     reinterpret_cast<const int64_t*>(pos_dev), window, slots, scale, 1);
  CheckLaunch(fn);
}

}  // extern "C"

namespace {

__global__ __launch_bounds__(kThreads) void SconvCaptureXKernel(const void* __restrict__ x, int x_bf16,
                                                                float* __restrict__ hist, int64_t total) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= total) return;
  hist[i] = LoadF(x, i, x_bf16);
}

__global__ __launch_bounds__(kThreads) void SconvRollbackKernel(const float* __restrict__ bak,
                                                                const float* __restrict__ hist,
                                                                float* __restrict__ out, int n_keep, int C) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int idx = n_keep + k;
    out[static_cast<int64_t>(k) * C + c] =
        (idx < 3) ? bak[static_cast<int64_t>(idx) * C + c] : hist[static_cast<int64_t>(idx - 3) * C + c];
  }
}

__global__ __launch_bounds__(kThreads) void SconvRollbackBatchKernel(
    const float* __restrict__ state_bak, const float* __restrict__ hist, float* __restrict__ state_out,
    const int64_t* __restrict__ conv_off, const int64_t* __restrict__ conv_hist_off,
    const int32_t* __restrict__ conv_ch, int n_keep) {
  const int ci = blockIdx.y;
  const int C = conv_ch[ci];
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const int64_t off = conv_off[ci];
  const int64_t hoff = conv_hist_off[ci];
  const float* bak = state_bak + off;
  const float* h = hist + hoff;
  float* out = state_out + off;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int idx = n_keep + k;
    out[static_cast<int64_t>(k) * C + c] =
        (idx < 3) ? bak[static_cast<int64_t>(idx) * C + c] : h[static_cast<int64_t>(idx - 3) * C + c];
  }
}

__global__ __launch_bounds__(kThreads) void AddBf16Kernel(const uint16_t* __restrict__ a,
                                                          const uint16_t* __restrict__ b, uint16_t* __restrict__ out,
                                                          int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= n) return;
  out[i] = r4dx::core::FloatToBf16(r4dx::core::Bf16ToFloat(a[i]) + r4dx::core::Bf16ToFloat(b[i]));
}

__global__ __launch_bounds__(kThreads) void AddF32Bf16Kernel(const float* __restrict__ a,
                                                             const uint16_t* __restrict__ b, float* __restrict__ out,
                                                             int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= n) return;
  out[i] = a[i] + r4dx::core::Bf16ToFloat(b[i]);
}

__global__ __launch_bounds__(kThreads) void QgrkvSplitBf16Kernel(
    const uint16_t* __restrict__ src, int64_t total_n, uint16_t* __restrict__ q_out, int64_t q_off, int64_t q_n,
    uint16_t* __restrict__ g_out, int64_t g_off, int64_t g_n, uint16_t* __restrict__ r_out, int64_t r_off, int64_t r_n,
    uint16_t* __restrict__ k_out, int64_t k_off, int64_t k_n, uint16_t* __restrict__ v_out, int64_t v_off, int64_t v_n,
    int T) {
  const int64_t t = static_cast<int64_t>(blockIdx.y);
  const int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (t >= T) return;
  const uint16_t* row = src + t * total_n;
  if (c < q_n) q_out[t * q_n + c] = row[q_off + c];
  if (c < g_n) g_out[t * g_n + c] = row[g_off + c];
  if (c < r_n) r_out[t * r_n + c] = row[r_off + c];
  if (k_out != nullptr && c < k_n) k_out[t * k_n + c] = row[k_off + c];
  if (v_out != nullptr && c < v_n) v_out[t * v_n + c] = row[v_off + c];
}

}  // namespace

extern "C" {

void r4dx_inkling2_sconv_capture_x_f32(int64_t x, int x_bf16, int64_t hist, int T, int C, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_capture_x_f32";
  if (T <= 0 || C <= 0) return;
  if (x == 0 || hist == 0) Fail(fn, "null pointer");
  const int64_t total = static_cast<int64_t>(T) * C;
  hipLaunchKernelGGL(SconvCaptureXKernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x), x_bf16,
                     reinterpret_cast<float*>(hist), total);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_rollback_f32(int64_t state_bak, int64_t hist, int64_t state_out, int n_keep, int C,
                                      int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_rollback_f32";
  if (C <= 0) return;
  if (state_bak == 0 || state_out == 0 || (n_keep > 0 && hist == 0)) Fail(fn, "null pointer");
  hipLaunchKernelGGL(SconvRollbackKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)), dim3(kThreads),
                     0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(state_bak),
                     reinterpret_cast<const float*>(hist), reinterpret_cast<float*>(state_out), n_keep, C);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_rollback_batch_f32(int64_t state_bak, int64_t hist, int64_t state_out, int64_t conv_off,
                                            int64_t conv_hist_off, int64_t conv_ch, int n_convs, int max_C, int n_keep,
                                            int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_rollback_batch_f32";
  if (n_convs <= 0 || max_C <= 0) return;
  if (state_bak == 0 || state_out == 0 || (n_keep > 0 && hist == 0) || conv_off == 0 || conv_hist_off == 0 ||
      conv_ch == 0)
    Fail(fn, "null pointer");
  hipLaunchKernelGGL(SconvRollbackBatchKernel,
                     dim3(static_cast<unsigned>((max_C + kThreads - 1) / kThreads), static_cast<unsigned>(n_convs)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const float*>(state_bak), reinterpret_cast<const float*>(hist),
                     reinterpret_cast<float*>(state_out), reinterpret_cast<const int64_t*>(conv_off),
                     reinterpret_cast<const int64_t*>(conv_hist_off), reinterpret_cast<const int32_t*>(conv_ch), n_keep);
  CheckLaunch(fn);
}

void r4dx_inkling2_add_bf16(int64_t a, int64_t b, int64_t out, int64_t n, int64_t stream) {
  const char* fn = "r4dx_inkling2_add_bf16";
  if (n <= 0) return;
  if (a == 0 || b == 0 || out == 0) Fail(fn, "null pointer");
  hipLaunchKernelGGL(AddBf16Kernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(a),
                     reinterpret_cast<const uint16_t*>(b), reinterpret_cast<uint16_t*>(out), n);
  CheckLaunch(fn);
}

void r4dx_inkling2_add_f32_bf16(int64_t a, int64_t b, int64_t out, int64_t n, int64_t stream) {
  const char* fn = "r4dx_inkling2_add_f32_bf16";
  if (n <= 0) return;
  if (a == 0 || b == 0 || out == 0) Fail(fn, "null pointer");
  hipLaunchKernelGGL(AddF32Bf16Kernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(a),
                     reinterpret_cast<const uint16_t*>(b), reinterpret_cast<float*>(out), n);
  CheckLaunch(fn);
}

void r4dx_inkling2_qgrkv_split_bf16(int64_t src, int64_t total_n, int64_t q_out, int64_t q_off, int64_t q_n,
                                    int64_t g_out, int64_t g_off, int64_t g_n, int64_t r_out, int64_t r_off,
                                    int64_t r_n, int64_t k_out, int64_t k_off, int64_t k_n, int64_t v_out,
                                    int64_t v_off, int64_t v_n, int T, int64_t stream) {
  const char* fn = "r4dx_inkling2_qgrkv_split_bf16";
  if (T <= 0) return;
  int64_t max_n = q_n;
  if (g_n > max_n) max_n = g_n;
  if (r_n > max_n) max_n = r_n;
  if (k_out != 0 && k_n > max_n) max_n = k_n;
  if (v_out != 0 && v_n > max_n) max_n = v_n;
  if (max_n <= 0) return;
  hipLaunchKernelGGL(QgrkvSplitBf16Kernel,
                     dim3(static_cast<unsigned>((max_n + kThreads - 1) / kThreads), static_cast<unsigned>(T)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(src),
                     total_n, reinterpret_cast<uint16_t*>(q_out), q_off, q_n, reinterpret_cast<uint16_t*>(g_out),
                     g_off, g_n, reinterpret_cast<uint16_t*>(r_out), r_off, r_n, reinterpret_cast<uint16_t*>(k_out),
                     k_off, k_n, reinterpret_cast<uint16_t*>(v_out), v_off, v_n, T);
  CheckLaunch(fn);
}

}  // extern "C"

namespace {

__global__ __launch_bounds__(kThreads) void VitPosClsKernel(
    const uint16_t* __restrict__ patch_out, const uint16_t* __restrict__ cls_emb,
    const uint16_t* __restrict__ cls_pos, const uint16_t* __restrict__ pos_emb, uint16_t* __restrict__ out,
    int gh, int gw, int grid_src, int D) {
  const int row = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  if (col >= D) return;
  if (row == 0) {
    const float v = r4dx::core::Bf16ToFloat(cls_emb[col]) + r4dx::core::Bf16ToFloat(cls_pos[col]);
    out[col] = r4dx::core::FloatToBf16(v);
    return;
  }
  const int p = row - 1;
  const int gy = p / gw;
  const int gx = p - gy * gw;
  const float fy = (gh > 1) ? ((static_cast<float>(gy) + 0.5f) * static_cast<float>(grid_src) / static_cast<float>(gh) - 0.5f) : 0.0f;
  const float fx = (gw > 1) ? ((static_cast<float>(gx) + 0.5f) * static_cast<float>(grid_src) / static_cast<float>(gw) - 0.5f) : 0.0f;
  int y0 = static_cast<int>(floorf(fy));
  int x0 = static_cast<int>(floorf(fx));
  float wy = fy - static_cast<float>(y0);
  float wx = fx - static_cast<float>(x0);
  if (y0 < 0) { y0 = 0; wy = 0.0f; }
  if (x0 < 0) { x0 = 0; wx = 0.0f; }
  if (y0 >= grid_src - 1) { y0 = grid_src - 1; wy = 0.0f; }
  if (x0 >= grid_src - 1) { x0 = grid_src - 1; wx = 0.0f; }
  const int y1 = (y0 + 1 < grid_src) ? (y0 + 1) : y0;
  const int x1 = (x0 + 1 < grid_src) ? (x0 + 1) : x0;
  const float p00 = r4dx::core::Bf16ToFloat(pos_emb[static_cast<int64_t>(y0 * grid_src + x0) * D + col]);
  const float p01 = r4dx::core::Bf16ToFloat(pos_emb[static_cast<int64_t>(y0 * grid_src + x1) * D + col]);
  const float p10 = r4dx::core::Bf16ToFloat(pos_emb[static_cast<int64_t>(y1 * grid_src + x0) * D + col]);
  const float p11 = r4dx::core::Bf16ToFloat(pos_emb[static_cast<int64_t>(y1 * grid_src + x1) * D + col]);
  const float pe = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) + wy * ((1.0f - wx) * p10 + wx * p11);
  const float v = r4dx::core::Bf16ToFloat(patch_out[static_cast<int64_t>(p) * D + col]) + pe;
  out[static_cast<int64_t>(row) * D + col] = r4dx::core::FloatToBf16(v);
}

__global__ __launch_bounds__(kThreads) void VitLayerNormKernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out, int D, float eps) {
  __shared__ float red[kWaves];
  const int64_t row = blockIdx.x;
  const uint16_t* xr = x + row * D;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < D; c += kThreads) sum += r4dx::core::Bf16ToFloat(xr[c]);
  const float mean = BlockSum(sum, red) / static_cast<float>(D);
  float var = 0.0f;
  for (int c = threadIdx.x; c < D; c += kThreads) {
    const float d = r4dx::core::Bf16ToFloat(xr[c]) - mean;
    var += d * d;
  }
  const float inv = rsqrtf(BlockSum(var, red) / static_cast<float>(D) + eps);
  uint16_t* orow = out + row * D;
  for (int c = threadIdx.x; c < D; c += kThreads) {
    float v = (r4dx::core::Bf16ToFloat(xr[c]) - mean) * inv * r4dx::core::Bf16ToFloat(w[c]);
    if (b != nullptr) v += r4dx::core::Bf16ToFloat(b[c]);
    orow[c] = r4dx::core::FloatToBf16(v);
  }
}

__global__ __launch_bounds__(kThreads) void VitBiasGeluKernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ b, uint16_t* __restrict__ out,
    int64_t total, int D, int do_gelu) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= total) return;
  float v = r4dx::core::Bf16ToFloat(x[i]);
  if (b != nullptr) v += r4dx::core::Bf16ToFloat(b[i % D]);
  if (do_gelu) v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  out[i] = r4dx::core::FloatToBf16(v);
}

__global__ __launch_bounds__(kThreads) void VitLayerScaleAddKernel(
    uint16_t* __restrict__ resid, const uint16_t* __restrict__ x, const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ gamma, int64_t total, int D) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= total) return;
  const int c = static_cast<int>(i % D);
  float xv = r4dx::core::Bf16ToFloat(x[i]);
  if (b != nullptr) xv += r4dx::core::Bf16ToFloat(b[c]);
  const float rv = r4dx::core::Bf16ToFloat(resid[i]) + xv * r4dx::core::Bf16ToFloat(gamma[c]);
  resid[i] = r4dx::core::FloatToBf16(rv);
}

__global__ __launch_bounds__(32) void VitAttnH64Kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out, int N, int heads, float scale) {
  const int h = static_cast<int>(blockIdx.x);
  const int qi = static_cast<int>(blockIdx.y);
  const int lane = threadIdx.x;
  const int64_t stride = static_cast<int64_t>(heads) * 64;
  const uint16_t* qr = q + static_cast<int64_t>(qi) * stride + static_cast<int64_t>(h) * 64;
  const float q0 = r4dx::core::Bf16ToFloat(qr[lane]);
  const float q1 = r4dx::core::Bf16ToFloat(qr[lane + 32]);
  float mv = -INFINITY, lv = 0.0f, o0 = 0.0f, o1 = 0.0f;
  for (int ki = 0; ki < N; ++ki) {
    const int64_t koff = static_cast<int64_t>(ki) * stride + static_cast<int64_t>(h) * 64;
    const float k0 = r4dx::core::Bf16ToFloat(k[koff + lane]);
    const float k1 = r4dx::core::Bf16ToFloat(k[koff + lane + 32]);
    float dot = WaveSum(q0 * k0 + q1 * k1) * scale;
    const float mn = fmaxf(mv, dot);
    const float alpha = (mv == -INFINITY) ? 0.0f : expf(mv - mn);
    const float p = expf(dot - mn);
    lv = lv * alpha + p;
    o0 = o0 * alpha + p * r4dx::core::Bf16ToFloat(v[koff + lane]);
    o1 = o1 * alpha + p * r4dx::core::Bf16ToFloat(v[koff + lane + 32]);
    mv = mn;
  }
  const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
  uint16_t* orow = out + static_cast<int64_t>(qi) * stride + static_cast<int64_t>(h) * 64;
  orow[lane] = r4dx::core::FloatToBf16(o0 * inv);
  orow[lane + 32] = r4dx::core::FloatToBf16(o1 * inv);
}

__global__ __launch_bounds__(kThreads) void VitMerge2x2Kernel(
    const uint16_t* __restrict__ in_with_cls, uint16_t* __restrict__ out, int gh, int gw, int D) {
  const int mh = gh / 2, mw = gw / 2;
  const int m_idx = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  if (m_idx >= mh * mw || col >= 4 * D) return;
  const int my = m_idx / mw, mx = m_idx - my * mw;
  const int sub = col / D;
  const int d = col - sub * D;
  const int dy = sub >> 1, dx = sub & 1;
  const int src_p = (my * 2 + dy) * gw + (mx * 2 + dx);
  out[static_cast<int64_t>(m_idx) * (4 * D) + col] = in_with_cls[static_cast<int64_t>(src_p + 1) * D + d];
}

}  // namespace

extern "C" {

void r4dx_inkling2_vit_pos_cls_bf16(int64_t patch_out, int64_t cls_emb, int64_t cls_pos, int64_t pos_emb, int64_t out,
                                    int gh, int gw, int grid_src, int D, int64_t stream) {
  const char* fn = "r4dx_inkling2_vit_pos_cls_bf16";
  if (gh <= 0 || gw <= 0 || D <= 0) return;
  hipLaunchKernelGGL(VitPosClsKernel, dim3(static_cast<unsigned>((D + kThreads - 1) / kThreads), static_cast<unsigned>(1 + gh * gw)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const uint16_t*>(patch_out), reinterpret_cast<const uint16_t*>(cls_emb),
                     reinterpret_cast<const uint16_t*>(cls_pos), reinterpret_cast<const uint16_t*>(pos_emb),
                     reinterpret_cast<uint16_t*>(out), gh, gw, grid_src, D);
  CheckLaunch(fn);
}

void r4dx_inkling2_vit_layernorm_bf16(int64_t x, int64_t weight, int64_t bias, int64_t out, int rows, int D, float eps,
                                      int64_t stream) {
  const char* fn = "r4dx_inkling2_vit_layernorm_bf16";
  if (rows <= 0 || D <= 0) return;
  hipLaunchKernelGGL(VitLayerNormKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x),
                     reinterpret_cast<const uint16_t*>(weight), reinterpret_cast<const uint16_t*>(bias),
                     reinterpret_cast<uint16_t*>(out), D, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_vit_bias_gelu_bf16(int64_t x, int64_t bias, int64_t out, int rows, int D, int do_gelu,
                                      int64_t stream) {
  const char* fn = "r4dx_inkling2_vit_bias_gelu_bf16";
  const int64_t total = static_cast<int64_t>(rows) * D;
  if (total <= 0) return;
  hipLaunchKernelGGL(VitBiasGeluKernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)), dim3(kThreads),
                     0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x),
                     reinterpret_cast<const uint16_t*>(bias), reinterpret_cast<uint16_t*>(out), total, D, do_gelu);
  CheckLaunch(fn);
}

void r4dx_inkling2_vit_layerscale_add_bf16(int64_t resid, int64_t x, int64_t bias, int64_t gamma, int rows, int D,
                                           int64_t stream) {
  const char* fn = "r4dx_inkling2_vit_layerscale_add_bf16";
  const int64_t total = static_cast<int64_t>(rows) * D;
  if (total <= 0) return;
  hipLaunchKernelGGL(VitLayerScaleAddKernel, dim3(static_cast<unsigned>((total + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<uint16_t*>(resid),
                     reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(bias),
                     reinterpret_cast<const uint16_t*>(gamma), total, D);
  CheckLaunch(fn);
}

void r4dx_inkling2_vit_attn_bf16(int64_t q, int64_t k, int64_t v, int64_t out, int N, int heads, int head_dim,
                                 float scale, int64_t stream) {
  const char* fn = "r4dx_inkling2_vit_attn_bf16";
  if (N <= 0 || heads <= 0) return;
  if (head_dim != 64) Fail(fn, "head_dim must be 64");
  hipLaunchKernelGGL(VitAttnH64Kernel, dim3(static_cast<unsigned>(heads), static_cast<unsigned>(N)), dim3(32), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(q),
                     reinterpret_cast<const uint16_t*>(k), reinterpret_cast<const uint16_t*>(v),
                     reinterpret_cast<uint16_t*>(out), N, heads, scale);
  CheckLaunch(fn);
}

void r4dx_inkling2_vit_merge2x2_bf16(int64_t in_with_cls, int64_t out, int gh, int gw, int D, int64_t stream) {
  const char* fn = "r4dx_inkling2_vit_merge2x2_bf16";
  if (gh <= 0 || gw <= 0 || (gh % 2) != 0 || (gw % 2) != 0 || D <= 0) return;
  const int m_rows = (gh / 2) * (gw / 2);
  hipLaunchKernelGGL(VitMerge2x2Kernel,
                     dim3(static_cast<unsigned>((4 * D + kThreads - 1) / kThreads), static_cast<unsigned>(m_rows)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const uint16_t*>(in_with_cls), reinterpret_cast<uint16_t*>(out), gh, gw, D);
  CheckLaunch(fn);
}

}  // extern "C"

namespace {

// ---- P1-P5 optimization kernels -------------------------------------------------------------------------------------

constexpr int kSoftcapArgmaxBlocks = 128;

__global__ __launch_bounds__(1) void SoftcapArgmaxSentinelKernel(int32_t* __restrict__ out, int rows, int write_pair) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  if (write_pair) {
    out[r * 2 + 0] = 0x7fffffff;
    out[r * 2 + 1] = static_cast<int32_t>(0xff800000u);  // -INFINITY
  } else {
    out[r] = 0x7fffffff;
  }
}

__global__ __launch_bounds__(kThreads) void SoftcapArgmaxPartKernel(
    const uint16_t* __restrict__ logits, int64_t row_stride, int n, float* __restrict__ part_val,
    int32_t* __restrict__ part_idx, int nblocks) {
  __shared__ float s_val[kWaves];
  __shared__ int32_t s_idx[kWaves];
  const int r = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const uint16_t* row = logits + static_cast<int64_t>(r) * row_stride;

  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  for (int i = blk * kThreads + tid; i < n; i += nblocks * kThreads) {
    const float v = r4dx::core::Bf16ToFloat(row[i]);
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(bv, o, 32);
    const int32_t oi = __shfl_xor(bi, o, 32);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_val[wave] = bv;
    s_idx[wave] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < kWaves; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    const int out_off = r * kSoftcapArgmaxBlocks + blk;
    part_val[out_off] = fv;
    part_idx[out_off] = fi;
  }
}

__global__ __launch_bounds__(128) void SoftcapArgmaxFinalKernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx, int nblocks, float softcap,
    int32_t* __restrict__ out, int write_pair) {
  __shared__ float s_val[4];
  __shared__ int32_t s_idx[4];
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int in_off = r * kSoftcapArgmaxBlocks;
  float bv = (tid < nblocks) ? part_val[in_off + tid] : -INFINITY;
  int32_t bi = (tid < nblocks) ? part_idx[in_off + tid] : 0x7fffffff;
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(bv, o, 32);
    const int32_t oi = __shfl_xor(bi, o, 32);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_val[wave] = bv;
    s_idx[wave] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 4; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    if (write_pair) {
      const float scored = (softcap > 0.0f && isfinite(fv)) ? (softcap * tanhf(fv / softcap)) : fv;
      out[r * 2 + 0] = fi;
      out[r * 2 + 1] = __float_as_int(scored);
    } else {
      out[r] = fi;
    }
  }
}

__global__ __launch_bounds__(96) void DsparkMarkovStepKernel(
    const uint16_t* __restrict__ markov_w1, const int32_t* __restrict__ prev_tok_dev, int64_t vocab_size,
    const uint16_t* __restrict__ state_in, const float* __restrict__ head_proj, const float* __restrict__ frnn_proj,
    const uint16_t* __restrict__ w_rnn2r, const uint16_t* __restrict__ bias, uint16_t* __restrict__ state_out,
    uint16_t* __restrict__ latent_out, int R) {
  __shared__ uint16_t s_x[256];
  __shared__ int64_t s_tok;
  __shared__ float s_raw[3];
  const int c = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (tid == 0) {
    int64_t tok = static_cast<int64_t>(prev_tok_dev[0]);
    if (tok < 0 || tok >= vocab_size) tok = 0;
    s_tok = tok;
  }
  __syncthreads();
  const uint16_t* emb_row = markov_w1 + s_tok * R;
  const int total_k = 2 * R;
  const int row = wave * R + c;
  const uint16_t* w_row = w_rnn2r + static_cast<int64_t>(row) * total_k;
  float acc = 0.0f;
  for (int k0 = 0; k0 < total_k; k0 += 256) {
    const int n_k = (total_k - k0 < 256) ? (total_k - k0) : 256;
    for (int i = tid; i < n_k; i += 96) {
      const int k = k0 + i;
      s_x[i] = (k < R) ? state_in[k] : emb_row[k - R];
    }
    __syncthreads();
    for (int i = lane; i < n_k; i += 32) {
      acc += r4dx::core::Bf16ToFloat(w_row[k0 + i]) * r4dx::core::Bf16ToFloat(s_x[i]);
    }
    __syncthreads();
  }
  acc = WaveSum(acc);
  if (lane == 0) {
    if (head_proj != nullptr) acc += head_proj[row];
    if (frnn_proj != nullptr) acc += frnn_proj[row];
    s_raw[wave] = RoundBf16F(acc);
  }
  __syncthreads();
  if (tid == 0) {
    float g_in = s_raw[0];
    float cand_in = s_raw[1];
    float out_in = s_raw[2];
    if (bias != nullptr) {
      g_in = RoundBf16F(g_in + r4dx::core::Bf16ToFloat(bias[c]));
      cand_in = RoundBf16F(cand_in + r4dx::core::Bf16ToFloat(bias[R + c]));
      out_in = RoundBf16F(out_in + r4dx::core::Bf16ToFloat(bias[2 * R + c]));
    }
    const float st = r4dx::core::Bf16ToFloat(state_in[c]);
    const float gate = RoundBf16F(1.0f / (1.0f + expf(-g_in)));
    const float cand = RoundBf16F(tanhf(cand_in));
    const float keep = RoundBf16F(gate * st);
    const float upd = RoundBf16F(RoundBf16F(1.0f - gate) * cand);
    state_out[c] = r4dx::core::FloatToBf16(keep + upd);
    latent_out[c] = r4dx::core::FloatToBf16(tanhf(out_in));
  }
}

struct DsparkMix4Args {
  float c[4][4];
  const uint16_t* w[4];
  uint16_t* out[4];
};

__global__ __launch_bounds__(kThreads) void DsparkMix4RmsNormKernel(
    const uint16_t* __restrict__ t0, const uint16_t* __restrict__ t1, const uint16_t* __restrict__ t2,
    const uint16_t* __restrict__ t3, DsparkMix4Args args, int H, float eps) {
  __shared__ float red[kWaves];
  const int64_t t = blockIdx.x;
  const int l = static_cast<int>(blockIdx.y);
  const float a0 = args.c[l][0], a1 = args.c[l][1], a2 = args.c[l][2], a3 = args.c[l][3];
  const uint16_t* w = args.w[l];
  uint16_t* dst = args.out[l] + t * H;
  const int64_t off = t * H;
  float ss = 0.0f;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float m = a0 * r4dx::core::Bf16ToFloat(t0[off + h]) + a1 * r4dx::core::Bf16ToFloat(t1[off + h]) +
                    a2 * r4dx::core::Bf16ToFloat(t2[off + h]) + a3 * r4dx::core::Bf16ToFloat(t3[off + h]);
    ss += m * m;
  }
  ss = BlockSum(ss, red);
  const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float m = a0 * r4dx::core::Bf16ToFloat(t0[off + h]) + a1 * r4dx::core::Bf16ToFloat(t1[off + h]) +
                    a2 * r4dx::core::Bf16ToFloat(t2[off + h]) + a3 * r4dx::core::Bf16ToFloat(t3[off + h]);
    dst[h] = r4dx::core::FloatToBf16(m * inv * r4dx::core::Bf16ToFloat(w[h]));
  }
}

__global__ __launch_bounds__(64) void DsparkCtxKvWriteMultiKernel(R4dxInkling2DsparkCtxKvArgs a) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int z = static_cast<int>(blockIdx.z);
  const int layer = z >> 1;
  const bool is_v = (z & 1) != 0;
  const int lane = threadIdx.x;
  const int half = a.head_dim >> 1;
  if (lane >= half) return;

  const int64_t kv_stride = static_cast<int64_t>(a.kv_heads) * a.head_dim;
  const uint16_t* row = reinterpret_cast<const uint16_t*>(a.kv_in[layer]) + static_cast<int64_t>(t) * (2 * kv_stride) +
                        (is_v ? kv_stride : 0) + static_cast<int64_t>(h) * a.head_dim;
  float x1 = r4dx::core::Bf16ToFloat(row[lane]);
  float x2 = r4dx::core::Bf16ToFloat(row[half + lane]);
  const uint16_t* w = reinterpret_cast<const uint16_t*>(is_v ? a.v_norm[layer] : a.k_norm[layer]);
  if (w != nullptr) {
    __shared__ float sm[2];
    const float sq = x1 * x1 + x2 * x2;
    const float ws = WaveSum(sq);
    if ((lane & 31) == 0) sm[lane >> 5] = ws;
    __syncthreads();
    const float total = sm[0] + (half > 32 ? sm[1] : 0.0f);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(a.head_dim) + a.eps);
    x1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x1 * inv * r4dx::core::Bf16ToFloat(w[lane])));
    x2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x2 * inv * r4dx::core::Bf16ToFloat(w[half + lane])));
  }
  if (!is_v) {
    const float pos = static_cast<float>(a.pos0 + t);
    const float inv_freq = powf(a.rope_theta, -2.0f * static_cast<float>(lane) / static_cast<float>(a.head_dim));
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    const float rx1 = x1 * c - x2 * s;
    const float rx2 = x2 * c + x1 * s;
    x1 = rx1;
    x2 = rx2;
  }
  const int64_t slot = (a.pos0 + t) % a.slots[layer];
  const int64_t dst_off = slot * kv_stride + static_cast<int64_t>(h) * a.head_dim;
  if (a.kv_fp8[layer]) {
    uint8_t* dst = reinterpret_cast<uint8_t*>(is_v ? a.v_store[layer] : a.k_store[layer]) + dst_off;
    dst[lane] = FloatToFp8E4m3Fn(RoundBf16F(x1));
    dst[half + lane] = FloatToFp8E4m3Fn(RoundBf16F(x2));
  } else {
    uint16_t* dst = reinterpret_cast<uint16_t*>(is_v ? a.v_store[layer] : a.k_store[layer]) + dst_off;
    dst[lane] = r4dx::core::FloatToBf16(x1);
    dst[half + lane] = r4dx::core::FloatToBf16(x2);
  }
}

__global__ __launch_bounds__(kThreads) void SigmoidGateMulStridedKernel(
    const uint16_t* __restrict__ o, const uint16_t* __restrict__ g, int64_t g_row_stride,
    uint16_t* __restrict__ out, int T, int row_n) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T || c >= row_n) return;
  const int64_t oi = static_cast<int64_t>(t) * row_n + c;
  const int64_t gi = static_cast<int64_t>(t) * g_row_stride + c;
  out[oi] = r4dx::core::FloatToBf16(r4dx::core::Bf16ToFloat(o[oi]) * SigmoidF(r4dx::core::Bf16ToFloat(g[gi])));
}

__global__ __launch_bounds__(kThreads) void SconvStaticPairStridedKernel(
    const void* __restrict__ xk, int64_t xk_stride, const void* __restrict__ xv, int64_t xv_stride, int x_bf16,
    const float* __restrict__ wk, const float* __restrict__ wv, float* __restrict__ state_k,
    float* __restrict__ state_v, float* __restrict__ out_k, float* __restrict__ out_v,
    float* __restrict__ hist_k, float* __restrict__ hist_v, int T, int C) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const bool is_v = (blockIdx.y != 0);
  const void* x = is_v ? xv : xk;
  const int64_t xs = is_v ? xv_stride : xk_stride;
  const float* w = is_v ? wv : wk;
  float* state = is_v ? state_v : state_k;
  float* out = is_v ? out_v : out_k;
  float* hist = is_v ? hist_v : hist_k;
  const float inv = sqrtf(5.0f);
  float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
  const float4 wc = reinterpret_cast<const float4*>(w)[c];
  for (int t = 0; t < T; ++t) {
    const int64_t oi = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, static_cast<int64_t>(t) * xs + c, x_bf16);
    if (hist != nullptr) hist[oi] = xt;
    const float conv = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * xt;
    out[oi] = (conv + xt) / inv;
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
  state[c] = h0;
  state[C + c] = h1;
  state[2 * C + c] = h2;
}

__global__ __launch_bounds__(kThreads) void SconvDynamicStridedKernel(
    const void* __restrict__ x, int64_t xs, int x_bf16, const void* __restrict__ dyn, int dyn_bf16,
    const float* __restrict__ sw, float* __restrict__ state, float* __restrict__ out, float* __restrict__ hist,
    int T, int C, int heads) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const int hd = c / (C / heads);
  float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
  const float s0 = sw[c], s1 = sw[C + c], s2 = sw[2 * C + c], s3 = sw[3 * C + c];
  for (int t = 0; t < T; ++t) {
    const int64_t di = static_cast<int64_t>(t) * heads * 4 + hd * 4;
    const float t0 = s0 + LoadF(dyn, di + 0, dyn_bf16), t1 = s1 + LoadF(dyn, di + 1, dyn_bf16);
    const float t2 = s2 + LoadF(dyn, di + 2, dyn_bf16), t3 = s3 + LoadF(dyn, di + 3, dyn_bf16);
    const int64_t oi = static_cast<int64_t>(t) * C + c;
    const float xt = LoadF(x, static_cast<int64_t>(t) * xs + c, x_bf16);
    if (hist != nullptr) hist[oi] = xt;
    const float sum = xt * t0 + h2 * t1 + h1 * t2 + h0 * t3;
    out[oi] = (sum + xt) / 3.0f;
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
  state[c] = h0;
  state[C + c] = h1;
  state[2 * C + c] = h2;
}

template <bool kFast>
struct MsgApplyLoTile {
  alignas(16) unsigned short buf[64][64];
};
template <>
struct MsgApplyLoTile<true> {};

template <int BN_TILES, bool kFastBf16G = false, bool kOutBf16 = false>
__global__ __launch_bounds__(128) void MsgApplyBf16WWmmaKernel(
    const float* __restrict__ x, int64_t x_stride, const float* __restrict__ m_all, const void* __restrict__ g_all,
    int g_bf16, Ptr3U16 forget, Ptr3U16 gain, void* __restrict__ out_all, int T, int H, int R) {
  constexpr int kBn = BN_TILES * 16;
  __shared__ alignas(16) unsigned short sg_hi[64][64];
  __shared__ MsgApplyLoTile<kFastBf16G> sg_lo;
  __shared__ alignas(16) unsigned short sw[kBn][64];
  const int gate = static_cast<int>(blockIdx.z);
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  const int h0 = static_cast<int>(blockIdx.x) * kBn;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const int64_t g_gate_off = static_cast<int64_t>(gate) * T * R;
  for (int idx = tid; idx < 64 * 64; idx += 128) {
    const int tr = idx >> 6;
    const int r = idx & 63;
    unsigned short hi = 0;
    unsigned short lo = 0;
    if (r < R && t0 + tr < T) {
      const float v = LoadF(g_all, g_gate_off + static_cast<int64_t>(t0 + tr) * R + r, g_bf16);
      hi = r4dx::core::FloatToBf16(v);
      if constexpr (!kFastBf16G) {
        lo = r4dx::core::FloatToBf16(v - r4dx::core::Bf16ToFloat(hi));
      }
    }
    sg_hi[tr][r] = hi;
    if constexpr (!kFastBf16G) {
      sg_lo.buf[tr][r] = lo;
    }
  }

  const uint16_t* fg_gate = forget.p[gate];
  for (int idx = tid; idx < kBn * 16; idx += 128) {
    const int rn = idx >> 4;
    const int r = (idx & 15) * 4;
    *reinterpret_cast<uint2*>(&sw[rn][r]) =
        (r < R) ? *reinterpret_cast<const uint2*>(fg_gate + static_cast<int64_t>(h0 + rn) * R + r)
                : make_uint2(0u, 0u);
  }
  __syncthreads();

  const int ksteps = R >> 4;
  v8f f_acc[BN_TILES];
#pragma unroll
  for (int nt = 0; nt < BN_TILES; ++nt) {
    v8f acc = {};
    for (int s = 0; s < ksteps; ++s) {
      const v8bf wf = frag(&sw[0][0], 64, nt * 16, s * 16, lane);
      acc = mma(frag(&sg_hi[0][0], 64, wave * 16, s * 16, lane), wf, acc);
      if constexpr (!kFastBf16G) {
        acc = mma(frag(&sg_lo.buf[0][0], 64, wave * 16, s * 16, lane), wf, acc);
      }
    }
    f_acc[nt] = acc;
  }
  __syncthreads();

  const uint16_t* gn_gate = gain.p[gate];
  for (int idx = tid; idx < kBn * 16; idx += 128) {
    const int rn = idx >> 4;
    const int r = (idx & 15) * 4;
    *reinterpret_cast<uint2*>(&sw[rn][r]) =
        (r < R) ? *reinterpret_cast<const uint2*>(gn_gate + static_cast<int64_t>(h0 + rn) * R + r)
                : make_uint2(0u, 0u);
  }
  __syncthreads();

  v8f a_acc[BN_TILES];
#pragma unroll
  for (int nt = 0; nt < BN_TILES; ++nt) {
    v8f acc = {};
    for (int s = 0; s < ksteps; ++s) {
      const v8bf wf = frag(&sw[0][0], 64, nt * 16, s * 16, lane);
      acc = mma(frag(&sg_hi[0][0], 64, wave * 16, s * 16, lane), wf, acc);
      if constexpr (!kFastBf16G) {
        acc = mma(frag(&sg_lo.buf[0][0], 64, wave * 16, s * 16, lane), wf, acc);
      }
    }
    a_acc[nt] = acc;
  }

  const float* x_gate = x + static_cast<int64_t>(gate) * x_stride;
  const int64_t m_gate_off = static_cast<int64_t>(gate) * T * H;
  const int t_hi = t0 + wave * 16 + (lane >> 4) * 8;
  const int h_col = lane & 15;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int t = t_hi + e;
    if (t >= T) continue;
    const int64_t t_off = static_cast<int64_t>(t) * H;
#pragma unroll
    for (int nt = 0; nt < BN_TILES; ++nt) {
      const int h = h0 + nt * 16 + h_col;
      const float fv = tanhf(f_acc[nt][e]);
      const float av = tanhf(a_acc[nt][e]);
      const int64_t mi = m_gate_off + t_off + h;
      const float val = (1.0f - fv) * x_gate[t_off + h] + av * m_all[mi];
      if constexpr (kOutBf16) {
        static_cast<uint16_t*>(out_all)[mi] = r4dx::core::FloatToBf16(val);
      } else {
        static_cast<float*>(out_all)[mi] = val;
      }
    }
  }
}

__global__ __launch_bounds__(128) void MsgApplyBf16WVec4Kernel(
    const float* __restrict__ x, int64_t x_stride, const float* __restrict__ m_all, const void* __restrict__ g_all,
    int g_bf16, Ptr3U16 forget, Ptr3U16 gain, float* __restrict__ out_all, int T, int H, int R) {
  __shared__ alignas(16) float s_g[4][256];
  const int gate = static_cast<int>(blockIdx.z);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int t_cnt = (T - t0 < 4) ? (T - t0) : 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t g_gate_off = static_cast<int64_t>(gate) * T * R;
  for (int ti = 0; ti < t_cnt; ++ti) {
    const int64_t gr = g_gate_off + static_cast<int64_t>(t0 + ti) * R;
    for (int r = tid; r < R; r += 128) s_g[ti][r] = LoadF(g_all, gr + r, g_bf16);
  }
  __syncthreads();
  const int sub = tid >> 4;
  const int lane16 = tid & 15;
  const int h = static_cast<int>(blockIdx.x) * 8 + sub;
  if (h >= H) return;

  const int R4 = R >> 2;
  const uint2* fg2 = reinterpret_cast<const uint2*>(forget.p[gate] + static_cast<int64_t>(h) * R);
  const uint2* gn2 = reinterpret_cast<const uint2*>(gain.p[gate] + static_cast<int64_t>(h) * R);
  float f_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int r4 = lane16; r4 < R4; r4 += 16) {
    float fw0, fw1, fw2, fw3, gw0, gw1, gw2, gw3;
    Unpack4Bf16(fg2[r4], fw0, fw1, fw2, fw3);
    Unpack4Bf16(gn2[r4], gw0, gw1, gw2, gw3);
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
      if (ti < t_cnt) {
        const float4 gv = reinterpret_cast<const float4*>(s_g[ti])[r4];
        f_acc[ti] += gv.x * fw0; f_acc[ti] += gv.y * fw1; f_acc[ti] += gv.z * fw2; f_acc[ti] += gv.w * fw3;
        a_acc[ti] += gv.x * gw0; a_acc[ti] += gv.y * gw1; a_acc[ti] += gv.z * gw2; a_acc[ti] += gv.w * gw3;
      }
    }
  }
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    if (ti < t_cnt) {
      f_acc[ti] = HalfWaveSum(f_acc[ti]);
      a_acc[ti] = HalfWaveSum(a_acc[ti]);
    }
  }
  if (lane16 == 0) {
    const float* x_gate = x + static_cast<int64_t>(gate) * x_stride;
    const int64_t m_gate_off = static_cast<int64_t>(gate) * T * H;
    for (int ti = 0; ti < t_cnt; ++ti) {
      const float fv = tanhf(f_acc[ti]);
      const float av = tanhf(a_acc[ti]);
      const float xv = x_gate[static_cast<int64_t>(t0 + ti) * H + h];
      const int64_t mi = m_gate_off + static_cast<int64_t>(t0 + ti) * H + h;
      out_all[mi] = (1.0f - fv) * xv + av * m_all[mi];
    }
  }
}

__global__ __launch_bounds__(128) void MsgApplyBf16WKernel(
    const float* __restrict__ x, int64_t x_stride, const float* __restrict__ m_all, const void* __restrict__ g_all,
    int g_bf16, Ptr3U16 forget, Ptr3U16 gain, float* __restrict__ out_all, int T, int H, int R) {
  __shared__ float s_g[4][256];
  const int gate = static_cast<int>(blockIdx.z);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int t_cnt = (T - t0 < 4) ? (T - t0) : 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + wave;

  const int64_t g_gate_off = static_cast<int64_t>(gate) * T * R;
  for (int ti = 0; ti < t_cnt; ++ti) {
    const int64_t gr = g_gate_off + static_cast<int64_t>(t0 + ti) * R;
    for (int r = tid; r < R; r += 128) {
      s_g[ti][r] = LoadF(g_all, gr + r, g_bf16);
    }
  }
  __syncthreads();
  if (h >= H) return;

  const uint16_t* fg_row = forget.p[gate] + static_cast<int64_t>(h) * R;
  const uint16_t* gn_row = gain.p[gate] + static_cast<int64_t>(h) * R;
  float f_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int r = lane; r < R; r += 32) {
    const float fw = r4dx::core::Bf16ToFloat(fg_row[r]);
    const float gw = r4dx::core::Bf16ToFloat(gn_row[r]);
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
      if (ti < t_cnt) {
        const float gv = s_g[ti][r];
        f_acc[ti] += gv * fw;
        a_acc[ti] += gv * gw;
      }
    }
  }
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    if (ti < t_cnt) {
      f_acc[ti] = WaveSum(f_acc[ti]);
      a_acc[ti] = WaveSum(a_acc[ti]);
    }
  }
  if (lane == 0) {
    const float* x_gate = x + static_cast<int64_t>(gate) * x_stride;
    const int64_t m_gate_off = static_cast<int64_t>(gate) * T * H;
    for (int ti = 0; ti < t_cnt; ++ti) {
      const float fv = tanhf(f_acc[ti]);
      const float av = tanhf(a_acc[ti]);
      const float xv = x_gate[static_cast<int64_t>(t0 + ti) * H + h];
      const int64_t mi = m_gate_off + static_cast<int64_t>(t0 + ti) * H + h;
      out_all[mi] = (1.0f - fv) * xv + av * m_all[mi];
    }
  }
}

__global__ __launch_bounds__(256) void RouterFusedKernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ gate_w, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ w, int H, int E, int top_k, float route_scale,
    int64_t x_row_stride, float* __restrict__ logits_out) {
  extern __shared__ uint8_t smem_raw[];
  uint16_t* s_x = reinterpret_cast<uint16_t*>(smem_raw);
  const int sig_bytes = ((H * 2 + 15) & ~15);
  float* s_sig = reinterpret_cast<float*>(smem_raw + sig_bytes);
  float* s_score = s_sig + E;
  float* s_sel_w = s_score + E;

  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* xr = x + static_cast<int64_t>(t) * x_row_stride;
  for (int h = tid; h < H; h += 256) s_x[h] = xr[h];
  __syncthreads();

  const bool vec8 = ((H & 7) == 0) && ((reinterpret_cast<uintptr_t>(gate_w) & 15) == 0);
  for (int e = wave; e < E; e += 8) {
    const uint16_t* wr = gate_w + static_cast<int64_t>(e) * H;
    float dot = 0.0f;
    if (vec8) {
      const uint4* x4 = reinterpret_cast<const uint4*>(s_x);
      const uint4* w4 = reinterpret_cast<const uint4*>(wr);
      const int n4 = H >> 3;
      for (int i = lane; i < n4; i += 32) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        float a0, a1, a2, a3, b0, b1, b2, b3;
        Unpack4Bf16(make_uint2(xv.x, xv.y), a0, a1, a2, a3);
        Unpack4Bf16(make_uint2(wv.x, wv.y), b0, b1, b2, b3);
        dot += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
        Unpack4Bf16(make_uint2(xv.z, xv.w), a0, a1, a2, a3);
        Unpack4Bf16(make_uint2(wv.z, wv.w), b0, b1, b2, b3);
        dot += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
      }
    } else {
      for (int h = lane; h < H; h += 32) {
        dot += r4dx::core::Bf16ToFloat(s_x[h]) * r4dx::core::Bf16ToFloat(wr[h]);
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      if (logits_out != nullptr) logits_out[static_cast<int64_t>(t) * E + e] = dot;
      const float s = SigmoidF(dot);
      s_sig[e] = s;
      s_score[e] = s + (bias != nullptr ? bias[e] : 0.0f);
    }
  }
  __syncthreads();

  if (wave == 0) {
    float local_sc[8];
    uint32_t used = 0u;
    for (int c = 0; c < 8; ++c) {
      const int e = lane + 32 * c;
      local_sc[c] = (e < E) ? s_score[e] : -INFINITY;
    }
    float sum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
      for (int c = 0; c < 8; ++c) {
        if ((used & (1u << c)) != 0u) continue;
        const int e = lane + 32 * c;
        if (e < E) {
          const float v = local_sc[c];
          if (v > bv || (v == bv && e < bi)) {
            bv = v;
            bi = e;
          }
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        ids[static_cast<int64_t>(t) * top_k + slot] = bi;
        const float sw = s_sig[bi];
        s_sel_w[slot] = sw;
        sum += sw;
      }
      if ((bi & 31) == lane) used |= (1u << (bi >> 5));
    }
    sum = __shfl(sum, 0, 32);
    if (lane < top_k) {
      w[static_cast<int64_t>(t) * top_k + lane] = s_sel_w[lane] / (sum + 1e-20f) * route_scale;
    }
  }
}

__global__ __launch_bounds__(32) void DenseSinkKvConvKernel(
    const uint16_t* __restrict__ xq, const uint16_t* __restrict__ xk, const uint16_t* __restrict__ xv,
    const uint16_t* __restrict__ w_sink, const uint16_t* __restrict__ w_k, const uint16_t* __restrict__ w_v,
    float* __restrict__ out_sink, float* __restrict__ out_dk, float* __restrict__ out_dv,
    int N_sink, int N_kv, int K) {
  const int n = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int z = static_cast<int>(blockIdx.z);
  const int lane = threadIdx.x;
  const int N = (z == 0) ? N_sink : N_kv;
  if (n >= N) return;
  const uint16_t* x = (z == 0) ? xq : ((z == 1) ? xk : xv);
  const uint16_t* w = (z == 0) ? w_sink : ((z == 1) ? w_k : w_v);
  float* out = (z == 0) ? out_sink : ((z == 1) ? out_dk : out_dv);
  const uint16_t* xr = x + static_cast<int64_t>(m) * K;
  const uint16_t* wr = w + static_cast<int64_t>(n) * K;
  float a = 0.0f;
  if ((K & 7) == 0 && ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(wr) & 15) == 0)) {
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    const int n4 = K >> 3;
    for (int i = lane; i < n4; i += 32) {
      const uint4 xv_v = x4[i], wv_v = w4[i];
      float a0, a1, a2, a3, b0, b1, b2, b3;
      Unpack4Bf16(make_uint2(xv_v.x, xv_v.y), a0, a1, a2, a3);
      Unpack4Bf16(make_uint2(wv_v.x, wv_v.y), b0, b1, b2, b3);
      a += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
      Unpack4Bf16(make_uint2(xv_v.z, xv_v.w), a0, a1, a2, a3);
      Unpack4Bf16(make_uint2(wv_v.z, wv_v.w), b0, b1, b2, b3);
      a += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      a += r4dx::core::Bf16ToFloat(xr[k]) * r4dx::core::Bf16ToFloat(wr[k]);
    }
  }
  a = WaveSum(a);
  if (lane == 0) out[static_cast<int64_t>(m) * N + n] = a;
}

__global__ __launch_bounds__(32) void QuantizePackMxfp8Bf16Kernel(
    const uint16_t* __restrict__ src, uint4* __restrict__ wq_u4, uint8_t* __restrict__ ws, int K) {
  const int kb = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int kblocks = K >> 5;
  const int r16 = lane & 15;
  const int half = lane >> 4;
  const int row = t * 16 + r16;
  const uint16_t* row_ptr = src + static_cast<int64_t>(row) * K + kb * 32 + 4 * half;

  float v[16];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t* p = row_ptr + j * 8;
    float f0 = r4dx::core::Bf16ToFloat(p[0]);
    float f1 = r4dx::core::Bf16ToFloat(p[1]);
    float f2 = r4dx::core::Bf16ToFloat(p[2]);
    float f3 = r4dx::core::Bf16ToFloat(p[3]);
    v[j * 4 + 0] = f0;
    v[j * 4 + 1] = f1;
    v[j * 4 + 2] = f2;
    v[j * 4 + 3] = f3;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
  }
  amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
  int e = -127;
  if (amax > 0.0f) {
    const double da = static_cast<double>(amax);
    e = static_cast<int>(ceil(log2(da / 448.0)));
    while (e < 127 && ldexp(448.0, e) < da) ++e;
    while (e > -127 && ldexp(448.0, e - 1) >= da) --e;
    if (e < -127) e = -127;
    if (e > 127) e = 127;
  }
  const float inv_s = ldexpf(1.0f, -e);
  uint32_t dw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t b0 = FloatToFp8E4m3Fn(v[j * 4 + 0] * inv_s);
    const uint32_t b1 = FloatToFp8E4m3Fn(v[j * 4 + 1] * inv_s);
    const uint32_t b2 = FloatToFp8E4m3Fn(v[j * 4 + 2] * inv_s);
    const uint32_t b3 = FloatToFp8E4m3Fn(v[j * 4 + 3] * inv_s);
    dw[j] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  const int64_t tile_blk = static_cast<int64_t>(t) * kblocks + kb;
  wq_u4[tile_blk * 32 + lane] = make_uint4(dw[0], dw[1], dw[2], dw[3]);
  if (lane < 16) {
    ws[tile_blk * 16 + lane] = static_cast<uint8_t>(e + 127);
  }
}

__global__ __launch_bounds__(256) void KvPagedToFp8ScaledKernel(
    const uint16_t* __restrict__ kv_bf16, const int32_t* __restrict__ block_table, int block_size,
    int64_t kv_block_stride, int64_t kv_head_stride, int k_begin, int k_end, int kv_heads,
    uint8_t* __restrict__ kv_fp8_out, float* __restrict__ kv_scale_out) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int k = k_begin + static_cast<int>(blockIdx.y) * 8 + wave;
  if (kvh >= kv_heads || k >= k_end) return;

  const int64_t base = static_cast<int64_t>(block_table[k / block_size]) * kv_block_stride +
                       static_cast<int64_t>(kvh) * kv_head_stride +
                       static_cast<int64_t>(k % block_size) * 256;
  const uint2 kv_k = *reinterpret_cast<const uint2*>(kv_bf16 + base + lane * 4);
  const uint2 kv_v = *reinterpret_cast<const uint2*>(kv_bf16 + base + 128 + lane * 4);
  const float kf0 = Bf16LoF(kv_k.x), kf1 = Bf16HiF(kv_k.x);
  const float kf2 = Bf16LoF(kv_k.y), kf3 = Bf16HiF(kv_k.y);
  const float vf0 = Bf16LoF(kv_v.x), vf1 = Bf16HiF(kv_v.x);
  const float vf2 = Bf16LoF(kv_v.y), vf3 = Bf16HiF(kv_v.y);
  const float k_max = WaveMax(fmaxf(fmaxf(fabsf(kf0), fabsf(kf1)), fmaxf(fabsf(kf2), fabsf(kf3))));
  const float v_max = WaveMax(fmaxf(fmaxf(fabsf(vf0), fabsf(vf1)), fmaxf(fabsf(vf2), fabsf(vf3))));
  const float k_sc = fmaxf(k_max, 1e-6f) * (1.0f / 256.0f);
  const float v_sc = fmaxf(v_max, 1e-6f) * (1.0f / 256.0f);
  const float k_inv = 1.0f / k_sc, v_inv = 1.0f / v_sc;

  const int ks = k - k_begin;
  const int64_t dst_base = (static_cast<int64_t>(ks) * kv_heads + kvh) * 256;
  *reinterpret_cast<uint32_t*>(kv_fp8_out + dst_base + lane * 4) =
      Pack4Fp8Hw(kf0 * k_inv, kf1 * k_inv, kf2 * k_inv, kf3 * k_inv);
  *reinterpret_cast<uint32_t*>(kv_fp8_out + dst_base + 128 + lane * 4) =
      Pack4Fp8Hw(vf0 * v_inv, vf1 * v_inv, vf2 * v_inv, vf3 * v_inv);
  if (lane == 0) {
    reinterpret_cast<float2*>(kv_scale_out)[static_cast<int64_t>(ks) * kv_heads + kvh] = make_float2(k_sc, v_sc);
  }
}

__global__ __launch_bounds__(256) void KvFp8PagedToFlatKernel(
    const uint8_t* __restrict__ kv_fp8, const int32_t* __restrict__ block_table, int block_size,
    int64_t kv_block_stride, int64_t kv_head_stride, int k_begin, int k_end, int kv_heads,
    int kv_identity_table, uint8_t* __restrict__ kv_fp8_out) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int k = k_begin + static_cast<int>(blockIdx.y) * 8 + wave;
  if (kvh >= kv_heads || k >= k_end) return;

  const int blk_idx = (block_size == 16) ? (k >> 4) : (k / block_size);
  const int slot = (block_size == 16) ? (k & 15) : (k % block_size);
  const int blk_id = kv_identity_table ? blk_idx : block_table[blk_idx];
  const int64_t base = static_cast<int64_t>(blk_id) * kv_block_stride +
                       static_cast<int64_t>(kvh) * kv_head_stride +
                       static_cast<int64_t>(slot) * 256;
  const uint2 v = *reinterpret_cast<const uint2*>(kv_fp8 + base + lane * 8);
  const int64_t dst_base = (static_cast<int64_t>(k - k_begin) * kv_heads + kvh) * 256;
  *reinterpret_cast<uint2*>(kv_fp8_out + dst_base + lane * 8) = v;
}

__global__ __launch_bounds__(kThreads) void SigmoidGateMulStridedFp8Kernel(
    const uint16_t* __restrict__ o, const uint16_t* __restrict__ g, int64_t g_row_stride,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_scale, int row_n) {
  __shared__ float red[kWaves];
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const uint16_t* orow = o + t * row_n;
  const uint16_t* grow = g + t * g_row_stride;
  uint8_t* drow = out_fp8 + t * row_n;

  if (row_n <= 4096 && (row_n & 3) == 0 && (g_row_stride & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(o) & 7) == 0 && (reinterpret_cast<uintptr_t>(g) & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(out_fp8) & 3) == 0) {
    const int N4 = row_n >> 2;
    const uint2* o2 = reinterpret_cast<const uint2*>(orow);
    const uint2* g2 = reinterpret_cast<const uint2*>(grow);
    float4 vals[4];
    float lmax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n4 = threadIdx.x + k * kThreads;
      if (n4 < N4) {
        const uint2 ov = o2[n4];
        const uint2 gv = g2[n4];
        const float4 y = make_float4(Bf16LoF(ov.x) * SigmoidF(Bf16LoF(gv.x)),
                                     Bf16HiF(ov.x) * SigmoidF(Bf16HiF(gv.x)),
                                     Bf16LoF(ov.y) * SigmoidF(Bf16LoF(gv.y)),
                                     Bf16HiF(ov.y) * SigmoidF(Bf16HiF(gv.y)));
        vals[k] = y;
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
      }
    }
    const float rmax = BlockMax(lmax, red);
    const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) out_scale[t] = sc;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n4 = threadIdx.x + k * kThreads;
      if (n4 < N4) {
        reinterpret_cast<uint32_t*>(drow)[n4] =
            Pack4Fp8Hw(vals[k].x * inv, vals[k].y * inv, vals[k].z * inv, vals[k].w * inv);
      }
    }
    return;
  }

  float lmax = 0.0f;
  for (int c = threadIdx.x; c < row_n; c += kThreads) {
    const float y = r4dx::core::Bf16ToFloat(orow[c]) * SigmoidF(r4dx::core::Bf16ToFloat(grow[c]));
    lmax = fmaxf(lmax, fabsf(y));
  }
  const float rmax = BlockMax(lmax, red);
  const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
  const float inv = 1.0f / sc;
  if (threadIdx.x == 0) out_scale[t] = sc;
  for (int c = threadIdx.x; c < row_n; c += kThreads) {
    const float y = r4dx::core::Bf16ToFloat(orow[c]) * SigmoidF(r4dx::core::Bf16ToFloat(grow[c]));
    drow[c] = Pack1Fp8Hw(y * inv);
  }
}

}  // namespace

extern "C" {

void r4dx_inkling2_softcap_argmax_rows_bf16(int64_t logits_bf16, int64_t row_stride, int rows, int n,
                                            float softcap, int64_t ws, int64_t out_pairs_or_idx,
                                            int write_pair, int64_t stream) {
  const char* fn = "r4dx_inkling2_softcap_argmax_rows_bf16";
  if (rows <= 0) return;
  if (out_pairs_or_idx == 0) Fail(fn, "null output");
  hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
  if (n <= 0) {
    hipLaunchKernelGGL(SoftcapArgmaxSentinelKernel, dim3(static_cast<unsigned>(rows)), dim3(1), 0, sr,
                       reinterpret_cast<int32_t*>(out_pairs_or_idx), rows, write_pair);
    CheckLaunch(fn);
    return;
  }
  if (logits_bf16 == 0 || ws == 0 || row_stride < n) Fail(fn, "invalid arguments");
  const int nblocks = std::min<int>(kSoftcapArgmaxBlocks, (n + 511) / 512 < 1 ? 1 : (n + 511) / 512);
  float* part_val = reinterpret_cast<float*>(ws);
  int32_t* part_idx =
      reinterpret_cast<int32_t*>(ws + static_cast<int64_t>(rows) * kSoftcapArgmaxBlocks * sizeof(float));
  hipLaunchKernelGGL(SoftcapArgmaxPartKernel, dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, sr, reinterpret_cast<const uint16_t*>(logits_bf16), row_stride, n,
                     part_val, part_idx, nblocks);
  CheckLaunch(fn);
  hipLaunchKernelGGL(SoftcapArgmaxFinalKernel, dim3(static_cast<unsigned>(rows)), dim3(128), 0, sr, part_val,
                     part_idx, nblocks, softcap, reinterpret_cast<int32_t*>(out_pairs_or_idx), write_pair);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_markov_step_bf16(int64_t markov_w1_dev, int64_t prev_tok_dev, int64_t vocab_size,
                                           int64_t state_in, int64_t head_proj_f32, int64_t frnn_proj_f32,
                                           int64_t w_rnn2r, int64_t rnn_bias, int64_t state_out,
                                           int64_t latent_out, int R, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_markov_step_bf16";
  if (R <= 0) return;
  if (markov_w1_dev == 0 || prev_tok_dev == 0 || vocab_size < 1 || state_in == 0 || w_rnn2r == 0 || state_out == 0 ||
      latent_out == 0)
    Fail(fn, "invalid args");
  hipLaunchKernelGGL(DsparkMarkovStepKernel, dim3(static_cast<unsigned>(R)), dim3(96), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(markov_w1_dev),
                     reinterpret_cast<const int32_t*>(prev_tok_dev), vocab_size,
                     reinterpret_cast<const uint16_t*>(state_in), reinterpret_cast<const float*>(head_proj_f32),
                     reinterpret_cast<const float*>(frnn_proj_f32), reinterpret_cast<const uint16_t*>(w_rnn2r),
                     reinterpret_cast<const uint16_t*>(rnn_bias), reinterpret_cast<uint16_t*>(state_out),
                     reinterpret_cast<uint16_t*>(latent_out), R);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_mix4_rmsnorm_bf16(int64_t tap0, int64_t tap1, int64_t tap2, int64_t tap3,
                                            const float* coeffs_16, const int64_t* weights_4,
                                            const int64_t* outs_4, int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_mix4_rmsnorm_bf16";
  if (T <= 0) return;
  if (tap0 == 0 || tap1 == 0 || tap2 == 0 || tap3 == 0 || coeffs_16 == nullptr || weights_4 == nullptr ||
      outs_4 == nullptr || H < 1)
    Fail(fn, "null pointer or H < 1");
  DsparkMix4Args args{};
  for (int l = 0; l < 4; ++l) {
    if (weights_4[l] == 0 || outs_4[l] == 0) Fail(fn, "null layer pointer");
    for (int k = 0; k < 4; ++k) args.c[l][k] = coeffs_16[l * 4 + k];
    args.w[l] = reinterpret_cast<const uint16_t*>(weights_4[l]);
    args.out[l] = reinterpret_cast<uint16_t*>(outs_4[l]);
  }
  hipLaunchKernelGGL(DsparkMix4RmsNormKernel, dim3(static_cast<unsigned>(T), 4u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(tap0),
                     reinterpret_cast<const uint16_t*>(tap1), reinterpret_cast<const uint16_t*>(tap2),
                     reinterpret_cast<const uint16_t*>(tap3), args, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_ctx_kv_write(const R4dxInkling2DsparkCtxKvArgs* a, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_ctx_kv_write";
  if (a == nullptr || a->n_layers <= 0 || a->T <= 0 || a->kv_heads <= 0) return;
  if (a->n_layers > 4 || a->head_dim != 128) Fail(fn, "invalid dimensions");
  for (int l = 0; l < a->n_layers; ++l) {
    if (a->slots[l] <= 0 || a->kv_in[l] == 0 || a->k_store[l] == 0 || a->v_store[l] == 0)
      Fail(fn, "invalid layer args");
  }
  hipLaunchKernelGGL(DsparkCtxKvWriteMultiKernel,
                     dim3(static_cast<unsigned>(a->kv_heads), static_cast<unsigned>(a->T),
                          static_cast<unsigned>(2 * a->n_layers)),
                     dim3(64), 0, reinterpret_cast<hipStream_t>(stream), *a);
  CheckLaunch(fn);
}

void r4dx_inkling2_sigmoid_gate_mul_strided_bf16(int64_t o, int64_t g, int64_t g_row_stride, int64_t out,
                                                 int T, int row_n, int64_t stream) {
  const char* fn = "r4dx_inkling2_sigmoid_gate_mul_strided_bf16";
  if (T <= 0 || row_n <= 0) return;
  if (o == 0 || g == 0 || out == 0 || g_row_stride < row_n) Fail(fn, "invalid arguments");
  hipLaunchKernelGGL(SigmoidGateMulStridedKernel,
                     dim3(static_cast<unsigned>((row_n + kThreads - 1) / kThreads), static_cast<unsigned>(T)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(o),
                     reinterpret_cast<const uint16_t*>(g), g_row_stride, reinterpret_cast<uint16_t*>(out), T, row_n);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_static_pair_strided_hist_f32(int64_t x_k, int64_t xk_row_stride, int64_t x_v,
                                                      int64_t xv_row_stride, int x_bf16, int64_t w_k, int64_t w_v,
                                                      int64_t state_k, int64_t state_v, int64_t out_k, int64_t out_v,
                                                      int64_t hist_k, int64_t hist_v, int T, int C, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_static_pair_strided_hist_f32";
  if (T <= 0 || C <= 0) return;
  if (x_k == 0 || x_v == 0 || w_k == 0 || w_v == 0 || state_k == 0 || state_v == 0 || out_k == 0 || out_v == 0 ||
      xk_row_stride < C || xv_row_stride < C)
    Fail(fn, "invalid arguments");
  if (T >= 32) {
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(SconvStaticPairPrefillKernel, dim3(static_cast<unsigned>(T), 2u), dim3(kThreads), 0, sr,
                       reinterpret_cast<const void*>(x_k), xk_row_stride, reinterpret_cast<const void*>(x_v),
                       xv_row_stride, x_bf16, reinterpret_cast<const float*>(w_k), reinterpret_cast<const float*>(w_v),
                       reinterpret_cast<const float*>(state_k), reinterpret_cast<const float*>(state_v),
                       reinterpret_cast<float*>(out_k), reinterpret_cast<float*>(out_v),
                       reinterpret_cast<float*>(hist_k), reinterpret_cast<float*>(hist_v), T, C);
    CheckLaunch(fn);
    hipLaunchKernelGGL(SconvPairStateUpdateKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads), 2u),
                       dim3(kThreads), 0, sr, reinterpret_cast<const void*>(x_k), xk_row_stride,
                       reinterpret_cast<const void*>(x_v), xv_row_stride, x_bf16,
                       reinterpret_cast<float*>(state_k), reinterpret_cast<float*>(state_v), T, C);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(SconvStaticPairStridedKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads), 2u),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x_k),
                     xk_row_stride, reinterpret_cast<const void*>(x_v), xv_row_stride, x_bf16,
                     reinterpret_cast<const float*>(w_k), reinterpret_cast<const float*>(w_v),
                     reinterpret_cast<float*>(state_k), reinterpret_cast<float*>(state_v),
                     reinterpret_cast<float*>(out_k), reinterpret_cast<float*>(out_v),
                     reinterpret_cast<float*>(hist_k), reinterpret_cast<float*>(hist_v), T, C);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_dynamic_strided_hist_f32(int64_t x, int64_t x_row_stride, int x_bf16, int64_t dyn,
                                                  int dyn_bf16, int64_t static_w, int64_t state, int64_t out,
                                                  int64_t hist, int T, int C, int heads, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_dynamic_strided_hist_f32";
  if (T <= 0 || C <= 0) return;
  if (x == 0 || dyn == 0 || static_w == 0 || state == 0 || out == 0 || heads < 1 || (C % heads) != 0 ||
      x_row_stride < C)
    Fail(fn, "invalid arguments");
  if (T >= 32) {
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(SconvDynamicPrefillKernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0, sr,
                       reinterpret_cast<const void*>(x), x_row_stride, x_bf16, reinterpret_cast<const void*>(dyn),
                       dyn_bf16, reinterpret_cast<const float*>(static_w), reinterpret_cast<const float*>(state),
                       reinterpret_cast<float*>(out), reinterpret_cast<float*>(hist), T, C, heads);
    CheckLaunch(fn);
    hipLaunchKernelGGL(SconvStateUpdateKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, sr, reinterpret_cast<const void*>(x), x_row_stride, x_bf16,
                       reinterpret_cast<float*>(state), T, C);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(SconvDynamicStridedKernel, dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x),
                     x_row_stride, x_bf16, reinterpret_cast<const void*>(dyn), dyn_bf16,
                     reinterpret_cast<const float*>(static_w), reinterpret_cast<float*>(state),
                     reinterpret_cast<float*>(out), reinterpret_cast<float*>(hist), T, C, heads);
  CheckLaunch(fn);
}

void r4dx_inkling2_msg_gate_apply_bf16w_f32(int64_t x, int64_t m, int64_t g, int g_bf16, int64_t forget_bf16,
                                            int64_t gain_bf16, int64_t out, int T, int H, int R, int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_apply_bf16w_f32";
  if (T <= 0) return;
  if (x == 0 || m == 0 || g == 0 || forget_bf16 == 0 || gain_bf16 == 0 || out == 0 || H < 1 || R < 1 || R > 256)
    Fail(fn, "invalid arguments");
  Ptr3U16 fg{{reinterpret_cast<const uint16_t*>(forget_bf16), nullptr, nullptr}};
  Ptr3U16 gn{{reinterpret_cast<const uint16_t*>(gain_bf16), nullptr, nullptr}};
  if (T >= 16 && (H % 16) == 0 && (R % 16) == 0 && R <= 64 && ((forget_bf16 | gain_bf16) & 7) == 0) {
    const unsigned gy = static_cast<unsigned>((T + 63) / 64);
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    if ((H % 64) == 0) {
      hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<4, false, false>), dim3(static_cast<unsigned>(H / 64), gy, 1u),
                         dim3(128), 0, sr, reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                         reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16, fg, gn,
                         reinterpret_cast<void*>(out), T, H, R);
    } else if ((H % 32) == 0) {
      hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<2, false, false>), dim3(static_cast<unsigned>(H / 32), gy, 1u),
                         dim3(128), 0, sr, reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                         reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16, fg, gn,
                         reinterpret_cast<void*>(out), T, H, R);
    } else {
      hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<1, false, false>), dim3(static_cast<unsigned>(H / 16), gy, 1u),
                         dim3(128), 0, sr, reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                         reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16, fg, gn,
                         reinterpret_cast<void*>(out), T, H, R);
    }
    CheckLaunch(fn);
    return;
  }
  if ((R & 3) == 0 && ((forget_bf16 | gain_bf16) & 7) == 0) {
    hipLaunchKernelGGL(MsgApplyBf16WVec4Kernel,
                       dim3(static_cast<unsigned>((H + 7) / 8), static_cast<unsigned>((T + 3) / 4), 1u), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                       reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16, fg, gn,
                       reinterpret_cast<float*>(out), T, H, R);
  } else {
    hipLaunchKernelGGL(MsgApplyBf16WKernel,
                       dim3(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>((T + 3) / 4), 1u), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                       reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), g_bf16, fg, gn,
                       reinterpret_cast<float*>(out), T, H, R);
  }
  CheckLaunch(fn);
}

void r4dx_inkling2_msg_gate_apply3_bf16w_f32(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t g_all,
                                             int64_t forget0, int64_t forget1, int64_t forget2, int64_t gain0,
                                             int64_t gain1, int64_t gain2, int64_t out_all, int T, int H, int R,
                                             int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_apply3_bf16w_f32";
  if (T <= 0) return;
  if (x == 0 || m_all == 0 || g_all == 0 || forget0 == 0 || forget1 == 0 || forget2 == 0 || gain0 == 0 || gain1 == 0 ||
      gain2 == 0 || out_all == 0 || H < 1 || R < 1 || R > 256)
    Fail(fn, "invalid arguments");
  Ptr3U16 fg{{reinterpret_cast<const uint16_t*>(forget0), reinterpret_cast<const uint16_t*>(forget1),
              reinterpret_cast<const uint16_t*>(forget2)}};
  Ptr3U16 gn{{reinterpret_cast<const uint16_t*>(gain0), reinterpret_cast<const uint16_t*>(gain1),
              reinterpret_cast<const uint16_t*>(gain2)}};
  if (T >= 16 && (H % 16) == 0 && (R % 16) == 0 && R <= 64 &&
      ((forget0 | forget1 | forget2 | gain0 | gain1 | gain2) & 7) == 0) {
    const unsigned gy = static_cast<unsigned>((T + 63) / 64);
    hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
    if ((H % 64) == 0) {
      hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<4, false, false>), dim3(static_cast<unsigned>(H / 64), gy, 3u),
                         dim3(128), 0, sr, reinterpret_cast<const float*>(x), x_gate_stride,
                         reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                         reinterpret_cast<void*>(out_all), T, H, R);
    } else if ((H % 32) == 0) {
      hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<2, false, false>), dim3(static_cast<unsigned>(H / 32), gy, 3u),
                         dim3(128), 0, sr, reinterpret_cast<const float*>(x), x_gate_stride,
                         reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                         reinterpret_cast<void*>(out_all), T, H, R);
    } else {
      hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<1, false, false>), dim3(static_cast<unsigned>(H / 16), gy, 3u),
                         dim3(128), 0, sr, reinterpret_cast<const float*>(x), x_gate_stride,
                         reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                         reinterpret_cast<void*>(out_all), T, H, R);
    }
    CheckLaunch(fn);
    return;
  }
  if ((R & 3) == 0 && ((forget0 | forget1 | forget2 | gain0 | gain1 | gain2) & 7) == 0) {
    hipLaunchKernelGGL(MsgApplyBf16WVec4Kernel,
                       dim3(static_cast<unsigned>((H + 7) / 8), static_cast<unsigned>((T + 3) / 4), 3u), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x), x_gate_stride,
                       reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                       reinterpret_cast<float*>(out_all), T, H, R);
  } else {
    hipLaunchKernelGGL(MsgApplyBf16WKernel,
                       dim3(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>((T + 3) / 4), 3u), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(x), x_gate_stride,
                       reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                       reinterpret_cast<float*>(out_all), T, H, R);
  }
  CheckLaunch(fn);
}

void r4dx_inkling2_router_fused_f32(int64_t x, int64_t gate_w, int64_t bias, int64_t ids, int64_t w, int T, int H,
                                    int E, int top_k, float route_scale, int64_t x_row_stride, int64_t logits_out,
                                    int64_t stream) {
  const char* fn = "r4dx_inkling2_router_fused_f32";
  if (T <= 0) return;
  if (x == 0 || gate_w == 0 || ids == 0 || w == 0 || E < 1 || E > kMaxExperts || top_k < 1 || top_k > kMaxTopK ||
      top_k > E || H < 1 || H > 8192 || x_row_stride < H)
    Fail(fn, "invalid arguments");
  const size_t smem = static_cast<size_t>((H * 2 + 15) & ~15) +
                      static_cast<size_t>(2 * E + top_k) * sizeof(float);
  if (T <= 8 && smem <= 48 * 1024) {
    hipLaunchKernelGGL(RouterFusedKernel, dim3(static_cast<unsigned>(T)), dim3(256), smem,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x),
                       reinterpret_cast<const uint16_t*>(gate_w), reinterpret_cast<const float*>(bias),
                       reinterpret_cast<int32_t*>(ids), reinterpret_cast<float*>(w), H, E, top_k, route_scale,
                       x_row_stride, reinterpret_cast<float*>(logits_out));
    CheckLaunch(fn);
    return;
  }
  r4dx_inkling2_router_f32(x, gate_w, bias, ids, w, T, H, E, top_k, route_scale, x_row_stride, logits_out, stream);
}

void r4dx_inkling2_dense_sink_kvconv_bf16(int64_t xq, int64_t xk, int64_t xv, int64_t w_sink, int64_t w_k,
                                          int64_t w_v, int64_t out_sink, int64_t out_dk, int64_t out_dv, int M,
                                          int N_sink, int N_kv, int K, int64_t stream) {
  const char* fn = "r4dx_inkling2_dense_sink_kvconv_bf16";
  if (M <= 0 || (N_sink <= 0 && N_kv <= 0)) return;
  if (xq == 0 || xk == 0 || xv == 0 || w_sink == 0 || w_k == 0 || w_v == 0 || out_sink == 0 || out_dk == 0 ||
      out_dv == 0 || K < 1)
    Fail(fn, "invalid arguments");
  if (M <= 16) {
    const int n_max = N_sink > N_kv ? N_sink : N_kv;
    hipLaunchKernelGGL(DenseSinkKvConvKernel,
                       dim3(static_cast<unsigned>(n_max), static_cast<unsigned>(M), 3u), dim3(32), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(xq),
                       reinterpret_cast<const uint16_t*>(xk), reinterpret_cast<const uint16_t*>(xv),
                       reinterpret_cast<const uint16_t*>(w_sink), reinterpret_cast<const uint16_t*>(w_k),
                       reinterpret_cast<const uint16_t*>(w_v), reinterpret_cast<float*>(out_sink),
                       reinterpret_cast<float*>(out_dk), reinterpret_cast<float*>(out_dv), N_sink, N_kv, K);
    CheckLaunch(fn);
    return;
  }
  r4dx_inkling2_dense_bf16(xq, K, w_sink, out_sink, 0, N_sink, M, N_sink, K, stream);
  r4dx_inkling2_dense_bf16(xk, K, w_k, out_dk, 0, N_kv, M, N_kv, K, stream);
  r4dx_inkling2_dense_bf16(xv, K, w_v, out_dv, 0, N_kv, M, N_kv, K, stream);
}

void r4dx_inkling2_quantize_pack_mxfp8_bf16(int64_t src_bf16, int64_t wq_u8, int64_t ws_u8, int N, int K,
                                            int64_t stream) {
  const char* fn = "r4dx_inkling2_quantize_pack_mxfp8_bf16";
  if (N <= 0 || K <= 0) return;
  if (src_bf16 == 0 || wq_u8 == 0 || ws_u8 == 0 || (N % 16) != 0 || (K % 32) != 0) Fail(fn, "invalid arguments");
  const int ntiles = N / 16;
  const int kblocks = K / 32;
  hipLaunchKernelGGL(QuantizePackMxfp8Bf16Kernel,
                     dim3(static_cast<unsigned>(kblocks), static_cast<unsigned>(ntiles)), dim3(32), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(src_bf16),
                     reinterpret_cast<uint4*>(wq_u8), reinterpret_cast<uint8_t*>(ws_u8), K);
  CheckLaunch(fn);
}

void r4dx_inkling2_kv_paged_to_fp8_scaled(int64_t kv_bf16, int64_t block_table, int block_size,
                                          int64_t kv_block_stride, int64_t kv_head_stride, int k_begin, int k_end,
                                          int kv_heads, int64_t kv_fp8_out, int64_t kv_scale_out, int64_t stream) {
  const char* fn = "r4dx_inkling2_kv_paged_to_fp8_scaled";
  if (k_end <= k_begin || kv_heads <= 0) return;
  if (kv_bf16 == 0 || block_table == 0 || kv_fp8_out == 0 || kv_scale_out == 0 || block_size <= 0)
    Fail(fn, "invalid arguments");
  const int n_kv = k_end - k_begin;
  const unsigned gy = static_cast<unsigned>((n_kv + 7) / 8);
  hipLaunchKernelGGL(KvPagedToFp8ScaledKernel, dim3(static_cast<unsigned>(kv_heads), gy), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(kv_bf16),
                     reinterpret_cast<const int32_t*>(block_table), block_size, kv_block_stride, kv_head_stride,
                     k_begin, k_end, kv_heads, reinterpret_cast<uint8_t*>(kv_fp8_out),
                     reinterpret_cast<float*>(kv_scale_out));
  CheckLaunch(fn);
}

void r4dx_inkling2_kv_fp8_paged_to_flat(int64_t kv_fp8, int64_t block_table, int block_size,
                                        int64_t kv_block_stride, int64_t kv_head_stride, int k_begin, int k_end,
                                        int kv_heads, int kv_identity_table, int64_t kv_fp8_out, int64_t stream) {
  const char* fn = "r4dx_inkling2_kv_fp8_paged_to_flat";
  if (k_end <= k_begin || kv_heads <= 0) return;
  if (kv_fp8 == 0 || (!kv_identity_table && block_table == 0) || kv_fp8_out == 0 || block_size <= 0)
    Fail(fn, "invalid arguments");
  const int n_kv = k_end - k_begin;
  const unsigned gy = static_cast<unsigned>((n_kv + 7) / 8);
  hipLaunchKernelGGL(KvFp8PagedToFlatKernel, dim3(static_cast<unsigned>(kv_heads), gy), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint8_t*>(kv_fp8),
                     reinterpret_cast<const int32_t*>(block_table), block_size, kv_block_stride, kv_head_stride,
                     k_begin, k_end, kv_heads, kv_identity_table, reinterpret_cast<uint8_t*>(kv_fp8_out));
  CheckLaunch(fn);
}

void r4dx_inkling2_rmsnorm3_f32in_bf16_fp8(int64_t x_all, int64_t w0, int64_t w1, int64_t w2, int64_t out_bf16_0,
                                           int64_t out_bf16_1, int64_t out_bf16_2, int64_t out_fp8_0, int64_t out_fp8_1,
                                           int64_t out_fp8_2, int64_t out_sc_0, int64_t out_sc_1, int64_t out_sc_2,
                                           int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_rmsnorm3_f32in_bf16_fp8";
  if (T <= 0) return;
  if (x_all == 0 || w0 == 0 || w1 == 0 || w2 == 0 || out_fp8_0 == 0 || out_fp8_1 == 0 || out_fp8_2 == 0 ||
      out_sc_0 == 0 || out_sc_1 == 0 || out_sc_2 == 0 || H < 1)
    Fail(fn, "invalid arguments");
  Ptr3U16 nw{{reinterpret_cast<const uint16_t*>(w0), reinterpret_cast<const uint16_t*>(w1),
              reinterpret_cast<const uint16_t*>(w2)}};
  OutPtr3U16 out_bf{{reinterpret_cast<uint16_t*>(out_bf16_0), reinterpret_cast<uint16_t*>(out_bf16_1),
                     reinterpret_cast<uint16_t*>(out_bf16_2)}};
  OutPtr3U8 out_f8{{reinterpret_cast<uint8_t*>(out_fp8_0), reinterpret_cast<uint8_t*>(out_fp8_1),
                    reinterpret_cast<uint8_t*>(out_fp8_2)}};
  OutPtr3F32 out_sc{{reinterpret_cast<float*>(out_sc_0), reinterpret_cast<float*>(out_sc_1),
                     reinterpret_cast<float*>(out_sc_2)}};
  hipLaunchKernelGGL((RmsNorm3Bf16Fp8Kernel<false>), dim3(static_cast<unsigned>(T), 3u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x_all), nw, out_bf, out_f8,
                     out_sc, T, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_rmsnorm_f32in_bf16_fp8(int64_t x, int64_t w, int64_t out_bf16, int64_t out_fp8, int64_t out_sc,
                                          int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_rmsnorm_f32in_bf16_fp8";
  if (T <= 0) return;
  if (x == 0 || w == 0 || out_fp8 == 0 || out_sc == 0 || H < 1) Fail(fn, "invalid arguments");
  Ptr3U16 nw{{reinterpret_cast<const uint16_t*>(w), nullptr, nullptr}};
  OutPtr3U16 out_bf{{reinterpret_cast<uint16_t*>(out_bf16), nullptr, nullptr}};
  OutPtr3U8 out_f8{{reinterpret_cast<uint8_t*>(out_fp8), nullptr, nullptr}};
  OutPtr3F32 out_sc_p{{reinterpret_cast<float*>(out_sc), nullptr, nullptr}};
  hipLaunchKernelGGL((RmsNorm3Bf16Fp8Kernel<false>), dim3(static_cast<unsigned>(T), 1u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x), nw, out_bf, out_f8,
                     out_sc_p, T, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_msg_gate_apply3_bf16w_bf16_fast(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t g_all,
                                                  int64_t forget0, int64_t forget1, int64_t forget2, int64_t gain0,
                                                  int64_t gain1, int64_t gain2, int64_t out_all_bf16, int T, int H,
                                                  int R, int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_apply3_bf16w_bf16_fast";
  if (T <= 0) return;
  if (x == 0 || m_all == 0 || g_all == 0 || forget0 == 0 || forget1 == 0 || forget2 == 0 || gain0 == 0 ||
      gain1 == 0 || gain2 == 0 || out_all_bf16 == 0 || T < 16 || (H % 16) != 0 || (R % 16) != 0 || R > 64 ||
      ((forget0 | forget1 | forget2 | gain0 | gain1 | gain2) & 7) != 0)
    Fail(fn, "invalid arguments");
  Ptr3U16 fg{{reinterpret_cast<const uint16_t*>(forget0), reinterpret_cast<const uint16_t*>(forget1),
              reinterpret_cast<const uint16_t*>(forget2)}};
  Ptr3U16 gn{{reinterpret_cast<const uint16_t*>(gain0), reinterpret_cast<const uint16_t*>(gain1),
              reinterpret_cast<const uint16_t*>(gain2)}};
  const unsigned gy = static_cast<unsigned>((T + 63) / 64);
  hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
  if ((H % 64) == 0) {
    hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<4, true, true>), dim3(static_cast<unsigned>(H / 64), gy, 3u),
                       dim3(128), 0, sr, reinterpret_cast<const float*>(x), x_gate_stride,
                       reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                       reinterpret_cast<void*>(out_all_bf16), T, H, R);
  } else if ((H % 32) == 0) {
    hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<2, true, true>), dim3(static_cast<unsigned>(H / 32), gy, 3u),
                       dim3(128), 0, sr, reinterpret_cast<const float*>(x), x_gate_stride,
                       reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                       reinterpret_cast<void*>(out_all_bf16), T, H, R);
  } else {
    hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<1, true, true>), dim3(static_cast<unsigned>(H / 16), gy, 3u),
                       dim3(128), 0, sr, reinterpret_cast<const float*>(x), x_gate_stride,
                       reinterpret_cast<const float*>(m_all), reinterpret_cast<const void*>(g_all), 0, fg, gn,
                       reinterpret_cast<void*>(out_all_bf16), T, H, R);
  }
  CheckLaunch(fn);
}

void r4dx_inkling2_msg_gate_apply_bf16w_bf16_fast(int64_t x, int64_t m, int64_t g, int64_t forget, int64_t gain,
                                                 int64_t out_bf16, int T, int H, int R, int64_t stream) {
  const char* fn = "r4dx_inkling2_msg_gate_apply_bf16w_bf16_fast";
  if (T <= 0) return;
  if (x == 0 || m == 0 || g == 0 || forget == 0 || gain == 0 || out_bf16 == 0 || T < 16 || (H % 16) != 0 ||
      (R % 16) != 0 || R > 64 || ((forget | gain) & 7) != 0)
    Fail(fn, "invalid arguments");
  Ptr3U16 fg{{reinterpret_cast<const uint16_t*>(forget), nullptr, nullptr}};
  Ptr3U16 gn{{reinterpret_cast<const uint16_t*>(gain), nullptr, nullptr}};
  const unsigned gy = static_cast<unsigned>((T + 63) / 64);
  hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
  if ((H % 64) == 0) {
    hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<4, true, true>), dim3(static_cast<unsigned>(H / 64), gy, 1u),
                       dim3(128), 0, sr, reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                       reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), 0, fg, gn,
                       reinterpret_cast<void*>(out_bf16), T, H, R);
  } else if ((H % 32) == 0) {
    hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<2, true, true>), dim3(static_cast<unsigned>(H / 32), gy, 1u),
                       dim3(128), 0, sr, reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                       reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), 0, fg, gn,
                       reinterpret_cast<void*>(out_bf16), T, H, R);
  } else {
    hipLaunchKernelGGL((MsgApplyBf16WWmmaKernel<1, true, true>), dim3(static_cast<unsigned>(H / 16), gy, 1u),
                       dim3(128), 0, sr, reinterpret_cast<const float*>(x), static_cast<int64_t>(H),
                       reinterpret_cast<const float*>(m), reinterpret_cast<const void*>(g), 0, fg, gn,
                       reinterpret_cast<void*>(out_bf16), T, H, R);
  }
  CheckLaunch(fn);
}

void r4dx_inkling2_rmsnorm3_bf16in_bf16_fp8(int64_t x_all_bf16, int64_t w0, int64_t w1, int64_t w2,
                                            int64_t out_bf16_0, int64_t out_bf16_1, int64_t out_bf16_2,
                                            int64_t out_fp8_0, int64_t out_fp8_1, int64_t out_fp8_2, int64_t out_sc_0,
                                            int64_t out_sc_1, int64_t out_sc_2, int T, int H, float eps,
                                            int64_t stream) {
  const char* fn = "r4dx_inkling2_rmsnorm3_bf16in_bf16_fp8";
  if (T <= 0) return;
  if (x_all_bf16 == 0 || w0 == 0 || w1 == 0 || w2 == 0 || out_fp8_0 == 0 || out_fp8_1 == 0 || out_fp8_2 == 0 ||
      out_sc_0 == 0 || out_sc_1 == 0 || out_sc_2 == 0 || H < 1)
    Fail(fn, "invalid arguments");
  Ptr3U16 nw{{reinterpret_cast<const uint16_t*>(w0), reinterpret_cast<const uint16_t*>(w1),
              reinterpret_cast<const uint16_t*>(w2)}};
  OutPtr3U16 out_bf{{reinterpret_cast<uint16_t*>(out_bf16_0), reinterpret_cast<uint16_t*>(out_bf16_1),
                     reinterpret_cast<uint16_t*>(out_bf16_2)}};
  OutPtr3U8 out_f8{{reinterpret_cast<uint8_t*>(out_fp8_0), reinterpret_cast<uint8_t*>(out_fp8_1),
                    reinterpret_cast<uint8_t*>(out_fp8_2)}};
  OutPtr3F32 out_sc{{reinterpret_cast<float*>(out_sc_0), reinterpret_cast<float*>(out_sc_1),
                     reinterpret_cast<float*>(out_sc_2)}};
  hipLaunchKernelGGL((RmsNorm3Bf16Fp8Kernel<true>), dim3(static_cast<unsigned>(T), 3u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x_all_bf16), nw, out_bf,
                     out_f8, out_sc, T, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_rmsnorm_bf16in_bf16_fp8(int64_t x_bf16, int64_t w, int64_t out_bf16, int64_t out_fp8,
                                           int64_t out_sc, int T, int H, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_rmsnorm_bf16in_bf16_fp8";
  if (T <= 0) return;
  if (x_bf16 == 0 || w == 0 || out_fp8 == 0 || out_sc == 0 || H < 1) Fail(fn, "invalid arguments");
  Ptr3U16 nw{{reinterpret_cast<const uint16_t*>(w), nullptr, nullptr}};
  OutPtr3U16 out_bf{{reinterpret_cast<uint16_t*>(out_bf16), nullptr, nullptr}};
  OutPtr3U8 out_f8{{reinterpret_cast<uint8_t*>(out_fp8), nullptr, nullptr}};
  OutPtr3F32 out_sc_p{{reinterpret_cast<float*>(out_sc), nullptr, nullptr}};
  hipLaunchKernelGGL((RmsNorm3Bf16Fp8Kernel<true>), dim3(static_cast<unsigned>(T), 1u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x_bf16), nw, out_bf,
                     out_f8, out_sc_p, T, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_sigmoid_gate_mul_strided_fp8(int64_t o, int64_t g, int64_t g_row_stride, int64_t out_fp8,
                                                int64_t out_scale, int T, int row_n, int64_t stream) {
  const char* fn = "r4dx_inkling2_sigmoid_gate_mul_strided_fp8";
  if (T <= 0 || row_n <= 0) return;
  if (o == 0 || g == 0 || out_fp8 == 0 || out_scale == 0 || g_row_stride < row_n) Fail(fn, "invalid arguments");
  hipLaunchKernelGGL(SigmoidGateMulStridedFp8Kernel, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(o),
                     reinterpret_cast<const uint16_t*>(g), g_row_stride, reinterpret_cast<uint8_t*>(out_fp8),
                     reinterpret_cast<float*>(out_scale), row_n);
  CheckLaunch(fn);
}

}  // extern "C"

namespace {

__device__ __forceinline__ int FindBatchSeq(const R4dxInkling2BatchDesc& desc, int row, int* local_t) {
  for (int b = 0; b < desc.n_seqs; ++b) {
    if (row < desc.row_off[b] + desc.len[b]) {
      *local_t = row - desc.row_off[b];
      return b;
    }
  }
  *local_t = 0;
  return 0;
}

__global__ __launch_bounds__(kThreads) void HeadClipQRBatchKernel(
    const uint16_t* __restrict__ q_in, int64_t q_in_stride, const float* __restrict__ q_scale, float q_thresh,
    uint16_t* __restrict__ q_out, int q_d, const uint16_t* __restrict__ r_in, int64_t r_in_stride,
    const float* __restrict__ r_scale, float r_thresh, float* __restrict__ r_out, int r_d,
    R4dxInkling2BatchDesc desc, float log_alpha, float log_floor, int heads) {
  const int wave = (blockIdx.x * kThreads + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wave >= desc.total_rows * heads) return;
  const int t = wave / heads;
  const int h = wave % heads;
  int local_t = 0;
  const int b = FindBatchSeq(desc, t, &local_t);
  const int64_t pos_t = static_cast<int64_t>(desc.pos0[b]) + local_t;

  const bool is_r = (blockIdx.y != 0);
  const uint16_t* xin = is_r ? r_in : q_in;
  const int64_t stride = is_r ? r_in_stride : q_in_stride;
  const float* sc = is_r ? r_scale : q_scale;
  const float thresh = is_r ? r_thresh : q_thresh;
  const int d = is_r ? r_d : q_d;

  float v[4];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    v[j] = 0.0f;
    if (i < d) {
      float xv = r4dx::core::Bf16ToFloat(xin[static_cast<int64_t>(t) * stride + static_cast<int64_t>(h) * d + i]);
      if (sc != nullptr) xv = xv * sc[static_cast<int64_t>(h) * d + i];
      v[j] = xv;
      ss += xv * xv;
    }
  }
  ss = WaveSum(ss);
  const float f = fminf(1.0f, thresh / (sqrtf(ss) + 1e-6f));
  float tau = 1.0f;
  if (log_alpha != 0.0f) {
    const float r = static_cast<float>(pos_t + 1) / log_floor;
    tau = 1.0f + log_alpha * logf(fmaxf(r, 1.0f));
  }
  const int64_t out_base = (static_cast<int64_t>(t) * heads + h) * d;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    if (i >= d) continue;
    float y = v[j] * f;
    if (log_alpha != 0.0f) y = y * tau;
    if (is_r) {
      r_out[out_base + i] = y;
    } else {
      q_out[out_base + i] = r4dx::core::FloatToBf16(y);
    }
  }
}

__global__ __launch_bounds__(32) void SconvKvPagedBf16BatchKernel(
    const uint16_t* __restrict__ xk, const uint16_t* __restrict__ xv, const float* __restrict__ wk,
    const float* __restrict__ wv, R4dxInkling2Ptrs16 state_k, R4dxInkling2Ptrs16 state_v,
    R4dxInkling2Ptrs16 hist_k, R4dxInkling2Ptrs16 hist_v, float qk_clip, float eps, R4dxInkling2Ptrs16 kv_out,
    const int32_t* __restrict__ block_table, int block_size, int64_t kv_block_stride, int64_t kv_head_stride,
    R4dxInkling2BatchDesc desc, int kv_heads) {
  constexpr int kHd = 128;
  const int h = static_cast<int>(blockIdx.x);
  const bool is_v = (blockIdx.y != 0);
  const int b = static_cast<int>(blockIdx.z);
  const int sl = desc.slot[b];
  const int T = desc.len[b];
  const int row_off = desc.row_off[b];
  const int64_t pos0 = desc.pos0[b];
  const int lane = threadIdx.x;
  const int C = kv_heads * kHd;

  const uint16_t* x = (is_v ? xv : xk) + static_cast<int64_t>(row_off) * C;
  const float4* w4 = reinterpret_cast<const float4*>(is_v ? wv : wk);
  float* state = reinterpret_cast<float*>((is_v ? state_v : state_k).p[sl]);
  float* hist = reinterpret_cast<float*>((is_v ? hist_v : hist_k).p[sl]);
  uint16_t* kv_dst = reinterpret_cast<uint16_t*>(kv_out.p[sl]);
  const int col_offset = is_v ? kHd : 0;
  const float inv_s5 = sqrtf(5.0f);

  float h0[4], h1[4], h2[4];
  float4 wc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    h0[j] = state[c];
    h1[j] = state[C + c];
    h2[j] = state[2 * C + c];
    wc[j] = w4[c];
  }
  for (int t = 0; t < T; ++t) {
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = h * kHd + lane + 32 * j;
      const int64_t idx = static_cast<int64_t>(t) * C + c;
      const float xt = r4dx::core::Bf16ToFloat(x[idx]);
      if (hist != nullptr) hist[idx] = xt;
      const float conv = wc[j].x * h0[j] + wc[j].y * h1[j] + wc[j].z * h2[j] + wc[j].w * xt;
      const float y = (conv + xt) / inv_s5;
      v[j] = y;
      ss += y * y;
      h0[j] = h1[j];
      h1[j] = h2[j];
      h2[j] = xt;
    }
    ss = WaveSum(ss);
    const float f = is_v ? (1.0f / sqrtf(ss / static_cast<float>(kHd) + eps))
                         : fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    const int64_t p = pos0 + t;
    const int64_t base = static_cast<int64_t>(block_table[p / block_size]) * kv_block_stride +
                         static_cast<int64_t>(h) * kv_head_stride + (p % block_size) * (2 * kHd) + col_offset;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      kv_dst[base + lane + 32 * j] = r4dx::core::FloatToBf16(v[j] * f);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    state[c] = h0[j];
    state[C + c] = h1[j];
    state[2 * C + c] = h2[j];
  }
}

__global__ __launch_bounds__(32) void SconvDynKvPagedBatchKernel(
    const uint16_t* __restrict__ xk, const uint16_t* __restrict__ xv, const float* __restrict__ dyn_k,
    const float* __restrict__ dyn_v, const float* __restrict__ sw_k, const float* __restrict__ sw_v,
    R4dxInkling2Ptrs16 state_k, R4dxInkling2Ptrs16 state_v, R4dxInkling2Ptrs16 hist_k, R4dxInkling2Ptrs16 hist_v,
    float qk_clip, float eps, R4dxInkling2Ptrs16 kv_out, int out_fp8, const int32_t* __restrict__ block_table,
    int block_size, int64_t kv_block_stride, int64_t kv_head_stride, R4dxInkling2BatchDesc desc, int kv_heads) {
  constexpr int kHd = 128;
  const int h = static_cast<int>(blockIdx.x);
  const bool is_v = (blockIdx.y != 0);
  const int b = static_cast<int>(blockIdx.z);
  const int sl = desc.slot[b];
  const int T = desc.len[b];
  const int row_off = desc.row_off[b];
  const int64_t pos0 = desc.pos0[b];
  const int lane = threadIdx.x;
  const int C = kv_heads * kHd;

  const uint16_t* x = (is_v ? xv : xk) + static_cast<int64_t>(row_off) * C;
  const float* dyn = (is_v ? dyn_v : dyn_k) + static_cast<int64_t>(row_off) * kv_heads * 4;
  const float* sw = is_v ? sw_v : sw_k;
  float* state = reinterpret_cast<float*>((is_v ? state_v : state_k).p[sl]);
  float* hist = reinterpret_cast<float*>((is_v ? hist_v : hist_k).p[sl]);
  void* kv_dst = reinterpret_cast<void*>(kv_out.p[sl]);
  const int col_offset = is_v ? kHd : 0;

  float h0[4], h1[4], h2[4];
  float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    h0[j] = state[c];
    h1[j] = state[C + c];
    h2[j] = state[2 * C + c];
    s0[j] = sw[c];
    s1[j] = sw[C + c];
    s2[j] = sw[2 * C + c];
    s3[j] = sw[3 * C + c];
  }
  for (int t = 0; t < T; ++t) {
    const int64_t di = static_cast<int64_t>(t) * kv_heads * 4 + h * 4;
    const float d0 = dyn[di + 0], d1 = dyn[di + 1], d2 = dyn[di + 2], d3 = dyn[di + 3];
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = h * kHd + lane + 32 * j;
      const int64_t idx = static_cast<int64_t>(t) * C + c;
      const float xt = r4dx::core::Bf16ToFloat(x[idx]);
      if (hist != nullptr) hist[idx] = xt;
      const float sum = xt * (s0[j] + d0) + h2[j] * (s1[j] + d1) + h1[j] * (s2[j] + d2) + h0[j] * (s3[j] + d3);
      const float y = (sum + xt) / 3.0f;
      v[j] = y;
      ss += y * y;
      h0[j] = h1[j];
      h1[j] = h2[j];
      h2[j] = xt;
    }
    ss = WaveSum(ss);
    const float f = is_v ? (1.0f / sqrtf(ss / static_cast<float>(kHd) + eps))
                         : fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    const int64_t p = pos0 + t;
    const int64_t base = static_cast<int64_t>(block_table[p / block_size]) * kv_block_stride +
                         static_cast<int64_t>(h) * kv_head_stride + (p % block_size) * (2 * kHd) + col_offset;
    if (out_fp8) {
      uint8_t* dst = reinterpret_cast<uint8_t*>(kv_dst) + base;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = FloatToFp8E4m3Fn(v[j] * f);
    } else {
      uint16_t* dst = reinterpret_cast<uint16_t*>(kv_dst) + base;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = r4dx::core::FloatToBf16(v[j] * f);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = h * kHd + lane + 32 * j;
    state[c] = h0[j];
    state[C + c] = h1[j];
    state[2 * C + c] = h2[j];
  }
}

template <int GQA>
__global__ __launch_bounds__(kFusedWaves * 32) void Inkling2AttnDecodeSplitBatchKernel(
    const R4dxInkling2AttnFusedArgs a, R4dxInkling2BatchDesc desc, R4dxInkling2Ptrs16 kv_ptrs, int n_splits) {
  __shared__ float s_tile[GQA][kDecTile];
  __shared__ float sm[GQA][kFusedWaves];
  __shared__ float sl[kFusedWaves];
  __shared__ float so[kFusedWaves][kFusedHd];

  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(blockIdx.z);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qh0 = kvh * GQA;
  const int64_t t_qoff = static_cast<int64_t>(t) * a.q_heads;

  int local_t = 0;
  const int b = FindBatchSeq(desc, t, &local_t);
  const int qpos = desc.pos0[b] + local_t;
  const int sl_idx = desc.slot[b];
  const int klow = r4d_win_klow(qpos, a.window);
  const int klen = qpos - klow + 1;
  int active_splits = (klen > kDecTile && n_splits > 1) ? ((klen + kDecTile - 1) / kDecTile) : 1;
  if (active_splits > n_splits) active_splits = n_splits;
  if (split >= active_splits) return;

  const int per_split = (klen + active_splits - 1) / active_splits;
  const int s_begin = klow + split * per_split;
  const int s_end = (s_begin + per_split < qpos + 1) ? (s_begin + per_split) : (qpos + 1);

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(a.q);
  const int64_t kv_base_addr = kv_ptrs.p[sl_idx];
  const uint16_t* kv_ptr = reinterpret_cast<const uint16_t*>(kv_base_addr);
  const uint8_t* kv_fp8_ptr = reinterpret_cast<const uint8_t*>(kv_base_addr);
  const int* bt = reinterpret_cast<const int*>(a.block_table);
  const float* r_ptr = a.r ? reinterpret_cast<const float*>(a.r) : nullptr;
  const float* proj_ptr = a.rel_proj ? reinterpret_cast<const float*>(a.rel_proj) : nullptr;
  const bool has_rel = (r_ptr != nullptr && proj_ptr != nullptr && a.d_rel > 0 && a.rel_extent > 0);
  const int64_t q_stride = a.q_row_stride > 0 ? a.q_row_stride : static_cast<int64_t>(a.q_heads) * kFusedHd;
  const int64_t g_stride = a.gate_row_stride > 0 ? a.gate_row_stride : static_cast<int64_t>(a.q_heads) * kFusedHd;

  float q0[GQA], q1[GQA], q2[GQA], q3[GQA];
  float o0[GQA], o1[GQA], o2[GQA], o3[GQA];
  float mv[GQA], lv[GQA];
  float rv[GQA];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    const uint2 qv = *reinterpret_cast<const uint2*>(q_ptr + static_cast<int64_t>(t) * q_stride +
                                                       static_cast<int64_t>(qh0 + g) * kFusedHd + lane * 4);
    Unpack4Bf16(qv, q0[g], q1[g], q2[g], q3[g]);
    o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    mv[g] = -INFINITY;
    lv[g] = 0.0f;
    rv[g] = (has_rel && lane < a.d_rel) ? r_ptr[(t_qoff + qh0 + g) * a.d_rel + lane] : 0.0f;
  }

  const int bs = a.block_size;
  for (int tb = s_begin; tb < s_end; tb += kDecTile) {
    const int tlen = (s_end - tb < kDecTile) ? (s_end - tb) : kDecTile;
    float tm[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) tm[g] = -INFINITY;
    for (int j = wave; j < tlen; j += kFusedWaves) {
      const int k = tb + j;
      const int64_t pblk = a.kv_identity_table ? static_cast<int64_t>(k / bs) : static_cast<int64_t>(bt[k / bs]);
      const int64_t base = pblk * a.kv_block_stride + static_cast<int64_t>(kvh) * a.kv_head_stride +
                           static_cast<int64_t>(k % bs) * (2 * kFusedHd);
      float k0, k1, k2, k3;
      if (a.kv_fp8) {
        const uint32_t p = *reinterpret_cast<const uint32_t*>(kv_fp8_ptr + base + lane * 4);
        Unpack4Fp8(p, k0, k1, k2, k3);
      } else {
        const uint2 kv_k = *reinterpret_cast<const uint2*>(kv_ptr + base + lane * 4);
        Unpack4Bf16(kv_k, k0, k1, k2, k3);
      }
      const int dist = qpos - k;
      const bool use_rel = has_rel && dist < a.rel_extent;
      const float pj = (use_rel && lane < a.d_rel) ? proj_ptr[static_cast<int64_t>(lane) * a.rel_extent + dist] : 0.0f;
#pragma unroll
      for (int g = 0; g < GQA; ++g) {
        float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
        dot = WaveSum(dot) * a.scale;
        if (use_rel) {
          float rb = rv[g] * pj;
          rb = WaveSum(rb);
          dot += rb;
        }
        if (lane == 0) s_tile[g][j] = dot;
        tm[g] = fmaxf(tm[g], dot);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int g = 0; g < GQA; ++g) sm[g][wave] = tm[g];
    }
    Ink2LdsBarrier();
    float tile_m[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      float mg = sm[g][0];
#pragma unroll
      for (int w = 1; w < kFusedWaves; ++w) mg = fmaxf(mg, sm[g][w]);
      tile_m[g] = mg;
    }
    float tl[GQA], to0[GQA], to1[GQA], to2[GQA], to3[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      tl[g] = 0.0f;
      to0[g] = to1[g] = to2[g] = to3[g] = 0.0f;
    }
    for (int j = wave; j < tlen; j += kFusedWaves) {
      const int k = tb + j;
      const int64_t pblk = a.kv_identity_table ? static_cast<int64_t>(k / bs) : static_cast<int64_t>(bt[k / bs]);
      const int64_t base = pblk * a.kv_block_stride + static_cast<int64_t>(kvh) * a.kv_head_stride +
                           static_cast<int64_t>(k % bs) * (2 * kFusedHd);
      float v0, v1, v2, v3;
      if (a.kv_fp8) {
        const uint32_t p = *reinterpret_cast<const uint32_t*>(kv_fp8_ptr + base + kFusedHd + lane * 4);
        Unpack4Fp8(p, v0, v1, v2, v3);
      } else {
        const uint2 kv_v = *reinterpret_cast<const uint2*>(kv_ptr + base + kFusedHd + lane * 4);
        Unpack4Bf16(kv_v, v0, v1, v2, v3);
      }
#pragma unroll
      for (int g = 0; g < GQA; ++g) {
        const float p = expf(s_tile[g][j] - tile_m[g]);
        tl[g] += p;
        to0[g] += p * v0;
        to1[g] += p * v1;
        to2[g] += p * v2;
        to3[g] += p * v3;
      }
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      if (mv[g] == -INFINITY) {
        mv[g] = tile_m[g];
        lv[g] = tl[g];
        o0[g] = to0[g];
        o1[g] = to1[g];
        o2[g] = to2[g];
        o3[g] = to3[g];
      } else {
        const float mn = fmaxf(mv[g], tile_m[g]);
        const float a0 = expf(mv[g] - mn);
        const float a1 = expf(tile_m[g] - mn);
        lv[g] = lv[g] * a0 + tl[g] * a1;
        o0[g] = o0[g] * a0 + to0[g] * a1;
        o1[g] = o1[g] * a0 + to1[g] * a1;
        o2[g] = o2[g] * a0 + to2[g] * a1;
        o3[g] = o3[g] * a0 + to3[g] * a1;
        mv[g] = mn;
      }
    }
    Ink2LdsBarrier();
  }

  const float* sink_ptr = a.sink ? reinterpret_cast<const float*>(a.sink) : nullptr;
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(a.out);
  float* ws_ptr = reinterpret_cast<float*>(a.workspace);

#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    if (lane == 0) {
      sm[0][wave] = mv[g];
      sl[wave] = lv[g];
    }
    so[wave][lane * 4 + 0] = o0[g];
    so[wave][lane * 4 + 1] = o1[g];
    so[wave][lane * 4 + 2] = o2[g];
    so[wave][lane * 4 + 3] = o3[g];
    Ink2LdsBarrier();

    if (wave == 0) {
      float m_all = -INFINITY;
#pragma unroll
      for (int w = 0; w < kFusedWaves; ++w) m_all = fmaxf(m_all, sm[0][w]);
      float l_all = 0.0f;
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
      for (int w = 0; w < kFusedWaves; ++w) {
        if (sl[w] > 0.0f) {
          const float scale_w = expf(sm[0][w] - m_all);
          l_all += sl[w] * scale_w;
          r0 += so[w][lane * 4 + 0] * scale_w;
          r1 += so[w][lane * 4 + 1] * scale_w;
          r2 += so[w][lane * 4 + 2] * scale_w;
          r3 += so[w][lane * 4 + 3] * scale_w;
        }
      }
      const int64_t th = t_qoff + qh0 + g;
      if (n_splits == 1) {
        if (sink_ptr != nullptr) {
          const float sv = sink_ptr[th];
          const float mn = fmaxf(m_all, sv);
          const float alpha = (m_all == -INFINITY) ? 0.0f : expf(m_all - mn);
          l_all = l_all * alpha + expf(sv - mn);
          r0 *= alpha;
          r1 *= alpha;
          r2 *= alpha;
          r3 *= alpha;
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float y0 = r0 * inv, y1 = r1 * inv, y2 = r2 * inv, y3 = r3 * inv;
        if (a.gate != 0) {
          const uint2 gv = *reinterpret_cast<const uint2*>(
              reinterpret_cast<const uint16_t*>(a.gate) + static_cast<int64_t>(t) * g_stride +
              static_cast<int64_t>(qh0 + g) * kFusedHd + lane * 4);
          float g0, g1, g2, g3;
          Unpack4Bf16(gv, g0, g1, g2, g3);
          y0 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y0)) * SigmoidF(g0);
          y1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y1)) * SigmoidF(g1);
          y2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y2)) * SigmoidF(g2);
          y3 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y3)) * SigmoidF(g3);
        }
        *reinterpret_cast<uint2*>(out_ptr + th * kFusedHd + lane * 4) = Pack4Bf16(y0, y1, y2, y3);
      } else {
        float* dst = ws_ptr + (th * n_splits + split) * (kFusedHd + 2);
        if (lane == 0) {
          dst[0] = m_all;
          dst[1] = l_all;
        }
        dst[2 + lane * 4 + 0] = r0;
        dst[2 + lane * 4 + 1] = r1;
        dst[2 + lane * 4 + 2] = r2;
        dst[2 + lane * 4 + 3] = r3;
      }
    }
    Ink2LdsBarrier();
  }
}

__global__ __launch_bounds__(32) void Inkling2AttnDecodeCombineBatchKernel(
    const float* __restrict__ ws, const float* __restrict__ sink, const uint16_t* __restrict__ gate,
    int64_t gate_row_stride, uint16_t* __restrict__ out, int q_heads, R4dxInkling2BatchDesc desc, int window,
    int n_splits) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int64_t th = static_cast<int64_t>(t) * q_heads + h;
  const int lane = threadIdx.x;
  int local_t = 0;
  const int b = FindBatchSeq(desc, t, &local_t);
  const int qpos = desc.pos0[b] + local_t;
  const int klen = qpos - r4d_win_klow(qpos, window) + 1;
  int active_splits = (klen > kDecTile && n_splits > 1) ? ((klen + kDecTile - 1) / kDecTile) : 1;
  if (active_splits > n_splits) active_splits = n_splits;

  const float* base = ws + th * n_splits * (kFusedHd + 2);
  float m_all = (sink != nullptr) ? sink[th] : -INFINITY;
  for (int s = 0; s < active_splits; ++s) {
    const float ms = base[static_cast<int64_t>(s) * (kFusedHd + 2) + 0];
    m_all = fmaxf(m_all, ms);
  }
  float l_all = (sink != nullptr) ? expf(sink[th] - m_all) : 0.0f;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  for (int s = 0; s < active_splits; ++s) {
    const float* src = base + static_cast<int64_t>(s) * (kFusedHd + 2);
    const float ls = src[1];
    if (ls > 0.0f) {
      const float sc = expf(src[0] - m_all);
      l_all += ls * sc;
      r0 += src[2 + lane * 4 + 0] * sc;
      r1 += src[2 + lane * 4 + 1] * sc;
      r2 += src[2 + lane * 4 + 2] * sc;
      r3 += src[2 + lane * 4 + 3] * sc;
    }
  }
  const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  float y0 = r0 * inv, y1 = r1 * inv, y2 = r2 * inv, y3 = r3 * inv;
  if (gate != nullptr) {
    const int64_t g_stride = gate_row_stride > 0 ? gate_row_stride : static_cast<int64_t>(q_heads) * kFusedHd;
    const uint2 gv = *reinterpret_cast<const uint2*>(gate + static_cast<int64_t>(t) * g_stride +
                                                      static_cast<int64_t>(h) * kFusedHd + lane * 4);
    float g0, g1, g2, g3;
    Unpack4Bf16(gv, g0, g1, g2, g3);
    y0 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y0)) * SigmoidF(g0);
    y1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y1)) * SigmoidF(g1);
    y2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y2)) * SigmoidF(g2);
    y3 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(y3)) * SigmoidF(g3);
  }
  *reinterpret_cast<uint2*>(out + th * kFusedHd + lane * 4) = Pack4Bf16(y0, y1, y2, y3);
}

__global__ __launch_bounds__(kThreads) void SconvStaticDecodeNormBatchKernel(
    const void* __restrict__ x, int x_bf16, const float* __restrict__ w, R4dxInkling2Ptrs16 state_ptrs,
    const float* residual, float* out, R4dxInkling2Ptrs16 hist_ptrs, float* __restrict__ inv_out,
    R4dxInkling2BatchDesc desc, int C, float eps) {
  __shared__ float red[kWaves];
  const int b = static_cast<int>(blockIdx.x);
  const int sl = desc.slot[b];
  const int row = desc.row_off[b];
  const float inv5 = sqrtf(5.0f);
  const void* xb_row = x_bf16 ? static_cast<const void*>(reinterpret_cast<const uint16_t*>(x) + static_cast<int64_t>(row) * C)
                              : static_cast<const void*>(reinterpret_cast<const float*>(x) + static_cast<int64_t>(row) * C);
  float* state = reinterpret_cast<float*>(state_ptrs.p[sl]);
  const float* res_row = (residual != nullptr) ? (residual + static_cast<int64_t>(row) * C) : nullptr;
  float* out_row = out + static_cast<int64_t>(row) * C;
  float* hist = reinterpret_cast<float*>(hist_ptrs.p[sl]);
  float ss = 0.0f;
  if ((C & 3) == 0 && (reinterpret_cast<uintptr_t>(state) & 15) == 0 && (reinterpret_cast<uintptr_t>(out_row) & 15) == 0 &&
      (res_row == nullptr || (reinterpret_cast<uintptr_t>(res_row) & 15) == 0) &&
      (hist == nullptr || (reinterpret_cast<uintptr_t>(hist) & 15) == 0)) {
    const int C4 = C >> 2;
    float4* st0 = reinterpret_cast<float4*>(state);
    float4* st1 = reinterpret_cast<float4*>(state + C);
    float4* st2 = reinterpret_cast<float4*>(state + 2 * C);
    const float4* res4 = res_row != nullptr ? reinterpret_cast<const float4*>(res_row) : nullptr;
    float4* out4 = reinterpret_cast<float4*>(out_row);
    float4* hist4 = hist != nullptr ? reinterpret_cast<float4*>(hist) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    for (int c4 = threadIdx.x; c4 < C4; c4 += kThreads) {
      const float4 h0 = st0[c4], h1 = st1[c4], h2 = st2[c4];
      float4 xt;
      if (x_bf16) {
        const uint2 xb = reinterpret_cast<const uint2*>(xb_row)[c4];
        xt.x = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.x & 0xFFFFu));
        xt.y = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.x >> 16));
        xt.z = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.y & 0xFFFFu));
        xt.w = r4dx::core::Bf16ToFloat(static_cast<uint16_t>(xb.y >> 16));
      } else {
        xt = reinterpret_cast<const float4*>(xb_row)[c4];
      }
      if (hist4 != nullptr) hist4[c4] = xt;
      const int c0 = c4 << 2;
      const float4 wv0 = w4[c0 + 0], wv1 = w4[c0 + 1], wv2 = w4[c0 + 2], wv3 = w4[c0 + 3];
      float4 y;
      y.x = ((wv0.x * h0.x + wv0.y * h1.x + wv0.z * h2.x + wv0.w * xt.x) + xt.x) / inv5;
      y.y = ((wv1.x * h0.y + wv1.y * h1.y + wv1.z * h2.y + wv1.w * xt.y) + xt.y) / inv5;
      y.z = ((wv2.x * h0.z + wv2.y * h1.z + wv2.z * h2.z + wv2.w * xt.z) + xt.z) / inv5;
      y.w = ((wv3.x * h0.w + wv3.y * h1.w + wv3.z * h2.w + wv3.w * xt.w) + xt.w) / inv5;
      if (res4 != nullptr) {
        const float4 rv = res4[c4];
        y.x = rv.x + y.x;
        y.y = rv.y + y.y;
        y.z = rv.z + y.z;
        y.w = rv.w + y.w;
      }
      out4[c4] = y;
      st0[c4] = h1;
      st1[c4] = h2;
      st2[c4] = xt;
      ss += (y.x * y.x + y.y * y.y) + (y.z * y.z + y.w * y.w);
    }
  } else {
    for (int c = threadIdx.x; c < C; c += kThreads) {
      const float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
      const float4 wv = reinterpret_cast<const float4*>(w)[c];
      const float xt = LoadF(xb_row, c, x_bf16);
      if (hist != nullptr) hist[c] = xt;
      const float conv = wv.x * h0 + wv.y * h1 + wv.z * h2 + wv.w * xt;
      float y = (conv + xt) / inv5;
      if (res_row != nullptr) y = res_row[c] + y;
      out_row[c] = y;
      state[c] = h1;
      state[C + c] = h2;
      state[2 * C + c] = xt;
      ss += y * y;
    }
  }
  ss = WaveSum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = red[0];
#pragma unroll
    for (int i = 1; i < kWaves; ++i) total += red[i];
    inv_out[row] = rsqrtf(total / static_cast<float>(C) + eps);
  }
}

__global__ __launch_bounds__(kThreads) void SconvStaticBatchKernel(
    const void* __restrict__ x, int x_bf16, const float* __restrict__ w, R4dxInkling2Ptrs16 state_ptrs,
    const float* residual, float* out, R4dxInkling2Ptrs16 hist_ptrs, R4dxInkling2BatchDesc desc, int C) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C) return;
  const int b = static_cast<int>(blockIdx.y);
  const int sl = desc.slot[b];
  const int T = desc.len[b];
  const int row_off = desc.row_off[b];
  const float inv = sqrtf(5.0f);
  float* state = reinterpret_cast<float*>(state_ptrs.p[sl]);
  float* hist = reinterpret_cast<float*>(hist_ptrs.p[sl]);
  float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
  const float4 wc = reinterpret_cast<const float4*>(w)[c];
  for (int t = 0; t < T; ++t) {
    const int64_t gi = static_cast<int64_t>(row_off + t) * C + c;
    const float xt = LoadF(x, gi, x_bf16);
    if (hist != nullptr) hist[static_cast<int64_t>(t) * C + c] = xt;
    const float conv = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * xt;
    float y = (conv + xt) / inv;
    if (residual != nullptr) y = residual[gi] + y;
    out[gi] = y;
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
  state[c] = h0;
  state[C + c] = h1;
  state[2 * C + c] = h2;
}

__global__ __launch_bounds__(kThreads) void DsparkInitResidBatchKernel(
    const uint16_t* __restrict__ anchors_bf16, const uint16_t* __restrict__ mask_embed,
    uint16_t* __restrict__ resid_out, int B, int H) {
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int pos = static_cast<int>(blockIdx.y);
  const int s = static_cast<int>(blockIdx.z);
  if (h >= H) return;
  const uint16_t val = (pos == 0) ? anchors_bf16[static_cast<int64_t>(s) * H + h] : mask_embed[h];
  resid_out[(static_cast<int64_t>(s) * B + pos) * H + h] = val;
}

__global__ __launch_bounds__(kThreads) void DsparkGatherSpecBatchKernel(
    const uint16_t* __restrict__ head_h, uint16_t* __restrict__ spec_out, int B, int max_k, int H) {
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int j = static_cast<int>(blockIdx.y);
  const int s = static_cast<int>(blockIdx.z);
  if (h >= H) return;
  spec_out[(static_cast<int64_t>(s) * max_k + j) * H + h] = head_h[(static_cast<int64_t>(s) * B + 1 + j) * H + h];
}

__global__ __launch_bounds__(64) void DsparkHeadNormRopeBatchKernel(
    uint16_t* __restrict__ x, int64_t row_stride, const uint16_t* __restrict__ w, int B, int heads, int head_dim,
    R4dxInkling2Ptrs16 pos0_16, float rope_theta, float eps) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int s_idx = static_cast<int>(blockIdx.z);
  const int lane = threadIdx.x;
  const int half = head_dim >> 1;
  if (lane >= half) return;
  const int64_t p0 = pos0_16.p[s_idx];
  const int64_t global_t = static_cast<int64_t>(s_idx) * B + t;
  uint16_t* row = x + global_t * row_stride + static_cast<int64_t>(h) * head_dim;
  float x1 = r4dx::core::Bf16ToFloat(row[lane]);
  float x2 = r4dx::core::Bf16ToFloat(row[half + lane]);
  if (w != nullptr) {
    __shared__ float sm[2];
    const float sq = x1 * x1 + x2 * x2;
    const float ws = WaveSum(sq);
    if ((lane & 31) == 0) sm[lane >> 5] = ws;
    __syncthreads();
    const float total = sm[0] + (half > 32 ? sm[1] : 0.0f);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(head_dim) + eps);
    x1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x1 * inv * r4dx::core::Bf16ToFloat(w[lane])));
    x2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x2 * inv * r4dx::core::Bf16ToFloat(w[half + lane])));
  }
  const float pos = static_cast<float>(p0 + t);
  const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(lane) / static_cast<float>(head_dim));
  const float angle = pos * inv_freq;
  float s, c;
  sincosf(angle, &s, &c);
  row[lane] = r4dx::core::FloatToBf16(x1 * c - x2 * s);
  row[half + lane] = r4dx::core::FloatToBf16(x2 * c + x1 * s);
}

__global__ __launch_bounds__(128) void DsparkAttnBatchKernel(R4dxInkling2DsparkAttnBatchArgs a) {
  const int qh = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int s_idx = static_cast<int>(blockIdx.z);
  const int n_inj = a.n_injected[s_idx];
  __shared__ float sm[4];
  __shared__ float sl[4];
  __shared__ float so[4][128];
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gqa = a.q_heads / a.kv_heads;
  const int kvh = qh / gqa;
  const int64_t kv_row_stride = static_cast<int64_t>(a.kv_heads) * 128;
  const int64_t q_row_off = static_cast<int64_t>(s_idx) * a.B;

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(a.q);
  const uint16_t* kb_ptr = reinterpret_cast<const uint16_t*>(a.k_block) + q_row_off * kv_row_stride;
  const uint16_t* vb_ptr = reinterpret_cast<const uint16_t*>(a.v_block) + q_row_off * kv_row_stride;
  const void* ks_ptr = reinterpret_cast<const void*>(a.k_store[s_idx]);
  const void* vs_ptr = reinterpret_cast<const void*>(a.v_store[s_idx]);
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(a.out);

  const uint2 qv =
      *reinterpret_cast<const uint2*>(q_ptr + ((q_row_off + t) * a.q_heads + qh) * 128 + lane * 4);
  float q0, q1, q2, q3;
  Unpack4Bf16(qv, q0, q1, q2, q3);

  float mv = -INFINITY, lv = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const int k_begin = (a.window > 0 && n_inj > a.window) ? (n_inj - a.window) : 0;
  const int ctx_len = n_inj - k_begin;
  const int total_k = ctx_len + a.B;

  for (int idx = wave; idx < total_k; idx += 4) {
    float k0, k1, k2, k3, v0, v1, v2, v3;
    if (idx < ctx_len) {
      const int64_t slot = (k_begin + idx) % a.slots;
      const int64_t off = slot * kv_row_stride + static_cast<int64_t>(kvh) * 128;
      if (a.kv_fp8) {
        Unpack4Fp8(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(ks_ptr) + off + lane * 4),
                   k0, k1, k2, k3);
        Unpack4Fp8(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(vs_ptr) + off + lane * 4),
                   v0, v1, v2, v3);
      } else {
        Unpack4Bf16(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ks_ptr) + off + lane * 4),
                    k0, k1, k2, k3);
        Unpack4Bf16(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(vs_ptr) + off + lane * 4),
                    v0, v1, v2, v3);
      }
    } else {
      const int64_t off = static_cast<int64_t>(idx - ctx_len) * kv_row_stride + static_cast<int64_t>(kvh) * 128;
      Unpack4Bf16(*reinterpret_cast<const uint2*>(kb_ptr + off + lane * 4), k0, k1, k2, k3);
      Unpack4Bf16(*reinterpret_cast<const uint2*>(vb_ptr + off + lane * 4), v0, v1, v2, v3);
    }
    float dot = (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    dot = WaveSum(dot) * a.scale;
    const float mn = fmaxf(mv, dot);
    const float alpha = (mv == -INFINITY) ? 0.0f : expf(mv - mn);
    const float p = expf(dot - mn);
    lv = lv * alpha + p;
    o0 = o0 * alpha + p * v0;
    o1 = o1 * alpha + p * v1;
    o2 = o2 * alpha + p * v2;
    o3 = o3 * alpha + p * v3;
    mv = mn;
  }

  if (lane == 0) {
    sm[wave] = mv;
    sl[wave] = lv;
  }
  so[wave][lane * 4 + 0] = o0;
  so[wave][lane * 4 + 1] = o1;
  so[wave][lane * 4 + 2] = o2;
  so[wave][lane * 4 + 3] = o3;
  __syncthreads();

  if (wave == 0) {
    float m_all = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float l_all = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sl[w] > 0.0f) {
        const float sc = expf(sm[w] - m_all);
        l_all += sl[w] * sc;
        r0 += so[w][lane * 4 + 0] * sc;
        r1 += so[w][lane * 4 + 1] * sc;
        r2 += so[w][lane * 4 + 2] * sc;
        r3 += so[w][lane * 4 + 3] * sc;
      }
    }
    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    *reinterpret_cast<uint2*>(out_ptr + ((q_row_off + t) * a.q_heads + qh) * 128 + lane * 4) =
        Pack4Bf16(r0 * inv, r1 * inv, r2 * inv, r3 * inv);
  }
}

__global__ __launch_bounds__(96) void DsparkMarkovStepBatchKernel(
    const uint16_t* __restrict__ markov_w1, const int32_t* __restrict__ prev_tok_dev, int64_t vocab_size,
    const uint16_t* __restrict__ state_in, const float* __restrict__ head_proj, int64_t head_proj_stride,
    R4dxInkling2Ptrs16 frnn_ptrs, const uint16_t* __restrict__ w_rnn2r, const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ state_out, uint16_t* __restrict__ latent_out, int R) {
  __shared__ uint16_t s_x[256];
  __shared__ int64_t s_tok;
  __shared__ float s_raw[3];
  const int c = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (tid == 0) {
    int64_t tok = static_cast<int64_t>(prev_tok_dev[b]);
    if (tok < 0 || tok >= vocab_size) tok = 0;
    s_tok = tok;
  }
  __syncthreads();
  const uint16_t* emb_row = markov_w1 + s_tok * R;
  const uint16_t* st_in_b = state_in + static_cast<int64_t>(b) * R;
  const int total_k = 2 * R;
  const int row = wave * R + c;
  const uint16_t* w_row = w_rnn2r + static_cast<int64_t>(row) * total_k;
  float acc = 0.0f;
  for (int k0 = 0; k0 < total_k; k0 += 256) {
    const int n_k = (total_k - k0 < 256) ? (total_k - k0) : 256;
    for (int i = tid; i < n_k; i += 96) {
      const int k = k0 + i;
      s_x[i] = (k < R) ? st_in_b[k] : emb_row[k - R];
    }
    __syncthreads();
    for (int i = lane; i < n_k; i += 32) {
      acc += r4dx::core::Bf16ToFloat(w_row[k0 + i]) * r4dx::core::Bf16ToFloat(s_x[i]);
    }
    __syncthreads();
  }
  acc = WaveSum(acc);
  if (lane == 0) {
    if (head_proj != nullptr) acc += head_proj[static_cast<int64_t>(b) * head_proj_stride + row];
    const float* fr = reinterpret_cast<const float*>(frnn_ptrs.p[b]);
    if (fr != nullptr) acc += fr[row];
    s_raw[wave] = RoundBf16F(acc);
  }
  __syncthreads();
  if (tid == 0) {
    float g_in = s_raw[0];
    float cand_in = s_raw[1];
    float out_in = s_raw[2];
    if (bias != nullptr) {
      g_in = RoundBf16F(g_in + r4dx::core::Bf16ToFloat(bias[c]));
      cand_in = RoundBf16F(cand_in + r4dx::core::Bf16ToFloat(bias[R + c]));
      out_in = RoundBf16F(out_in + r4dx::core::Bf16ToFloat(bias[2 * R + c]));
    }
    const float st = r4dx::core::Bf16ToFloat(st_in_b[c]);
    const float gate = RoundBf16F(1.0f / (1.0f + expf(-g_in)));
    const float cand = RoundBf16F(tanhf(cand_in));
    const float keep = RoundBf16F(gate * st);
    const float upd = RoundBf16F(RoundBf16F(1.0f - gate) * cand);
    state_out[static_cast<int64_t>(b) * R + c] = r4dx::core::FloatToBf16(keep + upd);
    latent_out[static_cast<int64_t>(b) * R + c] = r4dx::core::FloatToBf16(tanhf(out_in));
  }
}

__global__ __launch_bounds__(kThreads) void DsparkAddArgmaxRowsPartKernel(
    const uint16_t* __restrict__ base, int64_t base_row_stride, const uint16_t* __restrict__ delta,
    int64_t delta_row_stride, const uint16_t* __restrict__ bias, float* __restrict__ part_val,
    int32_t* __restrict__ part_idx, int nblocks, int64_t n) {
  const int r = static_cast<int>(blockIdx.y);
  const uint16_t* row_base = base + static_cast<int64_t>(r) * base_row_stride;
  const uint16_t* row_delta = (delta != nullptr) ? (delta + static_cast<int64_t>(r) * delta_row_stride) : nullptr;
  float best_v = -INFINITY;
  int32_t best_i = 0x7fffffff;
  const int64_t stride = static_cast<int64_t>(nblocks) * kThreads;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n; i += stride) {
    float x = r4dx::core::Bf16ToFloat(row_base[i]);
    if (row_delta != nullptr) x += r4dx::core::Bf16ToFloat(row_delta[i]);
    if (bias != nullptr) x += r4dx::core::Bf16ToFloat(bias[i]);
    const int32_t idx = static_cast<int32_t>(i);
    if (x > best_v || (x == best_v && idx < best_i)) {
      best_v = x;
      best_i = idx;
    }
  }
  __shared__ float s_val[kThreads];
  __shared__ int32_t s_idx[kThreads];
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int off = kThreads / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      const float ov = s_val[threadIdx.x + off];
      const int32_t oi = s_idx[threadIdx.x + off];
      const float mv = s_val[threadIdx.x];
      const int32_t mi = s_idx[threadIdx.x];
      if (ov > mv || (ov == mv && oi < mi)) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const int off = r * nblocks + static_cast<int>(blockIdx.x);
    part_val[off] = s_val[0];
    part_idx[off] = s_idx[0];
  }
}

__global__ __launch_bounds__(kThreads) void DsparkAddArgmaxRowsFinalKernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx, int32_t* __restrict__ out,
    int write_pair, int nblocks) {
  const int r = static_cast<int>(blockIdx.x);
  const int off = r * nblocks;
  __shared__ float s_val[kThreads];
  __shared__ int32_t s_idx[kThreads];
  const int tid = threadIdx.x;
  s_val[tid] = (tid < nblocks) ? part_val[off + tid] : -INFINITY;
  s_idx[tid] = (tid < nblocks) ? part_idx[off + tid] : 0x7fffffff;
  __syncthreads();
  for (int o = kThreads / 2; o > 0; o >>= 1) {
    if (tid < o) {
      const float ov = s_val[tid + o];
      const int32_t oi = s_idx[tid + o];
      const float mv = s_val[tid];
      const int32_t mi = s_idx[tid];
      if (ov > mv || (ov == mv && oi < mi)) {
        s_val[tid] = ov;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (write_pair) {
      out[2 * r + 0] = s_idx[0];
      out[2 * r + 1] = __float_as_int(s_val[0]);
    } else {
      out[r] = s_idx[0];
    }
  }
}

struct DsparkMix4BatchArgs {
  float c[4][4];
  const uint16_t* w[4];
  uint16_t* out[4];
  R4dxInkling2BatchDesc desc;
  int out_off[16];
};

__global__ __launch_bounds__(kThreads) void DsparkMix4RmsNormBatchKernel(
    const uint16_t* __restrict__ t0, const uint16_t* __restrict__ t1, const uint16_t* __restrict__ t2,
    const uint16_t* __restrict__ t3, DsparkMix4BatchArgs args, int H, float eps) {
  __shared__ float red[kWaves];
  const int l = static_cast<int>(blockIdx.y);
  const int x_idx = static_cast<int>(blockIdx.x);
  int src_row = -1;
  int dst_row = x_idx;
  if (l < 3) {
    if (x_idx >= args.desc.total_rows) return;
    for (int b = 0; b < args.desc.n_seqs; ++b) {
      if (x_idx < args.out_off[b] + args.desc.len[b]) {
        src_row = args.desc.row_off[b] + (x_idx - args.out_off[b]);
        break;
      }
    }
  } else {
    if (x_idx >= args.desc.n_seqs) return;
    src_row = args.desc.row_off[x_idx] + args.desc.len[x_idx] - 1;
  }
  const float a0 = args.c[l][0], a1 = args.c[l][1], a2 = args.c[l][2], a3 = args.c[l][3];
  const uint16_t* w = args.w[l];
  uint16_t* dst = args.out[l] + static_cast<int64_t>(dst_row) * H;
  const int64_t off = static_cast<int64_t>(src_row) * H;
  float ss = 0.0f;
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float m = a0 * r4dx::core::Bf16ToFloat(t0[off + h]) + a1 * r4dx::core::Bf16ToFloat(t1[off + h]) +
                    a2 * r4dx::core::Bf16ToFloat(t2[off + h]) + a3 * r4dx::core::Bf16ToFloat(t3[off + h]);
    ss += m * m;
  }
  ss = BlockSum(ss, red);
  const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
  for (int h = threadIdx.x; h < H; h += kThreads) {
    const float m = a0 * r4dx::core::Bf16ToFloat(t0[off + h]) + a1 * r4dx::core::Bf16ToFloat(t1[off + h]) +
                    a2 * r4dx::core::Bf16ToFloat(t2[off + h]) + a3 * r4dx::core::Bf16ToFloat(t3[off + h]);
    dst[h] = r4dx::core::FloatToBf16(m * inv * r4dx::core::Bf16ToFloat(w[h]));
  }
}

__global__ __launch_bounds__(64) void DsparkCtxKvWriteBatchKernel(R4dxInkling2DsparkCtxKvBatchArgs a) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int z = static_cast<int>(blockIdx.z);
  const int layer = z >> 1;
  const bool is_v = (z & 1) != 0;
  const int lane = threadIdx.x;
  const int half = a.head_dim >> 1;
  if (lane >= half) return;

  int local_t = 0;
  const int b = FindBatchSeq(a.desc, t, &local_t);
  const int sl = a.desc.slot[b];
  const int64_t abs_pos = static_cast<int64_t>(a.desc.pos0[b]) + local_t;

  const int64_t kv_stride = static_cast<int64_t>(a.kv_heads) * a.head_dim;
  const uint16_t* row = reinterpret_cast<const uint16_t*>(a.kv_in[layer]) + static_cast<int64_t>(t) * (2 * kv_stride) +
                        (is_v ? kv_stride : 0) + static_cast<int64_t>(h) * a.head_dim;
  float x1 = r4dx::core::Bf16ToFloat(row[lane]);
  float x2 = r4dx::core::Bf16ToFloat(row[half + lane]);
  const uint16_t* w = reinterpret_cast<const uint16_t*>(is_v ? a.v_norm[layer] : a.k_norm[layer]);
  if (w != nullptr) {
    __shared__ float sm[2];
    const float sq = x1 * x1 + x2 * x2;
    const float ws = WaveSum(sq);
    if ((lane & 31) == 0) sm[lane >> 5] = ws;
    __syncthreads();
    const float total = sm[0] + (half > 32 ? sm[1] : 0.0f);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(a.head_dim) + a.eps);
    x1 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x1 * inv * r4dx::core::Bf16ToFloat(w[lane])));
    x2 = r4dx::core::Bf16ToFloat(r4dx::core::FloatToBf16(x2 * inv * r4dx::core::Bf16ToFloat(w[half + lane])));
  }
  if (!is_v) {
    const float pos = static_cast<float>(abs_pos);
    const float inv_freq = powf(a.rope_theta, -2.0f * static_cast<float>(lane) / static_cast<float>(a.head_dim));
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    const float rx1 = x1 * c - x2 * s;
    const float rx2 = x2 * c + x1 * s;
    x1 = rx1;
    x2 = rx2;
  }
  const int64_t slot = abs_pos % a.slots[layer];
  const int64_t dst_off = slot * kv_stride + static_cast<int64_t>(h) * a.head_dim;
  if (a.kv_fp8[layer]) {
    uint8_t* dst = reinterpret_cast<uint8_t*>(is_v ? a.v_stores[layer].p[sl] : a.k_stores[layer].p[sl]) + dst_off;
    dst[lane] = FloatToFp8E4m3Fn(RoundBf16F(x1));
    dst[half + lane] = FloatToFp8E4m3Fn(RoundBf16F(x2));
  } else {
    uint16_t* dst = reinterpret_cast<uint16_t*>(is_v ? a.v_stores[layer].p[sl] : a.k_stores[layer].p[sl]) + dst_off;
    dst[lane] = r4dx::core::FloatToBf16(x1);
    dst[half + lane] = r4dx::core::FloatToBf16(x2);
  }
}

template <typename T>
__global__ __launch_bounds__(kThreads) void DsparkScatterRowsKernel(
    const T* __restrict__ src, R4dxInkling2Ptrs16 dst_ptrs, int cols) {
  const int c = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int b = static_cast<int>(blockIdx.y);
  if (c >= cols) return;
  reinterpret_cast<T*>(dst_ptrs.p[b])[c] = src[static_cast<int64_t>(b) * cols + c];
}

}  // namespace

extern "C" {

void r4dx_inkling2_head_clip_qr_batch(int64_t q_in, int64_t q_in_stride, int64_t q_scale, float q_thresh, int64_t q_out,
                                      int q_d, int64_t r_in, int64_t r_in_stride, int64_t r_scale, float r_thresh,
                                      int64_t r_out, int r_d, const R4dxInkling2BatchDesc* desc, float log_alpha,
                                      float log_floor, int heads, int64_t stream) {
  const char* fn = "r4dx_inkling2_head_clip_qr_batch";
  if (desc == nullptr || desc->n_seqs <= 0 || desc->total_rows <= 0 || heads <= 0) return;
  if (q_in == 0 || q_out == 0 || r_in == 0 || r_out == 0 || q_d < 1 || q_d > 128 || r_d < 1 || r_d > 128 ||
      desc->n_seqs > 16)
    Fail(fn, "invalid args");
  const int64_t waves = static_cast<int64_t>(desc->total_rows) * heads;
  const unsigned bx = static_cast<unsigned>((waves + kWaves - 1) / kWaves);
  hipLaunchKernelGGL(HeadClipQRBatchKernel, dim3(bx, 2u), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const uint16_t*>(q_in), q_in_stride, reinterpret_cast<const float*>(q_scale),
                     q_thresh, reinterpret_cast<uint16_t*>(q_out), q_d, reinterpret_cast<const uint16_t*>(r_in),
                     r_in_stride, reinterpret_cast<const float*>(r_scale), r_thresh, reinterpret_cast<float*>(r_out),
                     r_d, *desc, log_alpha, log_floor, heads);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_kv_paged_bf16_batch(int64_t x_k, int64_t x_v, int64_t w_k, int64_t w_v,
                                             const R4dxInkling2Ptrs16* state_k, const R4dxInkling2Ptrs16* state_v,
                                             const R4dxInkling2Ptrs16* hist_k, const R4dxInkling2Ptrs16* hist_v,
                                             float qk_clip, float eps, const R4dxInkling2Ptrs16* kv_out,
                                             int64_t block_table, int block_size, int64_t kv_block_stride,
                                             int64_t kv_head_stride, const R4dxInkling2BatchDesc* desc, int kv_heads,
                                             int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_kv_paged_bf16_batch";
  if (desc == nullptr || desc->n_seqs <= 0 || kv_heads <= 0) return;
  if (x_k == 0 || x_v == 0 || w_k == 0 || w_v == 0 || state_k == nullptr || state_v == nullptr || kv_out == nullptr ||
      block_table == 0 || block_size <= 0 || desc->n_seqs > 16)
    Fail(fn, "invalid args");
  const R4dxInkling2Ptrs16 zero_ptrs{};
  hipLaunchKernelGGL(SconvKvPagedBf16BatchKernel,
                     dim3(static_cast<unsigned>(kv_heads), 2u, static_cast<unsigned>(desc->n_seqs)), dim3(32), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x_k),
                     reinterpret_cast<const uint16_t*>(x_v), reinterpret_cast<const float*>(w_k),
                     reinterpret_cast<const float*>(w_v), *state_k, *state_v, hist_k ? *hist_k : zero_ptrs,
                     hist_v ? *hist_v : zero_ptrs, qk_clip, eps, *kv_out,
                     reinterpret_cast<const int32_t*>(block_table), block_size, kv_block_stride, kv_head_stride, *desc,
                     kv_heads);
  CheckLaunch(fn);
}

void r4dx_inkling2_sconv_dyn_kv_paged_batch(int64_t x_k, int64_t x_v, int64_t dyn_k, int64_t dyn_v, int64_t sw_k,
                                            int64_t sw_v, const R4dxInkling2Ptrs16* state_k,
                                            const R4dxInkling2Ptrs16* state_v, const R4dxInkling2Ptrs16* hist_k,
                                            const R4dxInkling2Ptrs16* hist_v, float qk_clip, float eps,
                                            const R4dxInkling2Ptrs16* kv_out, int out_fp8, int64_t block_table,
                                            int block_size, int64_t kv_block_stride, int64_t kv_head_stride,
                                            const R4dxInkling2BatchDesc* desc, int kv_heads, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_dyn_kv_paged_batch";
  if (desc == nullptr || desc->n_seqs <= 0 || kv_heads <= 0) return;
  if (x_k == 0 || x_v == 0 || dyn_k == 0 || dyn_v == 0 || sw_k == 0 || sw_v == 0 || state_k == nullptr ||
      state_v == nullptr || kv_out == nullptr || block_table == 0 || block_size <= 0 || desc->n_seqs > 16)
    Fail(fn, "invalid args");
  const R4dxInkling2Ptrs16 zero_ptrs{};
  hipLaunchKernelGGL(SconvDynKvPagedBatchKernel,
                     dim3(static_cast<unsigned>(kv_heads), 2u, static_cast<unsigned>(desc->n_seqs)), dim3(32), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(x_k),
                     reinterpret_cast<const uint16_t*>(x_v), reinterpret_cast<const float*>(dyn_k),
                     reinterpret_cast<const float*>(dyn_v), reinterpret_cast<const float*>(sw_k),
                     reinterpret_cast<const float*>(sw_v), *state_k, *state_v, hist_k ? *hist_k : zero_ptrs,
                     hist_v ? *hist_v : zero_ptrs, qk_clip, eps, *kv_out, out_fp8,
                     reinterpret_cast<const int32_t*>(block_table), block_size, kv_block_stride, kv_head_stride, *desc,
                     kv_heads);
  CheckLaunch(fn);
}

int r4dx_inkling2_attn_fused_batch_bf16kv(const R4dxInkling2AttnFusedArgs* a, const R4dxInkling2BatchDesc* desc,
                                          const R4dxInkling2Ptrs16* kv_ptrs, int64_t stream) {
  if (a == nullptr || desc == nullptr || kv_ptrs == nullptr) return -1;
  if (desc->n_seqs <= 0 || desc->n_seqs > 16 || desc->total_rows <= 0) return -3;
  if (a->q == 0 || a->block_table == 0 || a->out == 0) return -2;
  if (a->q_heads <= 0 || a->kv_heads <= 0 || a->head_dim != kFusedHd || a->block_size <= 0) return -3;
  if (a->q_heads % a->kv_heads != 0) return -4;
  const int gqa = a->q_heads / a->kv_heads;
  if (gqa < 1 || gqa > kFusedMaxGqa) return -4;
  if (a->window < 0) return -5;
  if (a->r != 0 && (a->rel_proj == 0 || a->d_rel <= 0 || a->d_rel > kFusedMaxDrel || a->rel_extent <= 0)) return -6;

  int max_klen = 1;
  for (int b = 0; b < desc->n_seqs; ++b) {
    if (kv_ptrs->p[desc->slot[b]] == 0) return -2;
    const int qpos = desc->pos0[b] + desc->len[b] - 1;
    const int klow = r4d_win_klow(qpos, a->window);
    const int klen = qpos - klow + 1;
    if (klen > max_klen) max_klen = klen;
  }
  int n_splits = 1;
  if (max_klen > kDecTile && a->workspace != 0 && a->max_splits > 1) {
    n_splits = (max_klen + kDecTile - 1) / kDecTile;
    if (n_splits > a->max_splits) n_splits = a->max_splits;
  }

  hipStream_t st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid(static_cast<unsigned>(a->kv_heads), static_cast<unsigned>(n_splits),
                  static_cast<unsigned>(desc->total_rows));
  const dim3 block(kFusedWaves * 32);
#define INK2_DEC_BATCH_CASE(G) \
  case G: hipLaunchKernelGGL((Inkling2AttnDecodeSplitBatchKernel<G>), grid, block, 0, st, *a, *desc, *kv_ptrs, n_splits); break
  switch (gqa) {
    INK2_DEC_BATCH_CASE(1);
    INK2_DEC_BATCH_CASE(2);
    INK2_DEC_BATCH_CASE(3);
    INK2_DEC_BATCH_CASE(4);
    INK2_DEC_BATCH_CASE(6);
    INK2_DEC_BATCH_CASE(8);
    default: return -4;
  }
#undef INK2_DEC_BATCH_CASE
  hipError_t e = hipGetLastError();
  if (e != hipSuccess) return -100 - static_cast<int>(e);
  r4dx_kernel_launch_counter_add(1);
  if (n_splits > 1) {
    hipLaunchKernelGGL(Inkling2AttnDecodeCombineBatchKernel,
                       dim3(static_cast<unsigned>(a->q_heads), static_cast<unsigned>(desc->total_rows)), dim3(32), 0,
                       st, reinterpret_cast<const float*>(a->workspace), reinterpret_cast<const float*>(a->sink),
                       reinterpret_cast<const uint16_t*>(a->gate), a->gate_row_stride,
                       reinterpret_cast<uint16_t*>(a->out), a->q_heads, *desc, a->window, n_splits);
    e = hipGetLastError();
    if (e != hipSuccess) return -100 - static_cast<int>(e);
    r4dx_kernel_launch_counter_add(1);
  }
  return 0;
}

void r4dx_inkling2_sconv_static_hist_norm_batch_f32(int64_t x, int x_bf16, int64_t weight,
                                                    const R4dxInkling2Ptrs16* state_ptrs, int64_t residual, int64_t out,
                                                    const R4dxInkling2Ptrs16* hist_ptrs, int64_t inv_out,
                                                    const R4dxInkling2BatchDesc* desc, int C, float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_sconv_static_hist_norm_batch_f32";
  if (desc == nullptr || desc->n_seqs <= 0 || desc->total_rows <= 0 || C <= 0) return;
  if (x == 0 || weight == 0 || state_ptrs == nullptr || out == 0 || desc->n_seqs > 16) Fail(fn, "invalid args");
  const R4dxInkling2Ptrs16 zero_ptrs{};
  bool all_len1 = (inv_out != 0);
  for (int b = 0; b < desc->n_seqs; ++b) {
    if (desc->len[b] != 1) all_len1 = false;
  }
  if (all_len1) {
    hipLaunchKernelGGL(SconvStaticDecodeNormBatchKernel, dim3(static_cast<unsigned>(desc->n_seqs)), dim3(kThreads), 0,
                       reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x), x_bf16,
                       reinterpret_cast<const float*>(weight), *state_ptrs, reinterpret_cast<const float*>(residual),
                       reinterpret_cast<float*>(out), hist_ptrs ? *hist_ptrs : zero_ptrs,
                       reinterpret_cast<float*>(inv_out), *desc, C, eps);
    CheckLaunch(fn);
    return;
  }
  hipLaunchKernelGGL(SconvStaticBatchKernel,
                     dim3(static_cast<unsigned>((C + kThreads - 1) / kThreads), static_cast<unsigned>(desc->n_seqs)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const void*>(x), x_bf16,
                     reinterpret_cast<const float*>(weight), *state_ptrs, reinterpret_cast<const float*>(residual),
                     reinterpret_cast<float*>(out), hist_ptrs ? *hist_ptrs : zero_ptrs, *desc, C);
  CheckLaunch(fn);
  if (inv_out != 0) r4dx_inkling2_row_inv_rms_f32(out, inv_out, desc->total_rows, C, eps, stream);
}

void r4dx_inkling2_dspark_init_resid_batch_bf16(int64_t anchors_bf16, int64_t mask_embed, int64_t resid_out, int n_seqs,
                                                int B, int H, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_init_resid_batch_bf16";
  if (n_seqs <= 0 || B <= 0 || H <= 0) return;
  if (anchors_bf16 == 0 || mask_embed == 0 || resid_out == 0) Fail(fn, "null pointer");
  hipLaunchKernelGGL(DsparkInitResidBatchKernel,
                     dim3(static_cast<unsigned>((H + kThreads - 1) / kThreads), static_cast<unsigned>(B),
                          static_cast<unsigned>(n_seqs)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const uint16_t*>(anchors_bf16), reinterpret_cast<const uint16_t*>(mask_embed),
                     reinterpret_cast<uint16_t*>(resid_out), B, H);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_gather_spec_bf16(int64_t head_h, int64_t spec_out, int n_seqs, int B, int max_k, int H,
                                           int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_gather_spec_bf16";
  if (n_seqs <= 0 || max_k <= 0 || H <= 0) return;
  if (head_h == 0 || spec_out == 0 || B < 1 + max_k) Fail(fn, "invalid args");
  hipLaunchKernelGGL(DsparkGatherSpecBatchKernel,
                     dim3(static_cast<unsigned>((H + kThreads - 1) / kThreads), static_cast<unsigned>(max_k),
                          static_cast<unsigned>(n_seqs)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(head_h),
                     reinterpret_cast<uint16_t*>(spec_out), B, max_k, H);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_head_norm_rope_batch_bf16(int64_t x, int64_t x_row_stride, int64_t weight, int B, int heads,
                                                    int head_dim, const int64_t* pos0_16, int n_seqs, float rope_theta,
                                                    float eps, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_head_norm_rope_batch_bf16";
  if (n_seqs <= 0 || B <= 0 || heads <= 0) return;
  if (x == 0 || pos0_16 == nullptr || head_dim != 128 || n_seqs > 16) Fail(fn, "invalid args");
  R4dxInkling2Ptrs16 p{};
  for (int i = 0; i < n_seqs; ++i) p.p[i] = pos0_16[i];
  hipLaunchKernelGGL(DsparkHeadNormRopeBatchKernel,
                     dim3(static_cast<unsigned>(heads), static_cast<unsigned>(B), static_cast<unsigned>(n_seqs)),
                     dim3(64), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<uint16_t*>(x), x_row_stride,
                     reinterpret_cast<const uint16_t*>(weight), B, heads, head_dim, p, rope_theta, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_attn_batch(const R4dxInkling2DsparkAttnBatchArgs* a, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_attn_batch";
  if (a == nullptr || a->n_seqs <= 0 || a->B <= 0) return;
  if (a->n_seqs > 16 || a->q == 0 || a->k_block == 0 || a->v_block == 0 || a->out == 0 || a->head_dim != 128 ||
      a->kv_heads <= 0 || a->q_heads % a->kv_heads != 0)
    Fail(fn, "invalid args");
  hipLaunchKernelGGL(DsparkAttnBatchKernel,
                     dim3(static_cast<unsigned>(a->q_heads), static_cast<unsigned>(a->B),
                          static_cast<unsigned>(a->n_seqs)),
                     dim3(128), 0, reinterpret_cast<hipStream_t>(stream), *a);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_markov_step_batch_bf16(int64_t markov_w1_dev, int64_t prev_tok_dev, int64_t vocab_size,
                                                 int64_t state_in, int64_t head_proj_f32, int64_t head_proj_stride,
                                                 const R4dxInkling2Ptrs16* frnn_ptrs, int64_t w_rnn2r, int64_t rnn_bias,
                                                 int64_t state_out, int64_t latent_out, int n_seqs, int R,
                                                 int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_markov_step_batch_bf16";
  if (n_seqs <= 0 || R <= 0) return;
  if (n_seqs > 16 || markov_w1_dev == 0 || prev_tok_dev == 0 || vocab_size < 1 || state_in == 0 ||
      frnn_ptrs == nullptr || w_rnn2r == 0 || state_out == 0 || latent_out == 0)
    Fail(fn, "invalid args");
  hipLaunchKernelGGL(DsparkMarkovStepBatchKernel, dim3(static_cast<unsigned>(R), static_cast<unsigned>(n_seqs)),
                     dim3(96), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(markov_w1_dev),
                     reinterpret_cast<const int32_t*>(prev_tok_dev), vocab_size,
                     reinterpret_cast<const uint16_t*>(state_in), reinterpret_cast<const float*>(head_proj_f32),
                     head_proj_stride, *frnn_ptrs, reinterpret_cast<const uint16_t*>(w_rnn2r),
                     reinterpret_cast<const uint16_t*>(rnn_bias), reinterpret_cast<uint16_t*>(state_out),
                     reinterpret_cast<uint16_t*>(latent_out), R);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_add_argmax_rows_bf16(int64_t base, int64_t base_row_stride, int64_t delta,
                                               int64_t delta_row_stride, int64_t bias, int64_t ws,
                                               int64_t out_pairs_or_idx, int write_pair, int rows, int n,
                                               int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_add_argmax_rows_bf16";
  if (rows <= 0 || n <= 0) return;
  if (base == 0 || ws == 0 || out_pairs_or_idx == 0) Fail(fn, "null pointer");
  const int nblocks =
      static_cast<int>(std::min<int64_t>(kDsparkArgmaxBlocks, (n + kThreads - 1) / kThreads));
  float* part_val = reinterpret_cast<float*>(ws);
  int32_t* part_idx =
      reinterpret_cast<int32_t*>(ws + static_cast<int64_t>(rows) * kDsparkArgmaxBlocks * sizeof(float));
  hipStream_t sr = reinterpret_cast<hipStream_t>(stream);
  hipLaunchKernelGGL(DsparkAddArgmaxRowsPartKernel, dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, sr, reinterpret_cast<const uint16_t*>(base), base_row_stride,
                     reinterpret_cast<const uint16_t*>(delta), delta_row_stride, reinterpret_cast<const uint16_t*>(bias),
                     part_val, part_idx, nblocks, n);
  CheckLaunch(fn);
  hipLaunchKernelGGL(DsparkAddArgmaxRowsFinalKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0, sr, part_val,
                     part_idx, reinterpret_cast<int32_t*>(out_pairs_or_idx), write_pair, nblocks);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_mix4_rmsnorm_batch_bf16(int64_t tap0, int64_t tap1, int64_t tap2, int64_t tap3,
                                                  const float* coeffs_16, const int64_t* weights_4,
                                                  const int64_t* outs_4, const R4dxInkling2BatchDesc* desc,
                                                  int64_t stream, int H, float eps) {
  const char* fn = "r4dx_inkling2_dspark_mix4_rmsnorm_batch_bf16";
  if (desc == nullptr || desc->n_seqs <= 0 || desc->total_rows <= 0) return;
  if (desc->n_seqs > 16 || tap0 == 0 || tap1 == 0 || tap2 == 0 || tap3 == 0 || coeffs_16 == nullptr ||
      weights_4 == nullptr || outs_4 == nullptr || H < 1)
    Fail(fn, "invalid args");
  DsparkMix4BatchArgs args{};
  args.desc = *desc;
  int cur_off = 0;
  for (int b = 0; b < desc->n_seqs; ++b) {
    args.out_off[b] = cur_off;
    cur_off += desc->len[b];
  }
  for (int l = 0; l < 4; ++l) {
    if (weights_4[l] == 0 || outs_4[l] == 0) Fail(fn, "null layer pointer");
    for (int k = 0; k < 4; ++k) args.c[l][k] = coeffs_16[l * 4 + k];
    args.w[l] = reinterpret_cast<const uint16_t*>(weights_4[l]);
    args.out[l] = reinterpret_cast<uint16_t*>(outs_4[l]);
  }
  const int gx = std::max(desc->total_rows, desc->n_seqs);
  hipLaunchKernelGGL(DsparkMix4RmsNormBatchKernel, dim3(static_cast<unsigned>(gx), 4u), dim3(kThreads), 0,
                     reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(tap0),
                     reinterpret_cast<const uint16_t*>(tap1), reinterpret_cast<const uint16_t*>(tap2),
                     reinterpret_cast<const uint16_t*>(tap3), args, H, eps);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_ctx_kv_write_batch(const R4dxInkling2DsparkCtxKvBatchArgs* a, int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_ctx_kv_write_batch";
  if (a == nullptr || a->n_layers <= 0 || a->desc.n_seqs <= 0 || a->desc.total_rows <= 0 || a->kv_heads <= 0) return;
  if (a->n_layers > 4 || a->desc.n_seqs > 16 || a->head_dim != 128) Fail(fn, "invalid dimensions");
  R4dxInkling2DsparkCtxKvBatchArgs ca = *a;
  // Convert desc.row_off[b] into contiguous out_off matching kv_in[layer] packed rows [0..total_rows).
  int cur_off = 0;
  for (int b = 0; b < ca.desc.n_seqs; ++b) {
    ca.desc.row_off[b] = cur_off;
    cur_off += ca.desc.len[b];
  }
  for (int l = 0; l < ca.n_layers; ++l) {
    if (ca.slots[l] <= 0 || ca.kv_in[l] == 0) Fail(fn, "invalid layer args");
  }
  hipLaunchKernelGGL(DsparkCtxKvWriteBatchKernel,
                     dim3(static_cast<unsigned>(ca.kv_heads), static_cast<unsigned>(ca.desc.total_rows),
                          static_cast<unsigned>(2 * ca.n_layers)),
                     dim3(64), 0, reinterpret_cast<hipStream_t>(stream), ca);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_scatter_rows_f32(int64_t src, const R4dxInkling2Ptrs16* dst_ptrs, int n_seqs, int cols,
                                           int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_scatter_rows_f32";
  if (n_seqs <= 0 || cols <= 0) return;
  if (src == 0 || dst_ptrs == nullptr || n_seqs > 16) Fail(fn, "invalid args");
  hipLaunchKernelGGL(DsparkScatterRowsKernel<float>,
                     dim3(static_cast<unsigned>((cols + kThreads - 1) / kThreads), static_cast<unsigned>(n_seqs)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const float*>(src),
                     *dst_ptrs, cols);
  CheckLaunch(fn);
}

void r4dx_inkling2_dspark_scatter_rows_bf16(int64_t src, const R4dxInkling2Ptrs16* dst_ptrs, int n_seqs, int cols,
                                            int64_t stream) {
  const char* fn = "r4dx_inkling2_dspark_scatter_rows_bf16";
  if (n_seqs <= 0 || cols <= 0) return;
  if (src == 0 || dst_ptrs == nullptr || n_seqs > 16) Fail(fn, "invalid args");
  hipLaunchKernelGGL(DsparkScatterRowsKernel<uint16_t>,
                     dim3(static_cast<unsigned>((cols + kThreads - 1) / kThreads), static_cast<unsigned>(n_seqs)),
                     dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<const uint16_t*>(src),
                     *dst_ptrs, cols);
  CheckLaunch(fn);
}

}  // extern "C"
