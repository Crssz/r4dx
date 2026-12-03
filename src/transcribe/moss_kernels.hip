#include "moss_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_gdn_wmma.h"
#include "r4dx/core/dtype.hpp"

namespace {

constexpr int kWave = 32;

using v2bf16 = unsigned short __attribute__((ext_vector_type(2)));
using uint4v = unsigned int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ unsigned short f32_to_bf16_rtne(float f) {
  return r4dx::core::FloatToBf16(f);
}

__device__ __forceinline__ unsigned int pack2_bf16(float a, float b) {
  return static_cast<unsigned int>(f32_to_bf16_rtne(a)) |
         (static_cast<unsigned int>(f32_to_bf16_rtne(b)) << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v += __shfl_xor(v, mask, kWave);
  }
  return v;
}

__device__ __forceinline__ float dot8_bf16(uint4v a, uint4v b, float s = 0.0f) {
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s) : "v"(a[i]), "v"(b[i]));
  }
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s = fmaf(__builtin_bit_cast(float, (a[i] & 0xffffu) << 16),
             __builtin_bit_cast(float, (b[i] & 0xffffu) << 16), s);
    s = fmaf(__builtin_bit_cast(float, a[i] & 0xffff0000u),
             __builtin_bit_cast(float, b[i] & 0xffff0000u), s);
  }
#endif
  return s;
}

__device__ __forceinline__ float apply_act(float v, int act) {
  if (act == 1) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  } else if (act == 2) {
    return v / (1.0f + expf(-v));
  }
  return v;
}

// ---- 1. LDS-Tiled WMMA BF16 GEMM with Fused Bias / Activation / Residual ----------------------

template <int BM, int BN, int BK, int WY, int WX>
__global__ __launch_bounds__(WY * WX * kWave) void MossGemmTiledBf16Kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    const unsigned short* __restrict__ bias, const unsigned short* __restrict__ residual,
    unsigned short* __restrict__ C, int M, int K, int N, int act) {
  constexpr int kStride = BK + 8;  // 40 shorts = 80B, avoids LDS bank conflicts
  __shared__ __align__(16) unsigned short sh_A[BM][kStride];
  __shared__ __align__(16) unsigned short sh_B[BN][kStride];

  constexpr int kThreads = WY * WX * kWave;
  constexpr int kWm = (BM / WY) / 16;
  constexpr int kWn = (BN / WX) / 16;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int wy = wave / WX;
  const int wx = wave % WX;

  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * BN;

  v8f acc[kWm][kWn];
#pragma unroll
  for (int wm = 0; wm < kWm; ++wm) {
#pragma unroll
    for (int wn = 0; wn < kWn; ++wn) {
      acc[wm][wn] = (v8f)(0.0f);
    }
  }

  constexpr int kLoadA = (BM * BK) / 8;
  constexpr int kLoadB = (BN * BK) / 8;
  constexpr int kK8 = BK / 8;

  for (int kb = 0; kb < K; kb += BK) {
#pragma unroll
    for (int i = tid; i < kLoadA; i += kThreads) {
      const int r = i / kK8;
      const int c8 = (i % kK8) * 8;
      const int mg = m0 + r;
      const int kg = kb + c8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (mg < M && kg < K) {
        v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(mg) * K + kg);
      }
      *reinterpret_cast<uint4*>(&sh_A[r][c8]) = v;
    }
#pragma unroll
    for (int i = tid; i < kLoadB; i += kThreads) {
      const int r = i / kK8;
      const int c8 = (i % kK8) * 8;
      const int ng = n0 + r;
      const int kg = kb + c8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (ng < N && kg < K) {
        v = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(ng) * K + kg);
      }
      *reinterpret_cast<uint4*>(&sh_B[r][c8]) = v;
    }
    lds_barrier();

    const int k_iters = (K - kb >= BK) ? 2 : 1;
    for (int ks = 0; ks < k_iters; ++ks) {
      v8bf af[kWm];
      v8bf bf[kWn];
#pragma unroll
      for (int wm = 0; wm < kWm; ++wm) {
        af[wm] = frag(&sh_A[0][0], kStride, (wy * kWm + wm) * 16, ks * 16, lane);
      }
#pragma unroll
      for (int wn = 0; wn < kWn; ++wn) {
        bf[wn] = frag(&sh_B[0][0], kStride, (wx * kWn + wn) * 16, ks * 16, lane);
      }
#pragma unroll
      for (int wm = 0; wm < kWm; ++wm) {
#pragma unroll
        for (int wn = 0; wn < kWn; ++wn) {
          acc[wm][wn] = mma(af[wm], bf[wn], acc[wm][wn]);
        }
      }
    }
    lds_barrier();
  }

  const int n_lane = lane & 15;
  const int m_half = 8 * (lane >> 4);
#pragma unroll
  for (int wn = 0; wn < kWn; ++wn) {
    const int ng = n0 + (wx * kWn + wn) * 16 + n_lane;
    if (ng >= N) continue;
    const float bval = (bias != nullptr) ? bf2f(bias[ng]) : 0.0f;
#pragma unroll
    for (int wm = 0; wm < kWm; ++wm) {
      const int m_base = m0 + (wy * kWm + wm) * 16 + m_half;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int mg = m_base + e;
        if (mg < M) {
          float v = acc[wm][wn][e] + bval;
          if (act != 0) v = apply_act(v, act);
          if (residual != nullptr) {
            v += bf2f(residual[static_cast<size_t>(mg) * N + ng]);
          }
          C[static_cast<size_t>(mg) * N + ng] = f32_to_bf16_rtne(v);
        }
      }
    }
  }
}

// ---- 2. M = 1 MatVecs (Vectorized uint4v, fdot2, Non-Temporal Weights & Fused Res+RMS) --------

template <int WAVES>
__device__ __forceinline__ void BlockResRmsToSmem(
    const unsigned short* __restrict__ hidden_in, const unsigned short* __restrict__ sub,
    unsigned short* __restrict__ hidden_out, const unsigned short* __restrict__ norm_w,
    uint4v* sh_x, int K, float eps) {
  __shared__ float sh_ss[WAVES];
  constexpr int kThreads = WAVES * kWave;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int k8 = K >> 3;
  const uint4v* h4 = reinterpret_cast<const uint4v*>(hidden_in);
  const uint4v* s4 = reinterpret_cast<const uint4v*>(sub);
  const uint4v* nw4 = reinterpret_cast<const uint4v*>(norm_w);
  uint4v* ho4 = reinterpret_cast<uint4v*>(hidden_out);
  const bool write_out = (sub != nullptr && hidden_out != nullptr && blockIdx.x == 0);

  if (k8 <= kThreads) {
    float f[8];
    float ss = 0.0f;
    if (tid < k8) {
      const uint4v hv = h4[tid];
      if (sub != nullptr) {
        const uint4v sv = s4[tid];
        uint4v out_h;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = __builtin_bit_cast(float, (hv[i] & 0xffffu) << 16) +
                           __builtin_bit_cast(float, (sv[i] & 0xffffu) << 16);
          const float a1 = __builtin_bit_cast(float, hv[i] & 0xffff0000u) +
                           __builtin_bit_cast(float, sv[i] & 0xffff0000u);
          f[2 * i] = a0;
          f[2 * i + 1] = a1;
          ss += a0 * a0 + a1 * a1;
          if (write_out) out_h[i] = pack2_bf16(a0, a1);
        }
        if (write_out) ho4[tid] = out_h;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = __builtin_bit_cast(float, (hv[i] & 0xffffu) << 16);
          const float a1 = __builtin_bit_cast(float, hv[i] & 0xffff0000u);
          f[2 * i] = a0;
          f[2 * i + 1] = a1;
          ss += a0 * a0 + a1 * a1;
        }
      }
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) sh_ss[wave] = ss;
    __syncthreads();

    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) total_ss += sh_ss[w];
    const float rstd = rsqrtf(total_ss / static_cast<float>(K) + eps);

    if (tid < k8) {
      const uint4v nw = nw4[tid];
      uint4v nx;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float w0 = __builtin_bit_cast(float, (nw[i] & 0xffffu) << 16);
        const float w1 = __builtin_bit_cast(float, nw[i] & 0xffff0000u);
        nx[i] = pack2_bf16(f[2 * i] * rstd * w0, f[2 * i + 1] * rstd * w1);
      }
      sh_x[tid] = nx;
    }
    __syncthreads();
  } else {
    float ss = 0.0f;
    for (int idx = tid; idx < k8; idx += kThreads) {
      const uint4v hv = h4[idx];
      uint4v hbuf;
      if (sub != nullptr) {
        const uint4v sv = s4[idx];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = __builtin_bit_cast(float, (hv[i] & 0xffffu) << 16) +
                           __builtin_bit_cast(float, (sv[i] & 0xffffu) << 16);
          const float a1 = __builtin_bit_cast(float, hv[i] & 0xffff0000u) +
                           __builtin_bit_cast(float, sv[i] & 0xffff0000u);
          ss += a0 * a0 + a1 * a1;
          hbuf[i] = pack2_bf16(a0, a1);
        }
        if (write_out) ho4[idx] = hbuf;
      } else {
        hbuf = hv;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = __builtin_bit_cast(float, (hv[i] & 0xffffu) << 16);
          const float a1 = __builtin_bit_cast(float, hv[i] & 0xffff0000u);
          ss += a0 * a0 + a1 * a1;
        }
      }
      sh_x[idx] = hbuf;
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) sh_ss[wave] = ss;
    __syncthreads();

    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) total_ss += sh_ss[w];
    const float rstd = rsqrtf(total_ss / static_cast<float>(K) + eps);

    for (int idx = tid; idx < k8; idx += kThreads) {
      const uint4v hv = sh_x[idx];
      const uint4v nw = nw4[idx];
      uint4v nx;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float h0 = __builtin_bit_cast(float, (hv[i] & 0xffffu) << 16);
        const float h1 = __builtin_bit_cast(float, hv[i] & 0xffff0000u);
        const float w0 = __builtin_bit_cast(float, (nw[i] & 0xffffu) << 16);
        const float w1 = __builtin_bit_cast(float, nw[i] & 0xffff0000u);
        nx[i] = pack2_bf16(h0 * rstd * w0, h1 * rstd * w1);
      }
      sh_x[idx] = nx;
    }
    __syncthreads();
  }
}

template <int ROWS_PER_WAVE>
__global__ __launch_bounds__(128) void MatVecBf16Kernel(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out, int K, int N) {
  constexpr int kWaves = 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int n0 = (static_cast<int>(blockIdx.x) * kWaves + wave) * ROWS_PER_WAVE;
  if (n0 >= N) return;

  const int k8 = K / 8;
  const uint4v* x4 = reinterpret_cast<const uint4v*>(x);

  float acc[ROWS_PER_WAVE];
  const uint4v* wp[ROWS_PER_WAVE];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    acc[r] = 0.0f;
    const int nr = (n0 + r < N) ? (n0 + r) : n0;
    wp[r] = reinterpret_cast<const uint4v*>(w + static_cast<size_t>(nr) * K);
  }

  for (int i = lane; i < k8; i += kWave) {
    const uint4v xv = x4[i];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      acc[r] = dot8_bf16(xv, __builtin_nontemporal_load(wp[r] + i), acc[r]);
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    acc[r] = warp_reduce_sum(acc[r]);
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      if (n0 + r < N) {
        out[n0 + r] = f32_to_bf16_rtne(acc[r]);
      }
    }
  }
}

__global__ __launch_bounds__(128) void MatVecQkvM1Kernel(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w_qkv,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out,
    unsigned short* __restrict__ v_out, int K, int q_dim, int kv_dim) {
  constexpr int kWaves = 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int total_n = q_dim + 2 * kv_dim;
  const int n = static_cast<int>(blockIdx.x) * kWaves + wave;
  if (n >= total_n) return;

  const int k8 = K / 8;
  const uint4v* x4 = reinterpret_cast<const uint4v*>(x);
  const uint4v* wp = reinterpret_cast<const uint4v*>(w_qkv + static_cast<size_t>(n) * K);

  float acc = 0.0f;
  for (int i = lane; i < k8; i += kWave) {
    acc = dot8_bf16(x4[i], __builtin_nontemporal_load(wp + i), acc);
  }
  acc = warp_reduce_sum(acc);

  if (lane == 0) {
    const unsigned short bf = f32_to_bf16_rtne(acc);
    if (n < q_dim) {
      q_out[n] = bf;
    } else if (n < q_dim + kv_dim) {
      k_out[n - q_dim] = bf;
    } else {
      v_out[n - q_dim - kv_dim] = bf;
    }
  }
}

__global__ __launch_bounds__(128) void ResRmsMatVecQkvM1Kernel(
    const unsigned short* __restrict__ hidden_in, const unsigned short* __restrict__ sub,
    unsigned short* __restrict__ hidden_out, const unsigned short* __restrict__ norm_w,
    const unsigned short* __restrict__ w_qkv, unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out, int K, int q_dim,
    int kv_dim, float eps) {
  extern __shared__ uint4v sh_x[];
  BlockResRmsToSmem<4>(hidden_in, sub, hidden_out, norm_w, sh_x, K, eps);

  constexpr int kWaves = 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int total_n = q_dim + 2 * kv_dim;
  const int n = static_cast<int>(blockIdx.x) * kWaves + wave;
  if (n >= total_n) return;

  const int k8 = K / 8;
  const uint4v* wp = reinterpret_cast<const uint4v*>(w_qkv + static_cast<size_t>(n) * K);

  float acc = 0.0f;
  for (int i = lane; i < k8; i += kWave) {
    acc = dot8_bf16(sh_x[i], __builtin_nontemporal_load(wp + i), acc);
  }
  acc = warp_reduce_sum(acc);

  if (lane == 0) {
    const unsigned short bf = f32_to_bf16_rtne(acc);
    if (n < q_dim) {
      q_out[n] = bf;
    } else if (n < q_dim + kv_dim) {
      k_out[n - q_dim] = bf;
    } else {
      v_out[n - q_dim - kv_dim] = bf;
    }
  }
}

__global__ __launch_bounds__(128) void MatVecGateUpSiluM1Kernel(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w_gate_up,
    unsigned short* __restrict__ act_out, int K, int intermediate) {
  constexpr int kWaves = 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int i0 = static_cast<int>(blockIdx.x) * kWaves + wave;
  if (i0 >= intermediate) return;

  const int k8 = K / 8;
  const uint4v* x4 = reinterpret_cast<const uint4v*>(x);
  const uint4v* wg = reinterpret_cast<const uint4v*>(w_gate_up + static_cast<size_t>(i0) * K);
  const uint4v* wu =
      reinterpret_cast<const uint4v*>(w_gate_up + static_cast<size_t>(intermediate + i0) * K);

  float g = 0.0f, u = 0.0f;
  for (int i = lane; i < k8; i += kWave) {
    const uint4v xv = x4[i];
    g = dot8_bf16(xv, __builtin_nontemporal_load(wg + i), g);
    u = dot8_bf16(xv, __builtin_nontemporal_load(wu + i), u);
  }
  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);

  if (lane == 0) {
    act_out[i0] = f32_to_bf16_rtne((g / (1.0f + expf(-g))) * u);
  }
}

__global__ __launch_bounds__(128) void ResRmsMatVecGateUpSiluM1Kernel(
    const unsigned short* __restrict__ hidden_in, const unsigned short* __restrict__ sub,
    unsigned short* __restrict__ hidden_out, const unsigned short* __restrict__ norm_w,
    const unsigned short* __restrict__ w_gate_up, unsigned short* __restrict__ act_out, int K,
    int intermediate, float eps) {
  extern __shared__ uint4v sh_x[];
  BlockResRmsToSmem<4>(hidden_in, sub, hidden_out, norm_w, sh_x, K, eps);

  constexpr int kWaves = 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int i0 = static_cast<int>(blockIdx.x) * kWaves + wave;
  if (i0 >= intermediate) return;

  const int k8 = K / 8;
  const uint4v* wg = reinterpret_cast<const uint4v*>(w_gate_up + static_cast<size_t>(i0) * K);
  const uint4v* wu =
      reinterpret_cast<const uint4v*>(w_gate_up + static_cast<size_t>(intermediate + i0) * K);

  float g = 0.0f, u = 0.0f;
  for (int i = lane; i < k8; i += kWave) {
    const uint4v xv = sh_x[i];
    g = dot8_bf16(xv, __builtin_nontemporal_load(wg + i), g);
    u = dot8_bf16(xv, __builtin_nontemporal_load(wu + i), u);
  }
  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);

  if (lane == 0) {
    act_out[i0] = f32_to_bf16_rtne((g / (1.0f + expf(-g))) * u);
  }
}

// ---- 3. Split QKV & im2col ---------------------------------------------------------------------

__global__ void SplitQkvBf16Kernel(const unsigned short* __restrict__ qkv,
                                   unsigned short* __restrict__ q, unsigned short* __restrict__ k,
                                   unsigned short* __restrict__ v, int T, int q_dim, int kv_dim) {
  const int total_cols = q_dim + 2 * kv_dim;
  const size_t total = static_cast<size_t>(T) * total_cols;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / total_cols);
  const int c = static_cast<int>(idx % total_cols);
  const unsigned short val = qkv[idx];
  if (c < q_dim) {
    q[static_cast<size_t>(t) * q_dim + c] = val;
  } else if (c < q_dim + kv_dim) {
    k[static_cast<size_t>(t) * kv_dim + (c - q_dim)] = val;
  } else {
    v[static_cast<size_t>(t) * kv_dim + (c - q_dim - kv_dim)] = val;
  }
}

__global__ void Im2ColChFirstKernel(const unsigned short* __restrict__ in_cl,
                                    unsigned short* __restrict__ out_lk, int C_in, int L_in,
                                    int L_out, int stride) {
  const size_t total = static_cast<size_t>(L_out) * C_in * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int k = static_cast<int>(idx % 3);
  const size_t rem = idx / 3;
  const int ic = static_cast<int>(rem % C_in);
  const int t = static_cast<int>(rem / C_in);
  const int in_t = t * stride + k - 1;
  out_lk[idx] = (in_t >= 0 && in_t < L_in)
                    ? in_cl[static_cast<size_t>(ic) * L_in + in_t]
                    : static_cast<unsigned short>(0);
}

__global__ void Im2ColTimeMajorKernel(const unsigned short* __restrict__ in_lc,
                                      unsigned short* __restrict__ out_lk, int L_in, int C_in,
                                      int L_out, int stride) {
  const size_t total = static_cast<size_t>(L_out) * C_in * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int k = static_cast<int>(idx % 3);
  const size_t rem = idx / 3;
  const int ic = static_cast<int>(rem % C_in);
  const int t = static_cast<int>(rem / C_in);
  const int in_t = t * stride + k - 1;
  out_lk[idx] = (in_t >= 0 && in_t < L_in)
                    ? in_lc[static_cast<size_t>(in_t) * C_in + ic]
                    : static_cast<unsigned short>(0);
}

// ---- 4. WMMA FlashAttention for Whisper (head_dim == 64, bidirectional) ------------------------

__global__ __launch_bounds__(128) void WhisperAttnWmmaKernel(
    const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
    const uint16_t* __restrict__ gv, uint16_t* __restrict__ go, int T, int heads, float scale) {
  typedef DT16<0> DK;  // Q/K in bf16
  typedef DT16<1> D;   // P/V in f16

  constexpr int HD = 64;
  constexpr int NKS = 4;
  constexpr int TILE = 64;
  constexpr int MT = TILE / 16;
  constexpr int NWARPS = 4;
  constexpr int NTHR = NWARPS * 32;
  constexpr int ROWS = NWARPS * 16;
  constexpr int KSTR = HD + 8;
  constexpr int VSTR = TILE + 8;
  constexpr int KGRP = TILE / 8;
  constexpr int DGRP = HD / 8;
  constexpr int NTR = KGRP * DGRP;
  constexpr int LGRP = NTHR / 8;
  constexpr int VPASS = NTR / LGRP;
  constexpr int KIA = TILE * DGRP;
  constexpr int KPA = KIA / NTHR;

  __shared__ __align__(16) uint16_t sK[TILE * KSTR];
  __shared__ __align__(16) uint16_t sV[HD * VSTR];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int c = lane & 15;
  const int h = lane >> 4;
  const int qb = static_cast<int>(blockIdx.x);
  const int hd = static_cast<int>(blockIdx.y);
  const int64_t hstride = static_cast<int64_t>(heads) * HD;
  const float mul = scale * 1.44269504089f;

  const int qpos = qb * ROWS + warp * 16 + c;
  const bool live = (qpos < T);
  const int qrow = live ? qpos : (T - 1);
  const uint16_t* qp = gq + static_cast<int64_t>(qrow) * hstride + static_cast<int64_t>(hd) * HD;

  DK::frag qf[NKS];
#pragma unroll
  for (int t = 0; t < NKS; ++t) {
    const uint4 u = *reinterpret_cast<const uint4*>(qp + 16 * t + 8 * h);
    qf[t] = DK::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
  }

  float m_ref = -3.0e38f;
  float soff = 3.0e38f;
  float l_i = 0.0f;
  v8f acc[NKS];
#pragma unroll
  for (int t = 0; t < NKS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  const int vj = tid & 7;
  const int lgi = tid >> 3;
  uint4 kreg[KPA], vreg[VPASS];

  auto fetchK = [&](int k0) {
#pragma unroll
    for (int p = 0; p < KPA; ++p) {
      const int i = tid + p * NTHR;
      const int key = i >> 3;
      const int g = i & 7;
      const int kk = (k0 + key < T) ? (k0 + key) : (T - 1);
      kreg[p] = *reinterpret_cast<const uint4*>(gk + static_cast<int64_t>(kk) * hstride +
                                                static_cast<int64_t>(hd) * HD + g * 8);
    }
  };
  auto storeK = [&]() {
#pragma unroll
    for (int p = 0; p < KPA; ++p) {
      const int i = tid + p * NTHR;
      *reinterpret_cast<uint4*>(&sK[(i >> 3) * KSTR + (i & 7) * 8]) = kreg[p];
    }
  };
  auto fetchV = [&](int k0) {
#pragma unroll
    for (int r = 0; r < VPASS; ++r) {
      const int u = lgi + r * LGRP;
      const int kg = u & (KGRP - 1);
      const int dg = u / KGRP;
      const int kk0 = k0 + kg * 8 + vj;
      const int kk = (kk0 < T) ? kk0 : (T - 1);
      vreg[r] = __builtin_bit_cast(
          uint4, load_tr_b128(gv + static_cast<int64_t>(kk) * hstride +
                              static_cast<int64_t>(hd) * HD + dg * 8));
    }
  };
  auto storeV = [&]() {
#pragma unroll
    for (int r = 0; r < VPASS; ++r) {
      const int u = lgi + r * LGRP;
      const int kg = u & (KGRP - 1);
      const int dg = u / KGRP;
      const uint4 v = vreg[r];
      *reinterpret_cast<uint4*>(&sV[(dg * 8 + vj) * VSTR + kg * 8]) = make_uint4(
          D::from_bf16w(v.x), D::from_bf16w(v.y), D::from_bf16w(v.z), D::from_bf16w(v.w));
    }
  };

  const int ntiles = (T + TILE - 1) / TILE;
  fetchV(0);
  fetchK(0);

  for (int ti = 0; ti < ntiles; ++ti) {
    const int k0 = ti * TILE;
    const bool tail = (k0 + TILE > T);
    lds_barrier();
    storeV();
    storeK();
    lds_barrier();
    if (ti + 1 < ntiles) {
      fetchV(k0 + TILE);
      fetchK(k0 + TILE);
    }

#pragma unroll 1
    for (int mt = 0; mt < MT; ++mt) {
      v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      const uint16_t* krow = &sK[(mt * 16 + c) * KSTR] + 8 * h;
#pragma unroll
      for (int g = 0; g < NKS; ++g) {
        const uint4 u = *reinterpret_cast<const uint4*>(krow + 16 * g);
        s = DK::wmma(DK::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w)), qf[g], s);
      }

      float sc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) sc[e] = s[e] * mul;
      if (tail) {
        const int kbase = k0 + mt * 16 + 8 * h;
#pragma unroll
        for (int e = 0; e < 8; ++e) sc[e] = (kbase + e < T) ? sc[e] : -INFINITY;
      }

      float smax = sc[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
      if (wave_any(smax > m_ref + D::GROW)) {
        const float rmax = fmaxf(smax, swap16(smax));
        const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < NKS; ++dt) {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        l_i *= alpha;
        m_ref = mnew;
        soff = -mnew;
      }

      uint32_t pw[4];
      const v2hf one = {(__fp16)1.0f, (__fp16)1.0f};
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const float p0 = ex2(sc[e] + soff);
        const float p1 = ex2(sc[e + 1] + soff);
        pw[e >> 1] = D::pk(p0, p1);
        l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf, pw[e >> 1]), one, l_i, false);
      }
      const D::frag p16 = D::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

      const uint16_t* vbase = &sV[c * VSTR + mt * 16] + 8 * h;
#pragma unroll
      for (int g = 0; g < NKS; ++g) {
        const uint4 u = *reinterpret_cast<const uint4*>(vbase + g * 16 * VSTR);
        acc[g] = D::wmma(D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w)), p16, acc[g]);
      }
    }
  }

  if (live) {
    const float ls = l_i + swap16(l_i);
    const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    uint16_t* op = go + static_cast<int64_t>(qpos) * hstride + static_cast<int64_t>(hd) * HD;
#pragma unroll
    for (int dt = 0; dt < NKS; ++dt) {
      uint32_t tw[4];
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        tw[e >> 1] = static_cast<uint32_t>(f32_to_bf16_rtne(acc[dt][e] * inv)) |
                     (static_cast<uint32_t>(f32_to_bf16_rtne(acc[dt][e + 1] * inv)) << 16);
      }
      *reinterpret_cast<uint4*>(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
    }
  }
}

// ---- 5. WMMA FlashAttention Causal GQA Prefill (head_dim == 128) ------------------------------

__global__ __launch_bounds__(128) void CausalGqaPrefillWmmaKernel(
    const uint16_t* __restrict__ gq, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, uint16_t* __restrict__ go, int pos0, int T,
    int q_heads, int kv_heads, float scale) {
  typedef DT16<0> DK;
  typedef DT16<1> D;

  constexpr int HD = 128;
  constexpr int NKS = 8;
  constexpr int TILE = 32;
  constexpr int MT = TILE / 16;  // 2
  constexpr int NWARPS = 4;
  constexpr int NTHR = NWARPS * 32;
  constexpr int ROWS = NWARPS * 16;  // 64
  constexpr int KSTR = HD + 8;       // 136
  constexpr int VSTR = TILE + 8;     // 40
  constexpr int KGRP = TILE / 8;     // 4
  constexpr int DGRP = HD / 8;       // 16
  constexpr int NTR = KGRP * DGRP;   // 64
  constexpr int LGRP = NTHR / 8;     // 16
  constexpr int VPASS = NTR / LGRP;  // 4
  constexpr int KIA = TILE * DGRP;   // 512
  constexpr int KPA = KIA / NTHR;    // 4

  __shared__ __align__(16) uint16_t sK[TILE * KSTR];
  __shared__ __align__(16) uint16_t sV[HD * VSTR];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int c = lane & 15;
  const int h = lane >> 4;
  const int qb = static_cast<int>(blockIdx.x);
  const int qh = static_cast<int>(blockIdx.y);
  const int kvh = qh / (q_heads / kv_heads);
  const int64_t q_stride = static_cast<int64_t>(q_heads) * HD;
  const int64_t kv_stride = static_cast<int64_t>(kv_heads) * HD;
  const float mul = scale * 1.44269504089f;

  const int q_local = qb * ROWS + warp * 16 + c;
  const bool live = (q_local < T);
  const int q_row = live ? q_local : (T - 1);
  const int q_pos_abs = pos0 + q_local;
  const int warp_max_q = pos0 + qb * ROWS + warp * 16 + 15;

  int blk_end_local = (qb + 1) * ROWS;
  if (blk_end_local > T) blk_end_local = T;
  const int max_k_blk = pos0 + blk_end_local - 1;
  const int ntiles = (max_k_blk + TILE) / TILE;

  const uint16_t* qp = gq + static_cast<int64_t>(q_row) * q_stride + static_cast<int64_t>(qh) * HD;
  DK::frag qf[NKS];
#pragma unroll
  for (int t = 0; t < NKS; ++t) {
    const uint4 u = *reinterpret_cast<const uint4*>(qp + 16 * t + 8 * h);
    qf[t] = DK::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
  }

  float m_ref = -3.0e38f;
  float soff = 3.0e38f;
  float l_i = 0.0f;
  v8f acc[NKS];
#pragma unroll
  for (int t = 0; t < NKS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  const int vj = tid & 7;
  const int lgi = tid >> 3;
  uint4 kreg[KPA], vreg[VPASS];

  auto fetchK = [&](int k0) {
#pragma unroll
    for (int p = 0; p < KPA; ++p) {
      const int i = tid + p * NTHR;
      const int key = i >> 4;
      const int g = i & 15;
      const int kk = (k0 + key <= max_k_blk) ? (k0 + key) : max_k_blk;
      kreg[p] = *reinterpret_cast<const uint4*>(k_cache + static_cast<int64_t>(kk) * kv_stride +
                                                static_cast<int64_t>(kvh) * HD + g * 8);
    }
  };
  auto storeK = [&]() {
#pragma unroll
    for (int p = 0; p < KPA; ++p) {
      const int i = tid + p * NTHR;
      *reinterpret_cast<uint4*>(&sK[(i >> 4) * KSTR + (i & 15) * 8]) = kreg[p];
    }
  };
  auto fetchV = [&](int k0) {
#pragma unroll
    for (int r = 0; r < VPASS; ++r) {
      const int u = lgi + r * LGRP;
      const int kg = u & (KGRP - 1);
      const int dg = u / KGRP;
      const int kk0 = k0 + kg * 8 + vj;
      const int kk = (kk0 <= max_k_blk) ? kk0 : max_k_blk;
      vreg[r] = __builtin_bit_cast(
          uint4, load_tr_b128(v_cache + static_cast<int64_t>(kk) * kv_stride +
                              static_cast<int64_t>(kvh) * HD + dg * 8));
    }
  };
  auto storeV = [&]() {
#pragma unroll
    for (int r = 0; r < VPASS; ++r) {
      const int u = lgi + r * LGRP;
      const int kg = u & (KGRP - 1);
      const int dg = u / KGRP;
      const uint4 v = vreg[r];
      *reinterpret_cast<uint4*>(&sV[(dg * 8 + vj) * VSTR + kg * 8]) = make_uint4(
          D::from_bf16w(v.x), D::from_bf16w(v.y), D::from_bf16w(v.z), D::from_bf16w(v.w));
    }
  };

  fetchV(0);
  fetchK(0);

  for (int ti = 0; ti < ntiles; ++ti) {
    const int k0 = ti * TILE;
    lds_barrier();
    storeV();
    storeK();
    lds_barrier();
    if (ti + 1 < ntiles) {
      fetchV(k0 + TILE);
      fetchK(k0 + TILE);
    }

    if (k0 > warp_max_q) continue;

    const bool check_causal = (k0 + TILE - 1 > pos0 + qb * ROWS + warp * 16);

#pragma unroll 1
    for (int mt = 0; mt < MT; ++mt) {
      v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      const uint16_t* krow = &sK[(mt * 16 + c) * KSTR] + 8 * h;
#pragma unroll
      for (int g = 0; g < NKS; ++g) {
        const uint4 u = *reinterpret_cast<const uint4*>(krow + 16 * g);
        s = DK::wmma(DK::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w)), qf[g], s);
      }

      float sc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) sc[e] = s[e] * mul;
      if (check_causal) {
        const int kbase = k0 + mt * 16 + 8 * h;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (kbase + e > q_pos_abs) sc[e] = -INFINITY;
        }
      }

      float smax = sc[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
      if (wave_any(smax > m_ref + D::GROW)) {
        const float rmax = fmaxf(smax, swap16(smax));
        const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < NKS; ++dt) {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        l_i *= alpha;
        m_ref = mnew;
        soff = -mnew;
      }

      uint32_t pw[4];
      const v2hf one = {(__fp16)1.0f, (__fp16)1.0f};
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const float p0 = ex2(sc[e] + soff);
        const float p1 = ex2(sc[e + 1] + soff);
        pw[e >> 1] = D::pk(p0, p1);
        l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf, pw[e >> 1]), one, l_i, false);
      }
      const D::frag p16 = D::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

      const uint16_t* vbase = &sV[c * VSTR + mt * 16] + 8 * h;
#pragma unroll
      for (int g = 0; g < NKS; ++g) {
        const uint4 u = *reinterpret_cast<const uint4*>(vbase + g * 16 * VSTR);
        acc[g] = D::wmma(D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w)), p16, acc[g]);
      }
    }
  }

  if (live) {
    const float ls = l_i + swap16(l_i);
    const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    uint16_t* op = go + static_cast<int64_t>(q_local) * q_stride + static_cast<int64_t>(qh) * HD;
#pragma unroll
    for (int dt = 0; dt < NKS; ++dt) {
      uint32_t tw[4];
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        tw[e >> 1] = static_cast<uint32_t>(f32_to_bf16_rtne(acc[dt][e] * inv)) |
                     (static_cast<uint32_t>(f32_to_bf16_rtne(acc[dt][e + 1] * inv)) << 16);
      }
      *reinterpret_cast<uint4*>(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
    }
  }
}

// ---- 6. Elementwise SiLU, Scatter Audio, KV Append ----------------------------------------------

__global__ void SiluBf16Kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ out,
                               int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = bf2f(x[i]);
  out[i] = f32_to_bf16_rtne(v / (1.0f + expf(-v)));
}

__global__ void ScatterAudioBf16Kernel(unsigned short* __restrict__ hidden,
                                       const unsigned short* __restrict__ audio_embeds,
                                       const int32_t* __restrict__ audio_positions, int n_audio,
                                       int hidden_size) {
  const int i = static_cast<int>(blockIdx.y);
  if (i >= n_audio) return;
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= hidden_size) return;
  const int pos = audio_positions[i];
  hidden[static_cast<size_t>(pos) * hidden_size + d] =
      audio_embeds[static_cast<size_t>(i) * hidden_size + d];
}

__global__ void KvAppendBf16Kernel(const unsigned short* __restrict__ k_in,
                                   const unsigned short* __restrict__ v_in,
                                   unsigned short* __restrict__ k_cache,
                                   unsigned short* __restrict__ v_cache, int pos0, int T,
                                   int stride_elems) {
  const size_t total = static_cast<size_t>(T) * stride_elems;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const size_t dst = static_cast<size_t>(pos0) * stride_elems + idx;
  k_cache[dst] = k_in[idx];
  v_cache[dst] = v_in[idx];
}

// ---- 7. Fused Qwen3 Decode Precore & Coalesced GQA Decode (Device-Pos Capturable) ---------------

__global__ __launch_bounds__(64) void Qwen3AttnPrecoreDevKernel(
    unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, const unsigned short* __restrict__ q_norm,
    const unsigned short* __restrict__ k_norm, const int32_t* __restrict__ pos_dev,
    unsigned short* __restrict__ k_cache, unsigned short* __restrict__ v_cache, int q_heads,
    int kv_heads, float rms_eps, float rope_theta) {
  constexpr int kHd = 128;
  constexpr int kHalf = 64;
  __shared__ float sh_sum[2];

  const int i = static_cast<int>(threadIdx.x);  // 0..63
  const int b = static_cast<int>(blockIdx.x);
  const bool is_q = (b < q_heads);
  const int h = is_q ? b : (b - q_heads);

  const unsigned short* src = is_q ? (q + h * kHd) : (k + h * kHd);
  const unsigned short* nw = is_q ? q_norm : k_norm;

  const float x0 = bf2f(src[i]);
  const float x1 = bf2f(src[i + kHalf]);

  float s = x0 * x0 + x1 * x1;
  s = warp_reduce_sum(s);
  if ((i & 31) == 0) sh_sum[i >> 5] = s;
  __syncthreads();
  const float total_ss = sh_sum[0] + sh_sum[1];
  const float rstd = rsqrtf(total_ss / static_cast<float>(kHd) + rms_eps);

  const float nx0 = x0 * rstd * bf2f(nw[i]);
  const float nx1 = x1 * rstd * bf2f(nw[i + kHalf]);

  const int32_t pos = *pos_dev;
  const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(kHd));
  float sin_a, cos_a;
  sincosf(static_cast<float>(pos) * inv_freq, &sin_a, &cos_a);

  const unsigned short rx0 = f32_to_bf16_rtne(nx0 * cos_a - nx1 * sin_a);
  const unsigned short rx1 = f32_to_bf16_rtne(nx1 * cos_a + nx0 * sin_a);

  if (is_q) {
    unsigned short* dst = q + h * kHd;
    dst[i] = rx0;
    dst[i + kHalf] = rx1;
  } else {
    const size_t cache_off = (static_cast<size_t>(pos) * kv_heads + h) * kHd;
    k_cache[cache_off + i] = rx0;
    k_cache[cache_off + i + kHalf] = rx1;
    const unsigned short* vh = v + h * kHd;
    v_cache[cache_off + i] = vh[i];
    v_cache[cache_off + i + kHalf] = vh[i + kHalf];
  }
}

__device__ __forceinline__ void Load4Bf16(const unsigned short* p, float& f0, float& f1, float& f2,
                                          float& f3) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  f0 = bf2f(static_cast<unsigned short>(u.x & 0xffffu));
  f1 = bf2f(static_cast<unsigned short>(u.x >> 16));
  f2 = bf2f(static_cast<unsigned short>(u.y & 0xffffu));
  f3 = bf2f(static_cast<unsigned short>(u.y >> 16));
}

__global__ __launch_bounds__(256) void CausalGqaDecodeBf16Kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache, unsigned short* __restrict__ out,
    const int32_t* __restrict__ pos_dev, int kv_len_imm, int q_heads, int kv_heads, float scale) {
  constexpr int kWaves = 8;
  constexpr int kHd = 128;
  __shared__ float sh_m[kWaves];
  __shared__ float sh_l[kWaves];
  __shared__ float sh_o[kWaves][kHd];

  const int kv_len = (pos_dev != nullptr) ? (*pos_dev + 1) : kv_len_imm;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int qh = static_cast<int>(blockIdx.x);
  const int kvh = qh / (q_heads / kv_heads);
  const int d0 = lane * 4;

  float q0, q1, q2, q3;
  Load4Bf16(q + static_cast<size_t>(qh) * kHd + d0, q0, q1, q2, q3);

  float m = -1e30f;
  float l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int pos = wave; pos < kv_len; pos += kWaves) {
    const size_t kv_base = (static_cast<size_t>(pos) * kv_heads + kvh) * kHd + d0;
    float k0, k1, k2, k3;
    Load4Bf16(k_cache + kv_base, k0, k1, k2, k3);
    const float score = warp_reduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
    const float p = expf(score - m_new);
    l = l * alpha + p;
    m = m_new;

    float v0, v1, v2, v3;
    Load4Bf16(v_cache + kv_base, v0, v1, v2, v3);
    o0 = o0 * alpha + p * v0;
    o1 = o1 * alpha + p * v1;
    o2 = o2 * alpha + p * v2;
    o3 = o3 * alpha + p * v3;
  }

  if (lane == 0) {
    sh_m[wave] = m;
    sh_l[wave] = l;
  }
  sh_o[wave][d0 + 0] = o0;
  sh_o[wave][d0 + 1] = o1;
  sh_o[wave][d0 + 2] = o2;
  sh_o[wave][d0 + 3] = o3;
  __syncthreads();

  if (wave == 0) {
    float gm = -1e30f;
    float gl = 0.0f;
    float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      const float wl = sh_l[w];
      if (wl <= 0.0f) continue;
      const float wm = sh_m[w];
      const float m_new = fmaxf(gm, wm);
      const float a_prev = (gl > 0.0f) ? expf(gm - m_new) : 0.0f;
      const float a_cur = expf(wm - m_new);
      gl = gl * a_prev + wl * a_cur;
      gm = m_new;
      go0 = go0 * a_prev + sh_o[w][d0 + 0] * a_cur;
      go1 = go1 * a_prev + sh_o[w][d0 + 1] * a_cur;
      go2 = go2 * a_prev + sh_o[w][d0 + 2] * a_cur;
      go3 = go3 * a_prev + sh_o[w][d0 + 3] * a_cur;
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t o_base = static_cast<size_t>(qh) * kHd + d0;
    out[o_base + 0] = f32_to_bf16_rtne(go0 * inv_l);
    out[o_base + 1] = f32_to_bf16_rtne(go1 * inv_l);
    out[o_base + 2] = f32_to_bf16_rtne(go2 * inv_l);
    out[o_base + 3] = f32_to_bf16_rtne(go3 * inv_l);
  }
}

// ---- 7b. Split-K GQA Decode (GQA-grouped KV reuse, uint4v loads, fdot2, exp2f) ---------------

template <int GQA>
__global__ __launch_bounds__(256) void GqaSplitPass1Kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache, float* __restrict__ partial,
    const int32_t* __restrict__ pos_dev, int kv_len_imm, int q_heads, int kv_heads, int splits,
    float scale) {
  constexpr int kHd = 128;
  constexpr int kHalfWaves = 16;
  __shared__ float sh_m[GQA][kHalfWaves];
  __shared__ float sh_l[GQA][kHalfWaves];
  __shared__ float sh_o[GQA][kHalfWaves][kHd];

  const int kv_len = (pos_dev != nullptr) ? (*pos_dev + 1) : kv_len_imm;
  const int kvh = static_cast<int>(blockIdx.x);
  const int sp = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int sw = tid >> 4;
  const int lane16 = tid & 15;

  const int chunk = (kv_len + splits - 1) / splits;
  const int p_start = sp * chunk;
  const int p_end = min(kv_len, p_start + chunk);

  const float scale_log2 = scale * 1.4426950408889634f;
  const int qh0 = kvh * GQA;
  uint4v qv[GQA];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    qv[g] = *reinterpret_cast<const uint4v*>(
        q + static_cast<size_t>(qh0 + g) * kHd + lane16 * 8);
  }

  float mv[GQA], lv[GQA];
  float ov[GQA][8];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    mv[g] = -1e30f;
    lv[g] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ov[g][i] = 0.0f;
  }

  const int stride_kv = kv_heads * kHd;
  for (int pos = p_start + sw; pos < p_end; pos += kHalfWaves) {
    const size_t off = static_cast<size_t>(pos) * stride_kv + kvh * kHd + lane16 * 8;
    const uint4v kv = *reinterpret_cast<const uint4v*>(k_cache + off);
    const uint4v vv = *reinterpret_cast<const uint4v*>(v_cache + off);

    float v_arr[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v_arr[2 * i] = __builtin_bit_cast(float, (vv[i] & 0xffffu) << 16);
      v_arr[2 * i + 1] = __builtin_bit_cast(float, vv[i] & 0xffff0000u);
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      float sc = dot8_bf16(qv[g], kv);
      sc += __shfl_xor(sc, 8, 32);
      sc += __shfl_xor(sc, 4, 32);
      sc += __shfl_xor(sc, 2, 32);
      sc += __shfl_xor(sc, 1, 32);
      sc *= scale_log2;

      const float mn = fmaxf(mv[g], sc);
      const float alpha = (lv[g] > 0.0f) ? exp2f(mv[g] - mn) : 0.0f;
      const float p = exp2f(sc - mn);
      lv[g] = lv[g] * alpha + p;
      mv[g] = mn;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov[g][i] = ov[g][i] * alpha + p * v_arr[i];
      }
    }
  }

  const int d0 = lane16 * 8;
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    if (lane16 == 0) {
      sh_m[g][sw] = mv[g];
      sh_l[g][sw] = lv[g];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sh_o[g][sw][d0 + i] = ov[g][i];
    }
  }
  __syncthreads();

  const int d = tid & 127;
  for (int g = (tid >> 7); g < GQA; g += 2) {
    float gm = -1e30f, gl = 0.0f, go = 0.0f;
#pragma unroll
    for (int s = 0; s < kHalfWaves; ++s) {
      const float wl = sh_l[g][s];
      if (wl <= 0.0f) continue;
      const float wm = sh_m[g][s];
      const float mn = fmaxf(gm, wm);
      const float ap = (gl > 0.0f) ? exp2f(gm - mn) : 0.0f;
      const float ac = exp2f(wm - mn);
      gl = gl * ap + wl * ac;
      gm = mn;
      go = go * ap + sh_o[g][s][d] * ac;
    }
    float* dst = partial + (static_cast<size_t>(qh0 + g) * splits + sp) * 130;
    dst[d] = go;
    if (d == 0) {
      dst[128] = gm;
      dst[129] = gl;
    }
  }
}

__global__ __launch_bounds__(128) void GqaSplitPass2Kernel(
    const float* __restrict__ partial, unsigned short* __restrict__ out, int splits) {
  const int qh = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  float gm = -1e30f, gl = 0.0f, go = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float* src = partial + (static_cast<size_t>(qh) * splits + s) * 130;
    const float wl = src[129];
    if (wl <= 0.0f) continue;
    const float wm = src[128];
    const float mn = fmaxf(gm, wm);
    const float ap = (gl > 0.0f) ? exp2f(gm - mn) : 0.0f;
    const float ac = exp2f(wm - mn);
    gl = gl * ap + wl * ac;
    gm = mn;
    go = go * ap + src[d] * ac;
  }
  const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  out[static_cast<size_t>(qh) * 128 + d] = f32_to_bf16_rtne(go * inv);
}

// ---- 8. LM Head, Penalized Argmax & Bookkeeping ------------------------------------------------

__global__ __launch_bounds__(128) void LmHeadF32Kernel(
    const unsigned short* __restrict__ hidden, const unsigned short* __restrict__ embed_w,
    float* __restrict__ logits_f32, int K, int vocab) {
  constexpr int kWaves = 4;
  constexpr int kRowsPerWave = 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int n0 = (static_cast<int>(blockIdx.x) * kWaves + wave) * kRowsPerWave;
  if (n0 >= vocab) return;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int k8 = K / 8;
  const uint4v* x4 = reinterpret_cast<const uint4v*>(hidden);
  const uint4v* w0 = reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0) * K);
  const uint4v* w1 =
      (n0 + 1 < vocab) ? reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0 + 1) * K)
                       : w0;
  const uint4v* w2 =
      (n0 + 2 < vocab) ? reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0 + 2) * K)
                       : w0;
  const uint4v* w3 =
      (n0 + 3 < vocab) ? reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0 + 3) * K)
                       : w0;

  for (int i = lane; i < k8; i += kWave) {
    const uint4v xv = x4[i];
    acc0 = dot8_bf16(xv, __builtin_nontemporal_load(w0 + i), acc0);
    acc1 = dot8_bf16(xv, __builtin_nontemporal_load(w1 + i), acc1);
    acc2 = dot8_bf16(xv, __builtin_nontemporal_load(w2 + i), acc2);
    acc3 = dot8_bf16(xv, __builtin_nontemporal_load(w3 + i), acc3);
  }

  acc0 = warp_reduce_sum(acc0);
  acc1 = warp_reduce_sum(acc1);
  acc2 = warp_reduce_sum(acc2);
  acc3 = warp_reduce_sum(acc3);

  if (lane == 0) {
    logits_f32[n0] = acc0;
    if (n0 + 1 < vocab) logits_f32[n0 + 1] = acc1;
    if (n0 + 2 < vocab) logits_f32[n0 + 2] = acc2;
    if (n0 + 3 < vocab) logits_f32[n0 + 3] = acc3;
  }
}

__global__ void ApplyFreqPenaltyF32Kernel(float* __restrict__ logits_f32,
                                          const int32_t* __restrict__ token_ids,
                                          const int32_t* __restrict__ counts, int n_entries,
                                          int vocab, float alpha) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_entries) return;
  const int id = token_ids[i];
  if (id >= 0 && id < vocab) {
    logits_f32[id] -= alpha * static_cast<float>(counts[i]);
  }
}

__device__ __forceinline__ bool BetterPair(float v, int id, float best_v, int best_id) {
  return (v > best_v) || (v == best_v && id < best_id);
}

__device__ __forceinline__ void LmHeadPenalizedArgmaxBlockReduce(
    const uint4v* sh_x, const unsigned short* __restrict__ embed_w,
    const uint8_t* __restrict__ seen_mask, const int32_t* __restrict__ freq_counts,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_ids, int K, int vocab,
    float rep_penalty, float freq_alpha) {
  constexpr int kWaves = 8;
  constexpr int kRowsPerWave = 4;
  __shared__ float sh_bv[kWaves];
  __shared__ int32_t sh_bi[kWaves];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int k8 = K / 8;

  float best_v = -3.4e38f;
  int32_t best_id = 0x7fffffff;

  const int total_waves = static_cast<int>(gridDim.x) * kWaves;
  const int wave_global = static_cast<int>(blockIdx.x) * kWaves + wave;

  for (int n0 = wave_global * kRowsPerWave; n0 < vocab; n0 += total_waves * kRowsPerWave) {
    const uint4v* w0 = reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0) * K);
    const uint4v* w1 = (n0 + 1 < vocab)
                           ? reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0 + 1) * K)
                           : w0;
    const uint4v* w2 = (n0 + 2 < vocab)
                           ? reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0 + 2) * K)
                           : w0;
    const uint4v* w3 = (n0 + 3 < vocab)
                           ? reinterpret_cast<const uint4v*>(embed_w + static_cast<size_t>(n0 + 3) * K)
                           : w0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = lane; i < k8; i += kWave) {
      const uint4v xv = sh_x[i];
      a0 = dot8_bf16(xv, __builtin_nontemporal_load(w0 + i), a0);
      a1 = dot8_bf16(xv, __builtin_nontemporal_load(w1 + i), a1);
      a2 = dot8_bf16(xv, __builtin_nontemporal_load(w2 + i), a2);
      a3 = dot8_bf16(xv, __builtin_nontemporal_load(w3 + i), a3);
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    a3 = warp_reduce_sum(a3);

    if (lane == 0) {
      const float vals[4] = {a0, a1, a2, a3};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int id = n0 + r;
        if (id >= vocab) break;
        float v = vals[r];
        if (rep_penalty != 1.0f && seen_mask != nullptr && seen_mask[id] != 0) {
          v = (v < 0.0f) ? (v * rep_penalty) : (v / rep_penalty);
        }
        if (freq_alpha > 0.0f && freq_counts != nullptr) {
          const int cnt = freq_counts[id];
          if (cnt > 0) v -= freq_alpha * static_cast<float>(cnt);
        }
        if (BetterPair(v, id, best_v, best_id)) {
          best_v = v;
          best_id = id;
        }
      }
    }
  }

  if (lane == 0) {
    sh_bv[wave] = best_v;
    sh_bi[wave] = best_id;
  }
  __syncthreads();

  if (tid == 0) {
    float bv = sh_bv[0];
    int32_t bi = sh_bi[0];
#pragma unroll
    for (int w = 1; w < kWaves; ++w) {
      if (BetterPair(sh_bv[w], sh_bi[w], bv, bi)) {
        bv = sh_bv[w];
        bi = sh_bi[w];
      }
    }
    if (bi == 0x7fffffff) {
      bv = -3.4e38f;
      bi = 0;
    }
    partial_vals[blockIdx.x] = bv;
    partial_ids[blockIdx.x] = bi;
  }
}

__global__ __launch_bounds__(256) void LmHeadPenalizedArgmaxPass1Kernel(
    const unsigned short* __restrict__ hidden, const unsigned short* __restrict__ embed_w,
    const uint8_t* __restrict__ seen_mask, const int32_t* __restrict__ freq_counts,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_ids, int K, int vocab,
    float rep_penalty, float freq_alpha) {
  extern __shared__ uint4v sh_x[];
  const int tid = static_cast<int>(threadIdx.x);
  const int k8 = K / 8;
  const uint4v* x4 = reinterpret_cast<const uint4v*>(hidden);
  for (int i = tid; i < k8; i += 256) {
    sh_x[i] = x4[i];
  }
  __syncthreads();
  LmHeadPenalizedArgmaxBlockReduce(sh_x, embed_w, seen_mask, freq_counts, partial_vals,
                                   partial_ids, K, vocab, rep_penalty, freq_alpha);
}

__global__ __launch_bounds__(256) void LmHeadResRmsPenalizedArgmaxPass1Kernel(
    const unsigned short* __restrict__ hidden_in, const unsigned short* __restrict__ sub,
    const unsigned short* __restrict__ norm_w, const unsigned short* __restrict__ embed_w,
    const uint8_t* __restrict__ seen_mask, const int32_t* __restrict__ freq_counts,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_ids, int K, int vocab,
    float eps, float rep_penalty, float freq_alpha) {
  extern __shared__ uint4v sh_x[];
  BlockResRmsToSmem<8>(hidden_in, sub, nullptr, norm_w, sh_x, K, eps);
  LmHeadPenalizedArgmaxBlockReduce(sh_x, embed_w, seen_mask, freq_counts, partial_vals,
                                   partial_ids, K, vocab, rep_penalty, freq_alpha);
}

__device__ __forceinline__ void ApplyPostDecodeStepDevice(
    int32_t tok, int32_t* __restrict__ cur_pos_dev, uint8_t* __restrict__ seen_mask,
    const uint8_t* __restrict__ structural_mask, int32_t* __restrict__ freq_ring,
    int32_t* __restrict__ freq_counts, int32_t* __restrict__ ring_head_dev,
    int32_t* __restrict__ ring_filled_dev, int freq_window, int vocab) {
  if (tok >= 0 && tok < vocab) {
    if (seen_mask != nullptr) seen_mask[tok] = 1;
    if (freq_window > 0 && freq_ring != nullptr && freq_counts != nullptr &&
        (structural_mask == nullptr || structural_mask[tok] == 0)) {
      const int32_t head = *ring_head_dev;
      const int32_t filled = *ring_filled_dev;
      if (filled >= freq_window) {
        const int32_t old_tok = freq_ring[head];
        if (old_tok >= 0 && old_tok < vocab && freq_counts[old_tok] > 0) {
          freq_counts[old_tok] -= 1;
        }
      } else {
        *ring_filled_dev = filled + 1;
      }
      freq_ring[head] = tok;
      freq_counts[tok] += 1;
      *ring_head_dev = (head + 1 >= freq_window) ? 0 : (head + 1);
    }
  }
  if (cur_pos_dev != nullptr) {
    *cur_pos_dev += 1;
  }
}

__device__ __forceinline__ int32_t ReducePartials256(const float* __restrict__ partial_vals,
                                                     const int32_t* __restrict__ partial_ids,
                                                     int n_partials) {
  __shared__ float sh_v[8];
  __shared__ int32_t sh_i[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;

  float bv = -3.4e38f;
  int32_t bi = 0x7fffffff;
  for (int idx = tid; idx < n_partials; idx += 256) {
    const float v = partial_vals[idx];
    const int32_t id = partial_ids[idx];
    if (BetterPair(v, id, bv, bi)) {
      bv = v;
      bi = id;
    }
  }
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const float ov = __shfl_xor(bv, mask, kWave);
    const int32_t oi = __shfl_xor(bi, mask, kWave);
    if (BetterPair(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    sh_v[wave] = bv;
    sh_i[wave] = bi;
  }
  __syncthreads();

  if (tid == 0) {
    float fv = sh_v[0];
    int32_t fi = sh_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (BetterPair(sh_v[w], sh_i[w], fv, fi)) {
        fv = sh_v[w];
        fi = sh_i[w];
      }
    }
    return (fi == 0x7fffffff) ? 0 : fi;
  }
  return 0;
}

__global__ __launch_bounds__(256) void LmHeadPenalizedArgmaxPass2Kernel(
    const float* __restrict__ partial_vals, const int32_t* __restrict__ partial_ids,
    int n_partials, int32_t* __restrict__ out_tok) {
  const int32_t fi = ReducePartials256(partial_vals, partial_ids, n_partials);
  if (threadIdx.x == 0) {
    *out_tok = fi;
  }
}

__global__ __launch_bounds__(256) void LmHeadPenalizedArgmaxPass2StepKernel(
    const float* __restrict__ partial_vals, const int32_t* __restrict__ partial_ids,
    int n_partials, int32_t* __restrict__ cur_tok_dev, int32_t* __restrict__ cur_pos_dev,
    uint8_t* __restrict__ seen_mask, const uint8_t* __restrict__ structural_mask,
    int32_t* __restrict__ freq_ring, int32_t* __restrict__ freq_counts,
    int32_t* __restrict__ ring_head_dev, int32_t* __restrict__ ring_filled_dev, int freq_window,
    int vocab) {
  const int32_t fi = ReducePartials256(partial_vals, partial_ids, n_partials);
  if (threadIdx.x == 0) {
    *cur_tok_dev = fi;
    ApplyPostDecodeStepDevice(fi, cur_pos_dev, seen_mask, structural_mask, freq_ring, freq_counts,
                              ring_head_dev, ring_filled_dev, freq_window, vocab);
  }
}

__global__ void MarkSeenU8Kernel(const int32_t* __restrict__ token_ids, int n,
                                 uint8_t* __restrict__ seen_mask, int vocab) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int32_t id = token_ids[i];
  if (id >= 0 && id < vocab) {
    seen_mask[id] = 1;
  }
}

__global__ void PostDecodeStepKernel(const int32_t* __restrict__ cur_tok_dev,
                                     int32_t* __restrict__ cur_pos_dev,
                                     uint8_t* __restrict__ seen_mask,
                                     const uint8_t* __restrict__ structural_mask,
                                     int32_t* __restrict__ freq_ring,
                                     int32_t* __restrict__ freq_counts,
                                     int32_t* __restrict__ ring_head_dev,
                                     int32_t* __restrict__ ring_filled_dev, int freq_window,
                                     int vocab) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  ApplyPostDecodeStepDevice(*cur_tok_dev, cur_pos_dev, seen_mask, structural_mask, freq_ring,
                            freq_counts, ring_head_dev, ring_filled_dev, freq_window, vocab);
}

}  // namespace

extern "C" {

int r4dx_moss_gemm_bf16_epilogue_nt(int64_t a, int64_t w, int64_t bias, int64_t residual,
                                    int64_t c, int M, int K, int N, int act, int64_t stream) {
  if (!a || !w || !c) return -1;
  if (M <= 0 || K <= 0 || N <= 0) return -2;
  if ((K % 16) != 0 || (N % 16) != 0) return -3;
  if (act < 0 || act > 2) return -5;

  const auto* Ap = reinterpret_cast<const unsigned short*>(a);
  const auto* Wp = reinterpret_cast<const unsigned short*>(w);
  const auto* Bp = reinterpret_cast<const unsigned short*>(bias);
  const auto* Rp = reinterpret_cast<const unsigned short*>(residual);
  auto* Cp = reinterpret_cast<unsigned short*>(c);
  auto s = reinterpret_cast<hipStream_t>(stream);

  if (M <= 16) {
    constexpr int BM = 16, BN = 128, BK = 32, WY = 1, WX = 4;
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    MossGemmTiledBf16Kernel<BM, BN, BK, WY, WX>
        <<<grid, WY * WX * kWave, 0, s>>>(Ap, Wp, Bp, Rp, Cp, M, K, N, act);
  } else {
    constexpr int BM = 64, BN = 128, BK = 32, WY = 2, WX = 4;
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    MossGemmTiledBf16Kernel<BM, BN, BK, WY, WX>
        <<<grid, WY * WX * kWave, 0, s>>>(Ap, Wp, Bp, Rp, Cp, M, K, N, act);
  }
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_gemm_bf16_nt(int64_t a, int64_t w, int64_t c, int M, int K, int N, int64_t stream) {
  if (M == 1 && (K % 8) == 0) {
    return r4dx_moss_matvec_bf16(a, w, c, K, N, stream);
  }
  return r4dx_moss_gemm_bf16_epilogue_nt(a, w, 0, 0, c, M, K, N, 0, stream);
}

int r4dx_moss_split_qkv_bf16(int64_t qkv, int64_t q, int64_t k, int64_t v, int T, int q_dim,
                             int kv_dim, int64_t stream) {
  if (!qkv || !q || !k || !v) return -1;
  if (T <= 0 || q_dim <= 0 || kv_dim <= 0) return -2;
  const size_t total = static_cast<size_t>(T) * (q_dim + 2 * kv_dim);
  const int blk = 256;
  const unsigned int grid = static_cast<unsigned int>((total + blk - 1) / blk);
  SplitQkvBf16Kernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(qkv), reinterpret_cast<unsigned short*>(q),
      reinterpret_cast<unsigned short*>(k), reinterpret_cast<unsigned short*>(v), T, q_dim,
      kv_dim);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_im2col_chfirst_bf16(int64_t in_cl, int64_t out_lk, int C_in, int L_in, int stride,
                                  int64_t stream) {
  if (!in_cl || !out_lk) return -1;
  if (C_in <= 0 || L_in <= 0 || stride <= 0) return -2;
  const int L_out = (L_in + 2 - 3) / stride + 1;
  if (L_out <= 0) return -3;
  const size_t total = static_cast<size_t>(L_out) * C_in * 3;
  const int blk = 256;
  const unsigned int grid = static_cast<unsigned int>((total + blk - 1) / blk);
  Im2ColChFirstKernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(in_cl), reinterpret_cast<unsigned short*>(out_lk),
      C_in, L_in, L_out, stride);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_im2col_timemajor_bf16(int64_t in_lc, int64_t out_lk, int L_in, int C_in, int stride,
                                    int64_t stream) {
  if (!in_lc || !out_lk) return -1;
  if (C_in <= 0 || L_in <= 0 || stride <= 0) return -2;
  const int L_out = (L_in + 2 - 3) / stride + 1;
  if (L_out <= 0) return -3;
  const size_t total = static_cast<size_t>(L_out) * C_in * 3;
  const int blk = 256;
  const unsigned int grid = static_cast<unsigned int>((total + blk - 1) / blk);
  Im2ColTimeMajorKernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(in_lc), reinterpret_cast<unsigned short*>(out_lk),
      L_in, C_in, L_out, stride);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_whisper_attn_bf16(int64_t q, int64_t k, int64_t v, int64_t out, int T, int heads,
                                int head_dim, float scale, int64_t stream) {
  if (!q || !k || !v || !out) return -1;
  if (T <= 0 || heads <= 0) return -2;
  if (head_dim != 64) return -3;
  const dim3 grid((T + 63) / 64, heads);
  WhisperAttnWmmaKernel<<<grid, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const uint16_t*>(q), reinterpret_cast<const uint16_t*>(k),
      reinterpret_cast<const uint16_t*>(v), reinterpret_cast<uint16_t*>(out), T, heads, scale);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_silu_bf16(int64_t x, int64_t out, int64_t n, int64_t stream) {
  if (!x || !out) return -1;
  if (n < 0) return -2;
  if (n == 0) return 0;
  const int blk = 256;
  const unsigned int grid = static_cast<unsigned int>((n + blk - 1) / blk);
  SiluBf16Kernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(x), reinterpret_cast<unsigned short*>(out), n);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_scatter_audio_bf16(int64_t hidden, int64_t audio_embeds, int64_t audio_positions,
                                 int n_audio, int hidden_size, int64_t stream) {
  if (n_audio < 0 || hidden_size <= 0) return -2;
  if (n_audio == 0) return 0;
  if (!hidden || !audio_embeds || !audio_positions) return -1;
  const int blk = 256;
  const dim3 grid((hidden_size + blk - 1) / blk, n_audio);
  ScatterAudioBf16Kernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<unsigned short*>(hidden),
      reinterpret_cast<const unsigned short*>(audio_embeds),
      reinterpret_cast<const int32_t*>(audio_positions), n_audio, hidden_size);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_kv_append_bf16(int64_t k_in, int64_t v_in, int64_t k_cache, int64_t v_cache, int pos0,
                             int T, int kv_heads, int head_dim, int64_t stream) {
  if (!k_in || !v_in || !k_cache || !v_cache) return -1;
  if (pos0 < 0 || T < 0 || kv_heads <= 0 || head_dim <= 0) return -2;
  if (T == 0) return 0;
  const int stride = kv_heads * head_dim;
  const size_t total = static_cast<size_t>(T) * stride;
  const int blk = 256;
  const unsigned int grid = static_cast<unsigned int>((total + blk - 1) / blk);
  KvAppendBf16Kernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(k_in), reinterpret_cast<const unsigned short*>(v_in),
      reinterpret_cast<unsigned short*>(k_cache), reinterpret_cast<unsigned short*>(v_cache), pos0,
      T, stride);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_causal_gqa_prefill_bf16(int64_t q, int64_t k_cache, int64_t v_cache, int64_t out,
                                      int pos0, int T, int q_heads, int kv_heads, int head_dim,
                                      float scale, int64_t stream) {
  if (!q || !k_cache || !v_cache || !out) return -1;
  if (pos0 < 0 || T <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return -2;
  if (head_dim != 128) return -3;
  const dim3 grid((T + 63) / 64, q_heads);
  CausalGqaPrefillWmmaKernel<<<grid, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const uint16_t*>(q), reinterpret_cast<const uint16_t*>(k_cache),
      reinterpret_cast<const uint16_t*>(v_cache), reinterpret_cast<uint16_t*>(out), pos0, T,
      q_heads, kv_heads, scale);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_causal_gqa_decode_bf16(int64_t q, int64_t k_cache, int64_t v_cache, int64_t out,
                                     int kv_len, int q_heads, int kv_heads, int head_dim,
                                     float scale, int64_t stream) {
  if (!q || !k_cache || !v_cache || !out) return -1;
  if (kv_len <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return -2;
  if (head_dim != 128) return -3;
  CausalGqaDecodeBf16Kernel<<<q_heads, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(q), reinterpret_cast<const unsigned short*>(k_cache),
      reinterpret_cast<const unsigned short*>(v_cache), reinterpret_cast<unsigned short*>(out),
      nullptr, kv_len, q_heads, kv_heads, scale);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_causal_gqa_decode_dev_bf16(int64_t q, int64_t k_cache, int64_t v_cache, int64_t out,
                                         int64_t pos_dev, int q_heads, int kv_heads, int head_dim,
                                         float scale, int64_t stream) {
  if (!q || !k_cache || !v_cache || !out || !pos_dev) return -1;
  if (q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return -2;
  if (head_dim != 128) return -3;
  CausalGqaDecodeBf16Kernel<<<q_heads, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(q), reinterpret_cast<const unsigned short*>(k_cache),
      reinterpret_cast<const unsigned short*>(v_cache), reinterpret_cast<unsigned short*>(out),
      reinterpret_cast<const int32_t*>(pos_dev), 0, q_heads, kv_heads, scale);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_causal_gqa_decode_split_dev_bf16(int64_t q, int64_t k_cache, int64_t v_cache,
                                               int64_t out, int64_t partial_buf, int64_t pos_dev,
                                               int q_heads, int kv_heads, int head_dim, int splits,
                                               float scale, int64_t stream) {
  if (!q || !k_cache || !v_cache || !out || !pos_dev) return -1;
  if (q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return -2;
  if (head_dim != 128) return -3;
  const int gqa = q_heads / kv_heads;
  if (splits <= 1 || (gqa != 1 && gqa != 2 && gqa != 4)) {
    return r4dx_moss_causal_gqa_decode_dev_bf16(q, k_cache, v_cache, out, pos_dev, q_heads,
                                                kv_heads, head_dim, scale, stream);
  }
  if (!partial_buf) return -1;
  auto s = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid1(static_cast<unsigned>(kv_heads), static_cast<unsigned>(splits));
  const auto* qp = reinterpret_cast<const unsigned short*>(q);
  const auto* kp = reinterpret_cast<const unsigned short*>(k_cache);
  const auto* vp = reinterpret_cast<const unsigned short*>(v_cache);
  auto* pp = reinterpret_cast<float*>(partial_buf);
  const auto* pd = reinterpret_cast<const int32_t*>(pos_dev);
  if (gqa == 1) {
    GqaSplitPass1Kernel<1><<<grid1, 256, 0, s>>>(qp, kp, vp, pp, pd, 0, q_heads, kv_heads, splits,
                                                 scale);
  } else if (gqa == 2) {
    GqaSplitPass1Kernel<2><<<grid1, 256, 0, s>>>(qp, kp, vp, pp, pd, 0, q_heads, kv_heads, splits,
                                                 scale);
  } else {
    GqaSplitPass1Kernel<4><<<grid1, 256, 0, s>>>(qp, kp, vp, pp, pd, 0, q_heads, kv_heads, splits,
                                                 scale);
  }
  GqaSplitPass2Kernel<<<static_cast<unsigned>(q_heads), 128, 0, s>>>(
      pp, reinterpret_cast<unsigned short*>(out), splits);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_matvec_bf16(int64_t x, int64_t w, int64_t out, int K, int N, int64_t stream) {
  if (!x || !w || !out) return -1;
  if (K <= 0 || N <= 0) return -2;
  if ((K % 8) != 0) return -3;
  auto s = reinterpret_cast<hipStream_t>(stream);
  constexpr int kWaves = 4;
  if (N <= 1024) {
    const unsigned int grid = static_cast<unsigned int>((N + kWaves - 1) / kWaves);
    MatVecBf16Kernel<1><<<grid, kWaves * kWave, 0, s>>>(
        reinterpret_cast<const unsigned short*>(x), reinterpret_cast<const unsigned short*>(w),
        reinterpret_cast<unsigned short*>(out), K, N);
  } else if (N <= 4096) {
    const unsigned int grid = static_cast<unsigned int>((N + 2 * kWaves - 1) / (2 * kWaves));
    MatVecBf16Kernel<2><<<grid, kWaves * kWave, 0, s>>>(
        reinterpret_cast<const unsigned short*>(x), reinterpret_cast<const unsigned short*>(w),
        reinterpret_cast<unsigned short*>(out), K, N);
  } else {
    const unsigned int grid = static_cast<unsigned int>((N + 4 * kWaves - 1) / (4 * kWaves));
    MatVecBf16Kernel<4><<<grid, kWaves * kWave, 0, s>>>(
        reinterpret_cast<const unsigned short*>(x), reinterpret_cast<const unsigned short*>(w),
        reinterpret_cast<unsigned short*>(out), K, N);
  }
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_matvec_qkv_m1_bf16(int64_t x, int64_t w_qkv, int64_t q_out, int64_t k_out,
                                 int64_t v_out, int K, int q_dim, int kv_dim, int64_t stream) {
  if (!x || !w_qkv || !q_out || !k_out || !v_out) return -1;
  if (K <= 0 || q_dim <= 0 || kv_dim <= 0) return -2;
  if ((K % 8) != 0) return -3;
  const int total_n = q_dim + 2 * kv_dim;
  const unsigned int grid = static_cast<unsigned int>((total_n + 3) / 4);
  MatVecQkvM1Kernel<<<grid, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(x), reinterpret_cast<const unsigned short*>(w_qkv),
      reinterpret_cast<unsigned short*>(q_out), reinterpret_cast<unsigned short*>(k_out),
      reinterpret_cast<unsigned short*>(v_out), K, q_dim, kv_dim);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_res_rms_matvec_qkv_m1_bf16(int64_t hidden_in, int64_t sub, int64_t hidden_out,
                                         int64_t norm_w, int64_t w_qkv, int64_t q_out,
                                         int64_t k_out, int64_t v_out, int K, int q_dim,
                                         int kv_dim, float eps, int64_t stream) {
  if (!hidden_in || !norm_w || !w_qkv || !q_out || !k_out || !v_out) return -1;
  if (sub && hidden_out && hidden_out == hidden_in) return -1;
  if (K <= 0 || q_dim <= 0 || kv_dim <= 0) return -2;
  if ((K % 8) != 0) return -3;
  const int total_n = q_dim + 2 * kv_dim;
  const unsigned int grid = static_cast<unsigned int>((total_n + 3) / 4);
  const size_t sh_bytes = static_cast<size_t>(K / 8) * sizeof(uint4v);
  ResRmsMatVecQkvM1Kernel<<<grid, 128, sh_bytes, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(hidden_in),
      reinterpret_cast<const unsigned short*>(sub),
      reinterpret_cast<unsigned short*>(hidden_out), reinterpret_cast<const unsigned short*>(norm_w),
      reinterpret_cast<const unsigned short*>(w_qkv), reinterpret_cast<unsigned short*>(q_out),
      reinterpret_cast<unsigned short*>(k_out), reinterpret_cast<unsigned short*>(v_out), K, q_dim,
      kv_dim, eps);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_matvec_gate_up_silu_m1_bf16(int64_t x, int64_t w_gate_up, int64_t act_out, int K,
                                          int intermediate, int64_t stream) {
  if (!x || !w_gate_up || !act_out) return -1;
  if (K <= 0 || intermediate <= 0) return -2;
  if ((K % 8) != 0) return -3;
  const unsigned int grid = static_cast<unsigned int>((intermediate + 3) / 4);
  MatVecGateUpSiluM1Kernel<<<grid, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(x),
      reinterpret_cast<const unsigned short*>(w_gate_up),
      reinterpret_cast<unsigned short*>(act_out), K, intermediate);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_res_rms_matvec_gate_up_silu_m1_bf16(int64_t hidden_in, int64_t sub,
                                                  int64_t hidden_out, int64_t norm_w,
                                                  int64_t w_gate_up, int64_t act_out, int K,
                                                  int intermediate, float eps, int64_t stream) {
  if (!hidden_in || !norm_w || !w_gate_up || !act_out) return -1;
  if (sub && hidden_out && hidden_out == hidden_in) return -1;
  if (K <= 0 || intermediate <= 0) return -2;
  if ((K % 8) != 0) return -3;
  const unsigned int grid = static_cast<unsigned int>((intermediate + 3) / 4);
  const size_t sh_bytes = static_cast<size_t>(K / 8) * sizeof(uint4v);
  ResRmsMatVecGateUpSiluM1Kernel<<<grid, 128, sh_bytes, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(hidden_in),
      reinterpret_cast<const unsigned short*>(sub),
      reinterpret_cast<unsigned short*>(hidden_out), reinterpret_cast<const unsigned short*>(norm_w),
      reinterpret_cast<const unsigned short*>(w_gate_up),
      reinterpret_cast<unsigned short*>(act_out), K, intermediate, eps);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_qwen3_attn_precore_dev_bf16(int64_t q, int64_t k, int64_t v, int64_t q_norm,
                                         int64_t k_norm, int64_t pos_dev, int64_t k_cache,
                                         int64_t v_cache, int q_heads, int kv_heads, int head_dim,
                                         float rms_eps, float rope_theta, int64_t stream) {
  if (!q || !k || !v || !q_norm || !k_norm || !pos_dev || !k_cache || !v_cache) return -1;
  if (q_heads <= 0 || kv_heads <= 0) return -2;
  if (head_dim != 128) return -3;
  Qwen3AttnPrecoreDevKernel<<<q_heads + kv_heads, 64, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<unsigned short*>(q), reinterpret_cast<const unsigned short*>(k),
      reinterpret_cast<const unsigned short*>(v), reinterpret_cast<const unsigned short*>(q_norm),
      reinterpret_cast<const unsigned short*>(k_norm), reinterpret_cast<const int32_t*>(pos_dev),
      reinterpret_cast<unsigned short*>(k_cache), reinterpret_cast<unsigned short*>(v_cache),
      q_heads, kv_heads, rms_eps, rope_theta);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_lm_head_f32(int64_t hidden, int64_t embed_w, int64_t logits_f32, int K, int vocab,
                          int64_t stream) {
  if (!hidden || !embed_w || !logits_f32) return -1;
  if (K <= 0 || vocab <= 0) return -2;
  if ((K % 8) != 0) return -3;
  constexpr int kWaves = 4;
  constexpr int kRowsPerWave = 4;
  const int rows_per_blk = kWaves * kRowsPerWave;
  const unsigned int grid = static_cast<unsigned int>((vocab + rows_per_blk - 1) / rows_per_blk);
  LmHeadF32Kernel<<<grid, kWaves * kWave, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const unsigned short*>(hidden),
      reinterpret_cast<const unsigned short*>(embed_w), reinterpret_cast<float*>(logits_f32), K,
      vocab);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_apply_freq_penalty_f32(int64_t logits_f32, int64_t token_ids, int64_t counts,
                                     int n_entries, int vocab, float alpha, int64_t stream) {
  if (n_entries <= 0 || alpha == 0.0f) return 0;
  if (!logits_f32 || !token_ids || !counts) return -1;
  if (vocab <= 0) return -2;
  const int blk = 256;
  const unsigned int grid = static_cast<unsigned int>((n_entries + blk - 1) / blk);
  ApplyFreqPenaltyF32Kernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<float*>(logits_f32), reinterpret_cast<const int32_t*>(token_ids),
      reinterpret_cast<const int32_t*>(counts), n_entries, vocab, alpha);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_lm_head_penalized_argmax_f32(int64_t hidden, int64_t embed_w, int64_t seen_mask,
                                           int64_t freq_counts, int64_t partial_vals,
                                           int64_t partial_ids, int64_t out_tok_dev, int K,
                                           int vocab, float rep_penalty, float freq_alpha,
                                           int64_t stream) {
  if (!hidden || !embed_w || !partial_vals || !partial_ids || !out_tok_dev) return -1;
  if (K <= 0 || vocab <= 0) return -2;
  if ((K % 8) != 0) return -3;

  constexpr int kGrid = 512;
  const size_t sh_bytes = static_cast<size_t>(K / 8) * sizeof(uint4v);
  auto s = reinterpret_cast<hipStream_t>(stream);
  LmHeadPenalizedArgmaxPass1Kernel<<<kGrid, 256, sh_bytes, s>>>(
      reinterpret_cast<const unsigned short*>(hidden),
      reinterpret_cast<const unsigned short*>(embed_w),
      reinterpret_cast<const uint8_t*>(seen_mask), reinterpret_cast<const int32_t*>(freq_counts),
      reinterpret_cast<float*>(partial_vals), reinterpret_cast<int32_t*>(partial_ids), K, vocab,
      rep_penalty, freq_alpha);
  LmHeadPenalizedArgmaxPass2Kernel<<<1, 256, 0, s>>>(
      reinterpret_cast<const float*>(partial_vals), reinterpret_cast<const int32_t*>(partial_ids),
      kGrid, reinterpret_cast<int32_t*>(out_tok_dev));
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_lm_head_res_rms_penalized_argmax_step_f32(
    int64_t hidden_in, int64_t sub, int64_t norm_w, int64_t embed_w, int64_t seen_mask,
    int64_t structural_mask, int64_t freq_ring, int64_t freq_counts, int64_t ring_head_dev,
    int64_t ring_filled_dev, int64_t partial_vals, int64_t partial_ids, int64_t cur_tok_dev,
    int64_t cur_pos_dev, int K, int vocab, float eps, float rep_penalty, float freq_alpha,
    int freq_window, int64_t stream) {
  if (!hidden_in || !norm_w || !embed_w || !partial_vals || !partial_ids || !cur_tok_dev) {
    return -1;
  }
  if (K <= 0 || vocab <= 0) return -2;
  if ((K % 8) != 0) return -3;

  constexpr int kGrid = 512;
  const size_t sh_bytes = static_cast<size_t>(K / 8) * sizeof(uint4v);
  auto s = reinterpret_cast<hipStream_t>(stream);
  LmHeadResRmsPenalizedArgmaxPass1Kernel<<<kGrid, 256, sh_bytes, s>>>(
      reinterpret_cast<const unsigned short*>(hidden_in),
      reinterpret_cast<const unsigned short*>(sub), reinterpret_cast<const unsigned short*>(norm_w),
      reinterpret_cast<const unsigned short*>(embed_w),
      reinterpret_cast<const uint8_t*>(seen_mask), reinterpret_cast<const int32_t*>(freq_counts),
      reinterpret_cast<float*>(partial_vals), reinterpret_cast<int32_t*>(partial_ids), K, vocab,
      eps, rep_penalty, freq_alpha);
  LmHeadPenalizedArgmaxPass2StepKernel<<<1, 256, 0, s>>>(
      reinterpret_cast<const float*>(partial_vals), reinterpret_cast<const int32_t*>(partial_ids),
      kGrid, reinterpret_cast<int32_t*>(cur_tok_dev), reinterpret_cast<int32_t*>(cur_pos_dev),
      reinterpret_cast<uint8_t*>(seen_mask), reinterpret_cast<const uint8_t*>(structural_mask),
      reinterpret_cast<int32_t*>(freq_ring), reinterpret_cast<int32_t*>(freq_counts),
      reinterpret_cast<int32_t*>(ring_head_dev), reinterpret_cast<int32_t*>(ring_filled_dev),
      freq_window, vocab);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_mark_seen_u8(int64_t token_ids, int n, int64_t seen_mask, int vocab,
                           int64_t stream) {
  if (n <= 0) return 0;
  if (!token_ids || !seen_mask) return -1;
  if (vocab <= 0) return -2;
  const int blk = 256;
  const unsigned int grid = static_cast<unsigned int>((n + blk - 1) / blk);
  MarkSeenU8Kernel<<<grid, blk, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const int32_t*>(token_ids), n, reinterpret_cast<uint8_t*>(seen_mask),
      vocab);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

int r4dx_moss_post_decode_step(int64_t cur_tok_dev, int64_t cur_pos_dev, int64_t seen_mask,
                               int64_t structural_mask, int64_t freq_ring, int64_t freq_counts,
                               int64_t ring_head_dev, int64_t ring_filled_dev, int freq_window,
                               int vocab, int64_t stream) {
  if (!cur_tok_dev) return -1;
  if (vocab <= 0) return -2;
  PostDecodeStepKernel<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const int32_t*>(cur_tok_dev), reinterpret_cast<int32_t*>(cur_pos_dev),
      reinterpret_cast<uint8_t*>(seen_mask), reinterpret_cast<const uint8_t*>(structural_mask),
      reinterpret_cast<int32_t*>(freq_ring), reinterpret_cast<int32_t*>(freq_counts),
      reinterpret_cast<int32_t*>(ring_head_dev), reinterpret_cast<int32_t*>(ring_filled_dev),
      freq_window, vocab);
  return (hipGetLastError() == hipSuccess) ? 0 : -4;
}

}  // extern "C"
