#include "r4dx/kernels/nemochonk_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "iq_tables_device.inc"

namespace {

using r4dx::core::FloatToFp8E4M3;
using r4dx::core::Fp8E4M3ToFloat;

__device__ __forceinline__ float Bf16ToF32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t F32ToBf16(float f) {
  const uint32_t b = __float_as_uint(f);
  if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0) {
    return static_cast<uint16_t>((b >> 16) | 0x0040u);
  }
  const uint32_t lsb = (b >> 16) & 1u;
  return static_cast<uint16_t>((b + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float Silu(float x) {
  x = fminf(fmaxf(x, -50.0f), 50.0f);
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  x = fminf(fmaxf(x, -50.0f), 50.0f);
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float Softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}

__device__ __forceinline__ float ReluSqrTanhClamp(float x, float limit) {
  if (limit > 0.0f) {
    x = limit * tanhf(x / limit);
  }
  return x > 0.0f ? (x * x) : 0.0f;
}

__device__ __forceinline__ float WarpSum(float val) {
  val += __shfl_xor(val, 16);
  val += __shfl_xor(val, 8);
  val += __shfl_xor(val, 4);
  val += __shfl_xor(val, 2);
  val += __shfl_xor(val, 1);
  return val;
}

__device__ __forceinline__ float WarpMax(float val) {
  val = fmaxf(val, __shfl_xor(val, 16));
  val = fmaxf(val, __shfl_xor(val, 8));
  val = fmaxf(val, __shfl_xor(val, 4));
  val = fmaxf(val, __shfl_xor(val, 2));
  val = fmaxf(val, __shfl_xor(val, 1));
  return val;
}

__device__ __forceinline__ float BlockSum(float val, float* smem) {
  const int tid = threadIdx.x;
  if (blockDim.x < 32) {
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    return smem[0];
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  float wsum = WarpSum(val);
  if (lane == 0) smem[warp] = wsum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? smem[lane] : 0.0f;
    v = WarpSum(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float BlockMax(float val, float* smem) {
  const int tid = threadIdx.x;
  if (blockDim.x < 32) {
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
      __syncthreads();
    }
    return smem[0];
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  float wmax = WarpMax(val);
  if (lane == 0) smem[warp] = wmax;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? smem[lane] : -INFINITY;
    v = WarpMax(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ uint32_t FloatToOrderedKey(float f) {
  if (!isfinite(f)) f = -1e30f;
  if (f == 0.0f) f = 0.0f;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exclusive scan of 0/1 flags over 256 threads in shared memory (wave-size independent).
__device__ __forceinline__ int BlockExclusiveScan256(int flag, int* smem, int* out_total) {
  const int tid = threadIdx.x;
  smem[tid] = flag;
  __syncthreads();
  for (int offset = 1; offset < 256; offset <<= 1) {
    const int add = (tid >= offset) ? smem[tid - offset] : 0;
    __syncthreads();
    smem[tid] += add;
    __syncthreads();
  }
  const int total = smem[255];
  const int excl = smem[tid] - flag;
  __syncthreads();
  *out_total = total;
  return excl;
}

__global__ void EmbedRepeatKernel(const uint16_t* __restrict__ embed, const int32_t* __restrict__ ids,
                                  uint16_t* __restrict__ out, int64_t T, int64_t S, int64_t H) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = T * H;
  if (idx >= total) return;
  const int64_t t = idx / H;
  const int64_t j = idx % H;
  const int32_t tok = ids[t];
  const uint16_t val = embed[static_cast<int64_t>(tok) * H + j];
  uint16_t* dst = out + t * S * H + j;
  for (int64_t s = 0; s < S; ++s) {
    dst[s * H] = val;
  }
}

__global__ void HcReadNormKernel(const uint16_t* __restrict__ streams, const float* __restrict__ w_read,
                                 const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
                                 int64_t S, int64_t H, float eps) {
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const uint16_t* st_t = streams + t * S * H;
  float ss = 0.0f;
  for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
    float acc = 0.0f;
    for (int64_t s = 0; s < S; ++s) {
      acc += w_read[s] * Bf16ToF32(st_t[s * H + j]);
    }
    ss += acc * acc;
  }
  const float inv = rsqrtf(BlockSum(ss, smem) / static_cast<float>(H) + eps);
  uint16_t* out_t = out + t * H;
  for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
    float acc = 0.0f;
    for (int64_t s = 0; s < S; ++s) {
      acc += w_read[s] * Bf16ToF32(st_t[s * H + j]);
    }
    out_t[j] = F32ToBf16(acc * inv * Bf16ToF32(norm_w[j]));
  }
}

__global__ void HcWriteMixKernel(const uint16_t* __restrict__ streams, const float* __restrict__ mix,
                                 const float* __restrict__ w_write, const uint16_t* __restrict__ update,
                                 uint16_t* __restrict__ out, int64_t T, int64_t S, int64_t H) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = T * H;
  if (idx >= total) return;
  const int64_t t = idx / H;
  const int64_t j = idx % H;
  const uint16_t* st_t = streams + t * S * H + j;
  float cur[8];
  for (int64_t k = 0; k < S; ++k) {
    cur[k] = Bf16ToF32(st_t[k * H]);
  }
  const float upd = Bf16ToF32(update[idx]);
  uint16_t* dst = out + t * S * H + j;
  for (int64_t s = 0; s < S; ++s) {
    float acc = w_write[s] * upd;
    for (int64_t k = 0; k < S; ++k) {
      acc += mix[s * S + k] * cur[k];
    }
    dst[s * H] = F32ToBf16(acc);
  }
}

// Fused HcWriteMix + 1 or 2 HcReadNorm in a single pass over streams[T, S, H].
// blockDim.x == 256; register-caches acc1/acc2 when H <= 4096 (up to 16 elems/thread).
__global__ void HcWriteMixReadNormKernel(
    const uint16_t* __restrict__ streams, const float* __restrict__ mix,
    const float* __restrict__ w_write, const uint16_t* __restrict__ update,
    uint16_t* __restrict__ streams_out,
    const float* __restrict__ w_read1, const uint16_t* __restrict__ norm_w1, uint16_t* __restrict__ out1,
    const float* __restrict__ w_read2, const uint16_t* __restrict__ norm_w2, uint16_t* __restrict__ out2,
    int64_t S, int64_t H, float eps) {
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x;
  const uint16_t* st_in = streams + t * S * H;
  uint16_t* st_out = streams_out + t * S * H;
  const uint16_t* upd_t = update + t * H;
  const bool has2 = (out2 != nullptr);

  // Cache mix/w_write/w_read in registers (S <= 8).
  float r_mix[64];
  float r_ww[8];
  float r_wr1[8];
  float r_wr2[8];
  for (int64_t s = 0; s < S; ++s) {
    r_ww[s] = w_write[s];
    r_wr1[s] = w_read1[s];
    r_wr2[s] = has2 ? w_read2[s] : 0.0f;
    for (int64_t k = 0; k < S; ++k) {
      r_mix[s * S + k] = mix[s * S + k];
    }
  }

  float acc1_reg[16];
  float acc2_reg[16];
  const bool use_reg = (H <= 4096);
  float ss1 = 0.0f;
  float ss2 = 0.0f;
  int idx = 0;
  for (int64_t j = tid; j < H; j += 256, ++idx) {
    float cur[8];
    for (int64_t k = 0; k < S; ++k) {
      cur[k] = Bf16ToF32(st_in[k * H + j]);
    }
    const float upd = Bf16ToF32(upd_t[j]);
    float a1 = 0.0f;
    float a2 = 0.0f;
    for (int64_t s = 0; s < S; ++s) {
      float v = r_ww[s] * upd;
      for (int64_t k = 0; k < S; ++k) {
        v += r_mix[s * S + k] * cur[k];
      }
      const uint16_t vb = F32ToBf16(v);
      st_out[s * H + j] = vb;
      const float vf = Bf16ToF32(vb);
      a1 += r_wr1[s] * vf;
      if (has2) a2 += r_wr2[s] * vf;
    }
    ss1 += a1 * a1;
    if (use_reg) acc1_reg[idx] = a1;
    if (has2) {
      ss2 += a2 * a2;
      if (use_reg) acc2_reg[idx] = a2;
    }
  }

  const float inv1 = rsqrtf(BlockSum(ss1, smem) / static_cast<float>(H) + eps);
  float inv2 = 0.0f;
  if (has2) {
    inv2 = rsqrtf(BlockSum(ss2, smem) / static_cast<float>(H) + eps);
  }

  uint16_t* o1 = out1 + t * H;
  uint16_t* o2 = has2 ? (out2 + t * H) : nullptr;
  if (use_reg) {
    idx = 0;
    for (int64_t j = tid; j < H; j += 256, ++idx) {
      o1[j] = F32ToBf16(acc1_reg[idx] * inv1 * Bf16ToF32(norm_w1[j]));
      if (has2) {
        o2[j] = F32ToBf16(acc2_reg[idx] * inv2 * Bf16ToF32(norm_w2[j]));
      }
    }
  } else {
    for (int64_t j = tid; j < H; j += 256) {
      float a1 = 0.0f;
      float a2 = 0.0f;
      for (int64_t s = 0; s < S; ++s) {
        const float vf = Bf16ToF32(st_out[s * H + j]);
        a1 += r_wr1[s] * vf;
        if (has2) a2 += r_wr2[s] * vf;
      }
      o1[j] = F32ToBf16(a1 * inv1 * Bf16ToF32(norm_w1[j]));
      if (has2) {
        o2[j] = F32ToBf16(a2 * inv2 * Bf16ToF32(norm_w2[j]));
      }
    }
  }
}

__global__ void HcReadKernel(const uint16_t* __restrict__ streams, const float* __restrict__ w_read,
                             uint16_t* __restrict__ out, int64_t T, int64_t S, int64_t H,
                             int64_t out_stride, int mode) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= T * H) return;
  const int64_t t = idx / H;
  const int64_t j = idx % H;
  const uint16_t* st_t = streams + t * S * H + j;
  float acc = 0.0f;
  const float inv_s = (mode == 1) ? (1.0f / static_cast<float>(S)) : 1.0f;
  for (int64_t s = 0; s < S; ++s) {
    const float w = (mode == 0) ? w_read[s] : inv_s;
    acc += w * Bf16ToF32(st_t[s * H]);
  }
  out[t * out_stride + j] = F32ToBf16(acc);
}

__global__ void GdpConcatConvSiluKernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                        const uint16_t* __restrict__ v, const uint16_t* __restrict__ conv_w,
                                        float* __restrict__ conv_state, float* __restrict__ mixed,
                                        float* __restrict__ conv_hist_out,
                                        const int32_t* __restrict__ tree_parent,
                                        int64_t T, int64_t q_dim, int64_t k_dim, int64_t v_dim,
                                        int64_t conv_k) {
  const int64_t ch = q_dim + k_dim + v_dim;
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= ch) return;

  float hist[8];
  for (int64_t m = 0; m < conv_k - 1; ++m) {
    hist[m] = conv_state[m * ch + c];
  }
  const uint16_t* cw = conv_w + c * conv_k;
  float w[8];
  for (int64_t m = 0; m < conv_k; ++m) {
    w[m] = Bf16ToF32(cw[m]);
  }

  for (int64_t t = 0; t < T; ++t) {
    if (tree_parent != nullptr && conv_hist_out != nullptr) {
      const int32_t p = tree_parent[t];
      if (p < 0) {
        for (int64_t m = 0; m < conv_k - 1; ++m) hist[m] = conv_state[m * ch + c];
      } else {
        for (int64_t m = 0; m < conv_k - 1; ++m) hist[m] = conv_hist_out[(p * (conv_k - 1) + m) * ch + c];
      }
    }
    float x = 0.0f;
    if (c < q_dim) {
      x = Bf16ToF32(q[t * q_dim + c]);
    } else if (c < q_dim + k_dim) {
      x = Bf16ToF32(k[t * k_dim + (c - q_dim)]);
    } else {
      x = Bf16ToF32(v[t * v_dim + (c - q_dim - k_dim)]);
    }
    float acc = 0.0f;
    for (int64_t m = 0; m < conv_k - 1; ++m) {
      acc += hist[m] * w[m];
    }
    acc += x * w[conv_k - 1];
    mixed[t * ch + c] = Silu(acc);

    for (int64_t m = 0; m < conv_k - 2; ++m) {
      hist[m] = hist[m + 1];
    }
    if (conv_k >= 2) hist[conv_k - 2] = x;
    if (conv_hist_out != nullptr) {
      for (int64_t m = 0; m < conv_k - 1; ++m) {
        conv_hist_out[(t * (conv_k - 1) + m) * ch + c] = hist[m];
      }
    }
  }

  for (int64_t m = 0; m < conv_k - 1; ++m) {
    conv_state[m * ch + c] = hist[m];
  }
}

// One block per head h; blockDim.x == v (up to 64/128/256).
// Thread tid owns column `tid` of state S[h, 0..d-1, tid].
__global__ void GdpRecurrentKernel(const float* __restrict__ mixed, const uint16_t* __restrict__ alpha,
                                   const uint16_t* __restrict__ beta, const uint16_t* __restrict__ gate,
                                   const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
                                   const float* __restrict__ ssm_norm, float* __restrict__ state,
                                   uint16_t* __restrict__ out, float* __restrict__ ssm_hist_out,
                                   int64_t T, int64_t gh, int64_t d, int64_t v,
                                   int64_t r, float rms_eps, float decay_min) {
  extern __shared__ float sh[];
  float* sh_q = sh;                // [d]
  float* sh_k = sh + d;            // [d]
  float* sh_out = sh + 2 * d;      // [v]
  float* sh_red = sh + 2 * d + v;  // [v]

  const int64_t h = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t q_dim = gh * d;
  const int64_t k_dim = r * q_dim;
  const int64_t ch = q_dim + k_dim + r * gh * v;
  const float q_scale = rsqrtf(static_cast<float>(d));
  const float a_h = ssm_a[h];
  const float dt_b = dt_bias[h];

  float* st = state + h * d * v;
  float st_reg[128];
  const bool use_reg = (d <= 128);
  if (use_reg) {
    for (int64_t m = 0; m < d; ++m) st_reg[m] = st[m * v + tid];
  }

  for (int64_t t = 0; t < T; ++t) {
    const float* mt = mixed + t * ch;
    float qss = 0.0f;
    for (int64_t m = tid; m < d; m += blockDim.x) {
      const float qv = mt[h * d + m];
      sh_q[m] = qv;
      qss += qv * qv;
    }
    const float q_inv = rsqrtf(fmaxf(BlockSum(qss, sh_red), 1e-12f)) * q_scale;
    for (int64_t m = tid; m < d; m += blockDim.x) {
      sh_q[m] *= q_inv;
    }
    __syncthreads();

    float g_val = Softplus(Bf16ToF32(alpha[t * gh + h]) + dt_b) * a_h;
    if (decay_min < 0.0f) {
      g_val = fminf(fmaxf(g_val, decay_min), 0.0f);
    }
    const float decay = expf(g_val);

    for (int64_t step = 0; step < r; ++step) {
      const float* kp = mt + q_dim + (step * gh + h) * d;
      float kss = 0.0f;
      for (int64_t m = tid; m < d; m += blockDim.x) {
        const float kv = kp[m];
        sh_k[m] = kv;
        kss += kv * kv;
      }
      const float k_inv = rsqrtf(fmaxf(BlockSum(kss, sh_red), 1e-12f));
      for (int64_t m = tid; m < d; m += blockDim.x) {
        sh_k[m] *= k_inv;
      }
      __syncthreads();

      const float bh = Sigmoid(Bf16ToF32(beta[t * gh * r + step * gh + h]));
      const float v_val = mt[q_dim + k_dim + (step * gh + h) * v + tid];
      float pred = 0.0f;
      if (use_reg) {
        if (step == 0) {
          for (int64_t m = 0; m < d; ++m) {
            const float sv = st_reg[m] * decay;
            st_reg[m] = sv;
            pred += sv * sh_k[m];
          }
        } else {
          for (int64_t m = 0; m < d; ++m) {
            pred += st_reg[m] * sh_k[m];
          }
        }
        const float delta = bh * (v_val - pred);
        for (int64_t m = 0; m < d; ++m) {
          st_reg[m] += sh_k[m] * delta;
        }
      } else {
        if (step == 0) {
          for (int64_t m = 0; m < d; ++m) {
            const float sv = st[m * v + tid] * decay;
            st[m * v + tid] = sv;
            pred += sv * sh_k[m];
          }
        } else {
          for (int64_t m = 0; m < d; ++m) {
            pred += st[m * v + tid] * sh_k[m];
          }
        }
        const float delta = bh * (v_val - pred);
        for (int64_t m = 0; m < d; ++m) {
          st[m * v + tid] += sh_k[m] * delta;
        }
      }
      __syncthreads();
    }

    float o = 0.0f;
    if (use_reg) {
      for (int64_t m = 0; m < d; ++m) o += st_reg[m] * sh_q[m];
    } else {
      for (int64_t m = 0; m < d; ++m) o += st[m * v + tid] * sh_q[m];
    }
    o *= Silu(Bf16ToF32(gate[t * gh * v + h * v + tid]));
    sh_out[tid] = o;
    const float oss = BlockSum(o * o, sh_red);
    const float o_inv = rsqrtf(oss / static_cast<float>(v) + rms_eps);
    out[t * gh * v + h * v + tid] = F32ToBf16(sh_out[tid] * o_inv * ssm_norm[h * v + tid]);
    if (ssm_hist_out != nullptr) {
      float* dst = ssm_hist_out + (t * gh + h) * d * v;
      if (use_reg) {
        for (int64_t m = 0; m < d; ++m) dst[m * v + tid] = st_reg[m];
      } else {
        for (int64_t m = 0; m < d; ++m) dst[m * v + tid] = st[m * v + tid];
      }
    }
    __syncthreads();
  }
  if (use_reg) {
    for (int64_t m = 0; m < d; ++m) st[m * v + tid] = st_reg[m];
  }
}

// ---- Sharded transposed GDP fast path (d == 128 && v % 16 == 0) --------------------------------
// state layout: [gh, v, 128] (contiguous d per column).
// Step 1: L2-normalize q (scaled by rsqrt(d)) and each k[0..r-1] in-place in mixed,
//         and precompute decay[t, h] and beta_sig[(t*r + step)*gh + h].
__global__ void GdpPrepQKBetaDecayKernel(float* __restrict__ mixed, const uint16_t* __restrict__ alpha,
                                         const uint16_t* __restrict__ beta,
                                         const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
                                         float* __restrict__ decay_out, float* __restrict__ beta_out,
                                         int64_t gh, int64_t d, int64_t v, int64_t r, float decay_min) {
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const int64_t h = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t q_dim = gh * d;
  const int64_t k_dim = r * q_dim;
  const int64_t ch = q_dim + k_dim + r * gh * v;
  float* mt = mixed + t * ch;

  // Normalize q[t, h] with q_scale = rsqrt(d).
  float* qp = mt + h * d;
  float qss = 0.0f;
  for (int64_t m = tid; m < d; m += blockDim.x) {
    const float qv = qp[m];
    qss += qv * qv;
  }
  const float q_inv = rsqrtf(fmaxf(BlockSum(qss, smem), 1e-12f)) * rsqrtf(static_cast<float>(d));
  for (int64_t m = tid; m < d; m += blockDim.x) {
    qp[m] *= q_inv;
  }

  // Normalize k[t, step, h] for each Householder step.
  for (int64_t step = 0; step < r; ++step) {
    float* kp = mt + q_dim + (step * gh + h) * d;
    float kss = 0.0f;
    for (int64_t m = tid; m < d; m += blockDim.x) {
      const float kv = kp[m];
      kss += kv * kv;
    }
    const float k_inv = rsqrtf(fmaxf(BlockSum(kss, smem), 1e-12f));
    for (int64_t m = tid; m < d; m += blockDim.x) {
      kp[m] *= k_inv;
    }
  }

  if (tid == 0) {
    float g_val = Softplus(Bf16ToF32(alpha[t * gh + h]) + dt_bias[h]) * ssm_a[h];
    if (decay_min < 0.0f) {
      g_val = fminf(fmaxf(g_val, decay_min), 0.0f);
    }
    decay_out[t * gh + h] = expf(g_val);
    for (int64_t step = 0; step < r; ++step) {
      beta_out[(t * r + step) * gh + h] = Sigmoid(Bf16ToF32(beta[t * gh * r + step * gh + h]));
    }
  }
}

// Step 2: Sharded transposed recurrent kernel for d == 128, v % 16 == 0.
// grid = (gh, v / 16), block = (32, 4) = 128 threads (4 warps x 4 cols/warp = 16 cols/block).
// Each lane holds only 16 state floats (lanes_per_col = 8, rows_per_lane = 16).
// ZERO __syncthreads() inside the entire token loop!
__global__ __launch_bounds__(128) void GdpRecurrentShardedKernel(
    const float* __restrict__ mixed, const float* __restrict__ decay_buf, const float* __restrict__ beta_buf,
    float* __restrict__ state, float* __restrict__ raw_out, float* __restrict__ ssm_hist_out,
    const int32_t* __restrict__ tree_parent,
    int64_t T, int64_t gh, int64_t v, int64_t r) {
  constexpr int kD = 128;
  constexpr int kLanesPerCol = 8;
  constexpr int kColsPerWarp = 4;
  constexpr int kRowsPerLane = kD / kLanesPerCol;  // 16

  const int64_t h = blockIdx.x;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int col_in_warp = lane >> 3;
  const int lane_in_col = lane & 7;
  const int col = static_cast<int>(blockIdx.y) * 16 + warp * kColsPerWarp + col_in_warp;

  const int64_t q_dim = gh * kD;
  const int64_t k_dim = r * q_dim;
  const int64_t ch = q_dim + k_dim + r * gh * v;

  float* st_col = state + (h * v + col) * kD;
  float s_reg[kRowsPerLane];
  #pragma unroll
  for (int m = 0; m < kRowsPerLane; ++m) {
    s_reg[m] = st_col[m * kLanesPerCol + lane_in_col];
  }

  for (int64_t t = 0; t < T; ++t) {
    if (tree_parent != nullptr && ssm_hist_out != nullptr) {
      const int32_t p = tree_parent[t];
      const float* src_col = (p < 0) ? st_col : (ssm_hist_out + ((static_cast<int64_t>(p) * gh + h) * v + col) * kD);
      #pragma unroll
      for (int m = 0; m < kRowsPerLane; ++m) {
        s_reg[m] = src_col[m * kLanesPerCol + lane_in_col];
      }
    }
    const float* mt = mixed + t * ch;
    const float decay = decay_buf[t * gh + h];
    #pragma unroll
    for (int m = 0; m < kRowsPerLane; ++m) {
      s_reg[m] *= decay;
    }

    for (int64_t step = 0; step < r; ++step) {
      const float* kp = mt + q_dim + (step * gh + h) * kD;
      const float bh = beta_buf[(t * r + step) * gh + h];
      const float v_val = mt[q_dim + k_dim + (step * gh + h) * v + col];
      float k_reg[kRowsPerLane];
      float pred = 0.0f;
      #pragma unroll
      for (int m = 0; m < kRowsPerLane; ++m) {
        const float kv = kp[m * kLanesPerCol + lane_in_col];
        k_reg[m] = kv;
        pred = fmaf(s_reg[m], kv, pred);
      }
      pred += __shfl_xor(pred, 4, 32);
      pred += __shfl_xor(pred, 2, 32);
      pred += __shfl_xor(pred, 1, 32);
      const float delta = bh * (v_val - pred);
      #pragma unroll
      for (int m = 0; m < kRowsPerLane; ++m) {
        s_reg[m] = fmaf(k_reg[m], delta, s_reg[m]);
      }
    }

    const float* qp = mt + h * kD;
    float o = 0.0f;
    #pragma unroll
    for (int m = 0; m < kRowsPerLane; ++m) {
      o = fmaf(s_reg[m], qp[m * kLanesPerCol + lane_in_col], o);
    }
    o += __shfl_xor(o, 4, 32);
    o += __shfl_xor(o, 2, 32);
    o += __shfl_xor(o, 1, 32);
    if (lane_in_col == 0) {
      raw_out[(t * gh + h) * v + col] = o;
    }
    if (ssm_hist_out != nullptr) {
      float* dst_col = ssm_hist_out + ((t * gh + h) * v + col) * kD;
      #pragma unroll
      for (int m = 0; m < kRowsPerLane; ++m) {
        dst_col[m * kLanesPerCol + lane_in_col] = s_reg[m];
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < kRowsPerLane; ++m) {
    st_col[m * kLanesPerCol + lane_in_col] = s_reg[m];
  }
}

typedef _Float16 nc_v8h __attribute__((ext_vector_type(8)));
typedef float nc_v8f __attribute__((ext_vector_type(8)));
typedef unsigned nc_u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ nc_v8f NcMmaH(nc_v8h a, nc_v8h b, nc_v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

// Step 2 (prefill fast path): Chunked WY-representation GDP using gfx1201 WMMA 16x16x16 f16.
// Processes T * r Householder updates in chunks of C = 16 updates.
// state layout: [gh, v, 128] (fp32). grid = (gh, v / 16), block = 128 (4 warps).
__global__ __launch_bounds__(128) void GdpChunkedWyWmmaKernel(
    const float* __restrict__ mixed, const float* __restrict__ decay_buf, const float* __restrict__ beta_buf,
    float* __restrict__ state, float* __restrict__ raw_out,
    int64_t T, int64_t gh, int64_t v, int64_t r) {
  constexpr int kD = 128;
  constexpr int kC = 16;
  constexpr int kV = 16;

  __shared__ float sh_S[kD * kV];       // 8 KiB (persistent fp32 state for this v-tile)
  __shared__ __half sh_S_h[kD * kV];    // 4 KiB (f16 view of S)
  __shared__ float sh_K_f[kC * kD];     // 8 KiB
  __shared__ __half sh_K_h[kC * kD];    // 4 KiB
  __shared__ float sh_V[kC * kV];       // 1 KiB
  __shared__ float sh_A[kC * kC];       // 1 KiB (M = (I+A)^-1 in place)
  __shared__ float sh_P[kC * kV];       // 1 KiB (P = K @ S, then RHS, then U)
  __shared__ __half sh_U_h[kC * kV];    // 0.5 KiB (scaled U for S update)
  __shared__ __half sh_Ks_h[kC * kD];   // 4 KiB (G_tot/G[j] * K[j])
  __shared__ float sh_G[kC];
  __shared__ float sh_invG[kC];
  __shared__ float sh_beta[kC];
  __shared__ int sh_t_idx[kC];
  __shared__ int sh_is_q[kC];

  const int64_t h = blockIdx.x;
  const int v0 = static_cast<int>(blockIdx.y) * kV;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rc = lane & 15;
  const int hi = lane >> 4;  // 0 or 1

  const int64_t q_dim = gh * kD;
  const int64_t k_dim = r * q_dim;
  const int64_t ch = q_dim + k_dim + r * gh * v;

  // Load persistent state [128, 16] into shared memory.
  for (int idx = tid; idx < kD * kV; idx += 128) {
    const int d_i = idx / kV;
    const int c_i = idx % kV;
    sh_S[idx] = state[(h * v + v0 + c_i) * kD + d_i];
  }
  __syncthreads();

  const int64_t total_u = T * r;
  for (int64_t u0 = 0; u0 < total_u; u0 += kC) {
    const int valid = static_cast<int>((u0 + kC <= total_u) ? kC : (total_u - u0));

    // 1. Load K[valid, 128], V[valid, 16], beta[valid], G[valid].
    for (int idx = tid; idx < kC * kD; idx += 128) {
      const int i = idx / kD;
      const int d_i = idx % kD;
      float kv = 0.0f;
      if (i < valid) {
        const int64_t u = u0 + i;
        const int64_t t = u / r;
        const int64_t step = u % r;
        kv = mixed[t * ch + q_dim + (step * gh + h) * kD + d_i];
      }
      sh_K_f[idx] = kv;
      sh_K_h[idx] = __float2half(kv);
    }
    for (int idx = tid; idx < kC * kV; idx += 128) {
      const int i = idx / kV;
      const int c_i = idx % kV;
      float vv = 0.0f;
      if (i < valid) {
        const int64_t u = u0 + i;
        const int64_t t = u / r;
        const int64_t step = u % r;
        vv = mixed[t * ch + q_dim + k_dim + (step * gh + h) * v + v0 + c_i];
      }
      sh_V[idx] = vv;
    }
    if (tid == 0) {
      float g_cum = 1.0f;
      for (int i = 0; i < kC; ++i) {
        if (i < valid) {
          const int64_t u = u0 + i;
          const int64_t t = u / r;
          const int64_t step = u % r;
          if (step == 0) g_cum *= decay_buf[t * gh + h];
          sh_G[i] = g_cum;
          sh_invG[i] = (g_cum > 1e-20f) ? (1.0f / g_cum) : 0.0f;
          sh_beta[i] = beta_buf[(t * r + step) * gh + h];
          sh_t_idx[i] = static_cast<int>(t);
          sh_is_q[i] = (step == r - 1) ? 1 : 0;
        } else {
          sh_G[i] = g_cum;
          sh_invG[i] = (g_cum > 1e-20f) ? (1.0f / g_cum) : 0.0f;
          sh_beta[i] = 0.0f;
          sh_t_idx[i] = 0;
          sh_is_q[i] = 0;
        }
      }
    }
    // Convert current S to f16 view for WMMA.
    for (int idx = tid; idx < kD * kV; idx += 128) {
      sh_S_h[idx] = __float2half(sh_S[idx]);
    }
    __syncthreads();

    // 2. Compute Gram matrix KK = K @ K^T [16, 16] on warp 0, and P = K @ S [16, 16] on warp 1.
    if (warp == 0) {
      nc_v8f acc = (nc_v8f)(0.0f);
      for (int k0 = 0; k0 < kD; k0 += 16) {
        nc_v8h fa, fb;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = k0 + hi * 8 + e;
          fa[e] = *reinterpret_cast<const _Float16*>(&sh_K_h[rc * kD + kk]);
          fb[e] = fa[e];
        }
        acc = NcMmaH(fa, fb, acc);
      }
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = hi * 8 + e;
        const int j = rc;
        sh_A[i * kC + j] = (i > j && i < valid && j < valid)
                               ? (sh_beta[i] * (sh_G[i] * sh_invG[j]) * acc[e])
                               : 0.0f;
      }
    } else if (warp == 1) {
      nc_v8f acc = (nc_v8f)(0.0f);
      for (int k0 = 0; k0 < kD; k0 += 16) {
        nc_v8h fa, fb;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = k0 + hi * 8 + e;
          fa[e] = *reinterpret_cast<const _Float16*>(&sh_K_h[rc * kD + kk]);
          fb[e] = *reinterpret_cast<const _Float16*>(&sh_S_h[kk * kV + rc]);
        }
        acc = NcMmaH(fa, fb, acc);
      }
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = hi * 8 + e;
        sh_P[i * kV + rc] = sh_beta[i] * (sh_V[i * kV + rc] - sh_G[i] * acc[e]);
      }
    }
    __syncthreads();

    // 3. Forward-substitution U = (I + A)^-1 @ RHS (exact unit lower-triangular solve, 16 cols parallel!).
    if (tid < kV) {
      const int c = tid;
      float u_col[kC];
      #pragma unroll
      for (int i = 0; i < kC; ++i) {
        float rhs = sh_P[i * kV + c];
        for (int j = 0; j < i; ++j) {
          rhs -= sh_A[i * kC + j] * u_col[j];
        }
        u_col[i] = (i < valid) ? rhs : 0.0f;
        sh_P[i * kV + c] = u_col[i];
      }
    }
    __syncthreads();

    // 4. Emit query outputs for any update with step == r - 1.
    //    o[t, c] = G[i] * dot(q[t], S[:, c]) + sum_{j<=i} (G[i]/G[j]) * dot(q[t], K[j]) * U[j, c].
    //    Parallelize over (i, c) across all 128 threads: warp processes query i = warp, warp+4, ...
    for (int i = warp; i < valid; i += 4) {
      if (!sh_is_q[i]) continue;
      const int t = sh_t_idx[i];
      const float* qp = mixed + static_cast<int64_t>(t) * ch + h * kD;
      const float gi = sh_G[i];
      // Each lane computes dot(q, K[j]) for j = lane (< 16) or dot(q, S[:, c]) for c = lane - 16 (< 16).
      float q_dot = 0.0f;
      if (lane < kC) {
        if (lane <= i) {
          const float* kp = &sh_K_f[lane * kD];
          for (int d_i = 0; d_i < kD; ++d_i) q_dot = fmaf(qp[d_i], kp[d_i], q_dot);
          q_dot *= (gi * sh_invG[lane]);
        }
      } else {
        const int c = lane - 16;
        for (int d_i = 0; d_i < kD; ++d_i) q_dot = fmaf(qp[d_i], sh_S[d_i * kV + c], q_dot);
        q_dot *= gi;
      }
      // Broadcast qk[0..i] via warp shuffle and accumulate U[j, c] for lane >= 16.
      float o_c = q_dot;
      for (int j = 0; j <= i; ++j) {
        const float qkj = __shfl(q_dot, j, 32);
        if (lane >= 16) {
          const int c = lane - 16;
          o_c = fmaf(qkj, sh_P[j * kV + c], o_c);
        }
      }
      if (lane >= 16) {
        raw_out[(static_cast<int64_t>(t) * gh + h) * v + v0 + (lane - 16)] = o_c;
      }
    }
    __syncthreads();

    // 5. Update state: S = G_tot * S + K_scaled^T @ U using 4 warps × 2 WMMA tiles over d = 128.
    const float g_tot = sh_G[valid - 1];
    for (int idx = tid; idx < kC * kD; idx += 128) {
      const int j = idx / kD;
      const float sc = (j < valid) ? (g_tot * sh_invG[j]) : 0.0f;
      sh_Ks_h[idx] = __float2half(sh_K_f[idx] * sc);
    }
    for (int idx = tid; idx < kC * kV; idx += 128) {
      sh_U_h[idx] = __float2half(sh_P[idx]);
    }
    __syncthreads();

    // Each warp handles 2 tiles of 16 rows of d (total 8 tiles = 128 rows).
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      const int d0 = (warp * 2 + ti) * 16;
      nc_v8f acc = (nc_v8f)(0.0f);
      nc_v8h fa, fb;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int j = hi * 8 + e;
        fa[e] = *reinterpret_cast<const _Float16*>(&sh_Ks_h[j * kD + (d0 + rc)]);
        fb[e] = *reinterpret_cast<const _Float16*>(&sh_U_h[j * kV + rc]);
      }
      acc = NcMmaH(fa, fb, acc);
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d_i = d0 + hi * 8 + e;
        sh_S[d_i * kV + rc] = fmaf(g_tot, sh_S[d_i * kV + rc], acc[e]);
      }
    }
    __syncthreads();
  }

  // Write final state [128, 16] back to global memory.
  for (int idx = tid; idx < kD * kV; idx += 128) {
    const int d_i = idx / kV;
    const int c_i = idx % kV;
    state[(h * v + v0 + c_i) * kD + d_i] = sh_S[idx];
  }
}

// Step 3: SiLU(gate) * RMSNorm(raw_out) * ssm_norm -> bf16.
// grid = (T, gh), block = 64 (or v <= 256).
__global__ void GdpGateRmsNormKernel(const float* __restrict__ raw_out, const uint16_t* __restrict__ gate,
                                     const float* __restrict__ ssm_norm, uint16_t* __restrict__ out,
                                     int64_t gh, int64_t v, float rms_eps) {
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const int64_t h = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t base = (t * gh + h) * v;
  const float o = (tid < v) ? (raw_out[base + tid] * Silu(Bf16ToF32(gate[base + tid]))) : 0.0f;
  const float oss = BlockSum(o * o, smem);
  const float o_inv = rsqrtf(oss / static_cast<float>(v) + rms_eps);
  if (tid < v) {
    out[base + tid] = F32ToBf16(o * o_inv * ssm_norm[h * v + tid]);
  }
}

__global__ void LayerNormBf16Kernel(const uint16_t* __restrict__ x, const float* __restrict__ w,
                                    const float* __restrict__ b, uint16_t* __restrict__ out_bf16,
                                    int64_t start_pos, const int32_t* __restrict__ pos_dev,
                                    int64_t D, float eps) {
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const int64_t dst_row = (pos_dev != nullptr ? static_cast<int64_t>(*pos_dev) : start_pos) + t;
  const uint16_t* xt = x + t * D;
  float sum = 0.0f;
  for (int64_t j = threadIdx.x; j < D; j += blockDim.x) {
    sum += Bf16ToF32(xt[j]);
  }
  const float mean = BlockSum(sum, smem) / static_cast<float>(D);
  float vsum = 0.0f;
  for (int64_t j = threadIdx.x; j < D; j += blockDim.x) {
    const float diff = Bf16ToF32(xt[j]) - mean;
    vsum += diff * diff;
  }
  const float inv = rsqrtf(BlockSum(vsum, smem) / static_cast<float>(D) + eps);
  uint16_t* dst = out_bf16 + dst_row * D;
  for (int64_t j = threadIdx.x; j < D; j += blockDim.x) {
    dst[j] = F32ToBf16((Bf16ToF32(xt[j]) - mean) * inv * w[j] + b[j]);
  }
}

// One block per token t; quantizes K and V to fp8 e4m3fn with per-position fp32 scale.
__global__ void AppendKvFp8Kernel(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                  uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                                  float* __restrict__ k_scale, float* __restrict__ v_scale,
                                  int64_t start_pos, const int32_t* __restrict__ pos_dev, int64_t hd) {
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const int64_t p = (pos_dev != nullptr ? static_cast<int64_t>(*pos_dev) : start_pos) + t;
  const uint16_t* kt = k + t * hd;
  const uint16_t* vt = v + t * hd;

  float k_amax = 0.0f;
  float v_amax = 0.0f;
  for (int64_t d = threadIdx.x; d < hd; d += blockDim.x) {
    k_amax = fmaxf(k_amax, fabsf(Bf16ToF32(kt[d])));
    v_amax = fmaxf(v_amax, fabsf(Bf16ToF32(vt[d])));
  }
  k_amax = BlockMax(k_amax, smem);
  v_amax = BlockMax(v_amax, smem);
  const float k_sc = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
  const float v_sc = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
  const float k_inv = (k_amax > 0.0f) ? (448.0f / k_amax) : 0.0f;
  const float v_inv = (v_amax > 0.0f) ? (448.0f / v_amax) : 0.0f;
  if (threadIdx.x == 0) {
    k_scale[p] = k_sc;
    v_scale[p] = v_sc;
  }
  uint8_t* kd = k_cache + p * hd;
  uint8_t* vd = v_cache + p * hd;
  for (int64_t d = threadIdx.x; d < hd; d += blockDim.x) {
    kd[d] = FloatToFp8E4M3(Bf16ToF32(kt[d]) * k_inv);
    vd[d] = FloatToFp8E4M3(Bf16ToF32(vt[d]) * v_inv);
  }
}

// 4 warps/block (128 threads), 1 warp per (t, j) causal KV position.
__global__ void IndexerScoreKernel(const uint16_t* __restrict__ q_idx, const uint16_t* __restrict__ k_idx_cache,
                                   const uint16_t* __restrict__ w_idx, float* __restrict__ scores_out,
                                   int64_t start_pos, const int32_t* __restrict__ pos_dev,
                                   int64_t ih, int64_t idim, int64_t top_k, int64_t max_n_kv) {
  const int64_t t = blockIdx.y;
  const int64_t p = (pos_dev != nullptr ? static_cast<int64_t>(*pos_dev) : start_pos) + t;
  const int64_t n_kv = p + 1;
  if (n_kv <= top_k) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t j = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (j >= n_kv) return;

  const uint16_t* kj = k_idx_cache + j * idim;
  const float w_scale = rsqrtf(static_cast<float>(ih * idim));
  float sc = 0.0f;
  for (int64_t h = 0; h < ih; ++h) {
    const uint16_t* qh = q_idx + (t * ih + h) * idim;
    float dot = 0.0f;
    for (int64_t d = lane; d < idim; d += 32) {
      dot += Bf16ToF32(qh[d]) * Bf16ToF32(kj[d]);
    }
    dot = WarpSum(dot);
    if (dot > 0.0f) {
      sc += (Bf16ToF32(w_idx[t * ih + h]) * w_scale) * dot;
    }
  }
  if (lane == 0) {
    scores_out[t * max_n_kv + j] = sc;
  }
}

// 1 block of 256 threads per token t: exact 4-pass 8-bit MSB->LSB radix select + deterministic
// ascending-index emission (tie-breaks toward smaller KV index).
__global__ void IndexerSelectTopKKernel(const float* __restrict__ scores_in, int32_t* __restrict__ selected_out,
                                        int64_t start_pos, const int32_t* __restrict__ pos_dev,
                                        int64_t top_k, int64_t max_n_kv) {
  __shared__ uint32_t hist[256];
  __shared__ int sh_scan[256];
  __shared__ uint32_t sh_chosen;
  __shared__ int64_t sh_remaining;
  __shared__ int64_t sh_write_pos;

  const int64_t t = blockIdx.x;
  const int64_t p = (pos_dev != nullptr ? static_cast<int64_t>(*pos_dev) : start_pos) + t;
  const int64_t n_kv = p + 1;
  if (n_kv <= top_k) return;

  const int tid = threadIdx.x;
  const float* scores = scores_in + t * max_n_kv;
  int32_t* dst = selected_out + t * top_k;

  uint32_t prefix = 0;
  uint32_t mask = 0;
  int64_t remaining = top_k;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = (3 - pass) * 8;
    hist[tid] = 0;
    __syncthreads();
    for (int64_t j = tid; j < n_kv; j += 256) {
      const uint32_t key = FloatToOrderedKey(scores[j]);
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0;
      uint32_t chosen = 0;
      for (int b = 255; b >= 0; --b) {
        const uint32_t cnt = hist[b];
        if (static_cast<int64_t>(cum + cnt) >= remaining) {
          chosen = static_cast<uint32_t>(b);
          remaining -= static_cast<int64_t>(cum);
          break;
        }
        cum += cnt;
      }
      sh_chosen = chosen;
      sh_remaining = remaining;
    }
    __syncthreads();
    prefix |= (sh_chosen << shift);
    mask |= (0xFFu << shift);
    remaining = sh_remaining;
  }

  if (tid == 0) sh_write_pos = 0;
  __syncthreads();

  // Pass A: emit all indices strictly greater than pivot key in ascending index order.
  for (int64_t base = 0; base < n_kv; base += 256) {
    const int64_t j = base + tid;
    const int flag = (j < n_kv && FloatToOrderedKey(scores[j]) > prefix) ? 1 : 0;
    int total = 0;
    const int off = BlockExclusiveScan256(flag, sh_scan, &total);
    if (flag) {
      const int64_t wp = sh_write_pos + off;
      if (wp < top_k) dst[wp] = static_cast<int32_t>(j);
    }
    if (tid == 0) sh_write_pos += total;
    __syncthreads();
  }

  // Pass B: fill remaining slots with lowest indices equal to pivot key.
  for (int64_t base = 0; base < n_kv; base += 256) {
    if (sh_write_pos >= top_k) break;
    const int64_t j = base + tid;
    const int flag = (j < n_kv && FloatToOrderedKey(scores[j]) == prefix) ? 1 : 0;
    int total = 0;
    const int off = BlockExclusiveScan256(flag, sh_scan, &total);
    if (flag) {
      const int64_t wp = sh_write_pos + off;
      if (wp < top_k) dst[wp] = static_cast<int32_t>(j);
    }
    if (tid == 0) sh_write_pos += total;
    __syncthreads();
  }
}

// Warp-per-head online softmax MQA over fp8 e4m3fn KV cache. ZERO __syncthreads() in KV loop!
// MAX_ELEMS = ceil(hd / 32) (2 for hd=64, 4 for hd=128, 8 for hd=256).
template <int MAX_ELEMS>
__global__ void MqaAttnFp8Kernel(const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache,
                                 const uint8_t* __restrict__ v_cache, const float* __restrict__ k_scale,
                                 const float* __restrict__ v_scale, const int32_t* __restrict__ sel,
                                 uint16_t* __restrict__ out,
                                 int64_t start_pos, const int32_t* __restrict__ pos_dev,
                                 const uint32_t* __restrict__ tree_mask,
                                 int64_t n_heads, int64_t hd, int64_t top_k, float scale) {
  const int lane = threadIdx.x;
  const int64_t bh = blockIdx.x;
  const int64_t t = bh / n_heads;
  const int64_t h = bh % n_heads;
  const int64_t p = (pos_dev != nullptr ? static_cast<int64_t>(*pos_dev) : start_pos) + t;
  const int64_t n_kv = p + 1;
  const bool sparse = (tree_mask == nullptr) && (n_kv > top_k);
  const int64_t count = sparse ? top_k : n_kv;
  const int32_t* idx_row = sparse ? (sel + t * top_k) : nullptr;
  const uint32_t tmask = (tree_mask != nullptr) ? tree_mask[t] : 0u;
  const uint16_t* qh = q + (t * n_heads + h) * hd;

  float q_reg[MAX_ELEMS];
  float o_acc[MAX_ELEMS];
  #pragma unroll
  for (int e = 0; e < MAX_ELEMS; ++e) {
    const int d = lane + e * 32;
    q_reg[e] = (d < hd) ? Bf16ToF32(qh[d]) : 0.0f;
    o_acc[e] = 0.0f;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  for (int64_t i = 0; i < count; ++i) {
    const int64_t j = sparse ? static_cast<int64_t>(idx_row[i]) : i;
    if (tree_mask != nullptr && j >= start_pos && ((tmask >> (j - start_pos)) & 1u) == 0u) continue;
    const uint8_t* kj = k_cache + j * hd;
    const uint8_t* vj = v_cache + j * hd;
    float dot = 0.0f;
    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e) {
      const int d = lane + e * 32;
      if (d < hd) dot += q_reg[e] * Fp8E4M3ToFloat(kj[d]);
    }
    const float logit = WarpSum(dot) * (k_scale[j] * scale);
    const float new_max = fmaxf(m_max, logit);
    const float corr = expf(m_max - new_max);
    const float p_raw = expf(logit - new_max);
    const float pv = p_raw * v_scale[j];
    l_sum = l_sum * corr + p_raw;
    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e) {
      const int d = lane + e * 32;
      if (d < hd) o_acc[e] = o_acc[e] * corr + pv * Fp8E4M3ToFloat(vj[d]);
    }
    m_max = new_max;
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  uint16_t* oh = out + (t * n_heads + h) * hd;
  #pragma unroll
  for (int e = 0; e < MAX_ELEMS; ++e) {
    const int d = lane + e * 32;
    if (d < hd) oh[d] = F32ToBf16(o_acc[e] * inv_l);
  }
}

// Split-KV attention (T <= 16): grid = (n_heads, split_kv, T), block = 32 (1 warp).
template <int MAX_ELEMS>
__global__ void MqaAttnSplitFp8Kernel(const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache,
                                      const uint8_t* __restrict__ v_cache, const float* __restrict__ k_scale,
                                      const float* __restrict__ v_scale, const int32_t* __restrict__ sel,
                                      float* __restrict__ split_o, float* __restrict__ split_m,
                                      float* __restrict__ split_l,
                                      int64_t start_pos, const int32_t* __restrict__ pos_dev,
                                      const uint32_t* __restrict__ tree_mask,
                                      int64_t n_heads, int64_t hd, int64_t top_k, int64_t split_kv,
                                      float scale) {
  const int lane = threadIdx.x;
  const int64_t h = blockIdx.x;
  const int64_t s = blockIdx.y;
  const int64_t t = blockIdx.z;
  const int64_t p = (pos_dev != nullptr ? static_cast<int64_t>(*pos_dev) : start_pos) + t;
  const int64_t n_kv = p + 1;
  const bool sparse = (tree_mask == nullptr) && (n_kv > top_k);
  const int64_t count = sparse ? top_k : n_kv;
  const int64_t chunk = (count + split_kv - 1) / split_kv;
  const int64_t i_begin = s * chunk;
  const int64_t i_end = (i_begin + chunk < count) ? (i_begin + chunk) : count;

  const int64_t slot_idx = (t * n_heads + h) * split_kv + s;
  float* o_dst = split_o + slot_idx * hd;
  if (i_begin >= i_end) {
    if (lane == 0) {
      split_m[slot_idx] = -1e30f;
      split_l[slot_idx] = 0.0f;
    }
    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e) {
      const int d = lane + e * 32;
      if (d < hd) o_dst[d] = 0.0f;
    }
    return;
  }

  const int32_t* sel_row = sparse ? (sel + t * top_k) : nullptr;
  const uint32_t tmask = (tree_mask != nullptr) ? tree_mask[t] : 0u;
  const uint16_t* qh = q + (t * n_heads + h) * hd;
  float q_reg[MAX_ELEMS];
  float o_acc[MAX_ELEMS];
  #pragma unroll
  for (int e = 0; e < MAX_ELEMS; ++e) {
    const int d = lane + e * 32;
    q_reg[e] = (d < hd) ? Bf16ToF32(qh[d]) : 0.0f;
    o_acc[e] = 0.0f;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  for (int64_t i = i_begin; i < i_end; ++i) {
    const int64_t j = sparse ? static_cast<int64_t>(sel_row[i]) : i;
    if (tree_mask != nullptr && j >= start_pos && ((tmask >> (j - start_pos)) & 1u) == 0u) continue;
    const uint8_t* kj = k_cache + j * hd;
    const uint8_t* vj = v_cache + j * hd;
    float dot = 0.0f;
    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e) {
      const int d = lane + e * 32;
      if (d < hd) dot += q_reg[e] * Fp8E4M3ToFloat(kj[d]);
    }
    const float logit = WarpSum(dot) * (k_scale[j] * scale);
    const float new_max = fmaxf(m_max, logit);
    const float corr = expf(m_max - new_max);
    const float p_raw = expf(logit - new_max);
    const float pv = p_raw * v_scale[j];
    l_sum = l_sum * corr + p_raw;
    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e) {
      const int d = lane + e * 32;
      if (d < hd) o_acc[e] = o_acc[e] * corr + pv * Fp8E4M3ToFloat(vj[d]);
    }
    m_max = new_max;
  }

  if (lane == 0) {
    split_m[slot_idx] = m_max;
    split_l[slot_idx] = l_sum;
  }
  #pragma unroll
  for (int e = 0; e < MAX_ELEMS; ++e) {
    const int d = lane + e * 32;
    if (d < hd) o_dst[d] = o_acc[e];
  }
}

__global__ void MqaSplitCombineKernel(const float* __restrict__ split_o, const float* __restrict__ split_m,
                                      const float* __restrict__ split_l, uint16_t* __restrict__ out,
                                      int64_t n_heads, int64_t hd, int64_t split_kv) {
  const int64_t h = blockIdx.x;
  const int64_t t = blockIdx.y;
  const int64_t th = t * n_heads + h;
  const float* mh = split_m + th * split_kv;
  const float* lh = split_l + th * split_kv;

  float m_glob = -1e30f;
  for (int64_t s = 0; s < split_kv; ++s) {
    if (lh[s] > 0.0f) m_glob = fmaxf(m_glob, mh[s]);
  }
  float l_glob = 0.0f;
  float w[32];
  for (int64_t s = 0; s < split_kv; ++s) {
    w[s] = (lh[s] > 0.0f) ? expf(mh[s] - m_glob) : 0.0f;
    l_glob += lh[s] * w[s];
  }
  const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
  uint16_t* dst = out + th * hd;
  for (int64_t d = threadIdx.x; d < hd; d += blockDim.x) {
    float acc = 0.0f;
    for (int64_t s = 0; s < split_kv; ++s) {
      if (w[s] > 0.0f) acc += split_o[(th * split_kv + s) * hd + d] * w[s];
    }
    dst[d] = F32ToBf16(acc * inv_l);
  }
}

__global__ void ReluSqrTanhClampKernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out,
                                       int64_t n, float limit) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = F32ToBf16(ReluSqrTanhClamp(Bf16ToF32(in[idx]), limit));
}

// 4 warps per block (128 threads): 4 experts per block, warp-shuffle dot over H.
__global__ void RouterScoreKernel(const uint16_t* __restrict__ shortcut, const float* __restrict__ router_w,
                                  const float* __restrict__ bias, float* __restrict__ prob_out,
                                  float* __restrict__ sel_out, int64_t H, int64_t E, bool bias_on_logits) {
  const int64_t t = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t e = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (e >= E) return;
  const uint16_t* x = shortcut + t * H;
  const float* wr = router_w + e * H;
  float sum = 0.0f;
  for (int64_t j = lane; j < H; j += 32) {
    sum += wr[j] * Bf16ToF32(x[j]);
  }
  sum = WarpSum(sum);
  if (lane == 0) {
    const float prob = Sigmoid(sum);
    prob_out[t * E + e] = prob;
    sel_out[t * E + e] = bias_on_logits ? Sigmoid(sum + bias[e]) : (prob + bias[e]);
  }
}

// Warp-parallel top-K selection (<<<T, 32>>>), exact tie-break by smaller expert index.
// Register-caches up to E <= 512 (16 floats/lane) for zero global re-reads/writes.
__global__ void RouterSelectTopKKernel(const float* __restrict__ prob_in, float* __restrict__ sel_in,
                                       int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
                                       int64_t E, int64_t K, bool norm_weights, float scale) {
  const int64_t t = blockIdx.x;
  const int lane = threadIdx.x;
  const float* prob_t = prob_in + t * E;
  float* sel_t = sel_in + t * E;
  int32_t* out_ids = topk_ids + t * K;
  float* out_w = topk_weights + t * K;
  const int64_t k_lim = K <= 32 ? K : 32;

  float best_prob[32];
  if (E <= 512) {
    float sel_reg[16];
    int n_reg = 0;
    for (int64_t e = lane; e < E; e += 32) {
      sel_reg[n_reg++] = sel_t[e];
    }
    for (int64_t k = 0; k < k_lim; ++k) {
      float bv = -INFINITY;
      int32_t be = static_cast<int32_t>(E);
      int b_idx = -1;
      for (int i = 0; i < n_reg; ++i) {
        const float v = sel_reg[i];
        const int32_t e = static_cast<int32_t>(lane + i * 32);
        if (v > bv || (v == bv && e < be)) {
          bv = v;
          be = e;
          b_idx = i;
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off);
        const int32_t oe = __shfl_xor(be, off);
        if (ov > bv || (ov == bv && oe < be)) {
          bv = ov;
          be = oe;
        }
      }
      if ((be & 31) == lane && b_idx >= 0 && (lane + b_idx * 32) == be) {
        sel_reg[b_idx] = -INFINITY;
      }
      if (lane == 0) {
        out_ids[k] = be;
        best_prob[k] = prob_t[be];
      }
    }
  } else {
    for (int64_t k = 0; k < k_lim; ++k) {
      float bv = -INFINITY;
      int32_t be = static_cast<int32_t>(E);
      for (int64_t e = lane; e < E; e += 32) {
        const float v = sel_t[e];
        if (v > bv || (v == bv && static_cast<int32_t>(e) < be)) {
          bv = v;
          be = static_cast<int32_t>(e);
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off);
        const int32_t oe = __shfl_xor(be, off);
        if (ov > bv || (ov == bv && oe < be)) {
          bv = ov;
          be = oe;
        }
      }
      if (lane == 0) {
        out_ids[k] = be;
        best_prob[k] = prob_t[be];
        sel_t[be] = -INFINITY;
      }
      __syncthreads();
    }
  }

  if (lane == 0) {
    float sum = 0.0f;
    for (int64_t i = 0; i < k_lim; ++i) sum += best_prob[i];
    const float inv = (norm_weights && sum > 0.0f) ? (scale / sum) : scale;
    for (int64_t i = 0; i < k_lim; ++i) out_w[i] = best_prob[i] * inv;
  }
}

// Warp-per-16-row-tile vectorized w4a16 dot product matching PackW4Nibbles:
//   dw_idx = (((tile * kblocks + kb) * 2 + lh) * 16 + r) * 4 + s
__device__ __forceinline__ float W4DotTileWarp(const uint32_t* __restrict__ wq_tile,
                                               const uint32_t* __restrict__ wsz_tile,
                                               const float* __restrict__ x, int64_t K, int group) {
  const int lane = threadIdx.x & 31;
  const int r = lane & 15;
  const int lh = lane >> 4;
  const int64_t kblocks = K >> 6;
  const uint4* wq4_base = reinterpret_cast<const uint4*>(wq_tile) + lh * 16 + r;
  const int lh_off = lh * 4;
  float acc = 0.0f;
  if (group == 64) {
    for (int64_t kb = 0; kb < kblocks; ++kb) {
      const uint32_t sz = wsz_tile[kb * 16 + r];
      const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(sz & 0xFFFFu)));
      const float nz_off = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz >> 16)));
      const uint4 dws = wq4_base[kb * 32];
      const uint32_t dw_arr[4] = {dws.x, dws.y, dws.z, dws.w};
      const float* x_kb = x + (kb << 6) + lh_off;
      float g_acc = 0.0f;
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t dw = dw_arr[s];
        const float* xs = x_kb + (s << 4);
        g_acc += (static_cast<float>(((dw >> 0) & 0xFu) ^ 0x8u) + nz_off) * xs[0];
        g_acc += (static_cast<float>(((dw >> 4) & 0xFu) ^ 0x8u) + nz_off) * xs[8];
        g_acc += (static_cast<float>(((dw >> 8) & 0xFu) ^ 0x8u) + nz_off) * xs[1];
        g_acc += (static_cast<float>(((dw >> 12) & 0xFu) ^ 0x8u) + nz_off) * xs[9];
        g_acc += (static_cast<float>(((dw >> 16) & 0xFu) ^ 0x8u) + nz_off) * xs[2];
        g_acc += (static_cast<float>(((dw >> 20) & 0xFu) ^ 0x8u) + nz_off) * xs[10];
        g_acc += (static_cast<float>(((dw >> 24) & 0xFu) ^ 0x8u) + nz_off) * xs[3];
        g_acc += (static_cast<float>(((dw >> 28) & 0xFu) ^ 0x8u) + nz_off) * xs[11];
      }
      acc += sc * g_acc;
    }
  } else {
    for (int64_t kb = 0; kb < kblocks; ++kb) {
      const uint32_t sz0 = wsz_tile[(kb * 2 + 0) * 16 + r];
      const uint32_t sz1 = wsz_tile[(kb * 2 + 1) * 16 + r];
      const float sc0 = __half2float(__ushort_as_half(static_cast<unsigned short>(sz0 & 0xFFFFu)));
      const float nz0 = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz0 >> 16)));
      const float sc1 = __half2float(__ushort_as_half(static_cast<unsigned short>(sz1 & 0xFFFFu)));
      const float nz1 = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz1 >> 16)));
      const uint4 dws = wq4_base[kb * 32];
      const uint32_t dw_arr[4] = {dws.x, dws.y, dws.z, dws.w};
      const float* x_kb = x + (kb << 6) + lh_off;
      float g0 = 0.0f, g1 = 0.0f;
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t dw = dw_arr[s];
        const float* xs = x_kb + (s << 4);
        const float nz = (s < 2) ? nz0 : nz1;
        float dacc = 0.0f;
        dacc += (static_cast<float>(((dw >> 0) & 0xFu) ^ 0x8u) + nz) * xs[0];
        dacc += (static_cast<float>(((dw >> 4) & 0xFu) ^ 0x8u) + nz) * xs[8];
        dacc += (static_cast<float>(((dw >> 8) & 0xFu) ^ 0x8u) + nz) * xs[1];
        dacc += (static_cast<float>(((dw >> 12) & 0xFu) ^ 0x8u) + nz) * xs[9];
        dacc += (static_cast<float>(((dw >> 16) & 0xFu) ^ 0x8u) + nz) * xs[2];
        dacc += (static_cast<float>(((dw >> 20) & 0xFu) ^ 0x8u) + nz) * xs[10];
        dacc += (static_cast<float>(((dw >> 24) & 0xFu) ^ 0x8u) + nz) * xs[3];
        dacc += (static_cast<float>(((dw >> 28) & 0xFu) ^ 0x8u) + nz) * xs[11];
        if (s < 2) g0 += dacc; else g1 += dacc;
      }
      acc += sc0 * g0 + sc1 * g1;
    }
  }
  return acc + __shfl_xor(acc, 16);
}

__global__ void MoeUpBf16Kernel(const uint16_t* __restrict__ latent_in, const int32_t* __restrict__ topk_ids,
                                const uint16_t* __restrict__ up_all, float* __restrict__ exp_act,
                                int64_t L, int64_t F, int64_t K, float clamp_limit) {
  const int64_t tk = blockIdx.x;
  const int64_t t = tk / K;
  const int64_t e = topk_ids[tk];
  const uint16_t* x = latent_in + t * L;
  const uint16_t* w_base = up_all + e * F * L;
  float* out = exp_act + tk * F;
  for (int64_t row = threadIdx.x; row < F; row += blockDim.x) {
    const uint16_t* wr = w_base + row * L;
    float acc = 0.0f;
    for (int64_t k = 0; k < L; ++k) {
      acc += Bf16ToF32(wr[k]) * Bf16ToF32(x[k]);
    }
    out[row] = ReluSqrTanhClamp(acc, clamp_limit);
  }
}

__global__ void MoeDownAccumBf16Kernel(const float* __restrict__ exp_act, const int32_t* __restrict__ topk_ids,
                                       const float* __restrict__ topk_weights, const uint16_t* __restrict__ down_all,
                                       float* __restrict__ latent_out, int64_t L, int64_t F, int64_t K) {
  const int64_t t = blockIdx.x;
  float* out = latent_out + t * L;
  for (int64_t row = threadIdx.x; row < L; row += blockDim.x) {
    float total = 0.0f;
    for (int64_t ki = 0; ki < K; ++ki) {
      const int64_t e = topk_ids[t * K + ki];
      const float wt = topk_weights[t * K + ki];
      const float* act = exp_act + (t * K + ki) * F;
      const uint16_t* wr = down_all + (e * L + row) * F;
      float acc = 0.0f;
      for (int64_t k = 0; k < F; ++k) {
        acc += Bf16ToF32(wr[k]) * act[k];
      }
      total += wt * acc;
    }
    out[row] = total;
  }
}

// ---- gfx1201 WMMA 16x16x16 f16 w4a16 MoE kernels ------------------------------------------------

typedef __attribute__((address_space(1))) const nc_u4v* nc_gw4_t;
typedef __attribute__((address_space(1))) const unsigned long long* nc_gu2_t;
typedef __attribute__((address_space(1))) const unsigned* nc_gu1_t;

__device__ __forceinline__ nc_v8h NcFragA(nc_gu2_t p, int u) {
  union {
    unsigned long long w[2];
    nc_v8h f;
  } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  return x.f;
}

__device__ __forceinline__ nc_v8h NcDequantW4(unsigned w, __half2 nz) {
  constexpr unsigned kK64 = 0x64646464u;
  const unsigned t0 = (w & 0x0F0F0F0Fu) ^ 0x08080808u;
  const unsigned t1 = ((w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
  union {
    unsigned u[4];
    __half2 h2[4];
    nc_v8h f;
  } x;
  x.u[0] = __builtin_amdgcn_perm(kK64, t0, 0x05010400u);
  x.u[1] = __builtin_amdgcn_perm(kK64, t0, 0x05030402u);
  x.u[2] = __builtin_amdgcn_perm(kK64, t1, 0x05010400u);
  x.u[3] = __builtin_amdgcn_perm(kK64, t1, 0x05030402u);
  #pragma unroll
  for (int i = 0; i < 4; ++i) x.h2[i] = __hadd2(x.h2[i], nz);
  return x.f;
}



template <int G>
__device__ __forceinline__ nc_v8f NcRunW4KLoop(nc_gu2_t pa, nc_gw4_t pw, nc_gu1_t ps, int groups) {
  nc_v8f acc = (nc_v8f)(0.f);
  if constexpr (G >= 64) {
    constexpr int kBpg = G / 64;
    for (int g = 0; g < groups; ++g) {
      const unsigned sz = ps[static_cast<size_t>(g) * 16];
      const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(sz & 0xFFFFu)));
      const __half2 nz = __half2half2(__ushort_as_half(static_cast<unsigned short>(sz >> 16)));
      nc_v8f g_acc;
      #pragma unroll
      for (int b = 0; b < kBpg; ++b) {
        const size_t o = static_cast<size_t>(g * kBpg + b) * 32;
        const nc_u4v wv = __builtin_nontemporal_load(&pw[o]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int u = b * 4 + s;
          const nc_v8h afrag = NcFragA(pa, u);
          const nc_v8h bfrag = NcDequantW4(wv[s], nz);
          g_acc = (u == 0) ? NcMmaH(afrag, bfrag, (nc_v8f)(0.f)) : NcMmaH(afrag, bfrag, g_acc);
        }
      }
      #pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = fmaf(g_acc[e], sc, acc[e]);
      pa += (G / 16) * 4;
    }
  } else {
    constexpr int kGpb = 64 / G;
    constexpr int kSpg = G / 16;
    const int blocks = groups / kGpb;
    for (int b = 0; b < blocks; ++b) {
      const nc_u4v wv = __builtin_nontemporal_load(&pw[static_cast<size_t>(b) * 32]);
      #pragma unroll
      for (int h = 0; h < kGpb; ++h) {
        const int g = b * kGpb + h;
        const unsigned sz = ps[static_cast<size_t>(g) * 16];
        const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(sz & 0xFFFFu)));
        const __half2 nz = __half2half2(__ushort_as_half(static_cast<unsigned short>(sz >> 16)));
        nc_v8f g_acc;
        #pragma unroll
        for (int u = 0; u < kSpg; ++u) {
          const int s = h * kSpg + u;
          const nc_v8h afrag = NcFragA(pa, u);
          const nc_v8h bfrag = NcDequantW4(wv[s], nz);
          g_acc = (u == 0) ? NcMmaH(afrag, bfrag, (nc_v8f)(0.f)) : NcMmaH(afrag, bfrag, g_acc);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(g_acc[e], sc, acc[e]);
        pa += kSpg * 4;
      }
    }
  }
  return acc;
}

__global__ void CastBf16ToF16Kernel(const uint16_t* __restrict__ in_bf16,
                                    uint16_t* __restrict__ out_f16, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out_f16[idx] = __half_as_ushort(__float2half_rn(Bf16ToF32(in_bf16[idx])));
}

// T == 1 WMMA Up kernel: grid = ((F + 63) / 64, K), block = 128 (WV=4, SK=1).
template <int G, int WV>
__global__ __launch_bounds__(WV * 32) void MoeUpW4WmmaM1Kernel(
    const uint16_t* __restrict__ latent_f16, const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ up_wq, const uint32_t* __restrict__ up_wsz,
    uint16_t* __restrict__ exp_act_f16, int64_t L, int64_t F, float clamp_limit) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int slot = blockIdx.y;
  const int expert = topk_ids[slot];
  const int nt = static_cast<int>(blockIdx.x) * WV + wave;
  const int n0 = nt * 16;
  if (n0 >= F) return;

  nc_gu2_t pa = (nc_gu2_t)(const unsigned long long*)(latent_f16 + 4u * (lane >> 4));
  const size_t wq_stride = (static_cast<size_t>(F) * static_cast<size_t>(L)) >> 3;
  const size_t wsz_stride = static_cast<size_t>(F) * static_cast<size_t>(L / G);
  const int kpb = static_cast<int>(L >> 6);
  const int nsz = static_cast<int>(L / G);
  nc_gw4_t pw = (nc_gw4_t)(const nc_u4v*)(up_wq + static_cast<size_t>(expert) * wq_stride) +
                static_cast<size_t>(nt * kpb) * 32 + lane;
  nc_gu1_t ps = (nc_gu1_t)(up_wsz + static_cast<size_t>(expert) * wsz_stride) +
                static_cast<size_t>(nt * nsz) * 16 + (lane & 15);
  const nc_v8f acc = NcRunW4KLoop<G>(pa, pw, ps, nsz);
  const int n = n0 + lane;
  if (lane < 16 && n < F) {
    exp_act_f16[static_cast<size_t>(slot) * F + n] =
        __half_as_ushort(__float2half_rn(ReluSqrTanhClamp(acc[0], clamp_limit)));
  }
}

// T == 1 WMMA Down kernel: grid = ((L + WV*16 - 1) / (WV*16), K), block = WV * SK * 32.
template <int G, int WV, int SK>
__global__ __launch_bounds__(WV * SK * 32) void MoeDownW4WmmaM1Kernel(
    const uint16_t* __restrict__ exp_act_f16, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint32_t* __restrict__ down_wq,
    const uint32_t* __restrict__ down_wsz, float* __restrict__ down_scratch,
    int64_t L, int64_t F) {
  __shared__ float red[WV * SK * 16];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int col_local = wave / SK;
  const int ksplit = wave % SK;
  const int slot = blockIdx.y;
  const int expert = topk_ids[slot];
  const int nt = static_cast<int>(blockIdx.x) * WV + col_local;
  const int n0 = nt * 16;
  const int Ks = static_cast<int>(F) / SK;
  const int groups = Ks / G;
  const int kbase = ksplit * Ks;

  nc_v8f acc = (nc_v8f)(0.f);
  if (n0 < L) {
    const unsigned aoff = static_cast<unsigned>(slot) * static_cast<unsigned>(F) +
                          4u * static_cast<unsigned>(lane >> 4) + static_cast<unsigned>(kbase);
    nc_gu2_t pa = (nc_gu2_t)(const unsigned long long*)(exp_act_f16 + aoff);
    const size_t wq_stride = (static_cast<size_t>(L) * static_cast<size_t>(F)) >> 3;
    const size_t wsz_stride = static_cast<size_t>(L) * static_cast<size_t>(F / G);
    const int kpb = static_cast<int>(F >> 6);
    const int nsz = static_cast<int>(F / G);
    nc_gw4_t pw = (nc_gw4_t)(const nc_u4v*)(down_wq + static_cast<size_t>(expert) * wq_stride) +
                  static_cast<size_t>(nt * kpb + kbase / 64) * 32 + lane;
    nc_gu1_t ps = (nc_gu1_t)(down_wsz + static_cast<size_t>(expert) * wsz_stride) +
                  static_cast<size_t>(nt * nsz + kbase / G) * 16 + (lane & 15);
    acc = NcRunW4KLoop<G>(pa, pw, ps, groups);
  }

  if constexpr (SK == 1) {
    const int n = n0 + lane;
    if (lane < 16 && n < L) {
      down_scratch[static_cast<size_t>(slot) * L + n] = topk_weights[slot] * acc[0];
    }
  } else {
    if (lane < 16) red[(col_local * SK + ksplit) * 16 + lane] = acc[0];
    __syncthreads();
    if (tid < WV * 16) {
      const int col = tid >> 4;
      const int l = tid & 15;
      const int n = (static_cast<int>(blockIdx.x) * WV + col) * 16 + l;
      if (n < L) {
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < SK; ++s) v += red[(col * SK + s) * 16 + l];
        down_scratch[static_cast<size_t>(slot) * L + n] = topk_weights[slot] * v;
      }
    }
  }
}

// Builds compact active-expert groups (up to 16 tokens per group) for WMMA grouped MoE.
__global__ void MoeBuildGroupPlanKernel(int32_t* __restrict__ exp_counts,
                                        int32_t* __restrict__ exp_offsets,
                                        int32_t* __restrict__ grp_expert,
                                        int32_t* __restrict__ grp_start,
                                        int32_t* __restrict__ grp_count,
                                        int32_t* __restrict__ plan_meta,
                                        int64_t E) {
  if (threadIdx.x != 0) return;
  int32_t sum = 0;
  int32_t ng = 0;
  for (int64_t e = 0; e < E; ++e) {
    const int32_t cnt = exp_counts[e];
    exp_offsets[e] = sum;
    exp_counts[e] = 0;
    int32_t off = sum;
    int32_t rem = cnt;
    while (rem > 0) {
      const int32_t take = rem > 16 ? 16 : rem;
      grp_expert[ng] = static_cast<int32_t>(e);
      grp_start[ng] = off;
      grp_count[ng] = take;
      ++ng;
      off += take;
      rem -= take;
    }
    sum += cnt;
  }
  exp_offsets[E] = sum;
  plan_meta[0] = ng;
}

// T >= 2 WMMA grouped Up kernel: grid = ((F + 63) / 64, max_groups), block = 128 (4 warps).
template <int G, int WV>
__global__ __launch_bounds__(WV * 32) void MoeUpW4WmmaGroupedKernel(
    const uint16_t* __restrict__ latent_f16, const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ grp_expert, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count, const int32_t* __restrict__ plan_meta,
    const uint32_t* __restrict__ up_wq, const uint32_t* __restrict__ up_wsz,
    uint16_t* __restrict__ exp_act_f16, int64_t L, int64_t F, int64_t K, float clamp_limit) {
  const int g = blockIdx.y;
  if (g >= plan_meta[0]) return;
  const int expert = grp_expert[g];
  const int start = grp_start[g];
  const int count = grp_count[g];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int nt = static_cast<int>(blockIdx.x) * WV + wave;
  const int n0 = nt * 16;
  if (n0 >= F) return;

  const int row_in_grp = (lane & 15) < count ? (lane & 15) : (count - 1);
  const int a_row = sorted_tk[start + row_in_grp] / static_cast<int>(K);
  nc_gu2_t pa = (nc_gu2_t)(const unsigned long long*)(latent_f16 + static_cast<size_t>(a_row) * L + 4u * (lane >> 4));
  const size_t wq_stride = (static_cast<size_t>(F) * static_cast<size_t>(L)) >> 3;
  const size_t wsz_stride = static_cast<size_t>(F) * static_cast<size_t>(L / G);
  const int kpb = static_cast<int>(L >> 6);
  const int nsz = static_cast<int>(L / G);
  nc_gw4_t pw = (nc_gw4_t)(const nc_u4v*)(up_wq + static_cast<size_t>(expert) * wq_stride) +
                static_cast<size_t>(nt * kpb) * 32 + lane;
  nc_gu1_t ps = (nc_gu1_t)(up_wsz + static_cast<size_t>(expert) * wsz_stride) +
                static_cast<size_t>(nt * nsz) * 16 + (lane & 15);
  const nc_v8f acc = NcRunW4KLoop<G>(pa, pw, ps, nsz);
  const int n = n0 + (lane & 15);
  if (n < F) {
    const int m0 = 8 * (lane >> 4);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = m0 + e;
      if (m < count) {
        const int tk = sorted_tk[start + m];
        exp_act_f16[static_cast<size_t>(tk) * F + n] =
            __half_as_ushort(__float2half_rn(ReluSqrTanhClamp(acc[e], clamp_limit)));
      }
    }
  }
}

// T >= 2 WMMA grouped Down kernel: grid = ((L + 63) / 64, max_groups), block = 128 (4 warps).
template <int G, int WV>
__global__ __launch_bounds__(WV * 32) void MoeDownW4WmmaGroupedKernel(
    const uint16_t* __restrict__ exp_act_f16, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ grp_expert, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count, const int32_t* __restrict__ plan_meta,
    const uint32_t* __restrict__ down_wq, const uint32_t* __restrict__ down_wsz,
    float* __restrict__ down_scratch, int64_t L, int64_t F) {
  const int g = blockIdx.y;
  if (g >= plan_meta[0]) return;
  const int expert = grp_expert[g];
  const int start = grp_start[g];
  const int count = grp_count[g];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int nt = static_cast<int>(blockIdx.x) * WV + wave;
  const int n0 = nt * 16;
  if (n0 >= L) return;

  const int row_in_grp = (lane & 15) < count ? (lane & 15) : (count - 1);
  const int a_row = sorted_tk[start + row_in_grp];
  nc_gu2_t pa = (nc_gu2_t)(const unsigned long long*)(exp_act_f16 + static_cast<size_t>(a_row) * F + 4u * (lane >> 4));
  const size_t wq_stride = (static_cast<size_t>(L) * static_cast<size_t>(F)) >> 3;
  const size_t wsz_stride = static_cast<size_t>(L) * static_cast<size_t>(F / G);
  const int kpb = static_cast<int>(F >> 6);
  const int nsz = static_cast<int>(F / G);
  nc_gw4_t pw = (nc_gw4_t)(const nc_u4v*)(down_wq + static_cast<size_t>(expert) * wq_stride) +
                static_cast<size_t>(nt * kpb) * 32 + lane;
  nc_gu1_t ps = (nc_gu1_t)(down_wsz + static_cast<size_t>(expert) * wsz_stride) +
                static_cast<size_t>(nt * nsz) * 16 + (lane & 15);
  const nc_v8f acc = NcRunW4KLoop<G>(pa, pw, ps, nsz);
  const int n = n0 + (lane & 15);
  if (n < L) {
    const int m0 = 8 * (lane >> 4);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = m0 + e;
      if (m < count) {
        const int tk = sorted_tk[start + m];
        down_scratch[static_cast<size_t>(tk) * L + n] = topk_weights[tk] * acc[e];
      }
    }
  }
}

__global__ void MoeUpW4Kernel(const uint16_t* __restrict__ latent_in, const int32_t* __restrict__ topk_ids,
                              const uint32_t* __restrict__ up_wq, const uint32_t* __restrict__ up_wsz,
                              float* __restrict__ exp_act, int64_t L, int64_t F, int64_t K, int group,
                              float clamp_limit) {
  extern __shared__ float sh_x[];  // [L]
  const int64_t tk = blockIdx.y;
  const int64_t t = tk / K;
  const int64_t e = topk_ids[tk];
  const uint16_t* x = latent_in + t * L;
  for (int64_t k = threadIdx.x; k < L; k += blockDim.x) {
    sh_x[k] = Bf16ToF32(x[k]);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  const int64_t row = tile * 16 + (lane & 15);
  if (row >= F) return;
  const int64_t kblocks = L >> 6;
  const int64_t gpr = L / group;
  const uint32_t* wq_tile = up_wq + e * (F * L / 8) + tile * kblocks * 128;
  const uint32_t* wsz_tile = up_wsz + e * (F * L / group) + tile * gpr * 16;
  const float val = W4DotTileWarp(wq_tile, wsz_tile, sh_x, L, group);
  if (lane < 16) {
    exp_act[tk * F + row] = ReluSqrTanhClamp(val, clamp_limit);
  }
}

__global__ void MoeDownW4Kernel(const float* __restrict__ exp_act, const int32_t* __restrict__ topk_ids,
                                const float* __restrict__ topk_weights, const uint32_t* __restrict__ down_wq,
                                const uint32_t* __restrict__ down_wsz, float* __restrict__ down_scratch,
                                int64_t L, int64_t F, int64_t K, int group) {
  extern __shared__ float sh_act[];  // [F]
  const int64_t ki = blockIdx.y;
  const int64_t t = blockIdx.z;
  const int64_t tk = t * K + ki;
  const int64_t e = topk_ids[tk];
  const float wt = topk_weights[tk];
  const float* act = exp_act + tk * F;
  for (int64_t k = threadIdx.x; k < F; k += blockDim.x) {
    sh_act[k] = act[k];
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  const int64_t row = tile * 16 + (lane & 15);
  if (row >= L) return;
  const int64_t kblocks = F >> 6;
  const int64_t gpr = F / group;
  const uint32_t* wq_tile = down_wq + e * (L * F / 8) + tile * kblocks * 128;
  const uint32_t* wsz_tile = down_wsz + e * (L * F / group) + tile * gpr * 16;
  const float val = W4DotTileWarp(wq_tile, wsz_tile, sh_act, F, group);
  if (lane < 16) {
    down_scratch[tk * L + row] = wt * val;
  }
}

// GPU counting sort helpers for token-grouped prefill MoE (T >= 8).
__global__ void MoeCountKernel(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ exp_counts,
                               int64_t n_tk) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_tk) return;
  atomicAdd(&exp_counts[topk_ids[i]], 1);
}

__global__ void MoePrefixSumResetKernel(int32_t* __restrict__ exp_counts, int32_t* __restrict__ exp_offsets,
                                        int64_t E) {
  if (threadIdx.x != 0) return;
  int32_t sum = 0;
  for (int64_t e = 0; e < E; ++e) {
    exp_offsets[e] = sum;
    sum += exp_counts[e];
    exp_counts[e] = 0;
  }
  exp_offsets[E] = sum;
}

__global__ void MoeScatterKernel(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ exp_counts,
                                 const int32_t* __restrict__ exp_offsets, int32_t* __restrict__ sorted_tk,
                                 int64_t n_tk) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_tk) return;
  const int32_t e = topk_ids[i];
  const int32_t pos = atomicAdd(&exp_counts[e], 1);
  sorted_tk[exp_offsets[e] + pos] = static_cast<int32_t>(i);
}

// Token-grouped w4a16 Up kernel: grid = ((F + 63) / 64, E), block = 128 (4 warps).
// Processes up to 8 tokens sharing expert e per weight read using tiled shared memory [8][64].
__global__ void MoeUpW4GroupedKernel(const uint16_t* __restrict__ latent_in,
                                     const int32_t* __restrict__ exp_counts,
                                     const int32_t* __restrict__ exp_offsets,
                                     const int32_t* __restrict__ sorted_tk,
                                     const uint32_t* __restrict__ up_wq,
                                     const uint32_t* __restrict__ up_wsz,
                                     float* __restrict__ exp_act,
                                     int64_t L, int64_t F, int64_t K, int group, float clamp_limit) {
  __shared__ float sh_x[8][64];
  const int64_t e = blockIdx.y;
  const int32_t cnt = exp_counts[e];
  if (cnt <= 0) return;
  const int32_t base_off = exp_offsets[e];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane & 15;
  const int lh = lane >> 4;
  const int lh_off = lh * 4;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  const int64_t row = tile * 16 + r;
  const bool valid_row = (row < F);
  const int64_t kblocks = L >> 6;
  const int64_t gpr = L / group;
  const uint32_t* wq_tile = up_wq + e * (F * L / 8) + tile * kblocks * 128;
  const uint32_t* wsz_tile = up_wsz + e * (F * L / group) + tile * gpr * 16;
  const uint4* wq4_base = reinterpret_cast<const uint4*>(wq_tile) + lh * 16 + r;

  for (int32_t c0 = 0; c0 < cnt; c0 += 8) {
    const int g_cnt = (cnt - c0 < 8) ? (cnt - c0) : 8;
    int32_t tk_arr[8];
    int64_t t_arr[8];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      if (g < g_cnt) {
        tk_arr[g] = sorted_tk[base_off + c0 + g];
        t_arr[g] = tk_arr[g] / K;
      } else {
        tk_arr[g] = 0;
        t_arr[g] = 0;
      }
    }

    for (int64_t kb = 0; kb < kblocks; ++kb) {
      const int64_t k_off = kb << 6;
      for (int idx = tid; idx < g_cnt * 64; idx += 128) {
        const int g = idx >> 6;
        const int kk = idx & 63;
        sh_x[g][kk] = Bf16ToF32(latent_in[t_arr[g] * L + k_off + kk]);
      }
      __syncthreads();
      if (valid_row) {
        const uint4 dws = wq4_base[kb * 32];
        const uint32_t dw_arr[4] = {dws.x, dws.y, dws.z, dws.w};
        if (group == 64) {
          const uint32_t sz = wsz_tile[kb * 16 + r];
          const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(sz & 0xFFFFu)));
          const float nz_off = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz >> 16)));
          float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          #pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint32_t dw = dw_arr[s];
            const float w0 = static_cast<float>(((dw >> 0) & 0xFu) ^ 0x8u) + nz_off;
            const float w1 = static_cast<float>(((dw >> 4) & 0xFu) ^ 0x8u) + nz_off;
            const float w2 = static_cast<float>(((dw >> 8) & 0xFu) ^ 0x8u) + nz_off;
            const float w3 = static_cast<float>(((dw >> 12) & 0xFu) ^ 0x8u) + nz_off;
            const float w4 = static_cast<float>(((dw >> 16) & 0xFu) ^ 0x8u) + nz_off;
            const float w5 = static_cast<float>(((dw >> 20) & 0xFu) ^ 0x8u) + nz_off;
            const float w6 = static_cast<float>(((dw >> 24) & 0xFu) ^ 0x8u) + nz_off;
            const float w7 = static_cast<float>(((dw >> 28) & 0xFu) ^ 0x8u) + nz_off;
            const int xoff = lh_off + (s << 4);
            for (int g = 0; g < g_cnt; ++g) {
              const float* xs = &sh_x[g][xoff];
              g_acc[g] += w0 * xs[0] + w1 * xs[8] + w2 * xs[1] + w3 * xs[9] +
                          w4 * xs[2] + w5 * xs[10] + w6 * xs[3] + w7 * xs[11];
            }
          }
          for (int g = 0; g < g_cnt; ++g) acc[g] += sc * g_acc[g];
        } else {
          const uint32_t sz0 = wsz_tile[(kb * 2 + 0) * 16 + r];
          const uint32_t sz1 = wsz_tile[(kb * 2 + 1) * 16 + r];
          const float sc0 = __half2float(__ushort_as_half(static_cast<unsigned short>(sz0 & 0xFFFFu)));
          const float nz0 = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz0 >> 16)));
          const float sc1 = __half2float(__ushort_as_half(static_cast<unsigned short>(sz1 & 0xFFFFu)));
          const float nz1 = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz1 >> 16)));
          float g0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          float g1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          #pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint32_t dw = dw_arr[s];
            const float nz = (s < 2) ? nz0 : nz1;
            const float w0 = static_cast<float>(((dw >> 0) & 0xFu) ^ 0x8u) + nz;
            const float w1 = static_cast<float>(((dw >> 4) & 0xFu) ^ 0x8u) + nz;
            const float w2 = static_cast<float>(((dw >> 8) & 0xFu) ^ 0x8u) + nz;
            const float w3 = static_cast<float>(((dw >> 12) & 0xFu) ^ 0x8u) + nz;
            const float w4 = static_cast<float>(((dw >> 16) & 0xFu) ^ 0x8u) + nz;
            const float w5 = static_cast<float>(((dw >> 20) & 0xFu) ^ 0x8u) + nz;
            const float w6 = static_cast<float>(((dw >> 24) & 0xFu) ^ 0x8u) + nz;
            const float w7 = static_cast<float>(((dw >> 28) & 0xFu) ^ 0x8u) + nz;
            const int xoff = lh_off + (s << 4);
            for (int g = 0; g < g_cnt; ++g) {
              const float* xs = &sh_x[g][xoff];
              const float d = w0 * xs[0] + w1 * xs[8] + w2 * xs[1] + w3 * xs[9] +
                              w4 * xs[2] + w5 * xs[10] + w6 * xs[3] + w7 * xs[11];
              if (s < 2) g0[g] += d; else g1[g] += d;
            }
          }
          for (int g = 0; g < g_cnt; ++g) acc[g] += sc0 * g0[g] + sc1 * g1[g];
        }
      }
      __syncthreads();
    }

    if (valid_row) {
      for (int g = 0; g < g_cnt; ++g) {
        const float val = acc[g] + __shfl_xor(acc[g], 16);
        if (lane < 16) {
          exp_act[static_cast<int64_t>(tk_arr[g]) * F + row] = ReluSqrTanhClamp(val, clamp_limit);
        }
      }
    }
  }
}

// Token-grouped w4a16 Down kernel: grid = ((L + 63) / 64, E), block = 128 (4 warps).
// Uses tiled shared memory sh_act[8][64] (2 KiB) -> works for any F.
__global__ void MoeDownW4GroupedKernel(const float* __restrict__ exp_act,
                                       const float* __restrict__ topk_weights,
                                       const int32_t* __restrict__ exp_counts,
                                       const int32_t* __restrict__ exp_offsets,
                                       const int32_t* __restrict__ sorted_tk,
                                       const uint32_t* __restrict__ down_wq,
                                       const uint32_t* __restrict__ down_wsz,
                                       float* __restrict__ down_scratch,
                                       int64_t L, int64_t F, int group) {
  __shared__ float sh_act[8][64];
  const int64_t e = blockIdx.y;
  const int32_t cnt = exp_counts[e];
  if (cnt <= 0) return;
  const int32_t base_off = exp_offsets[e];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane & 15;
  const int lh = lane >> 4;
  const int lh_off = lh * 4;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  const int64_t row = tile * 16 + r;
  const bool valid_row = (row < L);
  const int64_t kblocks = F >> 6;
  const int64_t gpr = F / group;
  const uint32_t* wq_tile = down_wq + e * (L * F / 8) + tile * kblocks * 128;
  const uint32_t* wsz_tile = down_wsz + e * (L * F / group) + tile * gpr * 16;
  const uint4* wq4_base = reinterpret_cast<const uint4*>(wq_tile) + lh * 16 + r;

  for (int32_t c0 = 0; c0 < cnt; c0 += 8) {
    const int g_cnt = (cnt - c0 < 8) ? (cnt - c0) : 8;
    int32_t tk_arr[8];
    float wt_arr[8];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      if (g < g_cnt) {
        tk_arr[g] = sorted_tk[base_off + c0 + g];
        wt_arr[g] = topk_weights[tk_arr[g]];
      } else {
        tk_arr[g] = 0;
        wt_arr[g] = 0.0f;
      }
    }

    for (int64_t kb = 0; kb < kblocks; ++kb) {
      const int64_t k_off = kb << 6;
      for (int idx = tid; idx < g_cnt * 64; idx += 128) {
        const int g = idx >> 6;
        const int kk = idx & 63;
        sh_act[g][kk] = exp_act[static_cast<int64_t>(tk_arr[g]) * F + k_off + kk];
      }
      __syncthreads();
      if (valid_row) {
        const uint4 dws = wq4_base[kb * 32];
        const uint32_t dw_arr[4] = {dws.x, dws.y, dws.z, dws.w};
        if (group == 64) {
          const uint32_t sz = wsz_tile[kb * 16 + r];
          const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(sz & 0xFFFFu)));
          const float nz_off = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz >> 16)));
          float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          #pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint32_t dw = dw_arr[s];
            const float w0 = static_cast<float>(((dw >> 0) & 0xFu) ^ 0x8u) + nz_off;
            const float w1 = static_cast<float>(((dw >> 4) & 0xFu) ^ 0x8u) + nz_off;
            const float w2 = static_cast<float>(((dw >> 8) & 0xFu) ^ 0x8u) + nz_off;
            const float w3 = static_cast<float>(((dw >> 12) & 0xFu) ^ 0x8u) + nz_off;
            const float w4 = static_cast<float>(((dw >> 16) & 0xFu) ^ 0x8u) + nz_off;
            const float w5 = static_cast<float>(((dw >> 20) & 0xFu) ^ 0x8u) + nz_off;
            const float w6 = static_cast<float>(((dw >> 24) & 0xFu) ^ 0x8u) + nz_off;
            const float w7 = static_cast<float>(((dw >> 28) & 0xFu) ^ 0x8u) + nz_off;
            const int xoff = lh_off + (s << 4);
            for (int g = 0; g < g_cnt; ++g) {
              const float* xs = &sh_act[g][xoff];
              g_acc[g] += w0 * xs[0] + w1 * xs[8] + w2 * xs[1] + w3 * xs[9] +
                          w4 * xs[2] + w5 * xs[10] + w6 * xs[3] + w7 * xs[11];
            }
          }
          for (int g = 0; g < g_cnt; ++g) acc[g] += sc * g_acc[g];
        } else {
          const uint32_t sz0 = wsz_tile[(kb * 2 + 0) * 16 + r];
          const uint32_t sz1 = wsz_tile[(kb * 2 + 1) * 16 + r];
          const float sc0 = __half2float(__ushort_as_half(static_cast<unsigned short>(sz0 & 0xFFFFu)));
          const float nz0 = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz0 >> 16)));
          const float sc1 = __half2float(__ushort_as_half(static_cast<unsigned short>(sz1 & 0xFFFFu)));
          const float nz1 = 1024.0f + __half2float(__ushort_as_half(static_cast<unsigned short>(sz1 >> 16)));
          float g0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          float g1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          #pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint32_t dw = dw_arr[s];
            const float nz = (s < 2) ? nz0 : nz1;
            const float w0 = static_cast<float>(((dw >> 0) & 0xFu) ^ 0x8u) + nz;
            const float w1 = static_cast<float>(((dw >> 4) & 0xFu) ^ 0x8u) + nz;
            const float w2 = static_cast<float>(((dw >> 8) & 0xFu) ^ 0x8u) + nz;
            const float w3 = static_cast<float>(((dw >> 12) & 0xFu) ^ 0x8u) + nz;
            const float w4 = static_cast<float>(((dw >> 16) & 0xFu) ^ 0x8u) + nz;
            const float w5 = static_cast<float>(((dw >> 20) & 0xFu) ^ 0x8u) + nz;
            const float w6 = static_cast<float>(((dw >> 24) & 0xFu) ^ 0x8u) + nz;
            const float w7 = static_cast<float>(((dw >> 28) & 0xFu) ^ 0x8u) + nz;
            const int xoff = lh_off + (s << 4);
            for (int g = 0; g < g_cnt; ++g) {
              const float* xs = &sh_act[g][xoff];
              const float d = w0 * xs[0] + w1 * xs[8] + w2 * xs[1] + w3 * xs[9] +
                              w4 * xs[2] + w5 * xs[10] + w6 * xs[3] + w7 * xs[11];
              if (s < 2) g0[g] += d; else g1[g] += d;
            }
          }
          for (int g = 0; g < g_cnt; ++g) acc[g] += sc0 * g0[g] + sc1 * g1[g];
        }
      }
      __syncthreads();
    }

    if (valid_row) {
      for (int g = 0; g < g_cnt; ++g) {
        const float val = acc[g] + __shfl_xor(acc[g], 16);
        if (lane < 16) {
          down_scratch[static_cast<int64_t>(tk_arr[g]) * L + row] = wt_arr[g] * val;
        }
      }
    }
  }
}

__global__ void MoeReduceDownKernel(const float* __restrict__ down_scratch, float* __restrict__ latent_out,
                                    int64_t T, int64_t L, int64_t K) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= T * L) return;
  const int64_t t = idx / L;
  const int64_t j = idx % L;
  float sum = 0.0f;
  for (int64_t ki = 0; ki < K; ++ki) {
    sum += down_scratch[(t * K + ki) * L + j];
  }
  latent_out[idx] = sum;
}

// Fused K-expert reduction + RMSNorm directly to bf16 latent_norm[T, L].
__global__ void MoeReduceRmsNormKernel(const float* __restrict__ down_scratch,
                                       const uint16_t* __restrict__ norm_w,
                                       uint16_t* __restrict__ lat_norm_out,
                                       int64_t L, int64_t K, float eps) {
  extern __shared__ float sh_lat[];  // [L] when L <= 2048
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x;
  const bool use_sh = (L <= 2048);
  const float* base = down_scratch + t * K * L;

  float ss = 0.0f;
  for (int64_t j = tid; j < L; j += blockDim.x) {
    float sum = 0.0f;
    for (int64_t ki = 0; ki < K; ++ki) {
      sum += base[ki * L + j];
    }
    if (use_sh) sh_lat[j] = sum;
    ss += sum * sum;
  }
  const float inv = rsqrtf(BlockSum(ss, smem) / static_cast<float>(L) + eps);
  uint16_t* out = lat_norm_out + t * L;
  if (use_sh) {
    for (int64_t j = tid; j < L; j += blockDim.x) {
      out[j] = F32ToBf16(sh_lat[j] * inv * Bf16ToF32(norm_w[j]));
    }
  } else {
    for (int64_t j = tid; j < L; j += blockDim.x) {
      float sum = 0.0f;
      for (int64_t ki = 0; ki < K; ++ki) {
        sum += base[ki * L + j];
      }
      out[j] = F32ToBf16(sum * inv * Bf16ToF32(norm_w[j]));
    }
  }
}

__global__ void RmsNormF32ToBf16Kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                      uint16_t* __restrict__ out, int64_t D, float eps) {
  __shared__ float smem[32];
  const int64_t t = blockIdx.x;
  const float* xt = x + t * D;
  float ss = 0.0f;
  for (int64_t j = threadIdx.x; j < D; j += blockDim.x) {
    ss += xt[j] * xt[j];
  }
  const float inv = rsqrtf(BlockSum(ss, smem) / static_cast<float>(D) + eps);
  for (int64_t j = threadIdx.x; j < D; j += blockDim.x) {
    out[t * D + j] = F32ToBf16(xt[j] * inv * Bf16ToF32(w[j]));
  }
}

__global__ void AddBf16Kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                              uint16_t* __restrict__ out, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = F32ToBf16(Bf16ToF32(a[idx]) + Bf16ToF32(b[idx]));
}

__global__ void Bf16ToF32Kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = Bf16ToF32(in[idx]);
}

// 1 warp (32 threads) per output (t, n) with coalesced loads and warp-shuffle sum.
__global__ void LinearBf16Kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                 uint16_t* __restrict__ out, int64_t T, int64_t N, int64_t K) {
  const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= T * N) return;
  const int64_t t = warp_id / N;
  const int64_t n = warp_id % N;
  const uint16_t* xt = x + t * K;
  const uint16_t* wn = w + n * K;
  float acc = 0.0f;
  for (int64_t k = lane; k < K; k += 32) {
    acc += Bf16ToF32(xt[k]) * Bf16ToF32(wn[k]);
  }
  acc = WarpSum(acc);
  if (lane == 0) out[warp_id] = F32ToBf16(acc);
}

inline int GridFor(int64_t n, int blk = 256) {
  return static_cast<int>((n + blk - 1) / blk);
}

}  // namespace

extern "C" {

void r4dx_nc_embed_repeat_bf16(const uint16_t* embed_tokens, const int32_t* ids, uint16_t* streams_out,
                               int64_t T, int64_t S, int64_t H, hipStream_t stream) {
  if (T <= 0) return;
  EmbedRepeatKernel<<<GridFor(T * H), 256, 0, stream>>>(embed_tokens, ids, streams_out, T, S, H);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_hc_read_norm_bf16(const uint16_t* streams, const float* w_read, const uint16_t* norm_w,
                               uint16_t* out, int64_t T, int64_t S, int64_t H, float eps, hipStream_t stream) {
  if (T <= 0) return;
  HcReadNormKernel<<<static_cast<int>(T), 256, 0, stream>>>(streams, w_read, norm_w, out, S, H, eps);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_hc_write_mix_bf16(const uint16_t* streams, const float* mix, const float* w_write,
                               const uint16_t* update, uint16_t* streams_out,
                               int64_t T, int64_t S, int64_t H, hipStream_t stream) {
  if (T <= 0) return;
  HcWriteMixKernel<<<GridFor(T * H), 256, 0, stream>>>(streams, mix, w_write, update, streams_out, T, S, H);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_hc_write_mix_read_norm_bf16(
    const uint16_t* streams, const float* mix, const float* w_write, const uint16_t* update,
    uint16_t* streams_out,
    const float* w_read1, const uint16_t* norm_w1, uint16_t* out1,
    const float* w_read2, const uint16_t* norm_w2, uint16_t* out2,
    int64_t T, int64_t S, int64_t H, float eps, hipStream_t stream) {
  if (T <= 0) return;
  HcWriteMixReadNormKernel<<<static_cast<int>(T), 256, 0, stream>>>(
      streams, mix, w_write, update, streams_out, w_read1, norm_w1, out1, w_read2, norm_w2, out2, S, H, eps);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_hc_read_bf16(const uint16_t* streams, const float* w_read, uint16_t* out,
                          int64_t T, int64_t S, int64_t H, int64_t out_stride, int mode,
                          hipStream_t stream) {
  if (T <= 0) return;
  HcReadKernel<<<GridFor(T * H), 256, 0, stream>>>(streams, w_read, out, T, S, H, out_stride, mode);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_gdp_concat_conv_silu_f32(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                      const uint16_t* conv_w, float* conv_state, float* mixed_out,
                                      int64_t T, int64_t q_dim, int64_t k_dim, int64_t v_dim,
                                      int64_t conv_k, hipStream_t stream, float* conv_hist_out,
                                      const int32_t* tree_parent) {
  const int64_t ch = q_dim + k_dim + v_dim;
  if (T <= 0 || ch <= 0) return;
  GdpConcatConvSiluKernel<<<GridFor(ch), 256, 0, stream>>>(q, k, v, conv_w, conv_state, mixed_out,
                                                           conv_hist_out, tree_parent,
                                                           T, q_dim, k_dim, v_dim, conv_k);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_gdp_recurrent_bf16(const float* mixed, const uint16_t* alpha, const uint16_t* beta,
                                const uint16_t* gate, const float* ssm_a, const float* dt_bias,
                                const float* ssm_norm, float* state, uint16_t* out,
                                int64_t T, int64_t gh, int64_t d, int64_t v, int64_t r,
                                float rms_eps, float decay_min, hipStream_t stream,
                                float* ssm_hist_out,
                                float* raw_out_scratch,
                                float* decay_scratch,
                                float* beta_scratch,
                                const int32_t* tree_parent) {
  if (T <= 0) return;
  if (d == 128 && (v % 16) == 0 && raw_out_scratch != nullptr && decay_scratch != nullptr && beta_scratch != nullptr) {
    const dim3 prep_grid(static_cast<unsigned>(T), static_cast<unsigned>(gh));
    GdpPrepQKBetaDecayKernel<<<prep_grid, 128, 0, stream>>>(
        const_cast<float*>(mixed), alpha, beta, ssm_a, dt_bias, decay_scratch, beta_scratch,
        gh, d, v, r, decay_min);
    R4DX_HIP_CHECK(hipGetLastError());
    static const bool use_wy = [] {
      const char* e = std::getenv("R4DX_NC_GDP_WY");
      return e != nullptr && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
    }();
    const dim3 rec_grid(static_cast<unsigned>(gh), static_cast<unsigned>(v / 16));
    if (use_wy && tree_parent == nullptr && T >= 16 && ssm_hist_out == nullptr) {
      GdpChunkedWyWmmaKernel<<<rec_grid, 128, 0, stream>>>(
          mixed, decay_scratch, beta_scratch, state, raw_out_scratch, T, gh, v, r);
    } else {
      const dim3 rec_blk(32, 4);
      GdpRecurrentShardedKernel<<<rec_grid, rec_blk, 0, stream>>>(
          mixed, decay_scratch, beta_scratch, state, raw_out_scratch, ssm_hist_out, tree_parent, T, gh, v, r);
    }
    R4DX_HIP_CHECK(hipGetLastError());
    const dim3 norm_grid(static_cast<unsigned>(T), static_cast<unsigned>(gh));
    int nblk = 32;
    while (nblk < v && nblk < 256) nblk <<= 1;
    GdpGateRmsNormKernel<<<norm_grid, nblk, 0, stream>>>(
        raw_out_scratch, gate, ssm_norm, out, gh, v, rms_eps);
    R4DX_HIP_CHECK(hipGetLastError());
    return;
  }
  const size_t smem_bytes = static_cast<size_t>(2 * d + 2 * v) * sizeof(float);
  GdpRecurrentKernel<<<static_cast<int>(gh), static_cast<int>(v), smem_bytes, stream>>>(
      mixed, alpha, beta, gate, ssm_a, dt_bias, ssm_norm, state, out, ssm_hist_out,
      T, gh, d, v, r, rms_eps, decay_min);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_layernorm_bf16(const uint16_t* x, const float* w, const float* b, uint16_t* out,
                            int64_t T, int64_t D, float eps, hipStream_t stream) {
  if (T <= 0) return;
  LayerNormBf16Kernel<<<static_cast<int>(T), 256, 0, stream>>>(x, w, b, out, 0, nullptr, D, eps);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_layernorm_bf16_cache(const uint16_t* x, const float* w, const float* b, uint16_t* cache,
                                  int64_t T, int64_t start_pos, const int32_t* pos_dev,
                                  int64_t D, float eps, hipStream_t stream) {
  if (T <= 0) return;
  LayerNormBf16Kernel<<<static_cast<int>(T), 256, 0, stream>>>(x, w, b, cache, start_pos, pos_dev, D, eps);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_append_kv_fp8(const uint16_t* k, const uint16_t* v,
                           uint8_t* k_cache, uint8_t* v_cache,
                           float* k_scale, float* v_scale,
                           int64_t T, int64_t start_pos, const int32_t* pos_dev,
                           int64_t hd, hipStream_t stream) {
  if (T <= 0) return;
  AppendKvFp8Kernel<<<static_cast<int>(T), 256, 0, stream>>>(
      k, v, k_cache, v_cache, k_scale, v_scale, start_pos, pos_dev, hd);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_indexer_topk(const uint16_t* q_idx, const uint16_t* k_idx_cache, const uint16_t* w_idx,
                          int32_t* selected_out, float* score_scratch,
                          int64_t T, int64_t start_pos, const int32_t* pos_dev,
                          int64_t ih, int64_t idim, int64_t top_k, int64_t max_n_kv,
                          hipStream_t stream) {
  if (T <= 0 || max_n_kv <= 0) return;
  if (pos_dev == nullptr && start_pos + T <= top_k) return;
  const dim3 grid(static_cast<unsigned>((max_n_kv + 3) / 4), static_cast<unsigned>(T));
  IndexerScoreKernel<<<grid, 128, 0, stream>>>(
      q_idx, k_idx_cache, w_idx, score_scratch, start_pos, pos_dev, ih, idim, top_k, max_n_kv);
  R4DX_HIP_CHECK(hipGetLastError());
  IndexerSelectTopKKernel<<<static_cast<int>(T), 256, 0, stream>>>(
      score_scratch, selected_out, start_pos, pos_dev, top_k, max_n_kv);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_mqa_attn_fp8(const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
                          const float* k_scale, const float* v_scale,
                          const int32_t* selected_indices, uint16_t* out,
                          float* split_o, float* split_m, float* split_l,
                          int64_t T, int64_t start_pos, const int32_t* pos_dev,
                          int64_t n_heads, int64_t hd, int64_t top_k, int64_t split_kv,
                          float scale, hipStream_t stream,
                          const uint32_t* tree_mask) {
  if (T <= 0) return;
  if (T <= 16 && split_kv > 1 && split_o != nullptr && split_m != nullptr && split_l != nullptr) {
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(split_kv), static_cast<unsigned>(T));
    if (hd <= 64) {
      MqaAttnSplitFp8Kernel<2><<<grid, 32, 0, stream>>>(
          q, k_cache, v_cache, k_scale, v_scale, selected_indices, split_o, split_m, split_l,
          start_pos, pos_dev, tree_mask, n_heads, hd, top_k, split_kv, scale);
    } else if (hd <= 128) {
      MqaAttnSplitFp8Kernel<4><<<grid, 32, 0, stream>>>(
          q, k_cache, v_cache, k_scale, v_scale, selected_indices, split_o, split_m, split_l,
          start_pos, pos_dev, tree_mask, n_heads, hd, top_k, split_kv, scale);
    } else {
      MqaAttnSplitFp8Kernel<8><<<grid, 32, 0, stream>>>(
          q, k_cache, v_cache, k_scale, v_scale, selected_indices, split_o, split_m, split_l,
          start_pos, pos_dev, tree_mask, n_heads, hd, top_k, split_kv, scale);
    }
    R4DX_HIP_CHECK(hipGetLastError());
    const dim3 cgrid(static_cast<unsigned>(n_heads), static_cast<unsigned>(T));
    MqaSplitCombineKernel<<<cgrid, 256, 0, stream>>>(
        split_o, split_m, split_l, out, n_heads, hd, split_kv);
    R4DX_HIP_CHECK(hipGetLastError());
    return;
  }

  const int blocks = static_cast<int>(T * n_heads);
  if (hd <= 64) {
    MqaAttnFp8Kernel<2><<<blocks, 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, selected_indices, out,
        start_pos, pos_dev, tree_mask, n_heads, hd, top_k, scale);
  } else if (hd <= 128) {
    MqaAttnFp8Kernel<4><<<blocks, 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, selected_indices, out,
        start_pos, pos_dev, tree_mask, n_heads, hd, top_k, scale);
  } else {
    MqaAttnFp8Kernel<8><<<blocks, 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, selected_indices, out,
        start_pos, pos_dev, tree_mask, n_heads, hd, top_k, scale);
  }
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_relu_sqr_tanh_clamp_bf16(const uint16_t* in, uint16_t* out, int64_t n, float limit,
                                      hipStream_t stream) {
  if (n <= 0) return;
  ReluSqrTanhClampKernel<<<GridFor(n), 256, 0, stream>>>(in, out, n, limit);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_router_topk_f32(const uint16_t* shortcut, const float* router_w, const float* bias,
                             int32_t* topk_ids, float* topk_weights,
                             float* prob_scratch, float* sel_scratch,
                             int64_t T, int64_t H, int64_t E, int64_t K,
                             bool norm_weights, bool bias_on_logits, float scale, hipStream_t stream) {
  if (T <= 0) return;
  const dim3 grid(static_cast<unsigned>((E + 3) / 4), static_cast<unsigned>(T));
  RouterScoreKernel<<<grid, 128, 0, stream>>>(shortcut, router_w, bias, prob_scratch, sel_scratch, H, E,
                                              bias_on_logits);
  R4DX_HIP_CHECK(hipGetLastError());
  RouterSelectTopKKernel<<<static_cast<int>(T), 32, 0, stream>>>(prob_scratch, sel_scratch, topk_ids, topk_weights,
                                                                 E, K, norm_weights, scale);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_moe_experts_bf16(const uint16_t* latent_in, const int32_t* topk_ids, const float* topk_weights,
                              const uint16_t* up_all, const uint16_t* down_all,
                              float* exp_act_scratch, float* latent_out,
                              int64_t T, int64_t L, int64_t F, int64_t K, float clamp_limit,
                              hipStream_t stream) {
  if (T <= 0) return;
  MoeUpBf16Kernel<<<static_cast<int>(T * K), 256, 0, stream>>>(
      latent_in, topk_ids, up_all, exp_act_scratch, L, F, K, clamp_limit);
  R4DX_HIP_CHECK(hipGetLastError());
  MoeDownAccumBf16Kernel<<<static_cast<int>(T), 256, 0, stream>>>(
      exp_act_scratch, topk_ids, topk_weights, down_all, latent_out, L, F, K);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_moe_experts_w4a16(const uint16_t* latent_in, const int32_t* topk_ids, const float* topk_weights,
                               const uint32_t* up_wq, const uint32_t* up_wsz,
                               const uint32_t* down_wq, const uint32_t* down_wsz,
                               uint16_t* latent_f16_scratch, uint16_t* exp_act_f16_scratch,
                               float* down_scratch,
                               int32_t* exp_counts, int32_t* exp_offsets, int32_t* sorted_tk,
                               int32_t* grp_expert, int32_t* grp_start, int32_t* grp_count, int32_t* plan_meta,
                               const uint16_t* routed_norm_w, uint16_t* lat_norm_out, float* latent_out_f32,
                               int64_t T, int64_t L, int64_t E, int64_t F, int64_t K, int group,
                               float clamp_limit, float rms_eps, hipStream_t stream) {
  if (T <= 0) return;
  CastBf16ToF16Kernel<<<GridFor(T * L), 256, 0, stream>>>(latent_in, latent_f16_scratch, T * L);
  R4DX_HIP_CHECK(hipGetLastError());

  const bool use_sk2 = ((F % 2) == 0) && (((F / 2) % group) == 0) && (((F / 2) % 64) == 0);
  if (T == 1) {
    const dim3 grid_up(static_cast<unsigned>((F + 63) / 64), static_cast<unsigned>(K));
    const dim3 grid_dn_sk2(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>(K));
    const dim3 grid_dn_sk1(static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>(K));
    if (group == 64) {
      MoeUpW4WmmaM1Kernel<64, 4><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, topk_ids, up_wq, up_wsz, exp_act_f16_scratch, L, F, clamp_limit);
      R4DX_HIP_CHECK(hipGetLastError());
      if (use_sk2) {
        MoeDownW4WmmaM1Kernel<64, 2, 2><<<grid_dn_sk2, 128, 0, stream>>>(
            exp_act_f16_scratch, topk_ids, topk_weights, down_wq, down_wsz, down_scratch, L, F);
      } else {
        MoeDownW4WmmaM1Kernel<64, 4, 1><<<grid_dn_sk1, 128, 0, stream>>>(
            exp_act_f16_scratch, topk_ids, topk_weights, down_wq, down_wsz, down_scratch, L, F);
      }
      R4DX_HIP_CHECK(hipGetLastError());
    } else {
      MoeUpW4WmmaM1Kernel<32, 4><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, topk_ids, up_wq, up_wsz, exp_act_f16_scratch, L, F, clamp_limit);
      R4DX_HIP_CHECK(hipGetLastError());
      if (use_sk2) {
        MoeDownW4WmmaM1Kernel<32, 2, 2><<<grid_dn_sk2, 128, 0, stream>>>(
            exp_act_f16_scratch, topk_ids, topk_weights, down_wq, down_wsz, down_scratch, L, F);
      } else {
        MoeDownW4WmmaM1Kernel<32, 4, 1><<<grid_dn_sk1, 128, 0, stream>>>(
            exp_act_f16_scratch, topk_ids, topk_weights, down_wq, down_wsz, down_scratch, L, F);
      }
      R4DX_HIP_CHECK(hipGetLastError());
    }
  } else {
    const int64_t n_tk = T * K;
    const int64_t max_groups = (n_tk < E + n_tk / 16) ? n_tk : (E + n_tk / 16);
    R4DX_HIP_CHECK(hipMemsetAsync(exp_counts, 0, static_cast<size_t>(E) * sizeof(int32_t), stream));
    MoeCountKernel<<<GridFor(n_tk), 256, 0, stream>>>(topk_ids, exp_counts, n_tk);
    R4DX_HIP_CHECK(hipGetLastError());
    MoeBuildGroupPlanKernel<<<1, 1, 0, stream>>>(
        exp_counts, exp_offsets, grp_expert, grp_start, grp_count, plan_meta, E);
    R4DX_HIP_CHECK(hipGetLastError());
    MoeScatterKernel<<<GridFor(n_tk), 256, 0, stream>>>(topk_ids, exp_counts, exp_offsets, sorted_tk, n_tk);
    R4DX_HIP_CHECK(hipGetLastError());

    const dim3 grid_up(static_cast<unsigned>((F + 63) / 64), static_cast<unsigned>(max_groups));
    const dim3 grid_dn(static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>(max_groups));
    if (group == 64) {
      MoeUpW4WmmaGroupedKernel<64, 4><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          up_wq, up_wsz, exp_act_f16_scratch, L, F, K, clamp_limit);
      R4DX_HIP_CHECK(hipGetLastError());
      MoeDownW4WmmaGroupedKernel<64, 4><<<grid_dn, 128, 0, stream>>>(
          exp_act_f16_scratch, topk_weights, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          down_wq, down_wsz, down_scratch, L, F);
      R4DX_HIP_CHECK(hipGetLastError());
    } else {
      MoeUpW4WmmaGroupedKernel<32, 4><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          up_wq, up_wsz, exp_act_f16_scratch, L, F, K, clamp_limit);
      R4DX_HIP_CHECK(hipGetLastError());
      MoeDownW4WmmaGroupedKernel<32, 4><<<grid_dn, 128, 0, stream>>>(
          exp_act_f16_scratch, topk_weights, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          down_wq, down_wsz, down_scratch, L, F);
      R4DX_HIP_CHECK(hipGetLastError());
    }
  }

  if (routed_norm_w != nullptr && lat_norm_out != nullptr) {
    const size_t sh_bytes = (L <= 2048) ? (static_cast<size_t>(L) * sizeof(float)) : 0;
    MoeReduceRmsNormKernel<<<static_cast<int>(T), 256, sh_bytes, stream>>>(
        down_scratch, routed_norm_w, lat_norm_out, L, K, rms_eps);
    R4DX_HIP_CHECK(hipGetLastError());
  } else if (latent_out_f32 != nullptr) {
    MoeReduceDownKernel<<<GridFor(T * L), 256, 0, stream>>>(down_scratch, latent_out_f32, T, L, K);
    R4DX_HIP_CHECK(hipGetLastError());
  }
}

}  // extern "C"

namespace {

__device__ __forceinline__ uint32_t LoadU32Unaligned(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint16_t LoadU16Unaligned(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ float LoadF16Unaligned(const uint8_t* p) {
  const uint16_t u = LoadU16Unaligned(p);
  return __half2float(*reinterpret_cast<const __half*>(&u));
}

__host__ __device__ __forceinline__ int64_t NativeRowBytes(int64_t K, int fmt) {
  if (fmt == 1) return (K / 256) * 98;
  if (fmt == 2) return (K / 256) * 74;
  if (fmt == 3) return (K / 256) * 66;
  return (K / 32) * 17;
}

template <int FMT, int BLOCK_THREADS>
struct NativeLutSmem {
  // Sized for the active format at compile time -> minimal LDS usage.
  uint8_t signs[128];
  uint32_t grid32[FMT == 1 ? 256 : 1];
  uint64_t grid64[FMT == 2 ? 512 : (FMT == 3 ? 256 : 1)];
  float fp4[FMT == 4 ? 16 : 1];

  __device__ __forceinline__ void Load(int tid) {
    if constexpr (FMT == 1) {
      for (int i = tid; i < 128; i += BLOCK_THREADS) signs[i] = d_kksigns_iq2xs[i];
      for (int i = tid; i < 256; i += BLOCK_THREADS) grid32[i] = d_kiq3xxs_grid[i];
    } else if constexpr (FMT == 2) {
      for (int i = tid; i < 128; i += BLOCK_THREADS) signs[i] = d_kksigns_iq2xs[i];
      for (int i = tid; i < 512; i += BLOCK_THREADS) grid64[i] = d_kiq2xs_grid[i];
    } else if constexpr (FMT == 3) {
      for (int i = tid; i < 128; i += BLOCK_THREADS) signs[i] = d_kksigns_iq2xs[i];
      for (int i = tid; i < 256; i += BLOCK_THREADS) grid64[i] = d_kiq2xxs_grid[i];
    } else {
      if (tid < 16) fp4[tid] = static_cast<float>(d_kkvalues_fp4[tid]);
    }
  }
};

// LDS-accelerated warp-per-row dot product for T == 1 decode.
template <int FMT, int BLOCK_THREADS>
__device__ __forceinline__ float DotNativeRowLds(const uint8_t* __restrict__ row, const float* __restrict__ x_ptr,
                                                 const NativeLutSmem<FMT, BLOCK_THREADS>& lut,
                                                 int64_t K, int lane) {
  if constexpr (FMT == 1) {
    const int64_t n_blocks = K / 256;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = 7 * l;
    const int q_off = 2 + ib32 * 8 + 2 * l;
    const int s_off = 66 + ib32 * 4;
    const int x_lane_off = ib32 * 32 + l * 8;
    float acc = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
      const uint8_t* blk = row + b * 98;
      const float d = LoadF16Unaligned(blk);
      const uint32_t aux32 = LoadU32Unaligned(blk + s_off);
      const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
      const uint8_t signs = lut.signs[(aux32 >> shift) & 127u];
      const uint32_t g1 = lut.grid32[blk[q_off + 0]];
      const uint32_t g2 = lut.grid32[blk[q_off + 1]];
      const float* xb = x_ptr + b * 256 + x_lane_off;
      float local = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
        const float w2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu) * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
        local = fmaf(w1, xb[j], local);
        local = fmaf(w2, xb[j + 4], local);
      }
      acc = fmaf(db, local, acc);
    }
    return WarpSum(acc);
  } else if constexpr (FMT == 2) {
    const int64_t n_blocks = K / 256;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + 2 * (4 * ib32 + l);
    const int sc_off = 66 + ib32;
    const int sc_shift = (l >= 2) ? 4 : 0;
    const int x_lane_off = ib32 * 32 + l * 8;
    float acc = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
      const uint8_t* blk = row + b * 74;
      const float d = LoadF16Unaligned(blk);
      const float db = d * (0.5f + static_cast<float>((blk[sc_off] >> sc_shift) & 0x0Fu)) * 0.25f;
      const uint16_t q = LoadU16Unaligned(blk + q_off);
      const uint64_t g = lut.grid64[q & 511u];
      const uint8_t signs = lut.signs[q >> 9];
      const float* xb = x_ptr + b * 256 + x_lane_off;
      float local = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float w = static_cast<float>((g >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
        local = fmaf(w, xb[j], local);
      }
      acc = fmaf(db, local, acc);
    }
    return WarpSum(acc);
  } else if constexpr (FMT == 3) {
    const int64_t n_blocks = K / 256;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int shift = 7 * l;
    const int a_off = 2 + 8 * ib32;
    const int x_lane_off = ib32 * 32 + l * 8;
    float acc = 0.0f;
    for (int64_t b = 0; b < n_blocks; ++b) {
      const uint8_t* blk = row + b * 66;
      const float d = LoadF16Unaligned(blk);
      const uint8_t q_idx = blk[a_off + l];
      const uint32_t aux32_1 = LoadU32Unaligned(blk + a_off + 4);
      const float db = d * (0.5f + static_cast<float>(aux32_1 >> 28)) * 0.25f;
      const uint64_t g = lut.grid64[q_idx];
      const uint8_t signs = lut.signs[(aux32_1 >> shift) & 127u];
      const float* xb = x_ptr + b * 256 + x_lane_off;
      float local = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float w = static_cast<float>((g >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
        local = fmaf(w, xb[j], local);
      }
      acc = fmaf(db, local, acc);
    }
    return WarpSum(acc);
  } else {
    // MXFP4: 2 lanes per 32-element block -> 16 elements/lane, coalesced & 2x wider!
    const int64_t n_blocks = K / 32;
    const int half = lane & 1;  // 0: elems [0..7] & [16..23], 1: [8..15] & [24..31]
    const int j_off = half * 8;
    float acc = 0.0f;
    for (int64_t b = (lane >> 1); b < n_blocks; b += 16) {
      const uint8_t* blk = row + b * 17;
      const uint8_t e = blk[0];
      const uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
      const float d = __uint_as_float(bits);
      const float* xb = x_ptr + b * 32 + j_off;
      float local = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint8_t q = blk[1 + j_off + j];
        local = fmaf(lut.fp4[q & 0x0Fu], xb[j], local);
        local = fmaf(lut.fp4[q >> 4], xb[j + 16], local);
      }
      acc = fmaf(d, local, acc);
    }
    return WarpSum(acc);
  }
}

// 1-to-1 register dequant of 8 weights directly into a gfx1201 WMMA 16x16x16 f16 B-fragment.
template <int FMT, int BLOCK_THREADS>
__device__ __forceinline__ nc_v8h DequantNative8ToWmma(const uint8_t* __restrict__ blk256,
                                                      const NativeLutSmem<FMT, BLOCK_THREADS>& lut,
                                                      int k_sub, int hi) {
  nc_v8h fb;
  if constexpr (FMT == 1) {
    const int ib32 = k_sub >> 1;
    const int l_iq = ((k_sub & 1) << 1) | hi;
    const float d = LoadF16Unaligned(blk256);
    const uint32_t aux32 = LoadU32Unaligned(blk256 + 66 + ib32 * 4);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const uint8_t signs = lut.signs[(aux32 >> (7 * l_iq)) & 127u];
    const uint32_t g1 = lut.grid32[blk256[2 + ib32 * 8 + 2 * l_iq + 0]];
    const uint32_t g2 = lut.grid32[blk256[2 + ib32 * 8 + 2 * l_iq + 1]];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float w1 = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
      const float w2 = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu) * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
      const __half h1 = __float2half(w1);
      const __half h2 = __float2half(w2);
      fb[j] = *reinterpret_cast<const _Float16*>(&h1);
      fb[j + 4] = *reinterpret_cast<const _Float16*>(&h2);
    }
  } else if constexpr (FMT == 2) {
    const int ib32 = k_sub >> 1;
    const int l_iq = ((k_sub & 1) << 1) | hi;
    const float d = LoadF16Unaligned(blk256);
    const int sc_shift = (l_iq >= 2) ? 4 : 0;
    const float db = d * (0.5f + static_cast<float>((blk256[66 + ib32] >> sc_shift) & 0x0Fu)) * 0.25f;
    const uint16_t q = LoadU16Unaligned(blk256 + 2 + 2 * (4 * ib32 + l_iq));
    const uint64_t g = lut.grid64[q & 511u];
    const uint8_t signs = lut.signs[q >> 9];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = db * static_cast<float>((g >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
      const __half h = __float2half(w);
      fb[j] = *reinterpret_cast<const _Float16*>(&h);
    }
  } else if constexpr (FMT == 3) {
    const int ib32 = k_sub >> 1;
    const int l_iq = ((k_sub & 1) << 1) | hi;
    const int a_off = 2 + 8 * ib32;
    const float d = LoadF16Unaligned(blk256);
    const uint32_t aux32_1 = LoadU32Unaligned(blk256 + a_off + 4);
    const float db = d * (0.5f + static_cast<float>(aux32_1 >> 28)) * 0.25f;
    const uint64_t g = lut.grid64[blk256[a_off + l_iq]];
    const uint8_t signs = lut.signs[(aux32_1 >> (7 * l_iq)) & 127u];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = db * static_cast<float>((g >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
      const __half h = __float2half(w);
      fb[j] = *reinterpret_cast<const _Float16*>(&h);
    }
  } else {
    const uint8_t* mblk = blk256 + (k_sub >> 1) * 17;
    const uint8_t e = mblk[0];
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    const float d = __uint_as_float(bits);
    const int is_hi16 = k_sub & 1;
    const uint8_t* qs = mblk + 1 + hi * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint8_t q = qs[j];
      const float w = d * lut.fp4[is_hi16 ? (q >> 4) : (q & 0x0Fu)];
      const __half h = __float2half(w);
      fb[j] = *reinterpret_cast<const _Float16*>(&h);
    }
  }
  return fb;
}

// Fast T == 1 Up: 8 warps/block = 8 output rows/block, LDS LUT + LDS x.
template <int FMT>
__global__ __launch_bounds__(256) void MoeUpNativeM1Kernel(
    const uint16_t* __restrict__ latent_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ up_raw,
    float* __restrict__ act_out,
    int64_t L, int64_t F, int64_t K, float clamp_limit) {
  __shared__ NativeLutSmem<FMT, 256> lut;
  extern __shared__ float sh_x[];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  lut.Load(tid);
  for (int64_t j = tid; j < L; j += 256) sh_x[j] = Bf16ToF32(latent_bf16[j]);
  __syncthreads();

  const int64_t f = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (f >= F) return;
  const int64_t k = blockIdx.y;
  const int64_t e = topk_ids[k];
  const int64_t row_bytes = NativeRowBytes(L, FMT);
  const uint8_t* row = up_raw + (e * F + f) * row_bytes;
  const float val = DotNativeRowLds<FMT, 256>(row, sh_x, lut, L, lane);
  if (lane == 0) {
    act_out[k * F + f] = ReluSqrTanhClamp(val, clamp_limit);
  }
}

// Fast T == 1 Down: 8 warps/block = 8 output rows/block, LDS LUT + LDS act_in.
template <int FMT>
__global__ __launch_bounds__(256) void MoeDownNativeM1Kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ down_raw,
    float* __restrict__ down_out,
    int64_t L, int64_t F) {
  __shared__ NativeLutSmem<FMT, 256> lut;
  extern __shared__ float sh_x[];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t k = blockIdx.y;
  lut.Load(tid);
  const float* x_src = act_in + k * F;
  for (int64_t j = tid; j < F; j += 256) sh_x[j] = x_src[j];
  __syncthreads();

  const int64_t l_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (l_idx >= L) return;
  const int64_t e = topk_ids[k];
  const float w = topk_weights[k];
  const int64_t row_bytes = NativeRowBytes(F, FMT);
  const uint8_t* row = down_raw + (e * L + l_idx) * row_bytes;
  const float val = DotNativeRowLds<FMT, 256>(row, sh_x, lut, F, lane);
  if (lane == 0) {
    down_out[k * L + l_idx] = val * w;
  }
}

// Grouped T >= 2 Up with gfx1201 WMMA 16x16x16 f16 + LDS LUTs.
// 4 warps/block = 64 output rows/block. grid = (ceil(F/64), max_groups).
template <int FMT>
__global__ __launch_bounds__(128) void MoeUpNativeGroupedKernel(
    const uint16_t* __restrict__ latent_f16,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ plan_meta,
    const uint8_t* __restrict__ up_raw,
    uint16_t* __restrict__ act_f16_out,
    int64_t L, int64_t F, int64_t K, float clamp_limit) {
  const int g_idx = blockIdx.y;
  if (g_idx >= plan_meta[0]) return;
  const int e = grp_expert[g_idx];
  const int gs = grp_start[g_idx];
  const int gc = grp_count[g_idx];

  __shared__ NativeLutSmem<FMT, 128> lut;
  __shared__ uint16_t sh_x[16 * 256];  // 8 KiB f16 chunk tile
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rc = lane & 15;
  const int hi = lane >> 4;
  lut.Load(tid);

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64 + warp * 16;
  const int64_t row_bytes = NativeRowBytes(L, FMT);
  const int64_t blk_bytes = (FMT == 1) ? 98 : (FMT == 2 ? 74 : (FMT == 3 ? 66 : 136));
  const int64_t n_blk256 = L / 256;
  const uint8_t* w_base = up_raw + (static_cast<int64_t>(e) * F + n0 + rc) * row_bytes;
  const bool row_ok = (n0 + rc < F);

  nc_v8f acc = (nc_v8f)(0.0f);
  for (int64_t b = 0; b < n_blk256; ++b) {
    // Cooperatively load [gc, 256] f16 activations for this K-chunk.
    const int64_t k_off = b * 256;
    for (int idx = tid; idx < 16 * 256; idx += 128) {
      const int m = idx >> 8;
      const int kk = idx & 255;
      uint16_t xv = 0;
      if (m < gc) {
        const int64_t tk = sorted_tk[gs + m];
        xv = latent_f16[(tk / K) * L + k_off + kk];
      }
      sh_x[idx] = xv;
    }
    __syncthreads();

    if (row_ok) {
      const uint8_t* blk256 = w_base + b * blk_bytes;
      #pragma unroll
      for (int k_sub = 0; k_sub < 16; ++k_sub) {
        nc_v8h fa;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint16_t hv = sh_x[rc * 256 + k_sub * 16 + hi * 8 + j];
          fa[j] = *reinterpret_cast<const _Float16*>(&hv);
        }
        const nc_v8h fb = DequantNative8ToWmma<FMT, 128>(blk256, lut, k_sub, hi);
        acc = NcMmaH(fa, fb, acc);
      }
    }
    __syncthreads();
  }

  // Note: WMMA C fragment has col = rc (= token m), row = hi*8 + j (= output row n0 + hi*8 + j).
  // Wait: we passed fa=x[m,k] as A and fb=w[n,k] as B, so C[m,n] has row=m=hi*8+j, col=n=rc!
  if (row_ok) {
    const int64_t f_col = n0 + rc;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int m = hi * 8 + j;
      if (m < gc) {
        const int64_t tk = sorted_tk[gs + m];
        act_f16_out[tk * F + f_col] = __half_as_ushort(__float2half(ReluSqrTanhClamp(acc[j], clamp_limit)));
      }
    }
  }
}

// Grouped T >= 2 Down with gfx1201 WMMA 16x16x16 f16 + LDS LUTs.
// 4 warps/block = 64 output rows/block. grid = (ceil(L/64), max_groups).
template <int FMT>
__global__ __launch_bounds__(128) void MoeDownNativeGroupedKernel(
    const uint16_t* __restrict__ act_f16,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ plan_meta,
    const uint8_t* __restrict__ down_raw,
    float* __restrict__ down_out,
    int64_t L, int64_t F) {
  const int g_idx = blockIdx.y;
  if (g_idx >= plan_meta[0]) return;
  const int e = grp_expert[g_idx];
  const int gs = grp_start[g_idx];
  const int gc = grp_count[g_idx];

  __shared__ NativeLutSmem<FMT, 128> lut;
  __shared__ uint16_t sh_x[16 * 256];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rc = lane & 15;
  const int hi = lane >> 4;
  lut.Load(tid);

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64 + warp * 16;
  const int64_t row_bytes = NativeRowBytes(F, FMT);
  const int64_t blk_bytes = (FMT == 1) ? 98 : (FMT == 2 ? 74 : (FMT == 3 ? 66 : 136));
  const int64_t n_blk256 = F / 256;
  const uint8_t* w_base = down_raw + (static_cast<int64_t>(e) * L + n0 + rc) * row_bytes;
  const bool row_ok = (n0 + rc < L);

  nc_v8f acc = (nc_v8f)(0.0f);
  for (int64_t b = 0; b < n_blk256; ++b) {
    const int64_t k_off = b * 256;
    for (int idx = tid; idx < 16 * 256; idx += 128) {
      const int m = idx >> 8;
      const int kk = idx & 255;
      uint16_t xv = 0;
      if (m < gc) {
        const int64_t tk = sorted_tk[gs + m];
        xv = act_f16[tk * F + k_off + kk];
      }
      sh_x[idx] = xv;
    }
    __syncthreads();

    if (row_ok) {
      const uint8_t* blk256 = w_base + b * blk_bytes;
      #pragma unroll
      for (int k_sub = 0; k_sub < 16; ++k_sub) {
        nc_v8h fa;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint16_t hv = sh_x[rc * 256 + k_sub * 16 + hi * 8 + j];
          fa[j] = *reinterpret_cast<const _Float16*>(&hv);
        }
        const nc_v8h fb = DequantNative8ToWmma<FMT, 128>(blk256, lut, k_sub, hi);
        acc = NcMmaH(fa, fb, acc);
      }
    }
    __syncthreads();
  }

  if (row_ok) {
    const int64_t l_col = n0 + rc;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int m = hi * 8 + j;
      if (m < gc) {
        const int64_t tk = sorted_tk[gs + m];
        down_out[tk * L + l_col] = acc[j] * topk_weights[tk];
      }
    }
  }
}

}  // namespace

extern "C" {

void r4dx_nc_moe_experts_iq3xxs(const uint16_t* latent_in, const int32_t* topk_ids, const float* topk_weights,
                                const uint8_t* up_iq3xxs, const uint8_t* down_iq3xxs,
                                int up_fmt, int down_fmt,
                                float* exp_act_f32_scratch, float* down_scratch,
                                const uint16_t* routed_norm_w, uint16_t* lat_norm_out, float* latent_out_f32,
                                int64_t T, int64_t L, int64_t E, int64_t F, int64_t K,
                                float clamp_limit, float rms_eps, hipStream_t stream,
                                uint16_t* latent_f16_scratch,
                                uint16_t* exp_act_f16_scratch,
                                int32_t* exp_counts,
                                int32_t* exp_offsets,
                                int32_t* sorted_tk,
                                int32_t* grp_expert,
                                int32_t* grp_start,
                                int32_t* grp_count,
                                int32_t* plan_meta) {
  if (T <= 0) return;
  const bool can_grouped = (T >= 2) && (L % 256 == 0) && (F % 256 == 0) &&
                           latent_f16_scratch != nullptr && exp_act_f16_scratch != nullptr &&
                           exp_counts != nullptr && exp_offsets != nullptr && sorted_tk != nullptr &&
                           grp_expert != nullptr && grp_start != nullptr && grp_count != nullptr &&
                           plan_meta != nullptr;

  if (can_grouped) {
    CastBf16ToF16Kernel<<<GridFor(T * L), 256, 0, stream>>>(latent_in, latent_f16_scratch, T * L);
    R4DX_HIP_CHECK(hipGetLastError());

    const int64_t n_tk = T * K;
    const int64_t max_groups = (n_tk < E + n_tk / 16) ? n_tk : (E + n_tk / 16);
    R4DX_HIP_CHECK(hipMemsetAsync(exp_counts, 0, static_cast<size_t>(E) * sizeof(int32_t), stream));
    MoeCountKernel<<<GridFor(n_tk), 256, 0, stream>>>(topk_ids, exp_counts, n_tk);
    R4DX_HIP_CHECK(hipGetLastError());
    MoeBuildGroupPlanKernel<<<1, 1, 0, stream>>>(
        exp_counts, exp_offsets, grp_expert, grp_start, grp_count, plan_meta, E);
    R4DX_HIP_CHECK(hipGetLastError());
    MoeScatterKernel<<<GridFor(n_tk), 256, 0, stream>>>(topk_ids, exp_counts, exp_offsets, sorted_tk, n_tk);
    R4DX_HIP_CHECK(hipGetLastError());

    const dim3 grid_up(static_cast<unsigned>((F + 63) / 64), static_cast<unsigned>(max_groups));
    if (up_fmt == 1) {
      MoeUpNativeGroupedKernel<1><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          up_iq3xxs, exp_act_f16_scratch, L, F, K, clamp_limit);
    } else if (up_fmt == 2) {
      MoeUpNativeGroupedKernel<2><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          up_iq3xxs, exp_act_f16_scratch, L, F, K, clamp_limit);
    } else if (up_fmt == 3) {
      MoeUpNativeGroupedKernel<3><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          up_iq3xxs, exp_act_f16_scratch, L, F, K, clamp_limit);
    } else {
      MoeUpNativeGroupedKernel<4><<<grid_up, 128, 0, stream>>>(
          latent_f16_scratch, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          up_iq3xxs, exp_act_f16_scratch, L, F, K, clamp_limit);
    }
    R4DX_HIP_CHECK(hipGetLastError());

    const dim3 grid_dn(static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>(max_groups));
    if (down_fmt == 1) {
      MoeDownNativeGroupedKernel<1><<<grid_dn, 128, 0, stream>>>(
          exp_act_f16_scratch, topk_weights, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          down_iq3xxs, down_scratch, L, F);
    } else if (down_fmt == 2) {
      MoeDownNativeGroupedKernel<2><<<grid_dn, 128, 0, stream>>>(
          exp_act_f16_scratch, topk_weights, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          down_iq3xxs, down_scratch, L, F);
    } else if (down_fmt == 3) {
      MoeDownNativeGroupedKernel<3><<<grid_dn, 128, 0, stream>>>(
          exp_act_f16_scratch, topk_weights, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          down_iq3xxs, down_scratch, L, F);
    } else {
      MoeDownNativeGroupedKernel<4><<<grid_dn, 128, 0, stream>>>(
          exp_act_f16_scratch, topk_weights, sorted_tk, grp_expert, grp_start, grp_count, plan_meta,
          down_iq3xxs, down_scratch, L, F);
    }
    R4DX_HIP_CHECK(hipGetLastError());
  } else {
    const dim3 grid_up(static_cast<unsigned>((F + 7) / 8), static_cast<unsigned>(K));
    const size_t sh_up = static_cast<size_t>(L) * sizeof(float);
    if (up_fmt == 1) {
      MoeUpNativeM1Kernel<1><<<grid_up, 256, sh_up, stream>>>(
          latent_in, topk_ids, up_iq3xxs, exp_act_f32_scratch, L, F, K, clamp_limit);
    } else if (up_fmt == 2) {
      MoeUpNativeM1Kernel<2><<<grid_up, 256, sh_up, stream>>>(
          latent_in, topk_ids, up_iq3xxs, exp_act_f32_scratch, L, F, K, clamp_limit);
    } else if (up_fmt == 3) {
      MoeUpNativeM1Kernel<3><<<grid_up, 256, sh_up, stream>>>(
          latent_in, topk_ids, up_iq3xxs, exp_act_f32_scratch, L, F, K, clamp_limit);
    } else {
      MoeUpNativeM1Kernel<4><<<grid_up, 256, sh_up, stream>>>(
          latent_in, topk_ids, up_iq3xxs, exp_act_f32_scratch, L, F, K, clamp_limit);
    }
    R4DX_HIP_CHECK(hipGetLastError());

    const dim3 grid_dn(static_cast<unsigned>((L + 7) / 8), static_cast<unsigned>(K));
    const size_t sh_dn = static_cast<size_t>(F) * sizeof(float);
    if (down_fmt == 1) {
      MoeDownNativeM1Kernel<1><<<grid_dn, 256, sh_dn, stream>>>(
          exp_act_f32_scratch, topk_ids, topk_weights, down_iq3xxs, down_scratch, L, F);
    } else if (down_fmt == 2) {
      MoeDownNativeM1Kernel<2><<<grid_dn, 256, sh_dn, stream>>>(
          exp_act_f32_scratch, topk_ids, topk_weights, down_iq3xxs, down_scratch, L, F);
    } else if (down_fmt == 3) {
      MoeDownNativeM1Kernel<3><<<grid_dn, 256, sh_dn, stream>>>(
          exp_act_f32_scratch, topk_ids, topk_weights, down_iq3xxs, down_scratch, L, F);
    } else {
      MoeDownNativeM1Kernel<4><<<grid_dn, 256, sh_dn, stream>>>(
          exp_act_f32_scratch, topk_ids, topk_weights, down_iq3xxs, down_scratch, L, F);
    }
    R4DX_HIP_CHECK(hipGetLastError());
  }

  if (routed_norm_w != nullptr && lat_norm_out != nullptr) {
    const size_t sh_bytes = (L <= 2048) ? (static_cast<size_t>(L) * sizeof(float)) : 0;
    MoeReduceRmsNormKernel<<<static_cast<int>(T), 256, sh_bytes, stream>>>(
        down_scratch, routed_norm_w, lat_norm_out, L, K, rms_eps);
    R4DX_HIP_CHECK(hipGetLastError());
  } else if (latent_out_f32 != nullptr) {
    MoeReduceDownKernel<<<GridFor(T * L), 256, 0, stream>>>(down_scratch, latent_out_f32, T, L, K);
    R4DX_HIP_CHECK(hipGetLastError());
  }
}

void r4dx_nc_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                                 int64_t T, int64_t D, float eps, hipStream_t stream) {
  if (T <= 0) return;
  RmsNormF32ToBf16Kernel<<<static_cast<int>(T), 256, 0, stream>>>(x, w, out, D, eps);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n, hipStream_t stream) {
  if (n <= 0) return;
  AddBf16Kernel<<<GridFor(n), 256, 0, stream>>>(a, b, out, n);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_bf16_to_f32(const uint16_t* in, float* out, int64_t n, hipStream_t stream) {
  if (n <= 0) return;
  Bf16ToF32Kernel<<<GridFor(n), 256, 0, stream>>>(in, out, n);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_nc_linear_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int64_t T, int64_t N, int64_t K, hipStream_t stream) {
  if (T <= 0 || N <= 0) return;
  const int64_t total_warps = T * N;
  const int blocks = static_cast<int>((total_warps + 3) / 4);
  LinearBf16Kernel<<<blocks, 128, 0, stream>>>(x, w, out, T, N, K);
  R4DX_HIP_CHECK(hipGetLastError());
}

}  // extern "C"
