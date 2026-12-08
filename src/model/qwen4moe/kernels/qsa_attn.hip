// QSA layer, stage 3: attention of every query over its selected tokens (or [0, p] for dense rows) from the fp8
// paged KV cache, plus the output gate. Contracts and rounding points: include/r4dx/model/qwen4moe/qsa_kernels.h.
//
// Shape: gqa in {8, 12} (one kv head serves 8 or 12 query heads), head_dim 256, PagedKvCache block 16, K row then V row of 256
// fp8 e4m3 bytes per (block, kv head, slot). Flash-decoding structure:
//   AttnPartialKernel  grid (nsplit, kv heads * head_split, T), 256 threads (head_split workgroups share a kv head: kG / head_split
//     query heads each, see the kernel). A workgroup walks `tiles_per_split` tiles of 256
//     tokens of one (query, kv head). Per tile, thread j owns token j: it dots the kH q heads (q in LDS, fp32)
//     with the token's fp8 K row (hardware fp8 -> fp32 convert) -> scores in LDS; the tile max per head and the
//     online-softmax rescale are uniform over the workgroup; then thread d owns head dim d and accumulates
//     p[token][head] * V[token][d] for the kH heads (p from LDS, V one byte per thread per token, coalesced).
//     The unnormalised accumulator, running max and sum of the split go to the partial buffers.
//   AttnCombineKernel  grid (heads_q, T): merges the splits (max-shifted), multiplies by v_descale / l, rounds
//     to bf16, multiplies by bf16(sigmoid(gate)) and rounds again (HF: `attn_output * torch.sigmoid(gate)`).
// Token source: dense rows (nb = (p + 1) / ratio <= topk) read tokens 0..p; sparse rows read the selection
// kernel's ascending list. n_tok <= budget + ratio - 1 either way.
#include <hip/hip_runtime.h>

#include "r4dx/model/qwen4moe/qsa_device.h"
#include "r4dx/model/qwen4moe/qsa_kernels.h"

namespace qsa = r4dx::model::qwen4moe::qsa;
using qsa::Bf16ToFloat;
using qsa::FloatToBf16;

namespace {

constexpr int kHD = 256;      // head_dim
constexpr int kTile = 256;    // tokens per tile = threads
constexpr int kWaves = kTile / 32;
constexpr int kBlockSize = 16;  // PagedKvCache slots per block
constexpr float kScale = 0.0625f;  // 1 / sqrt(256), exact

typedef float v2f __attribute__((ext_vector_type(2)));

// kH query heads per workgroup (kG / kH workgroups per kv head, blockIdx.y = g * (kG / kH) + head group): every head's arithmetic is
// independent of the others' (same operations in the same order per head), so the split is bit-identical to kH == kG; it only spreads
// the heads' FMAs over more workgroups. Decode (T = 1, one tile) otherwise runs on heads_kv workgroups, i.e. two compute units.
template <int kG, int kH>
__global__ __launch_bounds__(kTile) void AttnPartialKernel(Q4QsaAttnArgs a) {
  static_assert(kG % kH == 0, "heads per workgroup must divide the group");
  __shared__ __attribute__((aligned(16))) float q_lds[kHD * kH];
  __shared__ __attribute__((aligned(16))) float s_lds[kTile * kH];
  __shared__ unsigned long long off_lds[kTile];
  __shared__ float red[kWaves * kH];
  __shared__ float m_tile[kH];

  const int sp = blockIdx.x, t = blockIdx.z;
  const int g = blockIdx.y / (kG / kH);          // kv head
  const int ho = (blockIdx.y % (kG / kH)) * kH;  // first query head of the group within the kv head's twelve
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const int p = a.positions[t];
  const bool sparse = (p + 1) / a.ratio > a.topk;
  const int n_tok = sparse ? a.sel_count[t] : p + 1;
  const int ntiles = (n_tok + kTile - 1) / kTile;
  const int tile0 = sp * a.tiles_per_split;
  if (tile0 >= ntiles) return;  // empty split: the combine kernel never reads it
  const int tile1 = min(ntiles, tile0 + a.tiles_per_split);

  {
    const uint16_t* qsrc = a.q + (static_cast<int64_t>(t) * a.heads_q + g * kG + ho) * kHD;
    for (int idx = tid; idx < kH * kHD; idx += kTile) {
      q_lds[(idx % kHD) * kH + idx / kHD] = Bf16ToFloat(qsrc[idx]);
    }
  }
  __syncthreads();
  const float k_scale = a.k_descale[g] * kScale;
  const int32_t* list = a.sel_tokens + static_cast<int64_t>(t) * a.sel_stride;
  const uint8_t* head_base = a.kv_cache + static_cast<int64_t>(g) * a.kv_head_stride;

  float acc[kH], lp[kH], m_run[kH];
#pragma unroll
  for (int h = 0; h < kH; ++h) {
    acc[h] = 0.0f;
    lp[h] = 0.0f;
    m_run[h] = -INFINITY;
  }

  for (int tile = tile0; tile < tile1; ++tile) {
    const int i = tile * kTile + tid;
    const bool valid = i < n_tok;
    float s[kH];
#pragma unroll
    for (int h = 0; h < kH; ++h) s[h] = 0.0f;
    unsigned long long off = 0;
    if (valid) {
      const int tok = sparse ? list[i] : i;
      off = static_cast<unsigned long long>(a.block_table[tok / kBlockSize]) * a.kv_block_stride +
            static_cast<unsigned long long>(tok % kBlockSize) * (2 * kHD);
      const uint4* krow = reinterpret_cast<const uint4*>(head_base + off);
#pragma unroll 1
      for (int c = 0; c < kHD / 16; ++c) {
        const uint4 raw = krow[c];
        const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(w[j], false);
          const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(w[j], true);
          const float x[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if constexpr (kH == 12) {
              const float4* qp = reinterpret_cast<const float4*>(&q_lds[(c * 16 + j * 4 + e) * 12]);
              const float4 q0 = qp[0], q1 = qp[1], q2 = qp[2];
              s[0] += x[e] * q0.x;  s[1] += x[e] * q0.y;  s[2] += x[e] * q0.z;   s[3] += x[e] * q0.w;
              s[4] += x[e] * q1.x;  s[5] += x[e] * q1.y;  s[6] += x[e] * q1.z;   s[7] += x[e] * q1.w;
              s[8] += x[e] * q2.x;  s[9] += x[e] * q2.y;  s[10] += x[e] * q2.z;  s[11] += x[e] * q2.w;
            } else if constexpr (kH == 8) {
              const float4* qp = reinterpret_cast<const float4*>(&q_lds[(c * 16 + j * 4 + e) * 8]);
              const float4 q0 = qp[0], q1 = qp[1];
              s[0] += x[e] * q0.x;  s[1] += x[e] * q0.y;  s[2] += x[e] * q0.z;  s[3] += x[e] * q0.w;
              s[4] += x[e] * q1.x;  s[5] += x[e] * q1.y;  s[6] += x[e] * q1.z;  s[7] += x[e] * q1.w;
            } else {
              const float* qp = &q_lds[(c * 16 + j * 4 + e) * kH];
#pragma unroll
              for (int h = 0; h < kH; ++h) s[h] += x[e] * qp[h];
            }
          }
        }
      }
    }
#pragma unroll
    for (int h = 0; h < kH; ++h) s[h] = valid ? s[h] * k_scale : -INFINITY;
    off_lds[tid] = off;

    // tile max per head
#pragma unroll
    for (int h = 0; h < kH; ++h) {
      const float v = qsa::WaveMax(s[h]);
      if (lane == 0) red[wave * kH + h] = v;
    }
    __syncthreads();
    if (tid < kH) {
      float m = -INFINITY;
#pragma unroll
      for (int w = 0; w < kWaves; ++w) m = fmaxf(m, red[w * kH + tid]);
      m_tile[tid] = m;
    }
    __syncthreads();

    float alpha[kH], pr[kH];
#pragma unroll
    for (int h = 0; h < kH; ++h) {
      const float m_new = fmaxf(m_run[h], m_tile[h]);
      alpha[h] = expf(m_run[h] - m_new);  // 0 on the first tile (m_run = -inf)
      m_run[h] = m_new;
      pr[h] = valid ? expf(s[h] - m_new) : 0.0f;
      lp[h] = lp[h] * alpha[h] + pr[h];
      acc[h] *= alpha[h];
    }
#pragma unroll
    for (int h = 0; h < kH; ++h) s_lds[tid * kH + h] = pr[h];
    __syncthreads();

    const int nt = min(kTile, n_tok - tile * kTile);
    const uint8_t* vcol = head_base + kHD + tid;
#pragma unroll 4
    for (int j = 0; j < nt; ++j) {
      const unsigned vb = vcol[off_lds[j]];
      const float vf = __builtin_amdgcn_cvt_f32_fp8(vb, 0);
      if constexpr (kH == 12) {
        const float4* pp = reinterpret_cast<const float4*>(&s_lds[j * 12]);
        const float4 p0 = pp[0], p1 = pp[1], p2 = pp[2];
        acc[0] += p0.x * vf;  acc[1] += p0.y * vf;  acc[2] += p0.z * vf;   acc[3] += p0.w * vf;
        acc[4] += p1.x * vf;  acc[5] += p1.y * vf;  acc[6] += p1.z * vf;   acc[7] += p1.w * vf;
        acc[8] += p2.x * vf;  acc[9] += p2.y * vf;  acc[10] += p2.z * vf;  acc[11] += p2.w * vf;
      } else if constexpr (kH == 8) {
        const float4* pp = reinterpret_cast<const float4*>(&s_lds[j * 8]);
        const float4 p0 = pp[0], p1 = pp[1];
        acc[0] += p0.x * vf;  acc[1] += p0.y * vf;  acc[2] += p0.z * vf;  acc[3] += p0.w * vf;
        acc[4] += p1.x * vf;  acc[5] += p1.y * vf;  acc[6] += p1.z * vf;  acc[7] += p1.w * vf;
      } else {
        const float* pp = &s_lds[j * kH];
#pragma unroll
        for (int h = 0; h < kH; ++h) acc[h] += pp[h] * vf;
      }
    }
    __syncthreads();  // s_lds / off_lds / red are rewritten by the next tile
  }

  // sum of the per-thread partial sums
#pragma unroll
  for (int h = 0; h < kH; ++h) {
    const float v = qsa::WaveSum(lp[h]);
    if (lane == 0) red[wave * kH + h] = v;
  }
  __syncthreads();
  const int64_t slot = (static_cast<int64_t>(t) * a.heads_kv + g) * a.nsplit + sp;
  if (tid < kH) {
    float l = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) l += red[w * kH + tid];
    a.part_ml[(slot * kG + ho + tid) * 2 + 0] = m_run[tid];
    a.part_ml[(slot * kG + ho + tid) * 2 + 1] = l;
  }
#pragma unroll
  for (int h = 0; h < kH; ++h) a.part_acc[(slot * kG + ho + h) * kHD + tid] = acc[h];
}

template <int kG>
__global__ __launch_bounds__(kHD) void AttnCombineKernel(Q4QsaAttnArgs a) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int d = threadIdx.x;
  const int g = h / kG, hh = h % kG;
  const int p = a.positions[t];
  const bool sparse = (p + 1) / a.ratio > a.topk;
  const int n_tok = sparse ? a.sel_count[t] : p + 1;
  const int ntiles = (n_tok + kTile - 1) / kTile;
  const int ns = (ntiles + a.tiles_per_split - 1) / a.tiles_per_split;
  const int64_t base = (static_cast<int64_t>(t) * a.heads_kv + g) * a.nsplit;

  float m = -INFINITY;
  for (int s = 0; s < ns; ++s) m = fmaxf(m, a.part_ml[((base + s) * kG + hh) * 2]);
  float l = 0.0f, o = 0.0f;
  for (int s = 0; s < ns; ++s) {
    const float w = expf(a.part_ml[((base + s) * kG + hh) * 2] - m);
    l += w * a.part_ml[((base + s) * kG + hh) * 2 + 1];
    o += w * a.part_acc[((base + s) * kG + hh) * kHD + d];
  }
  // a padded row (p < 0 -> no tokens) has l == 0 and no partials: its output is 0, not 0 / 0
  const float attn = l > 0.0f ? qsa::Rb((o / l) * a.v_descale[g]) : 0.0f;
  const float gate = Bf16ToFloat(a.qg[(static_cast<int64_t>(t) * a.heads_q + h) * 2 * kHD + kHD + d]);
  const float sg = qsa::Rb(1.0f / (1.0f + expf(-gate)));
  a.out[(static_cast<int64_t>(t) * a.heads_q + h) * kHD + d] = FloatToBf16(attn * sg);
}

template <int kG>
hipError_t LaunchQsaAttn(const Q4QsaAttnArgs* a, int hs, hipStream_t stream) {
  if (kG % hs != 0) return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(a->nsplit), static_cast<unsigned>(a->heads_kv * hs), static_cast<unsigned>(a->T));
  const int kh = kG / hs;
  if constexpr (kG == 12) {
    switch (kh) {
      case 12: hipLaunchKernelGGL((AttnPartialKernel<12, 12>), grid, dim3(kTile), 0, stream, *a); break;
      case 6: hipLaunchKernelGGL((AttnPartialKernel<12, 6>), grid, dim3(kTile), 0, stream, *a); break;
      case 4: hipLaunchKernelGGL((AttnPartialKernel<12, 4>), grid, dim3(kTile), 0, stream, *a); break;
      case 3: hipLaunchKernelGGL((AttnPartialKernel<12, 3>), grid, dim3(kTile), 0, stream, *a); break;
      case 2: hipLaunchKernelGGL((AttnPartialKernel<12, 2>), grid, dim3(kTile), 0, stream, *a); break;
      case 1: hipLaunchKernelGGL((AttnPartialKernel<12, 1>), grid, dim3(kTile), 0, stream, *a); break;
      default: return hipErrorInvalidValue;
    }
  } else {
    switch (kh) {
      case 8: hipLaunchKernelGGL((AttnPartialKernel<8, 8>), grid, dim3(kTile), 0, stream, *a); break;
      case 4: hipLaunchKernelGGL((AttnPartialKernel<8, 4>), grid, dim3(kTile), 0, stream, *a); break;
      case 2: hipLaunchKernelGGL((AttnPartialKernel<8, 2>), grid, dim3(kTile), 0, stream, *a); break;
      case 1: hipLaunchKernelGGL((AttnPartialKernel<8, 1>), grid, dim3(kTile), 0, stream, *a); break;
      default: return hipErrorInvalidValue;
    }
  }
  hipLaunchKernelGGL(AttnCombineKernel<kG>, dim3(static_cast<unsigned>(a->heads_q), static_cast<unsigned>(a->T)),
                     dim3(kHD), 0, stream, *a);
  return hipGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------------
// WMMA prefill kernel (gfx12, wave32). One wave per (query, kv head, split); same math as AttnPartialKernel (fp32 accumulation,
// online softmax over the same token list), writes the same partial buffers, so AttnCombineKernel is shared.
//   S^T[token, head] = K[token, d] * Q^T[d, head]   bf16 x bf16 -> fp32 (fp8 K and bf16 q are both exact in bf16),
//   O^T[d, head]    += V^T[d, token] * P^T[token, head]   f16 x f16 -> fp32 (V fp8 exact in f16, p in [0, 1] rounded to f16).
// Rows = tokens / head-dim slabs, columns = query heads (kG padded to 16 with zero columns), so the C fragment of S^T (lane =
// head, 8 consecutive tokens) is directly the B fragment of the PV product and the softmax statistics are lane-local.
// The contraction index of each WMMA is permuted freely (the same permutation on both operands):
//   QK: lane (token n = lane % 16, kg = lane / 16) loads 16 bytes of the token's K row at d = 32 c + 16 kg (c = 0..7); the
//       two 8-element halves are the k-steps 2c, 2c + 1. Q (bf16) sits in LDS in that layout, private to the wave.
//   PV: lane (d slab n = lane % 16, kg) loads 16 bytes of the V rows of tokens 8 kg + 0..7 at d = 16 n..16 n + 15 and transposes
//       them in registers (v_perm) so fragment j holds, for d = 16 n + j, the 8 tokens' values; the C row of acc[j] is the slab n.
// ---------------------------------------------------------------------------------------------------------------------
typedef short v8s __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef __fp16 v2h __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned u4v __attribute__((ext_vector_type(4)));

constexpr int kWmmaWaves = 4;
constexpr float kLog2e = 1.4426950408889634f;

template <bool kHi>
__device__ __forceinline__ unsigned PackBf16(unsigned w) {
  const v2f f = __builtin_amdgcn_cvt_pk_f32_fp8(w, kHi);
  return __builtin_amdgcn_perm(__float_as_uint(f.y), __float_as_uint(f.x), 0x07060302u);  // {bf16(f.x), bf16(f.y)}: top halves
}

__device__ __forceinline__ v8s KFrag(unsigned w0, unsigned w1) {
  union {
    unsigned u[4];
    v8s v;
  } x;
  x.u[0] = PackBf16<false>(w0);
  x.u[1] = PackBf16<true>(w0);
  x.u[2] = PackBf16<false>(w1);
  x.u[3] = PackBf16<true>(w1);
  return x.v;
}

// Two fp32 -> f16x2 with round-to-nearest-even (the softmax probabilities; RTZ would bias every p low) ...
__device__ __forceinline__ unsigned PkHalfRne(float a, float b) {
  const _Float16 ha = static_cast<_Float16>(a), hb = static_cast<_Float16>(b);
  return static_cast<unsigned>(__builtin_bit_cast(unsigned short, ha)) | (static_cast<unsigned>(__builtin_bit_cast(unsigned short, hb)) << 16);
}

// ... and exact (fp8-derived values) with the one-instruction round-to-zero pack.
__device__ __forceinline__ unsigned PkHalf(float a, float b) {
  union {
    v2h h;
    unsigned u;
  } x;
  x.h = __builtin_amdgcn_cvt_pkrtz(a, b);
  return x.u;
}
template <int kG>
__global__ __launch_bounds__(kWmmaWaves * 32) void AttnWmmaKernel(Q4QsaAttnArgs a) {
  __shared__ __attribute__((aligned(16))) u4v q_lds[kWmmaWaves * 512];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = blockIdx.z * kWmmaWaves + wave;
  const int sp = blockIdx.x, g = blockIdx.y;
  if (t >= a.T) return;  // no workgroup-level barrier below
  const int p = a.positions[t];
  const bool sparse = (p + 1) / a.ratio > a.topk;
  const int n_tok = sparse ? a.sel_count[t] : p + 1;
  const int ntiles = (n_tok + kTile - 1) / kTile;
  const int tile0 = sp * a.tiles_per_split;
  if (tile0 >= ntiles) return;
  const int tbeg = tile0 * kTile;
  const int tend = min(n_tok, min(ntiles, tile0 + a.tiles_per_split) * kTile);
  const int m = lane & 15, kg = lane >> 4;

  u4v* ql = q_lds + wave * 512;
  {
    const u4v* qsrc = reinterpret_cast<const u4v*>(a.q + (static_cast<int64_t>(t) * a.heads_q + g * kG + (m < kG ? m : 0)) * kHD);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      u4v lo = {0u, 0u, 0u, 0u}, hi = {0u, 0u, 0u, 0u};
      if (m < kG) {
        lo = qsrc[(32 * c + 16 * kg) / 8];
        hi = qsrc[(32 * c + 16 * kg) / 8 + 1];
      }
      ql[((2 * c) * 2 + kg) * 16 + m] = lo;
      ql[((2 * c + 1) * 2 + kg) * 16 + m] = hi;
    }
  }

  const float k_scale = a.k_descale[g] * kScale;
  const int32_t* list = a.sel_tokens + static_cast<int64_t>(t) * a.sel_stride;
  const uint8_t* head_base = a.kv_cache + static_cast<int64_t>(g) * a.kv_head_stride;
  const uint32_t blk_stride = static_cast<uint32_t>(a.kv_block_stride);

  v8f acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) acc[j] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_run = -INFINITY, lsum = 0.0f;

  for (int i0 = tbeg; i0 < tend; i0 += 16) {
    const int ti = i0 + m;
    int tok = 0;
    if (ti < tend) tok = sparse ? list[ti] : ti;
    const uint32_t off = static_cast<uint32_t>(a.block_table[tok >> 4]) * blk_stride + static_cast<uint32_t>(tok & 15) * (2 * kHD);

    u4v kr[8], vr[8];
    {
      const uint8_t* krow = head_base + off + 16 * kg;
#pragma unroll
      for (int c = 0; c < 8; ++c) kr[c] = *reinterpret_cast<const u4v*>(krow + 32 * c);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t o = __shfl(off, 8 * kg + e, 32);
      vr[e] = *reinterpret_cast<const u4v*>(head_base + o + kHD + 16 * m);
    }

    v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const v8s kf = KFrag(kr[c][2 * h], kr[c][2 * h + 1]);
        union {
          u4v u;
          v8s v;
        } qf;
        qf.u = ql[((2 * c + h) * 2 + kg) * 16 + m];
        s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf, qf.v, s);
      }
    }

    float sc[8], mt = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      sc[e] = (i0 + 8 * kg + e < tend) ? s[e] * k_scale : -INFINITY;
      mt = fmaxf(mt, sc[e]);
    }
    mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
    const float m_new = fmaxf(m_run, mt);
    const float alpha = __builtin_amdgcn_exp2f((m_run - m_new) * kLog2e);
    m_run = m_new;
    float pr[8], ps = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      pr[e] = __builtin_amdgcn_exp2f((sc[e] - m_new) * kLog2e);
      ps += pr[e];
    }
    lsum = lsum * alpha + ps;
    if (__ballot(alpha != 1.0f) != 0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) acc[j] *= alpha;
    }
    union {
      unsigned u[4];
      v8h v;
    } pf, pl;  // p = p_hi + p_lo, both f16 (~22 bits): two PV products into the same fp32 accumulator
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const _Float16 h0 = static_cast<_Float16>(pr[2 * i]), h1 = static_cast<_Float16>(pr[2 * i + 1]);
      pf.u[i] = static_cast<unsigned>(__builtin_bit_cast(unsigned short, h0)) | (static_cast<unsigned>(__builtin_bit_cast(unsigned short, h1)) << 16);
      pl.u[i] = PkHalfRne(pr[2 * i] - static_cast<float>(h0), pr[2 * i + 1] - static_cast<float>(h1));
    }

#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const int j = 2 * jp, k = j >> 2, b = j & 3;
      const unsigned sel = static_cast<unsigned>(b) | (static_cast<unsigned>(4 + b) << 8) | (static_cast<unsigned>(b + 1) << 16) |
                           (static_cast<unsigned>(5 + b) << 24);
      union {
        unsigned u[4];
        v8h v;
      } f0, f1;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const unsigned x = __builtin_amdgcn_perm(vr[2 * w + 1][k], vr[2 * w][k], sel);  // {A.b, B.b, A.b+1, B.b+1}
        const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(x, false);
        const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(x, true);
        f0.u[w] = PkHalf(lo.x, lo.y);
        f1.u[w] = PkHalf(hi.x, hi.y);
      }
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f0.v, pf.v, acc[j]);
      acc[j + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f1.v, pf.v, acc[j + 1]);
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f0.v, pl.v, acc[j]);
      acc[j + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f1.v, pl.v, acc[j + 1]);
    }
  }

  const float l = lsum + __shfl_xor(lsum, 16, 32);
  const int64_t slot = (static_cast<int64_t>(t) * a.heads_kv + g) * a.nsplit + sp;
  if (m < kG) {
    if (kg == 0) {
      a.part_ml[(slot * kG + m) * 2 + 0] = m_run;
      a.part_ml[(slot * kG + m) * 2 + 1] = l;
    }
    float* dst = a.part_acc + (slot * kG + m) * kHD + 128 * kg;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 v = make_float4(acc[4 * q][e], acc[4 * q + 1][e], acc[4 * q + 2][e], acc[4 * q + 3][e]);
        *reinterpret_cast<float4*>(dst + 16 * e + 4 * q) = v;
      }
    }
  }
}

// AttnWmmaKernel with the 16 PV accumulators split over two workgroups (blockIdx.y = 2 g + half): both compute S (same
// values, same softmax statistics); half h owns the accumulators j = 8 h .. 8 h + 7 (d % 16 in 8 h .. 8 h + 7) and loads only
// those 8 bytes of each V row. Every accumulator sees AttnWmmaKernel's operations in its order: bit-identical. 8 instead of
// 16 v8f accumulators: no scratch spills (the full kernel's ~220 VGPRs spill).
template <int kG>
__global__ __launch_bounds__(kWmmaWaves * 32) void AttnWmmaHalfKernel(Q4QsaAttnArgs a) {
  __shared__ __attribute__((aligned(16))) u4v q_lds[kWmmaWaves * 512];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = blockIdx.z * kWmmaWaves + wave;
  const int sp = blockIdx.x, g = blockIdx.y >> 1, half = blockIdx.y & 1;
  if (t >= a.T) return;  // no workgroup-level barrier below
  const int p = a.positions[t];
  const bool sparse = (p + 1) / a.ratio > a.topk;
  const int n_tok = sparse ? a.sel_count[t] : p + 1;
  const int ntiles = (n_tok + kTile - 1) / kTile;
  const int tile0 = sp * a.tiles_per_split;
  if (tile0 >= ntiles) return;
  const int tbeg = tile0 * kTile;
  const int tend = min(n_tok, min(ntiles, tile0 + a.tiles_per_split) * kTile);
  const int m = lane & 15, kg = lane >> 4;

  u4v* ql = q_lds + wave * 512;
  {
    const u4v* qsrc = reinterpret_cast<const u4v*>(a.q + (static_cast<int64_t>(t) * a.heads_q + g * kG + (m < kG ? m : 0)) * kHD);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      u4v lo = {0u, 0u, 0u, 0u}, hi = {0u, 0u, 0u, 0u};
      if (m < kG) {
        lo = qsrc[(32 * c + 16 * kg) / 8];
        hi = qsrc[(32 * c + 16 * kg) / 8 + 1];
      }
      ql[((2 * c) * 2 + kg) * 16 + m] = lo;
      ql[((2 * c + 1) * 2 + kg) * 16 + m] = hi;
    }
  }

  const float k_scale = a.k_descale[g] * kScale;
  const int32_t* list = a.sel_tokens + static_cast<int64_t>(t) * a.sel_stride;
  const uint8_t* head_base = a.kv_cache + static_cast<int64_t>(g) * a.kv_head_stride;
  const uint32_t blk_stride = static_cast<uint32_t>(a.kv_block_stride);

  v8f acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_run = -INFINITY, lsum = 0.0f;

  for (int i0 = tbeg; i0 < tend; i0 += 16) {
    const int ti = i0 + m;
    int tok = 0;
    if (ti < tend) tok = sparse ? list[ti] : ti;
    const uint32_t off = static_cast<uint32_t>(a.block_table[tok >> 4]) * blk_stride + static_cast<uint32_t>(tok & 15) * (2 * kHD);
    v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
      const uint8_t* krow = head_base + off + 16 * kg;
#pragma unroll 2
      for (int c = 0; c < 8; ++c) {
        const u4v kr = *reinterpret_cast<const u4v*>(krow + 32 * c);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          union {
            u4v u;
            v8s v;
          } qf;
          qf.u = ql[((2 * c + h) * 2 + kg) * 16 + m];
          s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(KFrag(kr[2 * h], kr[2 * h + 1]), qf.v, s);
        }
      }
    }
    uint2 vh[8];  // bytes 16 m + 8 half .. + 7 of the V rows of tokens i0 + 8 kg + e
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t o = __shfl(off, 8 * kg + e, 32);
      vh[e] = *reinterpret_cast<const uint2*>(head_base + o + kHD + 16 * m + 8 * half);
    }

    float sc[8], mt = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      sc[e] = (i0 + 8 * kg + e < tend) ? s[e] * k_scale : -INFINITY;
      mt = fmaxf(mt, sc[e]);
    }
    mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
    const float m_new = fmaxf(m_run, mt);
    const float alpha = __builtin_amdgcn_exp2f((m_run - m_new) * kLog2e);
    m_run = m_new;
    float pr[8], ps = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      pr[e] = __builtin_amdgcn_exp2f((sc[e] - m_new) * kLog2e);
      ps += pr[e];
    }
    lsum = lsum * alpha + ps;
    if (__ballot(alpha != 1.0f) != 0) {
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] *= alpha;
    }
    union {
      unsigned u[4];
      v8h v;
    } pf, pl;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const _Float16 h0 = static_cast<_Float16>(pr[2 * i]), h1 = static_cast<_Float16>(pr[2 * i + 1]);
      pf.u[i] = static_cast<unsigned>(__builtin_bit_cast(unsigned short, h0)) | (static_cast<unsigned>(__builtin_bit_cast(unsigned short, h1)) << 16);
      pl.u[i] = PkHalfRne(pr[2 * i] - static_cast<float>(h0), pr[2 * i + 1] - static_cast<float>(h1));
    }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {  // local j = 2 jp is AttnWmmaKernel's j + 8 half
      const int j = 2 * jp, k = j >> 2, b = j & 3;
      const unsigned sel = static_cast<unsigned>(b) | (static_cast<unsigned>(4 + b) << 8) | (static_cast<unsigned>(b + 1) << 16) |
                           (static_cast<unsigned>(5 + b) << 24);
      union {
        unsigned u[4];
        v8h v;
      } f0, f1;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const unsigned x0 = k == 0 ? vh[2 * w].x : vh[2 * w].y, x1 = k == 0 ? vh[2 * w + 1].x : vh[2 * w + 1].y;
        const unsigned x = __builtin_amdgcn_perm(x1, x0, sel);
        const v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(x, false);
        const v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(x, true);
        f0.u[w] = PkHalf(lo.x, lo.y);
        f1.u[w] = PkHalf(hi.x, hi.y);
      }
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f0.v, pf.v, acc[j]);
      acc[j + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f1.v, pf.v, acc[j + 1]);
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f0.v, pl.v, acc[j]);
      acc[j + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f1.v, pl.v, acc[j + 1]);
    }
  }

  const float l = lsum + __shfl_xor(lsum, 16, 32);
  const int64_t slot = (static_cast<int64_t>(t) * a.heads_kv + g) * a.nsplit + sp;
  if (m < kG) {
    if (kg == 0 && half == 0) {
      a.part_ml[(slot * kG + m) * 2 + 0] = m_run;
      a.part_ml[(slot * kG + m) * 2 + 1] = l;
    }
    float* dst = a.part_acc + (slot * kG + m) * kHD + 128 * kg + 8 * half;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float4 v = make_float4(acc[4 * q][e], acc[4 * q + 1][e], acc[4 * q + 2][e], acc[4 * q + 3][e]);
        *reinterpret_cast<float4*>(dst + 16 * e + 4 * q) = v;
      }
    }
  }
}

template <int kG>
hipError_t LaunchQsaAttnWmma(const Q4QsaAttnArgs* a, hipStream_t stream) {
  const unsigned halves = a->wmma == 2 ? 2u : 1u;
  const dim3 grid(static_cast<unsigned>(a->nsplit), halves * static_cast<unsigned>(a->heads_kv),
                  static_cast<unsigned>((a->T + kWmmaWaves - 1) / kWmmaWaves));
  if (halves == 2) {
    hipLaunchKernelGGL(AttnWmmaHalfKernel<kG>, grid, dim3(kWmmaWaves * 32), 0, stream, *a);
  } else {
    hipLaunchKernelGGL(AttnWmmaKernel<kG>, grid, dim3(kWmmaWaves * 32), 0, stream, *a);
  }
  hipLaunchKernelGGL(AttnCombineKernel<kG>, dim3(static_cast<unsigned>(a->heads_q), static_cast<unsigned>(a->T)), dim3(kHD), 0,
                     stream, *a);
  return hipGetLastError();
}

}  // namespace

extern "C" hipError_t r4dx_q4_qsa_attn(const Q4QsaAttnArgs* a, hipStream_t stream) {
  if (a->T <= 0) return hipSuccess;
  if (a->heads_kv <= 0 || a->heads_q <= 0 || a->heads_q % a->heads_kv != 0 || a->tiles_per_split <= 0 || a->nsplit <= 0) {
    return hipErrorInvalidValue;
  }
  const int gqa = a->heads_q / a->heads_kv;
  const int hs = a->head_split <= 0 ? 1 : a->head_split;  // workgroups per kv head
  if (a->wmma) {
    if (gqa == 12) return LaunchQsaAttnWmma<12>(a, stream);
    if (gqa == 8) return LaunchQsaAttnWmma<8>(a, stream);
    return hipErrorInvalidValue;
  }
  if (gqa == 12) return LaunchQsaAttn<12>(a, hs, stream);
  if (gqa == 8) return LaunchQsaAttn<8>(a, hs, stream);
  return hipErrorInvalidValue;
}
