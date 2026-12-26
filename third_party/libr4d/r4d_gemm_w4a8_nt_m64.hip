// r4d_gemm_w4a8_nt_m64.hip - 4-bit-weight x dynamic int8-activation GEMMs for gfx1201:
//   - r4d_w4a8_quant_act_bf16: bf16 X [M, K] -> coalesced fragment A8_frag [mtile][kt][lane][8]
//     (M_pad * K bytes, M_pad = ((M + 15) / 16) * 16) + split-plane SA [2, K / G, M_pad]:
//       plane 0 (sa_eff): SA[0 .. groups * M_pad - 1]
//       plane 1 (asum):   SA[groups * M_pad .. 2 * groups * M_pad - 1]
//   - r4d_gemm_w4a8_nt_m64[_g]: skinny/medium M kernel (M=1..1024, NPW in {1, 2, 4}).
//   - r4d_gemm_w4a8_nt_m256_g: software-pipelined wide-M kernel (RG in {1, 2, 4}, SKW in {1, 2, 4},
//     MT=4, NPW=2, 1-row-tile-at-a-time pipeline matching r4d_trellis_i8.h for low VGPR / 0 spills;
//     zero global workspace; zero LDS when SKW == 1).
//
// Operates directly on the EXISTING w4a16 packed weight format (Wq + Wsz, R4D_GEMM_W4_TWOS = 1,
// G in {32, 64}, R4D_GEMM_W4_KPB = 64), requiring zero container or converter changes.
#include "r4d.h"
#include "r4d_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#define R4D_GEMM_W4A8_MAX_M 64
#define R4D_GEMM_W4A8_LAUNCH_MAX_M 1024
#ifndef R4D_GEMM_W4_GROUP
#define R4D_GEMM_W4_GROUP 64
#endif
#define R4D_GEMM_W4A8_KPB 64
#define WAVE32 32

typedef int r4d_v2i __attribute__((ext_vector_type(2)));
typedef int r4d_v8i __attribute__((ext_vector_type(8)));
typedef float r4d_v4f __attribute__((ext_vector_type(4)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));

// Global address-space pointers so loads remain global_load rather than flat_load.
typedef __attribute__((address_space(1))) const uint4v* r4d_w4a8_gw4;
typedef __attribute__((address_space(1))) const unsigned* r4d_w4a8_gu1;
typedef __attribute__((address_space(1))) const r4d_v2i* r4d_w4a8_ga2;
typedef __attribute__((address_space(1))) const r4d_v4f* r4d_w4a8_gf4;

__device__ __forceinline__ r4d_v2i fragA8(r4d_w4a8_ga2 p, int u) {
  return p[u * WAVE32];
}

__device__ __forceinline__ r4d_v2i unpackW4ToI8(unsigned w) {
  r4d_v2i b;
  b[0] = (int)((w << 4) & 0xF0F0F0F0u);  // elements 0..3: nibbles 0, 2, 4, 6 -> 16 * q_s
  b[1] = (int)(w & 0xF0F0F0F0u);         // elements 4..7: nibbles 1, 3, 5, 7 -> 16 * q_s
  return b;
}

__device__ __forceinline__ r4d_v8i mmai8(r4d_v2i a, r4d_v2i b, r4d_v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// ---- Dynamic INT8 activation quantizer (bf16 [M, K] -> A8_frag + split-plane SA [2, K/G, M_pad]) ----
template <int G>
__global__ __launch_bounds__(256) void r4d_w4a8_quant_act_bf16_kernel(
    const unsigned short* __restrict__ X, signed char* __restrict__ A8,
    float* __restrict__ SA, int M, int K, int M_pad) {
  static_assert(G == 32 || G == 64 || G == 128, "G must be 32, 64, or 128");
  const int k_4 = threadIdx.x & 15;
  const int kb = blockIdx.x * 16 + (threadIdx.x >> 4);
  const int kpb = K / R4D_GEMM_W4A8_KPB;
  if (kb >= kpb) return;

  const int m = blockIdx.y;
  const int KT = K >> 4;
  const int groups_total = K / G;
  float* SA_eff = SA;
  float* SA_sum = SA + (size_t)groups_total * M_pad;

  const uint2 raw = *(const uint2*)(X + (size_t)m * K + kb * R4D_GEMM_W4A8_KPB + k_4 * 4);
  const float v0 = bf2f((unsigned short)(raw.x & 0xFFFFu));
  const float v1 = bf2f((unsigned short)(raw.x >> 16));
  const float v2 = bf2f((unsigned short)(raw.y & 0xFFFFu));
  const float v3 = bf2f((unsigned short)(raw.y >> 16));

  float maxabs = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  float sum = (v0 + v1) + (v2 + v3);

  if constexpr (G == 128) {
    // 32 lanes = 128 K (2 adjacent 64-K blocks); xor 16..1 reduces across the whole wave32.
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      maxabs = fmaxf(maxabs, __shfl_xor(maxabs, off));
      sum += __shfl_xor(sum, off);
    }
    if ((threadIdx.x & 31) == 0) {
      const int g = kb >> 1;
      SA_eff[(size_t)g * M_pad + m] = (maxabs / 127.0f) * 0.0625f;
      SA_sum[(size_t)g * M_pad + m] = sum;
    }
  } else if constexpr (G == 64) {
    // 16 lanes = 64 K; xor 8,4,2,1 stays strictly inside each 16-lane half-wave.
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      maxabs = fmaxf(maxabs, __shfl_xor(maxabs, off));
      sum += __shfl_xor(sum, off);
    }
    if (k_4 == 0) {
      SA_eff[(size_t)kb * M_pad + m] = (maxabs / 127.0f) * 0.0625f;
      SA_sum[(size_t)kb * M_pad + m] = sum;
    }
  } else {
    // G == 32: 8 lanes = 32 K; xor 4,2,1 stays strictly inside each 8-lane quarter-wave.
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      maxabs = fmaxf(maxabs, __shfl_xor(maxabs, off));
      sum += __shfl_xor(sum, off);
    }
    if ((k_4 & 7) == 0) {
      const int g = kb * 2 + (k_4 >> 3);
      SA_eff[(size_t)g * M_pad + m] = (maxabs / 127.0f) * 0.0625f;
      SA_sum[(size_t)g * M_pad + m] = sum;
    }
  }

  const float inv_s = maxabs > 0.0f ? (127.0f / maxabs) : 0.0f;
  int q0 = (int)rintf(v0 * inv_s);
  int q1 = (int)rintf(v1 * inv_s);
  int q2 = (int)rintf(v2 * inv_s);
  int q3 = (int)rintf(v3 * inv_s);
  if (q0 > 127) q0 = 127;
  if (q0 < -127) q0 = -127;
  if (q1 > 127) q1 = 127;
  if (q1 < -127) q1 = -127;
  if (q2 > 127) q2 = 127;
  if (q2 < -127) q2 = -127;
  if (q3 > 127) q3 = 127;
  if (q3 < -127) q3 = -127;

  const unsigned p =
      ((unsigned)(unsigned char)(signed char)q0) |
      (((unsigned)(unsigned char)(signed char)q1) << 8) |
      (((unsigned)(unsigned char)(signed char)q2) << 16) |
      (((unsigned)(unsigned char)(signed char)q3) << 24);

  const int s = k_4 >> 2;
  const int m4 = k_4 & 3;
  const int h = m4 & 1;
  const int e0 = 4 * (m4 >> 1);
  const int kt = kb * 4 + s;
  const int lane_l = (m & 15) + 16 * h;
  *(unsigned*)(A8 + (((size_t)(m >> 4) * KT + kt) * WAVE32 + lane_l) * 8 + e0) = p;
}

// ---- W4A8 skinny/medium-M GEMM kernel (simultaneous g_acc[NPW][MT], coalesced v4f SA) ----
template <int G, int MT, int NPW, bool NT>
__global__ __launch_bounds__(1024) void r4d_gemm_w4a8_nt_m64_kernel(
    const signed char* __restrict__ A8, const float* __restrict__ SA,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
  static_assert(G == 32 || G % R4D_GEMM_W4A8_KPB == 0,
                "a group is half a packed block or a whole number of them");
  extern __shared__ float red[];  // WV * NPW * SK * 256 floats
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int n0 = nt0 * 16;
  const int mt0 = blockIdx.y * MT;
  const int mtiles = (M + 15) / 16;
  const int M_pad = mtiles * 16;
  const int mpad4 = mtiles * 4;  // M_pad in r4d_v4f elements
  const int KT = K >> 4;
  const int Ks = K / SK;
  const int groups = Ks / G;
  const int groups_total = K / G;
  const int kbase = ksplit * Ks;
  const int kt0 = kbase >> 4;
  const int gbase = kbase / G;

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  if (n0 < N) {
    r4d_w4a8_ga2 pa[MT];
    int sa_off4[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const int mt = (mt0 + i) < mtiles ? (mt0 + i) : (mtiles - 1);
      pa[i] = (r4d_w4a8_ga2)A8 + ((size_t)mt * KT + kt0) * WAVE32 + lane;
      sa_off4[i] = mt * 4 + 2 * (lane >> 4);
    }

    r4d_w4a8_gf4 psa_eff = (r4d_w4a8_gf4)(SA + (size_t)gbase * M_pad);
    r4d_w4a8_gf4 psa_sum = (r4d_w4a8_gf4)(SA + (size_t)(groups_total + gbase) * M_pad);

    const int kpb = K / R4D_GEMM_W4A8_KPB;
    const int nsz = groups_total;
    r4d_w4a8_gw4 pw[NPW];
    r4d_w4a8_gu1 ps[NPW];
    const int ntlast = N / 16 - 1;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
      pw[j] = (r4d_w4a8_gw4)(const uint4v*)(Wq) +
              (size_t)(t * kpb + kbase / R4D_GEMM_W4A8_KPB) * WAVE32 + lane;
      ps[j] = (r4d_w4a8_gu1)(const unsigned*)(Wsz) +
              (size_t)(t * nsz + gbase) * 16 + (lane & 15);
    }

    const r4d_v8i zero_i = (r4d_v8i)(0);

    if constexpr (G >= R4D_GEMM_W4A8_KPB) {
      constexpr int bpg = G / R4D_GEMM_W4A8_KPB;
      for (int g = 0; g < groups; g++) {
        float sc_w[NPW];
        float sc_z[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const unsigned sz = ps[j][(size_t)g * 16];
          sc_w[j] = __half2float(__ushort_as_half((unsigned short)(sz & 0xFFFFu)));
          const float z8 = 1032.0f + __half2float(__ushort_as_half((unsigned short)(sz >> 16)));
          sc_z[j] = sc_w[j] * z8;
        }

        r4d_v8i g_acc[NPW][MT];
#pragma unroll
        for (int b = 0; b < bpg; b++) {
          uint4v wv[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const size_t o = (size_t)(g * bpg + b) * WAVE32;
            wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
          }
#pragma unroll
          for (int s = 0; s < 4; s++) {
            const int u = b * 4 + s;
            r4d_v2i afrag[MT];
#pragma unroll
            for (int i = 0; i < MT; i++) afrag[i] = fragA8(pa[i], u);
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              const r4d_v2i bfrag = unpackW4ToI8(wv[j][s]);
#pragma unroll
              for (int i = 0; i < MT; i++)
                g_acc[j][i] = u == 0 ? mmai8(afrag[i], bfrag, zero_i)
                                     : mmai8(afrag[i], bfrag, g_acc[j][i]);
            }
          }
        }

        r4d_w4a8_gf4 pe_g = psa_eff + (size_t)g * mpad4;
        r4d_w4a8_gf4 ps_g = psa_sum + (size_t)g * mpad4;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const int off = sa_off4[i];
          const v8f sa8 = __builtin_shufflevector(pe_g[off], pe_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
          const v8f as8 = __builtin_shufflevector(ps_g[off], ps_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const v8f gv = __builtin_convertvector(g_acc[j][i], v8f);
#pragma unroll
            for (int e = 0; e < 8; e++) {
              acc[j][i][e] = fmaf(gv[e] * sa8[e], sc_w[j], fmaf(as8[e], sc_z[j], acc[j][i][e]));
            }
          }
        }
#pragma unroll
        for (int i = 0; i < MT; i++) pa[i] += (G / 16) * WAVE32;
      }
    } else {
      constexpr int gpb = R4D_GEMM_W4A8_KPB / G;
      constexpr int spg = G / 16;
      const int blocks = groups / gpb;

      for (int b = 0; b < blocks; b++) {
        uint4v wv[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const size_t o = (size_t)b * WAVE32;
          wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
        }
#pragma unroll
        for (int h = 0; h < gpb; h++) {
          const int g = b * gpb + h;
          float sc_w[NPW];
          float sc_z[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const unsigned sz = ps[j][(size_t)g * 16];
            sc_w[j] = __half2float(__ushort_as_half((unsigned short)(sz & 0xFFFFu)));
            const float z8 = 1032.0f + __half2float(__ushort_as_half((unsigned short)(sz >> 16)));
            sc_z[j] = sc_w[j] * z8;
          }

          r4d_v8i g_acc[NPW][MT];
#pragma unroll
          for (int u = 0; u < spg; u++) {
            const int s = h * spg + u;
            r4d_v2i afrag[MT];
#pragma unroll
            for (int i = 0; i < MT; i++) afrag[i] = fragA8(pa[i], u);
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              const r4d_v2i bfrag = unpackW4ToI8(wv[j][s]);
#pragma unroll
              for (int i = 0; i < MT; i++)
                g_acc[j][i] = u == 0 ? mmai8(afrag[i], bfrag, zero_i)
                                     : mmai8(afrag[i], bfrag, g_acc[j][i]);
            }
          }

          r4d_w4a8_gf4 pe_g = psa_eff + (size_t)g * mpad4;
          r4d_w4a8_gf4 ps_g = psa_sum + (size_t)g * mpad4;
#pragma unroll
          for (int i = 0; i < MT; i++) {
            const int off = sa_off4[i];
            const v8f sa8 =
                __builtin_shufflevector(pe_g[off], pe_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
            const v8f as8 =
                __builtin_shufflevector(ps_g[off], ps_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              const v8f gv = __builtin_convertvector(g_acc[j][i], v8f);
#pragma unroll
              for (int e = 0; e < 8; e++) {
                acc[j][i][e] = fmaf(gv[e] * sa8[e], sc_w[j], fmaf(as8[e], sc_z[j], acc[j][i][e]));
              }
            }
          }
#pragma unroll
          for (int i = 0; i < MT; i++) pa[i] += spg * WAVE32;
        }
      }
    }
  }

  // Split-K reduction and bf16 store (identical to r4d_gemm_w4a16_nt_m64).
  const int ncols = WV * NPW;
  const int nthreads = WV * SK * WAVE32;
#pragma unroll
  for (int i = 0; i < MT; i++) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int slot = ((col_local * NPW + j) * SK + ksplit) * 256;
#pragma unroll
      for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[j][i][e];
    }
    __syncthreads();
    for (int idx = tid; idx < ncols * 256; idx += nthreads) {
      const int col = idx >> 8, off = idx & 255;
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
      const int l = off & 31;
      const int n = (blockIdx.x * ncols + col) * 16 + (l & 15);
      const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (off >> 5);
      if (n < N && m < M) C[(size_t)m * N + n] = (__hip_bfloat16)v;
    }
  }
}

// ---- W4A8 wide-M pipelined GEMM kernel (MT=4, NPW=2, 1-row-tile-at-a-time pipeline <= 192 VGPRs) ----
template <int G, int RG, int SKW>
__global__ __launch_bounds__(RG * SKW * WAVE32) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r4d_gemm_w4a8_nt_m256_kernel(
    const signed char* __restrict__ A8, const float* __restrict__ SA,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N) {
  static_assert(G == 32 || G == 64 || G == 128, "m256 supports G=32, G=64, or G=128");
  static_assert(RG == 1 || RG == 2 || RG == 4, "RG must be 1, 2 or 4");
  static_assert(SKW == 1 || SKW == 2 || SKW == 4, "SKW must be 1, 2 or 4");

  const int tid = threadIdx.x;
  const int wave = tid / WAVE32;
  const int lane = tid % WAVE32;
  const int rg = wave / SKW;
  const int ks = wave % SKW;

  const int nt0 = (int)blockIdx.x * 2;
  const int n0 = nt0 * 16;
  const int mt0 = ((int)blockIdx.y * RG + rg) * 4;
  const int mtiles = (M + 15) / 16;
  const int M_pad = mtiles * 16;
  const int mpad4 = mtiles * 4;
  const int KT = K >> 4;
  const int kpb = K / R4D_GEMM_W4A8_KPB;
  const int groups_total = K / G;

  const int Ks = K / SKW;
  const int kbase = ks * Ks;
  const int kt0 = kbase >> 4;
  const int kb0 = kbase / R4D_GEMM_W4A8_KPB;
  const int gbase = kbase / G;
  const int groups = Ks / G;

  v8f acc[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = (v8f)(0.f);

  r4d_w4a8_ga2 a8_base = (r4d_w4a8_ga2)A8;
  r4d_w4a8_gf4 psa_eff = (r4d_w4a8_gf4)(SA + (size_t)gbase * M_pad);
  r4d_w4a8_gf4 psa_sum = (r4d_w4a8_gf4)(SA + (size_t)(groups_total + gbase) * M_pad);
  r4d_w4a8_gw4 pw0 = (r4d_w4a8_gw4)(const uint4v*)(Wq) + (size_t)(nt0 * kpb + kb0) * WAVE32 + lane;
  r4d_w4a8_gw4 pw1 =
      (r4d_w4a8_gw4)(const uint4v*)(Wq) + (size_t)((nt0 + 1) * kpb + kb0) * WAVE32 + lane;
  r4d_w4a8_gu1 ps0 = (r4d_w4a8_gu1)(const unsigned*)(Wsz) +
                     (size_t)(nt0 * groups_total + gbase) * 16 + (lane & 15);
  r4d_w4a8_gu1 ps1 = (r4d_w4a8_gu1)(const unsigned*)(Wsz) +
                     (size_t)((nt0 + 1) * groups_total + gbase) * 16 + (lane & 15);

  const int lane_half2 = 2 * (lane >> 4);
  const r4d_v8i zero_i = (r4d_v8i)(0);

  if constexpr (G == 128) {
    uint4v w_next0 = pw0[0];
    uint4v w_next1 = pw1[0];
    unsigned sz_next0 = ps0[0];
    unsigned sz_next1 = ps1[0];

    for (int g = 0; g < groups; ++g) {
      const unsigned sz_cur0 = sz_next0;
      const unsigned sz_cur1 = sz_next1;
      if (g + 1 < groups) {
        const size_t so = (size_t)(g + 1) * 16;
        sz_next0 = ps0[so];
        sz_next1 = ps1[so];
      }

      const float sc_w0 = __half2float(__ushort_as_half((unsigned short)(sz_cur0 & 0xFFFFu)));
      const float sc_z0 =
          sc_w0 * (1032.0f + __half2float(__ushort_as_half((unsigned short)(sz_cur0 >> 16))));
      const float sc_w1 = __half2float(__ushort_as_half((unsigned short)(sz_cur1 & 0xFFFFu)));
      const float sc_z1 =
          sc_w1 * (1032.0f + __half2float(__ushort_as_half((unsigned short)(sz_cur1 >> 16))));

      r4d_w4a8_gf4 pe_g = psa_eff + (size_t)g * mpad4;
      r4d_w4a8_gf4 ps_g = psa_sum + (size_t)g * mpad4;
      const int kt_g = kt0 + g * 8;

      r4d_v8i pr0[4], pr1[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        pr0[i] = zero_i;
        pr1[i] = zero_i;
      }

      // Single-block prefetch pipeline (h=0 then h=1): keeps only one uint4v pair live.
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4v w_cur0 = w_next0;
        const uint4v w_cur1 = w_next1;
        if (h == 0) {
          const size_t wo = (size_t)(g * 2 + 1) * WAVE32;
          w_next0 = pw0[wo];
          w_next1 = pw1[wo];
        } else if (g + 1 < groups) {
          const size_t wo = (size_t)((g + 1) * 2) * WAVE32;
          w_next0 = pw0[wo];
          w_next1 = pw1[wo];
        }
        r4d_v2i b0[4], b1[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          b0[s] = unpackW4ToI8(w_cur0[s]);
          b1[s] = unpackW4ToI8(w_cur1[s]);
        }
        r4d_v2i af[4];
        auto load_a = [&](int i) {
          const int mt = (mt0 + i) < mtiles ? (mt0 + i) : (mtiles - 1);
          r4d_w4a8_ga2 p = a8_base + ((size_t)mt * KT + kt_g + h * 4) * WAVE32 + lane;
#pragma unroll
          for (int s = 0; s < 4; ++s) af[s] = fragA8(p, s);
        };
        load_a(0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          r4d_v2i afc[4];
#pragma unroll
          for (int s = 0; s < 4; ++s) afc[s] = af[s];
          if (i + 1 < 4) load_a(i + 1);
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            pr0[i] = mmai8(afc[s], b0[s], pr0[i]);
            pr1[i] = mmai8(afc[s], b1[s], pr1[i]);
          }
        }
      }

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int mt = (mt0 + i) < mtiles ? (mt0 + i) : (mtiles - 1);
        const int off = mt * 4 + lane_half2;
        const v8f sa8 = __builtin_shufflevector(pe_g[off], pe_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
        const v8f as8 = __builtin_shufflevector(ps_g[off], ps_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
        const v8f f0 = __builtin_convertvector(pr0[i], v8f);
        const v8f f1 = __builtin_convertvector(pr1[i], v8f);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          acc[0][i][e] = fmaf(f0[e] * sa8[e], sc_w0, fmaf(as8[e], sc_z0, acc[0][i][e]));
          acc[1][i][e] = fmaf(f1[e] * sa8[e], sc_w1, fmaf(as8[e], sc_z1, acc[1][i][e]));
        }
      }
    }
  } else if constexpr (G == 64) {
    uint4v w_next0 = pw0[0];
    uint4v w_next1 = pw1[0];
    unsigned sz_next0 = ps0[0];
    unsigned sz_next1 = ps1[0];

    for (int g = 0; g < groups; ++g) {
      const uint4v w_cur0 = w_next0;
      const uint4v w_cur1 = w_next1;
      const unsigned sz_cur0 = sz_next0;
      const unsigned sz_cur1 = sz_next1;

      if (g + 1 < groups) {
        const size_t wo = (size_t)(g + 1) * WAVE32;
        const size_t so = (size_t)(g + 1) * 16;
        w_next0 = pw0[wo];
        w_next1 = pw1[wo];
        sz_next0 = ps0[so];
        sz_next1 = ps1[so];
      }

      const float sc_w0 = __half2float(__ushort_as_half((unsigned short)(sz_cur0 & 0xFFFFu)));
      const float sc_z0 =
          sc_w0 * (1032.0f + __half2float(__ushort_as_half((unsigned short)(sz_cur0 >> 16))));
      const float sc_w1 = __half2float(__ushort_as_half((unsigned short)(sz_cur1 & 0xFFFFu)));
      const float sc_z1 =
          sc_w1 * (1032.0f + __half2float(__ushort_as_half((unsigned short)(sz_cur1 >> 16))));

      r4d_v2i b0[4], b1[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        b0[s] = unpackW4ToI8(w_cur0[s]);
        b1[s] = unpackW4ToI8(w_cur1[s]);
      }

      r4d_w4a8_gf4 pe_g = psa_eff + (size_t)g * mpad4;
      r4d_w4a8_gf4 ps_g = psa_sum + (size_t)g * mpad4;
      const int kt_g = kt0 + g * 4;

      r4d_v2i af[4];
      auto load_a = [&](int i) {
        const int mt = (mt0 + i) < mtiles ? (mt0 + i) : (mtiles - 1);
        r4d_w4a8_ga2 p = a8_base + ((size_t)mt * KT + kt_g) * WAVE32 + lane;
#pragma unroll
        for (int s = 0; s < 4; ++s) af[s] = fragA8(p, s);
      };

      load_a(0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        r4d_v2i afc[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) afc[s] = af[s];
        if (i + 1 < 4) load_a(i + 1);
        __builtin_amdgcn_sched_barrier(0);

        r4d_v8i p0 = zero_i, p1 = zero_i;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          p0 = mmai8(afc[s], b0[s], p0);
          p1 = mmai8(afc[s], b1[s], p1);
        }
        const int mt = (mt0 + i) < mtiles ? (mt0 + i) : (mtiles - 1);
        const int off = mt * 4 + lane_half2;
        const v8f sa8 = __builtin_shufflevector(pe_g[off], pe_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
        const v8f as8 = __builtin_shufflevector(ps_g[off], ps_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
        const v8f f0 = __builtin_convertvector(p0, v8f);
        const v8f f1 = __builtin_convertvector(p1, v8f);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          acc[0][i][e] = fmaf(f0[e] * sa8[e], sc_w0, fmaf(as8[e], sc_z0, acc[0][i][e]));
          acc[1][i][e] = fmaf(f1[e] * sa8[e], sc_w1, fmaf(as8[e], sc_z1, acc[1][i][e]));
        }
      }
    }
  } else {
    // G == 32: 2 groups per 64-K packed block.
    const int blocks = groups / 2;
    uint4v w_next0 = pw0[0];
    uint4v w_next1 = pw1[0];
    unsigned sz_next00 = ps0[0];
    unsigned sz_next01 = ps0[16];
    unsigned sz_next10 = ps1[0];
    unsigned sz_next11 = ps1[16];

    for (int b = 0; b < blocks; ++b) {
      const uint4v w_cur0 = w_next0;
      const uint4v w_cur1 = w_next1;
      const unsigned sz0_h[2] = {sz_next00, sz_next01};
      const unsigned sz1_h[2] = {sz_next10, sz_next11};

      if (b + 1 < blocks) {
        const size_t wo = (size_t)(b + 1) * WAVE32;
        const size_t so = (size_t)((b + 1) * 2) * 16;
        w_next0 = pw0[wo];
        w_next1 = pw1[wo];
        sz_next00 = ps0[so];
        sz_next01 = ps0[so + 16];
        sz_next10 = ps1[so];
        sz_next11 = ps1[so + 16];
      }

#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int g = b * 2 + h;
        const float sc_w0 = __half2float(__ushort_as_half((unsigned short)(sz0_h[h] & 0xFFFFu)));
        const float sc_z0 =
            sc_w0 * (1032.0f + __half2float(__ushort_as_half((unsigned short)(sz0_h[h] >> 16))));
        const float sc_w1 = __half2float(__ushort_as_half((unsigned short)(sz1_h[h] & 0xFFFFu)));
        const float sc_z1 =
            sc_w1 * (1032.0f + __half2float(__ushort_as_half((unsigned short)(sz1_h[h] >> 16))));

        r4d_v2i b0[2], b1[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          b0[u] = unpackW4ToI8(w_cur0[h * 2 + u]);
          b1[u] = unpackW4ToI8(w_cur1[h * 2 + u]);
        }

        r4d_w4a8_gf4 pe_g = psa_eff + (size_t)g * mpad4;
        r4d_w4a8_gf4 ps_g = psa_sum + (size_t)g * mpad4;
        const int kt_g = kt0 + g * 2;

        r4d_v2i af[2];
        auto load_a = [&](int i) {
          const int mt = (mt0 + i) < mtiles ? (mt0 + i) : (mtiles - 1);
          r4d_w4a8_ga2 p = a8_base + ((size_t)mt * KT + kt_g) * WAVE32 + lane;
#pragma unroll
          for (int u = 0; u < 2; ++u) af[u] = fragA8(p, u);
        };

        load_a(0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          r4d_v2i afc[2];
#pragma unroll
          for (int u = 0; u < 2; ++u) afc[u] = af[u];
          if (i + 1 < 4) load_a(i + 1);
          __builtin_amdgcn_sched_barrier(0);

          r4d_v8i p0 = zero_i, p1 = zero_i;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            p0 = mmai8(afc[u], b0[u], p0);
            p1 = mmai8(afc[u], b1[u], p1);
          }
          const int mt = (mt0 + i) < mtiles ? (mt0 + i) : (mtiles - 1);
          const int off = mt * 4 + lane_half2;
          const v8f sa8 =
              __builtin_shufflevector(pe_g[off], pe_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
          const v8f as8 =
              __builtin_shufflevector(ps_g[off], ps_g[off + 1], 0, 1, 2, 3, 4, 5, 6, 7);
          const v8f f0 = __builtin_convertvector(p0, v8f);
          const v8f f1 = __builtin_convertvector(p1, v8f);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            acc[0][i][e] = fmaf(f0[e] * sa8[e], sc_w0, fmaf(as8[e], sc_z0, acc[0][i][e]));
            acc[1][i][e] = fmaf(f1[e] * sa8[e], sc_w1, fmaf(as8[e], sc_z1, acc[1][i][e]));
          }
        }
      }
    }
  }

  if constexpr (SKW == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int m_base = (mt0 + i) * 16 + 8 * (lane >> 4);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int mm = m_base + e;
        if (mm < M) {
          const int n = n0 + (lane & 15);
          C[(size_t)mm * N + n] = (__hip_bfloat16)acc[0][i][e];
          C[(size_t)mm * N + n + 16] = (__hip_bfloat16)acc[1][i][e];
        }
      }
    }
  } else {
    extern __shared__ float red[];  // RG * 2 * SKW * 256 floats
    const int rg_base = rg * (2 * SKW * 256);
    const int rg_threads = SKW * WAVE32;
    const int rg_tid = ks * WAVE32 + lane;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int slot = rg_base + (j * SKW + ks) * 256;
#pragma unroll
        for (int e = 0; e < 8; ++e) red[slot + e * WAVE32 + lane] = acc[j][i][e];
      }
      __syncthreads();
      for (int idx = rg_tid; idx < 2 * 256; idx += rg_threads) {
        const int j = idx >> 8, off = idx & 255;
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < SKW; ++s) v += red[rg_base + (j * SKW + s) * 256 + off];
        const int l = off & 31;
        const int n = n0 + j * 16 + (l & 15);
        const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (off >> 5);
        if (m < M && n < N) C[(size_t)m * N + n] = (__hip_bfloat16)v;
      }
    }
  }
}

template <int G>
static void r4d_gemm_w4a8_nt_m64_launch(int64_t a8, int64_t sa, int64_t wq, int64_t wsz,
                                        int64_t c, int M, int K, int N, int WV, int SK, int MB,
                                        int NPW, int NT, int64_t stream) {
  constexpr int kdiv = G > R4D_GEMM_W4A8_KPB ? G : R4D_GEMM_W4A8_KPB;
  if (M < 1 || M > R4D_GEMM_W4A8_LAUNCH_MAX_M)
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: M must be 1..1024");
  if (N % 16) throw std::runtime_error("r4d gemm_w4a8_nt_m64: N must be a multiple of 16");
  if (K % (SK * kdiv))
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: K must be divisible by SK*" +
                             std::to_string(kdiv) + " at group " + std::to_string(G));
  if (WV * SK * WAVE32 > 1024)
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: threads/block > 1024");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_w4a8_nt_m64: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4)
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: NPW must be 1, 2 or 4");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("r4d gemm_w4a8_nt_m64: WV*NPW*SK too large");
  auto A8p = (const signed char*)a8;
  auto SAp = (const float*)sa;
  auto Wp = (const unsigned*)wq;
  auto Sp = (const unsigned*)wsz;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH(MT, NP, TT)                                                                     \
  hipLaunchKernelGGL((r4d_gemm_w4a8_nt_m64_kernel<G, MT, NP, TT>), grid, block, smem, st, A8p, \
                     SAp, Wp, Sp, Cp, M, K, N, WV, SK)
#define LAUNCH_MB(NP, TT)                                                                \
  switch (MB) {                                                                          \
    case 1: LAUNCH(1, NP, TT); break;                                                    \
    case 2: LAUNCH(2, NP, TT); break;                                                    \
    case 3: LAUNCH(3, NP, TT); break;                                                    \
    case 4: LAUNCH(4, NP, TT); break;                                                    \
    default: throw std::runtime_error("r4d gemm_w4a8_nt_m64: MB unsupported");           \
  }
  if (NPW == 1) {
    if (NT) { LAUNCH_MB(1, true); } else { LAUNCH_MB(1, false); }
  } else if (NPW == 2) {
    if (NT) { LAUNCH_MB(2, true); } else { LAUNCH_MB(2, false); }
  } else {
    if (NT) { LAUNCH_MB(4, true); } else { LAUNCH_MB(4, false); }
  }
#undef LAUNCH_MB
#undef LAUNCH
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("r4d gemm_w4a8_nt_m64 launch failed: ") +
                             hipGetErrorString(e));
}

template <int G>
static void r4d_gemm_w4a8_nt_m256_launch(int64_t a8, int64_t sa, int64_t wq, int64_t wsz,
                                         int64_t c, int M, int K, int N, int RG, int SKW,
                                         int64_t stream) {
  constexpr int kdiv = G > R4D_GEMM_W4A8_KPB ? G : R4D_GEMM_W4A8_KPB;
  if (M < 1 || M > R4D_GEMM_W4A8_LAUNCH_MAX_M)
    throw std::runtime_error("r4d gemm_w4a8_nt_m256: M must be 1..1024");
  if (N <= 0 || N % 32)
    throw std::runtime_error("r4d gemm_w4a8_nt_m256: N must be a positive multiple of 32");
  if (RG != 1 && RG != 2 && RG != 4)
    throw std::runtime_error("r4d gemm_w4a8_nt_m256: RG must be 1, 2 or 4");
  if (SKW != 1 && SKW != 2 && SKW != 4)
    throw std::runtime_error("r4d gemm_w4a8_nt_m256: SKW must be 1, 2 or 4");
  if (K <= 0 || K % (SKW * kdiv))
    throw std::runtime_error("r4d gemm_w4a8_nt_m256: K must be divisible by SKW*" +
                             std::to_string(kdiv) + " at group " + std::to_string(G));
  const int rows_per_blk = 64 * RG;
  const dim3 grid((unsigned)(N / 32), (unsigned)((M + rows_per_blk - 1) / rows_per_blk));
  const dim3 block((unsigned)(RG * SKW * WAVE32));
  const size_t smem = (SKW == 1) ? 0 : (size_t)RG * 2 * SKW * 256 * sizeof(float);
  auto A8p = (const signed char*)a8;
  auto SAp = (const float*)sa;
  auto Wp = (const unsigned*)wq;
  auto Sp = (const unsigned*)wsz;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH256(RR, SS)                                                                        \
  hipLaunchKernelGGL((r4d_gemm_w4a8_nt_m256_kernel<G, RR, SS>), grid, block, smem, st, A8p, SAp, \
                     Wp, Sp, Cp, M, K, N)
#define DISPATCH_SKW(RR)                                \
  switch (SKW) {                                        \
    case 1: LAUNCH256(RR, 1); break;                    \
    case 2: LAUNCH256(RR, 2); break;                    \
    case 4: LAUNCH256(RR, 4); break;                    \
  }
  switch (RG) {
    case 1: DISPATCH_SKW(1); break;
    case 2: DISPATCH_SKW(2); break;
    case 4: DISPATCH_SKW(4); break;
  }
#undef DISPATCH_SKW
#undef LAUNCH256
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("r4d gemm_w4a8_nt_m256 launch failed: ") +
                             hipGetErrorString(e));
}

void r4d_w4a8_quant_act_bf16(int group, int64_t x_bf16, int64_t a8, int64_t sa, int M, int K,
                             int64_t stream) {
  if (M < 1 || M > R4D_GEMM_W4A8_LAUNCH_MAX_M)
    throw std::runtime_error("r4d w4a8_quant_act_bf16: M must be 1..1024");
  if (K <= 0 || K % R4D_GEMM_W4A8_KPB)
    throw std::runtime_error("r4d w4a8_quant_act_bf16: K must be a positive multiple of 64");
  if (group != 32 && group != 64 && group != 128)
    throw std::runtime_error("r4d w4a8_quant_act_bf16: group must be 32, 64, or 128");
  if (group == 128 && K % 128)
    throw std::runtime_error("r4d w4a8_quant_act_bf16: K must be divisible by 128 at group 128");
  if (!x_bf16 || !a8 || !sa)
    throw std::runtime_error("r4d w4a8_quant_act_bf16: null buffer");
  const int M_pad = ((M + 15) / 16) * 16;
  const int kpb = K / R4D_GEMM_W4A8_KPB;
  const dim3 grid((unsigned)((kpb + 15) / 16), (unsigned)M), block(256);
  hipStream_t st = (hipStream_t)stream;
  if (group == 32) {
    hipLaunchKernelGGL((r4d_w4a8_quant_act_bf16_kernel<32>), grid, block, 0, st,
                       (const unsigned short*)x_bf16, (signed char*)a8, (float*)sa, M, K, M_pad);
  } else if (group == 64) {
    hipLaunchKernelGGL((r4d_w4a8_quant_act_bf16_kernel<64>), grid, block, 0, st,
                       (const unsigned short*)x_bf16, (signed char*)a8, (float*)sa, M, K, M_pad);
  } else {
    hipLaunchKernelGGL((r4d_w4a8_quant_act_bf16_kernel<128>), grid, block, 0, st,
                       (const unsigned short*)x_bf16, (signed char*)a8, (float*)sa, M, K, M_pad);
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("r4d w4a8_quant_act_bf16 launch failed: ") +
                             hipGetErrorString(e));
}

void r4d_gemm_w4a8_nt_m64(int64_t a8, int64_t sa, int64_t wq, int64_t wsz, int64_t c, int M,
                          int K, int N, int WV, int SK, int MB, int NPW, int NT, int64_t stream) {
  r4d_gemm_w4a8_nt_m64_launch<R4D_GEMM_W4_GROUP>(a8, sa, wq, wsz, c, M, K, N, WV, SK, MB, NPW, NT,
                                                 stream);
}

int r4d_gemm_w4a8_nt_m64_has_group(int group) {
  return group == 32 || group == 64 || group == 128;
}

void r4d_gemm_w4a8_nt_m64_g(int group, int64_t a8, int64_t sa, int64_t wq, int64_t wsz, int64_t c,
                            int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                            int64_t stream) {
  switch (group) {
    case 32:
      r4d_gemm_w4a8_nt_m64_launch<32>(a8, sa, wq, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream);
      return;
    case 64:
      r4d_gemm_w4a8_nt_m64_launch<64>(a8, sa, wq, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream);
      return;
    case 128:
      r4d_gemm_w4a8_nt_m64_launch<128>(a8, sa, wq, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream);
      return;
    default:
      break;
  }
  throw std::runtime_error("r4d gemm_w4a8_nt_m64_g: group " + std::to_string(group) +
                           " is not instantiated (32, 64, 128)");
}

void r4d_gemm_w4a8_nt_m256_g(int group, int64_t a8, int64_t sa, int64_t wq, int64_t wsz,
                             int64_t c, int M, int K, int N, int RG, int SKW, int64_t stream) {
  switch (group) {
    case 32:
      r4d_gemm_w4a8_nt_m256_launch<32>(a8, sa, wq, wsz, c, M, K, N, RG, SKW, stream);
      return;
    case 64:
      r4d_gemm_w4a8_nt_m256_launch<64>(a8, sa, wq, wsz, c, M, K, N, RG, SKW, stream);
      return;
    case 128:
      r4d_gemm_w4a8_nt_m256_launch<128>(a8, sa, wq, wsz, c, M, K, N, RG, SKW, stream);
      return;
    default:
      break;
  }
  throw std::runtime_error("r4d gemm_w4a8_nt_m256_g: group " + std::to_string(group) +
                           " is not instantiated (32, 64, 128)");
}
