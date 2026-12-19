// r4d_gemm_w4a4_nt_m256.hip - the w4a4 (int4 weights x int4 activations) prefill GEMM:
// the trellis linear C = bf16( (FWHT128(A @ Q) * svh) * out_scale ) for M = 256 (RG = 4) or 128 (RG = 2)
// rows in ONE launch, with v_wmma_i32_16x16x32_iu4 (K = 32 per WMMA), int4 activations quantized per
// (row, 128 k) and int4 weights per (column, 128 k) asymmetric, and a per-K=32-block fp32 epilogue
// out += acc * (sa * sw) + the two offset corrections. The workgroup structure borrows trellis m256's
// row tiling (wave (rg, ks) owns rows 64 rg .. and K slice ks, MT = 4 row tiles, the SKW-slice LDS
// reduction, the ws / ticket protocol and the FWHT-128 + svh + out_scale + bf16 epilogue); what is new:
// there is no trellis decode (B fragments are the .w4a4.wq words themselves) and no LDS weight staging.
//
// LAYOUT (the converter and the loader are the other halves of it):
//   B.w4a4.wq  uint32[N*K/8]. A (16-col tile, K=32 block) fragment is 64 words: word (tile, kb, lane, reg)
//              at ((tile * (K/32) + kb) * 64 + lane * 2 + reg); lane L holds col L & 15, k half L >> 4,
//              VGPR reg = k[3], nibble n = k[2:0] at bits [4n+3:4n] (the iu4 K=32 fragment map, verified
//              on gfx1201). The iu4 WMMA reads each nibble as a two's-complement signed 4-bit value
//              (n for n < 8, n - 16 for n >= 8 -- measured, NOT n - 8), so the stored nibble is the
//              two's-complement representation of the signed q - 8 the epilogue wants: q ^ 8, q the
//              0..15 offset-binary code of the asymmetric weight quantizer.
//   B.w4a4.wsz uint32[N*K/128], group 128, (row-tile t, group g, row-in-tile r) order exactly like
//              PackW4A16Scales (src/convert/include/r4dx_convert/quant_int4.hpp): dword = f16(scale) |
//              (f16(zoff) << 16), zoff = zp - 8 (integer -8..7, exact in f16).
//   A4         int4 activations, the SAME fragment map over rows: word (row-tile, kb, lane, reg),
//              nibble = q & 15 with q = clamp(rint(x / s), -8, 7) the symmetric [-8, 7] code of the
//              runtime quantizer (s = amax / 8 per (row, 128 k); an all-zero block quantizes to q = 0,
//              s = 1). The hardware's two's-complement read gives s_a = q directly.
//   SA         fp32 [K/128][M] (the activation scales, kb-major like i8g's), svh fp32 [N], C bf16 [M][N].
//
// EPILOGUE MATH (the kernel owns it; the CPU reference of tests/kernels/test_gemm_w4a4_emu.cpp mirrors
// it bit for bit). Per K = 32 block the hardware accumulator is acc = sum_k q_a * (q_b - 8) (int32,
// exact). The dequantized product of one k is (sa q_a) * (sw (q_b - zp)) = sa sw q_a (q_b - 8) -
// sa sw zoff q_a with zoff = zp - 8, so the block's exact contribution is sa sw (acc - zoff rowQA),
// rowQA = sum_k q_a over the block: the "+ (8 - zp) rowQA" is the two offset corrections in one (the
// hardware's -8 bias of b_neg, and the quantizer's zero). The kernel therefore runs, per block and
// element, out += (float)acc * (sa * sw) - (float)(zoff * rowQA) * (sa * sw) in fp32, rowQA from the
// lane's nibble sums staged in LDS (one barrier per step of U blocks). The SK slice partials are then
// summed in slice order from 0.f, the SKG partials in y order from 0.f, and the stock FWHT stages, svh,
// out_scale and the one bf16 rounding follow, exactly as trellis m256's.
//
// W4A4_EMU: compile the very same source as plain C++ for the CPU (tests/kernels/w4a4_host_emu.h
// supplies the device-side names: threads, barriers, the software iu4 WMMA of the contract's fragment
// map); test_gemm_w4a4_emu.cpp runs the kernel that way against exact fp64 references. Unset (hipcc),
// nothing changes.
#ifdef W4A4_EMU
#include "w4a4_host_emu.h"
#else
#include "r4d.h"
#include "r4d_fwht128.h"   // r4d_fwht_partner (the FWHT epilogue's cross-lane fetch)
#include "r4d_gdn_wmma.h"   // v8f
#endif
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>

#define W4A4_WAVE 32

typedef int w4a4_v2i __attribute__((ext_vector_type(2)));
typedef int w4a4_v8i __attribute__((ext_vector_type(8)));
typedef float w4a4_v4f __attribute__((ext_vector_type(4)));

// ---- the contract's fragment maps (host-callable too: the emu test's bijection checks use them) -----------
// A row r / B col c of a 16 x 32 tile: lane r holds k 0..15, lane r + 16 k 16..31; within a lane the
// VGPR reg is k[3] and the nibble n = k[2:0] sits at bits [4n+3:4n]. The element (row, k) is thus the
// nibble k & 7 of the reg (k >> 3) & 1 of lane (row & 15) + 16 * (k >> 4).
__device__ __host__ inline void w4a4_frag_rc(int lane, int reg, int nib, int& row, int& k) {
  row = lane & 15;
  k = (lane >> 4) * 16 + reg * 8 + nib;
}
// Accumulator D[row][col]: lane (col + 16 * (row >= 8)), VGPR e = row & 7, i.e. lane L holds rows
// 8 (L >> 4) + e at col L & 15.
__device__ __host__ inline void w4a4_d_rowcol(int lane, int e, int& row, int& col) {
  row = 8 * (lane >> 4) + e;
  col = lane & 15;
}
// The word of a fragment element's lane / reg inside a (tile, K=32 block) tile of the fragment-map
// buffer (wq or A4): 64 words per tile, lane-major, reg-major.
__device__ __host__ inline size_t w4a4_frag_word(int tile, int kb, int nkb32, int lane, int reg) {
  return ((size_t)tile * (size_t)nkb32 + (size_t)kb) * 64 + (size_t)lane * 2 + (size_t)reg;
}

#ifdef W4A4_EMU
inline void w4a4_sync_lds() { emu::wg_barrier(); }
#define W4A4_LDS_DECL unsigned char* lds = emu::t_group->lds;
#else
__device__ __forceinline__ void w4a4_sync_lds() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#define W4A4_LDS_DECL extern __shared__ __attribute__((aligned(16))) unsigned char lds[];
#endif

__device__ __forceinline__ unsigned short w4a4_bf16_rn(float f) {
  const unsigned u = __builtin_bit_cast(unsigned, f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x40u);
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ w4a4_v8i w4a4_mma(w4a4_v2i a, w4a4_v2i b, w4a4_v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, c, false);
}
// One FWHT butterfly stage across lanes l and l ^ MASK (as trellis m256's): the lower lane computes
// a + b, the upper a - b, both as one exact fma.
template <int MASK, int N>
__device__ __forceinline__ void w4a4_lane_stage(v8f (&v)[N], int lane) {
  const float sgn = (lane & MASK) ? -1.f : 1.f;
#pragma unroll
  for (int k = 0; k < N; ++k)
#pragma unroll
    for (int e = 0; e < 8; ++e) v[k][e] = __builtin_fmaf(sgn, v[k][e], r4d_fwht_partner<MASK>(v[k][e]));
}
__device__ __forceinline__ void w4a4_bfly(v8f& lo, v8f& hi) {
  const v8f a = lo, b = hi;
  lo = a + b;
  hi = a - b;
}

// ---- the kernel ----------------------------------------------------------------------------------------------
// U = K=32 blocks per step (one LDS barrier per step for the row-sum staging), RG = M / 64 row groups,
// SKW = K slices resident per workgroup (SK = SKW; SKG splits K across the grid, as trellis m256's).
// Grid (N / 32, SKG), block RG * SKW * 32. Two A parts: output columns >= n_split read A4_1 / SA_1.
template <int U, int RG, int SKW>
__global__ __launch_bounds__(1024) void r4d_gemm_w4a4_nt_m256_kernel(
    const unsigned* __restrict__ A4_0, const float* __restrict__ SA_0, const unsigned* __restrict__ A4_1,
    const float* __restrict__ SA_1, int n_split, const unsigned* __restrict__ WQ,
    const unsigned* __restrict__ WSZ, const float* __restrict__ svh, unsigned short* __restrict__ C,
    float* __restrict__ ws, unsigned* __restrict__ tickets, int K, int N, int SKG, float out_scale) {
  constexpr int MT = 4, M = RG * 64, Wc = 32, NBLK = 4, NQ = 4;   // NQ = b128 per lane per accumulator tile
  static_assert(SKW == 2 || SKW == 4 || SKW == 8, "");
  static_assert(U == 2 || U == 4, "");
  W4A4_LDS_DECL
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int rg = wave % RG, ks = wave / RG;
  const int n0 = blockIdx.x * Wc;
  const int ct0 = n0 / 16;
  const int nkb32 = K / 32;
  const int ktb = nkb32 / (SKW * SKG);                 // K=32 blocks per slice
  const int kt0 = ((int)blockIdx.y * SKW + ks) * ktb;
  const int steps = ktb / U, tail = ktb % U;
  const unsigned* A4 = n0 >= n_split ? A4_1 : A4_0;
  const float* SA = n0 >= n_split ? SA_1 : SA_0;
  float* wsy = ws + (size_t)blockIdx.y * M * N;
  auto ws_unit = [&](int i) {
    return wsy + ((size_t)(rg * 4 + i) * (N / Wc) + n0 / Wc) * (16 * Wc);
  };
  const int hh = lane >> 4;
  int* lds_n = (int*)lds;                             // the step's row sums: [u][row tile][lane]

  w4a4_v8i acci[2][MT];
  v8f accf[2][MT];
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      acci[f][i] = (w4a4_v8i)(0);
      accf[f][i] = (v8f)(0.f);
    }

  auto do_step = [&](int uu, int st) {
    // the previous step's epilogue reads the row sums this step's phase A overwrites: barrier first
    w4a4_sync_lds();
    w4a4_v2i af[U][MT], bf[U][2];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (u >= uu) break;
      const int kb = kt0 + st * U + u;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const w4a4_v2i a = *(const w4a4_v2i*)(A4 + w4a4_frag_word(rg * 4 + i, kb, nkb32, lane, 0));
        af[u][i] = a;
        // the lane's 16 nibbles are q + 8 of its row's k half: the row sum of q is the nibble sum - 128
        const unsigned* aw = (const unsigned*)&a;
        int ns = 0;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            // the lane's activation nibble is q & 15, read back two's-complement signed (the
            // hardware's iu4 read): the row sum of q is the signed nibble sum
            const int nib = (int)((aw[r] >> (4 * n)) & 0xFu);
            ns += nib < 8 ? nib : nib - 16;
          }
        lds_n[(((ks * RG + rg) * U + u) * MT + i) * 32 + lane] = ns;
      }
#pragma unroll
      for (int f = 0; f < 2; ++f)
        bf[u][f] = *(const w4a4_v2i*)(WQ + w4a4_frag_word(ct0 + f, kb, nkb32, lane, 0));
    }
    w4a4_sync_lds();
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (u >= uu) break;
      const int kb = kt0 + st * U + u;
      const int kb128 = kb >> 2;
      // one WMMA per K=32 block: acci is that block's int32 sum (reset, not carried across blocks --
      // the epilogue rescales every block's own sum)
#pragma unroll
      for (int f = 0; f < 2; ++f)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          acci[f][i] = (w4a4_v8i)(0);
          acci[f][i] = w4a4_mma(af[u][i], bf[u][f], acci[f][i]);
        }
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const int col = n0 + 16 * f + (lane & 15);
        const unsigned zw = WSZ[((size_t)(ct0 + f) * (size_t)(K / 128) + (size_t)kb128) * 16 + (size_t)(col & 15)];
        const float sc = (float)__builtin_bit_cast(_Float16, (unsigned short)(zw & 0xFFFFu));
        const int zoff = (int)(float)__builtin_bit_cast(_Float16, (unsigned short)(zw >> 16));
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int row = rg * 64 + 16 * i + 8 * hh + e;
            const float sa = SA[(size_t)kb128 * M + row];
            const int rqa = lds_n[(((ks * RG + rg) * U + u) * MT + i) * 32 + 8 * hh + e] +
                                   lds_n[(((ks * RG + rg) * U + u) * MT + i) * 32 + 8 * hh + e + 16];
            const float ssc = sa * sc;
            accf[f][i][e] = accf[f][i][e] + (float)acci[f][i][e] * ssc - (float)(zoff * rqa) * ssc;
          }
      }
    }
  };
  for (int st = 0; st < steps; ++st) do_step(U, st);
  if (tail) do_step(tail, steps);

  // ---- 1. reduction over the SKW slices, in the accumulator layout (as trellis m256's, one group) ----------
  // pass i: slice i % SKW owns tile i; the others hand it their accf[.][i] (2 b128 per fragment).
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int o = i % SKW;
    w4a4_sync_lds();
    if (ks != o) {
      const int kw = ks > o ? ks - 1 : ks;
      unsigned char* dst = lds + ((rg * (SKW - 1) + kw) * NQ) * 512 + lane * 16;
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const v8f x = accf[f][i];
        *(w4a4_v4f*)(dst + (f * 2 + 0) * 512) = __builtin_shufflevector(x, x, 0, 1, 2, 3);
        *(w4a4_v4f*)(dst + (f * 2 + 1) * 512) = __builtin_shufflevector(x, x, 4, 5, 6, 7);
      }
    }
    w4a4_sync_lds();
    if (ks == o) {
      const unsigned char* src = lds + (rg * (SKW - 1) * NQ) * 512 + lane * 16;
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        v8f s = (v8f)(0.f);
#pragma unroll
        for (int sl = 0; sl < SKW; ++sl) {
          v8f term;
          if (sl == o) {
            term = accf[f][i];
          } else {
            const int kw = sl > o ? sl - 1 : sl;
            const w4a4_v4f lo = *(const w4a4_v4f*)(src + (kw * NQ + f * 2 + 0) * 512);
            const w4a4_v4f hi = *(const w4a4_v4f*)(src + (kw * NQ + f * 2 + 1) * 512);
            term = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
          }
          s = s + term;
        }
        accf[f][i] = s;
      }
    }
  }

  // ---- 2. hand the sums to ws in lane order, take a ticket ------------------------------------------------
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    if (ks == i % SKW) {
      float* unit = ws_unit(i);
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const v8f x = accf[f][i];
        *(w4a4_v4f*)(unit + ((f * 2 + 0) * 32 + lane) * 4) = __builtin_shufflevector(x, x, 0, 1, 2, 3);
        *(w4a4_v4f*)(unit + ((f * 2 + 1) * 32 + lane) * 4) = __builtin_shufflevector(x, x, 4, 5, 6, 7);
      }
    }
  }
  const int g0 = n0 / 128 * 128;
  const unsigned contributors = (unsigned)(SKG * NBLK);
  __threadfence();
  __syncthreads();
  float* flag = (float*)lds;
  if (tid == 0) {
    const unsigned old = atomicAdd(&tickets[g0 / 128], 1u);
    const bool last = old == contributors - 1;
    if (last) tickets[g0 / 128] = 0u;
    flag[0] = last ? 1.f : 0.f;
  }
  __syncthreads();
  if (flag[0] == 0.f) return;
  __threadfence();

  // ---- 3. the last block finishes the 128-column group: y-sum, FWHT, svh, scale, bf16 (trellis m256's) ------
  const int t = (lane >> 3) & 1, c = lane & 7;
  const int cb0 = g0 / Wc;
  float sv[NBLK][2];
#pragma unroll
  for (int b = 0; b < NBLK; ++b)
#pragma unroll
    for (int f = 0; f < 2; ++f) sv[b][f] = svh[g0 + b * Wc + 16 * f + 8 * t + c];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    if (ks != i % SKW) continue;
    const int R = rg * 4 + i;
    v8f v[NBLK * 2];                                  // index b * 2 + f
#pragma unroll
    for (int k = 0; k < NBLK * 2; ++k) v[k] = (v8f)(0.f);
    for (int y = 0; y < SKG; ++y) {
#pragma unroll
      for (int b = 0; b < NBLK; ++b) {
        const float* unit = ws + (size_t)y * M * N + ((size_t)R * (N / Wc) + cb0 + b) * (16 * Wc);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          const w4a4_v4f lo = *(const w4a4_v4f*)(unit + ((f * 2 + 0) * 32 + lane) * 4);
          const w4a4_v4f hi = *(const w4a4_v4f*)(unit + ((f * 2 + 1) * 32 + lane) * 4);
          v[b * 2 + f] = v[b * 2 + f] + __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
        }
      }
    }
    // FWHT-128 over the group's columns: bits 0-2 lane bits 0-2 (c), bit 3 lane bit 3 (t), bit 4 f,
    // bits 5-6 the block index (NBLK = 4).
    w4a4_lane_stage<1>(v, lane);
    w4a4_lane_stage<2>(v, lane);
    w4a4_lane_stage<4>(v, lane);
    w4a4_lane_stage<8>(v, lane);                                                         // bit 3 (t)
#pragma unroll
    for (int b = 0; b < NBLK; ++b) w4a4_bfly(v[b * 2], v[b * 2 + 1]);                  // bit 4 (f)
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      w4a4_bfly(v[0 * 2 + f], v[1 * 2 + f]);                                            // bit 5
      w4a4_bfly(v[2 * 2 + f], v[3 * 2 + f]);
    }
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      w4a4_bfly(v[0 * 2 + f], v[2 * 2 + f]);                                            // bit 6
      w4a4_bfly(v[1 * 2 + f], v[3 * 2 + f]);
    }
#pragma unroll
    for (int b = 0; b < NBLK; ++b)
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const int col = g0 + b * Wc + 16 * f + 8 * t + c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int row = R * 16 + 8 * hh + e;
          C[(size_t)row * N + col] = w4a4_bf16_rn((v[b * 2 + f][e] * sv[b][f]) * out_scale);
        }
      }
  }
}

// ---- the activation producer (r4d_w4a4_quant_act) ----------------------------------------------------------------
// bf16 [M][K] -> the GEMM's A4 / SA, the contract's symmetric [-8, 7] per-(row, 128 k) quantizer: one
// wave per (row, 128-k block); lanes 0..15 take k = 8 l .. 8 l + 7 (one 16 B load each), the block's
// amax by xor shuffles over the half-wave (masks <= 8 never cross it; lanes 16..31 load nothing and are
// never read), s = amax / 8 (1 for an all-zero block), q = clamp(rint(x / s), -8, 7), the stored nibble
// q + 8. Lane l's 8 codes are ONE whole fragment word -- tile r / 16, K=32 block l / 4, lane
// (r & 15) + 16 ((l >> 1) & 1), reg l & 1, nibbles 0..7 -- so one 4 B store per lane, no atomics. Lane 0
// writes SA[kb * sa_stride + r]; sa_stride is the SA row stride (the launch's M when a chunk is padded
// to the kernel's 128 / 256 rows -- the padded rows keep whatever SA holds; their C rows are discarded).
__global__ __launch_bounds__(256) void r4d_w4a4_quant_act_kernel(const unsigned short* __restrict__ X,
                                                                 unsigned* __restrict__ A4,
                                                                 float* __restrict__ SA, int M, int K,
                                                                 int sa_stride) {
  const int lane = threadIdx.x & 31;
  const int NKB = K >> 7;
  const int id = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (id >= M * NKB) return;
  const int r = id / NKB, kb = id % NKB;
  float v[8];
  if (lane < 16) {
    const unsigned* rw = (const unsigned*)(X + (size_t)r * K + kb * 128 + lane * 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = __builtin_bit_cast(float, (rw[i] & 0xFFFFu) << 16);
      v[2 * i + 1] = __builtin_bit_cast(float, (rw[i] >> 16) << 16);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
  }
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = __builtin_fmaxf(amax, __builtin_fabsf(v[i]));
#pragma unroll
  for (int m = 8; m >= 1; m >>= 1) amax = __builtin_fmaxf(amax, __shfl_xor(amax, m, W4A4_WAVE));
  const float s = amax > 0.f ? amax * 0.125f : 1.0f;
  if (lane < 16) {
    unsigned word = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float q = __builtin_rintf(v[j] / s);
      const int qc = q < -8.f ? -8 : (q > 7.f ? 7 : (int)q);
      word |= ((unsigned)qc & 0xFu) << (4 * j);  // the hardware's two's-complement read gives qc
    }
    // the lane's 8 codes are one whole fragment word of the wave's 128-block: its K=32 block is
    // kb * 4 + lane / 4 (the lane's k = 8 l .. 8 l + 7 all sit in it), its row-half bit (l >> 1) & 1
    A4[w4a4_frag_word(r >> 4, kb * 4 + (lane >> 2), K / 32, (r & 15) + 16 * ((lane >> 1) & 1), lane & 1)] = word;
    if (lane == 0) SA[(size_t)kb * sa_stride + r] = s;
  }
}

// ---- host ----------------------------------------------------------------------------------------------------

static void r4d_w4a4_fail(const std::string& what) {
  throw std::runtime_error("r4d gemm_w4a4_nt_m256: " + what);
}

struct r4d_w4a4_args {
  dim3 grid, block;
  size_t smem;
  hipStream_t stream;
  const unsigned *a4_0, *a4_1;
  const float *sa_0, *sa_1;
  int n_split;
  const unsigned *wq, *wsz;
  const float* svh;
  unsigned short* c;
  float* ws;
  unsigned* tickets;
  int K, N, SKG;
  float out_scale;
};

template <int U, int RG, int SKW>
static void r4d_w4a4_launch(const r4d_w4a4_args& a) {
  hipLaunchKernelGGL((r4d_gemm_w4a4_nt_m256_kernel<U, RG, SKW>), a.grid, a.block, a.smem, a.stream, a.a4_0,
                     a.sa_0, a.a4_1, a.sa_1, a.n_split, a.wq, a.wsz, a.svh, a.c, a.ws, a.tickets, a.K, a.N,
                     a.SKG, a.out_scale);
}

// THE instantiation table: (RG, U) = (4, 4) for M = 256, (2, 2) for M = 128; SKW in {2, 4, 8} (RG * SKW
// <= 32 waves); the host check below validates the same set.
static bool r4d_w4a4_dispatch(int RG, int skw, const r4d_w4a4_args& a) {
  if (RG == 4) {
    switch (skw) {
      case 2: r4d_w4a4_launch<4, 4, 2>(a); return true;
      case 4: r4d_w4a4_launch<4, 4, 4>(a); return true;
      case 8: r4d_w4a4_launch<4, 4, 8>(a); return true;
      default: return false;
    }
  }
  switch (skw) {
    case 2: r4d_w4a4_launch<2, 2, 2>(a); return true;
    case 4: r4d_w4a4_launch<2, 2, 4>(a); return true;
    case 8: r4d_w4a4_launch<2, 2, 8>(a); return true;
    default: return false;
  }
}

const char* r4d_gemm_w4a4_nt_m256_check(int M, int K, int N, int n_split, int skw, int skg) {
  static thread_local char msg[320];
#define R4D_W4A4_BAD(...) do { std::snprintf(msg, sizeof msg, __VA_ARGS__); return msg; } while (0)
  if (M != 128 && M != 256) R4D_W4A4_BAD("M must be 128 or 256, got %d", M);
  if (K <= 0 || N <= 0 || K % 128 || N % 128) R4D_W4A4_BAD("K and N must be multiples of 128, got K %d N %d", K, N);
  if (skw != 2 && skw != 4 && skw != 8) R4D_W4A4_BAD("skw must be 2, 4 or 8, got %d", skw);
  if (skg != 1 && skg != 2 && skg != 4 && skg != 8) R4D_W4A4_BAD("skg must be 1, 2, 4 or 8, got %d", skg);
  if (n_split < 0 || n_split > N || n_split % 128)
    R4D_W4A4_BAD("n_split %d must be in 0..N (%d) and a multiple of 128", n_split, N);
  const int RG = M / 64, U = RG == 4 ? 4 : 2;
  if ((K / 32) % (skw * skg))
    R4D_W4A4_BAD("K / 32 = %d must be divisible by skw * skg = %d", K / 32, skw * skg);
  const int ktb = (K / 32) / (skw * skg);
  if (ktb < U) R4D_W4A4_BAD("a K slice has %d K=32 blocks, fewer than U = %d", ktb, U);
  if (RG * skw > 32) R4D_W4A4_BAD("RG * skw = %d waves exceed the 32-wave workgroup", RG * skw);
  const size_t nsum = (size_t)skw * (size_t)RG * (size_t)U * 4 * 32 * 4;
  const size_t red = (size_t)RG * (size_t)(skw - 1) * 4 * 512;
  const size_t smem = nsum > red ? nsum : red;
  if (smem > 64 * 1024) R4D_W4A4_BAD("LDS %zu B exceeds 64 KiB", smem);
#undef R4D_W4A4_BAD
  return nullptr;
}

static void r4d_w4a4_run(int64_t a4_0, int64_t sa_0, int64_t a4_1, int64_t sa_1, int n_split, int64_t wq,
                         int64_t wsz, int64_t svh, int64_t c, int64_t ws, int64_t tickets, int M, int K,
                         int N, int skw, int skg, float out_scale, int64_t stream) {
  if (const char* why = r4d_gemm_w4a4_nt_m256_check(M, K, N, n_split, skw, skg)) r4d_w4a4_fail(why);
  if (!a4_0 || !sa_0 || !wq || !wsz || !svh || !c || !ws || !tickets) r4d_w4a4_fail("null buffer");
  if ((!a4_1) != (!sa_1)) r4d_w4a4_fail("a4_1 and sa_1 must be given together");
  if (n_split < N && !a4_1) r4d_w4a4_fail("n_split < N needs the second A part");
  if (!a4_1) {   // a single part: the first pair serves every column
    a4_1 = a4_0;
    sa_1 = sa_0;
  }
  const int RG = M / 64;
  r4d_w4a4_args a;
  a.grid = dim3(N / 32, skg, 1);
  a.block = dim3(RG * skw * W4A4_WAVE, 1, 1);
  const size_t nsum = (size_t)skw * (size_t)RG * (size_t)(RG == 4 ? 4 : 2) * 4 * 32 * 4;
  const size_t red = (size_t)RG * (size_t)(skw - 1) * 4 * 512;
  a.smem = nsum > red ? nsum : red;
  a.stream = (hipStream_t)stream;
  a.a4_0 = (const unsigned*)a4_0;
  a.a4_1 = (const unsigned*)a4_1;
  a.sa_0 = (const float*)sa_0;
  a.sa_1 = (const float*)sa_1;
  a.n_split = n_split;
  a.wq = (const unsigned*)wq;
  a.wsz = (const unsigned*)wsz;
  a.svh = (const float*)svh;
  a.c = (unsigned short*)c;
  a.ws = (float*)ws;
  a.tickets = (unsigned*)tickets;
  a.K = K; a.N = N; a.SKG = skg;
  a.out_scale = out_scale;
  if (!r4d_w4a4_dispatch(RG, skw, a)) r4d_w4a4_fail("configuration not instantiated");
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) r4d_w4a4_fail(std::string("launch failed: ") + hipGetErrorString(e));
}

void r4d_gemm_w4a4_nt_m256(int64_t a4_0, int64_t sa_0, int64_t a4_1, int64_t sa_1, int n_split, int64_t wq,
                           int64_t wsz, int64_t svh, int64_t c, int64_t ws, int64_t tickets, int M, int K,
                           int N, int skw, int skg, float out_scale, int64_t stream) {
  r4d_w4a4_run(a4_0, sa_0, a4_1, sa_1, n_split, wq, wsz, svh, c, ws, tickets, M, K, N, skw, skg, out_scale,
               stream);
}

size_t r4d_gemm_w4a4_nt_m256_ws_bytes(int M, int N, int SKG) {
  return (size_t)SKG * (size_t)M * (size_t)N * sizeof(float);
}

void r4d_w4a4_quant_act(int64_t x, int64_t a4, int64_t sa, int M, int K, int sa_stride, int64_t stream) {
  if (M <= 0) return;
  if (K <= 0 || (K % 128) != 0) r4d_w4a4_fail("K must be a positive multiple of 128");
  if (!x || !a4 || !sa) r4d_w4a4_fail("null buffer");
  const unsigned grid = static_cast<unsigned>((static_cast<size_t>(M) * (K / 128) + 7) / 8);
  hipLaunchKernelGGL(r4d_w4a4_quant_act_kernel, dim3(grid, 1, 1), dim3(256, 1, 1), 0, (hipStream_t)stream,
                     (const unsigned short*)x, (unsigned*)a4, (float*)sa, M, K, sa_stride);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) r4d_w4a4_fail(std::string("quant_act launch failed: ") + hipGetErrorString(e));
}
// ---- dense small-M decode GEMM (r4d_gemm_w4a4_decode) -------------------------------------------------
// The w4a4 linear C = bf16( FWHT128(X @ Q) * svh ) for M < 128 rows in ONE launch, the decode-side
// companion of r4d_gemm_w4a4_nt_m256 above: the same contract (the file's LAYOUT comment for
// .w4a4.wq / .w4a4.wsz, the same per-128-group epilogue out += sw*sa*acc_int - sw*sa*zoff*qa_sum in
// fp32 with acc_int the iu4 WMMA int32 sum over the group's four K=32 blocks and qa_sum the
// activation code sum over the group, then FWHT-128, svh, out_scale 1.0 and one bf16 rounding). The
// activation arrives PRE-QUANTIZED: A4 / SA are what one r4d_w4a4_quant_act launch over the M rows
// writes (the same fragment map and per-(row, 128 k) symmetric [-8, 7] quantizer the m256 path
// reads: nibble q & 15, SA = amax / 8 with 1 for an all-zero block -- whose codes are 0 either way,
// so the contribution is exactly 0 as with the old in-kernel s = 0 path), SA row stride sa_stride
// (>= M); rows < M only are read, so no padding is needed. c is bf16 [M][N].
//
// Structure (ported from src/model/qwen4moe/kernels/moe_trellis_decode_w4a4.hip's MoeW4a4DecodeKernel,
// which proves this shape on gfx1201, minus the plan/expert indexing): one workgroup per (16-row
// block of M, 128-col N tile) -- grid (N / 128, ceil(M / 16)), 128 threads (4 waves, each wave owns
// 32 columns = two 16-col sub-tiles, fp[2][8] accumulators). The K loop is sequential inside the
// workgroup (no split-K, no ws, no tickets -- this is what makes it cheap at small M). Rows past M
// in the last block read a clamped row's fragments but feed zeros (sa = 0), so their partials are
// exactly 0 and their outputs are discarded.
//
// hipcc-only (no W4A4_EMU coverage): plain HIP intrinsics (__shfl_xor on ints, __syncwarp).

const char* r4d_gemm_w4a4_decode_check(int M, int K, int N) {
  static thread_local char msg[320];
#define R4D_W4A4D_BAD(...) do { std::snprintf(msg, sizeof msg, __VA_ARGS__); return msg; } while (0)
  if (M <= 0) R4D_W4A4D_BAD("M must be >= 1, got %d", M);
  if (K <= 0 || K % 128) R4D_W4A4D_BAD("K must be a positive multiple of 128, got %d", K);
  if (N <= 0 || N % 128) R4D_W4A4D_BAD("N must be a positive multiple of 128, got %d", N);
#undef R4D_W4A4D_BAD
  return nullptr;
}

// K-split choice: the smallest S in {1, 2, 4, 8, 16} dividing the K/128 groups with at least 128
// (tile, split, row-block) workgroups -- fewer leaves the device idle at small M -- else the largest
// valid S. S == 1 is the unsplit launch; every S goes through the same ws/ticket finish.
static int r4d_w4a4d_pick_splits(int M, int K, int N) {
  const int tiles = N / 128, nb = (M + 15) / 16, gpr = K / 128;
  int best = 1;
  for (int s = 1; s <= 16; s <<= 1) {
    if (gpr % s != 0) continue;
    best = s;
    if ((long long)tiles * nb * s >= 128) break;
  }
  return best;
}

size_t r4d_gemm_w4a4_decode_ws_bytes(int M, int K, int N) {
  if (M <= 0) return 0;
  const int S = r4d_w4a4d_pick_splits(M, K, N);
  return (size_t)S * (size_t)((M + 15) / 16) * (size_t)(N / 128) * 2048 * sizeof(float);
}

size_t r4d_gemm_w4a4_decode_tickets_bytes(int M, int N) {
  if (M <= 0) return 0;
  return (size_t)((M + 15) / 16) * (size_t)(N / 128) * sizeof(unsigned);
}

#ifndef W4A4_EMU

// The 128-point FWHT of one row, the wave's v[r] = col lane + 32*r (its 4 strided quarters): the 7
// butterfly stages, h < 32 across lanes (l ^ h), h >= 32 across the wave's own r pairs -- the
// unnormalised Sylvester transform, the MoE decode kernel's R4A4Fwht128.
__device__ __forceinline__ void w4a4d_fwht128(float (&v)[4], int lane) {
#pragma unroll
  for (int lg = 0; lg < 7; ++lg) {
    const int h = 1 << lg;
    if (h < 32) {
      float o[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) o[r] = __shfl_xor(v[r], h, 32);
      const bool lo = (lane & h) == 0;
#pragma unroll
      for (int r = 0; r < 4; ++r) v[r] = lo ? v[r] + o[r] : o[r] - v[r];
    } else {
      const int r2 = h >> 5;
#pragma unroll
      for (int r = 0; r < 4; ++r)
        if ((r & r2) == 0) {
          const float x = v[r], y = v[r ^ r2];
          v[r] = x + y;
          v[r ^ r2] = x - y;
        }
    }
  }
}

// One workgroup: 128-col N tile (blockIdx.x), K split (blockIdx.y), 16-row block zb (blockIdx.z).
// 4 waves, each owning 32 columns (two 16-col sub-tiles, fp[2][8] accumulators). The workgroup runs
// its K split's 128-K groups sequentially (pre-quantized A4/SA activation fragments, iu4 WMMA, the
// contract's out += sw*sa*acc_int - sw*sa*zoff*qa_sum fold per group), hands the tile's 16 x 128
// fp32 partials to ws, and takes a ticket; the last split to arrive sums the splits in order from
// 0.f, then the same finish as the unsplit launch: FWHT-128, * svh, out_scale 1.0, one bf16
// rounding; rows >= M are discarded. Padded rows read a clamped row's fragments but feed zeros
// (sa = 0), so their partials are exactly 0.
template <int S>
__global__ __launch_bounds__(128) void r4d_gemm_w4a4_decode_kernel(
    const unsigned* __restrict__ WQ, const unsigned* __restrict__ WSZ, const float* __restrict__ SVH,
    const unsigned* __restrict__ A4, const float* __restrict__ SA, unsigned short* __restrict__ C,
    float* __restrict__ WS, unsigned* __restrict__ TK, int M, int K, int N, int SA_STRIDE) {
  static_assert(S == 1 || S == 2 || S == 4 || S == 8 || S == 16, "");
  const int nt = (int)blockIdx.x;
  const int sy = (int)blockIdx.y;
  const int zb = (int)blockIdx.z;
  const int brow = zb * 16;
  const int tid = (int)threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int count = M - brow < 16 ? M - brow : 16;   // >= 1: the grid has ceil(M / 16) row blocks
  const int nkb32 = K / 32;                          // K=32 blocks per row
  const int gpr = K / 128;                           // scale groups per row
  const int chunk = gpr / S, g0 = sy * chunk;        // this split's 128-K groups
  W4A4_LDS_DECL
  float* red = (float*)lds;
  float* s_sa = red;               // [4][16] per-wave activation scales
  int* s_qa = (int*)(red + 64);    // [4][16] per-wave activation code sums
  float* fw = red + 128;           // [16][128] the finish staging

  float fp[2][8];
#pragma unroll
  for (int st = 0; st < 2; ++st)
#pragma unroll
    for (int e = 0; e < 8; ++e) fp[st][e] = 0.0f;

  for (int g = 0; g < chunk; ++g) {
    const int gb = g0 + g;
    // The row's activation scale for this 128-K group: one coalesced load per wave; rows past
    // `count` get sa = 0 (their fragments below are zeroed, so their partials are exactly 0).
    if (lane < 16) {
      const int r = lane;
      s_sa[wave * 16 + r] = r < count ? SA[(size_t)gb * SA_STRIDE + (brow + r)] : 0.0f;
    }
    // The lane's row-half of the group's four K=32 activation fragments, straight out of A4's
    // fragment map (row tile zb, the same (lane, reg, nibble) elements the m256 path reads).
    // Padded rows read the last real row's words but feed zeros.
    const int rr = lane & 15;
    const bool real = rr < count;
    const int src = real ? rr : count - 1;
    const int half = lane >> 4;
    int ns_acc = 0;   // this lane's signed-nibble sum over the group's 64 codes (one K half)
    w4a4_v8i acc[2];
#pragma unroll
    for (int st = 0; st < 2; ++st) acc[st] = (w4a4_v8i)(0);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int kb = gb * 4 + b;
      w4a4_v2i a;
      a[0] = (int)A4[w4a4_frag_word(zb, kb, nkb32, src + 16 * half, 0)];
      a[1] = (int)A4[w4a4_frag_word(zb, kb, nkb32, src + 16 * half, 1)];
      if (!real) {
        a[0] = 0;
        a[1] = 0;
      }
      // The lane's row sum of q over this block's 16 codes: the hardware's two's-complement
      // nibble read gives q directly (the quantizer's [-8, 7] code, q & 15 stored).
      const unsigned* aw = (const unsigned*)&a;
      int ns = 0;
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int nib = (int)((aw[r] >> (4 * n)) & 0xFu);
          ns += nib < 8 ? nib : nib - 16;
        }
      ns_acc += ns;
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        const int t = nt * 8 + wave * 2 + st;   // 16-col tile, global
        const size_t wi = (((size_t)t * (size_t)nkb32 + (size_t)kb) * 32 + (size_t)lane) * 2;
        w4a4_v2i bf;
        bf[0] = (int)WQ[wi];
        bf[1] = (int)WQ[wi + 1];
        acc[st] = w4a4_mma(a, bf, acc[st]);
      }
    }
    // The row's code sum over the group's 128 K: this lane's half plus the other half's
    // (every lane runs the shuffle; lanes < 16 write their row's combined sum).
    const int ns_peer = __shfl_xor(ns_acc, 16, 32);
    if (lane < 16) s_qa[wave * 16 + lane] = ns_acc + ns_peer;
    __syncwarp();   // this wave's sa / qa_sum slots are written; the fold reads them
    // Fold this group's int32 sums (its four K=32 blocks share one sw / sa / zoff each) into fp.
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const int col = nt * 128 + wave * 32 + st * 16 + (lane & 15);   // global col
      const unsigned z = WSZ[((size_t)(col >> 4) * (size_t)gpr + (size_t)gb) * 16 + (size_t)(col & 15)];
      const float sc = (float)__builtin_bit_cast(_Float16, (unsigned short)(z & 0xFFFFu));
      const int zoff = (int)(float)__builtin_bit_cast(_Float16, (unsigned short)(z >> 16));
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = 8 * (lane >> 4) + e;
        const float sa = s_sa[wave * 16 + row];
        const float qa = (float)s_qa[wave * 16 + row];
        const float p = sc * sa;
        fp[st][e] = __builtin_fmaf(p, (float)acc[st][e], __builtin_fmaf(p * (float)-zoff, qa, fp[st][e]));
      }
    }
  }

  // Hand the tile's 16 x 128 fp32 partials to ws and take a ticket; the last split to arrive sums
  // the splits in split order from 0.f, then finishes the tile (the MoE decode's skg > 1 protocol).
  // Rows past `count` are discarded by the FWHT below, so the finish only sums the count real rows
  // (16x less ws read traffic at M = 1). Bit-identical: rows < count are summed and finished exactly
  // as before; the other rows' outputs are never read.
  float* w = WS + ((size_t)(zb * S + sy) * (N / 128) + nt) * 2048;
#pragma unroll
  for (int st = 0; st < 2; ++st)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      w[(8 * (lane >> 4) + e) * 128 + wave * 32 + st * 16 + (lane & 15)] = fp[st][e];
  __threadfence();
  __syncthreads();
  float* flag = red;   // the K loop is done: sa / qa_sum slots are free
  if (tid == 0) {
    unsigned* tk = TK + (size_t)zb * (N / 128) + nt;
    const unsigned old = atomicAdd(tk, 1u);
    const bool last = old == (unsigned)S - 1;
    if (last) *tk = 0u;
    flag[0] = last ? 1.f : 0.f;
  }
  __syncthreads();
  if (flag[0] == 0.f) return;
  __threadfence();
  const int nidx = count * 128;
  for (int idx = tid; idx < nidx; idx += 128) {
    const int m = idx >> 7, c = idx & 127;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) v += WS[((size_t)(zb * S + s) * (N / 128) + nt) * 2048 + idx];
    fw[m * 128 + c] = v;
  }
  __syncthreads();
#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    const int row = wave * 4 + rr;
    if (row >= count) break;
    float v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = fw[row * 128 + lane + 32 * r];
    w4a4d_fwht128(v, lane);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int col = lane + 32 * r;
      C[(size_t)(brow + row) * (size_t)N + nt * 128 + col] = w4a4_bf16_rn(v[r] * SVH[nt * 128 + col]);
    }
  }
}

template <int S>
static void r4d_w4a4d_launch(dim3 grid, const float* svh, const unsigned* a4, const float* sa,
                             unsigned short* c, float* ws, unsigned* tk, int M, int K, int N,
                             int sa_stride, hipStream_t stream, const unsigned* wq,
                             const unsigned* wsz) {
  hipLaunchKernelGGL((r4d_gemm_w4a4_decode_kernel<S>), grid, dim3(128, 1, 1), 8704, stream, wq, wsz,
                     svh, a4, sa, c, ws, tk, M, K, N, sa_stride);
}

// THE instantiation table: S in {1, 2, 4, 8, 16}; the host check validates the same set.
static bool r4d_w4a4d_dispatch(int S, dim3 grid, const float* svh, const unsigned* a4, const float* sa,
                               unsigned short* c, float* ws, unsigned* tk, int M, int K, int N,
                               int sa_stride, hipStream_t stream, const unsigned* wq,
                               const unsigned* wsz) {
  switch (S) {
    case 1: r4d_w4a4d_launch<1>(grid, svh, a4, sa, c, ws, tk, M, K, N, sa_stride, stream, wq, wsz); return true;
    case 2: r4d_w4a4d_launch<2>(grid, svh, a4, sa, c, ws, tk, M, K, N, sa_stride, stream, wq, wsz); return true;
    case 4: r4d_w4a4d_launch<4>(grid, svh, a4, sa, c, ws, tk, M, K, N, sa_stride, stream, wq, wsz); return true;
    case 8: r4d_w4a4d_launch<8>(grid, svh, a4, sa, c, ws, tk, M, K, N, sa_stride, stream, wq, wsz); return true;
    case 16: r4d_w4a4d_launch<16>(grid, svh, a4, sa, c, ws, tk, M, K, N, sa_stride, stream, wq, wsz); return true;
    default: return false;
  }
}

void r4d_gemm_w4a4_decode(int64_t wq, int64_t wsz, int64_t svh, int64_t a4, int64_t sa, int64_t c,
                         int64_t ws, int64_t tickets, int M, int K, int N, int sa_stride,
                         int64_t stream) {
  if (M <= 0) return;   // the MoE decode's convention: nothing to do, success
  if (const char* why = r4d_gemm_w4a4_decode_check(M, K, N)) r4d_w4a4_fail(why);
  if (!wq || !wsz || !svh || !a4 || !sa || !c || !ws || !tickets) r4d_w4a4_fail("null buffer");
  if (sa_stride < M) r4d_w4a4_fail("sa_stride must cover the M rows");
  const int S = r4d_w4a4d_pick_splits(M, K, N);
  // ws: S x R x (N/128) x 16 x 128 fp32 partials (r4d_gemm_w4a4_decode_ws_bytes); tickets: one u32
  // per (row block, 128-col tile) (r4d_gemm_w4a4_decode_tickets_bytes), zero before the call -- the
  // last split per tile resets its ticket, so a launch that completes leaves them zero again.
  // 512 B of per-wave sa / qa_sum slots + the finish's 16 x 128 fp32 staging.
  const dim3 grid((unsigned)(N / 128), (unsigned)S, (unsigned)((M + 15) / 16));
  if (!r4d_w4a4d_dispatch(S, grid, (const float*)svh, (const unsigned*)a4, (const float*)sa,
                          (unsigned short*)c, (float*)ws, (unsigned*)tickets, M, K, N, sa_stride,
                          (hipStream_t)stream, (const unsigned*)wq, (const unsigned*)wsz))
    r4d_w4a4_fail("configuration not instantiated");
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) r4d_w4a4_fail(std::string("decode launch failed: ") + hipGetErrorString(e));
}
#endif  // !W4A4_EMU