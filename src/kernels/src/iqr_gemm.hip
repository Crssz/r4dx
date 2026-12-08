// iqr_gemm.hip -- IQR weights (docs/qwen4moe-iqr.md): the activation FWHT128 and the computed-trellis ("mad") expert
// GEMV / grouped GEMM. ABI and numerics: include/r4dx/kernels/iqr_gemm.h.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include "r4dx/kernels/iqr_gemm.h"
#include "r4dx/kernels/kernels.h"  // r4dx_kernel_launch_counter_add
#include "r4d_gdn_wmma.h"          // rowGo, v8f

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

constexpr int kWave = 32;
constexpr unsigned kMadA = 0xB5297Bu;
constexpr unsigned kMadB = 0x2545F491u;

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));
typedef float float4v __attribute__((ext_vector_type(4)));

[[noreturn]] void Fail(const char* who, const std::string& what) { throw std::runtime_error(std::string(who) + ": " + what); }

void CheckLaunch(const char* who) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) Fail(who, std::string("launch failed: ") + hipGetErrorString(err));
  r4dx_kernel_launch_counter_add(1);
}

__device__ __forceinline__ unsigned short f2bf_rne(float f) {
  const unsigned u = __float_as_uint(f);
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// ---- rot128 -------------------------------------------------------------------------------------------------------
// One wave per (row, 128-block); lane l holds elements 4l .. 4l + 3. Stages h = 1, 2 in the lane, h = 4 .. 64 across
// lanes (partner lane l ^ (h / 4)); the lower index computes a + b, the upper a - b (a = lower's value).
// y2 != nullptr (kF32 false only): also the f32 values before rounding, i.e. rot128_kernel<true>'s output.
template <bool kF32>
__global__ __launch_bounds__(256) void rot128_kernel(const unsigned short* __restrict__ x, void* __restrict__ y,
                                                     int64_t items, int64_t K, float* __restrict__ y2 = nullptr) {
  const int lane = threadIdx.x % kWave;
  const int64_t item = (int64_t)blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (item >= items) return;
  const int64_t nb = K / 128;
  const int64_t m = item / nb, b = item % nb;
  const int64_t base = m * K + b * 128 + 4 * lane;
  const uint2 raw = *reinterpret_cast<const uint2*>(x + base);
  float v[4];
  v[0] = __uint_as_float(raw.x << 16);
  v[1] = __uint_as_float(raw.x & 0xffff0000u);
  v[2] = __uint_as_float(raw.y << 16);
  v[3] = __uint_as_float(raw.y & 0xffff0000u);
  {  // h = 1
    const float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
    v[0] = a0 + b0; v[1] = a0 - b0; v[2] = a1 + b1; v[3] = a1 - b1;
  }
  {  // h = 2
    const float a0 = v[0], a1 = v[1], b0 = v[2], b1 = v[3];
    v[0] = a0 + b0; v[1] = a1 + b1; v[2] = a0 - b0; v[3] = a1 - b1;
  }
#pragma unroll
  for (int s = 1; s <= 16; s <<= 1) {
    const bool upper = (lane & s) != 0;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float o = __shfl_xor(v[q], s, kWave);
      v[q] = upper ? (o - v[q]) : (v[q] + o);
    }
  }
  if (kF32) {
    float4v out = {v[0], v[1], v[2], v[3]};
    *reinterpret_cast<float4v*>(static_cast<float*>(y) + base) = out;
  } else {
    uint2 out;
    out.x = (unsigned)f2bf_rne(v[0]) | ((unsigned)f2bf_rne(v[1]) << 16);
    out.y = (unsigned)f2bf_rne(v[2]) | ((unsigned)f2bf_rne(v[3]) << 16);
    *reinterpret_cast<uint2*>(static_cast<unsigned short*>(y) + base) = out;
    if (y2 != nullptr) {
      float4v o2 = {v[0], v[1], v[2], v[3]};
      *reinterpret_cast<float4v*>(y2 + base) = o2;
    }
  }
}

template <bool kF32>
void LaunchRot(int64_t x, int64_t y, int64_t M, int64_t K, int64_t stream, const char* who, int64_t y2 = 0) {
  if (M < 0 || K <= 0 || K % 128 != 0) Fail(who, "need K % 128 == 0 and M >= 0");
  if (M == 0) return;
  if (!x || !y) Fail(who, "null pointer");
  const int64_t items = M * (K / 128);
  const int per_block = 8;
  dim3 grid((unsigned)((items + per_block - 1) / per_block)), block(per_block * kWave);
  hipLaunchKernelGGL((rot128_kernel<kF32>), grid, block, 0, (hipStream_t)stream, (const unsigned short*)x, (void*)y,
                     items, K, (float*)y2);
  CheckLaunch(who);
}

// kF32: rot_out is f32 (rot128_kernel<true>'s output on the bf16 activation), else bf16.
template <bool kF32>
__global__ __launch_bounds__(256) void silu_mul_rot128_kernel(const unsigned short* __restrict__ gu,
                                                              unsigned short* __restrict__ act_out,
                                                              void* __restrict__ rot_out, int64_t items,
                                                              int64_t I) {
  const int lane = threadIdx.x % kWave;
  const int64_t item = (int64_t)blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (item >= items) return;
  const int64_t nb = I / 128;
  const int64_t m = item / nb, b = item % nb;
  const int64_t gu_base = m * (2 * I) + b * 128 + 4 * lane;
  const int64_t out_base = m * I + b * 128 + 4 * lane;
  const uint2 g_raw = *reinterpret_cast<const uint2*>(gu + gu_base);
  const uint2 u_raw = *reinterpret_cast<const uint2*>(gu + gu_base + I);
  const float g[4] = {__uint_as_float(g_raw.x << 16), __uint_as_float(g_raw.x & 0xffff0000u),
                      __uint_as_float(g_raw.y << 16), __uint_as_float(g_raw.y & 0xffff0000u)};
  const float u[4] = {__uint_as_float(u_raw.x << 16), __uint_as_float(u_raw.x & 0xffff0000u),
                      __uint_as_float(u_raw.y << 16), __uint_as_float(u_raw.y & 0xffff0000u)};
  unsigned short a_bits[4];
  float v[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float s = g[q] / (1.0f + expf(-g[q]));
    const float s_bf = __uint_as_float(static_cast<unsigned>(f2bf_rne(s)) << 16);
    a_bits[q] = f2bf_rne(s_bf * u[q]);
    v[q] = __uint_as_float(static_cast<unsigned>(a_bits[q]) << 16);
  }
  if (act_out != nullptr) {
    uint2 a_out;
    a_out.x = static_cast<unsigned>(a_bits[0]) | (static_cast<unsigned>(a_bits[1]) << 16);
    a_out.y = static_cast<unsigned>(a_bits[2]) | (static_cast<unsigned>(a_bits[3]) << 16);
    *reinterpret_cast<uint2*>(act_out + out_base) = a_out;
  }
  {  // h = 1
    const float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
    v[0] = a0 + b0; v[1] = a0 - b0; v[2] = a1 + b1; v[3] = a1 - b1;
  }
  {  // h = 2
    const float a0 = v[0], a1 = v[1], b0 = v[2], b1 = v[3];
    v[0] = a0 + b0; v[1] = a1 + b1; v[2] = a0 - b0; v[3] = a1 - b1;
  }
#pragma unroll
  for (int s = 1; s <= 16; s <<= 1) {
    const bool upper = (lane & s) != 0;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float o = __shfl_xor(v[q], s, kWave);
      v[q] = upper ? (o - v[q]) : (v[q] + o);
    }
  }
  if (kF32) {
    float4v o = {v[0], v[1], v[2], v[3]};
    *reinterpret_cast<float4v*>(static_cast<float*>(rot_out) + out_base) = o;
    return;
  }
  uint2 r_out;
  r_out.x = static_cast<unsigned>(f2bf_rne(v[0])) | (static_cast<unsigned>(f2bf_rne(v[1])) << 16);
  r_out.y = static_cast<unsigned>(f2bf_rne(v[2])) | (static_cast<unsigned>(f2bf_rne(v[3])) << 16);
  *reinterpret_cast<uint2*>(static_cast<unsigned short*>(rot_out) + out_base) = r_out;
}

template <bool kF32>
void LaunchSiluRot(int64_t gu, int64_t act_out, int64_t rot_out, int64_t M, int64_t I, int64_t stream, const char* who) {
  if (M < 0 || I <= 0 || I % 128 != 0) Fail(who, "need I % 128 == 0 and M >= 0");
  if (M == 0) return;
  if (!gu || !rot_out) Fail(who, "null pointer");
  const int64_t items = M * (I / 128);
  const int per_block = 8;
  dim3 grid((unsigned)((items + per_block - 1) / per_block)), block(per_block * kWave);
  hipLaunchKernelGGL((silu_mul_rot128_kernel<kF32>), grid, block, 0, (hipStream_t)stream, (const unsigned short*)gu,
                     (unsigned short*)act_out, (void*)rot_out, items, I);
  CheckLaunch(who);
}


// ---- iqrmad value ---------------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned mad_bytesum(unsigned st) {
  const unsigned h = (st * kMadA + kMadB) & 0x3F3F3F3Fu;  // st < 2^16: the low 32 bits of the 24x24 product
  return __builtin_amdgcn_udot4(h, 0x01010101u, 0u, false);  // the 4 bytes' sum (v_dot4_u32_u8, full rate)
}
// state of row i (0..7) of a chunk from the previous chunk's word and this one's
__device__ __forceinline__ unsigned mad_state(unsigned prev, unsigned cur, int i) {
  return __builtin_amdgcn_alignbit(prev, cur, (unsigned)(4 * (7 - i))) & 0xFFFFu;
}

// ---- grouped / dense GEMV ----------------------------------------------------------------------------------------------
// Block = one 128-row run of one pair; wave b = the run's 128-column block b (blockDim = 32 * K / 128). Per chunk of
// 8 rows the lane's 8 partials (its 4 columns) are reduced across the wave by a transposed butterfly (xor 16, 8, 4 move
// halves; xor 2, 1 sum), leaving row 4 b4 + 2 b3 + b2 of the chunk in lanes with bits 1..0 clear. Then a fixed-order
// sum over the blocks per row.
// S waves per block (blockDim = 32 * S * K / 128): wave part p of block b takes chunks [16 p / S, 16 (p + 1) / S) and
// also loads the chunk before them (chunk 0's state starts in chunk 15's word). Every chunk's sum is computed as with
// S = 1, so the result does not depend on S; more waves hide the load and ALU latency of these small launches.
template <int S>
__device__ __forceinline__ void iqrmad_gemv_body(const float* __restrict__ a, const unsigned* __restrict__ codes,
                                                 const float* __restrict__ rs, const float* __restrict__ cf,
                                                 unsigned short* __restrict__ c, int K, int run, float* red,
                                                 float* xsum) {
  constexpr int C = 16 / S;
  const int lane = threadIdx.x % kWave, wv = threadIdx.x / kWave, b = wv / S, part = wv % S;
  const int nkb = K / 128;
  const float4v x = *reinterpret_cast<const float4v*>(a + b * 128 + 4 * lane);
  if (part == 0) {
    float xs = (x[0] + x[1]) + (x[2] + x[3]);
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) xs += __shfl_xor(xs, s, kWave);
    if (lane == 0) xsum[b] = xs;
  }

  // global (not flat) loads: a flat load also counts on the LDS counter, so the LDS stores' waits would wait for it
  typedef __attribute__((address_space(1))) const uint4v GU4;
  GU4* unit = (GU4*)(codes + ((size_t)run * nkb + b) * (16 * 32 * 4));
  const int c0 = part * C;
  uint4v w[C + 1];  // w[0] = chunk c0 - 1 (mod 16), w[1 + j] = chunk c0 + j
  w[0] = unit[((c0 + 15) & 15) * 32 + lane];
#pragma unroll
  for (int j = 0; j < C; j++) w[1 + j] = unit[(c0 + j) * 32 + lane];
#pragma unroll
  for (int j = 0; j < C; j++) {
    const int ch = c0 + j;
    const uint4v pw = w[j];
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float acc = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) acc = fmaf((float)mad_bytesum(mad_state(pw[q], w[j + 1][q], i)), x[q], acc);
      v[i] = acc;
    }
    // transposed butterfly: xor 16 keeps rows 0..3 (bit 4 clear) or 4..7
    {
      const bool up = (lane & 16) != 0;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float send = up ? v[k] : v[k + 4];
        const float keep = up ? v[k + 4] : v[k];
        v[k] = keep + __shfl_xor(send, 16, kWave);
      }
    }
    {
      const bool up = (lane & 8) != 0;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const float send = up ? v[k] : v[k + 2];
        const float keep = up ? v[k + 2] : v[k];
        v[k] = keep + __shfl_xor(send, 8, kWave);
      }
    }
    {
      const bool up = (lane & 4) != 0;
      const float send = up ? v[0] : v[1];
      const float keep = up ? v[1] : v[0];
      v[0] = keep + __shfl_xor(send, 4, kWave);
    }
    v[0] += __shfl_xor(v[0], 2, kWave);
    v[0] += __shfl_xor(v[0], 1, kWave);
    if ((lane & 3) == 0) {
      const int row = 4 * ((lane >> 4) & 1) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1);
      red[b * 128 + ch * 8 + row] = v[0];
    }
  }
  __syncthreads();
  for (int r = threadIdx.x; r < 128; r += blockDim.x) {  // blockDim = 32 * K / 128: 32 threads at K = 128
    float acc = 0.f;
    for (int kb = 0; kb < nkb; kb++) acc = fmaf(cf[kb], fmaf(-126.f, xsum[kb], red[kb * 128 + r]), acc);
    const int n = run * 128 + r;
    c[n] = f2bf_rne(acc * rs[n]);
  }
}

__global__ __launch_bounds__(1024) void iqrmad_gemv_kernel(const float* __restrict__ a, const unsigned* __restrict__ codes,
                                                           const float* __restrict__ rs, const float* __restrict__ cf,
                                                           unsigned short* __restrict__ c, int K) {
  __shared__ float red[32 * 128];
  __shared__ float xsum[32];
  iqrmad_gemv_body<1>(a, codes, rs, cf, c, K, blockIdx.x, red, xsum);
}

template <int S>
__global__ __launch_bounds__(1024) void iqrmad_moe_decode_kernel(const float* __restrict__ a,
                                                                 const uint64_t* __restrict__ codes_ptrs,
                                                                 const uint64_t* __restrict__ rs_ptrs,
                                                                 const uint64_t* __restrict__ cf_ptrs,
                                                                 const int32_t* __restrict__ ids,
                                                                 unsigned short* __restrict__ c, int a_row_group,
                                                                 int n_experts, int K, int N) {
  __shared__ float red[32 * 128];
  __shared__ float xsum[32];
  const int p = blockIdx.z;
  const int e = ids[p];
  if (e < 0 || e >= n_experts) return;
  const unsigned* codes = reinterpret_cast<const unsigned*>(codes_ptrs[e]);
  if (!codes) return;
  iqrmad_gemv_body<S>(a + (size_t)(p / a_row_group) * K, codes, reinterpret_cast<const float*>(rs_ptrs[e]),
                   reinterpret_cast<const float*>(cf_ptrs[e]), c + (size_t)p * N, K, blockIdx.x, red, xsum);
}

void CheckShape(const char* who, int K, int N) {
  if (K <= 0 || N <= 0 || K % 128 != 0 || N % 128 != 0 || K > 4096) Fail(who, "need N % 128 == 0, K % 128 == 0, K <= 4096");
}

// ---- grouped prefill -----------------------------------------------------------------------------------------------------
// Block = (kPfTM-row tile of one expert's sorted rows, 128-row run); 8 waves, wave w = output rows 16 w .. 16 w + 15 of the
// run. Per 128-column block: the 256 threads decode the unit's 128 x 128 values into LDS as f16 (exact integers), then
// each wave runs 8 WMMA k steps (A from global bf16 -> f16 RTZ, B from LDS) into a zeroed block sum, folded with cf.
constexpr int kPfLd = 128 + 8;  // f16 row pitch of the LDS weight tile
constexpr int kPfTM = 64;       // sorted rows per block (4 WMMA row tiles per decoded unit)

__device__ __forceinline__ unsigned bf2_to_h2(unsigned d) {
  const float lo = __uint_as_float(d << 16);
  const float hi = __uint_as_float(d & 0xffff0000u);
  union { decltype(__builtin_amdgcn_cvt_pkrtz(0.f, 0.f)) h; unsigned u; } x;
  x.h = __builtin_amdgcn_cvt_pkrtz(lo, hi);
  return x.u;
}

// Block-parallel tile lookup (blockDim 256, uniform result): thread i takes expert base + i, a wave scan + 8 wave
// totals give each expert's first tile, and the owner of blockIdx.y's tile publishes it. O(E / 256) steps per block
// instead of a serial walk over all E offsets (which cost more than the whole GEMM at K = 256).
__device__ __forceinline__ bool ResolveTile(const int32_t* __restrict__ offsets, int n_experts, int n_pairs, int tile,
                                            int& e_out, int& row_start, int& m_rows) {
  __shared__ int s_wsum[8];
  __shared__ int s_hit[4];  // flag, e, row_start, m_rows
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  if (tid == 0) s_hit[0] = 0;
  int carry = 0;
  for (int base = 0; base < n_experts; base += 256) {
    const int e = base + tid;
    int nt = 0, r0 = 0, r1 = 0;
    if (e < n_experts) {
      r0 = offsets[e];
      r1 = offsets[e + 1];
      nt = r1 > r0 ? (r1 - r0 + kPfTM - 1) / kPfTM : 0;
    }
    int incl = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up(incl, d, 32);
      if (lane >= d) incl += v;
    }
    if (lane == 31) s_wsum[wave] = incl;
    __syncthreads();
    int wpre = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      wpre += w < wave ? s_wsum[w] : 0;
      total += s_wsum[w];
    }
    const int hi = carry + wpre + incl, lo = hi - nt;
    if (nt > 0 && tile >= lo && tile < hi) {
      const int rs = r0 + (tile - lo) * kPfTM;
      s_hit[1] = e;
      s_hit[2] = rs;
      s_hit[3] = (r1 - rs) < kPfTM ? (r1 - rs) : kPfTM;
      s_hit[0] = 1;
    }
    __syncthreads();
    if (s_hit[0]) break;
    carry += total;
  }
  if (!s_hit[0]) return false;
  e_out = s_hit[1];
  row_start = s_hit[2];
  m_rows = s_hit[3];
  return row_start >= 0 && m_rows > 0 && row_start + m_rows <= n_pairs;
}
// One block: one 128-row run of one expert x up to kTM (64) of its sorted rows, so a decoded unit feeds 4 row tiles.
// kBf16 (the outlier experts): the weight is a row-major bf16 [N, K], A stays bf16 (bf16 WMMA: exact products).
template <bool kBf16>
__global__ __launch_bounds__(256) void iqr_moe_prefill_kernel(const unsigned short* __restrict__ A,
                                                              const uint64_t* __restrict__ codes_ptrs,
                                                              const uint64_t* __restrict__ rs_ptrs,
                                                              const uint64_t* __restrict__ cf_ptrs,
                                                              const int32_t* __restrict__ offsets,
                                                              unsigned short* __restrict__ C, int n_pairs,
                                                              int n_experts, int K, int N) {
  constexpr int kSub = kPfTM / 16;
  __shared__ unsigned short wt[128 * kPfLd];  // f16 (mad) or bf16 bits
  int e = -1, row_start = 0, m_rows = 0;
  if (!ResolveTile(offsets, n_experts, n_pairs, (int)blockIdx.y, e, row_start, m_rows)) return;
  if (!codes_ptrs[e]) return;
  const int run = blockIdx.x;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
  const int nkb = K / 128;
  const int nsub = (m_rows + 15) >> 4;
  const unsigned short* Ap = A + (size_t)row_start * K;
  unsigned aoff[kSub];
#pragma unroll
  for (int j = 0; j < kSub; j++) aoff[j] = rowGo((unsigned)K, 16 * j, m_rows - 1, lane);
  v8f acc[kSub];
#pragma unroll
  for (int j = 0; j < kSub; j++) acc[j] = (v8f)(0.f);
  for (int kb = 0; kb < nkb; kb++) {
    __syncthreads();
    if constexpr (kBf16) {
      const unsigned short* W = reinterpret_cast<const unsigned short*>(codes_ptrs[e]) + (size_t)run * 128 * K + kb * 128;
#pragma unroll
      for (int r = 0; r < 8; r++) {  // 128 rows x 16 uint4 (8 bf16 each)
        const int idx = tid + 256 * r, row = idx >> 4, c8 = (idx & 15) * 8;
        const uint4v v = *reinterpret_cast<const uint4v*>(W + (size_t)row * K + c8);
        *reinterpret_cast<uint4v*>(wt + row * kPfLd + c8) = v;
      }
    } else {
      const unsigned* unit = reinterpret_cast<const unsigned*>(codes_ptrs[e]) + ((size_t)run * nkb + kb) * 2048;
      const int col = tid & 127;
      const int ch0 = (tid >> 7) * 8;
      unsigned prev = unit[(((ch0 + 15) & 15) << 7) | col];
#pragma unroll
      for (int c = 0; c < 8; c++) {
        const int ch = ch0 + c;
        const unsigned cur = unit[(ch << 7) | col];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const _Float16 v = (_Float16)((int)mad_bytesum(mad_state(prev, cur, i)) - 126);
          wt[(ch * 8 + i) * kPfLd + col] = __builtin_bit_cast(unsigned short, v);
        }
        prev = cur;
      }
    }
    __syncthreads();
    const unsigned short* brow = wt + (wave * 16 + (lane & 15)) * kPfLd + 4 * (lane >> 4);
    union { unsigned long long q[2]; v8h f; v8bf b; } bf[8];
#pragma unroll
    for (int u = 0; u < 8; u++) {
      bf[u].q[0] = *reinterpret_cast<const unsigned long long*>(brow + 16 * u);
      bf[u].q[1] = *reinterpret_cast<const unsigned long long*>(brow + 16 * u + 8);
    }
    const float f = kBf16 ? 1.f : reinterpret_cast<const float*>(cf_ptrs[e])[kb];
#pragma unroll
    for (int j = 0; j < kSub; j++) {
      if (j >= nsub) break;
      v8f bsum = (v8f)(0.f);
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const unsigned long long* pa = reinterpret_cast<const unsigned long long*>(Ap + aoff[j] + kb * 128 + 16 * u);
        const unsigned long long w0 = pa[0], w1 = pa[2];
        if constexpr (kBf16) {
          union { unsigned long long q[2]; v8bf b; } af;
          af.q[0] = w0;
          af.q[1] = w1;
          bsum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af.b, bf[u].b, bsum);
        } else {
          union { unsigned uu[4]; v8h f; } af;
          af.uu[0] = bf2_to_h2((unsigned)w0);
          af.uu[1] = bf2_to_h2((unsigned)(w0 >> 32));
          af.uu[2] = bf2_to_h2((unsigned)w1);
          af.uu[3] = bf2_to_h2((unsigned)(w1 >> 32));
          bsum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af.f, bf[u].f, bsum);
        }
      }
#pragma unroll
      for (int el = 0; el < 8; el++) acc[j][el] = kBf16 ? acc[j][el] + bsum[el] : fmaf(bsum[el], f, acc[j][el]);
    }
  }
  // D[m][n]: lane l, element el -> n = l & 15 (weight row in the wave's tile), m = 8 (l >> 4) + el (token)
  const int n = run * 128 + wave * 16 + (lane & 15);
  const float s = kBf16 ? 1.f : reinterpret_cast<const float*>(rs_ptrs[e])[n];
#pragma unroll
  for (int j = 0; j < kSub; j++) {
#pragma unroll
    for (int el = 0; el < 8; el++) {
      const int m = 16 * j + 8 * (lane >> 4) + el;
      if (m < m_rows) C[(size_t)(row_start + m) * N + n] = f2bf_rne(acc[j][el] * s);
    }
  }
}

// Rotated w8a16 experts (iq8r): wq in the w8a16 fragment order (docs/w8a16.md 3.2) -- lane l's 16 bytes of (16-row tile,
// 32-K block) ARE the B fragments of the block's two WMMA k steps (j = 0,1: k step 2 kb; j = 2,3: 2 kb + 1) -- so each
// wave loads its tile straight from global. Codes -127..127 are exact in bf16: bf16 WMMA with A as stored (no rounding
// of A), and the (row, 128-K group) f16 scale x 2^-12 folds each group's sum per lane (lane = row in D).
// kDense: one weight (wq_ptrs / ws_ptrs ARE the wq / ws pointers), rows 64 blockIdx.y .. of A[n_pairs = M, K], any
// N % 16 (a wave past N returns). Otherwise the grouped form over expert-sorted rows.
template <bool kDense, int kTM = kPfTM>
__global__ __launch_bounds__(256) void iqrw8_moe_prefill_kernel(const unsigned short* __restrict__ A,
                                                                const uint64_t* __restrict__ wq_ptrs,
                                                                const uint64_t* __restrict__ ws_ptrs,
                                                                const int32_t* __restrict__ offsets,
                                                                unsigned short* __restrict__ C, int n_pairs,
                                                                int n_experts, int K, int N) {
  constexpr int kSub = kTM / 16;
  int e = 0, row_start = 0, m_rows = 0;
  const unsigned char* wq;
  const _Float16* ws;
  if constexpr (kDense) {
    row_start = (int)blockIdx.y * kTM;
    m_rows = n_pairs - row_start < kTM ? n_pairs - row_start : kTM;
    wq = reinterpret_cast<const unsigned char*>(wq_ptrs);
    ws = reinterpret_cast<const _Float16*>(ws_ptrs);
  } else {
    if (!ResolveTile(offsets, n_experts, n_pairs, (int)blockIdx.y, e, row_start, m_rows)) return;
    if (!wq_ptrs[e]) return;
    wq = reinterpret_cast<const unsigned char*>(wq_ptrs[e]);
    ws = reinterpret_cast<const _Float16*>(ws_ptrs[e]);
  }
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
  const int t = blockIdx.x * 8 + wave;  // 16-row tile
  if (t * 16 >= N) return;  // no block-wide sync below
  const int nkb = K / 32, ng = K / 128;
  const int nsub = (m_rows + 15) >> 4;
  const unsigned short* Ap = A + (size_t)row_start * K;
  unsigned aoff[kSub];
#pragma unroll
  for (int j = 0; j < kSub; j++) aoff[j] = rowGo((unsigned)K, 16 * j, m_rows - 1, lane);
  v8f acc[kSub];
#pragma unroll
  for (int j = 0; j < kSub; j++) acc[j] = (v8f)(0.f);
  const uint4v* wt = reinterpret_cast<const uint4v*>(wq + (size_t)t * nkb * 512) + lane;
  for (int g = 0; g < ng; g++) {
    union { unsigned short s[8]; v8bf b; } bf[8];  // k steps u = 0..7 of the group
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4v w = wt[(size_t)(4 * g + q) * 32];
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        const int u = 2 * q + (jj >> 1), half = 4 * (jj & 1);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float v = (float)(int)((w[jj] >> (8 * i)) & 0xFFu) - 128.f;
          bf[u].s[half + i] = (unsigned short)(__float_as_uint(v) >> 16);
        }
      }
    }
    const float sc = (float)ws[((size_t)t * ng + g) * 16 + (lane & 15)] * (1.f / 4096.f);
#pragma unroll
    for (int j = 0; j < kSub; j++) {
      if (j >= nsub) break;
      v8f bsum = (v8f)(0.f);
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const unsigned long long* pa = reinterpret_cast<const unsigned long long*>(Ap + aoff[j] + g * 128 + 16 * u);
        union { unsigned long long q[2]; v8bf b; } af;
        af.q[0] = pa[0];
        af.q[1] = pa[2];
        bsum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af.b, bf[u].b, bsum);
      }
#pragma unroll
      for (int el = 0; el < 8; el++) acc[j][el] = fmaf(bsum[el], sc, acc[j][el]);
    }
  }
  const int n = t * 16 + (lane & 15);
#pragma unroll
  for (int j = 0; j < kSub; j++) {
#pragma unroll
    for (int el = 0; el < 8; el++) {
      const int m = 16 * j + 8 * (lane >> 4) + el;
      if (m < m_rows) C[(size_t)(row_start + m) * N + n] = f2bf_rne(acc[j][el]);
    }
  }
}

int PrefillTiles(int n_pairs, int n_experts) {
  const int bound = (n_pairs + kPfTM - 1) / kPfTM + n_experts;
  return n_pairs < bound ? n_pairs : bound;
}

}  // namespace

extern "C" {

void r4dx_iqr_rot128_bf16(int64_t x_bf16, int64_t y_bf16, int64_t M, int64_t K, int64_t stream) {
  LaunchRot<false>(x_bf16, y_bf16, M, K, stream, "r4dx_iqr_rot128_bf16");
}

void r4dx_iqr_rot128_dual(int64_t x_bf16, int64_t y_bf16, int64_t y_f32, int64_t M, int64_t K, int64_t stream) {
  if (!y_f32) Fail("r4dx_iqr_rot128_dual", "null pointer");
  LaunchRot<false>(x_bf16, y_bf16, M, K, stream, "r4dx_iqr_rot128_dual", y_f32);
}

void r4dx_iqr_rot128_f32(int64_t x_bf16, int64_t y_f32, int64_t M, int64_t K, int64_t stream) {
  LaunchRot<true>(x_bf16, y_f32, M, K, stream, "r4dx_iqr_rot128_f32");
}

void r4dx_iqrmad_gemv(int64_t a_f32, int64_t codes, int64_t rs, int64_t cf, int64_t c_bf16, int K, int N,
                      int64_t stream) {
  const char* who = "r4dx_iqrmad_gemv";
  CheckShape(who, K, N);
  if (!a_f32 || !codes || !rs || !cf || !c_bf16) Fail(who, "null pointer");
  dim3 grid(N / 128), block(32 * (K / 128));
  hipLaunchKernelGGL(iqrmad_gemv_kernel, grid, block, 0, (hipStream_t)stream, (const float*)a_f32,
                     (const unsigned*)codes, (const float*)rs, (const float*)cf, (unsigned short*)c_bf16, K);
  CheckLaunch(who);
}

void r4dx_iqrmad_moe_decode(int64_t a_f32, int64_t codes_ptrs, int64_t rs_ptrs, int64_t cf_ptrs, int64_t ids,
                            int64_t c_bf16, int n_pairs, int a_row_group, int n_experts, int K, int N,
                            int64_t stream) {
  const char* who = "r4dx_iqrmad_moe_decode";
  CheckShape(who, K, N);
  if (n_pairs < 1 || n_pairs > 65535 || a_row_group < 1 || n_pairs % a_row_group != 0 || n_experts < 1)
    Fail(who, "bad pair geometry");
  if (!a_f32 || !codes_ptrs || !rs_ptrs || !cf_ptrs || !ids || !c_bf16) Fail(who, "null pointer");
  // waves per 128 x 128 unit: as many as fit 1024 threads, at most 4 (bit-identical for every choice; see the body)
  static const int max_split = [] {
    const char* e = std::getenv("R4DX_IQR_MAD_SPLIT");  // 1 = the old one-wave-per-unit launch
    const int v = e != nullptr ? std::atoi(e) : 4;
    return v >= 4 ? 4 : v >= 2 ? 2 : 1;
  }();
  const int nkb = K / 128;
  const int split = (max_split >= 4 && nkb * 4 <= 32) ? 4 : (max_split >= 2 && nkb * 2 <= 32) ? 2 : 1;
  dim3 grid(N / 128, 1, n_pairs), block(32 * nkb * split);
  const auto kern = split == 4 ? iqrmad_moe_decode_kernel<4> : split == 2 ? iqrmad_moe_decode_kernel<2> : iqrmad_moe_decode_kernel<1>;
  hipLaunchKernelGGL(kern, grid, block, 0, (hipStream_t)stream, (const float*)a_f32,
                     (const uint64_t*)codes_ptrs, (const uint64_t*)rs_ptrs, (const uint64_t*)cf_ptrs,
                     (const int32_t*)ids, (unsigned short*)c_bf16, a_row_group, n_experts, K, N);
  CheckLaunch(who);
}

void r4dx_iqrmad_moe_prefill(int64_t a_bf16, int64_t codes_ptrs, int64_t rs_ptrs, int64_t cf_ptrs,
                             int64_t expert_offsets, int64_t c_bf16, int n_pairs, int n_experts, int K, int N,
                             int64_t stream) {
  const char* who = "r4dx_iqrmad_moe_prefill";
  CheckShape(who, K, N);
  if (n_pairs < 1 || n_experts < 1) Fail(who, "bad pair geometry");
  if (!a_bf16 || !codes_ptrs || !rs_ptrs || !cf_ptrs || !expert_offsets || !c_bf16) Fail(who, "null pointer");
  dim3 grid(N / 128, PrefillTiles(n_pairs, n_experts)), block(256);
  hipLaunchKernelGGL(iqr_moe_prefill_kernel<false>, grid, block, 0, (hipStream_t)stream, (const unsigned short*)a_bf16,
                     (const uint64_t*)codes_ptrs, (const uint64_t*)rs_ptrs, (const uint64_t*)cf_ptrs,
                     (const int32_t*)expert_offsets, (unsigned short*)c_bf16, n_pairs, n_experts, K, N);
  CheckLaunch(who);
}

void r4dx_iqr_bf16_moe_prefill(int64_t a_bf16, int64_t w_ptrs, int64_t expert_offsets, int64_t c_bf16, int n_pairs,
                               int n_experts, int K, int N, int64_t stream) {
  const char* who = "r4dx_iqr_bf16_moe_prefill";
  CheckShape(who, K, N);
  if (n_pairs < 1 || n_experts < 1) Fail(who, "bad pair geometry");
  if (!a_bf16 || !w_ptrs || !expert_offsets || !c_bf16) Fail(who, "null pointer");
  dim3 grid(N / 128, PrefillTiles(n_pairs, n_experts)), block(256);
  hipLaunchKernelGGL(iqr_moe_prefill_kernel<true>, grid, block, 0, (hipStream_t)stream, (const unsigned short*)a_bf16,
                     (const uint64_t*)w_ptrs, (const uint64_t*)nullptr, (const uint64_t*)nullptr,
                     (const int32_t*)expert_offsets, (unsigned short*)c_bf16, n_pairs, n_experts, K, N);
  CheckLaunch(who);
}

void r4dx_iqr_w8_moe_prefill(int64_t a_bf16, int64_t wq_ptrs, int64_t ws_ptrs, int64_t expert_offsets, int64_t c_bf16,
                             int n_pairs, int n_experts, int K, int N, int64_t stream) {
  const char* who = "r4dx_iqr_w8_moe_prefill";
  CheckShape(who, K, N);
  if (n_pairs < 1 || n_experts < 1) Fail(who, "bad pair geometry");
  if (!a_bf16 || !wq_ptrs || !ws_ptrs || !expert_offsets || !c_bf16) Fail(who, "null pointer");
  dim3 grid(N / 128, PrefillTiles(n_pairs, n_experts)), block(256);
  hipLaunchKernelGGL(iqrw8_moe_prefill_kernel<false>, grid, block, 0, (hipStream_t)stream, (const unsigned short*)a_bf16,
                     (const uint64_t*)wq_ptrs, (const uint64_t*)ws_ptrs, (const int32_t*)expert_offsets,
                     (unsigned short*)c_bf16, n_pairs, n_experts, K, N);
  CheckLaunch(who);
}

void r4dx_iqr_w8_gemm(int64_t a_bf16, int64_t wq, int64_t ws, int64_t c_bf16, int M, int K, int N, int64_t stream) {
  const char* who = "r4dx_iqr_w8_gemm";
  if (M < 1 || K < 128 || K % 128 != 0 || N < 16 || N % 16 != 0) Fail(who, "need M >= 1, K % 128 == 0, N % 16 == 0");
  if (!a_bf16 || !wq || !ws || !c_bf16) Fail(who, "null pointer");
  if (M >= 128) {
    dim3 grid((N + 127) / 128, (M + 127) / 128), block(256);
    hipLaunchKernelGGL((iqrw8_moe_prefill_kernel<true, 128>), grid, block, 0, (hipStream_t)stream,
                       (const unsigned short*)a_bf16, (const uint64_t*)wq, (const uint64_t*)ws,
                       (const int32_t*)nullptr, (unsigned short*)c_bf16, M, 1, K, N);
  } else {
    dim3 grid((N + 127) / 128, (M + kPfTM - 1) / kPfTM), block(256);
    hipLaunchKernelGGL((iqrw8_moe_prefill_kernel<true, kPfTM>), grid, block, 0, (hipStream_t)stream,
                       (const unsigned short*)a_bf16, (const uint64_t*)wq, (const uint64_t*)ws,
                       (const int32_t*)nullptr, (unsigned short*)c_bf16, M, 1, K, N);
  }
  CheckLaunch(who);
}

void r4dx_iqr_silu_mul_rot128_bf16(int64_t gu, int64_t act_out, int64_t rot_out, int64_t M, int64_t I, int64_t stream) {
  LaunchSiluRot<false>(gu, act_out, rot_out, M, I, stream, "r4dx_iqr_silu_mul_rot128_bf16");
}

void r4dx_iqr_silu_mul_rot128_f32(int64_t gu, int64_t act_out, int64_t rot_out, int64_t M, int64_t I, int64_t stream) {
  LaunchSiluRot<true>(gu, act_out, rot_out, M, I, stream, "r4dx_iqr_silu_mul_rot128_f32");
}

}  // extern "C"
