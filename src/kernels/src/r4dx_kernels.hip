// r4dx_kernels.hip -- every r4dx-owned device kernel (docs/architecture.md "Own kernels"),
// compiled as one hipcc translation unit (mirrors third_party/CMakeLists.txt's per-unit recipe
// for r4d_core; see docs/build-windows.md). One row per workgroup for the row-reduction kernels
// (rmsnorm and its fused residual form).
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "r4d.h"  // third_party/libr4d: r4d_dflash_conv_t2_g16_bf16 (the DFlash2 conv wrapper below)
#include "r4dx/core/decode_legacy.hpp"  // R4DX_DECODE_LEGACY=argmax (the one-workgroup argmax)
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/hadamard_device.h"  // FwhtLds for r4dx_silu_mul_hadamard_bf16
#include "r4dx/kernels/kernels.h"

using r4dx::core::FloatToFp8E4M3;  // the fp8 KV cache write
using r4dx::core::FloatToF16;

namespace {

constexpr int kThreads = 256;

// Kernel launch counter (docs/r9700.md P2/task item 4) -- see kernels.h's doc comment. Atomic
// (docs/tp.md 2.7): under tensor parallelism two rank threads launch r4dx kernels at the same time
// in one process, and a plain `++` from both would be a data race. Relaxed is enough -- the counter
// orders nothing, it only counts; at TP=1 one relaxed fetch_add per launch is the whole cost.
std::atomic<int64_t> g_launch_count{0};
inline void CountLaunches(int64_t n) { g_launch_count.fetch_add(n, std::memory_order_relaxed); }

__device__ __forceinline__ float Sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- P6 vectorized-load helpers (docs/r9700.md P6, C24) ---------------------------------------
// gfx1201 has no v_cvt_pk_bf16_f32 (C24); packing two bf16 halves into one dword is done by hand.
// Unlike third_party/libr4d/r4d_gdn_wmma.h's f2bf2 (round-half-away, 2 adds + v_perm_b32), this
// pack keeps each half going through the SAME __float2bfloat16 (RTNE) the pre-P6 scalar kernels
// used, so the elementwise kernels/passes below (silu_mul, residual_rmsnorm's residual-add half)
// stay bit-exact against the pre-P6 golden (tests/kernels/test_kernel_bandwidth.cpp) -- the actual
// P6 win here is fewer, wider (16-byte) load/store instructions, not a cheaper convert. A
// round-half-away pack would be a legitimate ALU-cost win for the reduction-only outputs
// (rmsnorm's own output, residual_rmsnorm's normed output -- see that test's "Tolerance policy"
// header comment for why those are allowed to move by a last bf16 ulp already), but was not worth
// the extra code path for this pass; unpack/pack below is branch-free and inlines to a handful of
// VALU ops either way.
// NOTE: __hip_bfloat16's own `(unsigned short)` constructor and `operator unsigned short()`
// (amd_hip_bf16.h:187, 258) are VALUE conversions (static_cast<__bf16>(val), i.e. "the bf16
// nearest to the integer value val"), not bit reinterpretation -- using them here silently
// produces garbage (confirmed: an earlier version of this helper used them and every element
// differed from the pre-P6 golden). __ushort_as_bfloat16/__bfloat16_as_ushort
// (amd_hip_bf16.h:487, 618) are the bit-preserving pair, which is what packing/unpacking a raw
// bf16 payload out of a loaded dword needs.
__device__ __forceinline__ void UnpackBf16x2(unsigned dw, __hip_bfloat16* lo, __hip_bfloat16* hi) {
  *lo = __ushort_as_bfloat16(static_cast<unsigned short>(dw & 0xFFFFu));
  *hi = __ushort_as_bfloat16(static_cast<unsigned short>(dw >> 16));
}
__device__ __forceinline__ unsigned PackBf16x2(__hip_bfloat16 lo, __hip_bfloat16 hi) {
  const unsigned lo16 = __bfloat16_as_ushort(lo);
  const unsigned hi16 = __bfloat16_as_ushort(hi);
  return (hi16 << 16) | lo16;
}

__device__ __forceinline__ float BlockReduceSum(float v) {
  __shared__ float red[kThreads / 32];
  for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float out = 0.0f;
  if (threadIdx.x < (blockDim.x + 31) / 32) out = red[threadIdx.x];
  if (threadIdx.x < 32) {
    for (int o = 16; o; o >>= 1) out += __shfl_xor(out, o, 32);
  }
  __shared__ float total;
  if (threadIdx.x == 0) total = out;
  __syncthreads();
  return total;
}

// ---- fused activation-cast epilogue (docs/r9700.md R2/P2) --------------------------------------
// Applied AFTER a producer kernel has fully written its bf16 output row to global memory (caller
// must __syncthreads() first: see call sites below), re-reading that row and running the IDENTICAL
// algorithm the corresponding standalone kernel uses, so the result is byte-identical to running
// that kernel separately on the same bf16 values (verified: tests/kernels/test_fused_quant.cpp).
// row_bf16: this row's just-written bf16 output, [K] contiguous. epilogue: an r4dx_epilogue value
// (kernels.h). epilogue_out: destination row, [K] contiguous, f16 (uint16_t).
__device__ __forceinline__ void ApplyEpilogueRow(const __hip_bfloat16* __restrict__ row_bf16,
                                                   int epilogue, void* __restrict__ epilogue_out,
                                                   int64_t K) {
  if (epilogue == r4dx_epilogue_none) {
    return;
  } else if (epilogue == r4dx_epilogue_f16) {
    // Elementwise, no reduction -- byte-identical to r4dx_model_cast_bf16_to_f16's
    // CastBf16ToF16Kernel (src/model/kernels/model_kernels.hip), which calls the same
    // FloatToF16(Bf16ToFloat(v)) helper pair on the same bf16 value.
    uint16_t* __restrict__ out16 = reinterpret_cast<uint16_t*>(epilogue_out);
    for (int64_t i = threadIdx.x; i < K; i += kThreads) {
      out16[i] = FloatToF16(__bfloat162float(row_bf16[i]));
    }
  }
}

// Refuses any epilogue value this file does not know (docs/trellis-kernel.md 5.3): an unknown value
// would reach ApplyEpilogueRow, which silently writes nothing for it and leaves the caller's
// pre-cast buffer uninitialized. The retired fp8 (2) and int8 (3) values land here too.
void CheckEpiloguePrecondition(int epilogue) {
  if (epilogue != r4dx_epilogue_none && epilogue != r4dx_epilogue_f16) {
    throw std::runtime_error("r4dx epilogue: unknown r4dx_epilogue value " +
                             std::to_string(epilogue));
  }
}

// ---- rmsnorm ----------------------------------------------------------------------------------
// P6 (docs/r9700.md task item 1-2): grid stays dim3(rows) -- a single ~10-35 KB row is far below
// what 64 CUs need to be bandwidth-bound (docs/r9700.md's own "honest goal is latency at 1 row"),
// and kThreads=256 already gives 8 waves/block, the task's other sanctioned fallback -- but every
// load/store below is now a 16-byte uint4 (8x bf16) instead of a 2-byte scalar, cutting the
// per-thread loop trip count (and therefore issued memory instructions) 8x. Falls back to the
// original scalar loop, bit-for-bit, whenever `hidden` is not a multiple of 8 or any pointer is
// not 16-byte aligned; every real caller's buffers are hipMalloc'd (>=256 B aligned) at hidden in
// {5120, 6144, 17408}, all multiples of 8 and with a 16-byte-aligned row stride, so the fallback
// is for correctness/generality, not expected to fire on the hot path.
// __restrict__ contract note (review finding, 2026-09-20): src/model/attention/
// attention_layer.hpp's qk_norm call site passes x==out (in-place, q->q / k->k) despite `x`/`out`
// both being declared __restrict__ here. This is formally UB per the C/C++ standard, but safe
// under this kernel's actual structure: every thread's own read of x[i] (the sum-of-squares
// grid-stride loop) happens strictly before that SAME thread's own write to out[i] (the second
// grid-stride loop), AND every thread's read completes before any thread's write, because
// BlockReduceSum's own __syncthreads() sits exactly at that boundary -- so no read can ever
// observe a value a write already clobbered. If this kernel is ever restructured (e.g. merged into
// one pass, or the barrier moved), that invariant must be re-verified before an in-place caller is
// safe again -- tests/kernels/test_rmsnorm.cpp's CheckInPlaceAliasing exercises exactly this case
// and would need to keep passing. Not removing __restrict__ itself: it is what makes the
// vectorized (uint4) loads/stores above legal in the non-aliased (out-of-place) call sites, which
// are the overwhelming majority.
__global__ __launch_bounds__(kThreads) void RmsNormKernel(const __hip_bfloat16* __restrict__ x,
                                                            const __hip_bfloat16* __restrict__ w,
                                                            __hip_bfloat16* __restrict__ out,
                                                            int64_t hidden, float eps, int epilogue,
                                                            void* __restrict__ epilogue_out) {
  const int64_t row = blockIdx.x;
  const __hip_bfloat16* xr = x + row * hidden;
  __hip_bfloat16* outr = out + row * hidden;

  const bool vec_ok = (hidden % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(xr) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(w) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(outr) % 16 == 0);

  float ss = 0.0f;
  if (vec_ok) {
    const uint4* __restrict__ xr4 = reinterpret_cast<const uint4*>(xr);
    const int64_t n4 = hidden >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      const uint4 c = xr4[i];
      const unsigned dw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __hip_bfloat16 lo, hi;
        UnpackBf16x2(dw[j], &lo, &hi);
        const float fl = __bfloat162float(lo), fh = __bfloat162float(hi);
        ss += fl * fl + fh * fh;
      }
    }
  } else {
    for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
      float v = __bfloat162float(xr[i]);
      ss += v * v;
    }
  }
  ss = BlockReduceSum(ss);
  const float rstd = rsqrtf(ss / static_cast<float>(hidden) + eps);

  if (vec_ok) {
    const uint4* __restrict__ xr4 = reinterpret_cast<const uint4*>(xr);
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w);
    uint4* __restrict__ out4 = reinterpret_cast<uint4*>(outr);
    const int64_t n4 = hidden >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      const uint4 xc = xr4[i];
      const uint4 wc = w4[i];
      const unsigned xdw[4] = {xc.x, xc.y, xc.z, xc.w};
      const unsigned wdw[4] = {wc.x, wc.y, wc.z, wc.w};
      unsigned odw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __hip_bfloat16 xlo, xhi, wlo, whi;
        UnpackBf16x2(xdw[j], &xlo, &xhi);
        UnpackBf16x2(wdw[j], &wlo, &whi);
        const float ov_lo = __bfloat162float(xlo) * rstd * (1.0f + __bfloat162float(wlo));
        const float ov_hi = __bfloat162float(xhi) * rstd * (1.0f + __bfloat162float(whi));
        odw[j] = PackBf16x2(__float2bfloat16(ov_lo), __float2bfloat16(ov_hi));
      }
      out4[i] = make_uint4(odw[0], odw[1], odw[2], odw[3]);
    }
  } else {
    for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
      float v = __bfloat162float(xr[i]);
      float wv = 1.0f + __bfloat162float(w[i]);
      outr[i] = __float2bfloat16(v * rstd * wv);
    }
  }

  if (epilogue != r4dx_epilogue_none) {
    __syncthreads();  // every thread's own write to outr[] above must be visible before the
                       // epilogue re-reads it.
    ApplyEpilogueRow(outr, epilogue,
                     static_cast<uint8_t*>(epilogue_out) + static_cast<size_t>(row) * hidden * 2,
                     hidden);
  }
}

// P6 (docs/r9700.md task item 1-2): same grid/vectorization approach as RmsNormKernel above. The
// residual-add pass (out_residual) is a pure per-element a+b -> bf16(RTNE) conversion with no
// cross-thread dependency, so its vectorized form is bit-exact against the pre-P6 scalar kernel
// (tests/kernels/test_kernel_bandwidth.cpp asserts this); the normed pass (out_normed) depends on
// the row's sum-of-squares reduction, whose thread-local partial-sum grouping changes under
// vectorization (float addition is not associative), so it is held to that same test's last-ulp
// tolerance rather than bit-exactness, exactly like RmsNormKernel's own output.
// __restrict__ contract note (review finding, 2026-09-20): gdn_layer.cpp and mlp.cpp both call
// this in place with x==out_residual (`cur, cur`), despite both being declared __restrict__ here.
// Safe under this kernel's actual structure: the grid-stride loop that reads x[i]/residual[i] and
// writes out_residual[i] assigns each index i to exactly ONE thread (i = threadIdx.x, stride
// kThreads), and that thread reads x[i] then writes out_residual[i] in the same loop iteration --
// no other thread ever touches index i, so there is no cross-thread race, and this thread's own
// read strictly precedes its own write. See RmsNormKernel's own identical-purpose comment above
// for the out_normed/w pass, which additionally relies on the explicit __syncthreads() below.
// tests/kernels/test_rmsnorm.cpp's CheckInPlaceAliasing exercises this case; keep it passing if
// this kernel is ever restructured.
__global__ __launch_bounds__(kThreads) void ResidualRmsNormKernel(
    const __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ w, __hip_bfloat16* __restrict__ out_residual,
    __hip_bfloat16* __restrict__ out_normed, int64_t hidden, float eps, int epilogue,
    void* __restrict__ epilogue_out) {
  const int64_t row = blockIdx.x;
  const __hip_bfloat16* xr = x + row * hidden;
  const __hip_bfloat16* rr = residual + row * hidden;
  __hip_bfloat16* orr = out_residual + row * hidden;
  __hip_bfloat16* onr = out_normed + row * hidden;

  const bool vec_ok = (hidden % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(xr) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(rr) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(w) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(orr) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(onr) % 16 == 0);

  // No dynamic shared-memory scratch: each thread's strided elements are its own, so instead of
  // stashing the fp32 sum in an extern __shared__ buffer (which caps `hidden` at 16384 floats on
  // gfx1201's 64 KB LDS and silently fails the launch above that), the norm pass re-reads the
  // bf16 sum just written to out_residual. The extra bf16 round-trip costs well under this
  // kernel's existing tolerance and removes both the hidden-size cap and the occupancy hit from
  // reserving shared memory.
  float ss = 0.0f;
  if (vec_ok) {
    const uint4* __restrict__ xr4 = reinterpret_cast<const uint4*>(xr);
    const uint4* __restrict__ rr4 = reinterpret_cast<const uint4*>(rr);
    uint4* __restrict__ orr4 = reinterpret_cast<uint4*>(orr);
    const int64_t n4 = hidden >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      const uint4 xc = xr4[i];
      const uint4 rc = rr4[i];
      const unsigned xdw[4] = {xc.x, xc.y, xc.z, xc.w};
      const unsigned rdw[4] = {rc.x, rc.y, rc.z, rc.w};
      unsigned odw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __hip_bfloat16 xlo, xhi, rlo, rhi;
        UnpackBf16x2(xdw[j], &xlo, &xhi);
        UnpackBf16x2(rdw[j], &rlo, &rhi);
        const float slo = __bfloat162float(xlo) + __bfloat162float(rlo);
        const float shi = __bfloat162float(xhi) + __bfloat162float(rhi);
        odw[j] = PackBf16x2(__float2bfloat16(slo), __float2bfloat16(shi));
        ss += slo * slo + shi * shi;
      }
      orr4[i] = make_uint4(odw[0], odw[1], odw[2], odw[3]);
    }
  } else {
    for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
      float s = __bfloat162float(xr[i]) + __bfloat162float(rr[i]);
      orr[i] = __float2bfloat16(s);
      ss += s * s;
    }
  }
  __syncthreads();
  ss = BlockReduceSum(ss);
  const float rstd = rsqrtf(ss / static_cast<float>(hidden) + eps);

  if (vec_ok) {
    const uint4* __restrict__ orr4 = reinterpret_cast<const uint4*>(orr);
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w);
    uint4* __restrict__ onr4 = reinterpret_cast<uint4*>(onr);
    const int64_t n4 = hidden >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      const uint4 sc = orr4[i];
      const uint4 wc = w4[i];
      const unsigned sdw[4] = {sc.x, sc.y, sc.z, sc.w};
      const unsigned wdw[4] = {wc.x, wc.y, wc.z, wc.w};
      unsigned odw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __hip_bfloat16 slo, shi, wlo, whi;
        UnpackBf16x2(sdw[j], &slo, &shi);
        UnpackBf16x2(wdw[j], &wlo, &whi);
        const float ov_lo = __bfloat162float(slo) * rstd * (1.0f + __bfloat162float(wlo));
        const float ov_hi = __bfloat162float(shi) * rstd * (1.0f + __bfloat162float(whi));
        odw[j] = PackBf16x2(__float2bfloat16(ov_lo), __float2bfloat16(ov_hi));
      }
      onr4[i] = make_uint4(odw[0], odw[1], odw[2], odw[3]);
    }
  } else {
    for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
      float s = __bfloat162float(orr[i]);
      float wv = 1.0f + __bfloat162float(w[i]);
      onr[i] = __float2bfloat16(s * rstd * wv);
    }
  }

  if (epilogue != r4dx_epilogue_none) {
    __syncthreads();  // see RmsNormKernel's identical comment -- onr[] must be fully visible.
    ApplyEpilogueRow(onr, epilogue,
                     static_cast<uint8_t*>(epilogue_out) + static_cast<size_t>(row) * hidden * 2,
                     hidden);
  }
}

// ---- residual add -------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void ResidualAddKernel(const __hip_bfloat16* __restrict__ a,
                                                                const __hip_bfloat16* __restrict__ b,
                                                                __hip_bfloat16* __restrict__ out,
                                                                int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i < n) {
    out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
  }
}

// ---- silu_mul -----------------------------------------------------------------------------
// One workgroup per row, matching the fused mlp.gate_up layout docs/container-format.md and
// docs/architecture.md mandate: gate_up[row, 0:I) is gate, gate_up[row, I:2I) is up, WITHIN each
// row (row stride `in_row_stride`, ordinarily 2*intermediate but left explicit for any future
// padding). A flat two-pointer call (the previous signature) silently read across row boundaries
// for any rows>1 chunked-prefill call -- see kernels.h.
// P6 (docs/r9700.md task item 1-2): pure elementwise (silu(gate)*up has no cross-thread
// dependency), so the vectorized form below is bit-exact against the pre-P6 scalar kernel
// (tests/kernels/test_kernel_bandwidth.cpp asserts this) -- every half still goes through the
// same __float2bfloat16 (RTNE) convert, just packed 4 dwords (8 elements) at a time instead of
// stored one bf16 at a time. Falls back to the scalar loop, bit-for-bit, when `intermediate` is
// not a multiple of 8 or a pointer is not 16-byte aligned; see RmsNormKernel's comment for why
// that fallback is not expected to fire for this model's real shapes.
__global__ __launch_bounds__(kThreads) void SiluMulKernel(
    const __hip_bfloat16* __restrict__ gate_up, __hip_bfloat16* __restrict__ out,
    int64_t intermediate, int64_t in_row_stride, int epilogue,
    void* __restrict__ epilogue_out) {
  const int64_t row = blockIdx.x;
  const __hip_bfloat16* gu = gate_up + row * in_row_stride;
  __hip_bfloat16* outr = out + row * intermediate;

  const bool vec_ok = (intermediate % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(gu) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(gu + intermediate) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(outr) % 16 == 0);

  if (vec_ok) {
    const uint4* __restrict__ g4 = reinterpret_cast<const uint4*>(gu);
    const uint4* __restrict__ u4 = reinterpret_cast<const uint4*>(gu + intermediate);
    uint4* __restrict__ out4 = reinterpret_cast<uint4*>(outr);
    const int64_t n4 = intermediate >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      const uint4 gc = g4[i];
      const uint4 uc = u4[i];
      const unsigned gdw[4] = {gc.x, gc.y, gc.z, gc.w};
      const unsigned udw[4] = {uc.x, uc.y, uc.z, uc.w};
      unsigned odw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __hip_bfloat16 glo, ghi, ulo, uhi;
        UnpackBf16x2(gdw[j], &glo, &ghi);
        UnpackBf16x2(udw[j], &ulo, &uhi);
        const float gl = __bfloat162float(glo), gh = __bfloat162float(ghi);
        const float ul = __bfloat162float(ulo), uh = __bfloat162float(uhi);
        odw[j] = PackBf16x2(__float2bfloat16(gl * Sigmoid(gl) * ul),
                             __float2bfloat16(gh * Sigmoid(gh) * uh));
      }
      out4[i] = make_uint4(odw[0], odw[1], odw[2], odw[3]);
    }
  } else {
    for (int64_t i = threadIdx.x; i < intermediate; i += kThreads) {
      float g = __bfloat162float(gu[i]);
      float u = __bfloat162float(gu[intermediate + i]);
      outr[i] = __float2bfloat16(g * Sigmoid(g) * u);
    }
  }

  if (epilogue != r4dx_epilogue_none) {
    __syncthreads();  // see RmsNormKernel's identical comment -- outr[] must be fully visible.
    ApplyEpilogueRow(outr, epilogue,
                     static_cast<uint8_t*>(epilogue_out) + static_cast<size_t>(row) * intermediate * 2,
                     intermediate);
  }
}

__global__ __launch_bounds__(kThreads) void SiluMulSplitKernel(
    const __hip_bfloat16* __restrict__ gate, const __hip_bfloat16* __restrict__ up,
    __hip_bfloat16* __restrict__ out, int64_t intermediate) {
  const int64_t row = blockIdx.x;
  const __hip_bfloat16* gr = gate + row * intermediate;
  const __hip_bfloat16* ur = up + row * intermediate;
  __hip_bfloat16* outr = out + row * intermediate;
  const bool vec_ok = (intermediate % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(gr) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(ur) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(outr) % 16 == 0);
  if (vec_ok) {
    const uint4* __restrict__ g4 = reinterpret_cast<const uint4*>(gr);
    const uint4* __restrict__ u4 = reinterpret_cast<const uint4*>(ur);
    uint4* __restrict__ out4 = reinterpret_cast<uint4*>(outr);
    const int64_t n4 = intermediate >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      const uint4 gc = g4[i];
      const uint4 uc = u4[i];
      const unsigned gdw[4] = {gc.x, gc.y, gc.z, gc.w};
      const unsigned udw[4] = {uc.x, uc.y, uc.z, uc.w};
      unsigned odw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __hip_bfloat16 glo, ghi, ulo, uhi;
        UnpackBf16x2(gdw[j], &glo, &ghi);
        UnpackBf16x2(udw[j], &ulo, &uhi);
        const float gl = __bfloat162float(glo), gh = __bfloat162float(ghi);
        const float ul = __bfloat162float(ulo), uh = __bfloat162float(uhi);
        odw[j] = PackBf16x2(__float2bfloat16(gl * Sigmoid(gl) * ul),
                             __float2bfloat16(gh * Sigmoid(gh) * uh));
      }
      out4[i] = make_uint4(odw[0], odw[1], odw[2], odw[3]);
    }
  } else {
    for (int64_t i = threadIdx.x; i < intermediate; i += kThreads) {
      float g = __bfloat162float(gr[i]);
      float u = __bfloat162float(ur[i]);
      outr[i] = __float2bfloat16(g * Sigmoid(g) * u);
    }
  }
}

__global__ __launch_bounds__(kThreads) void CopyBf16Kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  if ((n % 8 == 0) && (reinterpret_cast<uintptr_t>(src) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(dst) % 16 == 0)) {
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    const int64_t n4 = n >> 3;
    for (int64_t i = idx; i < n4; i += stride) d4[i] = s4[i];
  } else {
    for (int64_t i = idx; i < n; i += stride) dst[i] = src[i];
  }
}

__global__ __launch_bounds__(kThreads) void CopyI32Kernel(
    const int32_t* __restrict__ src, int32_t* __restrict__ dst, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t i = idx; i < n; i += stride) dst[i] = src[i];
}

__global__ __launch_bounds__(kThreads) void DflashRingWriteKernel(
    const uint16_t* __restrict__ ik, const uint16_t* __restrict__ iv,
    uint16_t* __restrict__ k_store, uint16_t* __restrict__ v_store,
    int64_t kv_row, int64_t start_pos, int64_t slots) {
  const int64_t r = blockIdx.x;
  const int64_t slot = (start_pos + r) % slots;
  const uint16_t* ks = ik + r * kv_row;
  const uint16_t* vs = iv + r * kv_row;
  uint16_t* kd = k_store + slot * kv_row;
  uint16_t* vd = v_store + slot * kv_row;
  if ((kv_row % 8 == 0) && (reinterpret_cast<uintptr_t>(ks) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(vs) % 16 == 0) && (reinterpret_cast<uintptr_t>(kd) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(vd) % 16 == 0)) {
    const uint4* __restrict__ ks4 = reinterpret_cast<const uint4*>(ks);
    const uint4* __restrict__ vs4 = reinterpret_cast<const uint4*>(vs);
    uint4* __restrict__ kd4 = reinterpret_cast<uint4*>(kd);
    uint4* __restrict__ vd4 = reinterpret_cast<uint4*>(vd);
    const int64_t n4 = kv_row >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      kd4[i] = ks4[i];
      vd4[i] = vs4[i];
    }
  } else {
    for (int64_t i = threadIdx.x; i < kv_row; i += kThreads) {
      kd[i] = ks[i];
      vd[i] = vs[i];
    }
  }
}

// ---- silu_mul, wide grid (kernels.h r4dx_silu_mul_wide_bf16; docs/trellis-kernel.md 10.2) -------
// SiluMulKernel's per-element math and the same vectorized / scalar split, so `out` is
// bit-identical to it, but each workgroup takes one kSiluWideChunk-element slice of a row: grid =
// dim3(rows, ceil(intermediate / kSiluWideChunk)). At decode (rows = 1, intermediate 17408) that is
// 9 workgroups instead of one -- the one-workgroup-per-row shape measured +0.105 ms per token at
// M = 1 against q2ab's per-block silu_mul Hadamard (docs/trellis-kernel.md 10.2). No epilogue.
constexpr int64_t kSiluWideChunk = static_cast<int64_t>(kThreads) * 8;  // one uint4 per thread

__global__ __launch_bounds__(kThreads) void SiluMulWideKernel(
    const __hip_bfloat16* __restrict__ gate_up, __hip_bfloat16* __restrict__ out,
    int64_t intermediate, int64_t in_row_stride) {
  const int64_t row = blockIdx.x;
  const int64_t c0 = static_cast<int64_t>(blockIdx.y) * kSiluWideChunk;
  const int64_t n = intermediate - c0 < kSiluWideChunk ? intermediate - c0 : kSiluWideChunk;
  const __hip_bfloat16* gu = gate_up + row * in_row_stride + c0;
  __hip_bfloat16* outr = out + row * intermediate + c0;

  // The same test as SiluMulKernel's (over the whole row), so every chunk of a row takes the path
  // the one-workgroup kernel would; a chunk start is a multiple of 8 elements, so it keeps the
  // row's 16-byte alignment.
  const __hip_bfloat16* row_gu = gate_up + row * in_row_stride;
  const bool vec_ok = (intermediate % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(row_gu) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(row_gu + intermediate) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(out + row * intermediate) % 16 == 0);
  if (vec_ok) {
    const uint4* __restrict__ g4 = reinterpret_cast<const uint4*>(gu);
    const uint4* __restrict__ u4 = reinterpret_cast<const uint4*>(gu + intermediate);
    uint4* __restrict__ out4 = reinterpret_cast<uint4*>(outr);
    const int64_t n4 = n >> 3;
    for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
      const uint4 gc = g4[i];
      const uint4 uc = u4[i];
      const unsigned gdw[4] = {gc.x, gc.y, gc.z, gc.w};
      const unsigned udw[4] = {uc.x, uc.y, uc.z, uc.w};
      unsigned odw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __hip_bfloat16 glo, ghi, ulo, uhi;
        UnpackBf16x2(gdw[j], &glo, &ghi);
        UnpackBf16x2(udw[j], &ulo, &uhi);
        const float gl = __bfloat162float(glo), gh = __bfloat162float(ghi);
        const float ul = __bfloat162float(ulo), uh = __bfloat162float(uhi);
        odw[j] = PackBf16x2(__float2bfloat16(gl * Sigmoid(gl) * ul),
                             __float2bfloat16(gh * Sigmoid(gh) * uh));
      }
      out4[i] = make_uint4(odw[0], odw[1], odw[2], odw[3]);
    }
  } else {
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
      float g = __bfloat162float(gu[i]);
      float u = __bfloat162float(gu[intermediate + i]);
      outr[i] = __float2bfloat16(g * Sigmoid(g) * u);
    }
  }
}

// ---- silu_mul + blockwise Hadamard (quant2 Q2b, kernels.h r4dx_silu_mul_hadamard_bf16) ----------
// Each element is g*Sigmoid(g)*u*s[k] in fp32 (as SiluMulKernel, minus its bf16 rounding), the same
// FwhtLds butterflies over its block, one multiply by `scale`, one __float2bfloat16.
constexpr int kSiluHadMaxBlock = 1024;  // Hb block limit (LDS floats in the per-block kernel)

// Epilogue none / f16: one workgroup per (row, block), grid = dim3(rows, intermediate / block). At
// decode (rows = 1) that is intermediate/block workgroups instead of SiluMulKernel's one -- the
// parallelism loss linear.cpp's EpilogueForLayout comment measured for a one-workgroup-per-row
// shape does not apply. f16 is elementwise, so it is done per block right here, from the same bf16
// value just stored (byte-identical to ApplyEpilogueRow's f16 branch).
__global__ __launch_bounds__(256) void SiluMulHadamardBlockKernel(
    const __hip_bfloat16* __restrict__ gate_up, __hip_bfloat16* __restrict__ out,
    int64_t intermediate, int64_t in_row_stride, const float* __restrict__ signs, int block,
    int log2_block, float scale, int epilogue, void* __restrict__ epilogue_out) {
  __shared__ float v[kSiluHadMaxBlock];
  const int64_t row = blockIdx.x;
  const int64_t k0 = static_cast<int64_t>(blockIdx.y) * block;
  const __hip_bfloat16* g = gate_up + row * in_row_stride + k0;
  const __hip_bfloat16* u = g + intermediate;
  const float* s = signs + k0;
  for (int i = threadIdx.x; i < block; i += blockDim.x) {
    const float gv = __bfloat162float(g[i]);
    const float uv = __bfloat162float(u[i]);
    v[i] = gv * Sigmoid(gv) * uv * s[i];
  }
  __syncthreads();
  r4dx::kernels::hadamard::FwhtLds(v, block, log2_block);
  __hip_bfloat16* outr = out + row * intermediate + k0;
  uint16_t* out16 = (epilogue == r4dx_epilogue_f16)
                        ? reinterpret_cast<uint16_t*>(epilogue_out) + row * intermediate + k0
                        : nullptr;
  for (int i = threadIdx.x; i < block; i += blockDim.x) {
    const __hip_bfloat16 o = __float2bfloat16(v[i] * scale);
    outr[i] = o;
    if (out16 != nullptr) out16[i] = FloatToF16(__bfloat162float(o));
  }
}

// ---- rope: partial rotary, NeoX half-split, text-only mrope -------------------------------
__global__ void RopePartialMropeKernel(__hip_bfloat16* __restrict__ q,
                                        __hip_bfloat16* __restrict__ k,
                                        const int32_t* __restrict__ pos_ids, int heads_q,
                                        int heads_k, int head_dim, int rotary_dim, float theta) {
  const int64_t t = blockIdx.x;
  const int half = rotary_dim / 2;
  const float pos = static_cast<float>(pos_ids[t]);

  for (int hd = threadIdx.x; hd < half; hd += blockDim.x) {
    const float inv_freq = exp2f(-(2.0f * hd) / static_cast<float>(rotary_dim) * log2f(theta));
    const float angle = pos * inv_freq;
    float c, s;
    // Accurate range-reduced sincos, not the __sincosf() fast-math intrinsic: at
    // max_position_embeddings (262144) the angle can reach ~2.6e5 rad, where __sincosf's
    // approximation error (~1.3e-2) exceeds bf16's own ~4e-3 resolution. The per-(token,
    // frequency-bin) sincos is amortized over 24 q heads + 4 k heads, so the accurate version
    // costs effectively nothing here.
    sincosf(angle, &s, &c);

    __hip_bfloat16* qbase = q + t * static_cast<int64_t>(heads_q) * head_dim;
    for (int h = 0; h < heads_q; ++h) {
      __hip_bfloat16* row = qbase + static_cast<int64_t>(h) * head_dim;
      float x0 = __bfloat162float(row[hd]);
      float x1 = __bfloat162float(row[hd + half]);
      row[hd] = __float2bfloat16(x0 * c - x1 * s);
      row[hd + half] = __float2bfloat16(x1 * c + x0 * s);
    }
    __hip_bfloat16* kbase = k + t * static_cast<int64_t>(heads_k) * head_dim;
    for (int h = 0; h < heads_k; ++h) {
      __hip_bfloat16* row = kbase + static_cast<int64_t>(h) * head_dim;
      float x0 = __bfloat162float(row[hd]);
      float x1 = __bfloat162float(row[hd + half]);
      row[hd] = __float2bfloat16(x0 * c - x1 * s);
      row[hd + half] = __float2bfloat16(x1 * c + x0 * s);
    }
  }
}

// ---- rope: partial rotary, NeoX half-split, 3-axis (t,h,w) mrope ---------------------------
// The multimodal counterpart of RopePartialMropeKernel above: identical arithmetic, identical
// expression order, the only difference being WHICH of the three position streams feeds each
// frequency bin. `pos_ids` is [3, tokens] int32 (t row, then h, then w, each `tokens` long).
//
// The bin -> stream assignment is Qwen3_5TextRotaryEmbedding.recomposition_frequencies, read
// directly from the reference (modeling_qwen3_5.py): starting from an all-temporal table, the
// height stream overwrites bins `slice(1, 3*mrope_section[1], 3)` and the width stream bins
// `slice(2, 3*mrope_section[2], 3)`. That is exactly the predicate below -- NOT a plain `hd % 3`,
// which only coincides with it because [11,11,10] happens to make both slices reach their last
// in-range bin (31 for h, 29 for w). A section vector that did not would diverge, so the bound is
// carried explicitly rather than assumed away.
__global__ void RopePartialMrope3Kernel(__hip_bfloat16* __restrict__ q,
                                         __hip_bfloat16* __restrict__ k,
                                         const int32_t* __restrict__ pos_ids, int tokens,
                                         int heads_q, int heads_k, int head_dim, int rotary_dim,
                                         float theta, int sec_h, int sec_w) {
  const int64_t t = blockIdx.x;
  const int half = rotary_dim / 2;

  for (int hd = threadIdx.x; hd < half; hd += blockDim.x) {
    const int m = hd % 3;
    int axis = 0;  // temporal
    if (m == 1 && hd < 3 * sec_h) {
      axis = 1;  // height
    } else if (m == 2 && hd < 3 * sec_w) {
      axis = 2;  // width
    }
    const float pos = static_cast<float>(pos_ids[static_cast<int64_t>(axis) * tokens + t]);

    const float inv_freq = exp2f(-(2.0f * hd) / static_cast<float>(rotary_dim) * log2f(theta));
    const float angle = pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);  // accurate, not __sincosf -- see RopePartialMropeKernel's comment

    __hip_bfloat16* qbase = q + t * static_cast<int64_t>(heads_q) * head_dim;
    for (int h = 0; h < heads_q; ++h) {
      __hip_bfloat16* row = qbase + static_cast<int64_t>(h) * head_dim;
      float x0 = __bfloat162float(row[hd]);
      float x1 = __bfloat162float(row[hd + half]);
      row[hd] = __float2bfloat16(x0 * c - x1 * s);
      row[hd + half] = __float2bfloat16(x1 * c + x0 * s);
    }
    __hip_bfloat16* kbase = k + t * static_cast<int64_t>(heads_k) * head_dim;
    for (int h = 0; h < heads_k; ++h) {
      __hip_bfloat16* row = kbase + static_cast<int64_t>(h) * head_dim;
      float x0 = __bfloat162float(row[hd]);
      float x1 = __bfloat162float(row[hd + half]);
      row[hd] = __float2bfloat16(x0 * c - x1 * s);
      row[hd + half] = __float2bfloat16(x1 * c + x0 * s);
    }
  }
}

// ---- paged fp8 KV cache write ----------------------------------------------------------------
__global__ void KvWritePagedFp8Kernel(const __hip_bfloat16* __restrict__ k_new,
                                       const __hip_bfloat16* __restrict__ v_new,
                                       const int32_t* __restrict__ slot_mapping,
                                       const float* __restrict__ k_descale,
                                       const float* __restrict__ v_descale,
                                       uint8_t* __restrict__ kv_cache, int kv_heads, int head_dim,
                                       int block_size, int64_t kv_block_stride,
                                       int64_t kv_head_stride) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int slot = slot_mapping[t];
  if (slot < 0) return;  // -1 = skip this padded token, the universal batching-layer convention
  const int block_id = slot / block_size;
  const int offset = slot % block_size;
  const int64_t base = static_cast<int64_t>(block_id) * kv_block_stride +
                        static_cast<int64_t>(h) * kv_head_stride +
                        static_cast<int64_t>(offset) * (2 * head_dim);
  const float kd_inv = 1.0f / k_descale[h];
  const float vd_inv = 1.0f / v_descale[h];
  const __hip_bfloat16* kk = k_new + (static_cast<size_t>(t) * kv_heads + h) * head_dim;
  const __hip_bfloat16* vv = v_new + (static_cast<size_t>(t) * kv_heads + h) * head_dim;

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    kv_cache[base + d] = FloatToFp8E4M3(__bfloat162float(kk[d]) * kd_inv);
    kv_cache[base + head_dim + d] = FloatToFp8E4M3(__bfloat162float(vv[d]) * vd_inv);
  }
}

// ---- attention pre-core chain, one launch (decode-t1 item 4, docs/perf.md) -----------------------
// Replaces, on the text-only (single-row rope) path, the five launches between the k/v projections and
// the attention core -- r4dx_model_attn_split_qg_bf16, r4dx_rmsnorm_bf16 on q and on k (per-head
// q_norm / k_norm), r4dx_rope_partial_mrope_bf16 and r4dx_kv_write_paged_fp8_hnd -- with the same bytes:
//   q[t, h, :]    = rope(rmsnorm(qg[t, h, 0:D], q_norm))                          bf16
//   gate[t, h, :] = qg[t, h, D:2D]                                                bf16 copy
//   cache(slot(t), kh, K half) = fp8(bf16(rope(rmsnorm(k[t, kh, :], k_norm))) * 1/k_descale[kh])
//   cache(slot(t), kh, V half) = fp8(v[t, kh, :] * 1/v_descale[kh])
// (the rope'd k never goes back to a bf16 buffer: nothing but the cache write reads it).
// One wavefront per (token, head); grid = (T, heads_q + heads_k). Bit-exactness is by construction, each
// stage being the replaced kernel's own arithmetic in the same order (the file builds with
// -ffp-contract=off, so no stage can fuse differently):
//   - rmsnorm: RmsNormKernel's vector path on a row of head_dim <= 256 -- lane l owns the 16-byte chunk l,
//     ss = sum over its eight elements of (fl*fl + fh*fh) in order, then the same xor tree over the 32
//     lanes (RmsNormKernel's other seven waves hold 0, and a sum with exact zeros is the sum),
//     rstd = rsqrtf(ss / head_dim + eps), out = bf16((x * rstd) * (1 + w));
//   - rope: RopePartialMropeKernel's per-pair expression, c/s from the same exp2f / log2f / sincosf;
//   - kv write: KvWritePagedFp8Kernel's addressing and conversion.
// The host takes this path only where RmsNormKernel would have taken its vector path (head_dim % 8 == 0,
// the rows and weights 16-byte aligned): the scalar fallback sums in another order.
constexpr int kPrecoreMaxHeadDim = 256;  // = 32 lanes x one 16-byte chunk

__global__ __launch_bounds__(32) void AttnPrecoreKernel(
    const __hip_bfloat16* __restrict__ qg, const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in, const __hip_bfloat16* __restrict__ q_norm,
    const __hip_bfloat16* __restrict__ k_norm, const int32_t* __restrict__ positions,
    __hip_bfloat16* __restrict__ q_out, __hip_bfloat16* __restrict__ gate_out,
    const float* __restrict__ k_descale, const float* __restrict__ v_descale,
    uint8_t* __restrict__ kv_cache, int heads_q, int heads_k, int head_dim, int rotary_dim,
    float theta, float eps, int block_size, int64_t kv_block_stride, int64_t kv_head_stride) {
  const int t = blockIdx.x;
  const int hh = blockIdx.y;
  const bool is_q = hh < heads_q;
  const int kh = hh - heads_q;  // the k/v head, k rows only
  const int lane = threadIdx.x;
  const int n4 = head_dim >> 3;  // 16-byte chunks per row, <= 32

  const __hip_bfloat16* src = is_q ? qg + (static_cast<int64_t>(t) * heads_q + hh) * 2 * head_dim
                                   : k_in + (static_cast<int64_t>(t) * heads_k + kh) * head_dim;
  const __hip_bfloat16* w = is_q ? q_norm : k_norm;

  __shared__ __attribute__((aligned(16))) uint16_t row[kPrecoreMaxHeadDim];  // the normed, then rope'd, bf16 row

  // ---- rmsnorm over the row ----
  uint4 xc = make_uint4(0u, 0u, 0u, 0u);
  float ss = 0.0f;
  if (lane < n4) {
    xc = reinterpret_cast<const uint4*>(src)[lane];
    const unsigned dw[4] = {xc.x, xc.y, xc.z, xc.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __hip_bfloat16 lo, hi;
      UnpackBf16x2(dw[j], &lo, &hi);
      const float fl = __bfloat162float(lo), fh = __bfloat162float(hi);
      ss += fl * fl + fh * fh;
    }
  }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
  const float rstd = rsqrtf(ss / static_cast<float>(head_dim) + eps);
  if (lane < n4) {
    const uint4 wc = reinterpret_cast<const uint4*>(w)[lane];
    const unsigned xdw[4] = {xc.x, xc.y, xc.z, xc.w};
    const unsigned wdw[4] = {wc.x, wc.y, wc.z, wc.w};
    uint32_t* row32 = reinterpret_cast<uint32_t*>(row) + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __hip_bfloat16 xlo, xhi, wlo, whi;
      UnpackBf16x2(xdw[j], &xlo, &xhi);
      UnpackBf16x2(wdw[j], &wlo, &whi);
      const float ov_lo = __bfloat162float(xlo) * rstd * (1.0f + __bfloat162float(wlo));
      const float ov_hi = __bfloat162float(xhi) * rstd * (1.0f + __bfloat162float(whi));
      row32[j] = PackBf16x2(__float2bfloat16(ov_lo), __float2bfloat16(ov_hi));
    }
  }
  __syncthreads();

  // ---- partial rotary, NeoX half-split (one lane per frequency bin; the pairs are disjoint) ----
  const int half = rotary_dim / 2;
  const float pos = static_cast<float>(positions[t]);
  for (int hd = lane; hd < half; hd += 32) {
    const float inv_freq = exp2f(-(2.0f * hd) / static_cast<float>(rotary_dim) * log2f(theta));
    const float angle = pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);
    const float x0 = __bfloat162float(__ushort_as_bfloat16(row[hd]));
    const float x1 = __bfloat162float(__ushort_as_bfloat16(row[hd + half]));
    row[hd] = __bfloat16_as_ushort(__float2bfloat16(x0 * c - x1 * s));
    row[hd + half] = __bfloat16_as_ushort(__float2bfloat16(x1 * c + x0 * s));
  }
  __syncthreads();

  if (is_q) {
    // q row out, and the gate half of the qg row copied beside it
    const int64_t o = (static_cast<int64_t>(t) * heads_q + hh) * head_dim;
    if (lane < n4) {
      reinterpret_cast<uint4*>(q_out + o)[lane] = reinterpret_cast<const uint4*>(row)[lane];
      reinterpret_cast<uint4*>(gate_out + o)[lane] = reinterpret_cast<const uint4*>(src + head_dim)[lane];
    }
    return;
  }

  // ---- k head: fp8 cache write of the rope'd k row and of the v row ----
  const int slot = positions[t];
  if (slot < 0) return;  // -1 = skip this padded token, as KvWritePagedFp8Kernel
  const int block_id = slot / block_size;
  const int offset = slot % block_size;
  const int64_t base = static_cast<int64_t>(block_id) * kv_block_stride +
                       static_cast<int64_t>(kh) * kv_head_stride +
                       static_cast<int64_t>(offset) * (2 * head_dim);
  const float kd_inv = 1.0f / k_descale[kh];
  const float vd_inv = 1.0f / v_descale[kh];
  const __hip_bfloat16* vv = v_in + (static_cast<int64_t>(t) * heads_k + kh) * head_dim;
  for (int d = lane; d < head_dim; d += 32) {
    kv_cache[base + d] = FloatToFp8E4M3(__bfloat162float(__ushort_as_bfloat16(row[d])) * kd_inv);
    kv_cache[base + head_dim + d] = FloatToFp8E4M3(__bfloat162float(vv[d]) * vd_inv);
  }
}

// ---- device argmax ------------------------------------------------------------------------
// One block, grid-stride loop over `vocab` (kernels.h: ~1MB at this model's vocab, comfortably one
// block's worth of work). Reduces (value, index) pairs together (not a separate max-then-search
// pass) so ties resolve toward the lowest index the same way r4dx::kernels::Argmax (sampler.hpp,
// CPU) does: a strict `>` comparison during the reduction only replaces the running best when a
// later element is STRICTLY greater, so among equal values the earliest index seen (which, thanks
// to the grid-stride loop and the deterministic warp-then-block shuffle-reduce order below, is
// always the lowest index for a genuine tie) wins.
// NOTE: indices are carried as int32_t throughout (not int64_t) -- this model's vocab (~250k) is
// far under INT32_MAX, and __shfl_xor has no int64 overload, so int32 avoids a lossy cast at every
// shuffle step.
// `out_val` (nullable, docs/tp.md 7.2): when non-null, thread 0 also writes the winning VALUE --
// r4dx_argmax_val_f32, the per-vocab-shard half of the tensor-parallel greedy merge. The reduction
// is identical either way; r4dx_argmax_f32 passes nullptr.
__global__ __launch_bounds__(kThreads) void ArgmaxKernel(const float* __restrict__ logits,
                                                            int32_t* __restrict__ out_idx,
                                                            float* __restrict__ out_val,
                                                            int64_t vocab) {
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int64_t i = threadIdx.x; i < vocab; i += kThreads) {
    const float v = logits[i];
    if (v > best_v) {
      best_v = v;
      best_i = static_cast<int32_t>(i);
    }
  }

  __shared__ float red_v[kThreads / 32];
  __shared__ int32_t red_i[kThreads / 32];
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor(best_v, o, 32);
    const int32_t oi = __shfl_xor(best_i, o, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if ((threadIdx.x & 31) == 0) {
    red_v[threadIdx.x >> 5] = best_v;
    red_i[threadIdx.x >> 5] = best_i;
  }
  __syncthreads();

  if (threadIdx.x < (blockDim.x + 31) / 32) {
    best_v = red_v[threadIdx.x];
    best_i = red_i[threadIdx.x];
  } else {
    best_v = -INFINITY;
    best_i = 0;
  }
  if (threadIdx.x < 32) {
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor(best_v, o, 32);
      const int32_t oi = __shfl_xor(best_i, o, 32);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
  }
  if (threadIdx.x == 0) {
    out_idx[0] = best_i;
    if (out_val != nullptr) out_val[0] = best_v;
  }
}

// ---- multi-workgroup argmax (decode-t1 item 1, docs/perf.md) ------------------------------------
// ArgmaxKernel above is one workgroup looping over the whole row: ~970 dependent iterations per thread
// at the 248 320-entry vocabulary, 0.13-0.19 ms (about 5 GB/s) on the decode critical path, and once per
// draft step and per verify row of MTP/DFlash. The same answer, in two launches over many workgroups:
//   pass 1 (ArgmaxPartialKernel, grid x = ceil(vocab / (kThreads * kArgmaxPerThread)) <= kArgmaxMaxBlocks,
//           grid y = rows): each workgroup reduces a grid-stride slice of one row to one (value, index);
//   pass 2 (ArgmaxFinalKernel, one workgroup per row): reduces that row's <= kArgmaxMaxBlocks partials.
// The result is exactly ArgmaxKernel's, for every input including ties, -inf and NaN: both are the maximum,
// under the total order "larger value first, then lower index", of the elements that compare greater than
// the seed (-inf, 0) -- a NaN never compares greater, so it never wins; a row with no such element
// (all -inf / NaN) gives index 0 -- and a maximum of a total order does not depend on how the elements
// were partitioned or in which order the partials are combined. ArgmaxTake is that order's step; every
// reduction below, like ArgmaxKernel's own warp/block tree, only ever applies it. The input is either
// fp32 or bf16 (widened exactly, so the comparisons are the widened row's).
// The partials live in a small per-stream device scratch (ArgmaxScratch below), written by pass 1 and
// read by pass 2 of the same stream, so two streams never share one.
constexpr int kArgmaxMaxBlocks = 256;  // pass 2 reduces one partial per thread
constexpr int kArgmaxPerThread = 4;    // elements per thread in pass 1 at the smallest grid
constexpr int kArgmaxMaxRows = 16;     // scratch rows (the widest verify window, GemmaModel's 16)

__device__ __forceinline__ float ArgmaxLoad(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float ArgmaxLoad(const __hip_bfloat16* p, int64_t i) {
  return __bfloat162float(p[i]);
}

__device__ __forceinline__ void ArgmaxTake(float& best_v, int32_t& best_i, float v, int32_t i) {
  if (v > best_v || (v == best_v && i < best_i)) {
    best_v = v;
    best_i = i;
  }
}

// ArgmaxKernel's warp-then-block shuffle tree over (value, index) pairs, the result in every thread
// of warp 0 (thread 0 is the one that stores it).
__device__ __forceinline__ void ArgmaxBlockReduce(float& best_v, int32_t& best_i) {
  __shared__ float red_v[kThreads / 32];
  __shared__ int32_t red_i[kThreads / 32];
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor(best_v, o, 32);
    const int32_t oi = __shfl_xor(best_i, o, 32);
    ArgmaxTake(best_v, best_i, ov, oi);
  }
  if ((threadIdx.x & 31) == 0) {
    red_v[threadIdx.x >> 5] = best_v;
    red_i[threadIdx.x >> 5] = best_i;
  }
  __syncthreads();
  if (threadIdx.x < (blockDim.x + 31) / 32) {
    best_v = red_v[threadIdx.x];
    best_i = red_i[threadIdx.x];
  } else {
    best_v = -INFINITY;
    best_i = 0;
  }
  if (threadIdx.x < 32) {
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor(best_v, o, 32);
      const int32_t oi = __shfl_xor(best_i, o, 32);
      ArgmaxTake(best_v, best_i, ov, oi);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(kThreads) void ArgmaxPartialKernel(const T* __restrict__ logits,
                                                                  int64_t row_stride,
                                                                  float* __restrict__ part_v,
                                                                  int32_t* __restrict__ part_i,
                                                                  int64_t vocab) {
  const T* row = logits + static_cast<int64_t>(blockIdx.y) * row_stride;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
#pragma unroll 4
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < vocab; i += stride) {
    ArgmaxTake(best_v, best_i, ArgmaxLoad(row, i), static_cast<int32_t>(i));
  }
  ArgmaxBlockReduce(best_v, best_i);
  if (threadIdx.x == 0) {
    const int64_t slot = static_cast<int64_t>(blockIdx.y) * kArgmaxMaxBlocks + blockIdx.x;
    part_v[slot] = best_v;
    part_i[slot] = best_i;
  }
}

// out_idx / out_val: row r's result at out_idx[r * out_idx_stride] / out_val[r * out_val_stride].
__global__ __launch_bounds__(kThreads) void ArgmaxFinalKernel(const float* __restrict__ part_v,
                                                                const int32_t* __restrict__ part_i,
                                                                int nblocks,
                                                                int32_t* __restrict__ out_idx,
                                                                int64_t out_idx_stride,
                                                                float* __restrict__ out_val,
                                                                int64_t out_val_stride) {
  const int64_t slot = static_cast<int64_t>(blockIdx.x) * kArgmaxMaxBlocks + threadIdx.x;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  if (static_cast<int>(threadIdx.x) < nblocks) {
    best_v = part_v[slot];
    best_i = part_i[slot];
  }
  ArgmaxBlockReduce(best_v, best_i);
  if (threadIdx.x == 0) {
    out_idx[static_cast<int64_t>(blockIdx.x) * out_idx_stride] = best_i;
    if (out_val != nullptr) out_val[static_cast<int64_t>(blockIdx.x) * out_val_stride] = best_v;
  }
}

// ---- device-resident embedding gather (MTP device-residency pass) -------------------------
// One workgroup per output row: out[row,:] = table[ids[row],:]. See kernels.h for why `ids` must
// be a device pointer (feeds directly from r4dx_argmax_f32's own output with no host round trip).
// Bounds guard (review finding, 2026-09-20): an id outside [0, vocab) used to read straight past
// the table's own VRAM allocation -- every thread in the block computes the same `id` from global
// memory, so this compare is coherent across the whole warp/block (no divergent-branch cost) and
// clamps to row 0 instead of faulting or reading garbage. Cheap at 64 rows/call; not worth a
// separate host-side check given callers already trust this convention elsewhere in this header.
__global__ __launch_bounds__(kThreads) void EmbeddingGatherKernel(
    const __hip_bfloat16* __restrict__ table, const int32_t* __restrict__ ids,
    __hip_bfloat16* __restrict__ out, int64_t hidden, int64_t vocab) {
  const int64_t row = blockIdx.x;
  int32_t id = ids[row];
  if (id < 0 || id >= vocab) id = 0;
  const __hip_bfloat16* src = table + static_cast<int64_t>(id) * hidden;
  __hip_bfloat16* dst = out + row * hidden;
  for (int64_t i = threadIdx.x; i < hidden; i += kThreads) dst[i] = src[i];
}

// ---- device-side single/few-element gather (docs/r9700.md R9, reduced-vocab MTP draft head) ----
// One thread per output element -- `n` is always tiny (1 in every current caller), so this is
// deliberately not a one-workgroup-per-row kernel like EmbeddingGatherKernel above. Same
// out-of-range-clamps-to-index-0 bounds guard as that kernel, for the same reason (a device fault
// mid-kernel is unrecoverable; a wrong-but-safe value is not).
__global__ void GatherI32Kernel(const int32_t* __restrict__ table, const int32_t* __restrict__ idx,
                                 int32_t* __restrict__ out, int64_t n, int64_t table_size) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int32_t id = idx[i];
  if (id < 0 || id >= table_size) id = 0;
  out[i] = table[id];
}

// ================ DFlash2 drafter device pieces (docs/dflash2.md "Kernels") ====================

// ---- rope: full-width NeoX split-half ---------------------------------------------------------
// One workgroup per row; `half` threads (capped at 256) each own one frequency bin and rotate that
// bin's (i, i+half) pair across every head of q and of k. `q`/`k` may independently be null (with
// the matching head count 0) -- the DFlash2 injection path ropes K only.
__global__ void RopeNeoxKernel(__hip_bfloat16* __restrict__ q, __hip_bfloat16* __restrict__ k,
                                const int32_t* __restrict__ pos_ids, int heads_q, int heads_k,
                                int head_dim, float theta) {
  const int64_t t = blockIdx.x;
  const int half = head_dim / 2;
  const float pos = static_cast<float>(pos_ids[t]);

  for (int hd = threadIdx.x; hd < half; hd += blockDim.x) {
    // Same expression order as RopePartialMropeKernel above (exp2f/log2f, then a float multiply,
    // then an ACCURATE sincosf -- not __sincosf; see that kernel's comment for why).
    const float inv_freq = exp2f(-(2.0f * hd) / static_cast<float>(head_dim) * log2f(theta));
    const float angle = pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);

    if (heads_q > 0) {
      __hip_bfloat16* qbase = q + t * static_cast<int64_t>(heads_q) * head_dim;
      for (int h = 0; h < heads_q; ++h) {
        __hip_bfloat16* row = qbase + static_cast<int64_t>(h) * head_dim;
        const float x0 = __bfloat162float(row[hd]);
        const float x1 = __bfloat162float(row[hd + half]);
        row[hd] = __float2bfloat16(x0 * c - x1 * s);
        row[hd + half] = __float2bfloat16(x1 * c + x0 * s);
      }
    }
    if (heads_k > 0) {
      __hip_bfloat16* kbase = k + t * static_cast<int64_t>(heads_k) * head_dim;
      for (int h = 0; h < heads_k; ++h) {
        __hip_bfloat16* row = kbase + static_cast<int64_t>(h) * head_dim;
        const float x0 = __bfloat162float(row[hd]);
        const float x1 = __bfloat162float(row[hd + half]);
        row[hd] = __float2bfloat16(x0 * c - x1 * s);
        row[hd + half] = __float2bfloat16(x1 * c + x0 * s);
      }
    }
  }
}

// ---- per-row top-16 ---------------------------------------------------------------------------
// The single total order this kernel sorts by, used identically by the per-thread insertion and by
// the LDS merge so the result is the global top-16 under it, deterministically: higher value wins;
// equal values break toward the LOWER id (kernels.h's stated contract, matching `ggml_top_k` as
// the DFlash2 selector consumes it).
__device__ __forceinline__ bool TopkBetter(float a_v, int32_t a_i, float b_v, int32_t b_i) {
  return a_v > b_v || (a_v == b_v && a_i < b_i);
}

constexpr int kTopK = 16;

// LDS row pitch of one thread's 16-entry list. The PADDING (17, not 16) is what keeps the merge
// off a bank-conflict cliff: at pitch 16 the base address of thread t is t*16 dwords, so
// (t*16) % 32 takes only two values across a 32-lane wave and every LDS access in the merge below
// serialises ~16 ways. 17 is coprime with the 32 banks, so 32 consecutive lanes hit 32 distinct
// banks. Measured effect on r4dx_topk_lse_f32 at V=248320: see docs/sampling.md "Cost".
constexpr int kTopkLdsPitch = kTopK + 1;

// A register-resident sorted-descending top-16 under TopkBetter. Every index below is a
// compile-time constant once the loops unroll, so this lives in VGPRs. The sentinel
// (-inf, INT32_MAX) loses to every real entry, including a real -inf (tie broken by the lower id),
// so a short slice needs no separate count.
//
// A plain pair of local arrays (`float bv[16]; int32_t bi[16];`) expresses the same thing but does
// NOT survive SROA here -- measured at 256 VGPRs and 656 bytes/lane of scratch spill on gfx1201,
// i.e. every list access going to memory. Wrapping them in a struct with member functions keeps
// both kernels below at ~55 VGPRs and zero scratch.
struct TopkList {
  float v[kTopK];
  int32_t i[kTopK];

  __device__ __forceinline__ void Reset() {
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      v[j] = -INFINITY;
      i[j] = INT32_MAX;
    }
  }

  __device__ __forceinline__ void Insert(float val, int32_t idx) {
    if (!TopkBetter(val, idx, v[kTopK - 1], i[kTopK - 1])) return;
    v[kTopK - 1] = val;
    i[kTopK - 1] = idx;
#pragma unroll
    for (int s = kTopK - 1; s > 0; --s) {
      if (TopkBetter(v[s], i[s], v[s - 1], i[s - 1])) {
        const float tv = v[s];
        v[s] = v[s - 1];
        v[s - 1] = tv;
        const int32_t ti = i[s];
        i[s] = i[s - 1];
        i[s - 1] = ti;
      }
    }
  }

  __device__ __forceinline__ void Publish(float* s_v, int32_t* s_i, int tid) const {
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      s_v[tid * kTopkLdsPitch + j] = v[j];
      s_i[tid * kTopkLdsPitch + j] = i[j];
    }
  }
};

// Pairwise tree merge of `kThreads` sorted-descending 16-lists held in LDS (thread t's list at
// s_v/s_i [t*kTopkLdsPitch .. +16)) down to s_v/s_i[0..16), under TopkBetter. Shared by
// Topk16Kernel and the summary kernels below -- the identical eight-round reduction all of them
// need, kept in one place so they cannot drift.
//
// In a round, only threads with tid < stride write, and each such thread writes ONLY its own slot
// after reading its own slot and slot tid+stride (which no active thread writes this round) into
// registers -- so one barrier per round, at the end, is sufficient. Every thread of the block must
// reach this function (it contains __syncthreads()).
// One stage of a descending bitonic merge network over a TopkList, partner distance S. S is a
// TEMPLATE parameter, not a loop variable: with `for (int s = K/2; s >= 1; s >>= 1)` the index
// `c.v[j + s]` is only a compile-time constant if the compiler unrolls the shift loop, and when it
// does not it lowers the dynamic register index to an indexed-move/select waterfall instead --
// which does not show up as scratch in the resource report but costs a large multiple of the
// straight-line code. Spelling the four stages out removes the question.
template <int S>
__device__ __forceinline__ void BitonicStage(TopkList& c) {
#pragma unroll
  for (int j = 0; j < kTopK; ++j) {
    if ((j & S) != 0) continue;
    if (!TopkBetter(c.v[j], c.i[j], c.v[j + S], c.i[j + S])) {
      const float tv = c.v[j];
      c.v[j] = c.v[j + S];
      c.v[j + S] = tv;
      const int32_t ti = c.i[j];
      c.i[j] = c.i[j + S];
      c.i[j + S] = ti;
    }
  }
}

// The pairwise step is Batcher's halving step followed by a bitonic merge network, both entirely
// in registers with compile-time-constant indices, rather than the obvious two-pointer merge.
// A two-pointer merge has to read LDS at a DATA-DEPENDENT offset (the next read address depends on
// the previous comparison), which is a serial chain of 16 LDS loads at ~30 cycles each per thread,
// with only the block's few active waves left to hide it by the later tree rounds. Measured on
// gfx1201, that chain was the dominant cost of the whole summary kernel. This version issues its
// 32 LDS loads up front as independent, fully pipelined accesses and then does fixed-index register
// work.
//
// Batcher's halving step: for two DESCENDING sorted K-lists A and B, the K largest of A u B are
// exactly { better(A[j], B[K-1-j]) : j }, and that sequence is bitonic -- so the four-stage
// bitonic merge network below sorts it descending. `better` here is TopkBetter, a total order, and
// the two lists' ids are disjoint (they come from disjoint thread slices), so no tie can make the
// step ambiguous; the only repeated element possible is the (-inf, INT32_MAX) sentinel, which
// loses to every real entry and is therefore never selected over one.
__device__ __forceinline__ void TopkMergeLds(float* s_v, int32_t* s_i, int tid) {
  for (int stride = kThreads / 2; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      const int base_a = tid * kTopkLdsPitch;
      const int base_b = (tid + stride) * kTopkLdsPitch;
      TopkList c;
#pragma unroll
      for (int j = 0; j < kTopK; ++j) {
        const float av = s_v[base_a + j];
        const int32_t ai = s_i[base_a + j];
        const float bv = s_v[base_b + kTopK - 1 - j];
        const int32_t bi = s_i[base_b + kTopK - 1 - j];
        const bool take_a = TopkBetter(av, ai, bv, bi);
        c.v[j] = take_a ? av : bv;
        c.i[j] = take_a ? ai : bi;
      }
      BitonicStage<8>(c);
      BitonicStage<4>(c);
      BitonicStage<2>(c);
      BitonicStage<1>(c);
      c.Publish(s_v, s_i, tid);
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(kThreads) void Topk16Kernel(const float* __restrict__ logits,
                                                            int32_t* __restrict__ out_ids,
                                                            float* __restrict__ out_vals,
                                                            int64_t vocab) {
  const int64_t row = blockIdx.x;
  const float* __restrict__ lr = logits + row * vocab;
  const int tid = threadIdx.x;

  TopkList list;
  list.Reset();
  for (int64_t i = tid; i < vocab; i += kThreads) {
    list.Insert(lr[i], static_cast<int32_t>(i));
  }

  __shared__ float s_v[kThreads * kTopkLdsPitch];
  __shared__ int32_t s_i[kThreads * kTopkLdsPitch];
  list.Publish(s_v, s_i, tid);
  __syncthreads();

  // Pairwise tree merge of the 256 sorted-16 lists (8 rounds).
  TopkMergeLds(s_v, s_i, tid);

  if (tid < kTopK) {
    out_vals[row * kTopK + tid] = s_v[tid];
    out_ids[row * kTopK + tid] = s_i[tid];
  }
}

// ---- per-row top-K + logsumexp row summary (Milestone 6 S1, docs/sampling.md) ------------------
// See kernels.h's r4dx_topk_lse_f32 doc comment for the contract. Two launches, both below:
//
//   TopkLsePartialKernel  grid (chunks, rows) -- each block owns a CONTIGUOUS slice of one row and
//                         writes that slice's own top-64 plus (slice max, sum of exp) to a
//                         module-scope device scratch buffer.
//   TopkLseMergeKernel    grid (rows)         -- merges the chunks*64 partial candidates into the
//                         row's top-64 and combines the per-slice (max, sum) pairs into the lse.
//
// Why chunked and not one workgroup per row: measured on the R9700 at V=248320, a one-block-per-row
// pass over the row costs ~0.19 ms (that is r4dx_argmax_f32's own measured time, and it is neither
// bandwidth- nor ALU-bound -- a single workgroup is 8 waves on ONE CU, far too few to cover memory
// latency, so it reaches ~5 GB/s against a 645 GB/s part). Four such passes were measured at 1.11
// ms/row. Splitting the row across 64 workgroups puts 64 CUs on it and each block's slice then
// stays resident in its own L0/L1 across the four extraction rounds. See docs/sampling.md "Cost".
//
// Why four extraction rounds per block rather than a per-thread top-64 in one: a per-thread top-64
// merge needs 256*64*8 = 128 KiB of LDS, twice gfx1201's 64 KiB per-workgroup limit. Four rounds of
// the per-thread top-16 machinery above keep the merge buffer at 256*16*8 = 32 KiB, and because the
// admission test of round r is "strictly worse than the last (value, id) round r-1 emitted" under a
// TOTAL order, round r yields exactly ranks 16r+1 .. 16r+16 -- an exact top-64, not an
// approximation.
constexpr int kSummaryK = R4DX_TOPK_LSE_K;                     // 64
constexpr int kSummaryRounds = kSummaryK / kTopK;              // 4
constexpr int kSummaryMaxRows = 8;                             // kernels.h's `rows <= 8`
constexpr int kSummaryMaxChunks = 64;
static_assert(kSummaryK % kTopK == 0, "K must be a whole number of extraction rounds");
static_assert(kSummaryRounds >= 2, "the logsumexp pass is fused into round 1");

// Module-scope device scratch (~264 KiB of VRAM, allocated once when the module loads) rather than
// a caller-supplied pointer: it keeps r4dx_topk_lse_f32's signature the same shape as every other
// entry point in kernels.h. The cost is that ONE call may be in flight per process at a time --
// the single-worker-thread assumption model.h's own SCOPE comment guarantees for one Model. Two
// concurrent calls (two streams, two threads -- e.g. two tensor-parallel rank threads, docs/tp.md
// 2.7) would interleave their partials; kernels.h states this precondition.
__device__ int32_t g_summary_part_ids[kSummaryMaxRows * kSummaryMaxChunks * kSummaryK];
__device__ float g_summary_part_vals[kSummaryMaxRows * kSummaryMaxChunks * kSummaryK];
__device__ float g_summary_part_max[kSummaryMaxRows * kSummaryMaxChunks];
__device__ double g_summary_part_sum[kSummaryMaxRows * kSummaryMaxChunks];

// r4dx_topk_lse_f32_ws's caller-owned workspace (docs/tp.md 2.7): the same four arrays, laid out
// back to back in one buffer -- ids, vals (131072 B each), max (2048 B), sum (4096 B, 8-aligned).
// Both kernels take the arrays as pointers; a null `ws_ids` selects the module scratch above, which
// is what r4dx_topk_lse_f32 passes, so its partials land exactly where they always did.
constexpr int64_t kSummaryWsIdsOff = 0;
constexpr int64_t kSummaryWsValsOff =
    kSummaryWsIdsOff + int64_t{kSummaryMaxRows} * kSummaryMaxChunks * kSummaryK * 4;
constexpr int64_t kSummaryWsMaxOff =
    kSummaryWsValsOff + int64_t{kSummaryMaxRows} * kSummaryMaxChunks * kSummaryK * 4;
constexpr int64_t kSummaryWsSumOff = kSummaryWsMaxOff + int64_t{kSummaryMaxRows} * kSummaryMaxChunks * 4;
constexpr int64_t kSummaryWsBytes = kSummaryWsSumOff + int64_t{kSummaryMaxRows} * kSummaryMaxChunks * 8;
static_assert(kSummaryWsSumOff % 8 == 0, "the double partial sums must be 8-aligned");

__global__ __launch_bounds__(kThreads) void TopkLsePartialKernel(const float* __restrict__ logits,
                                                                      int64_t vocab,
                                                                      float inv_temperature,
                                                                      int chunks, int32_t* ws_ids,
                                                                      float* ws_vals, float* ws_max,
                                                                      double* ws_sum) {
  int32_t* const part_ids = ws_ids != nullptr ? ws_ids : g_summary_part_ids;
  float* const part_vals = ws_ids != nullptr ? ws_vals : g_summary_part_vals;
  float* const part_max = ws_ids != nullptr ? ws_max : g_summary_part_max;
  double* const part_sum = ws_ids != nullptr ? ws_sum : g_summary_part_sum;
  const int chunk = blockIdx.x;
  const int row = blockIdx.y;
  const int64_t per = (vocab + chunks - 1) / chunks;
  const int64_t begin = per * chunk;
  const int64_t end = (begin + per < vocab) ? begin + per : vocab;
  const float* __restrict__ lr = logits + static_cast<int64_t>(row) * vocab;
  const int tid = threadIdx.x;

  __shared__ float s_v[kThreads * kTopkLdsPitch];    // 17 KiB (padded pitch, see kTopkLdsPitch)
  __shared__ int32_t s_i[kThreads * kTopkLdsPitch];  // 17 KiB
  __shared__ float acc_v[kSummaryK];         // this slice's running top-64, filled 16 per round
  __shared__ int32_t acc_i[kSummaryK];
  __shared__ double s_sum[kThreads];         // 2 KiB, the fused logsumexp reduction
  double lse_part = 0.0;

  for (int round = 0; round < kSummaryRounds; ++round) {
    // Admission threshold: round r considers only entries strictly WORSE (under TopkBetter) than
    // the last entry round r-1 emitted, which is exactly "every entry of this slice not already
    // taken".
    float thr_v = 0.0f;
    int32_t thr_i = 0;
    if (round > 0) {
      thr_v = acc_v[round * kTopK - 1];
      thr_i = acc_i[round * kTopK - 1];
    }
    // This slice's max, published by round 0's first output slot, used by round 1's fused lse
    // accumulation (round 1 re-reads the slice anyway, so the logsumexp costs no extra pass).
    const float slice_max = round == 1 ? acc_v[0] : 0.0f;
    const bool accumulate_lse = round == 1 && slice_max > -INFINITY;

    TopkList list;
    list.Reset();
    for (int64_t i = begin + tid; i < end; i += kThreads) {
      const float v = lr[i];
      const int32_t idx = static_cast<int32_t>(i);
      // expf((v - slice_max) * inv_temperature) in fp32, summed in DOUBLE. A -inf entry against a
      // finite slice max gives expf(-inf) == 0, the right contribution; an all--inf slice is
      // handled by accumulate_lse being false (its partial sum stays 0 and its max stays -inf, so
      // the merge kernel drops it).
      if (accumulate_lse) {
        lse_part += static_cast<double>(expf((v - slice_max) * inv_temperature));
      }
      if (round > 0 && !TopkBetter(thr_v, thr_i, v, idx)) continue;  // already emitted
      list.Insert(v, idx);
    }

    list.Publish(s_v, s_i, tid);
    __syncthreads();
    TopkMergeLds(s_v, s_i, tid);
    if (tid < kTopK) {
      acc_v[round * kTopK + tid] = s_v[tid];
      acc_i[round * kTopK + tid] = s_i[tid];
    }
    __syncthreads();  // acc_* visible to the next round's threshold/slice_max reads
  }

  // Deterministic tree reduction of the per-thread double partial sums (fixed pairing order, so
  // the result is reproducible run to run regardless of scheduling).
  s_sum[tid] = lse_part;
  __syncthreads();
  for (int stride = kThreads / 2; stride >= 1; stride >>= 1) {
    if (tid < stride) s_sum[tid] += s_sum[tid + stride];
    __syncthreads();
  }

  const int64_t slot = (static_cast<int64_t>(row) * kSummaryMaxChunks + chunk);
  if (tid < kSummaryK) {
    part_vals[slot * kSummaryK + tid] = acc_v[tid];
    part_ids[slot * kSummaryK + tid] = acc_i[tid];
  }
  if (tid == 0) {
    part_max[slot] = acc_v[0];
    part_sum[slot] = s_sum[0];
  }
}

__global__ __launch_bounds__(kThreads) void TopkLseMergeKernel(int32_t* __restrict__ out_ids,
                                                                    float* __restrict__ out_vals,
                                                                    float* __restrict__ out_lse,
                                                                    int chunks,
                                                                    float inv_temperature,
                                                                    const int32_t* ws_ids,
                                                                    const float* ws_vals,
                                                                    const float* ws_max,
                                                                    const double* ws_sum) {
  const int32_t* const part_ids = ws_ids != nullptr ? ws_ids : g_summary_part_ids;
  const float* const part_vals = ws_ids != nullptr ? ws_vals : g_summary_part_vals;
  const float* const part_max = ws_ids != nullptr ? ws_max : g_summary_part_max;
  const double* const part_sum = ws_ids != nullptr ? ws_sum : g_summary_part_sum;
  const int row = blockIdx.x;
  const int n = chunks * kSummaryK;
  const int64_t base = static_cast<int64_t>(row) * kSummaryMaxChunks * kSummaryK;
  const int32_t* __restrict__ pids = part_ids + base;
  const float* __restrict__ pvals = part_vals + base;
  const int tid = threadIdx.x;

  __shared__ float s_v[kThreads * kTopkLdsPitch];
  __shared__ int32_t s_i[kThreads * kTopkLdsPitch];
  __shared__ float acc_v[kSummaryK];
  __shared__ int32_t acc_i[kSummaryK];

  // The row's global top-64 is contained in the union of the per-slice top-64s: at most 64 of the
  // row's top-64 can lie in any one slice, and that slice's own top-64 holds all of them. So the
  // same four-round extraction over the chunks*64 partial candidates yields the exact answer --
  // this time over EXPLICIT (value, id) pairs rather than a value array indexed by position.
  for (int round = 0; round < kSummaryRounds; ++round) {
    float thr_v = 0.0f;
    int32_t thr_i = 0;
    if (round > 0) {
      thr_v = acc_v[round * kTopK - 1];
      thr_i = acc_i[round * kTopK - 1];
    }
    TopkList list;
    list.Reset();
    for (int j = tid; j < n; j += kThreads) {
      const float v = pvals[j];
      const int32_t idx = pids[j];
      if (round > 0 && !TopkBetter(thr_v, thr_i, v, idx)) continue;
      list.Insert(v, idx);
    }
    list.Publish(s_v, s_i, tid);
    __syncthreads();
    TopkMergeLds(s_v, s_i, tid);
    if (tid < kTopK) {
      acc_v[round * kTopK + tid] = s_v[tid];
      acc_i[round * kTopK + tid] = s_i[tid];
    }
    __syncthreads();
  }

  if (tid < kSummaryK) {
    out_vals[static_cast<int64_t>(row) * kSummaryK + tid] = acc_v[tid];
    out_ids[static_cast<int64_t>(row) * kSummaryK + tid] = acc_i[tid];
  }
  if (tid == 0) {
    const float row_max = acc_v[0];
    if (!(row_max > -INFINITY)) {
      out_lse[row] = -INFINITY;  // every entry -inf: log(0) with no NaN in between
      return;
    }
    // Each slice summed exp((v - slice_max)*invT); rescale each by exp((slice_max - row_max)*invT)
    // and add, in a FIXED chunk order so the result is reproducible. A slice whose max is -inf
    // contributed nothing and is skipped outright (its rescale factor would be exp(-inf) == 0
    // anyway, but skipping keeps 0 * 0 out of the arithmetic).
    //
    // The rescale uses expf, not the double exp: gfx1201 has no hardware fp64 transcendental, so
    // each double exp() compiles to a software routine running at the fp64 ALU rate, and 64 of
    // them in this single lane MEASURED at ~0.27 ms -- most of the whole kernel (see
    // docs/sampling.md "Cost"). expf costs ~1e-7 relative on each rescale factor, four orders of
    // magnitude inside the 1e-4 absolute lse tolerance the contract states, while the ACCUMULATION
    // stays in double where it matters.
    double total = 0.0;
    for (int c = 0; c < chunks; ++c) {
      const float cm = part_max[static_cast<int64_t>(row) * kSummaryMaxChunks + c];
      if (!(cm > -INFINITY)) continue;
      total += part_sum[static_cast<int64_t>(row) * kSummaryMaxChunks + c] *
               static_cast<double>(expf((cm - row_max) * inv_temperature));
    }
    // logf for the same fp64-software-routine reason as the expf above. `total` is bounded: the
    // global max's own term is exactly exp(0) == 1 and every term is <= 1, so total is in
    // [1, vocab] -- fp32 represents it to ~1e-7 relative, i.e. ~1e-7 ABSOLUTE on its log.
    out_lse[row] = static_cast<float>(static_cast<double>(row_max) *
                                          static_cast<double>(inv_temperature) +
                                      static_cast<double>(logf(static_cast<float>(total))));
  }
}


// ---- DFlash2 draft-block attention: non-causal, windowed, GQA ---------------------------------
// One workgroup per (block row t, kv-head), 128 threads, serving that kv-head's up to 4 q-heads
// together so the K and V slices are each read exactly once per workgroup.
//
// Pass 1 (scores): one WAVE per key, 32 lanes x head_dim/32 dims each -> a fully coalesced
//   256-byte load per key, then one wave shuffle-reduce per q-head. Scores land in LDS.
// Pass 2a (softmax): wave r reduces q-head r's own score row (max, then exp-in-place and sum).
// Pass 2b (output): thread d owns dim d and sweeps the keys once, reading V coalesced and
//   accumulating all `ratio` q-heads' outputs in registers.
//
// This is a two-pass (materialise-then-normalise) softmax rather than a streaming online one: the
// whole visible row is at most 2063 scores (window 2048 - 1 + a 16-wide block), which fits LDS
// comfortably, and it is the numerically identical max-subtracted fp32 softmax with less state.
constexpr int kAttnKeyGroups = 4;                 // pass 2b: key groups of head_dim threads each
constexpr int kAttnThreads = 128 * kAttnKeyGroups;  // head_dim <= 128 dims x 4 key groups (pass 1 uses them as 16 waves over the keys)
constexpr int kAttnMaxT = 16;        // the block size: 8 (Qwen DFlash2) or 16 (Gemma 4 / DFlash v1)
constexpr int kAttnMaxKeys = 2048 - 1 + kAttnMaxT + 1;  // (window - 1) + T <= 2047 + 16 (2064 floats x 4 q-heads = 33 KB LDS)
constexpr int kAttnMaxRatio = 4;     // heads_q / heads_kv
constexpr int kAttnMaxHeadDim = 128;

__global__ __launch_bounds__(kAttnThreads) void DflashAttnKernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ k_block,
    const __hip_bfloat16* __restrict__ v_block, const __hip_bfloat16* __restrict__ k_store,
    const __hip_bfloat16* __restrict__ v_store, __hip_bfloat16* __restrict__ out, int T,
    int heads_q, int heads_kv, int head_dim, int n_injected, int store_begin,
    const int32_t* __restrict__ dev_meta, int window, int slots,
    float scale, int causal_block) {
  if (dev_meta != nullptr) {
    n_injected = dev_meta[0];
    store_begin = dev_meta[1];
  }
  const int t = blockIdx.x;
  const int kvh = blockIdx.y;
  // GQA ratios above 4 (Nanbeige4.3's drafter: 28/4 = 7) split a kv-head's q-heads over blockIdx.z in groups of at most
  // kAttnMaxRatio: group z serves q-heads [z*4, min(full, z*4+4)) of this kv-head and re-reads its K/V. Ratio <= 4 is one
  // group, z == 0, exactly the pre-split kernel.
  const int full_ratio = heads_q / heads_kv;
  const int r0 = static_cast<int>(blockIdx.z) * kAttnMaxRatio;
  const int ratio = min(kAttnMaxRatio, full_ratio - r0);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  constexpr int kWaves = kAttnThreads / 32;
  const int dpl = head_dim / 32;  // dims per lane

  // Visible injected-store range for this query row: SWA says a key at position p is visible iff
  // q_pos - p < window, and only positions at or after `store_begin` hold VALID injected data (the
  // ring's contiguous run is [store_begin, n_injected), docs/dflash2.md section 5) -- so p in
  // [lo, n_injected-1]. `store_begin` is >= 0, so clamping to it subsumes the old clamp to 0.
  const int q_pos = n_injected + t;
  int lo = q_pos - window + 1;
  if (lo < store_begin) lo = store_begin;
  const int n_store = n_injected > lo ? n_injected - lo : 0;
  // + the block's own keys: all T when non-causal (Qwen DFlash2, z-lab full layer), or only keys 0..t when
  // causal_block (z-lab v1 sliding layers: is_causal = layer_type == sliding_attention).
  const int total = n_store + (causal_block ? t + 1 : T);

  __shared__ float s_q[kAttnMaxRatio][kAttnMaxHeadDim];
  __shared__ float s_sc[kAttnMaxRatio][kAttnMaxKeys];
  __shared__ float s_m[kAttnMaxRatio], s_l[kAttnMaxRatio];

  if (tid < head_dim) {
    for (int r = 0; r < ratio; ++r) {
      const int hq = kvh * full_ratio + r0 + r;
      s_q[r][tid] = __bfloat162float(
          q[(static_cast<int64_t>(t) * heads_q + hq) * head_dim + tid]);
    }
  }
  __syncthreads();

  for (int j = wave; j < total; j += kWaves) {
    const __hip_bfloat16* kp;
    if (j < n_store) {
      const int slot = (lo + j) % slots;
      kp = k_store + (static_cast<int64_t>(slot) * heads_kv + kvh) * head_dim;
    } else {
      kp = k_block + (static_cast<int64_t>(j - n_store) * heads_kv + kvh) * head_dim;
    }
    float acc[kAttnMaxRatio] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = 0; u < dpl; ++u) {
      const int d = lane * dpl + u;
      const float kval = __bfloat162float(kp[d]);
#pragma unroll
      for (int r = 0; r < kAttnMaxRatio; ++r) {
        if (r < ratio) acc[r] += s_q[r][d] * kval;
      }
    }
#pragma unroll
    for (int r = 0; r < kAttnMaxRatio; ++r) {
      for (int o = 16; o; o >>= 1) acc[r] += __shfl_xor(acc[r], o, 32);
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < kAttnMaxRatio; ++r) {
        if (r < ratio) s_sc[r][j] = acc[r] * scale;
      }
    }
  }
  __syncthreads();

  if (wave < ratio) {
    float m = -INFINITY;
    for (int j = lane; j < total; j += 32) m = fmaxf(m, s_sc[wave][j]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
    float l = 0.0f;
    for (int j = lane; j < total; j += 32) {
      const float e = expf(s_sc[wave][j] - m);
      s_sc[wave][j] = e;
      l += e;
    }
    for (int o = 16; o; o >>= 1) l += __shfl_xor(l, o, 32);
    if (lane == 0) {
      s_m[wave] = m;
      s_l[wave] = l;
    }
  }
  __syncthreads();

  // Pass 2b, key-parallel: kAttnKeyGroups groups of head_dim threads each sweep every kAttnKeyGroups-th key (the serial sweep of up to
  // 2063 keys by 128 threads was latency-bound: ~2.5 ms per layer at a full 2048 window), then the groups' partial outputs are added
  // in a FIXED order (group 0, 1, 2, ...) so the result is reproducible.
  __shared__ float s_part[kAttnKeyGroups][kAttnMaxRatio][kAttnMaxHeadDim];
  {
    const int g = tid / head_dim;
    const int d = tid - g * head_dim;
    if (g < kAttnKeyGroups) {
      float acc[kAttnMaxRatio] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int j = g; j < total; j += kAttnKeyGroups) {
        const __hip_bfloat16* vp;
        if (j < n_store) {
          const int slot = (lo + j) % slots;
          vp = v_store + (static_cast<int64_t>(slot) * heads_kv + kvh) * head_dim;
        } else {
          vp = v_block + (static_cast<int64_t>(j - n_store) * heads_kv + kvh) * head_dim;
        }
        const float vv = __bfloat162float(vp[d]);
#pragma unroll
        for (int r = 0; r < kAttnMaxRatio; ++r) {
          if (r < ratio) acc[r] += s_sc[r][j] * vv;
        }
      }
#pragma unroll
      for (int r = 0; r < kAttnMaxRatio; ++r) s_part[g][r][d] = acc[r];
    }
  }
  __syncthreads();
  if (tid < head_dim) {
    const int d = tid;
    for (int r = 0; r < ratio; ++r) {
      float acc = 0.0f;
#pragma unroll
      for (int g = 0; g < kAttnKeyGroups; ++g) acc += s_part[g][r][d];
      const int hq = kvh * full_ratio + r0 + r;
      out[(static_cast<int64_t>(t) * heads_q + hq) * head_dim + d] = __float2bfloat16(acc / s_l[r]);
    }
  }
}

// ---- plain (non zero-centered) rmsnorm ---------------------------------------------------------
// out = x * rsqrt(mean(x^2) + eps) * w -- NO (1+w). See kernels.h for why this is a separate entry
// point from RmsNormKernel rather than a flag on it.
// In-place (out == x, out_fp32 == 0) is safe for the same reason RmsNormKernel's in-place use is:
// every thread's read of xr[i] in the sum-of-squares loop happens before BlockReduceSum's
// __syncthreads(), which happens before any thread's write in the output loop.
__global__ __launch_bounds__(kThreads) void RmsNormPlainKernel(
    const __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ w, void* __restrict__ out,
    int64_t hidden, float eps, int out_fp32) {
  const int64_t row = blockIdx.x;
  const __hip_bfloat16* xr = x + row * hidden;

  float ss = 0.0f;
  for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
    const float v = __bfloat162float(xr[i]);
    ss += v * v;
  }
  ss = BlockReduceSum(ss);
  const float rstd = rsqrtf(ss / static_cast<float>(hidden) + eps);

  if (out_fp32) {
    float* outr = static_cast<float*>(out) + row * hidden;
    for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
      outr[i] = __bfloat162float(xr[i]) * rstd * __bfloat162float(w[i]);
    }
  } else {
    __hip_bfloat16* outr = static_cast<__hip_bfloat16*>(out) + row * hidden;
    for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
      outr[i] = __float2bfloat16(__bfloat162float(xr[i]) * rstd * __bfloat162float(w[i]));
    }
  }
}

// ==== vision tower device pieces (docs/vision.md) ==============================================

// Grid for an elementwise pass over `n` elements, capped because the kernels below are all
// grid-stride loops: a 9216x4304 GELU would otherwise ask for a grid the driver has to clamp.
unsigned ElementwiseBlocks(int64_t n) {
  const int64_t want = (n + kThreads - 1) / kThreads;
  return static_cast<unsigned>(want < 65535 ? want : 65535);
}

// ---- LayerNorm with weight and bias -----------------------------------------------------------
// Two reduction passes on purpose (mean, then the sum of squared deviations from it) rather than
// the one-pass E[x^2]-E[x]^2 identity -- see kernels.h for why the identity is unusable at the
// depths this runs at. Scalar loads: hidden is 1152 here, three 256-thread trips per pass, and
// this is not the tower's bandwidth bottleneck (the four GEMMs per block are).
__global__ __launch_bounds__(kThreads) void LayerNormKernel(const __hip_bfloat16* __restrict__ x,
                                                              const __hip_bfloat16* __restrict__ w,
                                                              const __hip_bfloat16* __restrict__ b,
                                                              __hip_bfloat16* __restrict__ out,
                                                              int64_t hidden, float eps) {
  const int64_t row = blockIdx.x;
  const __hip_bfloat16* xr = x + row * hidden;
  __hip_bfloat16* outr = out + row * hidden;

  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < hidden; i += kThreads) sum += __bfloat162float(xr[i]);
  const float mean = BlockReduceSum(sum) / static_cast<float>(hidden);

  float ss = 0.0f;
  for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
    const float d = __bfloat162float(xr[i]) - mean;
    ss += d * d;
  }
  const float rstd = rsqrtf(BlockReduceSum(ss) / static_cast<float>(hidden) + eps);

  for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
    const float v = (__bfloat162float(xr[i]) - mean) * rstd;
    outr[i] = __float2bfloat16(v * __bfloat162float(w[i]) + __bfloat162float(b[i]));
  }
}

// ---- bias add ---------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void BiasAddKernel(const __hip_bfloat16* __restrict__ x,
                                                            const __hip_bfloat16* __restrict__ bias,
                                                            __hip_bfloat16* __restrict__ out,
                                                            int64_t rows, int64_t cols) {
  const int64_t n = rows * cols;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * kThreads) {
    out[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(bias[i % cols]));
  }
}

// ---- GELU -------------------------------------------------------------------------------------
// kTanhGelu is the tanh approximation transformers calls `gelu_pytorch_tanh`; kErfGelu is
// `nn.GELU()`'s exact form. Templated rather than branched so neither variant pays for the other.
enum GeluKind { kTanhGelu = 0, kErfGelu = 1 };

__device__ __forceinline__ float GeluTanh(float x) {
  // sqrt(2/pi) to fp32, the same constant ACT2FN["gelu_pytorch_tanh"] uses.
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}
__device__ __forceinline__ float GeluErf(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865476f;
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

template <int KIND>
__global__ __launch_bounds__(kThreads) void GeluKernel(const __hip_bfloat16* __restrict__ x,
                                                         __hip_bfloat16* __restrict__ out,
                                                         int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * kThreads) {
    const float v = __bfloat162float(x[i]);
    out[i] = __float2bfloat16(KIND == kTanhGelu ? GeluTanh(v) : GeluErf(v));
  }
}

// ---- vision axial rope + qkv split -------------------------------------------------------------
// One block per token; each thread owns whole (head, i<half) rotation pairs so the partner element
// is never read by another thread. v is a straight copy out of the fused row's last third.
__global__ void VisionQkvRopeKernel(const __hip_bfloat16* __restrict__ qkv,
                                     const float* __restrict__ cos, const float* __restrict__ sin,
                                     __hip_bfloat16* __restrict__ q_out,
                                     __hip_bfloat16* __restrict__ k_out,
                                     __hip_bfloat16* __restrict__ v_out, int heads, int head_dim) {
  const int64_t t = blockIdx.x;
  const int per = heads * head_dim;          // one projection's width
  const int half = head_dim >> 1;
  const __hip_bfloat16* row = qkv + t * static_cast<int64_t>(3) * per;
  const float* cos_t = cos + t * head_dim;
  const float* sin_t = sin + t * head_dim;
  __hip_bfloat16* qo = q_out + t * per;
  __hip_bfloat16* ko = k_out + t * per;
  __hip_bfloat16* vo = v_out + t * per;

  for (int j = threadIdx.x; j < heads * half; j += blockDim.x) {
    const int h = j / half, i = j % half;
    const int lo = h * head_dim + i, hi = lo + half;
    const float qlo = __bfloat162float(row[lo]), qhi = __bfloat162float(row[hi]);
    const float klo = __bfloat162float(row[per + lo]), khi = __bfloat162float(row[per + hi]);
    const float c0 = cos_t[i], s0 = sin_t[i];
    const float c1 = cos_t[i + half], s1 = sin_t[i + half];
    qo[lo] = __float2bfloat16(qlo * c0 - qhi * s0);
    qo[hi] = __float2bfloat16(qhi * c1 + qlo * s1);
    ko[lo] = __float2bfloat16(klo * c0 - khi * s0);
    ko[hi] = __float2bfloat16(khi * c1 + klo * s1);
  }
  for (int j = threadIdx.x; j < per; j += blockDim.x) vo[j] = row[2 * per + j];
}

// ---- learned position-embedding gather --------------------------------------------------------
__global__ __launch_bounds__(kThreads) void VisionPosEmbedKernel(
    const __hip_bfloat16* __restrict__ table, const int32_t* __restrict__ indices,
    const float* __restrict__ weights, const __hip_bfloat16* __restrict__ x,
    float* __restrict__ out_f32, __hip_bfloat16* __restrict__ out_bf16, int64_t hidden, int taps,
    int64_t table_rows) {
  const int64_t p = blockIdx.x;
  const int32_t* idx = indices + p * taps;
  const float* wt = weights + p * taps;

  for (int64_t d = threadIdx.x; d < hidden; d += kThreads) {
    float acc = 0.0f;
    for (int t = 0; t < taps; ++t) {
      int64_t r = idx[t];
      if (r < 0 || r >= table_rows) r = 0;  // same clamp r4dx_embedding_gather_bf16 uses
      acc += wt[t] * __bfloat162float(table[r * hidden + d]);
    }
    if (out_f32 != nullptr) out_f32[p * hidden + d] = acc;
    if (out_bf16 != nullptr) {
      // `.to(hidden_states.dtype)` rounds the fp32 sum to bf16 FIRST, then adds -- not the other
      // way round. Reproduced exactly (an fp32 add followed by one rounding is a different result).
      const float pe = __bfloat162float(__float2bfloat16(acc));
      out_bf16[p * hidden + d] = __float2bfloat16(__bfloat162float(x[p * hidden + d]) + pe);
    }
  }
}

// Per-stream partial scratch of the multi-workgroup argmax: [kArgmaxMaxRows][kArgmaxMaxBlocks] fp32
// values then the same count of int32 indices. Keyed on the stream handle (the TP ranks, or an MTP head
// and its model, may launch from different streams, even of one device, at the same time), allocated on
// the stream's own device at its first argmax and never freed (a few KB per stream; freeing at static
// destruction would run after the HIP runtime's own teardown).
struct ArgmaxScratch {
  float* v;
  int32_t* i;
};
ArgmaxScratch GetArgmaxScratch(hipStream_t stream) {
  static std::mutex mu;
  static std::unordered_map<hipStream_t, void*> by_stream;
  std::lock_guard<std::mutex> lock(mu);
  auto it = by_stream.find(stream);
  if (it == by_stream.end()) {
    void* p = nullptr;
    R4DX_HIP_CHECK(hipMalloc(&p, kArgmaxMaxRows * kArgmaxMaxBlocks * (sizeof(float) + sizeof(int32_t))));
    it = by_stream.emplace(stream, p).first;
  }
  float* v = static_cast<float*>(it->second);
  return {v, reinterpret_cast<int32_t*>(v + kArgmaxMaxRows * kArgmaxMaxBlocks)};
}

// rows rows of `vocab` entries (row r at logits + r * row_stride), result of row r at out_idx[r *
// out_idx_stride] (and out_val[r * out_val_stride] when out_val is non-null).
template <typename T>
void LaunchArgmaxMulti(const T* logits, int64_t row_stride, int32_t* out_idx, int64_t out_idx_stride,
                       float* out_val, int64_t out_val_stride, int rows, int64_t vocab,
                       hipStream_t stream) {
  if (rows <= 0 || vocab <= 0) return;
  if (rows > kArgmaxMaxRows) {
    throw std::runtime_error("r4dx argmax: at most " + std::to_string(kArgmaxMaxRows) +
                             " rows per launch, got " + std::to_string(rows));
  }
  const int64_t per_block = static_cast<int64_t>(kThreads) * kArgmaxPerThread;
  const int nblocks = static_cast<int>(std::min<int64_t>((vocab + per_block - 1) / per_block, kArgmaxMaxBlocks));
  const ArgmaxScratch scratch = GetArgmaxScratch(stream);
  CountLaunches(2);
  hipLaunchKernelGGL(ArgmaxPartialKernel<T>, dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, stream, logits, row_stride, scratch.v, scratch.i, vocab);
  R4DX_HIP_CHECK(hipGetLastError());
  hipLaunchKernelGGL(ArgmaxFinalKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0, stream,
                     scratch.v, scratch.i, nblocks, out_idx, out_idx_stride, out_val, out_val_stride);
  R4DX_HIP_CHECK(hipGetLastError());
}

// ---- Fused W4A8 producers (exact A8_frag [mtile][kt][lane][8] + split-plane SA [2, K/G, M_pad]) ----
template <int G>
__device__ __forceinline__ void W4a8QuantHalfWave(float v0, float v1, float v2, float v3, int m,
                                                  int kb, int k_4, int KT, int M_pad,
                                                  int groups_total, signed char* __restrict__ A8,
                                                  float* __restrict__ SA) {
  float maxabs = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  float sum = (v0 + v1) + (v2 + v3);
  if constexpr (G == 128) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      maxabs = fmaxf(maxabs, __shfl_xor(maxabs, off, 32));
      sum += __shfl_xor(sum, off, 32);
    }
    if ((threadIdx.x & 31) == 0) {
      const int g = kb >> 1;
      SA[(size_t)g * M_pad + m] = (maxabs / 127.0f) * 0.0625f;
      SA[(size_t)(groups_total + g) * M_pad + m] = sum;
    }
  } else if constexpr (G == 64) {
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      maxabs = fmaxf(maxabs, __shfl_xor(maxabs, off, 32));
      sum += __shfl_xor(sum, off, 32);
    }
    if (k_4 == 0) {
      SA[(size_t)kb * M_pad + m] = (maxabs / 127.0f) * 0.0625f;
      SA[(size_t)(groups_total + kb) * M_pad + m] = sum;
    }
  } else {
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      maxabs = fmaxf(maxabs, __shfl_xor(maxabs, off, 32));
      sum += __shfl_xor(sum, off, 32);
    }
    if ((k_4 & 7) == 0) {
      const int g = kb * 2 + (k_4 >> 3);
      SA[(size_t)g * M_pad + m] = (maxabs / 127.0f) * 0.0625f;
      SA[(size_t)(groups_total + g) * M_pad + m] = sum;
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

  const unsigned p = ((unsigned)(unsigned char)(signed char)q0) |
                     (((unsigned)(unsigned char)(signed char)q1) << 8) |
                     (((unsigned)(unsigned char)(signed char)q2) << 16) |
                     (((unsigned)(unsigned char)(signed char)q3) << 24);
  const int s = k_4 >> 2;
  const int m4 = k_4 & 3;
  const int h = m4 & 1;
  const int e0 = 4 * (m4 >> 1);
  const int kt = kb * 4 + s;
  const int lane_l = (m & 15) + 16 * h;
  *(unsigned*)(A8 + (((size_t)(m >> 4) * KT + kt) * 32 + lane_l) * 8 + e0) = p;
}

template <int G>
__global__ __launch_bounds__(kThreads) void RmsNormW4a8Kernel(
    const __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out_bf16, signed char* __restrict__ A8, float* __restrict__ SA,
    int64_t hidden, float eps, int M_pad) {
  const int m = (int)blockIdx.x;
  const int k_4 = threadIdx.x & 15;
  const int hw = threadIdx.x >> 4;
  const int kpb = (int)(hidden / 64);
  const int KT = (int)(hidden >> 4);
  const int groups_total = (int)(hidden / G);

  const __hip_bfloat16* xr = x + (size_t)m * hidden;
  float sum_sq = 0.0f;
  const uint4* __restrict__ xr4 = reinterpret_cast<const uint4*>(xr);
  const int64_t n4 = hidden >> 3;
  for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
    const uint4 c = xr4[i];
    const unsigned dw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __hip_bfloat16 lo, hi;
      UnpackBf16x2(dw[j], &lo, &hi);
      const float fl = __bfloat162float(lo), fh = __bfloat162float(hi);
      sum_sq += fl * fl + fh * fh;
    }
  }
  const float total = BlockReduceSum(sum_sq);
  const float rstd = rsqrtf(total / static_cast<float>(hidden) + eps);

  __hip_bfloat16* orow = out_bf16 ? (out_bf16 + (size_t)m * hidden) : nullptr;
  for (int kb = hw; kb < kpb; kb += 16) {
    const int64_t k0 = (int64_t)kb * 64 + k_4 * 4;
    const uint2 rx = *(const uint2*)(xr + k0);
    const uint2 rw = *(const uint2*)(w + k0);
    __hip_bfloat16 x0, x1, x2, x3, w0, w1, w2, w3;
    UnpackBf16x2(rx.x, &x0, &x1);
    UnpackBf16x2(rx.y, &x2, &x3);
    UnpackBf16x2(rw.x, &w0, &w1);
    UnpackBf16x2(rw.y, &w2, &w3);
    const __hip_bfloat16 y0 = __float2bfloat16(__bfloat162float(x0) * rstd * (1.0f + __bfloat162float(w0)));
    const __hip_bfloat16 y1 = __float2bfloat16(__bfloat162float(x1) * rstd * (1.0f + __bfloat162float(w1)));
    const __hip_bfloat16 y2 = __float2bfloat16(__bfloat162float(x2) * rstd * (1.0f + __bfloat162float(w2)));
    const __hip_bfloat16 y3 = __float2bfloat16(__bfloat162float(x3) * rstd * (1.0f + __bfloat162float(w3)));
    if (orow != nullptr) {
      *(uint2*)(orow + k0) = make_uint2(PackBf16x2(y0, y1), PackBf16x2(y2, y3));
    }
    W4a8QuantHalfWave<G>(__bfloat162float(y0), __bfloat162float(y1), __bfloat162float(y2),
                         __bfloat162float(y3), m, kb, k_4, KT, M_pad, groups_total, A8, SA);
  }
}

template <int G>
__global__ __launch_bounds__(kThreads) void PostNormResPreNormW4a8Kernel(
    const __hip_bfloat16* __restrict__ sub, const __hip_bfloat16* __restrict__ post_w,
    __hip_bfloat16* __restrict__ h, const __hip_bfloat16* __restrict__ pre_w,
    signed char* __restrict__ A8, float* __restrict__ SA, int64_t hidden, float post_eps,
    float pre_eps, int M_pad) {
  const int m = (int)blockIdx.x;
  const int k_4 = threadIdx.x & 15;
  const int hw = threadIdx.x >> 4;
  const int kpb = (int)(hidden / 64);
  const int KT = (int)(hidden >> 4);
  const int groups_total = (int)(hidden / G);

  const __hip_bfloat16* srow = sub + (size_t)m * hidden;
  __hip_bfloat16* hrow = h + (size_t)m * hidden;
  const uint4* __restrict__ sr4 = reinterpret_cast<const uint4*>(srow);
  const uint4* __restrict__ pw4 = reinterpret_cast<const uint4*>(post_w);
  uint4* __restrict__ hr4 = reinterpret_cast<uint4*>(hrow);
  const int64_t n4 = hidden >> 3;

  float sum_sq_post = 0.0f;
  for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
    const uint4 c = sr4[i];
    const unsigned dw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __hip_bfloat16 lo, hi;
      UnpackBf16x2(dw[j], &lo, &hi);
      const float fl = __bfloat162float(lo), fh = __bfloat162float(hi);
      sum_sq_post += fl * fl + fh * fh;
    }
  }
  const float rstd_post = rsqrtf(BlockReduceSum(sum_sq_post) / static_cast<float>(hidden) + post_eps);

  float sum_sq_pre = 0.0f;
  for (int64_t i = threadIdx.x; i < n4; i += kThreads) {
    const uint4 cs = sr4[i];
    const uint4 cw = pw4[i];
    const uint4 ch = hr4[i];
    const unsigned ds[4] = {cs.x, cs.y, cs.z, cs.w};
    const unsigned dw[4] = {cw.x, cw.y, cw.z, cw.w};
    const unsigned dh[4] = {ch.x, ch.y, ch.z, ch.w};
    unsigned out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __hip_bfloat16 s0, s1, w0, w1, h0, h1;
      UnpackBf16x2(ds[j], &s0, &s1);
      UnpackBf16x2(dw[j], &w0, &w1);
      UnpackBf16x2(dh[j], &h0, &h1);
      const __hip_bfloat16 n0 = __float2bfloat16(__bfloat162float(s0) * rstd_post * (1.0f + __bfloat162float(w0)));
      const __hip_bfloat16 n1 = __float2bfloat16(__bfloat162float(s1) * rstd_post * (1.0f + __bfloat162float(w1)));
      const __hip_bfloat16 o0 = __float2bfloat16(__bfloat162float(h0) + __bfloat162float(n0));
      const __hip_bfloat16 o1 = __float2bfloat16(__bfloat162float(h1) + __bfloat162float(n1));
      const float f0 = __bfloat162float(o0), f1 = __bfloat162float(o1);
      sum_sq_pre += f0 * f0 + f1 * f1;
      out[j] = PackBf16x2(o0, o1);
    }
    hr4[i] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  const float rstd_pre = rsqrtf(BlockReduceSum(sum_sq_pre) / static_cast<float>(hidden) + pre_eps);

  for (int kb = hw; kb < kpb; kb += 16) {
    const int64_t k0 = (int64_t)kb * 64 + k_4 * 4;
    const uint2 rx = *(const uint2*)(hrow + k0);
    const uint2 rw = *(const uint2*)(pre_w + k0);
    __hip_bfloat16 x0, x1, x2, x3, w0, w1, w2, w3;
    UnpackBf16x2(rx.x, &x0, &x1);
    UnpackBf16x2(rx.y, &x2, &x3);
    UnpackBf16x2(rw.x, &w0, &w1);
    UnpackBf16x2(rw.y, &w2, &w3);
    const __hip_bfloat16 y0 = __float2bfloat16(__bfloat162float(x0) * rstd_pre * (1.0f + __bfloat162float(w0)));
    const __hip_bfloat16 y1 = __float2bfloat16(__bfloat162float(x1) * rstd_pre * (1.0f + __bfloat162float(w1)));
    const __hip_bfloat16 y2 = __float2bfloat16(__bfloat162float(x2) * rstd_pre * (1.0f + __bfloat162float(w2)));
    const __hip_bfloat16 y3 = __float2bfloat16(__bfloat162float(x3) * rstd_pre * (1.0f + __bfloat162float(w3)));
    W4a8QuantHalfWave<G>(__bfloat162float(y0), __bfloat162float(y1), __bfloat162float(y2),
                         __bfloat162float(y3), m, kb, k_4, KT, M_pad, groups_total, A8, SA);
  }
}

__global__ __launch_bounds__(64) void GlimmerQkNormRopeKvWriteKernel(
    __hip_bfloat16* __restrict__ q, __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v, const int32_t* __restrict__ pos_ids,
    __hip_bfloat16* __restrict__ kv_cache, int heads_q, int heads_kv, float eps, int use_rope,
    float theta, int block_size, int64_t kv_block_stride, int64_t kv_head_stride,
    int kv_ring_cap) {
  constexpr int kD = 128;
  constexpr int kHalf = 64;
  const int t = (int)blockIdx.x;
  const int hy = (int)blockIdx.y;
  const int d = (int)threadIdx.x;
  const bool is_q = (hy < heads_q);
  __hip_bfloat16* row = is_q ? (q + ((int64_t)t * heads_q + hy) * kD)
                             : (k + ((int64_t)t * heads_kv + (hy - heads_q)) * kD);

  float x0 = __bfloat162float(row[d]);
  float x1 = __bfloat162float(row[d + kHalf]);
  float sum_sq = x0 * x0 + x1 * x1;
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor(sum_sq, off, 32);
  __shared__ float smem[2];
  if ((d & 31) == 0) smem[d >> 5] = sum_sq;
  __syncthreads();
  const float total = smem[0] + smem[1];
  const float rstd = rsqrtf(total * (1.0f / 128.0f) + eps);

  __hip_bfloat16 b0 = __float2bfloat16(x0 * rstd);
  __hip_bfloat16 b1 = __float2bfloat16(x1 * rstd);
  if (use_rope) {
    const float pos = static_cast<float>(pos_ids[t]);
    const float inv_freq = exp2f(-(2.0f * d) / 128.0f * log2f(theta));
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    const float fx0 = __bfloat162float(b0);
    const float fx1 = __bfloat162float(b1);
    b0 = __float2bfloat16(fx0 * c - fx1 * s);
    b1 = __float2bfloat16(fx1 * c + fx0 * s);
  }
  if (is_q) {
    row[d] = b0;
    row[d + kHalf] = b1;
  } else {
    const int kh = hy - heads_q;
    row[d] = b0;
    row[d + kHalf] = b1;
    const int pos = pos_ids[t];
    if (pos >= 0) {
      const int slot = (kv_ring_cap > 0) ? (pos % kv_ring_cap) : pos;
      const __hip_bfloat16* vrow = v + ((int64_t)t * heads_kv + kh) * kD;
      const int64_t base = (int64_t)(slot / block_size) * kv_block_stride +
                           (int64_t)kh * kv_head_stride +
                           (int64_t)(slot % block_size) * 2 * kD;
      kv_cache[base + d] = b0;
      kv_cache[base + d + kHalf] = b1;
      kv_cache[base + kD + d] = vrow[d];
      kv_cache[base + kD + d + kHalf] = vrow[d + kHalf];
    }
  }
}

template <int G>
__global__ __launch_bounds__(kThreads) void SiluMulW4a8Kernel(
    const __hip_bfloat16* __restrict__ gate_up, signed char* __restrict__ A8,
    float* __restrict__ SA, int64_t intermediate, int64_t in_row_stride, int M_pad) {
  const int k_4 = threadIdx.x & 15;
  const int kb = (int)blockIdx.x * 16 + (threadIdx.x >> 4);
  const int kpb = (int)(intermediate / 64);
  if (kb >= kpb) return;

  const int m = (int)blockIdx.y;
  const int KT = (int)(intermediate >> 4);
  const int groups_total = (int)(intermediate / G);
  const int64_t k0 = (int64_t)kb * 64 + k_4 * 4;
  const __hip_bfloat16* gr = gate_up + (size_t)m * in_row_stride;
  const uint2 rg = *(const uint2*)(gr + k0);
  const uint2 ru = *(const uint2*)(gr + intermediate + k0);
  __hip_bfloat16 g0, g1, g2, g3, u0, u1, u2, u3;
  UnpackBf16x2(rg.x, &g0, &g1);
  UnpackBf16x2(rg.y, &g2, &g3);
  UnpackBf16x2(ru.x, &u0, &u1);
  UnpackBf16x2(ru.y, &u2, &u3);
  const float fg0 = __bfloat162float(g0), fg1 = __bfloat162float(g1);
  const float fg2 = __bfloat162float(g2), fg3 = __bfloat162float(g3);
  const __hip_bfloat16 y0 = __float2bfloat16((fg0 * Sigmoid(fg0)) * __bfloat162float(u0));
  const __hip_bfloat16 y1 = __float2bfloat16((fg1 * Sigmoid(fg1)) * __bfloat162float(u1));
  const __hip_bfloat16 y2 = __float2bfloat16((fg2 * Sigmoid(fg2)) * __bfloat162float(u2));
  const __hip_bfloat16 y3 = __float2bfloat16((fg3 * Sigmoid(fg3)) * __bfloat162float(u3));
  W4a8QuantHalfWave<G>(__bfloat162float(y0), __bfloat162float(y1), __bfloat162float(y2),
                       __bfloat162float(y3), m, kb, k_4, KT, M_pad, groups_total, A8, SA);
}

template <int G>
__global__ __launch_bounds__(kThreads) void AttnGateMulW4a8Kernel(
    const __hip_bfloat16* __restrict__ attn_out, const __hip_bfloat16* __restrict__ gate,
    signed char* __restrict__ A8, float* __restrict__ SA, int64_t K, int M_pad) {
  const int k_4 = threadIdx.x & 15;
  const int kb = (int)blockIdx.x * 16 + (threadIdx.x >> 4);
  const int kpb = (int)(K / 64);
  if (kb >= kpb) return;

  const int m = (int)blockIdx.y;
  const int KT = (int)(K >> 4);
  const int groups_total = (int)(K / G);
  const int64_t k0 = (int64_t)kb * 64 + k_4 * 4;
  const uint2 ra = *(const uint2*)(attn_out + (size_t)m * K + k0);
  const uint2 rg = *(const uint2*)(gate + (size_t)m * K + k0);
  __hip_bfloat16 a0, a1, a2, a3, g0, g1, g2, g3;
  UnpackBf16x2(ra.x, &a0, &a1);
  UnpackBf16x2(ra.y, &a2, &a3);
  UnpackBf16x2(rg.x, &g0, &g1);
  UnpackBf16x2(rg.y, &g2, &g3);
  const __hip_bfloat16 y0 = __float2bfloat16(__bfloat162float(a0) * Sigmoid(__bfloat162float(g0)));
  const __hip_bfloat16 y1 = __float2bfloat16(__bfloat162float(a1) * Sigmoid(__bfloat162float(g1)));
  const __hip_bfloat16 y2 = __float2bfloat16(__bfloat162float(a2) * Sigmoid(__bfloat162float(g2)));
  const __hip_bfloat16 y3 = __float2bfloat16(__bfloat162float(a3) * Sigmoid(__bfloat162float(g3)));
  W4a8QuantHalfWave<G>(__bfloat162float(y0), __bfloat162float(y1), __bfloat162float(y2),
                       __bfloat162float(y3), m, kb, k_4, KT, M_pad, groups_total, A8, SA);
}

}  // namespace

extern "C" {

void r4dx_rmsnorm_bf16(int64_t x, int64_t weight, int64_t out, int64_t rows, int64_t hidden,
                        float eps, int64_t stream, int epilogue, int64_t epilogue_out) {
  if (rows <= 0) return;
  CheckEpiloguePrecondition(epilogue);
  CountLaunches(1);
  hipLaunchKernelGGL(RmsNormKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)x, (const __hip_bfloat16*)weight,
                     (__hip_bfloat16*)out, hidden, eps, epilogue, (void*)epilogue_out);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_residual_rmsnorm_bf16(int64_t x, int64_t residual, int64_t weight,
                                 int64_t out_residual, int64_t out_normed, int64_t rows,
                                 int64_t hidden, float eps, int64_t stream, int epilogue,
                                 int64_t epilogue_out) {
  if (rows <= 0) return;
  CheckEpiloguePrecondition(epilogue);
  CountLaunches(1);
  hipLaunchKernelGGL(ResidualRmsNormKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)x,
                     (const __hip_bfloat16*)residual, (const __hip_bfloat16*)weight,
                     (__hip_bfloat16*)out_residual, (__hip_bfloat16*)out_normed, hidden, eps,
                     epilogue, (void*)epilogue_out);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_residual_add_bf16(int64_t a, int64_t b, int64_t out, int64_t n, int64_t stream) {
  if (n <= 0) return;
  CountLaunches(1);
  unsigned blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(ResidualAddKernel, dim3(blocks), dim3(kThreads), 0, (hipStream_t)stream,
                     (const __hip_bfloat16*)a, (const __hip_bfloat16*)b, (__hip_bfloat16*)out, n);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_silu_mul_bf16(int64_t gate_up, int64_t out, int64_t rows, int64_t intermediate,
                         int64_t in_row_stride, int64_t stream, int epilogue,
                         int64_t epilogue_out) {
  if (rows <= 0 || intermediate <= 0) return;
  CheckEpiloguePrecondition(epilogue);
  CountLaunches(1);
  hipLaunchKernelGGL(SiluMulKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)gate_up, (__hip_bfloat16*)out,
                     intermediate, in_row_stride, epilogue, (void*)epilogue_out);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_silu_mul_wide_bf16(int64_t gate_up, int64_t out, int64_t rows, int64_t intermediate,
                              int64_t in_row_stride, int64_t stream) {
  if (rows <= 0 || intermediate <= 0) return;
  CountLaunches(1);
  const int64_t chunks = (intermediate + kSiluWideChunk - 1) / kSiluWideChunk;
  hipLaunchKernelGGL(SiluMulWideKernel,
                     dim3(static_cast<unsigned>(rows), static_cast<unsigned>(chunks)),
                     dim3(kThreads), 0, (hipStream_t)stream, (const __hip_bfloat16*)gate_up,
                     (__hip_bfloat16*)out, intermediate, in_row_stride);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_silu_mul_split_bf16(int64_t gate, int64_t up, int64_t out, int64_t rows,
                              int64_t intermediate, int64_t stream) {
  if (rows <= 0 || intermediate <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL(SiluMulSplitKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)gate, (const __hip_bfloat16*)up,
                     (__hip_bfloat16*)out, intermediate);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_copy_bf16(int64_t src, int64_t dst, int64_t n, int64_t stream) {
  if (n <= 0) return;
  CountLaunches(1);
  const int64_t work = (n % 8 == 0) ? (n >> 3) : n;
  const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(256, (work + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(CopyBf16Kernel, dim3(blocks), dim3(kThreads), 0, (hipStream_t)stream,
                     (const uint16_t*)src, (uint16_t*)dst, n);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_copy_i32(int64_t src, int64_t dst, int64_t n, int64_t stream) {
  if (n <= 0) return;
  CountLaunches(1);
  const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(64, (n + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(CopyI32Kernel, dim3(blocks), dim3(kThreads), 0, (hipStream_t)stream,
                     (const int32_t*)src, (int32_t*)dst, n);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_silu_mul_hadamard_bf16(int64_t gate_up, int64_t out, int64_t rows, int64_t intermediate,
                                  int64_t in_row_stride, int64_t stream, int epilogue,
                                  int64_t epilogue_out, int64_t signs, int block) {
  using namespace r4dx::kernels::hadamard;
  if (!IsPow2(block) || block < 2 || block > kSiluHadMaxBlock) {
    throw std::runtime_error("r4dx_silu_mul_hadamard_bf16: block must be a power of two in [2, " +
                             std::to_string(kSiluHadMaxBlock) + "], got " + std::to_string(block));
  }
  if (intermediate <= 0 || intermediate % block != 0) {
    throw std::runtime_error("r4dx_silu_mul_hadamard_bf16: intermediate (" +
                             std::to_string(intermediate) + ") must be a positive multiple of block (" +
                             std::to_string(block) + ")");
  }
  if (rows <= 0) return;
  if (signs == 0) throw std::runtime_error("r4dx_silu_mul_hadamard_bf16: signs must be non-null");
  CheckEpiloguePrecondition(epilogue);
  const int log2_block = Log2Pow2(block);
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(block)));
  CountLaunches(1);
  hipLaunchKernelGGL(SiluMulHadamardBlockKernel,
                     dim3(static_cast<unsigned>(rows), static_cast<unsigned>(intermediate / block)),
                     dim3(ThreadsForBlock(block)), 0, (hipStream_t)stream,
                     (const __hip_bfloat16*)gate_up, (__hip_bfloat16*)out, intermediate,
                     in_row_stride, (const float*)signs, block, log2_block, scale, epilogue,
                     (void*)epilogue_out);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_rope_partial_mrope_bf16(int64_t q, int64_t k, int64_t pos_ids, int tokens, int heads_q,
                                   int heads_k, int head_dim, int rotary_dim, float theta,
                                   int64_t stream) {
  if (tokens <= 0) return;
  CountLaunches(1);
  int threads = rotary_dim / 2;
  if (threads > 256) threads = 256;
  if (threads < 1) threads = 1;
  hipLaunchKernelGGL(RopePartialMropeKernel, dim3(static_cast<unsigned>(tokens)), dim3(threads), 0,
                     (hipStream_t)stream, (__hip_bfloat16*)q, (__hip_bfloat16*)k,
                     (const int32_t*)pos_ids, heads_q, heads_k, head_dim, rotary_dim, theta);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_rope_partial_mrope3_bf16(int64_t q, int64_t k, int64_t pos_ids3, int tokens, int heads_q,
                                    int heads_k, int head_dim, int rotary_dim, float theta,
                                    int sec_t, int sec_h, int sec_w, int64_t stream) {
  if (tokens <= 0) return;
  if (rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > head_dim) {
    throw std::runtime_error("r4dx_rope_partial_mrope3_bf16: rotary_dim must be even and in (0, "
                              "head_dim], got " + std::to_string(rotary_dim));
  }
  if (sec_t < 0 || sec_h < 0 || sec_w < 0 || sec_t + sec_h + sec_w != rotary_dim / 2) {
    throw std::runtime_error(
        "r4dx_rope_partial_mrope3_bf16: mrope sections must be non-negative and sum to "
        "rotary_dim/2 (" + std::to_string(rotary_dim / 2) + "), got [" + std::to_string(sec_t) +
        "," + std::to_string(sec_h) + "," + std::to_string(sec_w) + "]");
  }
  CountLaunches(1);
  int threads = rotary_dim / 2;
  if (threads > 256) threads = 256;
  if (threads < 1) threads = 1;
  hipLaunchKernelGGL(RopePartialMrope3Kernel, dim3(static_cast<unsigned>(tokens)), dim3(threads), 0,
                     (hipStream_t)stream, (__hip_bfloat16*)q, (__hip_bfloat16*)k,
                     (const int32_t*)pos_ids3, tokens, heads_q, heads_k, head_dim, rotary_dim,
                     theta, sec_h, sec_w);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_kv_write_paged_fp8_hnd(int64_t k_new, int64_t v_new, int64_t slot_mapping,
                                  int64_t k_descale, int64_t v_descale, int64_t kv_cache, int T,
                                  int kv_heads, int head_dim, int block_size,
                                  int64_t kv_block_stride, int64_t kv_head_stride,
                                  int64_t stream) {
  if (T <= 0 || kv_heads <= 0) return;
  CountLaunches(1);
  int threads = head_dim < 256 ? head_dim : 256;
  hipLaunchKernelGGL(KvWritePagedFp8Kernel, dim3(static_cast<unsigned>(T), static_cast<unsigned>(kv_heads)),
                     dim3(threads), 0, (hipStream_t)stream, (const __hip_bfloat16*)k_new,
                     (const __hip_bfloat16*)v_new, (const int32_t*)slot_mapping,
                     (const float*)k_descale, (const float*)v_descale, (uint8_t*)kv_cache,
                     kv_heads, head_dim, block_size, kv_block_stride, kv_head_stride);
  R4DX_HIP_CHECK(hipGetLastError());
}

int r4dx_attn_precore_supported(int head_dim, int rotary_dim, int64_t qg, int64_t k, int64_t q_norm,
                                 int64_t k_norm, int64_t q_out, int64_t gate_out) {
  if (head_dim <= 0 || head_dim % 8 != 0 || head_dim > kPrecoreMaxHeadDim) return 0;
  if (rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > head_dim) return 0;
  for (const int64_t p : {qg, k, q_norm, k_norm, q_out, gate_out}) {
    if (p == 0 || p % 16 != 0) return 0;
  }
  return 1;
}

void r4dx_attn_precore_bf16(int64_t qg, int64_t k, int64_t v, int64_t q_norm, int64_t k_norm,
                             int64_t positions, int64_t q_out, int64_t gate_out, int64_t k_descale,
                             int64_t v_descale, int64_t kv_cache, int T, int heads_q, int heads_k,
                             int head_dim, int rotary_dim, float theta, float eps, int block_size,
                             int64_t kv_block_stride, int64_t kv_head_stride, int64_t stream) {
  if (T <= 0 || heads_q <= 0 || heads_k <= 0) return;
  if (!r4dx_attn_precore_supported(head_dim, rotary_dim, qg, k, q_norm, k_norm, q_out, gate_out)) {
    throw std::runtime_error(
        "r4dx_attn_precore_bf16: needs head_dim % 8 == 0 and <= 256, an even rotary_dim in "
        "(0, head_dim], and 16-byte aligned qg / k / norm weights / q / gate (the one-launch chain is "
        "the replaced kernels' vector path)");
  }
  CountLaunches(1);
  hipLaunchKernelGGL(AttnPrecoreKernel, dim3(static_cast<unsigned>(T), static_cast<unsigned>(heads_q + heads_k)),
                     dim3(32), 0, (hipStream_t)stream, (const __hip_bfloat16*)qg,
                     (const __hip_bfloat16*)k, (const __hip_bfloat16*)v, (const __hip_bfloat16*)q_norm,
                     (const __hip_bfloat16*)k_norm, (const int32_t*)positions, (__hip_bfloat16*)q_out,
                     (__hip_bfloat16*)gate_out, (const float*)k_descale, (const float*)v_descale,
                     (uint8_t*)kv_cache, heads_q, heads_k, head_dim, rotary_dim, theta, eps, block_size,
                     kv_block_stride, kv_head_stride);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_argmax_val_f32_single(int64_t logits, int64_t out_idx, int64_t out_val, int64_t vocab,
                                 int64_t stream) {
  if (vocab <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL(ArgmaxKernel, dim3(1), dim3(kThreads), 0, (hipStream_t)stream,
                     (const float*)logits, (int32_t*)out_idx, (float*)out_val, vocab);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_argmax_rows_f32(int64_t logits, int64_t row_stride, int64_t out_idx, int64_t out_val,
                           int64_t out_stride, int64_t rows, int64_t vocab, int64_t stream) {
  if (rows <= 0 || vocab <= 0) return;
  if (r4dx::core::DecodeLegacy(r4dx::core::DecodeItem::kArgmax)) {
    for (int64_t r = 0; r < rows; ++r) {
      r4dx_argmax_val_f32_single(logits + r * row_stride * static_cast<int64_t>(sizeof(float)),
                                  out_idx + r * out_stride * static_cast<int64_t>(sizeof(int32_t)),
                                  out_val == 0 ? 0
                                               : out_val + r * out_stride * static_cast<int64_t>(sizeof(float)),
                                  vocab, stream);
    }
    return;
  }
  for (int64_t r0 = 0; r0 < rows; r0 += kArgmaxMaxRows) {  // more rows than the scratch holds: in groups
    const int n = static_cast<int>(std::min<int64_t>(kArgmaxMaxRows, rows - r0));
    LaunchArgmaxMulti<float>(
        reinterpret_cast<const float*>(logits) + r0 * row_stride, row_stride,
        reinterpret_cast<int32_t*>(out_idx) + r0 * out_stride, out_stride,
        out_val == 0 ? nullptr : reinterpret_cast<float*>(out_val) + r0 * out_stride, out_stride, n, vocab,
        (hipStream_t)stream);
  }
}

void r4dx_argmax_f32(int64_t logits, int64_t out_idx, int64_t vocab, int64_t stream) {
  r4dx_argmax_rows_f32(logits, vocab, out_idx, /*out_val=*/0, /*out_stride=*/1, /*rows=*/1, vocab, stream);
}

void r4dx_argmax_val_f32(int64_t logits, int64_t out_idx, int64_t out_val, int64_t vocab,
                          int64_t stream) {
  r4dx_argmax_rows_f32(logits, vocab, out_idx, out_val, /*out_stride=*/1, /*rows=*/1, vocab, stream);
}

void r4dx_argmax_val_bf16(int64_t logits, int64_t out_idx, int64_t out_val, int64_t vocab,
                           int64_t stream) {
  LaunchArgmaxMulti<__hip_bfloat16>(reinterpret_cast<const __hip_bfloat16*>(logits), vocab,
                                    reinterpret_cast<int32_t*>(out_idx), 1,
                                    reinterpret_cast<float*>(out_val), 1, 1, vocab, (hipStream_t)stream);
}

void r4dx_argmax_bf16(int64_t logits, int64_t out_idx, int64_t vocab, int64_t stream) {
  r4dx_argmax_val_bf16(logits, out_idx, /*out_val=*/0, vocab, stream);
}

void r4dx_embedding_gather_bf16(int64_t table, int64_t ids, int64_t out, int64_t n, int64_t hidden,
                                 int64_t vocab, int64_t stream) {
  if (n <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL(EmbeddingGatherKernel, dim3(static_cast<unsigned>(n)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)table, (const int32_t*)ids,
                     (__hip_bfloat16*)out, hidden, vocab);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_gather_i32(int64_t table, int64_t idx, int64_t out, int64_t n, int64_t table_size,
                      int64_t stream) {
  if (n <= 0) return;
  CountLaunches(1);
  const unsigned threads = n < 32 ? static_cast<unsigned>(n) : 32u;
  const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
  hipLaunchKernelGGL(GatherI32Kernel, dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                     (const int32_t*)table, (const int32_t*)idx, (int32_t*)out, n, table_size);
  R4DX_HIP_CHECK(hipGetLastError());
}

// ================ DFlash2 drafter device pieces (docs/dflash2.md "Kernels") ====================

void r4dx_rope_neox_bf16(int64_t q, int64_t k, int64_t pos_ids, int rows, int heads_q, int heads_k,
                          int head_dim, float theta, int64_t stream) {
  if (rows <= 0 || (heads_q <= 0 && heads_k <= 0)) return;
  if (head_dim <= 0 || (head_dim % 2) != 0) {
    throw std::runtime_error("r4dx_rope_neox_bf16: head_dim must be positive and even, got " +
                              std::to_string(head_dim));
  }
  CountLaunches(1);
  int threads = head_dim / 2;
  if (threads > 256) threads = 256;
  hipLaunchKernelGGL(RopeNeoxKernel, dim3(static_cast<unsigned>(rows)), dim3(threads), 0,
                     (hipStream_t)stream, (__hip_bfloat16*)q, (__hip_bfloat16*)k,
                     (const int32_t*)pos_ids, heads_q > 0 ? heads_q : 0, heads_k > 0 ? heads_k : 0,
                     head_dim, theta);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_topk16_f32(int64_t logits, int64_t out_ids, int64_t out_vals, int rows, int64_t vocab,
                      int64_t stream) {
  if (rows <= 0) return;
  if (vocab < kTopK) {
    throw std::runtime_error("r4dx_topk16_f32: vocab must be >= 16, got " + std::to_string(vocab));
  }
  CountLaunches(1);
  hipLaunchKernelGGL(Topk16Kernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const float*)logits, (int32_t*)out_ids,
                     (float*)out_vals, vocab);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_topk_lse_f32(int64_t logits, int64_t out_ids, int64_t out_vals, int64_t out_lse,
                        int rows, int64_t vocab, float inv_temperature, int64_t stream) {
  r4dx_topk_lse_f32_ws(logits, out_ids, out_vals, out_lse, rows, vocab, inv_temperature, stream,
                       /*workspace=*/0);
}

int64_t r4dx_topk_lse_workspace_bytes() { return kSummaryWsBytes; }

void r4dx_topk_lse_f32_ws(int64_t logits, int64_t out_ids, int64_t out_vals, int64_t out_lse,
                           int rows, int64_t vocab, float inv_temperature, int64_t stream,
                           int64_t workspace) {
  if (rows <= 0) return;
  if (workspace % 16 != 0) {
    throw std::runtime_error("r4dx_topk_lse_f32_ws: workspace must be 16-byte aligned");
  }
  // workspace == 0: the module scratch (a null ws_ids makes both kernels use it).
  uint8_t* const ws = reinterpret_cast<uint8_t*>(workspace);
  int32_t* const ws_ids = ws != nullptr ? reinterpret_cast<int32_t*>(ws + kSummaryWsIdsOff) : nullptr;
  float* const ws_vals = ws != nullptr ? reinterpret_cast<float*>(ws + kSummaryWsValsOff) : nullptr;
  float* const ws_max = ws != nullptr ? reinterpret_cast<float*>(ws + kSummaryWsMaxOff) : nullptr;
  double* const ws_sum = ws != nullptr ? reinterpret_cast<double*>(ws + kSummaryWsSumOff) : nullptr;
  // Hard preconditions (kernels.h): a violated one must throw, never produce a wrong summary that
  // the host sampler would then treat as authoritative.
  if (rows > 8) {
    throw std::runtime_error("r4dx_topk_lse_f32: rows must be <= 8, got " + std::to_string(rows));
  }
  if (vocab <= kSummaryK) {
    throw std::runtime_error("r4dx_topk_lse_f32: vocab must be > " + std::to_string(kSummaryK) +
                              ", got " + std::to_string(vocab));
  }
  if (!(inv_temperature > 0.0f) || !(inv_temperature < INFINITY)) {
    throw std::runtime_error("r4dx_topk_lse_f32: inv_temperature must be finite and > 0, got " +
                              std::to_string(inv_temperature));
  }
  // Slice the row across up to kSummaryMaxChunks workgroups, never finer than ~1024 entries per
  // slice (so a slice always holds at least the K entries its own top-K output claims, and so the
  // per-block fixed costs -- four extraction rounds plus 8 LDS merge barriers each -- stay small
  // against the slice's own memory traffic).
  int chunks = static_cast<int>(vocab / 1024);
  if (chunks < 1) chunks = 1;
  if (chunks > kSummaryMaxChunks) chunks = kSummaryMaxChunks;
  CountLaunches(2);  // TWO r4dx-owned launches per call; see kernels.h's counter contract
  hipLaunchKernelGGL(TopkLsePartialKernel,
                     dim3(static_cast<unsigned>(chunks), static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, (hipStream_t)stream, (const float*)logits, vocab,
                     inv_temperature, chunks, ws_ids, ws_vals, ws_max, ws_sum);
  R4DX_HIP_CHECK(hipGetLastError());
  hipLaunchKernelGGL(TopkLseMergeKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (int32_t*)out_ids, (float*)out_vals, (float*)out_lse,
                     chunks, inv_temperature, (const int32_t*)ws_ids, (const float*)ws_vals,
                     (const float*)ws_max, (const double*)ws_sum);
  R4DX_HIP_CHECK(hipGetLastError());
}

// 4 warps (128 threads) per (t, hq): each warp does online softmax over 1/4 of keys in registers,
// then warp 0 merges the 4 partials via 2 KiB shared memory (zero external scratch, arbitrary window).
__global__ __launch_bounds__(128) void DflashAttnLargeWindowKernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ k_block,
    const __hip_bfloat16* __restrict__ v_block, const __hip_bfloat16* __restrict__ k_store,
    const __hip_bfloat16* __restrict__ v_store, __hip_bfloat16* __restrict__ out, int T,
    int heads_q, int heads_kv, int head_dim, int n_injected, int store_begin,
    const int32_t* __restrict__ dev_meta, int window, int slots, float scale, int causal_block) {
  constexpr int kWarps = 4;
  __shared__ float s_o[kWarps][128];
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];

  if (dev_meta != nullptr) {
    n_injected = dev_meta[0];
    store_begin = dev_meta[1];
  }
  const int t = blockIdx.x;
  const int hq = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int full_ratio = heads_q / heads_kv;
  const int kvh = hq / full_ratio;

  const int q_pos = n_injected + t;
  int lo = q_pos - window + 1;
  if (lo < store_begin) lo = store_begin;
  const int n_store = n_injected > lo ? n_injected - lo : 0;
  const int total = n_store + (causal_block ? t + 1 : T);

  const __hip_bfloat16* qh = q + (static_cast<int64_t>(t) * heads_q + hq) * head_dim;
  float q_reg[4];
  float o_acc[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int d = lane + e * 32;
    q_reg[e] = (d < head_dim) ? __bfloat162float(qh[d]) : 0.0f;
    o_acc[e] = 0.0f;
  }

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  for (int j = warp; j < total; j += kWarps) {
    const __hip_bfloat16* kp;
    const __hip_bfloat16* vp;
    if (j < n_store) {
      const int slot = (lo + j) % slots;
      const int64_t off = (static_cast<int64_t>(slot) * heads_kv + kvh) * head_dim;
      kp = k_store + off;
      vp = v_store + off;
    } else {
      const int64_t off = (static_cast<int64_t>(j - n_store) * heads_kv + kvh) * head_dim;
      kp = k_block + off;
      vp = v_block + off;
    }
    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int d = lane + e * 32;
      if (d < head_dim) dot += q_reg[e] * __bfloat162float(kp[d]);
    }
    for (int o = 16; o; o >>= 1) dot += __shfl_xor(dot, o, 32);
    const float logit = dot * scale;
    const float new_max = fmaxf(m_max, logit);
    const float corr = expf(m_max - new_max);
    const float p = expf(logit - new_max);
    l_sum = l_sum * corr + p;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int d = lane + e * 32;
      if (d < head_dim) o_acc[e] = o_acc[e] * corr + p * __bfloat162float(vp[d]);
    }
    m_max = new_max;
  }

#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int d = lane + e * 32;
    if (d < head_dim) s_o[warp][d] = o_acc[e];
  }
  if (lane == 0) {
    s_m[warp] = m_max;
    s_l[warp] = l_sum;
  }
  __syncthreads();

  if (warp == 0) {
    float m_glob = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_m[w]);
    }
    float ww[kWarps];
    float l_glob = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ww[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_glob) : 0.0f;
      l_glob += s_l[w] * ww[w];
    }
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    __hip_bfloat16* oh = out + (static_cast<int64_t>(t) * heads_q + hq) * head_dim;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int d = lane + e * 32;
      if (d < head_dim) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          if (ww[w] > 0.0f) acc += s_o[w][d] * ww[w];
        }
        oh[d] = __float2bfloat16(acc * inv_l);
      }
    }
  }
}

__global__ void DflashConvGeneralKernel(const __hip_bfloat16* __restrict__ x,
                                        const __hip_bfloat16* __restrict__ dyn,
                                        const __hip_bfloat16* __restrict__ base,
                                        __hip_bfloat16* __restrict__ out,
                                        int T, int H, int side, int taps, int group, int block_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * H;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / H);
  const int c = static_cast<int>(idx - static_cast<int64_t>(t) * H);
  const int g = c / group;
  const int NG = H / group;
  const int dpitch = 2 * taps * NG;
  const int block_pos = t & (block_size - 1);

  float acc = 0.0f;
  for (int tap = 0; tap < taps; ++tap) {
    if (block_pos >= tap) {
      const float b = __bfloat162float(base[static_cast<int64_t>(side * taps + tap) * H + c]);
      const float d = __bfloat162float(dyn[static_cast<int64_t>(t) * dpitch + (side * taps + tap) * NG + g]);
      const float xv = __bfloat162float(x[static_cast<int64_t>(t - tap) * H + c]);
      acc += (b + d) * xv;
    }
  }
  out[idx] = __float2bfloat16(acc);
}

void r4dx_dflash_attn_causal_bf16(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store,
                                   int64_t v_store, int64_t out, int T, int heads_q, int heads_kv,
                                   int head_dim, int n_injected, int store_begin, int window,
                                   int slots, float scale, int causal_block, int64_t stream) {
  if (T <= 0 || heads_kv <= 0) return;
  // Every one of these is a HARD precondition of the kernel's fixed LDS geometry: violating one
  // would read/write outside s_q/s_sc rather than merely produce a slow answer.
  if (T > kAttnMaxT) {
    throw std::runtime_error("r4dx_dflash_attn_bf16: T must be <= 16 (the DFlash block size), got " +
                              std::to_string(T));
  }
  if (head_dim <= 0 || head_dim > kAttnMaxHeadDim || (head_dim % 32) != 0) {
    throw std::runtime_error(
        "r4dx_dflash_attn_bf16: head_dim must be a positive multiple of 32 and <= 128, got " +
        std::to_string(head_dim));
  }
  if (heads_q <= 0 || (heads_q % heads_kv) != 0 || (heads_q / heads_kv) > 4 * kAttnMaxRatio) {
    throw std::runtime_error(
        "r4dx_dflash_attn_bf16: heads_q must be a multiple of heads_kv with ratio <= 16, got " +
        std::to_string(heads_q) + "/" + std::to_string(heads_kv));
  }
  if (window <= 0) {
    throw std::runtime_error("r4dx_dflash_attn_bf16: window must be positive, got " +
                              std::to_string(window));
  }
  if (slots < window) {
    throw std::runtime_error(
        "r4dx_dflash_attn_bf16: slots must be >= window (otherwise the visible store range aliases "
        "itself in the ring), got slots=" +
        std::to_string(slots) + " window=" + std::to_string(window));
  }
  if (n_injected < 0) {
    throw std::runtime_error("r4dx_dflash_attn_bf16: n_injected must be >= 0, got " +
                              std::to_string(n_injected));
  }
  if (store_begin < 0 || store_begin > n_injected) {
    throw std::runtime_error("r4dx_dflash_attn_bf16: store_begin must be in [0, n_injected], got " +
                              std::to_string(store_begin) + " with n_injected=" +
                              std::to_string(n_injected));
  }
  CountLaunches(1);
  if (window > kAttnMaxKeys - kAttnMaxT && (n_injected + T > kAttnMaxKeys)) {
    hipLaunchKernelGGL(DflashAttnLargeWindowKernel,
                       dim3(static_cast<unsigned>(T), static_cast<unsigned>(heads_q)),
                       dim3(128), 0, (hipStream_t)stream, (const __hip_bfloat16*)q,
                       (const __hip_bfloat16*)k_block, (const __hip_bfloat16*)v_block,
                       (const __hip_bfloat16*)k_store, (const __hip_bfloat16*)v_store,
                       (__hip_bfloat16*)out, T, heads_q, heads_kv, head_dim, n_injected, store_begin,
                       static_cast<const int32_t*>(nullptr), window, slots, scale, causal_block ? 1 : 0);
    R4DX_HIP_CHECK(hipGetLastError());
    return;
  }
  const unsigned groups = static_cast<unsigned>((heads_q / heads_kv + kAttnMaxRatio - 1) / kAttnMaxRatio);
  hipLaunchKernelGGL(DflashAttnKernel,
                     dim3(static_cast<unsigned>(T), static_cast<unsigned>(heads_kv), groups),
                     dim3(kAttnThreads), 0, (hipStream_t)stream, (const __hip_bfloat16*)q,
                     (const __hip_bfloat16*)k_block, (const __hip_bfloat16*)v_block,
                     (const __hip_bfloat16*)k_store, (const __hip_bfloat16*)v_store,
                     (__hip_bfloat16*)out, T, heads_q, heads_kv, head_dim, n_injected, store_begin,
                     static_cast<const int32_t*>(nullptr), window, slots, scale, causal_block ? 1 : 0);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_dflash_attn_causal_bf16_devmeta(int64_t q, int64_t k_block, int64_t v_block,
                                           int64_t k_store, int64_t v_store, int64_t out, int T,
                                           int heads_q, int heads_kv, int head_dim,
                                           int64_t meta_dev, int window, int slots, float scale,
                                           int causal_block, int64_t stream) {
  if (T <= 0 || heads_kv <= 0) return;
  if (T > kAttnMaxT) {
    throw std::runtime_error("r4dx_dflash_attn_bf16: T must be <= 16 (the DFlash block size), got " +
                              std::to_string(T));
  }
  if (head_dim <= 0 || head_dim > kAttnMaxHeadDim || (head_dim % 32) != 0) {
    throw std::runtime_error(
        "r4dx_dflash_attn_bf16: head_dim must be a positive multiple of 32 and <= 128, got " +
        std::to_string(head_dim));
  }
  if (heads_q <= 0 || (heads_q % heads_kv) != 0 || (heads_q / heads_kv) > 4 * kAttnMaxRatio) {
    throw std::runtime_error(
        "r4dx_dflash_attn_bf16: heads_q must be a multiple of heads_kv with ratio <= 16, got " +
        std::to_string(heads_q) + "/" + std::to_string(heads_kv));
  }
  if (window <= 0) {
    throw std::runtime_error("r4dx_dflash_attn_bf16: window must be positive, got " +
                              std::to_string(window));
  }
  if (slots < window) {
    throw std::runtime_error("r4dx_dflash_attn_bf16: slots must be >= window");
  }
  CountLaunches(1);
  if (window > kAttnMaxKeys - kAttnMaxT) {
    hipLaunchKernelGGL(DflashAttnLargeWindowKernel,
                       dim3(static_cast<unsigned>(T), static_cast<unsigned>(heads_q)),
                       dim3(128), 0, (hipStream_t)stream, (const __hip_bfloat16*)q,
                       (const __hip_bfloat16*)k_block, (const __hip_bfloat16*)v_block,
                       (const __hip_bfloat16*)k_store, (const __hip_bfloat16*)v_store,
                       (__hip_bfloat16*)out, T, heads_q, heads_kv, head_dim, 0, 0,
                       (const int32_t*)meta_dev, window, slots, scale, causal_block ? 1 : 0);
    R4DX_HIP_CHECK(hipGetLastError());
    return;
  }
  const unsigned groups = static_cast<unsigned>((heads_q / heads_kv + kAttnMaxRatio - 1) / kAttnMaxRatio);
  hipLaunchKernelGGL(DflashAttnKernel,
                     dim3(static_cast<unsigned>(T), static_cast<unsigned>(heads_kv), groups),
                     dim3(kAttnThreads), 0, (hipStream_t)stream, (const __hip_bfloat16*)q,
                     (const __hip_bfloat16*)k_block, (const __hip_bfloat16*)v_block,
                     (const __hip_bfloat16*)k_store, (const __hip_bfloat16*)v_store,
                     (__hip_bfloat16*)out, T, heads_q, heads_kv, head_dim, 0, 0,
                     (const int32_t*)meta_dev, window, slots, scale, causal_block ? 1 : 0);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_dflash_ring_write_bf16(int64_t ik, int64_t iv, int64_t k_store, int64_t v_store,
                                 int64_t rows, int64_t kv_row, int64_t start_pos, int64_t slots,
                                 int64_t stream) {
  if (rows <= 0 || kv_row <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL(DflashRingWriteKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const uint16_t*)ik, (const uint16_t*)iv,
                     (uint16_t*)k_store, (uint16_t*)v_store, kv_row, start_pos, slots);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_dflash_attn_bf16(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store,
                           int64_t v_store, int64_t out, int T, int heads_q, int heads_kv,
                           int head_dim, int n_injected, int store_begin, int window, int slots,
                           float scale, int64_t stream) {
  r4dx_dflash_attn_causal_bf16(q, k_block, v_block, k_store, v_store, out, T, heads_q, heads_kv, head_dim,
                               n_injected, store_begin, window, slots, scale, /*causal_block=*/0, stream);
}

void r4dx_dflash_conv_bf16(int64_t x, int64_t dyn, int64_t base, int64_t out, int T, int H,
                            int side, int block_size, int64_t stream) {
  if (T <= 0 || H <= 0) return;
  constexpr int kTaps = 2, kGroup = 16;  // r4d_dflash_conv_t2_g16_bf16's compiled-in geometry
  if ((H % kGroup) != 0) {
    throw std::runtime_error("r4dx_dflash_conv_bf16: H must be a multiple of 16, got " +
                              std::to_string(H));
  }
  if (side != 0 && side != 1) {
    throw std::runtime_error("r4dx_dflash_conv_bf16: side must be 0 or 1, got " +
                              std::to_string(side));
  }
  if (block_size <= 0 || (block_size & (block_size - 1)) != 0 || block_size < T) {
    throw std::runtime_error(
        "r4dx_dflash_conv_bf16: block_size must be a power of two >= T, got " +
        std::to_string(block_size) + " (T=" + std::to_string(T) + ")");
  }
  const int NG = H / kGroup;
  const int dpitch = 2 * kTaps * NG;  // the FULL [T, 2, taps, NG] row pitch (r4d.h:118)
  const auto* delta = reinterpret_cast<const uint16_t*>(dyn) +
                       static_cast<int64_t>(side) * kTaps * NG;  // side-major slice
  const auto* base_s = reinterpret_cast<const uint16_t*>(base) +
                        static_cast<int64_t>(side) * kTaps * H;  // base is [2][taps][H]
  // No CountLaunches: the launch below is libr4d's, and that counter counts r4dx-owned
  // launches only (see its doc comment in kernels.h).
  const int rc = r4d_dflash_conv_t2_g16_bf16((const void*)x, (const void*)delta, (const void*)base_s,
                                              (void*)out, T, H, dpitch, NG, kTaps, kGroup,
                                              block_size, (void*)stream);
  if (rc != 0) {
    throw std::runtime_error("r4dx_dflash_conv_bf16: r4d_dflash_conv_t2_g16_bf16 returned " +
                              std::to_string(rc));
  }
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_dflash_conv_taps_bf16(int64_t x, int64_t dyn, int64_t base, int64_t out, int T, int H,
                                 int side, int taps, int group, int block_size, int64_t stream) {
  if (T <= 0 || H <= 0) return;
  if (taps == 2 && group == 16) {
    r4dx_dflash_conv_bf16(x, dyn, base, out, T, H, side, block_size, stream);
    return;
  }
  if (taps <= 0 || group <= 0 || (H % group) != 0) {
    throw std::runtime_error("r4dx_dflash_conv_taps_bf16: invalid taps/group/H");
  }
  if (side != 0 && side != 1) {
    throw std::runtime_error("r4dx_dflash_conv_taps_bf16: side must be 0 or 1");
  }
  if (block_size <= 0 || (block_size & (block_size - 1)) != 0 || block_size < T) {
    throw std::runtime_error("r4dx_dflash_conv_taps_bf16: block_size must be a power of two >= T");
  }
  CountLaunches(1);
  const int64_t total = static_cast<int64_t>(T) * H;
  const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(DflashConvGeneralKernel, dim3(blocks), dim3(kThreads), 0, (hipStream_t)stream,
                     (const __hip_bfloat16*)x, (const __hip_bfloat16*)dyn,
                     (const __hip_bfloat16*)base, (__hip_bfloat16*)out,
                     T, H, side, taps, group, block_size);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_rmsnorm_plain_bf16(int64_t x, int64_t weight, int64_t out, int64_t rows, int64_t hidden,
                              float eps, int out_fp32, int64_t stream) {
  if (rows <= 0 || hidden <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL(RmsNormPlainKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)x, (const __hip_bfloat16*)weight,
                     (void*)out, hidden, eps, out_fp32);
  R4DX_HIP_CHECK(hipGetLastError());
}

// ---- vision tower device pieces (docs/vision.md) -----------------------------------------------

void r4dx_layernorm_bf16(int64_t x, int64_t weight, int64_t bias, int64_t out, int64_t rows,
                          int64_t hidden, float eps, int64_t stream) {
  if (rows <= 0 || hidden <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL(LayerNormKernel, dim3(static_cast<unsigned>(rows)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)x, (const __hip_bfloat16*)weight,
                     (const __hip_bfloat16*)bias, (__hip_bfloat16*)out, hidden, eps);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_bias_add_bf16(int64_t x, int64_t bias, int64_t out, int64_t rows, int64_t cols,
                         int64_t stream) {
  if (rows <= 0 || cols <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL(BiasAddKernel, dim3(ElementwiseBlocks(rows * cols)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)x, (const __hip_bfloat16*)bias,
                     (__hip_bfloat16*)out, rows, cols);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_gelu_tanh_bf16(int64_t x, int64_t out, int64_t n, int64_t stream) {
  if (n <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL((GeluKernel<kTanhGelu>), dim3(ElementwiseBlocks(n)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)x, (__hip_bfloat16*)out, n);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_gelu_erf_bf16(int64_t x, int64_t out, int64_t n, int64_t stream) {
  if (n <= 0) return;
  CountLaunches(1);
  hipLaunchKernelGGL((GeluKernel<kErfGelu>), dim3(ElementwiseBlocks(n)), dim3(kThreads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)x, (__hip_bfloat16*)out, n);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_vision_qkv_rope_bf16(int64_t qkv, int64_t cos, int64_t sin, int64_t q_out, int64_t k_out,
                                int64_t v_out, int tokens, int heads, int head_dim,
                                int64_t stream) {
  if (tokens <= 0 || heads <= 0) return;
  if (head_dim <= 0 || (head_dim & 1) != 0) {
    throw std::runtime_error("r4dx_vision_qkv_rope_bf16: head_dim must be positive and even, got " +
                              std::to_string(head_dim));
  }
  CountLaunches(1);
  int threads = heads * (head_dim / 2);
  if (threads > kThreads) threads = kThreads;
  hipLaunchKernelGGL(VisionQkvRopeKernel, dim3(static_cast<unsigned>(tokens)), dim3(threads), 0,
                     (hipStream_t)stream, (const __hip_bfloat16*)qkv, (const float*)cos,
                     (const float*)sin, (__hip_bfloat16*)q_out, (__hip_bfloat16*)k_out,
                     (__hip_bfloat16*)v_out, heads, head_dim);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_vision_pos_embed_bf16(int64_t table, int64_t indices, int64_t weights, int64_t x,
                                 int64_t out_f32, int64_t out_bf16, int64_t num_patches,
                                 int64_t hidden, int taps, int64_t table_rows, int64_t stream) {
  if (num_patches <= 0 || hidden <= 0) return;
  if (taps <= 0) throw std::runtime_error("r4dx_vision_pos_embed_bf16: taps must be >= 1");
  if (out_bf16 != 0 && x == 0) {
    throw std::runtime_error(
        "r4dx_vision_pos_embed_bf16: out_bf16 requires x (the residual the position embedding is "
        "added to)");
  }
  CountLaunches(1);
  hipLaunchKernelGGL(VisionPosEmbedKernel, dim3(static_cast<unsigned>(num_patches)), dim3(kThreads),
                     0, (hipStream_t)stream, (const __hip_bfloat16*)table, (const int32_t*)indices,
                     (const float*)weights, (const __hip_bfloat16*)x, (float*)out_f32,
                     (__hip_bfloat16*)out_bf16, hidden, taps, table_rows);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_rmsnorm_w4a8_bf16(int64_t x, int64_t weight, int64_t out_bf16, int64_t a8, int64_t sa,
                            int64_t rows, int64_t hidden, float eps, int group, int64_t stream) {
  if (rows <= 0 || hidden <= 0) return;
  if (rows > 1024 || hidden % 64 != 0 || (group != 32 && group != 64 && group != 128) ||
      (group == 128 && hidden % 128 != 0)) {
    throw std::runtime_error("r4dx_rmsnorm_w4a8_bf16: invalid rows/hidden/group");
  }
  const int M_pad = (int)(((rows + 15) / 16) * 16);
  CountLaunches(1);
  if (group == 32) {
    hipLaunchKernelGGL(RmsNormW4a8Kernel<32>, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const __hip_bfloat16*)x,
                       (const __hip_bfloat16*)weight, (__hip_bfloat16*)out_bf16, (signed char*)a8,
                       (float*)sa, hidden, eps, M_pad);
  } else if (group == 64) {
    hipLaunchKernelGGL(RmsNormW4a8Kernel<64>, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const __hip_bfloat16*)x,
                       (const __hip_bfloat16*)weight, (__hip_bfloat16*)out_bf16, (signed char*)a8,
                       (float*)sa, hidden, eps, M_pad);
  } else {
    hipLaunchKernelGGL(RmsNormW4a8Kernel<128>, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const __hip_bfloat16*)x,
                       (const __hip_bfloat16*)weight, (__hip_bfloat16*)out_bf16, (signed char*)a8,
                       (float*)sa, hidden, eps, M_pad);
  }
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_silu_mul_w4a8_bf16(int64_t gate_up, int64_t a8, int64_t sa, int64_t rows,
                             int64_t intermediate, int64_t in_row_stride, int group,
                             int64_t stream) {
  if (rows <= 0 || intermediate <= 0) return;
  if (rows > 1024 || intermediate % 64 != 0 || (group != 32 && group != 64 && group != 128) ||
      (group == 128 && intermediate % 128 != 0)) {
    throw std::runtime_error("r4dx_silu_mul_w4a8_bf16: invalid rows/intermediate/group");
  }
  const int M_pad = (int)(((rows + 15) / 16) * 16);
  const int kpb = (int)(intermediate / 64);
  const dim3 grid((unsigned)((kpb + 15) / 16), (unsigned)rows);
  CountLaunches(1);
  if (group == 32) {
    hipLaunchKernelGGL(SiluMulW4a8Kernel<32>, grid, dim3(kThreads), 0, (hipStream_t)stream,
                       (const __hip_bfloat16*)gate_up, (signed char*)a8, (float*)sa, intermediate,
                       in_row_stride, M_pad);
  } else if (group == 64) {
    hipLaunchKernelGGL(SiluMulW4a8Kernel<64>, grid, dim3(kThreads), 0, (hipStream_t)stream,
                       (const __hip_bfloat16*)gate_up, (signed char*)a8, (float*)sa, intermediate,
                       in_row_stride, M_pad);
  } else {
    hipLaunchKernelGGL(SiluMulW4a8Kernel<128>, grid, dim3(kThreads), 0, (hipStream_t)stream,
                       (const __hip_bfloat16*)gate_up, (signed char*)a8, (float*)sa, intermediate,
                       in_row_stride, M_pad);
  }
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_attn_gate_mul_w4a8_bf16(int64_t attn_out, int64_t gate, int64_t a8, int64_t sa,
                                  int64_t rows, int64_t K, int group, int64_t stream) {
  if (rows <= 0 || K <= 0) return;
  if (rows > 1024 || K % 64 != 0 || (group != 32 && group != 64 && group != 128) ||
      (group == 128 && K % 128 != 0)) {
    throw std::runtime_error("r4dx_attn_gate_mul_w4a8_bf16: invalid rows/K/group");
  }
  const int M_pad = (int)(((rows + 15) / 16) * 16);
  const int kpb = (int)(K / 64);
  const dim3 grid((unsigned)((kpb + 15) / 16), (unsigned)rows);
  CountLaunches(1);
  if (group == 32) {
    hipLaunchKernelGGL(AttnGateMulW4a8Kernel<32>, grid, dim3(kThreads), 0, (hipStream_t)stream,
                       (const __hip_bfloat16*)attn_out, (const __hip_bfloat16*)gate,
                       (signed char*)a8, (float*)sa, K, M_pad);
  } else if (group == 64) {
    hipLaunchKernelGGL(AttnGateMulW4a8Kernel<64>, grid, dim3(kThreads), 0, (hipStream_t)stream,
                       (const __hip_bfloat16*)attn_out, (const __hip_bfloat16*)gate,
                       (signed char*)a8, (float*)sa, K, M_pad);
  } else {
    hipLaunchKernelGGL(AttnGateMulW4a8Kernel<128>, grid, dim3(kThreads), 0, (hipStream_t)stream,
                       (const __hip_bfloat16*)attn_out, (const __hip_bfloat16*)gate,
                       (signed char*)a8, (float*)sa, K, M_pad);
  }
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_post_norm_res_pre_norm_w4a8_bf16(int64_t sub, int64_t post_w, int64_t h, int64_t pre_w,
                                           int64_t a8, int64_t sa, int64_t rows, int64_t hidden,
                                           float post_eps, float pre_eps, int group,
                                           int64_t stream) {
  if (rows <= 0 || hidden <= 0) return;
  if (rows > 1024 || hidden % 64 != 0 || (group != 32 && group != 64 && group != 128) ||
      (group == 128 && hidden % 128 != 0)) {
    throw std::runtime_error("r4dx_post_norm_res_pre_norm_w4a8_bf16: invalid rows/hidden/group");
  }
  const int M_pad = (int)(((rows + 15) / 16) * 16);
  CountLaunches(1);
  if (group == 32) {
    hipLaunchKernelGGL(PostNormResPreNormW4a8Kernel<32>, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const __hip_bfloat16*)sub,
                       (const __hip_bfloat16*)post_w, (__hip_bfloat16*)h,
                       (const __hip_bfloat16*)pre_w, (signed char*)a8, (float*)sa, hidden,
                       post_eps, pre_eps, M_pad);
  } else if (group == 64) {
    hipLaunchKernelGGL(PostNormResPreNormW4a8Kernel<64>, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const __hip_bfloat16*)sub,
                       (const __hip_bfloat16*)post_w, (__hip_bfloat16*)h,
                       (const __hip_bfloat16*)pre_w, (signed char*)a8, (float*)sa, hidden,
                       post_eps, pre_eps, M_pad);
  } else {
    hipLaunchKernelGGL(PostNormResPreNormW4a8Kernel<128>, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const __hip_bfloat16*)sub,
                       (const __hip_bfloat16*)post_w, (__hip_bfloat16*)h,
                       (const __hip_bfloat16*)pre_w, (signed char*)a8, (float*)sa, hidden,
                       post_eps, pre_eps, M_pad);
  }
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_glimmer_qk_norm_rope_kv_write_bf16(int64_t q, int64_t k, int64_t v, int64_t pos_ids,
                                             int64_t kv_cache, int rows, int heads_q, int heads_kv,
                                             int head_dim, float eps, int use_rope, float theta,
                                             int block_size, int64_t kv_block_stride,
                                             int64_t kv_head_stride, int64_t stream,
                                             int kv_ring_cap) {
  if (rows <= 0) return;
  if (head_dim != 128 || block_size <= 0 || heads_q <= 0 || heads_kv <= 0) {
    throw std::runtime_error("r4dx_glimmer_qk_norm_rope_kv_write_bf16: invalid geometry");
  }
  CountLaunches(1);
  hipLaunchKernelGGL(GlimmerQkNormRopeKvWriteKernel,
                     dim3((unsigned)rows, (unsigned)(heads_q + heads_kv)), dim3(64), 0,
                     (hipStream_t)stream, (__hip_bfloat16*)q, (__hip_bfloat16*)k,
                     (const __hip_bfloat16*)v, (const int32_t*)pos_ids, (__hip_bfloat16*)kv_cache,
                     heads_q, heads_kv, eps, use_rope, theta, block_size, kv_block_stride,
                     kv_head_stride, kv_ring_cap);
  R4DX_HIP_CHECK(hipGetLastError());
}

// ---- Muse Glimmer 1.5 Vision Tower kernels (bf16) ---------------------------------------------

__global__ void GlimmerVitRopeKernel(__hip_bfloat16* __restrict__ q,
                                     __hip_bfloat16* __restrict__ k,
                                     const float* __restrict__ cos_tab,
                                     const float* __restrict__ sin_tab,
                                     int tokens, int heads, int head_dim) {
  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int half = head_dim >> 1;
  const int i = static_cast<int>(threadIdx.x);
  if (t >= tokens || h >= heads || i >= half) return;
  const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
  const float c0 = cos_tab[static_cast<size_t>(t) * head_dim + i];
  const float s0 = sin_tab[static_cast<size_t>(t) * head_dim + i];
  const float c1 = cos_tab[static_cast<size_t>(t) * head_dim + i + half];
  const float s1 = sin_tab[static_cast<size_t>(t) * head_dim + i + half];
  {
    const float q0 = __bfloat162float(q[base + i]);
    const float q1 = __bfloat162float(q[base + i + half]);
    q[base + i] = __float2bfloat16(q0 * c0 - q1 * s0);
    q[base + i + half] = __float2bfloat16(q1 * c1 + q0 * s1);
  }
  {
    const float k0 = __bfloat162float(k[base + i]);
    const float k1 = __bfloat162float(k[base + i + half]);
    k[base + i] = __float2bfloat16(k0 * c0 - k1 * s0);
    k[base + i + half] = __float2bfloat16(k1 * c1 + k0 * s1);
  }
}

__global__ __launch_bounds__(32) void GlimmerVitAttnH96Kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v, __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens, int num_segs, int heads, float scale) {
  const int qr = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  constexpr int D = 96;
  const int64_t row_stride = static_cast<int64_t>(heads) * D;

  // Binary search segment containing qr.
  int lo_s = 0, hi_s = num_segs - 1;
  while (lo_s < hi_s) {
    const int mid = (lo_s + hi_s + 1) >> 1;
    if (cu_seqlens[mid] <= qr) lo_s = mid;
    else hi_s = mid - 1;
  }
  const int seg_lo = cu_seqlens[lo_s];
  const int seg_hi = cu_seqlens[lo_s + 1];

  const int64_t qbase = static_cast<int64_t>(qr) * row_stride + static_cast<int64_t>(h) * D;
  const float q0 = __bfloat162float(q[qbase + lane]);
  const float q1 = __bfloat162float(q[qbase + lane + 32]);
  const float q2 = __bfloat162float(q[qbase + lane + 64]);

  float m = -INFINITY;
  float denom = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

  for (int kr = seg_lo; kr < seg_hi; ++kr) {
    const int64_t kbase = static_cast<int64_t>(kr) * row_stride + static_cast<int64_t>(h) * D;
    float dot = q0 * __bfloat162float(k[kbase + lane]) +
                q1 * __bfloat162float(k[kbase + lane + 32]) +
                q2 * __bfloat162float(k[kbase + lane + 64]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffull, dot, off);
    }
    const float score = dot * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float p = __expf(score - m_new);
    a0 = a0 * alpha + p * __bfloat162float(v[kbase + lane]);
    a1 = a1 * alpha + p * __bfloat162float(v[kbase + lane + 32]);
    a2 = a2 * alpha + p * __bfloat162float(v[kbase + lane + 64]);
    denom = denom * alpha + p;
    m = m_new;
  }
  const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  out[qbase + lane] = __float2bfloat16(a0 * inv_d);
  out[qbase + lane + 32] = __float2bfloat16(a1 * inv_d);
  out[qbase + lane + 64] = __float2bfloat16(a2 * inv_d);
}

__global__ void GlimmerVitGatherKernel(const __hip_bfloat16* __restrict__ src,
                                       const int32_t* __restrict__ indices,
                                       __hip_bfloat16* __restrict__ dst,
                                       int64_t rows, int64_t cols) {
  const int64_t r = static_cast<int64_t>(blockIdx.y);
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows || c >= cols) return;
  const int32_t sr = indices[r];
  dst[r * cols + c] = src[static_cast<int64_t>(sr) * cols + c];
}

__global__ void GlimmerVitPixelShuffleKernel(const __hip_bfloat16* __restrict__ src,
                                             const int32_t* __restrict__ shuffle_idx,
                                             __hip_bfloat16* __restrict__ dst,
                                             int64_t num_merged, int64_t dim, int m2) {
  const int64_t m = static_cast<int64_t>(blockIdx.y);
  const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= num_merged || d >= dim) return;
  const int64_t out_row = m * (dim * m2);
  for (int k = 0; k < m2; ++k) {
    const int32_t sr = shuffle_idx[m * m2 + k];
    dst[out_row + d * m2 + k] = src[static_cast<int64_t>(sr) * dim + d];
  }
}

void r4dx_glimmer_vit_rope_bf16(int64_t q, int64_t k, int64_t cos, int64_t sin, int tokens,
                                int heads, int head_dim, int64_t stream) {
  if (tokens <= 0 || heads <= 0) return;
  if (head_dim <= 0 || (head_dim & 1) != 0 || (head_dim / 2) > 1024) {
    throw std::runtime_error("r4dx_glimmer_vit_rope_bf16: invalid head_dim");
  }
  const int half = head_dim >> 1;
  CountLaunches(1);
  hipLaunchKernelGGL(GlimmerVitRopeKernel, dim3(static_cast<unsigned>(tokens), static_cast<unsigned>(heads)),
                     dim3(static_cast<unsigned>(half)), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<__hip_bfloat16*>(q), reinterpret_cast<__hip_bfloat16*>(k),
                     reinterpret_cast<const float*>(cos), reinterpret_cast<const float*>(sin),
                     tokens, heads, head_dim);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_glimmer_vit_attn_bf16(int64_t q, int64_t k, int64_t v, int64_t out, int64_t cu_seqlens,
                                int total_tokens, int num_segs, int heads, int head_dim,
                                float scale, int64_t stream) {
  if (total_tokens <= 0 || num_segs <= 0 || heads <= 0) return;
  if (head_dim != 96) {
    throw std::runtime_error("r4dx_glimmer_vit_attn_bf16: head_dim must be 96");
  }
  CountLaunches(1);
  hipLaunchKernelGGL(GlimmerVitAttnH96Kernel,
                     dim3(static_cast<unsigned>(total_tokens), static_cast<unsigned>(heads)),
                     dim3(32), 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const __hip_bfloat16*>(q),
                     reinterpret_cast<const __hip_bfloat16*>(k),
                     reinterpret_cast<const __hip_bfloat16*>(v),
                     reinterpret_cast<__hip_bfloat16*>(out),
                     reinterpret_cast<const int32_t*>(cu_seqlens),
                     num_segs, heads, scale);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_glimmer_vit_gather_bf16(int64_t src, int64_t indices, int64_t dst, int64_t rows,
                                  int64_t cols, int64_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const dim3 block(256);
  const dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(rows));
  CountLaunches(1);
  hipLaunchKernelGGL(GlimmerVitGatherKernel, grid, block, 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const __hip_bfloat16*>(src),
                     reinterpret_cast<const int32_t*>(indices),
                     reinterpret_cast<__hip_bfloat16*>(dst), rows, cols);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_glimmer_vit_pixel_shuffle_bf16(int64_t src, int64_t shuffle_idx, int64_t dst,
                                         int64_t num_merged, int64_t dim, int merge_size,
                                         int64_t stream) {
  if (num_merged <= 0 || dim <= 0 || merge_size <= 0) return;
  const int m2 = merge_size * merge_size;
  const dim3 block(256);
  const dim3 grid(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(num_merged));
  CountLaunches(1);
  hipLaunchKernelGGL(GlimmerVitPixelShuffleKernel, grid, block, 0, reinterpret_cast<hipStream_t>(stream),
                     reinterpret_cast<const __hip_bfloat16*>(src),
                     reinterpret_cast<const int32_t*>(shuffle_idx),
                     reinterpret_cast<__hip_bfloat16*>(dst), num_merged, dim, m2);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_kernel_launch_counter_reset() { g_launch_count.store(0, std::memory_order_relaxed); }

int64_t r4dx_kernel_launch_counter_get() { return g_launch_count.load(std::memory_order_relaxed); }

void r4dx_kernel_launch_counter_add(int64_t n) { CountLaunches(n); }

}  // extern "C"

