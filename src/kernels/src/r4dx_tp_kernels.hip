// r4dx_tp_kernels.hip -- the tensor-parallel all-reduce (docs/tp.md 6.3.1): a port of
// tools/tp_bench/ar_bench.hip's flag(drain 3, acq 0) kernel and its helpers, renamed, with the trace
// code removed and the buffer in place. The protocol, the memory-ordering argument and the safety
// properties are ar_bench.hip's header comment; this file keeps its code line for line where it can.
//
// Second hipcc object of r4dx_kernels (src/kernels/CMakeLists.txt), compiled with the SAME flags as
// r4dx_kernels.hip: WGP mode, never -mcumode. Under WGP mode __syncthreads' workgroup release
// already waits for every wave's stores, so drain 3 is ISA-identical to no drain; it is correct
// because tid0's system-scope release store starts with `global_wb scope:SCOPE_SYS`, which is
// L2-wide and writes back the other waves' pushed lines (tools/tp_bench/README.md "drain 3 note").
// src/kernels/check_tp_isa.cmake fails the build unless the emitted ISA still shows exactly that.
//
// Slot reuse (both ranks, per block): rank A's block b writes B's slot p = s & 1 at call s. B's
// block b last read slot p at call s-2. A reaches call s only after its call s-1 finished, which
// needed B's flag >= s-1, which B posts only after its call s-2 kernel completed (same-stream
// order). So a slot is never overwritten while it is still being read -- provided every push
// follows the protocol, hence the sticky local abort (an aborted rank pushes nothing more).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "r4dx/core/error.hpp"
#include "r4dx/kernels/tp_kernels.h"

namespace {

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

enum : u32 { ABORT_TIMEOUT = 1, ABORT_PROTOCOL = 2 };  // docs/tp.md 6.1 TpAbortCode
enum : u32 { PH_FLAG_WAIT = kR4dxTpPhaseFlagWait };
constexpr int kFlagStride = kR4dxTpFlagStride;

typedef R4dxTpStatus Status;

// =================================================================================================
// bf16 helpers (ar_bench.hip 527-569)
// =================================================================================================
__host__ __device__ __forceinline__ u32 fbits(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(f);
#else
  u32 u;
  __builtin_memcpy(&u, &f, 4);
  return u;
#endif
}
// fp32 -> bf16 bits, round-to-nearest-even (no NaN inputs on the all-reduce's data path: the
// operands are finite bf16 activations).
__host__ __device__ __forceinline__ u32 f2bf(float f) {
  u32 u = fbits(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return u >> 16;
}
// 32-bit integer mixer (lowbias32) -- test pattern only.
__host__ __device__ __forceinline__ u32 mix32(u32 x) {
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}
__host__ __device__ __forceinline__ int pat_val(u64 call, u32 elem, int rank) {
  const u32 h = mix32(mix32((u32)call * 0x9E3779B1u + (u32)rank * 0xC2B2AE3Du) ^ (elem * 0x85EBCA77u));
  return (int)(h % 97u) - 48;
}
__host__ __device__ __forceinline__ u32 expected_bits(u64 call, u32 elem) {
  return f2bf((float)(pat_val(call, elem, 0) + pat_val(call, elem, 1)));
}

// =================================================================================================
// Device primitives (ar_bench.hip 574-589)
// =================================================================================================
__device__ __forceinline__ u32 ld_acq_sys(const u32* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ u32 ld_rlx_sys(const u32* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_rel_sys(u32* p, u32 v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_rlx_sys(u32* p, u32 v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ u64 now_ticks() { return (u64)wall_clock64(); }

// Non-temporal 16-B loads/stores for single-pass host-mailbox traffic (RCCL op128.h /
// CollCommon_ll128.h): emits `th:TH_LOAD_NT` / `th:TH_STORE_NT` on gfx12 so small 10 KiB decode
// traffic does not pollute L0/L2 or bloat the L2-wide `global_wb scope:SCOPE_SYS` flush.
typedef __attribute__((__vector_size__(4 * sizeof(unsigned int)))) unsigned int v4u;
typedef __attribute__((address_space(1))) v4u* v4u_gptr;
typedef __attribute__((address_space(1))) const v4u* const_v4u_gptr;

__device__ __forceinline__ uint4 ld_nt_128(const uint4* p) {
  const v4u v = __builtin_nontemporal_load((const_v4u_gptr)p);
  return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void st_nt_128(uint4* p, const uint4& x) {
  const v4u v = {x.x, x.y, x.z, x.w};
  __builtin_nontemporal_store(v, (v4u_gptr)p);
}

// ar_bench.hip 599-611; shared by the all-reduce and r4dx_tp_add_bf16 (emulation), so an emulated
// run adds with exactly the arithmetic of a real one.
__device__ __forceinline__ u32 add_bf16x2(u32 a, u32 b) {
  const float a0 = __uint_as_float(a << 16), a1 = __uint_as_float(a & 0xFFFF0000u);
  const float b0 = __uint_as_float(b << 16), b1 = __uint_as_float(b & 0xFFFF0000u);
  return f2bf(a0 + b0) | (f2bf(a1 + b1) << 16);
}
__device__ __forceinline__ uint4 add_bf16x8(const uint4& a, const uint4& b) {
  uint4 r;
  r.x = add_bf16x2(a.x, b.x);
  r.y = add_bf16x2(a.y, b.y);
  r.z = add_bf16x2(a.z, b.z);
  r.w = add_bf16x2(a.w, b.w);
  return r;
}

__device__ __forceinline__ uint4 add_f32x4(const uint4& a, const uint4& b) {
  uint4 r;
  r.x = fbits(__uint_as_float(a.x) + __uint_as_float(b.x));
  r.y = fbits(__uint_as_float(a.y) + __uint_as_float(b.y));
  r.z = fbits(__uint_as_float(a.z) + __uint_as_float(b.z));
  r.w = fbits(__uint_as_float(a.w) + __uint_as_float(b.w));
  return r;
}

// The rank's sticky local abort (VRAM): once set, every later AR kernel of this rank skips the call.
// (ar_bench.hip 614-620)
__device__ __forceinline__ u32 ld_sticky(const Status* st) {
  return __hip_atomic_load(&st->sticky, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void mark_sticky(Status* st, u32 seq) {
  __hip_atomic_store(&st->sticky, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  atomicMin(&st->abort_seq_min, seq);
}

// Record a timeout / protocol violation: release-store MY abort word (host memory, system scope),
// set the rank's sticky word, then claim the Status record (first failure wins) in VRAM.
// (ar_bench.hip 624-637)
__device__ void note_failure(u32* my_abort, Status* st, u32 code, u32 block, u32 seq, u32 phase, u32 word,
                             u32 got) {
  st_rel_sys(my_abort, code);
  mark_sticky(st, seq);
  atomicAdd(&st->n_timeouts, 1u);
  if (atomicCAS(&st->claimed, 0u, 1u) == 0u) {
    st->code = code;
    st->block = block;
    st->seq = seq;
    st->phase = phase;
    st->word = word;
    st->got = got;
  }
}
// A block bailed out because an abort word was set (secondary failure). (ar_bench.hip 639-642)
__device__ void note_abort_exit(Status* st, u32 seq) {
  atomicAdd(&st->n_abort_exits, 1u);
  mark_sticky(st, seq);
}

// Spin until (int)(*f - want) >= 0. (ar_bench.hip 651-676)
//   kSpinAcq = 0 (production): system-scope RELAXED polls, then one system-scope acquire fence after
//                              success (synchronizes-with the writer's release, same guarantee).
//   kSpinAcq = 1:              a system-scope ACQUIRE load on every poll.
//   kSpinAcq < 0:              runtime selection from `spin_acq`.
// Every 16th poll also loads both abort words, issued right after the flag load so one wait covers
// all three. Returns 0 = reached, 1 = timed out, 2 = an abort word is set. *seen = last flag value.
template <int kSpinAcq>
__device__ __forceinline__ int spin_flag_ge(const u32* f, u32 want, const u32* ab_mine, const u32* ab_peer,
                                            u64 timeout, int spin_acq, u32* seen) {
  const u64 t0 = now_ticks();
  for (u32 it = 1;; ++it) {
    const bool slow = (it & 15u) == 0u;
    u32 v;
    if constexpr (kSpinAcq == 0) v = ld_rlx_sys(f);
    else if constexpr (kSpinAcq == 1) v = ld_acq_sys(f);
    else v = spin_acq ? ld_acq_sys(f) : ld_rlx_sys(f);  // flag first: issued before the abort loads
    u32 ab = 0;
    if (slow) ab = ld_rlx_sys(ab_mine) | ld_rlx_sys(ab_peer);
    if ((int)(v - want) >= 0) {
      if constexpr (kSpinAcq == 0) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // "" = system scope
      else if constexpr (kSpinAcq < 0) {
        if (!spin_acq) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      }
      *seen = v;
      return 0;
    }
    if (slow) {
      if (ab != 0u) {
        *seen = v;
        return 2;
      }
      if (now_ticks() - t0 > timeout) {
        *seen = v;
        return 1;
      }
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

// LDS-only workgroup barrier (from RCCL CollCommon.h ddaLdsBarrier): synchronizes LDS without the
// global store wait + `global_inv scope:SCOPE_SE` that __syncthreads() emits on gfx12. Used only
// for the entry s_seq/s_fail broadcast (before any global push stores).
__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1250__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
  __syncthreads();
#endif
}

// The kernel's parameter: R4dxTpArArgs with typed pointers (tp_bench's ArArgs), built by the host
// launcher and passed by value. Typed pointers matter: the backend promotes pointers it loads from
// the kernel-argument segment to the global address space (global_load/global_store), while an
// int64 -> pointer cast inside the kernel would leave every access a generic flat_* instruction.
struct ArArgs {
  uint4* buf;
  char* peer_mbox;
  const char* my_mbox;
  u32* peer_flags;
  const u32* my_flags;
  u32* my_abort;
  const u32* peer_abort;
  u32* seq;
  Status* st;
  int n16, w;
  u32 blk_stride, slot_stride;
  int drain, acq, spin_acq;
  u64 timeout;
  u32 channel;
};
ArArgs typed_args(const R4dxTpArArgs& r) {
  ArArgs a;
  a.buf = (uint4*)r.buf;
  a.peer_mbox = (char*)r.peer_mbox;
  a.my_mbox = (const char*)r.my_mbox;
  a.peer_flags = (u32*)r.peer_flags;
  a.my_flags = (const u32*)r.my_flags;
  a.my_abort = (u32*)r.my_abort;
  a.peer_abort = (const u32*)r.peer_abort;
  a.seq = (u32*)r.seq;
  a.st = (Status*)r.status;
  a.n16 = r.n16;
  a.w = r.w;
  a.blk_stride = r.blk_stride;
  a.slot_stride = r.slot_stride;
  a.drain = r.drain;
  a.acq = r.acq;
  a.spin_acq = r.spin_acq;
  a.timeout = r.timeout_ticks;
  a.channel = (u32)r.channel;
  return a;
}

// Entry (tid0): bump this block's seq (VRAM; only block b of this rank touches seq[b], launches are
// stream-ordered) and read the rank's sticky abort word in the same load batch. Returns true if the
// call must be skipped (the rank already failed or saw an abort). (ar_bench.hip 791-802)
__device__ __forceinline__ bool ar_entry(const ArArgs& a, int b, u32* s_out) {
  const u32 sticky = ld_sticky(a.st);
  const u32 s = a.seq[b] + 1u;
  a.seq[b] = s;
  *s_out = s;
  if (sticky != 0u) {
    atomicAdd(&a.st->n_skipped, 1u);
    atomicMin(&a.st->abort_seq_min, s);
    return true;
  }
  return false;
}

// ar_bench.hip 804-893 (ar_flag_kernel), in place, trace removed, the channel recorded on failure.
// kDrain / kAcq / kSpinAcq >= 0 specialize at compile time (production: 3, 0, 0); < 0 reads ArArgs.
template <int kDrain, int kAcq, int kSpinAcq>
__device__ __forceinline__ void ar_flag_bf16_impl(ArArgs a) {
  const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ u32 s_seq;
  __shared__ int s_fail;  // 0 ok, 1 timeout, 2 abort exit, 3 protocol violation, 4 skipped (sticky)
  if (tid == 0) {
    u32 s0 = 0;
    s_fail = ar_entry(a, b, &s0) ? 4 : 0;
    s_seq = s0;
  }
  lds_barrier();
  if (s_fail != 0) return;  // block-uniform: an aborted rank pushes nothing more (sticky abort)
  const u32 s = s_seq;
  const u32 slot = s & 1u;
  const int start = b * a.w;
  const int end = (start + a.w < a.n16) ? start + a.w : a.n16;
  const int cnt = end - start;
  const uint4* in = a.buf + start;
  uint4* out = a.buf + start;
  uint4* dst = (uint4*)(a.peer_mbox + (size_t)slot * a.slot_stride + (size_t)b * a.blk_stride);
  const uint4* src = (const uint4*)(a.my_mbox + (size_t)slot * a.slot_stride + (size_t)b * a.blk_stride);

  // PUSH my chunk into the peer's slot. When cnt <= nt (all T=1 decode calls: 10 KiB -> cnt = 160),
  // each thread owns at most one 16-B word, so keep x0 in registers across the flag wait and avoid
  // reloading `in` from VRAM during REDUCE.
  uint4 x0{};
  const bool single_pass = (cnt <= nt);
  if (single_pass) {
    if (tid < cnt) {
      x0 = in[tid];
      st_nt_128(dst + tid, x0);
    }
  } else {
    // Up to 4 words per thread. The VRAM loads are unconditional (index clamped into the chunk, so
    // they stay in flight together); only the stores are predicated. Explicit variables (not a
    // local uint4[4] array) keep LLVM from lowering the buffer to 80 B of private scratch. Plain
    // cacheable stores preserve L2 write-combining across iterations (measured faster than NT at
    // 80 KiB / 640 KiB, whereas NT wins on single-pass 10 KiB above).
    for (int k0 = tid; k0 < cnt; k0 += 4 * nt) {
      const int k1 = k0 + nt, k2 = k0 + 2 * nt, k3 = k0 + 3 * nt;
      const uint4 v0 = in[min(k0, cnt - 1)];
      const uint4 v1 = in[min(k1, cnt - 1)];
      const uint4 v2 = in[min(k2, cnt - 1)];
      const uint4 v3 = in[min(k3, cnt - 1)];
      dst[k0] = v0;
      if (k1 < cnt) dst[k1] = v1;
      if (k2 < cnt) dst[k2] = v2;
      if (k3 < cnt) dst[k3] = v3;
    }
  }
  // DRAIN (every thread): make the pushes visible at system scope before the flag. (drain=3 is
  // ISA-identical to no drain in WGP mode -- see the header; tid0's release writes everything back.)
  if constexpr (kDrain == 1) __threadfence_system();
  else if constexpr (kDrain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
  else {
    if (a.drain == 1) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
  }
  __syncthreads();

  if (tid == 0) {
    st_rel_sys(&a.peer_flags[(size_t)b * kFlagStride], s);  // RELEASE: data before flag
    u32 seen = 0;
    int rc = spin_flag_ge<kSpinAcq>(&a.my_flags[(size_t)b * kFlagStride], s, a.my_abort, a.peer_abort, a.timeout,
                                    a.spin_acq, &seen);
    if (rc == 0 && (int)(seen - s) >= 2) {  // legal: s or s+1 only
      if ((ld_rlx_sys(a.my_abort) | ld_rlx_sys(a.peer_abort)) != 0u) rc = 2;  // peer pushed after an abort
      else {
        note_failure(a.my_abort, a.st, ABORT_PROTOCOL, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
        rc = 3;
      }
    }
    if (rc == 1) note_failure(a.my_abort, a.st, ABORT_TIMEOUT, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
    else if (rc == 2) note_abort_exit(a.st, s);
    s_fail = rc;
  }
  __syncthreads();

  if (s_fail == 0) {
    if constexpr (kAcq == 1) __threadfence_system();
    else if constexpr (kAcq < 0) {
      if (a.acq) __threadfence_system();
    }
    if (single_pass) {
      if (tid < cnt) out[tid] = add_bf16x8(x0, ld_nt_128(src + tid));
    } else {
      // REDUCE: up to 4 words per thread, all host-memory (and VRAM) loads issued before any store,
      // so a thread has up to 4 PCIe reads in flight instead of one per word. In place: word
      // k0 + j*nt is the one this same thread pushed above, and every push read finished before the
      // barriers.
      for (int k0 = tid; k0 < cnt; k0 += 4 * nt) {
        uint4 p[4], x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (k0 + j * nt < cnt) {
            p[j] = src[k0 + j * nt];
            x[j] = in[k0 + j * nt];
          }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (k0 + j * nt < cnt) out[k0 + j * nt] = add_bf16x8(x[j], p[j]);
      }
    }
  }
  // (a failed block does NOT reduce: buf keeps this rank's partial, and the host reports the abort)
}

// Production fast path: nt <= 256, drain = 3, acq = 0, spin_acq = 0. Checked by
// src/kernels/check_tp_isa.cmake.
__global__ void __launch_bounds__(256) r4dx_tp_ar_flag_bf16_kernel(ArArgs a) {
  ar_flag_bf16_impl<3, 0, 0>(a);
}

// Generic fallback for non-production (drain, acq, spin_acq) or nt > 256.
__global__ void __launch_bounds__(1024) r4dx_tp_ar_flag_bf16_generic_kernel(ArArgs a) {
  ar_flag_bf16_impl<-1, -1, -1>(a);
}

// Production fp32 all-reduce (drain 3, acq 0, spin_acq 0): same protocol as ar_flag_bf16_impl, fp32 add.
__global__ void __launch_bounds__(256) r4dx_tp_ar_flag_f32_kernel(ArArgs a) {
  const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ u32 s_seq;
  __shared__ int s_fail;
  if (tid == 0) {
    u32 s0 = 0;
    s_fail = ar_entry(a, b, &s0) ? 4 : 0;
    s_seq = s0;
  }
  lds_barrier();
  if (s_fail != 0) return;
  const u32 s = s_seq;
  const u32 slot = s & 1u;
  const int start = b * a.w;
  const int end = (start + a.w < a.n16) ? start + a.w : a.n16;
  const int cnt = end - start;
  const uint4* in = a.buf + start;
  uint4* out = a.buf + start;
  uint4* dst = (uint4*)(a.peer_mbox + (size_t)slot * a.slot_stride + (size_t)b * a.blk_stride);
  const uint4* src = (const uint4*)(a.my_mbox + (size_t)slot * a.slot_stride + (size_t)b * a.blk_stride);

  uint4 x0{};
  const bool single_pass = (cnt <= nt);
  if (single_pass) {
    if (tid < cnt) {
      x0 = in[tid];
      st_nt_128(dst + tid, x0);
    }
  } else {
    for (int k0 = tid; k0 < cnt; k0 += 4 * nt) {
      const int k1 = k0 + nt, k2 = k0 + 2 * nt, k3 = k0 + 3 * nt;
      const uint4 v0 = in[min(k0, cnt - 1)];
      const uint4 v1 = in[min(k1, cnt - 1)];
      const uint4 v2 = in[min(k2, cnt - 1)];
      const uint4 v3 = in[min(k3, cnt - 1)];
      dst[k0] = v0;
      if (k1 < cnt) dst[k1] = v1;
      if (k2 < cnt) dst[k2] = v2;
      if (k3 < cnt) dst[k3] = v3;
    }
  }
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();

  if (tid == 0) {
    st_rel_sys(&a.peer_flags[(size_t)b * kFlagStride], s);
    u32 seen = 0;
    int rc = spin_flag_ge<0>(&a.my_flags[(size_t)b * kFlagStride], s, a.my_abort, a.peer_abort, a.timeout, 0, &seen);
    if (rc == 0 && (int)(seen - s) >= 2) {
      if ((ld_rlx_sys(a.my_abort) | ld_rlx_sys(a.peer_abort)) != 0u) rc = 2;
      else {
        note_failure(a.my_abort, a.st, ABORT_PROTOCOL, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
        rc = 3;
      }
    }
    if (rc == 1) note_failure(a.my_abort, a.st, ABORT_TIMEOUT, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
    else if (rc == 2) note_abort_exit(a.st, s);
    s_fail = rc;
  }
  __syncthreads();

  if (s_fail == 0) {
    if (single_pass) {
      if (tid < cnt) out[tid] = add_f32x4(x0, ld_nt_128(src + tid));
    } else {
      for (int k0 = tid; k0 < cnt; k0 += 4 * nt) {
        uint4 p[4], x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (k0 + j * nt < cnt) {
            p[j] = src[k0 + j * nt];
            x[j] = in[k0 + j * nt];
          }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (k0 + j * nt < cnt) out[k0 + j * nt] = add_f32x4(x[j], p[j]);
      }
    }
  }
}

__device__ __forceinline__ u32 Pack4Fp8Hw(float f0, float f1, float f2, float f3) {
  const u32 lo = static_cast<u32>(__builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, true)) >> 16;
  return static_cast<u32>(__builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, static_cast<int>(lo), true));
}
__device__ __forceinline__ void fp8x2_to_f32_d256(u32 d, float& f0, float& f1) {
  const u32 x = __builtin_amdgcn_perm(0u, d, 0x010C000Cu);
  const u32 u = ((x >> 1) & 0x3F803F80u) | (x & 0x80008000u);
  f0 = __half2float(__ushort_as_half(static_cast<u16>(u & 0xFFFFu)));
  f1 = __half2float(__ushort_as_half(static_cast<u16>(u >> 16)));
}
__device__ __forceinline__ u32 add_bf16x2_f32(u32 bf_pair, float p0, float p1) {
  const float a0 = __uint_as_float(bf_pair << 16);
  const float a1 = __uint_as_float(bf_pair & 0xFFFF0000u);
  return f2bf(a0 + p0) | (f2bf(a1 + p1) << 16);
}
__device__ __forceinline__ float wave_max32(float v) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
  return v;
}
__device__ __forceinline__ float max_bf16_u4(const uint4& v) {
  float m = fabsf(__uint_as_float(v.x << 16));
  m = fmaxf(m, fabsf(__uint_as_float(v.x & 0xFFFF0000u)));
  m = fmaxf(m, fabsf(__uint_as_float(v.y << 16)));
  m = fmaxf(m, fabsf(__uint_as_float(v.y & 0xFFFF0000u)));
  m = fmaxf(m, fabsf(__uint_as_float(v.z << 16)));
  m = fmaxf(m, fabsf(__uint_as_float(v.z & 0xFFFF0000u)));
  m = fmaxf(m, fabsf(__uint_as_float(v.w << 16)));
  m = fmaxf(m, fabsf(__uint_as_float(v.w & 0xFFFF0000u)));
  return m;
}
__device__ __forceinline__ uint4 pack16_bf16_to_fp8(const uint4& v0, const uint4& v1, float inv) {
  uint4 p;
  p.x = Pack4Fp8Hw(__uint_as_float(v0.x << 16) * inv, __uint_as_float(v0.x & 0xFFFF0000u) * inv,
                   __uint_as_float(v0.y << 16) * inv, __uint_as_float(v0.y & 0xFFFF0000u) * inv);
  p.y = Pack4Fp8Hw(__uint_as_float(v0.z << 16) * inv, __uint_as_float(v0.z & 0xFFFF0000u) * inv,
                   __uint_as_float(v0.w << 16) * inv, __uint_as_float(v0.w & 0xFFFF0000u) * inv);
  p.z = Pack4Fp8Hw(__uint_as_float(v1.x << 16) * inv, __uint_as_float(v1.x & 0xFFFF0000u) * inv,
                   __uint_as_float(v1.y << 16) * inv, __uint_as_float(v1.y & 0xFFFF0000u) * inv);
  p.w = Pack4Fp8Hw(__uint_as_float(v1.z << 16) * inv, __uint_as_float(v1.z & 0xFFFF0000u) * inv,
                   __uint_as_float(v1.w << 16) * inv, __uint_as_float(v1.w & 0xFFFF0000u) * inv);
  return p;
}

__global__ void __launch_bounds__(256) r4dx_tp_ar_flag_bf16_fp8_rows_kernel(ArArgs a, int rows, int row_elems) {
  const int b = blockIdx.x, tid = threadIdx.x;
  __shared__ u32 s_seq;
  __shared__ int s_fail;
  __shared__ float red[8];
  if (tid == 0) {
    u32 s0 = 0;
    s_fail = ar_entry(a, b, &s0) ? 4 : 0;
    s_seq = s0;
  }
  lds_barrier();
  if (s_fail != 0) return;

  const u32 s = s_seq;
  const u32 slot = s & 1u;
  const int nb = static_cast<int>(gridDim.x);
  const int rpb = (rows + nb - 1) / nb;
  const int r0 = b * rpb;
  const int r1 = (r0 + rpb < rows) ? (r0 + rpb) : rows;
  const size_t row_bytes = static_cast<size_t>(row_elems) + 16u;
  const int n_bf16_u4 = row_elems >> 3;
  const int n_fp8_u4 = row_elems >> 4;
  char* dst_blk = a.peer_mbox + (size_t)slot * a.slot_stride + (size_t)b * a.blk_stride;
  const char* src_blk = a.my_mbox + (size_t)slot * a.slot_stride + (size_t)b * a.blk_stride;

  if (n_fp8_u4 <= 256) {
    for (int r = r0; r < r1; ++r) {
      const uint4* in_row = a.buf + (size_t)r * n_bf16_u4;
      uint4* dst_row = reinterpret_cast<uint4*>(dst_blk + (size_t)(r - r0) * row_bytes);
      uint4 v0{}, v1{};
      float lmax = 0.0f;
      if (tid < n_fp8_u4) {
        v0 = in_row[2 * tid];
        v1 = in_row[2 * tid + 1];
        lmax = fmaxf(max_bf16_u4(v0), max_bf16_u4(v1));
      }
      const float wmax = wave_max32(lmax);
      if ((tid & 31) == 0) red[tid >> 5] = wmax;
      lds_barrier();
      float rmax = red[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) rmax = fmaxf(rmax, red[i]);
      lds_barrier();
      const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
      const float inv = 1.0f / sc;
      if (tid == 0) dst_row[0] = make_uint4(fbits(sc), 0u, 0u, 0u);
      if (tid < n_fp8_u4) dst_row[1 + tid] = pack16_bf16_to_fp8(v0, v1, inv);
    }
  } else {
    for (int r = r0; r < r1; ++r) {
      const uint4* in_row = a.buf + (size_t)r * n_bf16_u4;
      uint4* dst_row = reinterpret_cast<uint4*>(dst_blk + (size_t)(r - r0) * row_bytes);
      float lmax = 0.0f;
      for (int k = tid; k < n_fp8_u4; k += 256) {
        lmax = fmaxf(lmax, fmaxf(max_bf16_u4(in_row[2 * k]), max_bf16_u4(in_row[2 * k + 1])));
      }
      const float wmax = wave_max32(lmax);
      if ((tid & 31) == 0) red[tid >> 5] = wmax;
      lds_barrier();
      float rmax = red[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) rmax = fmaxf(rmax, red[i]);
      lds_barrier();
      const float sc = fmaxf(rmax, 1e-6f) * (1.0f / 256.0f);
      const float inv = 1.0f / sc;
      if (tid == 0) dst_row[0] = make_uint4(fbits(sc), 0u, 0u, 0u);
      for (int k = tid; k < n_fp8_u4; k += 256) {
        dst_row[1 + k] = pack16_bf16_to_fp8(in_row[2 * k], in_row[2 * k + 1], inv);
      }
    }
  }

  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();

  if (tid == 0) {
    st_rel_sys(&a.peer_flags[(size_t)b * kFlagStride], s);
    u32 seen = 0;
    int rc = spin_flag_ge<0>(&a.my_flags[(size_t)b * kFlagStride], s, a.my_abort, a.peer_abort, a.timeout, 0, &seen);
    if (rc == 0 && (int)(seen - s) >= 2) {
      if ((ld_rlx_sys(a.my_abort) | ld_rlx_sys(a.peer_abort)) != 0u) rc = 2;
      else {
        note_failure(a.my_abort, a.st, ABORT_PROTOCOL, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
        rc = 3;
      }
    }
    if (rc == 1) note_failure(a.my_abort, a.st, ABORT_TIMEOUT, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
    else if (rc == 2) note_abort_exit(a.st, s);
    s_fail = rc;
  }
  __syncthreads();

  if (s_fail == 0) {
    for (int r = r0; r < r1; ++r) {
      const uint4* src_row = reinterpret_cast<const uint4*>(src_blk + (size_t)(r - r0) * row_bytes);
      uint4* io_row = a.buf + (size_t)r * n_bf16_u4;
      const float psc256 = __uint_as_float(src_row[0].x) * 256.0f;
      for (int k = tid; k < n_fp8_u4; k += 256) {
        const uint4 pf = src_row[1 + k];
        uint4 lv0 = io_row[2 * k];
        uint4 lv1 = io_row[2 * k + 1];
        float p0, p1;
        fp8x2_to_f32_d256(pf.x & 0xFFFFu, p0, p1);
        lv0.x = add_bf16x2_f32(lv0.x, p0 * psc256, p1 * psc256);
        fp8x2_to_f32_d256(pf.x >> 16, p0, p1);
        lv0.y = add_bf16x2_f32(lv0.y, p0 * psc256, p1 * psc256);
        fp8x2_to_f32_d256(pf.y & 0xFFFFu, p0, p1);
        lv0.z = add_bf16x2_f32(lv0.z, p0 * psc256, p1 * psc256);
        fp8x2_to_f32_d256(pf.y >> 16, p0, p1);
        lv0.w = add_bf16x2_f32(lv0.w, p0 * psc256, p1 * psc256);
        fp8x2_to_f32_d256(pf.z & 0xFFFFu, p0, p1);
        lv1.x = add_bf16x2_f32(lv1.x, p0 * psc256, p1 * psc256);
        fp8x2_to_f32_d256(pf.z >> 16, p0, p1);
        lv1.y = add_bf16x2_f32(lv1.y, p0 * psc256, p1 * psc256);
        fp8x2_to_f32_d256(pf.w & 0xFFFFu, p0, p1);
        lv1.z = add_bf16x2_f32(lv1.z, p0 * psc256, p1 * psc256);
        fp8x2_to_f32_d256(pf.w >> 16, p0, p1);
        lv1.w = add_bf16x2_f32(lv1.w, p0 * psc256, p1 * psc256);
        io_row[2 * k] = lv0;
        io_row[2 * k + 1] = lv1;
      }
    }
  }
}

// Single-block (32 threads) device-side argmax-pair exchange on block 0 of channel 0 (zero host sync).
__global__ void __launch_bounds__(32) r4dx_tp_ar_argmax_pair_kernel(ArArgs a, int32_t row_offset,
                                                                     int32_t* __restrict__ out_tok) {
  if (threadIdx.x != 0) return;
  u32 s = 0;
  if (ar_entry(a, 0, &s)) return;
  const u32 slot = s & 1u;
  const int32_t* pair = (const int32_t*)a.buf;
  const int32_t raw_idx = pair[0];
  const int32_t my_idx = (raw_idx == 0x7fffffff) ? 0x7fffffff : (raw_idx + row_offset);
  const u32 my_val_bits = (u32)pair[1];
  uint4* dst = (uint4*)(a.peer_mbox + (size_t)slot * a.slot_stride);
  const uint4* src = (const uint4*)(a.my_mbox + (size_t)slot * a.slot_stride);
  st_nt_128(dst, make_uint4((u32)my_idx, my_val_bits, 0u, 0u));
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  st_rel_sys(&a.peer_flags[0], s);
  u32 seen = 0;
  int rc = spin_flag_ge<0>(&a.my_flags[0], s, a.my_abort, a.peer_abort, a.timeout, 0, &seen);
  if (rc == 0 && (int)(seen - s) >= 2) {
    if ((ld_rlx_sys(a.my_abort) | ld_rlx_sys(a.peer_abort)) != 0u) rc = 2;
    else {
      note_failure(a.my_abort, a.st, ABORT_PROTOCOL, 0u, s, PH_FLAG_WAIT, a.channel, seen);
      rc = 3;
    }
  }
  if (rc == 1) note_failure(a.my_abort, a.st, ABORT_TIMEOUT, 0u, s, PH_FLAG_WAIT, a.channel, seen);
  else if (rc == 2) note_abort_exit(a.st, s);
  if (rc == 0) {
    const uint4 peer = ld_nt_128(src);
    const int32_t peer_idx = (int32_t)peer.x;
    const float peer_val = __uint_as_float(peer.y);
    const float my_val = __uint_as_float(my_val_bits);
    out_tok[0] = (peer_val > my_val || (peer_val == my_val && peer_idx < my_idx)) ? peer_idx : my_idx;
  }
}

__device__ __forceinline__ float tp_bf16_lo(u32 w) { return __uint_as_float((w & 0xFFFFu) << 16); }
__device__ __forceinline__ float tp_bf16_hi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }

// Single-block (32 threads) batched device-side argmax-pair exchange over channel 0 (rows <= 64).
__global__ void __launch_bounds__(32) r4dx_tp_ar_argmax_rows_kernel(ArArgs a, int32_t row_offset, int rows,
                                                                     int32_t* __restrict__ out_tok) {
  __shared__ u32 s_seq;
  __shared__ int s_bail;
  __shared__ int s_rc;
  const int tid = (int)threadIdx.x;
  if (tid == 0) {
    u32 s = 0;
    const int bailed = ar_entry(a, 0, &s);
    s_seq = s;
    s_bail = bailed;
  }
  lds_barrier();
  if (s_bail) return;
  const u32 s = s_seq;
  const u32 slot = s & 1u;
  const int32_t* pairs = (const int32_t*)a.buf;
  uint4* dst = (uint4*)(a.peer_mbox + (size_t)slot * a.slot_stride);
  const uint4* src = (const uint4*)(a.my_mbox + (size_t)slot * a.slot_stride);
  const int n_u4 = (rows + 1) >> 1;

  int32_t my_idx0 = 0x7fffffff, my_idx1 = 0x7fffffff;
  u32 my_val0 = 0u, my_val1 = 0u;
  if (tid < n_u4) {
    const int r0 = 2 * tid;
    const int32_t raw0 = pairs[2 * r0];
    my_idx0 = (raw0 == 0x7fffffff) ? 0x7fffffff : (raw0 + row_offset);
    my_val0 = (u32)pairs[2 * r0 + 1];
    const int r1 = r0 + 1;
    if (r1 < rows) {
      const int32_t raw1 = pairs[2 * r1];
      my_idx1 = (raw1 == 0x7fffffff) ? 0x7fffffff : (raw1 + row_offset);
      my_val1 = (u32)pairs[2 * r1 + 1];
    }
    st_nt_128(dst + tid, make_uint4((u32)my_idx0, my_val0, (u32)my_idx1, my_val1));
  }
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&a.peer_flags[0], s);
    u32 seen = 0;
    int rc = spin_flag_ge<0>(&a.my_flags[0], s, a.my_abort, a.peer_abort, a.timeout, 0, &seen);
    if (rc == 0 && (int)(seen - s) >= 2) {
      if ((ld_rlx_sys(a.my_abort) | ld_rlx_sys(a.peer_abort)) != 0u) rc = 2;
      else {
        note_failure(a.my_abort, a.st, ABORT_PROTOCOL, 0u, s, PH_FLAG_WAIT, a.channel, seen);
        rc = 3;
      }
    }
    if (rc == 1) note_failure(a.my_abort, a.st, ABORT_TIMEOUT, 0u, s, PH_FLAG_WAIT, a.channel, seen);
    else if (rc == 2) note_abort_exit(a.st, s);
    s_rc = rc;
  }
  __syncthreads();
  if (s_rc == 0 && tid < n_u4) {
    const uint4 peer = ld_nt_128(src + tid);
    const int r0 = 2 * tid;
    {
      const int32_t p_idx = (int32_t)peer.x;
      const float p_val = __uint_as_float(peer.y);
      const float m_val = __uint_as_float(my_val0);
      out_tok[r0] = (p_val > m_val || (p_val == m_val && p_idx < my_idx0)) ? p_idx : my_idx0;
    }
    const int r1 = r0 + 1;
    if (r1 < rows) {
      const int32_t p_idx = (int32_t)peer.z;
      const float p_val = __uint_as_float(peer.w);
      const float m_val = __uint_as_float(my_val1);
      out_tok[r1] = (p_val > m_val || (p_val == m_val && p_idx < my_idx1)) ? p_idx : my_idx1;
    }
  }
}

// Multi-block flag(d3, a0) bf16-in -> fp32-out all-reduce: exchanges bf16 over mailbox, sums directly
// to dst_f32 without intermediate bf16 store or F32 mailbox traffic.
__global__ void __launch_bounds__(256) r4dx_tp_ar_flag_bf16_to_f32_kernel(ArArgs a, float* __restrict__ dst_f32) {
  __shared__ u32 s_seq;
  __shared__ int s_bail;
  __shared__ int s_rc;
  const int b = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (tid == 0) {
    u32 s = 0;
    const int bailed = ar_entry(a, (u32)b, &s);
    s_seq = s;
    s_bail = bailed;
  }
  lds_barrier();
  if (s_bail) return;
  const u32 s = s_seq;
  const u32 slot = s & 1u;
  const int i0 = b * a.w;
  const int cnt = min(a.w, a.n16 - i0);
  const size_t moff = (size_t)b * a.blk_stride + (size_t)slot * a.slot_stride;
  uint4* dst = (uint4*)(a.peer_mbox + moff);
  const uint4* src = (const uint4*)(a.my_mbox + moff);
  uint4 x0{};
  const bool single_pass = (cnt <= (int)blockDim.x);
  if (single_pass) {
    if (tid < cnt) {
      x0 = a.buf[i0 + tid];
      st_nt_128(dst + tid, x0);
    }
  } else {
    for (int j = tid; j < cnt; j += (int)blockDim.x) {
      dst[j] = a.buf[i0 + j];
    }
  }
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&a.peer_flags[(size_t)b * kFlagStride], s);
    u32 seen = 0;
    int rc = spin_flag_ge<0>(&a.my_flags[(size_t)b * kFlagStride], s, a.my_abort, a.peer_abort, a.timeout, 0, &seen);
    if (rc == 0 && (int)(seen - s) >= 2) {
      if ((ld_rlx_sys(a.my_abort) | ld_rlx_sys(a.peer_abort)) != 0u) rc = 2;
      else {
        note_failure(a.my_abort, a.st, ABORT_PROTOCOL, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
        rc = 3;
      }
    }
    if (rc == 1) note_failure(a.my_abort, a.st, ABORT_TIMEOUT, (u32)b, s, PH_FLAG_WAIT, a.channel, seen);
    else if (rc == 2) note_abort_exit(a.st, s);
    s_rc = rc;
  }
  __syncthreads();
  if (s_rc == 0) {
    float4* out4 = (float4*)(dst_f32 + (size_t)i0 * 8);
    if (single_pass) {
      if (tid < cnt) {
        const uint4 p = ld_nt_128(src + tid);
        out4[tid * 2 + 0] = make_float4(tp_bf16_lo(x0.x) + tp_bf16_lo(p.x), tp_bf16_hi(x0.x) + tp_bf16_hi(p.x),
                                        tp_bf16_lo(x0.y) + tp_bf16_lo(p.y), tp_bf16_hi(x0.y) + tp_bf16_hi(p.y));
        out4[tid * 2 + 1] = make_float4(tp_bf16_lo(x0.z) + tp_bf16_lo(p.z), tp_bf16_hi(x0.z) + tp_bf16_hi(p.z),
                                        tp_bf16_lo(x0.w) + tp_bf16_lo(p.w), tp_bf16_hi(x0.w) + tp_bf16_hi(p.w));
      }
    } else {
      for (int j = tid; j < cnt; j += (int)blockDim.x) {
        const uint4 m = a.buf[i0 + j];
        const uint4 p = src[j];
        out4[j * 2 + 0] = make_float4(tp_bf16_lo(m.x) + tp_bf16_lo(p.x), tp_bf16_hi(m.x) + tp_bf16_hi(p.x),
                                      tp_bf16_lo(m.y) + tp_bf16_lo(p.y), tp_bf16_hi(m.y) + tp_bf16_hi(p.y));
        out4[j * 2 + 1] = make_float4(tp_bf16_lo(m.z) + tp_bf16_lo(p.z), tp_bf16_hi(m.z) + tp_bf16_hi(p.z),
                                      tp_bf16_lo(m.w) + tp_bf16_lo(p.w), tp_bf16_hi(m.w) + tp_bf16_hi(p.w));
      }
    }
  }
}

// EmulatedComm's add (docs/tp.md 6.5): same add_bf16x8, operand order (mine, peer).
__global__ void __launch_bounds__(256) r4dx_tp_add_bf16_kernel(uint4* __restrict__ inout,
                                                               const uint4* __restrict__ peer, u64 n16) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (u64)gridDim.x * blockDim.x)
    inout[i] = add_bf16x8(inout[i], peer[i]);
}

// WallClockRate validation (ar_bench.hip 685-692).
__global__ void r4dx_tp_clock_probe_kernel(u64* out, int iters) {
  if (threadIdx.x != 0) return;
  const u64 t0 = (u64)wall_clock64();
  for (int i = 0; i < iters; ++i) __builtin_amdgcn_s_sleep(127);
  const u64 t1 = (u64)wall_clock64();
  out[0] = t0;
  out[1] = t1;
}

// Copy the VRAM Status to the rank's MIRROR line in host memory (ar_bench.hip 728-732).
__global__ void r4dx_tp_publish_status_kernel(const u32* __restrict__ src, u32* dst, int nwords) {
  const int t = threadIdx.x;
  if (t < nwords) st_rlx_sys(dst + t, src[t]);
  __threadfence_system();
}

// ---- test and benchmark support (ar_bench.hip 695-759, 1042-1049) ------------------------------
__global__ void r4dx_tp_test_fill_hash_kernel(uint4* __restrict__ p, u64 n16, u32 salt) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (u64)gridDim.x * blockDim.x) {
    const u32 x = (u32)i * 4u ^ salt ^ (u32)(i >> 30);
    p[i] = make_uint4(mix32(x), mix32(x + 1u), mix32(x + 2u), mix32(x + 3u));
  }
}

// ring[k][j] = pattern(base_call + k, j, rank); grid.y = calls in the ring.
__global__ void r4dx_tp_test_gen_kernel(u16* __restrict__ ring, u64 base_call, u32 n_elem, int rank) {
  const u32 k = blockIdx.y;
  const u64 call = base_call + k;
  u16* row = ring + (size_t)k * n_elem;
  for (u32 j = blockIdx.x * blockDim.x + threadIdx.x; j < n_elem; j += gridDim.x * blockDim.x)
    row[j] = (u16)(fbits((float)pat_val(call, j, rank)) >> 16);  // small integers: exact
}

// Compare every output against the exact bf16 sum; count mismatches and keep the smallest
// (call, elem) with its got-bits in one 64-bit key via atomicMin. Each thread accumulates locally and
// issues one atomic pair at the end (tp_bench issued one per mismatching element, which takes tens
// of seconds on one contended address when a whole batch is wrong).
__global__ void r4dx_tp_test_verify_kernel(const u16* __restrict__ ring, u64 base_call, u32 n_elem, Status* st) {
  const u32 k = blockIdx.y;
  const u64 call = base_call + k;
  const u16* row = ring + (size_t)k * n_elem;
  u32 bad = 0;
  u64 key_min = ~0ull;
  for (u32 j = blockIdx.x * blockDim.x + threadIdx.x; j < n_elem; j += gridDim.x * blockDim.x) {
    const u32 got = row[j];
    if (got != expected_bits(call, j)) {
      ++bad;
      const u64 key = (call << 36) | ((u64)j << 16) | (u64)got;
      key_min = key < key_min ? key : key_min;
    }
  }
  if (bad != 0u) {
    atomicAdd(&st->mismatches, bad);
    atomicMin(&st->min_key, key_min);
  }
}

// Memory-bound decode filler: stream rd_words 16-B words (VRAM ring window) and read-modify-write
// wr_words 16-B words of a per-rank "state" buffer (leaves dirty L2 lines, like the GDN state update).
__global__ void __launch_bounds__(256) r4dx_tp_test_filler_kernel(const uint4* __restrict__ rd, u64 rd_words,
                                                                  uint4* __restrict__ wr, u64 wr_words, u32* sink) {
  const u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  const u64 nthr = (u64)gridDim.x * blockDim.x;
  u32 acc = 0;
  u64 i = tid;
  for (; i + 3 * nthr < rd_words; i += 4 * nthr) {
    const uint4 a = rd[i], b = rd[i + nthr], c = rd[i + 2 * nthr], d = rd[i + 3 * nthr];
    acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
  }
  for (; i < rd_words; i += nthr) {
    const uint4 a = rd[i];
    acc ^= a.x ^ a.y ^ a.z ^ a.w;
  }
  for (u64 j = tid; j < wr_words; j += nthr) {
    uint4 v = wr[j];
    v.x += 1u;
    v.y += 1u;
    v.z += 1u;
    v.w += 1u;
    wr[j] = v;
  }
  if (acc == 0x9E3779B9u) sink[blockIdx.x & 255u] = acc;  // keeps the reads alive; practically never taken
}

// Submission probe (docs/tp.md Appendix B N56): one thread stores the device wall clock to out[1],
// then release-stores `value` to out[0], both at system scope into mapped host memory, so a host
// thread polling out[0] sees the kernel START without making any HIP call.
__global__ void r4dx_tp_test_marker_kernel(u64* out, u64 value) {
  if (threadIdx.x != 0) return;
  __hip_atomic_store(out + 1, (u64)wall_clock64(), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __hip_atomic_store(out, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Decode condition (b): same grid, same chunking as the all-reduce, buf = buf + local; no host traffic.
__global__ void __launch_bounds__(1024) r4dx_tp_test_standin_kernel(uint4* __restrict__ buf,
                                                                    const uint4* __restrict__ local, int n16,
                                                                    int w) {
  const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  const int start = b * w;
  const int end = (start + w < n16) ? start + w : n16;
  for (int k = start + tid; k < end; k += nt) buf[k] = add_bf16x8(buf[k], local[k]);
}

[[noreturn]] void Bad(const std::string& what) { throw std::invalid_argument(what); }

void CheckNt(const char* who, int nt) {
  if (nt < 32 || nt > 1024 || nt % 32 != 0)
    Bad(std::string(who) + ": nt = " + std::to_string(nt) + " (need a multiple of 32 in [32, 1024])");
}

}  // namespace

extern "C" {

void r4dx_tp_ar_flag_bf16(const R4dxTpArArgs* a, int nt, int64_t stream) {
  static const char* kWho = "r4dx_tp_ar_flag_bf16";
  if (a == nullptr) Bad(std::string(kWho) + ": null args");
  if (a->buf == 0 || a->peer_mbox == 0 || a->my_mbox == 0 || a->peer_flags == 0 || a->my_flags == 0 ||
      a->my_abort == 0 || a->peer_abort == 0 || a->seq == 0 || a->status == 0)
    Bad(std::string(kWho) + ": null pointer argument");
  if (a->n16 < 1 || a->nb < 1 || a->nb > static_cast<int>(kR4dxTpNbMax) || a->w < 1 ||
      static_cast<int64_t>(a->nb - 1) * a->w >= a->n16 ||
      static_cast<int64_t>(a->nb) * a->w < a->n16)
    Bad(std::string(kWho) + ": bad chunking n16 " + std::to_string(a->n16) + ", nb " + std::to_string(a->nb) +
        ", w " + std::to_string(a->w) + " (need nb in [1, 64] and (nb-1)*w < n16 <= nb*w)");
  if (a->blk_stride % kR4dxTpLineBytes != 0 || static_cast<int64_t>(a->blk_stride) < static_cast<int64_t>(a->w) * 16 ||
      static_cast<uint64_t>(a->slot_stride) < static_cast<uint64_t>(a->nb) * a->blk_stride)
    Bad(std::string(kWho) + ": bad mailbox strides blk " + std::to_string(a->blk_stride) + ", slot " +
        std::to_string(a->slot_stride));
  if ((a->drain != 1 && a->drain != 3) || (a->acq != 0 && a->acq != 1) || (a->spin_acq != 0 && a->spin_acq != 1))
    Bad(std::string(kWho) + ": drain must be 1|3, acq and spin_acq 0|1");
  if (a->timeout_ticks == 0) Bad(std::string(kWho) + ": timeout_ticks is 0");
  CheckNt(kWho, nt);
  if (nt <= 256 && a->drain == 3 && a->acq == 0 && a->spin_acq == 0) {
    hipLaunchKernelGGL(r4dx_tp_ar_flag_bf16_kernel, dim3(static_cast<unsigned>(a->nb)), dim3(static_cast<unsigned>(nt)),
                       0, (hipStream_t)stream, typed_args(*a));
  } else {
    hipLaunchKernelGGL(r4dx_tp_ar_flag_bf16_generic_kernel, dim3(static_cast<unsigned>(a->nb)),
                       dim3(static_cast<unsigned>(nt)), 0, (hipStream_t)stream, typed_args(*a));
  }
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_ar_flag_f32(const R4dxTpArArgs* a, int nt, int64_t stream) {
  static const char* kWho = "r4dx_tp_ar_flag_f32";
  if (a == nullptr) Bad(std::string(kWho) + ": null args");
  if (a->buf == 0 || a->peer_mbox == 0 || a->my_mbox == 0 || a->peer_flags == 0 || a->my_flags == 0 ||
      a->my_abort == 0 || a->peer_abort == 0 || a->seq == 0 || a->status == 0)
    Bad(std::string(kWho) + ": null pointer argument");
  if (a->n16 < 1 || a->nb < 1 || a->nb > static_cast<int>(kR4dxTpNbMax) || a->w < 1 ||
      static_cast<int64_t>(a->nb - 1) * a->w >= a->n16 || static_cast<int64_t>(a->nb) * a->w < a->n16)
    Bad(std::string(kWho) + ": bad chunking");
  if (a->timeout_ticks == 0) Bad(std::string(kWho) + ": timeout_ticks is 0");
  CheckNt(kWho, nt);
  if (nt > 256) Bad(std::string(kWho) + ": nt must be <= 256");
  hipLaunchKernelGGL(r4dx_tp_ar_flag_f32_kernel, dim3(static_cast<unsigned>(a->nb)), dim3(static_cast<unsigned>(nt)),
                     0, (hipStream_t)stream, typed_args(*a));
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_ar_argmax_pair(const R4dxTpArArgs* a, int32_t row_offset, int64_t out_tok, int64_t stream) {
  static const char* kWho = "r4dx_tp_ar_argmax_pair";
  if (a == nullptr || a->buf == 0 || out_tok == 0 || a->peer_mbox == 0 || a->my_mbox == 0 || a->peer_flags == 0 ||
      a->my_flags == 0 || a->my_abort == 0 || a->peer_abort == 0 || a->seq == 0 || a->status == 0 ||
      a->timeout_ticks == 0)
    Bad(std::string(kWho) + ": invalid argument");
  hipLaunchKernelGGL(r4dx_tp_ar_argmax_pair_kernel, dim3(1), dim3(32), 0, (hipStream_t)stream, typed_args(*a),
                     row_offset, (int32_t*)out_tok);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_add_bf16(int64_t inout, int64_t peer, int64_t n, int64_t stream) {
  if (n <= 0) return;
  if (n % 8 != 0 || inout == 0 || peer == 0)
    Bad("r4dx_tp_add_bf16: n = " + std::to_string(n) + " (need non-null buffers and n % 8 == 0)");
  const u64 n16 = static_cast<u64>(n) / 8;
  const u64 blocks = std::min<u64>((n16 + 255) / 256, 4096);
  hipLaunchKernelGGL(r4dx_tp_add_bf16_kernel, dim3(static_cast<unsigned>(blocks)), dim3(256), 0, (hipStream_t)stream,
                     (uint4*)inout, (const uint4*)peer, n16);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_clock_probe(int64_t out_u64x2, int iters, int64_t stream) {
  if (out_u64x2 == 0 || iters < 0) Bad("r4dx_tp_clock_probe: null output or negative iters");
  hipLaunchKernelGGL(r4dx_tp_clock_probe_kernel, dim3(1), dim3(32), 0, (hipStream_t)stream, (u64*)out_u64x2, iters);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_publish_status(int64_t status_dev, int64_t mirror_host, int64_t stream) {
  if (status_dev == 0 || mirror_host == 0) Bad("r4dx_tp_publish_status: null pointer");
  hipLaunchKernelGGL(r4dx_tp_publish_status_kernel, dim3(1), dim3(64), 0, (hipStream_t)stream,
                     (const u32*)status_dev, (u32*)mirror_host, 16);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_test_gen_bf16(int64_t ring, uint64_t base_call, uint32_t n_elem, int calls, int rank, int64_t stream) {
  if (calls <= 0 || n_elem == 0) return;
  if (ring == 0) Bad("r4dx_tp_test_gen_bf16: null ring");
  const u32 gx = std::max<u32>(1, std::min<u32>(64, (n_elem + 255) / 256));
  hipLaunchKernelGGL(r4dx_tp_test_gen_kernel, dim3(gx, static_cast<unsigned>(calls)), dim3(256), 0,
                     (hipStream_t)stream, (u16*)ring, (u64)base_call, n_elem, rank);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_test_verify_bf16(int64_t ring, uint64_t base_call, uint32_t n_elem, int calls, int64_t rec,
                              int64_t stream) {
  if (calls <= 0 || n_elem == 0) return;
  if (ring == 0 || rec == 0) Bad("r4dx_tp_test_verify_bf16: null pointer");
  if (n_elem >= (1u << 20)) Bad("r4dx_tp_test_verify_bf16: n_elem must be < 2^20 (mismatch key packing)");
  const u32 gx = std::max<u32>(1, std::min<u32>(64, (n_elem + 255) / 256));
  hipLaunchKernelGGL(r4dx_tp_test_verify_kernel, dim3(gx, static_cast<unsigned>(calls)), dim3(256), 0,
                     (hipStream_t)stream, (const u16*)ring, (u64)base_call, n_elem, (Status*)rec);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_test_filler(int64_t rd, uint64_t rd_words, int64_t wr, uint64_t wr_words, int64_t sink_u32x256,
                         int grid, int64_t stream) {
  if (grid < 1 || sink_u32x256 == 0) Bad("r4dx_tp_test_filler: grid < 1 or null sink");
  hipLaunchKernelGGL(r4dx_tp_test_filler_kernel, dim3(static_cast<unsigned>(grid)), dim3(256), 0, (hipStream_t)stream,
                     (const uint4*)rd, (u64)rd_words, (uint4*)wr, (u64)wr_words, (u32*)sink_u32x256);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_test_fill_hash(int64_t p, uint64_t n16, uint32_t salt, int grid, int64_t stream) {
  if (n16 == 0) return;
  if (p == 0 || grid < 1) Bad("r4dx_tp_test_fill_hash: null pointer or grid < 1");
  hipLaunchKernelGGL(r4dx_tp_test_fill_hash_kernel, dim3(static_cast<unsigned>(grid)), dim3(256), 0,
                     (hipStream_t)stream, (uint4*)p, (u64)n16, salt);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_test_standin_bf16(int64_t buf, int64_t local, int n16, int nb, int w, int nt, int64_t stream) {
  if (buf == 0 || local == 0 || n16 < 1 || nb < 1 || w < 1) Bad("r4dx_tp_test_standin_bf16: bad arguments");
  CheckNt("r4dx_tp_test_standin_bf16", nt);
  hipLaunchKernelGGL(r4dx_tp_test_standin_kernel, dim3(static_cast<unsigned>(nb)), dim3(static_cast<unsigned>(nt)), 0,
                     (hipStream_t)stream, (uint4*)buf, (const uint4*)local, n16, w);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_test_marker(int64_t host_u64x2, uint64_t value, int64_t stream) {
  if (host_u64x2 == 0) Bad("r4dx_tp_test_marker: null output");
  hipLaunchKernelGGL(r4dx_tp_test_marker_kernel, dim3(1), dim3(32), 0, (hipStream_t)stream, (u64*)host_u64x2,
                     (u64)value);
  R4DX_HIP_CHECK(hipGetLastError());
}

int r4dx_tp_test_filler_occupancy() {
  int occ = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, r4dx_tp_test_filler_kernel, 256, 0) != hipSuccess || occ < 1)
    occ = 4;
  (void)hipGetLastError();
  return occ;
}

void r4dx_tp_ar_argmax_rows(const R4dxTpArArgs* a, int32_t row_offset, int rows, int64_t out_tok, int64_t stream) {
  static const char* kWho = "r4dx_tp_ar_argmax_rows";
  if (rows <= 0) return;
  if (rows > 64) Bad(std::string(kWho) + ": rows must be <= 64");
  if (a == nullptr || a->buf == 0 || out_tok == 0 || a->peer_mbox == 0 || a->my_mbox == 0 || a->peer_flags == 0 ||
      a->my_flags == 0 || a->my_abort == 0 || a->peer_abort == 0 || a->seq == 0 || a->status == 0 ||
      a->timeout_ticks == 0 || static_cast<uint64_t>(rows) * 8u > static_cast<uint64_t>(a->slot_stride))
    Bad(std::string(kWho) + ": invalid argument");
  hipLaunchKernelGGL(r4dx_tp_ar_argmax_rows_kernel, dim3(1), dim3(32), 0, (hipStream_t)stream, typed_args(*a),
                     row_offset, rows, (int32_t*)out_tok);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_ar_flag_bf16_to_f32(const R4dxTpArArgs* a, int n_threads, int64_t dst_f32, int64_t stream) {
  static const char* kWho = "r4dx_tp_ar_flag_bf16_to_f32";
  CheckNt(kWho, n_threads);
  if (a == nullptr || a->buf == 0 || dst_f32 == 0 || (dst_f32 & 15) != 0 || a->peer_mbox == 0 || a->my_mbox == 0 ||
      a->peer_flags == 0 || a->my_flags == 0 || a->my_abort == 0 || a->peer_abort == 0 || a->seq == 0 ||
      a->status == 0 || a->n16 < 1 || a->nb < 1 || a->w < 1 || a->timeout_ticks == 0)
    Bad(std::string(kWho) + ": invalid argument");
  hipLaunchKernelGGL(r4dx_tp_ar_flag_bf16_to_f32_kernel, dim3(static_cast<unsigned>(a->nb)),
                     dim3(static_cast<unsigned>(n_threads)), 0, (hipStream_t)stream, typed_args(*a),
                     (float*)dst_f32);
  R4DX_HIP_CHECK(hipGetLastError());
}

void r4dx_tp_ar_flag_bf16_fp8_rows(const R4dxTpArArgs* a, int nt, int rows, int row_elems, int64_t stream) {
  static const char* kWho = "r4dx_tp_ar_flag_bf16_fp8_rows";
  if (nt != 256 || rows < 1 || row_elems < 16 || (row_elems % 16) != 0)
    Bad(std::string(kWho) + ": need nt=256, rows>=1, row_elems%16==0");
  if (a == nullptr || a->buf == 0 || a->peer_mbox == 0 || a->my_mbox == 0 || a->peer_flags == 0 ||
      a->my_flags == 0 || a->my_abort == 0 || a->peer_abort == 0 || a->seq == 0 || a->status == 0 ||
      a->nb < 1 || a->nb > static_cast<int>(kR4dxTpNbMax) || (a->blk_stride % kR4dxTpLineBytes) != 0 ||
      a->timeout_ticks == 0)
    Bad(std::string(kWho) + ": invalid argument");
  const int rpb = (rows + a->nb - 1) / a->nb;
  const size_t row_bytes = static_cast<size_t>(row_elems) + 16u;
  if (static_cast<size_t>(rpb) * row_bytes > a->blk_stride ||
      static_cast<size_t>(a->nb) * a->blk_stride > a->slot_stride)
    Bad(std::string(kWho) + ": mailbox stride overflow");
  hipLaunchKernelGGL(r4dx_tp_ar_flag_bf16_fp8_rows_kernel, dim3(static_cast<unsigned>(a->nb)), dim3(256), 0,
                     (hipStream_t)stream, typed_args(*a), rows, row_elems);
  R4DX_HIP_CHECK(hipGetLastError());
}

}  // extern "C"
