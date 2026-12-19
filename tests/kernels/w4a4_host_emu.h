// tests/kernels/w4a4_host_emu.h -- a host (plain C++) emulation of the device-side names
// r4d_gemm_w4a4_nt_m256.hip uses, so test_gemm_w4a4_emu.cpp can EXECUTE the production kernel source on
// the CPU with real threads: one OS thread per GPU thread, a workgroup barrier, per-wave collectives (the
// iu4 WMMA of the contract's fragment map, the FWHT partner fetch), shared memory per workgroup, global
// atomics for the ticket. Several workgroups run concurrently, so the last-block-finishes protocol is
// exercised for real. The HIP host surface the unit's entries use (dim3, hipStream_t, hipLaunchKernelGGL,
// hipGetLastError, ...) is stubbed here too, so the entries themselves run under emu as synchronous
// launches.
//
// What it is NOT: it knows nothing about the hardware. The WMMA is the software tile of the contract's
// iu4 K=32 fragment map (A row r / B col c on lanes r and r + 16, VGPR reg = k[3], nibble n = k[2:0] at
// bits [4n+3:4n], neg read s = nibble - 8, D row 8 (L >> 4) + e at col L & 15): it checks that the
// kernel's plumbing (which words reach which lane and block, the row-sum staging, the K slicing,
// the reduction, the ticket protocol, the FWHT epilogue) is right, not that the hardware agrees.
#pragma once

#ifndef W4A4_EMU
#error "w4a4_host_emu.h is the host emulation: compile with W4A4_EMU defined (see test_gemm_w4a4_emu.cpp)"
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace emu {

struct Barrier {
  std::mutex m;
  std::condition_variable cv;
  int n;
  int count = 0;
  unsigned gen = 0;
  explicit Barrier(int n_ = 1) : n(n_) {}
  void wait() {
    std::unique_lock<std::mutex> l(m);
    const unsigned g = gen;
    if (++count == n) {
      count = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(l, [&] { return gen != g; });
    }
  }
};
struct Dim { unsigned x = 0, y = 0, z = 0; };
// a wave: its barrier and the exchange buffers of the collectives
struct Wave : Barrier {
  alignas(16) unsigned char xa[32][8];
  alignas(16) unsigned char xb[32][8];
  float xf[32];
  Wave() : Barrier(32) {}
};
struct Group {
  Barrier bar;
  std::unique_ptr<Wave[]> waves;
  alignas(16) unsigned char lds[65536];
  explicit Group(int nthreads) : bar(nthreads), waves(new Wave[nthreads / 32]) {}
};

inline thread_local Dim t_tid, t_bid;
inline thread_local Group* t_group = nullptr;
inline thread_local Wave* t_wave = nullptr;
inline thread_local int t_lane = 0;

inline void wg_barrier() { t_group->bar.wait(); }

// v_wmma_i32_16x16x32_iu4, signed x signed (a_neg = b_neg = true): a, b are the lane's 8 bytes (2 ints),
// c the lane's 8 accumulators. The contract's fragment map: A row r / B col c on lanes r and r + 16,
// VGPR reg = k[3], nibble n = k[2:0] at bits [4n+3:4n]; the hardware reads each nibble as a
// two's-complement signed 4-bit value (measured on gfx1201: a single nibble n reads n for n < 8 and
// n - 16 for n >= 8 -- NOT n - 8), so the stored nibble is the two's-complement representation of the
// signed code: the activation's q in [-8, 7] stores q & 15 and the weight's q - 8 stores (q - 8) & 15.
template <class V2, class V8>
inline V8 wmma_iu4(V2 a, V2 b, V8 c) {
  Wave& w = *t_wave;
  const int L = t_lane;
  std::memcpy(w.xa[L], &a, 8);
  std::memcpy(w.xb[L], &b, 8);
  w.wait();
  V8 d;
  const int col = L & 15;
  for (int e = 0; e < 8; ++e) {
    const int row = 8 * (L >> 4) + e;
    int s = c[e];
    for (int h = 0; h < 2; ++h)
      for (int r = 0; r < 2; ++r)
        for (int n = 0; n < 8; ++n) {
          const unsigned av = ((const unsigned*)w.xa[row + 16 * h])[r];
          const unsigned bv = ((const unsigned*)w.xb[col + 16 * h])[r];
          const int as = (int)((av >> (4 * n)) & 0xFu), bs = (int)((bv >> (4 * n)) & 0xFu);
          s += (as < 8 ? as : as - 16) * (bs < 8 ? bs : bs - 16);
        }
    d[e] = s;
  }
  w.wait();
  return d;
}
inline float shfl_xor(float v, int m) {
  Wave& w = *t_wave;
  w.xf[t_lane] = v;
  w.wait();
  const float r = w.xf[t_lane ^ m];
  w.wait();
  return r;
}
// run `fn(args...)` as a kernel: grid (gx, gy), `block` threads (a multiple of 32) per workgroup;
// workgroups run concurrently as far as the thread budget allows
template <class F, class... Args>
void run_block(unsigned bx, unsigned by, unsigned block, F fn, Args... args) {
  auto g = std::make_unique<Group>((int)block);
  std::vector<std::thread> th;
  th.reserve(block);
  for (unsigned t = 0; t < block; ++t)
    th.emplace_back([&, t] {
      t_tid = Dim{t, 0, 0};
      t_bid = Dim{bx, by, 0};
      t_group = g.get();
      t_wave = &g->waves[t / 32];
      t_lane = (int)(t & 31);
      fn(args...);
    });
  for (auto& x : th) x.join();
}
template <class F, class... Args>
void launch(unsigned gx, unsigned gy, unsigned block, F fn, Args... args) {
  const unsigned total = gx * gy;
  const unsigned conc = std::max(1u, std::min(total, 1536u / block));
  std::atomic<unsigned> next{0};
  std::vector<std::thread> workers;
  for (unsigned w = 0; w < conc; ++w)
    workers.emplace_back([&] {
      for (;;) {
        const unsigned id = next.fetch_add(1);
        if (id >= total) break;
        run_block(id % gx, id / gx, block, fn, args...);
      }
    });
  for (auto& t : workers) t.join();
}

}  // namespace emu

// ---- the device-side names --------------------------------------------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define __shared__
#define threadIdx (emu::t_tid)
#define blockIdx (emu::t_bid)
#define __syncthreads() emu::wg_barrier()
#define __threadfence() std::atomic_thread_fence(std::memory_order_seq_cst)
#define __shfl_xor(v, m, w) emu::shfl_xor((v), (m))
#define __builtin_amdgcn_readfirstlane(x) (x)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(an, a, bn, b, c, cl) emu::wmma_iu4((a), (b), (c))

inline unsigned atomicAdd(unsigned* p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }

typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));

// r4d_fwht128.h's partner fetch (the DPP row_xmask of lane l ^ MASK)
template <int MASK>
inline float r4d_fwht_partner(float v) { return emu::shfl_xor(v, MASK); }

// ---- the HIP host surface the unit's entries use (synchronous launches, no device) ------------------------------
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x_ = 0, unsigned y_ = 0, unsigned z_ = 0) : x(x_), y(y_), z(z_) {}
};
typedef void* hipStream_t;
typedef int hipError_t;
#define hipSuccess 0
inline hipError_t hipGetLastError() { return hipSuccess; }
inline const char* hipGetErrorString(hipError_t) { return "ok"; }
#define hipLaunchKernelGGL(kernel, grid, block, smem, stream, ...) \
  emu::launch((grid).x, (grid).y, (block).x, (kernel), __VA_ARGS__)