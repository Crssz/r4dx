// tests/model/moe_w4a4_host_emu.h -- a host (plain C++) emulation of the device-side names
// moe_trellis_decode_w4a4.hip uses, so test_moe_w4a4_decode_emu.cpp can EXECUTE the kernel source on
// the CPU with real threads: one OS thread per GPU thread, a workgroup barrier, per-wave collectives
// (shuffles and the iu4 K=32 WMMA in the contract's fragment map), workgroup-local shared memory,
// and global atomics for the ticket. Several workgroups run concurrently, so the
// last-split-finishes protocol is exercised for real.
//
// What it is NOT: it knows nothing about the hardware. The WMMA is the software tile of the wildly
// simple contract map (A row r on lanes r and r + 16, B col c on lanes c and c + 16, reg = k[3],
// nibble n = k[2:0] at bits [4n+3:4n], signed reads); it checks that the kernel's plumbing (which
// words reach which lane and block, the A4/SA reads and code-sum recomputation, the epilogue's fmaf
// chain, the K slicing, the ticket protocol) is right, not that the hardware agrees.
#pragma once

#ifndef R4DX_W4A4_EMU
#error "moe_w4a4_host_emu.h is the host emulation: compile with R4DX_W4A4_EMU defined"
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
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
struct Wave : Barrier {
  alignas(16) int aS[32][16];  // lane's A fragment as signed nibbles, k within the lane's half
  alignas(16) int bS[32][16];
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

inline float shfl_xor(float v, int m) {
  Wave& w = *t_wave;
  w.xf[t_lane] = v;
  w.wait();
  const float r = w.xf[t_lane ^ m];
  w.wait();
  return r;
}
inline float shfl(float v, int src) {
  Wave& w = *t_wave;
  w.xf[t_lane] = v;
  w.wait();
  const float r = w.xf[src];
  w.wait();
  return r;
}

// v_wmma_i32_16x16x32_iu4: signed x signed (a_neg / b_neg are compile-time true at every call).
// aS[L][j] = lane L's nibble j of its half (row/col L & 15, k = 16 * (L >> 4) + j) minus 8.
template <class V2, class V8>
inline V8 wmma_iu4(V2 a, V2 b, V8 c) {
  Wave& w = *t_wave;
  const int L = t_lane;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int reg = j >> 3;
    // the hardware reads each iu4 nibble as a two's-complement signed 4-bit value (measured on
    // gfx1201), not nib - 8: the stored nibble is the two's-complement representation of the code.
    w.aS[L][j] = (((a[reg] >> (4 * (j & 7))) & 15) < 8 ? (int)((a[reg] >> (4 * (j & 7))) & 15)
                                                        : (int)((a[reg] >> (4 * (j & 7))) & 15) - 16);
    w.bS[L][j] = (((b[reg] >> (4 * (j & 7))) & 15) < 8 ? (int)((b[reg] >> (4 * (j & 7))) & 15)
                                                        : (int)((b[reg] >> (4 * (j & 7))) & 15) - 16);
  }
  w.wait();
  V8 d;
  const int col = L & 15;
  for (int e = 0; e < 8; ++e) {
    const int row = 8 * (L >> 4) + e;
    int s = c[e];
    for (int h = 0; h < 2; ++h)
      for (int j = 0; j < 16; ++j) s += w.aS[row + 16 * h][j] * w.bS[col + 16 * h][j];
    d[e] = s;
  }
  w.wait();
  return d;
}

template <class F, class... Args>
void run_block(unsigned bx, unsigned by, unsigned bz, unsigned block, F fn, Args... args) {
  auto g = std::make_unique<Group>((int)block);
  std::vector<std::thread> th;
  th.reserve(block);
  for (unsigned t = 0; t < block; ++t)
    th.emplace_back([&, t] {
      t_tid = Dim{t, 0, 0};
      t_bid = Dim{bx, by, bz};
      t_group = g.get();
      t_wave = &g->waves[t / 32];
      t_lane = (int)(t & 31);
      fn(args...);
    });
  for (auto& x : th) x.join();
}

template <class F, class... Args>
void launch(unsigned gx, unsigned gy, unsigned gz, unsigned block, F fn, Args... args) {
  const unsigned total = gx * gy * gz;
  const unsigned conc = std::max(1u, std::min(total, 1536u / block));
  std::atomic<unsigned> next{0};
  std::vector<std::thread> workers;
  for (unsigned w = 0; w < conc; ++w)
    workers.emplace_back([&] {
      for (;;) {
        const unsigned id = next.fetch_add(1);
        if (id >= total) break;
        run_block(id % gx, (id / gx) % gy, id / (gx * gy), block, fn, args...);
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
#define __syncwarp() emu::t_wave->wait()
#define __threadfence() std::atomic_thread_fence(std::memory_order_seq_cst)
#define __shfl_xor(v, m, w) emu::shfl_xor((v), (m))
#define __shfl_sync(m, v, s) emu::shfl((v), (s))
#define __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(sa, a, sb, b, c, cl) emu::wmma_iu4((a), (b), (c))

inline unsigned atomicAdd(unsigned* p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }

// The HIP launch surface the entry uses, so the entry compiles identically on both paths.
typedef int hipError_t;
constexpr hipError_t hipSuccess = 0;
constexpr hipError_t hipErrorInvalidValue = 1;
typedef void* hipStream_t;
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
inline hipError_t hipGetLastError() { return hipSuccess; }
#define hipLaunchKernelGGL(kern, grid, block, smem, stream, ...) \
  emu::launch((grid).x, (grid).y, (grid).z, (block).x, kern, __VA_ARGS__)