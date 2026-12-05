// tool_q4moe_hc_prefill_bench: wall-clock times of the HC prefill kernels (hc_prefill.h) at qwen4_moe's shape (hc 4,
// hidden 2048, lowrank 256) for one prefill chunk, over 80 weight sets (one chunk's worth of HC blocks), plus the output
// hash (tiling changes must keep it). Usage: tool_q4moe_hc_prefill_bench [--rows 1024] [--reps 10]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "r4dx/model/qwen4moe/hc_prefill.h"

#define CK(x)                                                                         \
  do {                                                                                \
    const int e_ = static_cast<int>(x);                                               \
    if (e_ != 0) {                                                                    \
      std::fprintf(stderr, "%s failed: %d (line %d)\n", #x, e_, __LINE__);            \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)

namespace {
template <class T>
T* Dev(size_t n) {
  void* p = nullptr;
  CK(hipMalloc(&p, n * sizeof(T)));
  return static_cast<T*>(p);
}
void FillBf16(uint16_t* d, size_t n, uint32_t seed, float amp) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> u(-amp, amp);
  std::vector<uint16_t> h(n);
  for (auto& x : h) {
    const float f = u(g);
    uint32_t b;
    std::memcpy(&b, &f, 4);
    x = static_cast<uint16_t>(b >> 16);
  }
  CK(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice));
}
}  // namespace

int main(int argc, char** argv) {
  int64_t rows = 1024;
  int reps = 10;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
  }
  constexpr int kHc = 4, kH = 2048, kL = 256, kSets = 80;
  constexpr int64_t kWide = int64_t{kHc} * kH;
  uint16_t* h = Dev<uint16_t>(static_cast<size_t>(rows * kWide));
  uint16_t* blk = Dev<uint16_t>(static_cast<size_t>(rows * kH));
  FillBf16(h, static_cast<size_t>(rows * kWide), 1, 2.0f);
  FillBf16(blk, static_cast<size_t>(rows * kH), 2, 1.0f);
  std::vector<uint16_t*> wn(kSets), wd(kSets), wu(kSets), wi(kSets);
  for (int s = 0; s < kSets; ++s) {
    wn[s] = Dev<uint16_t>(kWide);
    wd[s] = Dev<uint16_t>(static_cast<size_t>(kL * kWide));
    wu[s] = Dev<uint16_t>(static_cast<size_t>(kWide * kL));
    wi[s] = Dev<uint16_t>(static_cast<size_t>(kHc * kWide));
    FillBf16(wn[s], kWide, 10 + s, 0.2f);
    FillBf16(wd[s], static_cast<size_t>(kL * kWide), 200 + s, 0.03f);
    FillBf16(wu[s], static_cast<size_t>(kWide * kL), 400 + s, 0.08f);
    FillBf16(wi[s], static_cast<size_t>(kHc * kWide), 600 + s, 0.03f);
  }
  float* inv = Dev<float>(static_cast<size_t>(rows * kHc));
  float* scratch = Dev<float>(static_cast<size_t>(q4x_hc_pf_scratch_floats(rows, kH)));
  uint16_t* mid = Dev<uint16_t>(static_cast<size_t>(rows * kL));
  uint16_t* inj = Dev<uint16_t>(static_cast<size_t>(rows * kHc));
  uint16_t* x = Dev<uint16_t>(static_cast<size_t>(rows * kH));
  uint16_t* hout = Dev<uint16_t>(static_cast<size_t>(rows * kWide));

  auto stats = [&](int) { CK(q4x_hc_pf_stats(h, inv, rows, 1e-6f, kH, nullptr)); };
  auto g1 = [&](int s) { CK(q4x_hc_pf_gemm1(h, inv, wn[s], wd[s], wi[s], mid, inj, scratch, rows, kH, nullptr)); };
  auto um = [&](int s) { CK(q4x_hc_pf_up_mix(mid, wu[s], h, inv, wn[s], x, rows, kH, nullptr)); };
  auto ij = [&](int) { CK(q4x_hc_pf_inject(h, blk, inj, hout, rows, kH, nullptr)); };
  auto time = [&](const char* name, auto&& fn, double bytes, double flops) {
    for (int s = 0; s < kSets; ++s) fn(s);
    CK(hipDeviceSynchronize());
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < kSets; ++s) fn(s);
      CK(hipDeviceSynchronize());
      t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kSets);
    }
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    std::printf("  %-10s %8.1f us   %6.0f GB/s  %6.1f TF/s\n", name, us, bytes / (us * 1e3), flops / (us * 1e6));
  };
  const double r = static_cast<double>(rows);
  std::printf("rows %lld, 80 weight sets, wall clock per call\n", static_cast<long long>(rows));
  time("stats", stats, r * kWide * 2, 0);
  time("gemm1", g1, r * kWide * 2 + kL * kWide * 2.0 + r * kL * 2, 2.0 * r * (kL + kHc) * kWide);
  time("up_mix", um, r * kWide * 2 + kWide * kL * 2.0 + r * kH * 2, 2.0 * r * kWide * kL);
  time("inject", ij, r * kWide * 4 + r * kH * 2, 0);
  std::vector<uint16_t> xo(static_cast<size_t>(rows * kH)), mo(static_cast<size_t>(rows * kL));
  CK(hipMemcpy(xo.data(), x, xo.size() * 2, hipMemcpyDeviceToHost));
  CK(hipMemcpy(mo.data(), mid, mo.size() * 2, hipMemcpyDeviceToHost));
  uint64_t hx = 1469598103934665603ull;
  for (uint16_t v : mo) hx = (hx ^ v) * 1099511628211ull;
  for (uint16_t v : xo) hx = (hx ^ v) * 1099511628211ull;
  std::printf("  output hash (mid, x of set 79): %016llx\n", static_cast<unsigned long long>(hx));
  return 0;
}
