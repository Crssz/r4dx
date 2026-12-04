// tool_q4moe_gemm_sweep -- times r4d_gemm_w4a16_nt_m64 over its (WV, SK, MB, NPW, NT) grid at the call pattern of a
// 1024-row prefill chunk (16 consecutive 64-row launches over one weight), for qwen4moe's (N, K) shapes. Random packed
// weights (timing only). Usage: tool_q4moe_gemm_sweep [--device D] [--rows 1024] N K [N K ...]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "linear.h"
#include "r4d.h"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/r4d.hpp"

#define CK(x)                                                                          \
  do {                                                                                 \
    hipError_t e_ = (x);                                                               \
    if (e_ != hipSuccess) {                                                            \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

int main(int argc, char** argv) {
  int dev = 0;
  int rows = 1024;
  int step = 64;
  int only_sk = 0;
  std::vector<std::pair<int, int>> shapes;
  std::vector<int> nums;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--device") && i + 1 < argc) dev = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--sk") && i + 1 < argc) only_sk = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--step") && i + 1 < argc) step = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) rows = std::atoi(argv[++i]);
    else nums.push_back(std::atoi(argv[i]));
  }
  for (size_t i = 0; i + 1 < nums.size(); i += 2) shapes.emplace_back(nums[i], nums[i + 1]);
  CK(hipSetDevice(dev));
  hipStream_t s;
  CK(hipStreamCreate(&s));
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  for (auto [N, K] : shapes) {
    const size_t wq_bytes = static_cast<size_t>(N) * K / 2, wsz_n = static_cast<size_t>(N) * (K / 64);
    std::vector<uint32_t> h(wq_bytes / 4);
    std::mt19937 rng(1);
    for (auto& v : h) v = rng();
    std::vector<uint32_t> hs(wsz_n, uint32_t(r4dx::core::FloatToF16(0.01f)) |
                                        (uint32_t(r4dx::core::FloatToF16(-1032.f)) << 16));
    void *wq, *wsz, *a, *c;
    CK(hipMalloc(&wq, wq_bytes));
    CK(hipMalloc(&wsz, wsz_n * 4));
    CK(hipMalloc(&a, size_t(rows) * K * 2));
    CK(hipMalloc(&c, size_t(rows) * N * 2));
    CK(hipMemcpy(wq, h.data(), wq_bytes, hipMemcpyHostToDevice));
    CK(hipMemcpy(wsz, hs.data(), wsz_n * 4, hipMemcpyHostToDevice));
    CK(hipMemset(a, 0x3c, size_t(rows) * K * 2));
    struct R { double us; int wv, sk, mb, npw, nt; };
    std::vector<R> res;
    for (int wv : {1, 2, 4, 8})
      for (int sk : {1, 2, 4, 8, 16})
        for (int mb : {1, 2, 3, 4})
          for (int npw : {1, 4})
            for (int nt : {0, 1}) {
              if ((only_sk && sk != only_sk) || wv * sk * 32 > 1024 || K % (sk * 64) != 0) continue;
              if (wv * npw * sk > 64) continue;
              if (N % (16 * wv * npw) != 0 && false) continue;
              auto run = [&]() {
                for (int m0 = 0; m0 < rows; m0 += step)
                  r4dx::core::r4d::GemmW4a16NtM64(static_cast<uint16_t*>(a) + size_t(m0) * K, wq, wsz,
                                                  static_cast<uint16_t*>(c) + size_t(m0) * N, step, K, N, wv, sk, mb, npw,
                                                  nt, s);
              };
              try {
                run();
                CK(hipStreamSynchronize(s));
                CK(hipEventRecord(e0, s));
                for (int r = 0; r < 10; ++r) run();
                CK(hipEventRecord(e1, s));
                CK(hipEventSynchronize(e1));
                float ms = 0;
                CK(hipEventElapsedTime(&ms, e0, e1));
                res.push_back({ms * 1000.0 / 10, wv, sk, mb, npw, nt});
              } catch (const std::exception&) {
              }
            }
    std::sort(res.begin(), res.end(), [](const R& x, const R& y) { return x.us < y.us; });
    const double fl = 2.0 * rows * N * K;
    { const auto pt = r4dx::model::PickTuning(r4dx::model::Layout::kW4a16, N, K, 64, 0); std::printf("PickTuning(64): WV%d SK%d MB%d NPW%d NT%d\n", pt.WV, pt.SK, pt.MB, pt.NPW, pt.NT);
      for (const R& r : res) if (r.wv == pt.WV && r.sk == pt.SK && r.mb == pt.MB && r.npw == pt.NPW && r.nt == pt.NT) std::printf("  picked: %.1f us %.1f TF/s\n", r.us, 2.0 * rows * N * K / r.us / 1e6); }
    std::printf("N=%d K=%d rows=%d (16x64):\n", N, K, rows);
    for (size_t i = 0; i < res.size() && i < 6; ++i)
      std::printf("  %8.1f us  %6.1f TF/s  WV%d SK%d MB%d NPW%d NT%d\n", res[i].us, fl / res[i].us / 1e6, res[i].wv,
                  res[i].sk, res[i].mb, res[i].npw, res[i].nt);
    for (const R& r : res)
      if (r.wv == 4 && r.sk == 4 && r.mb == 1 && r.npw == 1 && r.nt == 0)
        std::printf("  fallback(4,4,1,1,0): %.1f us  %.1f TF/s\n", r.us, fl / r.us / 1e6);
    CK(hipFree(wq)); CK(hipFree(wsz)); CK(hipFree(a)); CK(hipFree(c));
  }
  return 0;
}
