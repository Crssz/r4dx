// tests/kernels/tool_mxfp8_moe_prefill_bench.cpp -- r4dx_gemm_mxfp8_moe_prefill_mb at qwen4_moe's TP2 rank shapes
// (docs/qwen4moe-fp8.md): gate_up [2 * 256, 2048] and down [2048, 256] over 256 experts, top-8 routing skewed like a
// real router (Zipf weights), at a 1024-row prefill chunk (8192 pairs) and a 64-row segment (512 pairs).
//
// Sweeps the geometry knobs that do not change a row's bits (WV, MB, NPW, NT: mxfp8_gemm.h "a row's result depends on
// SK only") at the production SK, plus other SKs for reference, and prints each config's output hash: every pinned-SK
// row must hash like the production config. Timing is the wall clock over a synchronized loop (large kernels).
//
// Usage: $env:HIP_VISIBLE_DEVICES='1'; build\win-hip\tests\kernels\tool_mxfp8_moe_prefill_bench.exe [--rows 1024] [--reps 20]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/mxfp8_gemm.h"

using namespace r4dx::core;

namespace {

int64_t P(const void* p) { return reinterpret_cast<int64_t>(p); }

uint64_t Fnv(const std::vector<uint16_t>& v) {
  uint64_t h = 1469598103934665603ull;
  for (uint16_t x : v) {
    h ^= x & 0xff;
    h *= 1099511628211ull;
    h ^= x >> 8;
    h *= 1099511628211ull;
  }
  return h;
}

// --decode T: the decode / verify expert GEMVs (r4dx_gemm_mxfp8_moe_decode) for T tokens x top-8 pairs, each launch of
// 64 captured in one HIP graph on its own random expert set (the 384 MiB of experts cannot sit in L3), timed by replay.
int RunDecode(int T, int reps) {
  constexpr int E = 256, kTop = 8, H = 2048, I = 256, kSets = 64;
  const int pairs = T * kTop;
  struct Shape {
    const char* name;
    int N, K, group;
  };
  const Shape shapes[] = {{"gate_up", 2 * I, H, kTop}, {"down", H, I, 1}};
  std::mt19937 g(99);
  std::vector<DeviceBuffer<int32_t>> ids;
  for (int s = 0; s < kSets; ++s) {
    std::vector<int32_t> v;
    for (int t = 0; t < T; ++t) {
      std::set<int> pick;
      while (static_cast<int>(pick.size()) < kTop) pick.insert(static_cast<int>(g() % E));
      for (int e : pick) v.push_back(e);
    }
    ids.emplace_back(v.size());
    ids.back().CopyFromHost(v);
  }
  hipStream_t st;
  R4DX_HIP_CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
  for (const Shape& s : shapes) {
    const int N = s.N, K = s.K;
    std::vector<DeviceBuffer<uint8_t>> wq, ws;
    std::vector<uint64_t> qp(E), sp(E);
    std::mt19937 gw(7);
    for (int e = 0; e < E; ++e) {
      std::vector<uint8_t> q(static_cast<size_t>(N) * K), sc(static_cast<size_t>(N) * (K / 32));
      for (auto& b : q) {
        uint8_t v = static_cast<uint8_t>(gw() & 0xff);
        if ((v & 0x7f) == 0x7f) v ^= 1;
        b = v;
      }
      for (auto& b : sc) b = static_cast<uint8_t>(118 + (gw() % 6));
      wq.emplace_back(q.size());
      wq.back().CopyFromHost(q.data(), q.size());
      ws.emplace_back(sc.size());
      ws.back().CopyFromHost(sc.data(), sc.size());
      qp[e] = static_cast<uint64_t>(P(wq.back().data()));
      sp[e] = static_cast<uint64_t>(P(ws.back().data()));
    }
    DeviceBuffer<uint64_t> dq(E), ds(E);
    dq.CopyFromHost(qp);
    ds.CopyFromHost(sp);
    const int arows = pairs / s.group;
    std::vector<uint16_t> ah(static_cast<size_t>(arows) * K);
    for (auto& x : ah) x = static_cast<uint16_t>(0x3c00 + (gw() % 0x400) - 0x200) ^ ((gw() & 1) << 15);
    DeviceBuffer<uint16_t> a(ah.size()), c(static_cast<size_t>(pairs) * N);
    a.CopyFromHost(ah.data(), ah.size());
    const double bytes = static_cast<double>(pairs) * N * K * (1.0 + 1.0 / 32);
    struct Res {
      double us;
      int WV, SK, NPW, NT;
      uint64_t h;
    };
    std::vector<Res> res;
    for (int SK : {1, 2, 4, 8, 16})
      for (int WV : {1, 2, 4, 8})
        for (int NPW : {1, 4})
          for (int NT : {0, 1}) {
            if (K % (SK * 32) != 0 || WV * SK * 32 > 1024 || WV * NPW * SK > 64) continue;
            auto launch = [&](int set, hipStream_t sx) {
              r4dx_gemm_mxfp8_moe_decode(P(a.data()), P(dq.data()), P(ds.data()), P(ids[set].data()), P(c.data()), pairs,
                                         s.group, E, K, N, WV, SK, NPW, NT, reinterpret_cast<int64_t>(sx));
            };
            try {
              launch(0, st);
            } catch (const std::exception&) {
              (void)hipGetLastError();
              continue;
            }
            R4DX_HIP_CHECK(hipStreamSynchronize(st));
            const uint64_t h = Fnv(c.CopyToHost());
            hipGraph_t gr;
            hipGraphExec_t ge;
            R4DX_HIP_CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
            for (int i = 0; i < kSets; ++i) launch(i, st);
            R4DX_HIP_CHECK(hipStreamEndCapture(st, &gr));
            R4DX_HIP_CHECK(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
            R4DX_HIP_CHECK(hipGraphLaunch(ge, st));
            R4DX_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<double> tm;
            for (int r = 0; r < 5; ++r) {
              const auto t0 = std::chrono::steady_clock::now();
              for (int i = 0; i < reps; ++i) R4DX_HIP_CHECK(hipGraphLaunch(ge, st));
              R4DX_HIP_CHECK(hipStreamSynchronize(st));
              tm.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                           (reps * kSets));
            }
            R4DX_HIP_CHECK(hipGraphExecDestroy(ge));
            R4DX_HIP_CHECK(hipGraphDestroy(gr));
            std::sort(tm.begin(), tm.end());
            res.push_back({tm[2], WV, SK, NPW, NT, h});
          }
    // production: Mxfp8FallbackTuning at M = 1 (WV by N, SK largest legal, NPW 1, NT 1)
    const int pwv = (N / 16 < 512) ? 1 : 4;
    int psk = 1;
    for (int sk : {8, 4, 2, 1})
      if (K % (sk * 32) == 0 && pwv * sk * 32 <= 1024 && pwv * sk <= 64) {
        psk = sk;
        break;
      }
    const Res* prod = nullptr;
    for (const Res& r : res)
      if (r.WV == pwv && r.SK == psk && r.NPW == 1 && r.NT == 1) prod = &r;
    if (prod == nullptr) continue;
    const Res pr = *prod;
    std::sort(res.begin(), res.end(), [](const Res& x, const Res& y) { return x.us < y.us; });
    std::printf("\ndecode T=%d %s [N %d, K %d] %d pairs: production WV%d SK%d NPW1 NT1 %.2f us (%.0f GB/s)\n", T, s.name, N,
                K, pairs, pwv, psk, pr.us, bytes / (pr.us * 1e3));
    int shown = 0;
    for (const Res& r : res) {
      if (shown++ >= 10) break;
      std::printf("  WV%d SK%-2d NPW%d NT%d  %7.2f us  x%.2f  %4.0f GB/s  %s\n", r.WV, r.SK, r.NPW, r.NT, r.us, pr.us / r.us,
                  bytes / (r.us * 1e3), r.h == pr.h ? "bit-identical" : "differs");
    }
    for (const Res& r : res)
      if (r.h == pr.h) {
        std::printf("  best bit-identical: WV%d SK%d NPW%d NT%d %.2f us (x%.2f)\n", r.WV, r.SK, r.NPW, r.NT, r.us,
                    pr.us / r.us);
        break;
      }
  }
  R4DX_HIP_CHECK(hipStreamDestroy(st));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int rows = 1024, reps = 20;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--decode" && i + 1 < argc) return RunDecode(std::atoi(argv[++i]), reps);
    if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  constexpr int E = 256, kTop = 8, H = 2048, I = 256;
  const int pairs = rows * kTop;

  // Zipf-skewed top-8 routing (distinct experts per token), then the expert-sorted offsets.
  std::mt19937 g(1234);
  std::vector<double> w(E);
  for (int e = 0; e < E; ++e) w[e] = 1.0 / std::pow(1.0 + e, 0.6);
  std::shuffle(w.begin(), w.end(), g);
  std::vector<int> counts(E, 0);
  for (int t = 0; t < rows; ++t) {
    std::set<int> pick;
    std::discrete_distribution<int> d(w.begin(), w.end());
    while (static_cast<int>(pick.size()) < kTop) pick.insert(d(g));
    for (int e : pick) ++counts[e];
  }
  std::vector<int32_t> off(E + 1, 0);
  for (int e = 0; e < E; ++e) off[e + 1] = off[e] + counts[e];
  const int used = static_cast<int>(std::count_if(counts.begin(), counts.end(), [](int c) { return c > 0; }));
  const int mx = *std::max_element(counts.begin(), counts.end());
  std::printf("rows %d, pairs %d, experts used %d / %d, rows per expert: mean %.1f, max %d\n", rows, pairs, used, E,
              static_cast<double>(pairs) / E, mx);

  struct Shape {
    const char* name;
    int N, K;
  };
  const Shape shapes[] = {{"gate_up", 2 * I, H}, {"down", H, I}};
  try {
    for (const Shape& s : shapes) {
      const int N = s.N, K = s.K;
      // per-expert weights: random-ish fp8 codes (avoid 0x7F/0xFF) and scales near 127
      std::vector<DeviceBuffer<uint8_t>> wq, ws;
      std::vector<uint64_t> qp(E), sp(E);
      std::mt19937 gw(77);
      for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> q(static_cast<size_t>(N) * K), sc(static_cast<size_t>(N) * (K / 32));
        for (auto& b : q) {
          uint8_t v = static_cast<uint8_t>(gw() & 0xff);
          if ((v & 0x7f) == 0x7f) v ^= 1;
          b = v;
        }
        for (auto& b : sc) b = static_cast<uint8_t>(118 + (gw() % 6));
        wq.emplace_back(q.size());
        wq.back().CopyFromHost(q.data(), q.size());
        ws.emplace_back(sc.size());
        ws.back().CopyFromHost(sc.data(), sc.size());
        qp[e] = static_cast<uint64_t>(P(wq.back().data()));
        sp[e] = static_cast<uint64_t>(P(ws.back().data()));
      }
      DeviceBuffer<uint64_t> dq(E), ds(E);
      dq.CopyFromHost(qp);
      ds.CopyFromHost(sp);
      DeviceBuffer<int32_t> doff(E + 1);
      doff.CopyFromHost(off);
      std::vector<uint16_t> ah(static_cast<size_t>(pairs) * K);
      std::mt19937 ga(5);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& x : ah) {
        float f = nd(ga);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = static_cast<uint16_t>(u >> 16);
      }
      DeviceBuffer<uint16_t> a(ah.size()), c(static_cast<size_t>(pairs) * N);
      a.CopyFromHost(ah.data(), ah.size());

      // production: PickTuning(kMxfp8, N, K, 64) fallback (WV by N, SK largest legal) + mb by the mean rows per expert
      const int avg = pairs / E;
      const int prod_mb = avg >= 48 ? 4 : (avg >= 24 ? 2 : 1);
      int prod_sk = 1;
      for (int sk : {8, 4, 2, 1}) {
        const int wv = (N / 16 < 512) ? 1 : 4;
        if (K % (sk * 32) == 0 && wv * sk * 32 <= 1024 && wv * 4 * sk <= 64) {
          prod_sk = sk;
          break;
        }
      }
      const int prod_wv = (N / 16 < 512) ? 1 : 4;
      double bytes = 0;
      for (int e = 0; e < E; ++e)
        if (counts[e] > 0) bytes += static_cast<double>(N) * K * (1.0 + 1.0 / 32);
      bytes += static_cast<double>(pairs) * (K + N) * 2.0;
      const double flops = 2.0 * pairs * static_cast<double>(N) * K;

      uint64_t prod_hash = 0;
      double prod_us = 0;
      struct Res {
        double us;
        int WV, SK, MB, NPW, NT;
        uint64_t h;
      };
      std::vector<Res> res;
      auto run = [&](int WV, int SK, int MB, int NPW, int NT) -> Res {
        auto launch = [&] {
          r4dx_gemm_mxfp8_moe_prefill_mb(P(a.data()), P(dq.data()), P(ds.data()), P(doff.data()), P(c.data()), pairs,
                                         E, K, N, WV, SK, MB, NPW, NT, 0);
        };
        try {
          launch();
        } catch (const std::exception&) {
          (void)hipGetLastError();
          return {-1, WV, SK, MB, NPW, NT, 0};
        }
        R4DX_HIP_CHECK(hipDeviceSynchronize());
        const uint64_t h = Fnv(c.CopyToHost());
        std::vector<double> t;
        for (int r = 0; r < 5; ++r) {
          R4DX_HIP_CHECK(hipDeviceSynchronize());
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < reps; ++i) launch();
          R4DX_HIP_CHECK(hipDeviceSynchronize());
          t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
        }
        std::sort(t.begin(), t.end());
        return {t[2], WV, SK, MB, NPW, NT, h};
      };
      const Res prod = run(prod_wv, prod_sk, prod_mb, 4, 0);
      prod_hash = prod.h;
      prod_us = prod.us;
      std::printf("\n%s [N %d, K %d]: production WV%d SK%d MB%d NPW4 NT0 = %.1f us (%.0f GB/s, %.1f TF/s) hash %016llx\n",
                  s.name, N, K, prod_wv, prod_sk, prod_mb, prod_us, bytes / (prod_us * 1e3), flops / (prod_us * 1e6),
                  static_cast<unsigned long long>(prod_hash));
      for (int SK : {1, 2, 4, 8, 16})
        for (int WV : {1, 2, 4, 8})
          for (int MB = 1; MB <= 4; ++MB)
            for (int NPW : {1, 4})
              for (int NT : {0, 1}) {
                if (K % (SK * 32) != 0 || WV * SK * 32 > 1024 || WV * NPW * SK > 64) continue;
                if (N % (WV * NPW * 16) != 0 && NPW == 4) continue;
                Res r = run(WV, SK, MB, NPW, NT);
                if (r.us > 0) res.push_back(r);
              }
      std::sort(res.begin(), res.end(), [](const Res& x, const Res& y) { return x.us < y.us; });
      int same_bad = 0;
      for (const Res& r : res)
        if (r.SK == prod_sk && r.h != prod_hash) ++same_bad;
      std::printf("  pinned-SK%d configs hashing differently from production: %d (must be 0)\n", prod_sk, same_bad);
      int shown = 0;
      for (const Res& r : res) {
        if (shown++ >= 12) break;
        std::printf("  WV%d SK%-2d MB%d NPW%d NT%d  %8.1f us  x%.2f  %5.0f GB/s  %s\n", r.WV, r.SK, r.MB, r.NPW, r.NT,
                    r.us, prod_us / r.us, bytes / (r.us * 1e3), r.h == prod_hash ? "bit-identical" : "differs");
      }
      double best_pinned = 1e30;
      const Res* bp = nullptr;
      for (const Res& r : res)
        if (r.SK == prod_sk && r.us < best_pinned) best_pinned = r.us, bp = &r;
      if (bp != nullptr)
        std::printf("  best bit-identical: WV%d SK%d MB%d NPW%d NT%d %.1f us (x%.2f)\n", bp->WV, bp->SK, bp->MB, bp->NPW,
                    bp->NT, bp->us, prod_us / bp->us);
    }
  } catch (const std::exception& e) {
    std::printf("EXCEPTION: %s\n", e.what());
    return 1;
  }
  return 0;
}
