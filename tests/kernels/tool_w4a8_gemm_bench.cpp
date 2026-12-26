// tests/kernels/tool_w4a8_gemm_bench.cpp -- L2-busting pooled-weight benchmark comparing
// W4A8 (r4d_w4a8_quant_act_bf16 + r4d_gemm_w4a8_nt_m64_g) vs W4A16 (r4dx_model_cast_bf16_to_f16
// + r4d_gemm_w4a16_nt_m64_g) on Muse Glimmer 1.5-30B shapes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "kernels/model_kernels.h"
#include "r4d.h"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"

using namespace r4dx::core;

namespace {

struct Shape {
  const char* name;
  int N;
  int K;
};

struct Geo {
  int WV, SK, MB, NPW, NT;
};

bool LegalGeo(const Geo& g, int K, int G, bool allow_npw2) {
  const int kdiv = std::max(G, 64);
  const int smem = g.WV * g.NPW * g.SK * 256 * 4;
  const bool npw_ok = (g.NPW == 1 || g.NPW == 4 || (allow_npw2 && g.NPW == 2));
  return g.WV >= 1 && g.SK >= 1 && K % (g.SK * kdiv) == 0 && g.WV * g.SK * 32 <= 1024 &&
         g.MB >= 1 && g.MB <= 4 && npw_ok && smem <= 64 * 1024;
}

std::string GeoStr(const Geo& g) {
  return "WV" + std::to_string(g.WV) + " SK" + std::to_string(g.SK) + " MB" +
         std::to_string(g.MB) + " NPW" + std::to_string(g.NPW) + " NT" + std::to_string(g.NT);
}

struct BenchResult {
  double ms = std::numeric_limits<double>::infinity();
  Geo geo{};
};

std::vector<Geo> CandidateGeos(int M, int K, int G, bool allow_npw2) {
  std::vector<Geo> out;
  const int mtiles = (M + 15) / 16;
  std::vector<int> mbs;
  for (int mb : {1, 2, 3, 4}) {
    if (mb <= mtiles) mbs.push_back(mb);
  }
  if (mbs.empty()) mbs.push_back(1);

  for (int NPW : {1, 2, 4}) {
    if (NPW == 2 && !allow_npw2) continue;
    for (int MB : mbs) {
      for (int SK : {1, 2, 4, 8}) {
        for (int WV : {1, 2, 4, 8}) {
          for (int NT : {0, 1}) {
            Geo g{WV, SK, MB, NPW, NT};
            if (!LegalGeo(g, K, G, allow_npw2)) continue;
            // Prune extreme small/large combinations to keep sweep fast.
            if (WV * SK > 16) continue;
            out.push_back(g);
          }
        }
      }
    }
  }
  return out;
}

template <typename LaunchFn>
double TimeMs(hipStream_t stream, hipEvent_t ev0, hipEvent_t ev1, int warmup, int iters,
              LaunchFn&& fn) {
  for (int i = 0; i < warmup; ++i) fn(i);
  R4DX_HIP_CHECK(hipStreamSynchronize(stream));
  R4DX_HIP_CHECK(hipEventRecord(ev0, stream));
  for (int i = 0; i < iters; ++i) fn(i);
  R4DX_HIP_CHECK(hipEventRecord(ev1, stream));
  R4DX_HIP_CHECK(hipEventSynchronize(ev1));
  float ms = 0.0f;
  R4DX_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
  return static_cast<double>(ms) / static_cast<double>(iters);
}

}  // namespace

int main(int argc, char** argv) {
  int G = 64;
  std::string shape_set = "glimmer";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--group") == 0 && i + 1 < argc) {
      G = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--shapes") == 0 && i + 1 < argc) {
      shape_set = argv[++i];
    }
  }
  if ((G != 32 && G != 64 && G != 128) || (shape_set != "glimmer" && shape_set != "glimmer_tp2")) {
    std::fprintf(stderr, "Usage: %s [--group 32|64|128] [--shapes glimmer|glimmer_tp2]\n", argv[0]);
    return 1;
  }

  hipStream_t stream = nullptr;
  hipEvent_t ev0 = nullptr, ev1 = nullptr;
  R4DX_HIP_CHECK(hipStreamCreate(&stream));
  R4DX_HIP_CHECK(hipEventCreate(&ev0));
  R4DX_HIP_CHECK(hipEventCreate(&ev1));

  const std::vector<Shape> shapes =
      (shape_set == "glimmer_tp2")
          ? std::vector<Shape>{
                {"glimmer_tp2.q", 2048, 6656},
                {"glimmer_tp2.k/v", 128, 6656},
                {"glimmer_tp2.o", 6656, 2048},
                {"glimmer_tp2.gate_up", 19968, 6656},
                {"glimmer_tp2.down", 6656, 9984},
            }
          : std::vector<Shape>{
                {"glimmer.q", 4096, 6656},
                {"glimmer.k/v", 256, 6656},
                {"glimmer.qkv", 4608, 6656},
                {"glimmer.o", 6656, 4096},
                {"glimmer.gate_up", 39936, 6656},
                {"glimmer.down", 6656, 19968},
            };
  const std::vector<int> ms = (shape_set == "glimmer_tp2")
                                  ? std::vector<int>{1, 8, 16, 32, 64, 128, 256}
                                  : std::vector<int>{1, 8, 16, 32, 64, 256};

  constexpr size_t kMinPoolBytes = 96ull * 1024 * 1024;  // >64 MiB L2 to bust cache

  std::printf("W4A8 vs W4A16 benchmark on %s shapes (G=%d, pooled >= %zu MiB)\n", shape_set.c_str(), G,
              kMinPoolBytes / (1024 * 1024));
  std::printf("%-16s %4s | %8s %7s %7s %-20s | %8s %8s %7s %-20s | %6s %6s\n", "shape", "M",
              "w16_tot", "GB/s", "TF/s", "w16_geo", "w8_kern", "w8_tot", "TF/s", "w8_geo", "k_spd",
              "t_spd");
  std::printf("%s\n", std::string(134, '-').c_str());

  for (const auto& s : shapes) {
    const size_t wq_elems = static_cast<size_t>(s.N) * (s.K / 8);
    const size_t wsz_elems = static_cast<size_t>(s.N) * (s.K / G);
    const size_t w_bytes = (wq_elems + wsz_elems) * sizeof(uint32_t);
    const int pool_n = std::max(2, static_cast<int>((kMinPoolBytes + w_bytes - 1) / w_bytes));

    std::vector<DeviceBuffer<uint32_t>> wq_pool;
    std::vector<DeviceBuffer<uint32_t>> wsz_pool;
    for (int p = 0; p < pool_n; ++p) {
      wq_pool.emplace_back(wq_elems);
      wsz_pool.emplace_back(wsz_elems);
      R4DX_HIP_CHECK(hipMemset(wq_pool.back().data(), 0x5A + p, wq_elems * sizeof(uint32_t)));
      R4DX_HIP_CHECK(hipMemset(wsz_pool.back().data(), 0x3C, wsz_elems * sizeof(uint32_t)));
    }

    const int max_m = ms.back();
    const int max_mpad = ((max_m + 15) / 16) * 16;
    DeviceBuffer<uint16_t> d_x_bf16(static_cast<size_t>(max_m) * s.K);
    DeviceBuffer<uint16_t> d_a_f16(static_cast<size_t>(max_m) * s.K);
    DeviceBuffer<int8_t> d_a8(static_cast<size_t>(max_mpad) * s.K);
    DeviceBuffer<float> d_sa(static_cast<size_t>(s.K / G) * max_mpad * 2);
    DeviceBuffer<uint16_t> d_c(static_cast<size_t>(max_m) * s.N);
    R4DX_HIP_CHECK(hipMemset(d_x_bf16.data(), 0x3F, static_cast<size_t>(max_m) * s.K * 2));
    R4DX_HIP_CHECK(hipMemset(d_a_f16.data(), 0x3C, static_cast<size_t>(max_m) * s.K * 2));
    R4DX_HIP_CHECK(hipMemset(d_a8.data(), 1, static_cast<size_t>(max_mpad) * s.K));
    R4DX_HIP_CHECK(hipMemset(d_sa.data(), 0, static_cast<size_t>(s.K / G) * max_mpad * 8));

    for (int M : ms) {
      const int iters = (w_bytes > 50ull * 1024 * 1024) ? 16 : 32;
      const int warmup = 4;
      const auto geos16 = CandidateGeos(M, s.K, G, /*allow_npw2=*/false);
      const auto geos8 = CandidateGeos(M, s.K, G, /*allow_npw2=*/true);

      BenchResult best16;
      if (r4d_gemm_w4a16_nt_m64_has_group(G) != 0) {
        for (const auto& g : geos16) {
          const double ms_t = TimeMs(stream, ev0, ev1, warmup, iters, [&](int i) {
            const int p = i % pool_n;
            r4dx_model_cast_bf16_to_f16(reinterpret_cast<int64_t>(d_x_bf16.data()),
                                        reinterpret_cast<int64_t>(d_a_f16.data()),
                                        static_cast<int64_t>(M) * s.K,
                                        reinterpret_cast<int64_t>(stream));
            r4d::GemmW4a16NtM64G(G, d_a_f16.data(), wq_pool[p].data(), wsz_pool[p].data(),
                                 d_c.data(), M, s.K, s.N, g.WV, g.SK, g.MB, g.NPW, g.NT, stream);
          });
          if (ms_t < best16.ms) {
            best16.ms = ms_t;
            best16.geo = g;
          }
        }
      }

      BenchResult best8k;
      std::string best8_label;
      bool best8_is_m256 = false;
      int best8_rg = 1, best8_skw = 1;
      for (const auto& g : geos8) {
        const double ms_t = TimeMs(stream, ev0, ev1, warmup, iters, [&](int i) {
          const int p = i % pool_n;
          r4d::GemmW4a8NtM64G(G, d_a8.data(), d_sa.data(), wq_pool[p].data(), wsz_pool[p].data(),
                              d_c.data(), M, s.K, s.N, g.WV, g.SK, g.MB, g.NPW, g.NT, stream);
        });
        if (ms_t < best8k.ms) {
          best8k.ms = ms_t;
          best8k.geo = g;
          best8_label = GeoStr(g);
          best8_is_m256 = false;
        }
      }
      if (M >= 64 && s.N % 32 == 0) {
        const int kdiv = std::max(G, 64);
        for (int RG : {1, 2, 4}) {
          for (int SKW : {1, 2, 4}) {
            if (s.K % (SKW * kdiv) != 0) continue;
            const double ms_t = TimeMs(stream, ev0, ev1, warmup, iters, [&](int i) {
              const int p = i % pool_n;
              r4d::GemmW4a8NtM256G(G, d_a8.data(), d_sa.data(), wq_pool[p].data(),
                                   wsz_pool[p].data(), d_c.data(), M, s.K, s.N, RG, SKW, stream);
            });
            if (ms_t < best8k.ms) {
              best8k.ms = ms_t;
              best8_is_m256 = true;
              best8_rg = RG;
              best8_skw = SKW;
              best8_label = "m256 RG" + std::to_string(RG) + " SKW" + std::to_string(SKW);
            }
          }
        }
      }

      const Geo g8 = best8k.geo;
      const double w8_tot = TimeMs(stream, ev0, ev1, warmup, iters, [&](int i) {
        const int p = i % pool_n;
        r4d::W4a8QuantActBf16(G, d_x_bf16.data(), d_a8.data(), d_sa.data(), M, s.K, stream);
        if (best8_is_m256) {
          r4d::GemmW4a8NtM256G(G, d_a8.data(), d_sa.data(), wq_pool[p].data(), wsz_pool[p].data(),
                               d_c.data(), M, s.K, s.N, best8_rg, best8_skw, stream);
        } else {
          r4d::GemmW4a8NtM64G(G, d_a8.data(), d_sa.data(), wq_pool[p].data(), wsz_pool[p].data(),
                              d_c.data(), M, s.K, s.N, g8.WV, g8.SK, g8.MB, g8.NPW, g8.NT, stream);
        }
      });

      const double flops = 2.0 * static_cast<double>(M) * s.N * s.K;
      const double w16_gbs = (static_cast<double>(w_bytes) / 1e9) / (best16.ms / 1e3);
      const double w16_tfs = (flops / 1e12) / (best16.ms / 1e3);
      const double w8k_tfs = (flops / 1e12) / (best8k.ms / 1e3);
      std::printf("%-16s %4d | %8.4f %7.1f %7.1f %-20s | %8.4f %8.4f %7.1f %-20s | %5.2fx %5.2fx\n",
                  s.name, M, best16.ms, w16_gbs, w16_tfs, GeoStr(best16.geo).c_str(), best8k.ms,
                  w8_tot, w8k_tfs, best8_label.c_str(), best16.ms / best8k.ms, best16.ms / w8_tot);
      std::fflush(stdout);
    }
    std::printf("%s\n", std::string(134, '-').c_str());
  }

  R4DX_HIP_CHECK(hipEventDestroy(ev0));
  R4DX_HIP_CHECK(hipEventDestroy(ev1));
  R4DX_HIP_CHECK(hipStreamDestroy(stream));
  return 0;
}
