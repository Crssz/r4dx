// tool_q4moe_hc_decode_bench: decode-size (rows 1..8) HyperConn::Prep time with bf16 vs MXFP8 down/up weights, at the
// Qwen4-35B-A3B shape (hc 4, hidden 2048, lowrank 256). One decode token runs 80 Preps (2 per layer x 40), each reading a
// distinct 8 MiB of bf16 HC weights, so the bench rotates over `--sets` (default 80) independent weight sets: a single set
// would sit in the 64 MiB L3 and measure cache, not HBM. Prints us per Prep, us per token (x sets) and the weight bytes/s.
//
//   tool_q4moe_hc_decode_bench [--sets 80] [--iters 50] [--rows 1]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/stream.hpp"
#include "r4dx/model/qwen4moe/hc_bf16_gemm.h"
#include "r4dx/model/qwen4moe/hc_conn.h"
#include "r4dx/model/qwen4moe/hc_fused.h"
#include "r4dx/model/qwen4moe/hc_kernels.h"
#include "r4dx_convert/quant_mxfp8.hpp"

using namespace r4dx;
using namespace r4dx::model::qwen4moe;
using r4dx::model::Layout;
using r4dx::model::QuantLinear;

namespace {

std::vector<uint16_t> RandBf16(size_t n, uint32_t seed, float amp) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.0f, amp);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = core::FloatToBf16(d(g));
  return v;
}

QuantLinear Mxfp8From(const std::vector<uint16_t>& bf16, int64_t N, int64_t K) {
  std::vector<float> f(bf16.size());
  for (size_t i = 0; i < bf16.size(); ++i) f[i] = core::Bf16ToFloat(bf16[i]);
  std::vector<uint8_t> codes, scales;
  r4dx_convert::QuantizeMxfp8(f.data(), static_cast<int>(N), static_cast<int>(K), 8, codes, scales, "hc");
  const std::vector<uint8_t> wq = r4dx_convert::PackMxfp8Codes(codes, static_cast<int>(N), static_cast<int>(K), 8);
  const std::vector<uint8_t> ws = r4dx_convert::PackMxfp8Scales(scales, static_cast<int>(N), static_cast<int>(K));
  QuantLinear q;
  q.layout = Layout::kMxfp8;
  q.N = N;
  q.K = K;
  q.mx_wq = core::DeviceBuffer<uint8_t>(wq.size());
  q.mx_wq.CopyFromHost(wq);
  q.mx_ws = core::DeviceBuffer<uint8_t>(ws.size());
  q.mx_ws.CopyFromHost(ws);
  return q;
}

struct Set {
  core::DeviceBuffer<uint16_t> norm;
  QuantLinear down, up, inject, down_mx, up_mx;
  std::unique_ptr<HyperConn> hc;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    int sets = 80, iters = 50, rows = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string a = argv[i];
      if (a == "--sets") sets = std::atoi(argv[i + 1]);
      else if (a == "--iters") iters = std::atoi(argv[i + 1]);
      else if (a == "--rows") rows = std::atoi(argv[i + 1]);
      else { std::fprintf(stderr, "unknown flag %s\n", a.c_str()); return 2; }
    }
    const int hidden = 2048, lowrank = 256, hcn = 4;
    const int64_t wide = static_cast<int64_t>(hcn) * hidden;
    HyperConnConfig cfg;
    cfg.hc = hcn;
    cfg.hidden = hidden;
    cfg.lowrank = lowrank;

    core::Stream st;
    core::Arena arena(size_t{64} << 20);
    auto h = core::DeviceBuffer<uint16_t>(static_cast<size_t>(rows * wide));
    h.CopyFromHost(RandBf16(static_cast<size_t>(rows * wide), 7, 1.0f));
    core::DeviceBuffer<uint16_t> x(static_cast<size_t>(rows * hidden)), inj(static_cast<size_t>(rows * hcn));
    hipEvent_t a, b;
    R4DX_HIP_CHECK(hipEventCreate(&a));
    R4DX_HIP_CHECK(hipEventCreate(&b));

    {  // event calibration: a 640 MiB device copy (reads + writes 640 MiB each) against the wall clock
      const size_t n = size_t{640} << 20;
      core::DeviceBuffer<uint8_t> src(n), dst(n);
      R4DX_HIP_CHECK(hipMemsetAsync(src.data(), 1, n, st.get()));
      R4DX_HIP_CHECK(hipStreamSynchronize(st.get()));
      const auto t0 = std::chrono::steady_clock::now();
      R4DX_HIP_CHECK(hipEventRecord(a, st.get()));
      for (int i = 0; i < 5; ++i) R4DX_HIP_CHECK(hipMemcpyAsync(dst.data(), src.data(), n, hipMemcpyDeviceToDevice, st.get()));
      R4DX_HIP_CHECK(hipEventRecord(b, st.get()));
      R4DX_HIP_CHECK(hipEventSynchronize(b));
      const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      float ms = 0;
      R4DX_HIP_CHECK(hipEventElapsedTime(&ms, a, b));
      std::printf("calibration: 5 x 640 MiB D2D copy: event %.2f ms, wall %.2f ms (%.0f GB/s r+w by wall)\n", ms, wall_ms,
                  5.0 * 2.0 * static_cast<double>(n) / (wall_ms * 1e-3) / 1e9);
    }
    std::vector<uint16_t> x_ref;
    for (int mode = 0; mode < 2; ++mode) {
      const bool mx = mode == 1;
      std::vector<Set> v(static_cast<size_t>(sets));
      for (int s = 0; s < sets; ++s) {
        Set& S = v[static_cast<size_t>(s)];
        S.norm = core::DeviceBuffer<uint16_t>(static_cast<size_t>(wide));
        S.norm.CopyFromHost(RandBf16(static_cast<size_t>(wide), 1000 + s, 0.2f));
        const auto wd = RandBf16(static_cast<size_t>(lowrank * wide), 2000 + s, 0.03f);
        const auto wu = RandBf16(static_cast<size_t>(wide * lowrank), 3000 + s, 0.08f);
        S.down = MakeBf16Linear(wd.data(), lowrank, wide);
        S.up = MakeBf16Linear(wu.data(), wide, lowrank);
        S.inject = MakeBf16Linear(RandBf16(static_cast<size_t>(hcn * wide), 4000 + s, 0.03f).data(), hcn, wide);
        HyperConnWeights hw{S.norm.data(), &S.down, &S.up, &S.inject};
        if (mx) {  // the fused MXFP8 decode path (R4DX_Q4_HC_FP8's)
          S.down_mx = Mxfp8From(wd, lowrank, wide);
          S.up_mx = Mxfp8From(wu, wide, lowrank);
          hw.down_mx = &S.down_mx;
          hw.up_mx = &S.up_mx;
        }
        S.hc = std::make_unique<HyperConn>(cfg, hw);
      }
      auto pass = [&] {
        for (int s = 0; s < sets; ++s) {
          arena.Reset();
          v[static_cast<size_t>(s)].hc->Prep(st.get(), arena, h.data(), rows, x.data(), inj.data());
        }
      };
      pass();
      pass();
      R4DX_HIP_CHECK(hipStreamSynchronize(st.get()));
      if (!mx) {
        x_ref = x.CopyToHost();
        const auto i_ref = inj.CopyToHost();
        uint64_t hsh = 1469598103934665603ull;
        for (const uint16_t u : x_ref) hsh = (hsh ^ u) * 1099511628211ull;
        for (const uint16_t u : i_ref) hsh = (hsh ^ u) * 1099511628211ull;
        std::printf("bf16 rows %d: output fnv1a %016llx\n", rows, static_cast<unsigned long long>(hsh));
      }
      const auto t0 = std::chrono::steady_clock::now();
      R4DX_HIP_CHECK(hipEventRecord(a, st.get()));
      for (int i = 0; i < iters; ++i) pass();
      R4DX_HIP_CHECK(hipEventRecord(b, st.get()));
      R4DX_HIP_CHECK(hipEventSynchronize(b));
      R4DX_HIP_CHECK(hipDeviceSynchronize());
      const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      float ms = 0;
      R4DX_HIP_CHECK(hipEventElapsedTime(&ms, a, b));
      std::printf("       (event %.2f ms, wall %.2f ms for %d passes)\n", ms, wall_ms, iters);
      {  // the same pass as one HIP graph: no host launch cost, so the wall clock is the GPU time
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        R4DX_HIP_CHECK(hipStreamBeginCapture(st.get(), hipStreamCaptureModeThreadLocal));
        pass();
        R4DX_HIP_CHECK(hipStreamEndCapture(st.get(), &g));
        R4DX_HIP_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 3; ++i) R4DX_HIP_CHECK(hipGraphLaunch(ge, st.get()));
        R4DX_HIP_CHECK(hipStreamSynchronize(st.get()));
        const auto g0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) R4DX_HIP_CHECK(hipGraphLaunch(ge, st.get()));
        R4DX_HIP_CHECK(hipStreamSynchronize(st.get()));
        const double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
        const double us = 1000.0 * gms / (static_cast<double>(iters) * sets);
        const double wb = mx ? (2.0 * lowrank * wide * (1.0 + 1.0 / 32.0) + 2.0 * hcn * wide)
                             : (2.0 * 2.0 * lowrank * wide + 2.0 * hcn * wide);
        std::printf("       graph: %.2f us/Prep, %.1f us per %d Preps, %.0f GB/s\n", us, us * sets, sets,
                    wb / (us * 1e-6) / 1e9);
        R4DX_HIP_CHECK(hipGraphExecDestroy(ge));
        R4DX_HIP_CHECK(hipGraphDestroy(g));
      }
      const double us_prep = 1000.0 * ms / (static_cast<double>(iters) * sets);
      const double wbytes = mx ? (2.0 * lowrank * wide * (1.0 + 1.0 / 32.0) + 2.0 * hcn * wide)
                               : (2.0 * 2.0 * lowrank * wide + 2.0 * hcn * wide);
      std::printf("%-6s rows %d: %8.2f us/Prep, %8.1f us per %d Preps, weights %.2f MiB/Prep at %.0f GB/s\n",
                  mx ? "mxfp8" : "bf16", rows, us_prep, us_prep * sets, sets, wbytes / (1 << 20),
                  wbytes / (us_prep * 1e-6) / 1e9);
      if (!mx) {  // the two fused bf16 kernels on their own (graph-timed), over the same 80 sets
        core::DeviceBuffer<uint16_t> nbuf(static_cast<size_t>(rows * wide)), mid(static_cast<size_t>(rows * lowrank));
        R4DX_HIP_CHECK(hipMemcpy(nbuf.data(), h.data(), static_cast<size_t>(rows * wide) * 2, hipMemcpyDeviceToDevice));
        auto graph_us = [&](auto fn) {
          hipGraph_t g = nullptr;
          hipGraphExec_t ge = nullptr;
          R4DX_HIP_CHECK(hipStreamBeginCapture(st.get(), hipStreamCaptureModeThreadLocal));
          for (int s = 0; s < sets; ++s) fn(v[static_cast<size_t>(s)]);
          R4DX_HIP_CHECK(hipStreamEndCapture(st.get(), &g));
          R4DX_HIP_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
          for (int i = 0; i < 3; ++i) R4DX_HIP_CHECK(hipGraphLaunch(ge, st.get()));
          R4DX_HIP_CHECK(hipStreamSynchronize(st.get()));
          const auto g0 = std::chrono::steady_clock::now();
          for (int i = 0; i < iters; ++i) R4DX_HIP_CHECK(hipGraphLaunch(ge, st.get()));
          R4DX_HIP_CHECK(hipStreamSynchronize(st.get()));
          const double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
          R4DX_HIP_CHECK(hipGraphExecDestroy(ge));
          R4DX_HIP_CHECK(hipGraphDestroy(g));
          return 1000.0 * gms / (static_cast<double>(iters) * sets);
        };
        const double g1 = graph_us([&](Set& S) {
          q4x_hc_prep_gemm1_rows_bf16(nbuf.data(), S.down.bf16_w.data(), S.inject.bf16_w.data(), mid.data(), inj.data(), hcn,
                                      hidden, lowrank, rows, 0.25f, st.get());
        });
        const double g2 = graph_us([&](Set& S) {
          q4x_hc_prep_up_mix_rows_bf16(mid.data(), S.up.bf16_w.data(), nbuf.data(), x.data(), hcn, hidden, lowrank, rows,
                                       st.get());
        });
        const double gn = graph_us([&](Set& S) {
          q4x_grouped_rmsnorm_bf16(h.data(), S.norm.data(), nbuf.data(), rows, hcn, hidden, 1e-6f, st.get());
        });
        const double ge = graph_us([&](Set&) { q4x_hc_silu_scaled_bf16(mid.data(), mid.data(), 1, 1.0f, st.get()); });
        std::printf("       graph node floor: 1-element kernel %.2f us\n", ge);
        std::printf("       kernels: norm %.2f us, down+inject %.2f us (%.0f GB/s), up+mix %.2f us (%.0f GB/s)\n", gn, g1,
                    (2.0 * lowrank * wide + 2.0 * hcn * wide) / (g1 * 1e-6) / 1e9, g2,
                    (2.0 * lowrank * wide) / (g2 * 1e-6) / 1e9);
      }
      if (mx) {
        // Both modes draw every set's weights from the same seeds, so the last set's x is the bf16 run's x with
        // MXFP8-quantized down / up: its relative error is the quantization noise of one HC block.
        const auto x_mx = x.CopyToHost();
        double num = 0, den = 0;
        for (size_t i = 0; i < x_mx.size(); ++i) {
          const double r = core::Bf16ToFloat(x_ref[i]), g = core::Bf16ToFloat(x_mx[i]);
          num += (g - r) * (g - r);
          den += r * r;
        }
        std::printf("       x rel-rms vs bf16 (last set): %.3g\n", std::sqrt(num / (den + 1e-30)));
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::printf("EXCEPTION: %s\n", e.what());
    return 1;
  }
}
