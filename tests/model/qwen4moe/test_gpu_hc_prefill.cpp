// qwen4_moe prefill HyperConn (hc_prefill.h): HyperConn::Prep / Inject at large row counts (the fused stats + GEMM1 + up-mix path)
// against the legacy chain (R4DX_Q4_HC_LEGACY=1) on random data at both real shapes (hidden 2560 / lowrank 320 and 2048 / 256).
// Both Prep and Inject must be BITWISE identical: the kernels reproduce the legacy GEMMs' split-K chains and every rounding point.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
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
#include "r4dx/model/qwen4moe/hc_prefill.h"

using namespace r4dx;
using namespace r4dx::model::qwen4moe;
using r4dx::model::QuantLinear;

namespace {

bool g_ok = true;

std::vector<uint16_t> RandBf16(size_t n, uint32_t seed, float amp) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> d(-amp, amp);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = core::FloatToBf16(d(g));
  return v;
}

core::DeviceBuffer<uint16_t> Up(const std::vector<uint16_t>& v) {
  core::DeviceBuffer<uint16_t> b(v.size());
  b.CopyFromHost(v.data(), v.size());
  return b;
}

void SetLegacy(bool on) {
#ifdef _WIN32
  _putenv_s("R4DX_Q4_HC_LEGACY", on ? "1" : "0");
#else
  setenv("R4DX_Q4_HC_LEGACY", on ? "1" : "0", 1);
#endif
}

struct Diff {
  size_t n = 0, differ = 0, big = 0;
  double max_rel = 0;
};

Diff Compare(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, double rms) {
  Diff d;
  d.n = a.size();
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i]) continue;
    ++d.differ;
    const double x = core::Bf16ToFloat(a[i]), y = core::Bf16ToFloat(b[i]);
    const double err = std::fabs(x - y) / (std::fabs(x) + 1e-3 * rms);
    d.max_rel = std::max(d.max_rel, err);
    if (err > 0.02) ++d.big;  // > ~2.5 bf16 ulps
  }
  return d;
}

void Case(int hidden, int lowrank, int64_t rows, int with_inject, float amp, uint32_t seed) {
  const int64_t wide = 4 * hidden;
  auto norm_w = Up(RandBf16(static_cast<size_t>(wide), seed + 1, 0.2f));
  QuantLinear down = MakeBf16Linear(RandBf16(static_cast<size_t>(lowrank * wide), seed + 2, 0.03f).data(), lowrank, wide);
  QuantLinear up = MakeBf16Linear(RandBf16(static_cast<size_t>(wide * lowrank), seed + 3, 0.08f).data(), wide, lowrank);
  QuantLinear inject;
  HyperConnWeights w{norm_w.data(), &down, &up, nullptr};
  if (with_inject != 0) {
    inject = MakeBf16Linear(RandBf16(static_cast<size_t>(4 * wide), seed + 4, 0.03f).data(), 4, wide);
    w.inject = &inject;
  }
  HyperConnConfig cfg;
  cfg.hidden = hidden;
  cfg.lowrank = lowrank;
  HyperConn hc(cfg, w);
  core::Stream stream;
  core::Arena arena(hc.ArenaBytes(rows) + (size_t{64} << 20));
  auto h = Up(RandBf16(static_cast<size_t>(rows * wide), seed + 5, amp));
  auto bo = Up(RandBf16(static_cast<size_t>(rows * hidden), seed + 6, amp));

  std::vector<uint16_t> x_ref, x_got, i_ref, i_got, h_ref, h_got;
  for (int legacy = 1; legacy >= 0; --legacy) {
    SetLegacy(legacy != 0);
    core::DeviceBuffer<uint16_t> x(static_cast<size_t>(rows * hidden)), inj(static_cast<size_t>(rows * 4));
    arena.Reset();
    hc.Prep(stream.get(), arena, h.data(), rows, x.data(), with_inject != 0 ? inj.data() : nullptr);
    R4DX_HIP_CHECK(hipStreamSynchronize(stream.get()));
    (legacy != 0 ? x_ref : x_got) = x.CopyToHost();
    if (with_inject != 0) {
      (legacy != 0 ? i_ref : i_got) = inj.CopyToHost();
      // Inject, on identical inputs (the legacy inj), both paths, in place
      core::DeviceBuffer<uint16_t> hc_copy(static_cast<size_t>(rows * wide));
      R4DX_HIP_CHECK(hipMemcpy(hc_copy.data(), h.data(), static_cast<size_t>(rows * wide) * 2, hipMemcpyDeviceToDevice));
      auto injd = Up(i_ref);
      hc.Inject(stream.get(), hc_copy.data(), bo.data(), injd.data(), rows, hc_copy.data());
      R4DX_HIP_CHECK(hipStreamSynchronize(stream.get()));
      (legacy != 0 ? h_ref : h_got) = hc_copy.CopyToHost();
    }
  }
  SetLegacy(false);
  double rms = 0;
  for (auto v : x_ref) rms += double(core::Bf16ToFloat(v)) * core::Bf16ToFloat(v);
  rms = std::sqrt(rms / double(x_ref.size()));
  const Diff dx = Compare(x_ref, x_got, rms);
  Diff di;
  const bool inject_same = h_ref == h_got;
  if (with_inject != 0) di = Compare(i_ref, i_got, 1.0);
  const bool ok = dx.differ == 0 && di.differ == 0 && inject_same;
  std::printf("  hidden %d rows %lld inject %d amp %g: x differ %zu/%zu (>2.5ulp %zu, max rel %.3g), inj differ %zu (>2.5ulp %zu), Inject %s -> %s\n",
              hidden, static_cast<long long>(rows), with_inject, amp, dx.differ, dx.n, dx.big, dx.max_rel, di.differ, di.big,
              with_inject == 0 ? "n/a" : inject_same ? "bitwise" : "DIFFERS", ok ? "ok" : "FAIL");
  if (!ok) g_ok = false;
}

// `test_gpu_hc_prefill --bench`: per-kernel time of the prefill kernels at 1024 rows (one prefill chunk) (hidden 2048 / lowrank 256).
void Bench() {
  const int hidden = 2048, lowrank = 256;
  const int64_t rows = 1024, wide = 4 * hidden;
  auto h = Up(RandBf16(static_cast<size_t>(rows * wide), 1, 1.0f));
  auto bo = Up(RandBf16(static_cast<size_t>(rows * hidden), 2, 1.0f));
  auto wn = Up(RandBf16(static_cast<size_t>(wide), 3, 0.2f));
  auto wd = Up(RandBf16(static_cast<size_t>(lowrank * wide), 4, 0.03f));
  auto wi = Up(RandBf16(static_cast<size_t>(4 * wide), 5, 0.03f));
  auto wu = Up(RandBf16(static_cast<size_t>(wide * lowrank), 6, 0.08f));
  core::DeviceBuffer<float> inv(static_cast<size_t>(rows * 4));
  core::DeviceBuffer<uint16_t> mid(static_cast<size_t>(rows * lowrank)), inj(static_cast<size_t>(rows * 4)), x(static_cast<size_t>(rows * hidden));
  core::DeviceBuffer<float> scr(static_cast<size_t>(q4x_hc_pf_scratch_floats(rows, hidden)));
  core::Stream st;
  hipEvent_t a, b;
  R4DX_HIP_CHECK(hipEventCreate(&a));
  R4DX_HIP_CHECK(hipEventCreate(&b));
  auto time = [&](const char* name, auto fn) {
    for (int i = 0; i < 3; ++i) fn();
    R4DX_HIP_CHECK(hipEventRecord(a, st.get()));
    for (int i = 0; i < 100; ++i) fn();
    R4DX_HIP_CHECK(hipEventRecord(b, st.get()));
    R4DX_HIP_CHECK(hipEventSynchronize(b));
    float ms = 0;
    R4DX_HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    std::printf("  %-8s %.3f ms per 32k rows\n", name, ms / 100 * 32);
  };
  void* s = st.get();
  time("stats", [&] { q4x_hc_pf_stats(h.data(), inv.data(), rows, 1e-6f, hidden, s); });
  time("gemm1", [&] { q4x_hc_pf_gemm1(h.data(), inv.data(), wn.data(), wd.data(), wi.data(), mid.data(), inj.data(), scr.data(), rows, hidden, s); });
  time("upmix", [&] { q4x_hc_pf_up_mix(mid.data(), wu.data(), h.data(), inv.data(), wn.data(), x.data(), rows, hidden, s); });
  time("inject", [&] { q4x_hc_pf_inject(h.data(), bo.data(), inj.data(), h.data(), rows, hidden, s); });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int dev = 0;
    if (hipGetDeviceCount(&dev) != hipSuccess || dev < 1) {
      std::printf("SKIP: no HIP device\n");
      return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
      Bench();
      return 0;
    }
    for (int s = 0; s < 2; ++s) {
      for (const float amp : {1.0f, 8.0f}) {
        Case(2048, 256, 1024, 1, amp, 100 + s);
        Case(2048, 256, 333, 0, amp, 200 + s);
        Case(2560, 320, 200, 1, amp, 300 + s);
        Case(2560, 320, 1024, 0, amp, 400 + s);
      }
    }
    std::printf(g_ok ? "PASS\n" : "FAIL\n");
    return g_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("EXCEPTION: %s\n", e.what());
    return 1;
  }
}
