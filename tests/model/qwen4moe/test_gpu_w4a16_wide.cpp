// tests/model/qwen4moe/test_gpu_w4a16_wide.cpp -- ScopedW4a16WideRows: ApplyLinear of a w4a16 linear with the scope open (up to
// 1024 rows per launch, two row tiles per block) must equal the 64-row loop byte for byte, for qwen4_moe's GDN shapes and
// ragged M. Random packed weights (the layout of test_gpu_w4a16_k640.cpp). GPU test, device 1.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

#include "linear.h"
#include "quant_linear.h"
#include "r4d.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/stream.hpp"

using r4dx::core::DeviceBuffer;
using r4dx::core::FloatToBf16;
using r4dx::core::FloatToF16;
using r4dx::model::Layout;
using r4dx::model::QuantLinear;

namespace {
int g_fail = 0;

QuantLinear Make(std::mt19937_64& rng, int N, int K) {
  const int gpr = K / 64;
  std::vector<uint32_t> wq(static_cast<size_t>(N) * K / 8);
  for (auto& v : wq) v = static_cast<uint32_t>(rng());
  std::uniform_real_distribution<float> sd(0.002f, 0.02f);
  std::uniform_int_distribution<int> zd(0, 15);
  std::vector<uint32_t> wsz(static_cast<size_t>(N) * gpr);
  for (auto& v : wsz) v = FloatToF16(sd(rng)) | (static_cast<uint32_t>(FloatToF16(-(1024.0f + zd(rng)))) << 16);
  QuantLinear q;
  q.layout = Layout::kW4a16;
  q.N = N;
  q.K = K;
  q.w4a16_group = 0;
  q.wq = DeviceBuffer<uint8_t>(wq.size() * 4);
  R4DX_HIP_CHECK(hipMemcpy(q.wq.data(), wq.data(), wq.size() * 4, hipMemcpyHostToDevice));
  q.w4a16_wsz = DeviceBuffer<uint32_t>(wsz.size());
  q.w4a16_wsz.CopyFromHost(wsz);
  return q;
}

int Run() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n < 1) {
    std::printf("[SKIP] no HIP device\n");
    return 77;
  }
  R4DX_HIP_CHECK(hipSetDevice(0));
  r4dx::core::Stream stream;
  r4dx::core::Arena arena;
  arena.Reserve(128ull << 20);
  std::mt19937_64 rng(7);
  const int shapes[][2] = {{10240, 2560}, {6144, 2560}, {2560, 6144}};
  for (const auto& sh : shapes) {
    QuantLinear q = Make(rng, sh[0], sh[1]);
    for (int64_t M : {65, 100, 256, 1000, 1024}) {
      std::normal_distribution<float> nd(0.f, 1.f);
      std::vector<uint16_t> x(static_cast<size_t>(M) * sh[1]);
      for (auto& v : x) v = FloatToBf16(nd(rng));
      DeviceBuffer<uint16_t> xd(x.size()), y0(static_cast<size_t>(M) * sh[0]), y1(static_cast<size_t>(M) * sh[0]);
      xd.CopyFromHost(x);
      arena.Reset();
      r4dx::model::ApplyLinear(stream.get(), arena, q, xd.data(), y0.data(), M);
      {
        r4dx::model::ScopedW4a16WideRows wide(1024);
        arena.Reset();
        r4dx::model::ApplyLinear(stream.get(), arena, q, xd.data(), y1.data(), M);
      }
      R4DX_HIP_CHECK(hipStreamSynchronize(stream.get()));
      const auto a = y0.CopyToHost(), b = y1.CopyToHost();
      const bool same = std::memcmp(a.data(), b.data(), a.size() * 2) == 0;
      std::printf("  N=%d K=%d M=%lld: %s\n", sh[0], sh[1], static_cast<long long>(M), same ? "identical" : "DIFFERENT");
      if (!same) ++g_fail;
    }
  }
  std::printf("test_gpu_w4a16_wide: %s\n", g_fail == 0 ? "PASS" : "FAIL");
  return g_fail == 0 ? 0 : 1;
}
}  // namespace

int main() {
  try {
    return Run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_gpu_w4a16_wide: exception: %s\n", e.what());
    return 1;
  }
}
