// tests/model/qwen4moe/test_gpu_q4moe.cpp -- Self-contained CPU+GPU verification for Qwen4-35B-A3B (`qwen4_moe`)
// primitives and end-to-end 4-layer execution (runs on HIP_VISIBLE_DEVICES=1, never skips when HIP is present):
//   1. NgramSidecarHeader + NgramReader on head_dim=128 (row_bytes=256) including sector-boundary rows.
//   2. HyperConn fused vs unfused bit-identity for (hc=4, hidden=2048, lowrank=256).
//   3. QsaLayerCore with GQA=8 (16q / 2kv, head_dim=256): dense + sparse + decode (head_split=4 vs 1 bit-identical).
//   4. Grouped Trellis MoE (hidden=2048, inter=512, E=256, top_k=8, KB in {3, 4}) vs host-routed MoeBlockBase.
//   5. Mini 4-layer qwen4_moe E2E container (GDN 16k/32v, QSA 16q/2kv, PLE row_bytes=256, HC 2048/256, MoE 2048/512)
//      through Qwen4MoeModel::Load: Prefill, DecodeStep, DecodeStepGreedy, SaveCheckpoint/RestoreCheckpoint, and
//      1-stage vs 2-stage emulated bit-identity.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gdn_state.h"
#include "linear.h"
#include "q4moe_test_util.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/tp_alloc_guard.hpp"
#include "r4dx/platform.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"
#include "r4dx/core/stream.hpp"
#include "r4dx/model/attention/paged_kv_cache.hpp"
#include "r4dx/model/qwen4moe/hc_bf16_gemm.h"
#include "r4dx/model/qwen4moe/hc_conn.h"
#include "r4dx/model/qwen4moe/hc_fused.h"
#include "r4dx/model/qwen4moe/moe_block.h"
#include "r4dx/model/qwen4moe/moe_kernels.h"
#include "r4dx/model/qwen4moe/moe_trellis_grouped.h"
#include "r4dx/model/qwen4moe/ngram_reader.h"
#include "r4dx/model/qwen4moe/ngram_sidecar.h"
#include "r4dx/model/qwen4moe/qsa.h"

namespace fs = std::filesystem;
using namespace r4dx;
using namespace r4dx::model;
using namespace r4dx::model::qwen4moe;
using r4dx::model::attention::PagedKvCache;
using r4dx::test_q4moe::RandBf16;
using r4dx::test_q4moe::SidecarInfo;
using r4dx::test_q4moe::ToBf;
using r4dx::test_q4moe::WriteTestSidecar256;

namespace r4dx::test_q4moe {
void RunMiniQwen4MoeE2E(const fs::path& dir, int& failures);
}

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) { r4dx::test_q4moe::Check(g_failures, ok, what); }

float Bf(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

template <class T>
core::DeviceBuffer<T> Upload(const std::vector<T>& h) {
  core::DeviceBuffer<T> b(h.size());
  b.CopyFromHost(h);
  return b;
}

struct TempDir {
  fs::path p;
  explicit TempDir(const std::string& tag) {
    p = fs::temp_directory_path() / ("r4dx_gpu_q4moe_" + tag);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(p, ec);
  }
};

// ---- 1. NgramSidecarHeader + NgramReader with row_bytes=256 ------------------------------------------------

void TestNgram256Reader(const fs::path& dir) {
  std::printf("\n== TestNgram256Reader ==\n");
  const SidecarInfo info = WriteTestSidecar256(dir / "ng256.r4dx-ngram", /*rows=*/128, /*eos=*/248044);
  const NgramSidecar sc = NgramSidecar::Open(info.path);
  Check(sc.header().head_dim == 128 && sc.header().row_bytes == 256, "header reports head_dim=128, row_bytes=256");
  Check(sc.VerifyBodySha256(), "VerifyBodySha256 matches patched digest");

  NgramReader::Options opt;
  opt.unbuffered = false;  // %TEMP% might or might not allow NO_BUFFERING depending on volume sector size; test buffered read
  NgramReader reader(sc, opt);
  // Rows 15 (off 4096 + 3840 -> sector 1 & 2 straddle if >4096? 15*256=3840, 3840+256=4096 exact!) and 0, 16, 17, 127
  const std::vector<int64_t> ids = {0, 15, 16, 17, 31, 32, 127};
  std::vector<uint8_t> got(ids.size() * 256, 0);
  const auto h = reader.Submit(ids.data(), ids.size(), got.data());
  reader.Wait(h);
  bool eq = true;
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint8_t* want = info.body.data() + static_cast<size_t>(ids[i]) * 256;
    if (std::memcmp(got.data() + i * 256, want, 256) != 0) eq = false;
  }
  Check(eq, "NgramReader(row_bytes=256) reads exact bytes across sector boundaries");
}

// ---- 2. HyperConn fused vs unfused (4, 2048, 256) ---------------------------------------------------------

void TestHcFused2048() {
  std::printf("\n== TestHcFused2048 ==\n");
  Check(q4x_hc_fused_supported(4, 2048, 256) == 1, "q4x_hc_fused_supported(4, 2048, 256) == 1");
  Check(q4x_hc_fused_supported(4, 2560, 320) == 1, "q4x_hc_fused_supported(4, 2560, 320) == 1");
  Check(q4x_hc_fused_supported(4, 2048, 320) == 0, "q4x_hc_fused_supported rejects mismatched lowrank");

  std::mt19937 rng(101);
  constexpr int kHc = 4, kH = 2048, kLr = 256, kWide = kHc * kH;
  auto norm_w = Upload(RandBf16(kWide, rng, 0.2f));
  QuantLinear down = MakeBf16Linear(RandBf16(kLr * kWide, rng, 0.03f).data(), kLr, kWide);
  QuantLinear up = MakeBf16Linear(RandBf16(kWide * kLr, rng, 0.03f).data(), kWide, kLr);
  QuantLinear inject = MakeBf16Linear(RandBf16(kHc * kWide, rng, 0.03f).data(), kHc, kWide);
  auto h = Upload(RandBf16(kWide, rng, 0.5f));

  core::Stream stream;
  core::Arena arena(size_t{8} << 20);
  core::DeviceBuffer<uint16_t> x_f(kH), inj_f(kHc), x_u(kH), inj_u(kHc);

  HyperConnConfig cfg{kHc, kH, kLr, 1e-6f};
  HyperConn hc(cfg, HyperConnWeights{norm_w.data(), &down, &up, &inject});

  r4dx::SetEnv("R4DX_Q4_FUSE_HC", "1");
  arena.Reset();
  hc.Prep(stream.get(), arena, h.data(), 1, x_f.data(), inj_f.data());
  r4dx::SetEnv("R4DX_Q4_FUSE_HC", "0");
  arena.Reset();
  hc.Prep(stream.get(), arena, h.data(), 1, x_u.data(), inj_u.data());
  r4dx::SetEnv("R4DX_Q4_FUSE_HC", "1");
  stream.Synchronize();

  Check(x_f.CopyToHost() == x_u.CopyToHost(), "HC(2048, 256) fused vs unfused Prep x is bit-identical");
  Check(inj_f.CopyToHost() == inj_u.CopyToHost(), "HC(2048, 256) fused vs unfused Prep inj is bit-identical");
}

// ---- 3. QsaLayerCore GQA=8 (16q / 2kv) --------------------------------------------------------------------

void TestQsaGqa8() {
  std::printf("\n== TestQsaGqa8 ==\n");
  QsaDims dims;
  dims.heads_q = 16;
  dims.heads_kv = 2;
  dims.head_dim = 256;
  dims.rotary_dim = 64;
  dims.compress_ratio = 4;
  dims.budget = 32;  // sparse kicks in when (p + 1) / 4 > 8 => p >= 35
  dims.max_ctx = 64;

  QsaLayerCore core_fused(dims), core_plain(dims);
  PagedKvCache kv_fused(dims.heads_kv, dims.head_dim, 16, dims.max_ctx);
  PagedKvCache kv_plain(dims.heads_kv, dims.head_dim, 16, dims.max_ctx);

  std::mt19937 rng(202);
  auto q_norm = Upload(RandBf16(dims.head_dim, rng, 0.1f));
  auto k_norm = Upload(RandBf16(dims.head_dim, rng, 0.1f));
  auto iq_norm = Upload(RandBf16(dims.index_dim, rng, 0.1f));
  auto ik_norm = Upload(RandBf16(dims.index_dim, rng, 0.1f));
  auto k_des = Upload(std::vector<float>{0.5f, 0.75f});
  auto v_des = Upload(std::vector<float>{0.6f, 0.8f});
  QsaWeights w{q_norm.data(), k_norm.data(), iq_norm.data(), ik_norm.data(), k_des.data(), v_des.data()};

  constexpr int kPrefill = 44;  // 11 blocks (> topk=8 -> sparse!)
  auto qg_all = RandBf16((kPrefill + 1) * dims.heads_q * 2 * dims.head_dim, rng, 0.3f);
  auto k_all = RandBf16((kPrefill + 1) * dims.heads_kv * dims.head_dim, rng, 0.3f);
  auto v_all = RandBf16((kPrefill + 1) * dims.heads_kv * dims.head_dim, rng, 0.3f);
  auto idx_all = RandBf16((kPrefill + 1) * (dims.index_heads + 1) * dims.index_dim, rng, 0.3f);
  auto d_qg = Upload(qg_all), d_k = Upload(k_all), d_v = Upload(v_all), d_idx = Upload(idx_all);

  std::vector<int32_t> pos_h(kPrefill + 1);
  std::iota(pos_h.begin(), pos_h.end(), 0);
  auto d_pos = Upload(pos_h);

  core::Stream s;
  core::Arena a1(size_t{32} << 20), a2(size_t{32} << 20);
  QsaInputs in_p{d_qg.data(), d_k.data(), d_v.data(), d_idx.data()};

  r4dx::SetEnv("R4DX_Q4_FUSE_QSA", "1");
  uint16_t* out_p = core_fused.Forward(s.get(), a1, in_p, w, kv_fused, 0, kPrefill, d_pos.data());
  r4dx::SetEnv("R4DX_Q4_FUSE_QSA", "0");
  core_plain.Forward(s.get(), a2, in_p, w, kv_plain, 0, kPrefill, d_pos.data());

  // Check sparse prefill row 43 is finite & decode T=1 with head_split=4 vs head_split=1 is bit-identical
  QsaInputs in_d{
      d_qg.data() + static_cast<size_t>(kPrefill) * dims.heads_q * 2 * dims.head_dim,
      d_k.data() + static_cast<size_t>(kPrefill) * dims.heads_kv * dims.head_dim,
      d_v.data() + static_cast<size_t>(kPrefill) * dims.heads_kv * dims.head_dim,
      d_idx.data() + static_cast<size_t>(kPrefill) * (dims.index_heads + 1) * dims.index_dim,
  };
  core::Arena a_d1(size_t{32} << 20), a_d2(size_t{32} << 20);
  r4dx::SetEnv("R4DX_Q4_FUSE_QSA", "1");
  uint16_t* d_out_split = core_fused.Forward(s.get(), a_d1, in_d, w, kv_fused, kPrefill, 1, d_pos.data() + kPrefill);
  r4dx::SetEnv("R4DX_Q4_FUSE_QSA", "0");
  uint16_t* d_out_plain = core_plain.Forward(s.get(), a_d2, in_d, w, kv_plain, kPrefill, 1, d_pos.data() + kPrefill);
  r4dx::SetEnv("R4DX_Q4_FUSE_QSA", "1");

  const size_t qwidth = static_cast<size_t>(dims.heads_q) * dims.head_dim;
  std::vector<uint16_t> hp(kPrefill * qwidth), hd1(qwidth), hd2(qwidth);
  R4DX_HIP_CHECK(hipMemcpyAsync(hp.data(), out_p, hp.size() * 2, hipMemcpyDeviceToHost, s.get()));
  R4DX_HIP_CHECK(hipMemcpyAsync(hd1.data(), d_out_split, hd1.size() * 2, hipMemcpyDeviceToHost, s.get()));
  R4DX_HIP_CHECK(hipMemcpyAsync(hd2.data(), d_out_plain, hd2.size() * 2, hipMemcpyDeviceToHost, s.get()));
  s.Synchronize();

  bool finite_ok = std::all_of(hp.begin(), hp.end(), [](uint16_t v) { return std::isfinite(Bf(v)); }) &&
                   std::all_of(hd1.begin(), hd1.end(), [](uint16_t v) { return std::isfinite(Bf(v)); });
  Check(finite_ok, "QSA GQA=8 sparse prefill and decode produce finite bf16 outputs");
  Check(hd1 == hd2, "QSA GQA=8 decode head_split=4 vs head_split=1 is bit-identical");
}

// ---- 4. Grouped Trellis MoE (hidden=2048, inter=512, E=256, top_k=8) --------------------------------------

void TestGroupedMoe2048(int gu_bits, int dn_bits) {
  std::printf("\n== TestGroupedMoe2048 (%d-bit / %d-bit) ==\n", gu_bits, dn_bits);
  constexpr int kE = 256, kTopK = 8, kH = 2048, kI = 512;
  std::mt19937 rng(300 + gu_bits * 10 + dn_bits);

  const size_t gu_per = static_cast<size_t>(2 * kI) * kH * gu_bits / 32;
  const size_t dn_per = static_cast<size_t>(kH) * kI * dn_bits / 32;
  std::vector<uint32_t> gu_w(kE * gu_per), dn_w(kE * dn_per);
  for (auto& w : gu_w) w = static_cast<uint32_t>(rng());
  for (auto& w : dn_w) w = static_cast<uint32_t>(rng());
  std::uniform_int_distribution<int> coin(0, 1);
  std::uniform_real_distribution<float> sc(0.02f, 0.06f);
  std::vector<float> gu_suh(static_cast<size_t>(kE) * 2 * kH), gu_svh(static_cast<size_t>(kE) * 2 * kI);
  std::vector<float> dn_suh(static_cast<size_t>(kE) * kI), dn_svh(static_cast<size_t>(kE) * kH);
  for (auto& v : gu_suh) v = coin(rng) ? 1.0f : -1.0f;
  for (auto& v : dn_suh) v = coin(rng) ? 1.0f : -1.0f;
  for (auto& v : gu_svh) v = sc(rng);
  for (auto& v : dn_svh) v = sc(rng);

  auto d_guw = Upload(gu_w), d_dnw = Upload(dn_w);
  auto d_gusuh = Upload(gu_suh), d_gusvh = Upload(gu_svh), d_dnsuh = Upload(dn_suh), d_dnsvh = Upload(dn_svh);

  const size_t tk_gu = core::r4d::GemmTrellisTicketsBytes(2 * kI) / 4;
  const size_t tk_dn = core::r4d::GemmTrellisTicketsBytes(kH) / 4;
  core::DeviceBuffer<uint32_t> tickets(kE * (tk_gu + tk_dn));
  tickets.Zero();
  std::vector<QuantLinear> gu, dn;
  for (int e = 0; e < kE; ++e) {
    QuantLinear g;
    g.layout = Layout::kTrellis;
    g.N = 2 * kI;
    g.K = kH;
    g.trellis_bits = gu_bits;
    g.trellis_parts = 2;
    g.trellis_part_n[0] = kI;
    g.trellis_part_n[1] = kI;
    g.trellis_w = core::DeviceBuffer<uint32_t>::View(d_guw.data() + e * gu_per, gu_per);
    g.trellis_suh = core::DeviceBuffer<float>::View(d_gusuh.data() + static_cast<size_t>(e) * 2 * kH, 2 * kH);
    g.trellis_svh = core::DeviceBuffer<float>::View(d_gusvh.data() + static_cast<size_t>(e) * 2 * kI, 2 * kI);
    g.trellis_tickets = tickets.data() + static_cast<size_t>(e) * (tk_gu + tk_dn);
    gu.push_back(std::move(g));

    QuantLinear d;
    d.layout = Layout::kTrellis;
    d.N = kH;
    d.K = kI;
    d.trellis_bits = dn_bits;
    d.trellis_parts = 1;
    d.trellis_part_n[0] = kH;
    d.trellis_w = core::DeviceBuffer<uint32_t>::View(d_dnw.data() + e * dn_per, dn_per);
    d.trellis_suh = core::DeviceBuffer<float>::View(d_dnsuh.data() + static_cast<size_t>(e) * kI, kI);
    d.trellis_svh = core::DeviceBuffer<float>::View(d_dnsvh.data() + static_cast<size_t>(e) * kH, kH);
    d.trellis_tickets = tickets.data() + static_cast<size_t>(e) * (tk_gu + tk_dn) + tk_gu;
    dn.push_back(std::move(d));
  }

  QuantLinear router = MakeBf16Linear(RandBf16(kE * kH, rng, 0.05f).data(), kE, kH);
  QuantLinear sg = MakeBf16Linear(RandBf16(kI * kH, rng, 0.0f).data(), kI, kH);
  QuantLinear su = MakeBf16Linear(RandBf16(kI * kH, rng, 0.0f).data(), kI, kH);
  QuantLinear sd = MakeBf16Linear(RandBf16(kH * kI, rng, 0.0f).data(), kH, kI);
  QuantLinear sgate = MakeBf16Linear(RandBf16(kH, rng, 0.05f).data(), 1, kH);

  core::Stream stream;
  const hipStream_t s = stream.get();
  core::Arena arena(size_t{32} << 20), expert_arena(size_t{96} << 20), block_arena(size_t{128} << 20);
  MoeConfig mc{kH, kE, kTopK, kI, kI, true};
  MoeBlockBase host(mc, 1);
  MoeWeights mw{&router, &sg, &su, &sd, &sgate};
  const ExpertLinearFn fn = [&](int e, ExpertLinear which, const uint16_t* xin, int64_t rows, uint16_t* y, core::Arena&) {
    expert_arena.Reset();
    ApplyLinear(s, expert_arena, which == ExpertLinear::kGateUp ? gu[static_cast<size_t>(e)] : dn[static_cast<size_t>(e)],
                xin, y, rows);
  };

  core::DeviceBuffer<uint16_t> logits(kE), a0(kTopK * kH), a1(kTopK * kH), guo(kTopK * 2 * kI), a0d(kTopK * kI), yp(kTopK * kH);
  core::DeviceBuffer<int32_t> ids(kTopK), ids_sorted(kTopK);
  core::DeviceBuffer<float> wts(kTopK), wts_sorted(kTopK), ws_gu(kTopK * kGroupedQ4MoeGuWsPerSlot),
      ws_dn(kTopK * kGroupedQ4MoeDownWsPerSlot);
  core::DeviceBuffer<uint32_t> t_gu(kE * kGroupedQ4MoeGuTickets), t_dn(kE * kGroupedQ4MoeDownTickets);
  t_gu.Zero();
  t_dn.Zero();

  double worst_mean = 0, worst_max = 0;
  core::DeviceBuffer<uint16_t> x(kH), y_g(kH), y_h(kH);
  for (int it = 0; it < 12; ++it) {
    auto hx = RandBf16(kH, rng, 1.0f);
    x.CopyFromHost(hx);
    ApplyBf16Linear(s, arena, router, x.data(), logits.data(), 1);
    R4DX_HIP_CHECK(static_cast<hipError_t>(q4x_moe_route_bf16(logits.data(), ids.data(), wts.data(), nullptr, 1, kE, kTopK, 1, s)));
    R4DX_HIP_CHECK(GroupedMoeDecodeSort(ids.data(), wts.data(), ids_sorted.data(), wts_sorted.data(), kTopK, s));
    R4DX_HIP_CHECK(GroupedTrellisInputGateUpQ4Moe(x.data(), ids_sorted.data(), d_gusuh.data(), a0.data(), a1.data(), kTopK, s));
    R4DX_HIP_CHECK(GroupedTrellisGemvGateUpQ4Moe(gu_bits, a0.data(), a1.data(), ids_sorted.data(), d_guw.data(), d_gusvh.data(),
                                                guo.data(), ws_gu.data(), t_gu.data(), kTopK, s));
    R4DX_HIP_CHECK(GroupedSiluMulTrellisInputDownQ4Moe(guo.data(), ids_sorted.data(), d_dnsuh.data(), a0d.data(), kTopK, s));
    R4DX_HIP_CHECK(GroupedTrellisGemvDownQ4Moe(dn_bits, a0d.data(), ids_sorted.data(), d_dnw.data(), d_dnsvh.data(), yp.data(),
                                              ws_dn.data(), t_dn.data(), kTopK, s));
    R4DX_HIP_CHECK(GroupedMoeDecodeCombine(yp.data(), wts_sorted.data(), nullptr, nullptr, y_g.data(), kTopK, kH, s));
    arena.Reset();
    host.Forward(s, block_arena, mw, x.data(), y_h.data(), 1, fn);
    block_arena.Reset();
    stream.Synchronize();

    auto a = y_g.CopyToHost(), b = y_h.CopyToHost();
    double sq = 0, sum = 0, mx = 0;
    for (int d = 0; d < kH; ++d) {
      const double r = Bf(b[d]), g = Bf(a[d]);
      sq += r * r;
      sum += std::fabs(g - r);
      mx = std::max(mx, std::fabs(g - r));
    }
    const double rms = std::sqrt(sq / kH);
    worst_max = std::max(worst_max, mx / rms);
    worst_mean = std::max(worst_mean, sum / kH / rms);
  }
  std::printf("  grouped 2048/512 (%d/%d): max|err|/rms=%.4f, mean=%.5f\n", gu_bits, dn_bits, worst_max, worst_mean);
  Check(worst_mean < 0.01 && worst_max < 0.06,
        "GroupedMoe2048 (" + std::to_string(gu_bits) + "/" + std::to_string(dn_bits) + ") matches host-routed MoE");
}

void TestGroupedMoeRowsMultiTile(int kI, int gu_bits, int dn_bits) {
  std::printf("\n== TestGroupedMoeRowsMultiTile (I=%d, %d-bit / %d-bit) ==\n", kI, gu_bits, dn_bits);
  constexpr int kE = 16, kTopK = 8, kH = 2048, kRows = 80;
  constexpr int kPairs = kRows * kTopK;  // 640 > kTqSkgPairs -> skg = 1
  std::mt19937 rng(700 + kI + gu_bits * 10 + dn_bits);

  const size_t gu_per = static_cast<size_t>(2 * kI) * kH * gu_bits / 32;
  const size_t dn_per = static_cast<size_t>(kH) * kI * dn_bits / 32;
  std::vector<uint32_t> gu_w(kE * gu_per), dn_w(kE * dn_per);
  for (auto& w : gu_w) w = static_cast<uint32_t>(rng());
  for (auto& w : dn_w) w = static_cast<uint32_t>(rng());
  std::uniform_int_distribution<int> coin(0, 1);
  std::uniform_real_distribution<float> sc(0.02f, 0.06f);
  std::vector<float> gu_suh(static_cast<size_t>(kE) * 2 * kH), gu_svh(static_cast<size_t>(kE) * 2 * kI);
  std::vector<float> dn_suh(static_cast<size_t>(kE) * kI), dn_svh(static_cast<size_t>(kE) * kH);
  for (auto& v : gu_suh) v = coin(rng) ? 1.0f : -1.0f;
  for (auto& v : dn_suh) v = coin(rng) ? 1.0f : -1.0f;
  for (auto& v : gu_svh) v = sc(rng);
  for (auto& v : dn_svh) v = sc(rng);

  auto d_guw = Upload(gu_w), d_dnw = Upload(dn_w);
  auto d_gusuh = Upload(gu_suh), d_gusvh = Upload(gu_svh), d_dnsuh = Upload(dn_suh), d_dnsvh = Upload(dn_svh);
  auto d_x = Upload(RandBf16(static_cast<size_t>(kRows) * kH, rng, 0.5f));

  // Skewed counts across experts hitting <=16, 17..32, 33..48, 49..64, and >64 pairs:
  std::vector<int32_t> h_ids(kPairs);
  std::vector<float> h_wts(kPairs);
  for (int t = 0; t < kRows; ++t) {
    for (int j = 0; j < kTopK; ++j) {
      int e = (j == 0) ? 0 :                  // 80 pairs (>64)
              (j == 1 && t < 55) ? 1 :        // 55 pairs (49..64)
              (j == 2 && t < 40) ? 2 :        // 40 pairs (33..48)
              (j == 3 && t < 24) ? 3 :        // 24 pairs (17..32)
              (4 + ((t * kTopK + j) % (kE - 4)));
      h_ids[t * kTopK + j] = e;
      h_wts[t * kTopK + j] = 1.0f / kTopK;
    }
  }
  auto d_ids = Upload(h_ids);
  auto d_wts = Upload(h_wts);

  core::Stream stream;
  const hipStream_t s = stream.get();
  core::DeviceBuffer<int32_t> plan(kMoePlanInts), counts(kE);
  core::DeviceBuffer<uint16_t> a0(kPairs * kH), a1(kPairs * kH), guo(kPairs * 2 * kI), a0d(kPairs * kI), yp(kPairs * kH),
      y_out(kRows * kH);

  std::vector<uint16_t> ref;
  for (int grp : {16, 32, 64}) {
    const int max_groups = std::min(kPairs, kPairs / grp + kE);
    R4DX_HIP_CHECK(GroupedMoePlanLargeGrouped(d_ids.data(), plan.data(), counts.data(), kRows, kTopK, kE, grp, s));
    R4DX_HIP_CHECK(GroupedTrellisInputGateUpQ4MoeRows(d_x.data(), plan.data(), d_gusuh.data(), a0.data(), a1.data(), kPairs, s));
    R4DX_HIP_CHECK(GroupedTrellisGemmQ4MoeRows(kI, gu_bits, true, a0.data(), a1.data(), plan.data(), d_guw.data(), d_gusvh.data(),
                                               guo.data(), nullptr, nullptr, max_groups, 1, s, grp));
    R4DX_HIP_CHECK(GroupedSiluMulTrellisInputDownQ4MoeRows(kI, guo.data(), plan.data(), d_dnsuh.data(), a0d.data(), kPairs, s));
    R4DX_HIP_CHECK(GroupedTrellisGemmQ4MoeRows(kI, dn_bits, false, a0d.data(), nullptr, plan.data(), d_dnw.data(), d_dnsvh.data(),
                                               yp.data(), nullptr, nullptr, max_groups, 1, s, grp));
    R4DX_HIP_CHECK(GroupedMoeCombineRowsRouterOrder(yp.data(), d_wts.data(), plan.data(), nullptr, nullptr,
                                                    y_out.data(), kRows, kTopK, kH, s));
    stream.Synchronize();
    auto cur = y_out.CopyToHost();
    if (grp == 16) {
      ref = std::move(cur);
    } else {
      Check(cur == ref, "GroupedMoeRows I=" + std::to_string(kI) + " (" + std::to_string(gu_bits) + "/" +
                            std::to_string(dn_bits) + ") group_rows=" + std::to_string(grp) +
                            " vs 16 is bit-identical");
    }
  }
}

void TestGdnPrewarm512NoCollectiveAlloc() {
  std::printf("\n== TestGdnPrewarm512NoCollectiveAlloc ==\n");
  r4dx::model::GdnControlCache control;
  control.Prewarm(512, 0, 1);
  control.Prewarm(6, 0, 6);
  const uint64_t before = r4dx::core::g_tp_collective_allocs.load();
  {
    r4dx::core::TpCollectiveScope scope;
    (void)control.CuPair(512);
    (void)control.CuPair(256);
    (void)control.SidxBase(0, 6);
    (void)control.CacheIdx(0);
    (void)control.HasInitTrue();
  }
  const uint64_t after = r4dx::core::g_tp_collective_allocs.load();
  Check(after == before, "GdnControlCache::Prewarm(512) performs 0 collective device allocations");
}

}  // namespace

int main() {
  try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 1) {
      std::printf("SKIP: no HIP device\n");
      return 77;
    }
    TempDir tmp("all");
    TestNgram256Reader(tmp.p);
    TestHcFused2048();
    TestQsaGqa8();
    TestGroupedMoe2048(4, 4);
    TestGroupedMoe2048(3, 4);
    TestGroupedMoeRowsMultiTile(512, 4, 4);
    TestGroupedMoeRowsMultiTile(256, 4, 4);
    TestGroupedMoeRowsMultiTile(512, 3, 4);
    TestGdnPrewarm512NoCollectiveAlloc();
    r4dx::test_q4moe::RunMiniQwen4MoeE2E(tmp.p, g_failures);

    if (g_failures != 0) {
      std::fprintf(stderr, "test_gpu_q4moe: %d failure(s)\n", g_failures);
      return 1;
    }
    std::printf("test_gpu_q4moe: all checks passed\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
    return 2;
  }
}
