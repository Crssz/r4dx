// tests/convert/test_w4a4.cpp -- the w4a4 layout (quant_w4a4.hpp,
// linear_layouts.hpp): the asymmetric per-(row,128) quantizer grid, the iu4 K=32 fragment nibble
// map (stored nibble = q ^ 8 -- the iu4 WMMA reads nibbles two's-complement signed, measured on
// gfx1201), the wsz
// encoding f16(scale) | f16(zp-8)<<16 in (row-tile t, group g, row-in-tile r) order, the
// output-side fold and its end-to-end kernel-simulation math gate, the
// layout-set id/parse, byte accounting, emission through ContainerWriter, LDLQ at group 128, the
// shape/group refusals, and -- when r4dx-convert is built -- the exe's --selftest --layouts w4a4
// on a generated N=128, K=256 tensor: .w4a4.wq of N*K/8 dwords (N*K/2 bytes) and .w4a4.wsz of N*K/128
// dwords.
// CPU-only, no checkpoint, no GPU.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx_convert/container_writer.hpp"
#include "r4dx_convert/linear_layouts.hpp"
#include "r4dx_convert/quant_int4.hpp"
#include "r4dx_convert/quant_ldlq.hpp"
#include "r4dx_convert/quant_w4a4.hpp"

using namespace r4dx_convert;

namespace {

int g_failures = 0;

bool Check(const std::string& label, bool cond) {
  std::printf("%-76s %s\n", label.c_str(), cond ? "OK" : "FAIL");
  if (!cond) ++g_failures;
  return cond;
}

template <typename Fn>
std::string ThrowMessage(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return std::string();
}

bool Has(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

std::string TempPath(const std::string& leaf) {
  return (std::filesystem::temp_directory_path() / leaf).string();
}

// A just-written container: header JSON + each tensor's raw bytes (safetensors shell, see
// docs/container-format.md), the same reader tests/convert/test_w4a16_groups.cpp uses.
struct Container {
  bool ok = false;
  nlohmann::json header;
  std::map<std::string, std::string> tensors;
};

Container ReadContainer(const std::string& path) {
  Container c;
  std::ifstream f(path, std::ios::binary);
  if (!f) return c;
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string file = ss.str();
  if (file.size() < 8) return c;
  uint64_t n = 0;
  std::memcpy(&n, file.data(), 8);
  if (8 + n > file.size()) return c;
  c.header = nlohmann::json::parse(file.substr(8, static_cast<size_t>(n)));
  const size_t data0 = 8 + static_cast<size_t>(n);
  for (auto it = c.header.begin(); it != c.header.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const auto off = it.value().at("data_offsets");
    const size_t a = off[0].get<size_t>(), b = off[1].get<size_t>();
    c.tensors[it.key()] = file.substr(data0 + a, b - a);
  }
  c.ok = true;
  return c;
}

std::string Bytes(const std::vector<uint32_t>& v) {
  return std::string(reinterpret_cast<const char*>(v.data()), v.size() * 4);
}
std::string Bytes(const std::vector<uint8_t>& v) {
  return std::string(reinterpret_cast<const char*>(v.data()), v.size());
}

LayoutSet W4a4Set() {
  LayoutSet ls;
  ls.bf16 = false;
  ls.w4a4 = true;
  return ls;
}

// ---- 1. the quantizer grid ----------------------------------------------------------------------
//
// The contract: per (row, group of 128), scale = (max-min)/15, zp = clamp(rint(-min/scale), 0, 15),
// q = clamp(rint(w/scale) + zp, 0, 15). QuantizeW4A4 is QuantizeInt4Asymmetric at group 128, so
// the expected values below recompute that formula independently -- and the group boundary (g
// covers k in [g*128, (g+1)*128)) is checked by giving the two groups of a row different ranges.
void TestQuantizerGrid() {
  std::printf("---- 1. quantizer grid (asymmetric, per (row,128)) ----\n");
  const int N = 16, K = 256;  // 2 groups of 128
  std::vector<float> w(static_cast<size_t>(N) * K);
  for (int r = 0; r < 14; ++r)
    for (int k = 0; k < K; ++k)
      w[static_cast<size_t>(r) * K + k] = static_cast<float>(((k * 7 + r * 13) % 23) - 11) * 0.1f;
  // Row 14: an all-zero group (scale 0, q 0) and an exact constant group (exact reconstruction).
  std::fill(w.begin() + 14 * K, w.begin() + 14 * K + 128, 0.0f);
  std::fill(w.begin() + 14 * K + 128, w.begin() + 15 * K, 0.75f);
  // Row 15: a constant NEGATIVE group (zp = 1, q = 0, scale = |w|) then a normal group.
  std::fill(w.begin() + 15 * K, w.begin() + 15 * K + 128, -2.0f);
  for (int k = 128; k < K; ++k)
    w[static_cast<size_t>(15) * K + k] = static_cast<float>((k % 17) - 8) * 0.25f;

  std::vector<uint8_t> q, zero;
  std::vector<float> scale;
  QuantizeW4A4(w.data(), N, K, 3, q, scale, zero);

  bool grid_ok = true, zero_ok = true, const_ok = true, negconst_ok = true;
  for (int r = 0; r < N; ++r) {
    for (int g = 0; g < 2; ++g) {
      const float* wg = w.data() + static_cast<size_t>(r) * K + g * 128;
      float wmin = wg[0], wmax = wg[0];
      for (int k = 1; k < 128; ++k) {
        wmin = std::min(wmin, wg[k]);
        wmax = std::max(wmax, wg[k]);
      }
      const size_t gidx = static_cast<size_t>(r) * 2 + g;
      if (r == 14 && g == 0) {
        zero_ok &= scale[gidx] == 0.0f && zero[gidx] == 0;
        for (int k = 0; k < 128; ++k) zero_ok &= q[static_cast<size_t>(r) * K + g * 128 + k] == 0;
        continue;
      }
      if (r == 14 && g == 1) {  // constant 0.75: scale 0.75, zp 0, q 1 -> exact reconstruction
        const_ok &= scale[gidx] == 0.75f && zero[gidx] == 0;
        for (int k = 0; k < 128; ++k) const_ok &= q[static_cast<size_t>(r) * K + 128 + k] == 1;
        continue;
      }
      if (r == 15 && g == 0) {  // constant -2.0: the degenerate branch gives zp 15, q 14 -> exact
        negconst_ok &= scale[gidx] == 2.0f && zero[gidx] == 15;
        for (int k = 0; k < 128; ++k) negconst_ok &= q[static_cast<size_t>(r) * K + k] == 14;
        continue;
      }
      const float sc = (wmax - wmin) / 15.0f;
      const int zp = ClampInt(RoundHalfAwayFromZero(-wmin / sc), 0, 15);
      grid_ok &= scale[gidx] == sc && zero[gidx] == static_cast<uint8_t>(zp);
      for (int k = 0; k < 128; ++k)
        grid_ok &= q[static_cast<size_t>(r) * K + g * 128 + k] ==
                   static_cast<uint8_t>(ClampInt(RoundHalfAwayFromZero(wg[k] / sc) + zp, 0, 15));
    }
  }
  Check("scale/zp/q == the contract formula per (row, 128-group)", grid_ok);
  Check("all-zero group: scale 0, zp 0, q 0", zero_ok);
  Check("constant 0.75 group: scale 0.75, zp 0, q 1 (exact)", const_ok);
  Check("constant -2.0 group: scale 2.0, zp 1, q 0 (exact)", negconst_ok);
}

// ---- 2. the nibble map -------------------------------------------------------------------------
//
// Contract: A row r at lane r (k 0..15) and lane r+16 (k 16..31); within a lane, VGPR reg = k[3],
// nibble n = k[2:0] at bits [4n+3:4n]. Container order (row-tile t, k-block kb of 32, lane-half
// lh, row-in-tile r, reg j); the stored nibble is q ^ 8 -- the two's-complement representation of
// the signed q - 8 the iu4 WMMA reads back (measured on gfx1201). Every dword is checked against
// the formula, element by element.
void TestNibbleMap() {
  std::printf("---- 2. nibble map (iu4 K=32 fragment, stored nibble = q ^ 8) ----\n");
  const int N = 32, K = 128;  // 2 row tiles, 4 k-blocks of 32
  std::vector<uint8_t> q(static_cast<size_t>(N) * K);
  for (int i = 0; i < N * K; ++i) q[i] = static_cast<uint8_t>((i * 5 + 3) % 16);  // every code 0..15
  const std::vector<uint32_t> wq = PackW4A4Nibbles(q, N, K, 3);
  Check("wq is uint32[N*K/8]", wq.size() == static_cast<size_t>(N) * K / 8);
  bool map_ok = true;
  const int ntiles = N / 16, kblocks = K / 32;
  for (int t = 0; t < ntiles && map_ok; ++t)
    for (int kb = 0; kb < kblocks && map_ok; ++kb)
      for (int lh = 0; lh < 2 && map_ok; ++lh)
        for (int r = 0; r < 16 && map_ok; ++r) {
          const int row = t * 16 + r;  // lh selects the K half, not the row
          const size_t base = (((static_cast<size_t>(t) * kblocks + kb) * 2 + lh) * 16 + r) * 2;
          for (int j = 0; j < 2; ++j)
            for (int n = 0; n < 8; ++n) {
              const int k = kb * 32 + lh * 16 + j * 8 + n;  // reg = k[3], nibble = k[2:0]
              const uint32_t got = (wq[base + j] >> (4 * n)) & 0xFu;
              if (got != (q[static_cast<size_t>(row) * K + k] ^ 8u)) map_ok = false;
            }
        }
  Check("every dword nibble n holds q[row, kb*32 + lh*16 + j*8 + n] ^ 8 (two's-complement of q - 8)",
        map_ok);
}

// ---- 3. the wsz encoding -----------------------------------------------------------------------
//
// Contract: uint32[N*K/128], order (row-tile t, group g, row-in-tile r), dword = f16(scale) |
// f16(zp-8)<<16. Hand-built scale/zero with distinct values per (row, group) catch any order
// transposition; the f16 halves are checked against FloatToF16 directly.
void TestWszEncoding() {
  std::printf("---- 3. wsz encoding (f16(scale) | f16(zp-8)<<16, (t,g,r) order) ----\n");
  const int N = 32, K = 512;  // 2 row tiles, 4 groups of 128
  std::vector<float> scale(static_cast<size_t>(N) * 4);
  std::vector<uint8_t> zero(static_cast<size_t>(N) * 4);
  for (int r = 0; r < N; ++r)
    for (int g = 0; g < 4; ++g) {
      scale[static_cast<size_t>(r) * 4 + g] = 0.01f * (1 + (r % 7)) + 0.001f * g;
      zero[static_cast<size_t>(r) * 4 + g] = static_cast<uint8_t>((r + 3 * g) % 16);
    }
  const std::vector<uint32_t> wsz = PackW4A4Scales(scale, zero, N, K);
  Check("wsz is uint32[N*K/128]", wsz.size() == static_cast<size_t>(N) * K / 128);
  bool enc_ok = true, order_ok = true;
  size_t out = 0;
  for (int t = 0; t < N / 16; ++t)
    for (int g = 0; g < 4; ++g)
      for (int r = 0; r < 16; ++r, ++out) {
        const int row = t * 16 + r;
        const size_t gidx = static_cast<size_t>(row) * 4 + g;
        const uint32_t want = static_cast<uint32_t>(r4dx::core::FloatToF16(scale[gidx])) |
                              (static_cast<uint32_t>(r4dx::core::FloatToF16(
                                   static_cast<float>(static_cast<int>(zero[gidx]) - 8)))
                               << 16);
        if (wsz[out] != want) enc_ok = false;
        // The zoff half must be zp-8, not zp: a zp of 0 encodes as f16(-8), not f16(0).
        if (zero[gidx] == 0 && (wsz[out] >> 16) != r4dx::core::FloatToF16(-8.0f)) order_ok = false;
      }
  Check("every dword == f16(scale) | f16(zp-8)<<16", enc_ok);
  Check("zoff half is zp-8 (zp 0 -> f16(-8))", order_ok);
}

// ---- 4. layout-set ids -------------------------------------------------------------------------
void TestLayoutSetIds() {
  std::printf("---- 4. LayoutSetId / ParseLayoutSetId ----\n");
  Check("w4a4 alone -> \"w4a4.g128\"", LayoutSetId(W4a4Set()) == "w4a4.g128");
  LayoutSet both = W4a4Set();
  both.bf16 = true;
  Check("bf16+w4a4 -> \"bf16+w4a4.g128\" (fixed order)", LayoutSetId(both) == "bf16+w4a4.g128");
  LayoutSet ls;
  Check("\"w4a4.g128\" parses", ParseLayoutSetId("w4a4.g128", &ls) && ls.w4a4 &&
                                    ls.w4a4_group == kW4A4Group && !ls.bf16);
  Check("\"w4a4.g64\" refused (group is fixed at 128)", !ParseLayoutSetId("w4a4.g64", &ls));
  Check("bare \"w4a4\" refused (group always spelled out)", !ParseLayoutSetId("w4a4", &ls));
  Check("duplicate token refused", !ParseLayoutSetId("w4a4.g128+w4a4.g128", &ls));
  Check("leading-zero group refused", !ParseLayoutSetId("w4a4.g0128", &ls));
  Check("trellis+w4a4 refused (trellis is exclusive)",
        !ParseLayoutSetId("trellis.k4+w4a4.g128", &ls));
  Check("full set round-trips",
        ParseLayoutSetId("bf16+w4a16.g64+w4a4.g128+w8a16.g64", &ls) && ls.w4a4 && ls.w4a16 &&
            ls.w8a16 && ls.bf16 && LayoutSetId(ls) == "bf16+w4a16.g64+w4a4.g128+w8a16.g64");
}

// ---- 5. byte accounting ------------------------------------------------------------------------
void TestBytes() {
  std::printf("---- 5. byte accounting ----\n");
  const int N = 128, K = 256;
  const LayoutSet ls = W4a4Set();
  const uint64_t want =
      static_cast<uint64_t>(N) * K / 2 + static_cast<uint64_t>(N) * K / 128 * 4 + static_cast<uint64_t>(N) * 4;
  Check("LinearLayoutBytes == N*K/2 + N*K/128*4 + N*4 (the svh)", LinearLayoutBytes(N, K, ls) == want);
  ContainerWriter writer;
  PlanLinearLayouts(writer, "t", N, K, ls);
  Check("ContainerWriter plans exactly those bytes", writer.PlannedDataBytes() == want);
  Check("and exactly three tensors", writer.PlannedTensorCount() == 3);
}

// ---- 6. emission ------------------------------------------------------------------------------
void TestEmit() {
  std::printf("---- 6. emission through ContainerWriter ----\n");
  const int N = 128, K = 256;
  std::vector<float> w(static_cast<size_t>(N) * K);
  for (int i = 0; i < N * K; ++i) w[i] = static_cast<float>((i * 11) % 29 - 14) * 0.13f;
  const std::string path = TempPath("r4dx_test_w4a4_emit.r4dx");
  {
    ContainerWriter writer;
    PlanLinearLayouts(writer, "t", N, K, W4a4Set());
    writer.FinalizeHeader(path, nlohmann::json{{"r4dx_format_version", "1"}});
    EmitLinearLayouts(writer, "t", w, N, K, W4a4Set(), 3);
    writer.Finish();
  }
  const Container c = ReadContainer(path);
  std::vector<std::string> want = {"t.w4a4.wq", "t.w4a4.wsz", "t.w4a4.svh"};
  std::sort(want.begin(), want.end());
  std::vector<std::string> got;
  for (const auto& kv : c.tensors) got.push_back(kv.first);
  std::sort(got.begin(), got.end());
  Check("tensor set is exactly {.w4a4.wq, .w4a4.wsz, .w4a4.svh}", c.ok && got == want);
  if (!c.ok) return;
  // The output-side fold runs before the quantizer: with no rotation source svh = 1, and the
  // emitted svh is 1.0[N].
  std::vector<float> qp;
  FoldW4a4Rotation(w.data(), N, K, nullptr, qp, 3);
  std::vector<uint8_t> q, zero;
  std::vector<float> scale;
  QuantizeW4A4(qp.data(), N, K, 3, q, scale, zero);
  Check(".w4a4.wq == PackW4A4Nibbles(QuantizeW4A4(Fold(W))), N*K/8 dwords (N*K/2 bytes)",
        c.tensors.at("t.w4a4.wq") == Bytes(PackW4A4Nibbles(q, N, K, 3)) &&
            c.tensors.at("t.w4a4.wq").size() == static_cast<size_t>(N) * K / 2);
  Check(".w4a4.wsz == PackW4A4Scales, N*K/128 dwords",
        c.tensors.at("t.w4a4.wsz") == Bytes(PackW4A4Scales(scale, zero, N, K)) &&
            c.tensors.at("t.w4a4.wsz").size() == static_cast<size_t>(N) * K / 128 * 4);
  std::vector<float> ones(static_cast<size_t>(N), 1.0f);
  Check(".w4a4.svh == 1.0f[N] with no rotation source",
        c.tensors.at("t.w4a4.svh") == Bytes(EncodeFp32(ones)) &&
            c.tensors.at("t.w4a4.svh").size() == static_cast<size_t>(N) * 4);
  std::remove(path.c_str());

  // With a rotation source: the quantizer sees (1/128) * H_N(diag(1/svh) * W) and the svh tensor
  // is the source's, verbatim.
  {
    std::vector<float> svh(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) svh[n] = 0.5f + 0.125f * (n % 16);
    QuantOptions opts;
    opts.w4a4_svh = svh.data();
    const std::string path2 = TempPath("r4dx_test_w4a4_emit_rot.r4dx");
    {
      ContainerWriter writer;
      PlanLinearLayouts(writer, "t", N, K, W4a4Set());
      writer.FinalizeHeader(path2, nlohmann::json{{"r4dx_format_version", "1"}});
      EmitLinearLayouts(writer, "t", w, N, K, W4a4Set(), 3, opts);
      writer.Finish();
    }
    const Container c2 = ReadContainer(path2);
    std::vector<float> qp2;
    FoldW4a4Rotation(w.data(), N, K, svh.data(), qp2, 3);
    std::vector<uint8_t> q2, zero2;
    std::vector<float> scale2;
    QuantizeW4A4(qp2.data(), N, K, 3, q2, scale2, zero2);
    Check("rotated: .w4a4.wq == PackW4A4Nibbles(QuantizeW4A4(Fold(W, svh)))",
          c2.ok && c2.tensors.at("t.w4a4.wq") == Bytes(PackW4A4Nibbles(q2, N, K, 3)));
    Check("rotated: .w4a4.svh == the source's svh verbatim",
          c2.ok && c2.tensors.at("t.w4a4.svh") == Bytes(EncodeFp32(svh)));
    std::remove(path2.c_str());
  }
}

// ---- 7. LDLQ at group 128 ----------------------------------------------------------------------
//
// The Hessian path re-runs against the int4 grid: EmitLinearLayouts with opts.ldlq must round at
// group 128 (the w4a4 group) through QuantizeInt4AsymmetricLdlq, whose block width (128) the group
// divides exactly.
void TestLdlq() {
  std::printf("---- 7. LDLQ at group 128 ----\n");
  const int N = 128, K = 256, rows = 512;
  std::vector<float> X(static_cast<size_t>(rows) * K);
  for (int r = 0; r < rows; ++r) {
    X[static_cast<size_t>(r) * K] = static_cast<float>((r % 13) - 6);
    for (int k = 1; k < K; ++k)
      X[static_cast<size_t>(r) * K + k] += 0.8f * X[static_cast<size_t>(r) * K + k - 1];
  }
  std::vector<float> H(static_cast<size_t>(K) * K);
  for (int i = 0; i < K; ++i)
    for (int j = i; j < K; ++j) {
      double s = 0.0;
      for (int r = 0; r < rows; ++r)
        s += static_cast<double>(X[static_cast<size_t>(r) * K + i]) * X[static_cast<size_t>(r) * K + j];
      H[static_cast<size_t>(i) * K + j] = H[static_cast<size_t>(j) * K + i] =
          static_cast<float>(s / rows);
    }
  const LdlqFactor f = FactorHessian(H, K, 0.01f, 4);
  std::vector<float> w(static_cast<size_t>(N) * K);
  for (int i = 0; i < N * K; ++i) w[i] = static_cast<float>((i * 7) % 23 - 11) * 0.31f;
  const std::string path = TempPath("r4dx_test_w4a4_ldlq.r4dx");
  QuantOptions opts;
  opts.ldlq = &f;
  {
    ContainerWriter writer;
    PlanLinearLayouts(writer, "t", N, K, W4a4Set());
    writer.FinalizeHeader(path, nlohmann::json{{"r4dx_format_version", "1"}});
    EmitLinearLayouts(writer, "t", w, N, K, W4a4Set(), 3, opts);
    writer.Finish();
  }
  const Container c = ReadContainer(path);
  std::vector<float> qp;
  FoldW4a4Rotation(w.data(), N, K, nullptr, qp, 3);
  std::vector<uint8_t> q, zero;
  std::vector<float> scale;
  QuantizeInt4AsymmetricLdlq(qp.data(), N, K, kW4A4Group, f, 3, q, scale, zero);
  Check("LDLQ: .w4a4.wq == QuantizeInt4AsymmetricLdlq(group 128, folded W) packed",
        c.ok && c.tensors.count("t.w4a4.wq") &&
            c.tensors.at("t.w4a4.wq") == Bytes(PackW4A4Nibbles(q, N, K, 3)));
  Check("LDLQ: .w4a4.wsz == its scales packed at group 128",
        c.ok && c.tensors.count("t.w4a4.wsz") &&
            c.tensors.at("t.w4a4.wsz") == Bytes(PackW4A4Scales(scale, zero, N, K)));
  std::remove(path.c_str());
}

// ---- 8. refusals ------------------------------------------------------------------------------
void TestRefusals() {
  std::printf("---- 8. refusals ----\n");
  ContainerWriter writer;
  const std::string k96 = ThrowMessage([&] { PlanLinearLayouts(writer, "t", 128, 96, W4a4Set()); });
  Check("K=96 refused (K % 128)", Has(k96, "not divisible by 128"));
  const std::string n8 = ThrowMessage([&] { PlanLinearLayouts(writer, "t", 8, 128, W4a4Set()); });
  Check("N=8 refused (N % 128)", Has(n8, "not divisible by 128"));
  const std::string n32 = ThrowMessage([&] { PlanLinearLayouts(writer, "t", 32, 128, W4a4Set()); });
  Check("N=32 refused (N % 128)", Has(n32, "not divisible by 128"));
  const std::string fold_n =
      ThrowMessage([&] { std::vector<float> qp; FoldW4a4Rotation(std::vector<float>(32 * 128, 0.0f).data(), 32, 128, nullptr, qp, 1); });
  Check("FoldW4a4Rotation refuses N=32 (N % 128)", Has(fold_n, "not divisible by 128"));
  LayoutSet g64 = W4a4Set();
  g64.w4a4_group = 64;
  const std::string grp = ThrowMessage([&] { PlanLinearLayouts(writer, "t", 128, 128, g64); });
  Check("group 64 refused (w4a4's group is fixed at 128)", Has(grp, "fixed w4a4 group"));
  LayoutSet trellis = W4a4Set();
  trellis.trellis = true;
  trellis.trellis_bits = 4;
  const std::string tx = ThrowMessage([&] { PlanLinearLayouts(writer, "t", 128, 128, trellis); });
  Check("trellis next to w4a4 refused (trellis is exclusive)",
        Has(tx, "trellis layout only"));
  const std::string pack = ThrowMessage(
      [&] { PackW4A4Nibbles(std::vector<uint8_t>(16 * 48, 0), 16, 48, 1); });
  Check("PackW4A4Nibbles refuses K=48 (K % 32)", Has(pack, "not divisible by 32"));
}

// ---- 9. end-to-end math gate -------------------------------------------------------------------
//
// The gate that would have caught the K-side fold bug: simulate the kernel exactly as specified
// (plain activation x, Q' @ x, FWHT128_unnorm over the 128-output block, * svh) and compare
// against W @ x. (a) with the exact folded Q' this must be exact; (b) with Q' int4-quantized and
// dequantized through the packed nibble/scale inverse it must stay close (the old K-side fold
// gives relL2 ~1.4 here).
void Fwht128(float* v) {
  for (int h = 1; h < 128; h <<= 1)
    for (int i = 0; i < 128; i += h << 1)
      for (int j = 0; j < h; ++j) {
        const float a = v[i + j], b = v[i + j + h];
        v[i + j] = a + b;
        v[i + j + h] = a - b;
      }
}

std::vector<double> KernelSim(const std::vector<float>& qw, int N, int K,
                              const std::vector<float>& x, const std::vector<float>& svh) {
  std::vector<double> y(static_cast<size_t>(N), 0.0);
  for (int b = 0; b < N; b += 128) {
    double z[128] = {};
    for (int n = 0; n < 128; ++n)
      for (int k = 0; k < K; ++k)
        z[n] += static_cast<double>(qw[static_cast<size_t>(b + n) * K + k]) * x[k];
    float zf[128];
    for (int n = 0; n < 128; ++n) zf[n] = static_cast<float>(z[n]);
    Fwht128(zf);
    for (int n = 0; n < 128; ++n) y[b + n] = static_cast<double>(zf[n]) * svh[b + n];
  }
  return y;
}

double RelL2(const std::vector<double>& a, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / den);
}

void TestEndToEndMath() {
  std::printf("---- 9. end-to-end math (Fold -> kernel sim == W @ x) ----\n");
  const int N = 128, K = 256;
  uint32_t rng = 0x12345678u;
  auto nextf = [&] {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>((rng >> 8) & 0xFFFFFFu) / static_cast<float>(0x1000000u);  // [0,1)
  };
  std::vector<float> w(static_cast<size_t>(N) * K), x(static_cast<size_t>(K)),
      svh(static_cast<size_t>(N));
  for (float& v : w) v = (nextf() * 2.0f - 1.0f) * 0.5f;
  for (float& v : x) v = nextf() * 2.0f - 1.0f;
  for (int n = 0; n < N; ++n) svh[n] = 0.5f + nextf();  // 0.5..1.5, non-trivial
  std::vector<double> ref(static_cast<size_t>(N), 0.0);
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) ref[n] += static_cast<double>(w[static_cast<size_t>(n) * K + k]) * x[k];

  // (a) exact chain
  std::vector<float> qp;
  FoldW4a4Rotation(w.data(), N, K, svh.data(), qp, 3);
  const double rel_exact = RelL2(KernelSim(qp, N, K, x, svh), ref);
  std::printf("exact chain relL2 = %.3g\n", rel_exact);
  Check("exact: FWHT128(Q' @ x) * svh == W @ x (relL2 < 1e-4)", rel_exact < 1e-4);

  // (b) quantized chain, dequantized via the packed inverse
  std::vector<uint8_t> q, zero;
  std::vector<float> scale;
  QuantizeW4A4(qp.data(), N, K, 3, q, scale, zero);
  const std::vector<uint32_t> wq = PackW4A4Nibbles(q, N, K, 3);
  const std::vector<uint32_t> wsz = PackW4A4Scales(scale, zero, N, K);
  std::vector<float> wdq(static_cast<size_t>(N) * K, 0.0f);
  {  // inverse of PackW4A4Scales: (t, g, r) order, zp = zoff + 8
    std::vector<float> sc(static_cast<size_t>(N) * (K / 128));
    std::vector<int> zp(static_cast<size_t>(N) * (K / 128));
    size_t out = 0;
    for (int t = 0; t < N / 16; ++t)
      for (int g = 0; g < K / 128; ++g)
        for (int r = 0; r < 16; ++r, ++out) {
          const int row = t * 16 + r;
          const size_t gidx = static_cast<size_t>(row) * (K / 128) + g;
          sc[gidx] = r4dx::core::F16ToFloat(static_cast<uint16_t>(wsz[out] & 0xFFFFu));
          const float zoff = r4dx::core::F16ToFloat(static_cast<uint16_t>(wsz[out] >> 16));
          zp[gidx] = static_cast<int>(std::lround(zoff)) + 8;
        }
    // inverse of PackW4A4Nibbles: stored nibble = q ^ 8
    const int kblocks = K / 32;
    for (int t = 0; t < N / 16; ++t)
      for (int kb = 0; kb < kblocks; ++kb)
        for (int lh = 0; lh < 2; ++lh)
          for (int r = 0; r < 16; ++r) {
            const int row = t * 16 + r;
            const size_t base = (((static_cast<size_t>(t) * kblocks + kb) * 2 + lh) * 16 + r) * 2;
            for (int j = 0; j < 2; ++j)
              for (int n = 0; n < 8; ++n) {
                const int k = kb * 32 + lh * 16 + j * 8 + n;
                const uint32_t stored = (wq[base + j] >> (4 * n)) & 0xFu;
                const int qq = static_cast<int>(stored ^ 8u);
                const size_t gidx = static_cast<size_t>(row) * (K / 128) + k / 128;
                wdq[static_cast<size_t>(row) * K + k] = sc[gidx] * static_cast<float>(qq - zp[gidx]);
              }
          }
  }
  const double rel_quant = RelL2(KernelSim(wdq, N, K, x, svh), ref);
  std::printf("quantized chain relL2 = %.6f\n", rel_quant);
  Check("quantized: kernel-sim(dequant(Fold(W))) vs W @ x (relL2 < 0.2)", rel_quant < 0.2);
}

// ---- 10. the exe's --selftest (when r4dx-convert is built) -------------------------------------
#if defined(R4DX_CONVERT_EXE)
void TestExe(const std::string& fixtures) {
  std::printf("---- 10. r4dx-convert --selftest --layouts w4a4 ----\n");
  (void)fixtures;  // the shared fixture is [32,256]; w4a4 now requires N % 128, so generate our own
  const int N = 128, K = 256;
  const std::string input = TempPath("r4dx_test_w4a4_exe_input.safetensors");
  {
    std::vector<float> wf(static_cast<size_t>(N) * K);
    for (int i = 0; i < N * K; ++i) wf[i] = static_cast<float>((i * 11) % 29 - 14) * 0.13f;
    const std::vector<uint8_t> data = EncodeBf16(wf);
    const std::string header = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[128,256],\"data_offsets\":[0," +
                               std::to_string(data.size()) + "]}}";
    const uint64_t hlen = header.size();
    std::ofstream f(input, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    // safetensors header is 8-byte aligned in the reader's expectations only via data_offsets;
    // pad header to a multiple of 8 is not required (offsets are relative to data start).
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  }
  const std::string out = TempPath("r4dx_test_w4a4_exe.r4dx");
  const std::string log = TempPath("r4dx_test_w4a4_exe.log");
  const std::string cmd = std::string("\"") + R4DX_CONVERT_EXE + "\" --selftest --selftest-input \"" +
                          input + "\" --selftest-output \"" + out + "\" --layouts w4a4 --threads 3" +
                          " > \"" + log + "\" 2>&1";
  const int rc = std::system(cmd.c_str());
  Check("--selftest --layouts w4a4 exits 0", rc == 0);
  const Container c = ReadContainer(out);
  Check("emits selftest.w4a4.wq of N*K/8 dwords (N*K/2 bytes)",
        c.ok && c.tensors.count("selftest.w4a4.wq") &&
            c.tensors.at("selftest.w4a4.wq").size() == static_cast<size_t>(N) * K / 2);
  Check("emits selftest.w4a4.wsz of N*K/128 dwords",
        c.ok && c.tensors.count("selftest.w4a4.wsz") &&
            c.tensors.at("selftest.w4a4.wsz").size() == static_cast<size_t>(N) * K / 128 * 4);
  Check("__metadata__.quant.w4a4 records group 128",
        c.ok && c.header.contains("__metadata__") &&
            c.header.at("__metadata__").at("quant").at("w4a4").at("group") == 128);
  std::remove(out.c_str());
  std::remove(log.c_str());
  std::remove(input.c_str());
}
#endif

}  // namespace

int main(int argc, char** argv) {
  TestQuantizerGrid();
  TestNibbleMap();
  TestWszEncoding();
  TestLayoutSetIds();
  TestBytes();
  TestEmit();
  TestLdlq();
  TestRefusals();
  TestEndToEndMath();
#if defined(R4DX_CONVERT_EXE) && defined(R4DX_CONVERT_FIXTURES_DIR)
  TestExe(R4DX_CONVERT_FIXTURES_DIR);
#endif
  if (g_failures != 0) {
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
  }
  std::printf("all w4a4 checks passed\n");
  return 0;
}