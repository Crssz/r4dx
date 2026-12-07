// tests/kernels/test_iqr_gemm.cpp -- the IQR kernels (include/r4dx/kernels/iqr_gemm.h, docs/qwen4moe-iqr.md):
//   * r4dx_iqr_rot128_{bf16,f32}: bit-exact against the CPU butterfly (same stage order, f32);
//   * r4dx_iqrmad_gemv: within 2 bf16 ulp + 1e-5 sum|a w| of an fp64 GEMV of the decoded weight;
//   * r4dx_iqrmad_moe_decode: per pair bit-identical to the gemv; ids -1 / >= n_experts and a null expert leave C;
//   * r4dx_iqrmad_moe_prefill: within tolerance of fp64 over f16-RTZ activations; a null expert's rows untouched;
//   * r4dx_iqr_bf16_moe_prefill: within tolerance of fp64 (exact bf16 products); a null expert's rows untouched;
//   * r4dx_iqr_w8_moe_prefill: the same, over w8a16_ref's packed codes / scales (group 128);
// at the Qwen4-35B-A3B expert shapes (gate_up [1024, 2048], down [2048, 512]) and the TP2 rank's ([512, 2048],
// [2048, 256]), plus K = 128 (a 32-thread GEMV block). GPU test, HIP device 1.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/iqr_gemm.h"
#include "w8a16_ref.hpp"

using namespace r4dx::core;

namespace {

bool g_ok = true;
void Check(bool c, const std::string& what) {
  std::printf("%-100s %s\n", what.c_str(), c ? "ok" : "FAIL");
  std::fflush(stdout);
  g_ok = g_ok && c;
}
int64_t P(const void* p) { return reinterpret_cast<int64_t>(p); }

float Bf(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t ToBf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
// bf16 -> f16 RTZ -> f32 (the prefill kernel's A conversion), normals only (the test's activations are |x| > 2^-14).
float F16Rtz(float x) {
  if (x == 0.f) return 0.f;
  int e;
  const double m = std::frexp(static_cast<double>(x), &e);  // x = m 2^e, |m| in [0.5, 1)
  const double q = std::trunc(m * 2048.0) / 2048.0;         // 11 significant bits
  return static_cast<float>(std::ldexp(q, e));
}

int Lut(uint32_t st) {
  const uint32_t h = (st * 0xB5297Bu + 0x2545F491u) & 0x3F3F3F3Fu;
  return static_cast<int>((h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)) - 126;
}

struct Weight {
  int N = 0, K = 0;
  std::vector<uint32_t> codes;  // units [N/128][K/128][16][32][4]
  std::vector<float> rs, cf;
  std::vector<float> dense;     // decoded [N, K]
  DeviceBuffer<uint32_t> codes_d;
  DeviceBuffer<float> rs_d, cf_d;
};

void MakeWeight(Weight& w, int N, int K, std::mt19937& rng) {
  w.N = N, w.K = K;
  w.codes.resize(static_cast<size_t>(N) * K / 8);
  for (auto& c : w.codes) c = rng();
  std::uniform_real_distribution<float> ur(2e-4f, 2e-3f), uc(0.5f, 2.f);
  w.rs.resize(N);
  for (auto& v : w.rs) v = ur(rng);
  w.cf.resize(K / 128);
  for (auto& v : w.cf) v = uc(rng);
  w.dense.assign(static_cast<size_t>(N) * K, 0.f);
  const int nkb = K / 128;
  for (int run = 0; run < N / 128; run++)
    for (int kb = 0; kb < nkb; kb++) {
      const uint32_t* u = w.codes.data() + (static_cast<size_t>(run) * nkb + kb) * 2048;
      for (int ch = 0; ch < 16; ch++)
        for (int l = 0; l < 32; l++)
          for (int q = 0; q < 4; q++) {
            const uint64_t cur = u[(ch * 32 + l) * 4 + q], prev = u[(((ch + 15) & 15) * 32 + l) * 4 + q];
            const uint64_t pair = (prev << 32) | cur;
            for (int i = 0; i < 8; i++) {
              const uint32_t st = static_cast<uint32_t>((pair >> (4 * (7 - i))) & 0xFFFF);
              const int n = run * 128 + ch * 8 + i, k = kb * 128 + 4 * l + q;
              w.dense[static_cast<size_t>(n) * K + k] = static_cast<float>(Lut(st)) * w.rs[n] * w.cf[kb];
            }
          }
    }
  w.codes_d = DeviceBuffer<uint32_t>(w.codes.size());
  w.codes_d.CopyFromHost(w.codes);
  w.rs_d = DeviceBuffer<float>(w.rs.size());
  w.rs_d.CopyFromHost(w.rs);
  w.cf_d = DeviceBuffer<float>(w.cf.size());
  w.cf_d.CopyFromHost(w.cf);
}

// fp64 row dot and sum|a w|
void Ref(const Weight& w, const float* a, int n, double& dot, double& mag) {
  dot = 0, mag = 0;
  const float* row = w.dense.data() + static_cast<size_t>(n) * w.K;
  for (int k = 0; k < w.K; k++) {
    dot += static_cast<double>(a[k]) * row[k];
    mag += std::fabs(static_cast<double>(a[k]) * row[k]);
  }
}
bool Close(uint16_t got, double dot, double mag) {
  const double g = Bf(got);
  const double ulp = std::ldexp(1.0, std::ilogb(std::fabs(dot) + 1e-30) - 7);
  return std::fabs(g - dot) <= 2 * ulp + 1e-5 * mag;
}

void TestRot(std::mt19937& rng) {
  const int M = 5, K = 512;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = ToBf(nd(rng) * 3.f);
  std::vector<float> ref(x.size());
  for (size_t i = 0; i < x.size(); i++) ref[i] = Bf(x[i]);
  for (int m = 0; m < M; m++)
    for (int b = 0; b < K / 128; b++) {
      float* v = ref.data() + static_cast<size_t>(m) * K + b * 128;
      for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i++)
          if (!(i & h)) {
            const float a = v[i], c = v[i + h];
            v[i] = a + c, v[i + h] = a - c;
          }
    }
  DeviceBuffer<uint16_t> x_d(x.size()), yb_d(x.size());
  DeviceBuffer<float> yf_d(x.size());
  x_d.CopyFromHost(x);
  r4dx_iqr_rot128_bf16(P(x_d.data()), P(yb_d.data()), M, K, 0);
  r4dx_iqr_rot128_f32(P(x_d.data()), P(yf_d.data()), M, K, 0);
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  const auto yb = yb_d.CopyToHost();
  const auto yf = yf_d.CopyToHost();
  bool eb = true, ef = true;
  for (size_t i = 0; i < x.size(); i++) {
    eb = eb && yb[i] == ToBf(ref[i]);
    ef = ef && std::memcmp(&yf[i], &ref[i], 4) == 0;
  }
  Check(ef, "rot128 f32 bit-exact vs CPU butterfly [5, 512]");
  Check(eb, "rot128 bf16 bit-exact vs CPU butterfly (RNE) [5, 512]");
}

void TestDecode(std::mt19937& rng, int N, int K) {
  const int E = 4;
  std::vector<Weight> w(E);
  for (int e = 0; e < E; e++) MakeWeight(w[e], N, K, rng);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int T = 3, topk = 4, pairs = T * topk;
  std::vector<float> a(static_cast<size_t>(T) * K);
  for (auto& v : a) v = nd(rng);
  const std::vector<int32_t> ids = {0, 1, 2, 3, 2, -1, 1, 0, 3, 7, 2, 1};  // -1, 7 skipped; expert 3 nulled below
  DeviceBuffer<float> a_d(a.size());
  a_d.CopyFromHost(a);
  // dense gemv, per (token, expert) -> reference values
  bool close = true;
  std::vector<std::vector<uint16_t>> gemv(pairs);
  DeviceBuffer<uint16_t> c1(N);
  for (int p = 0; p < pairs; p++) {
    const int e = ids[p];
    if (e < 0 || e >= E) continue;
    r4dx_iqrmad_gemv(P(a_d.data() + static_cast<size_t>(p / topk) * K), P(w[e].codes_d.data()), P(w[e].rs_d.data()),
                     P(w[e].cf_d.data()), P(c1.data()), K, N, 0);
    R4DX_HIP_CHECK(hipDeviceSynchronize());
    gemv[p] = c1.CopyToHost();
    for (int n = 0; n < N; n++) {
      double dot, mag;
      Ref(w[e], a.data() + static_cast<size_t>(p / topk) * K, n, dot, mag);
      close = close && Close(gemv[p][n], dot, mag);
    }
  }
  const std::string shp = " [" + std::to_string(N) + ", " + std::to_string(K) + "]";
  Check(close, "iqrmad gemv within 2 ulp + 1e-5 sum|aw| of fp64" + shp);

  std::vector<uint64_t> cp(E), rp(E), fp(E);
  for (int e = 0; e < E; e++) {
    cp[e] = e == 3 ? 0 : static_cast<uint64_t>(P(w[e].codes_d.data()));
    rp[e] = static_cast<uint64_t>(P(w[e].rs_d.data()));
    fp[e] = static_cast<uint64_t>(P(w[e].cf_d.data()));
  }
  DeviceBuffer<uint64_t> cp_d(E), rp_d(E), fp_d(E);
  cp_d.CopyFromHost(cp), rp_d.CopyFromHost(rp), fp_d.CopyFromHost(fp);
  DeviceBuffer<int32_t> ids_d(pairs);
  ids_d.CopyFromHost(ids);
  std::vector<uint16_t> sentinel(static_cast<size_t>(pairs) * N, 0x7FC1);
  DeviceBuffer<uint16_t> c_d(sentinel.size());
  c_d.CopyFromHost(sentinel);
  r4dx_iqrmad_moe_decode(P(a_d.data()), P(cp_d.data()), P(rp_d.data()), P(fp_d.data()), P(ids_d.data()), P(c_d.data()),
                         pairs, topk, E, K, N, 0);
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  const auto c = c_d.CopyToHost();
  bool same = true, untouched = true;
  for (int p = 0; p < pairs; p++) {
    const int e = ids[p];
    const bool live = e >= 0 && e < E && e != 3;
    for (int n = 0; n < N; n++) {
      const uint16_t v = c[static_cast<size_t>(p) * N + n];
      if (live) same = same && v == gemv[p][n];
      else untouched = untouched && v == 0x7FC1;
    }
  }
  Check(same, "iqrmad moe_decode == gemv per pair (bit-exact)" + shp);
  Check(untouched, "iqrmad moe_decode leaves ids -1 / >= E / null expert untouched" + shp);
}

void TestPrefill(std::mt19937& rng, int N, int K) {
  const int E = 5;
  std::vector<Weight> w(E);
  for (int e = 0; e < E; e++) MakeWeight(w[e], N, K, rng);
  const std::vector<int> counts = {5, 0, 150, 16, 70};  // expert 3 null; 150 = 64 + 64 + 22 (tiles, partial subtile)
  std::vector<int32_t> off(E + 1, 0);
  for (int e = 0; e < E; e++) off[e + 1] = off[e] + counts[e];
  const int pairs = off[E];
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> a(static_cast<size_t>(pairs) * K);
  for (auto& v : a) {
    float f = nd(rng) * 4.f;
    if (std::fabs(f) < 1e-3f) f = 1e-3f;
    v = ToBf(f);
  }
  std::vector<uint64_t> cp(E), rp(E), fp(E);
  for (int e = 0; e < E; e++) {
    cp[e] = e == 3 ? 0 : static_cast<uint64_t>(P(w[e].codes_d.data()));
    rp[e] = static_cast<uint64_t>(P(w[e].rs_d.data()));
    fp[e] = static_cast<uint64_t>(P(w[e].cf_d.data()));
  }
  DeviceBuffer<uint64_t> cp_d(E), rp_d(E), fp_d(E);
  cp_d.CopyFromHost(cp), rp_d.CopyFromHost(rp), fp_d.CopyFromHost(fp);
  DeviceBuffer<int32_t> off_d(E + 1);
  off_d.CopyFromHost(off);
  DeviceBuffer<uint16_t> a_d(a.size());
  a_d.CopyFromHost(a);
  std::vector<uint16_t> sentinel(static_cast<size_t>(pairs) * N, 0x7FC1);
  DeviceBuffer<uint16_t> c_d(sentinel.size());
  c_d.CopyFromHost(sentinel);
  r4dx_iqrmad_moe_prefill(P(a_d.data()), P(cp_d.data()), P(rp_d.data()), P(fp_d.data()), P(off_d.data()),
                          P(c_d.data()), pairs, E, K, N, 0);
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  const auto c = c_d.CopyToHost();
  bool close = true, untouched = true;
  int worst_row = -1;
  std::vector<float> ar(K);
  for (int e = 0; e < E; e++)
    for (int r = off[e]; r < off[e + 1]; r++) {
      for (int k = 0; k < K; k++) ar[k] = F16Rtz(Bf(a[static_cast<size_t>(r) * K + k]));
      for (int n = 0; n < N; n++) {
        const uint16_t v = c[static_cast<size_t>(r) * N + n];
        if (e == 3) {
          untouched = untouched && v == 0x7FC1;
          continue;
        }
        double dot, mag;
        Ref(w[e], ar.data(), n, dot, mag);
        if (!Close(v, dot, mag)) {
          close = false;
          worst_row = r;
        }
      }
    }
  const std::string shp = " [" + std::to_string(N) + ", " + std::to_string(K) + "]";
  Check(close, "iqrmad moe_prefill within 2 ulp + 1e-5 sum|aw| of fp64 (f16-RTZ A)" + shp +
                   (worst_row >= 0 ? " first bad row " + std::to_string(worst_row) : ""));
  Check(untouched, "iqrmad moe_prefill leaves a null expert's rows untouched" + shp);
}


void TestPrefillBf16(std::mt19937& rng, int N, int K) {
  const int E = 4;
  const std::vector<int> counts = {70, 3, 0, 129};  // expert 1 null (a non-outlier expert)
  std::vector<int32_t> off(E + 1, 0);
  for (int e = 0; e < E; e++) off[e + 1] = off[e] + counts[e];
  const int pairs = off[E];
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<std::vector<uint16_t>> w(E, std::vector<uint16_t>(static_cast<size_t>(N) * K));
  std::vector<DeviceBuffer<uint16_t>> w_d;
  std::vector<uint64_t> wp(E);
  for (int e = 0; e < E; e++) {
    for (auto& v : w[e]) v = ToBf(nd(rng) * 0.02f);
    w_d.emplace_back(w[e].size());
    w_d.back().CopyFromHost(w[e]);
    wp[e] = e == 1 ? 0 : static_cast<uint64_t>(P(w_d.back().data()));
  }
  std::vector<uint16_t> a(static_cast<size_t>(pairs) * K);
  for (auto& v : a) v = ToBf(nd(rng) * 4.f);
  DeviceBuffer<uint64_t> wp_d(E);
  wp_d.CopyFromHost(wp);
  DeviceBuffer<int32_t> off_d(E + 1);
  off_d.CopyFromHost(off);
  DeviceBuffer<uint16_t> a_d(a.size());
  a_d.CopyFromHost(a);
  std::vector<uint16_t> sentinel(static_cast<size_t>(pairs) * N, 0x7FC1);
  DeviceBuffer<uint16_t> c_d(sentinel.size());
  c_d.CopyFromHost(sentinel);
  r4dx_iqr_bf16_moe_prefill(P(a_d.data()), P(wp_d.data()), P(off_d.data()), P(c_d.data()), pairs, E, K, N, 0);
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  const auto c = c_d.CopyToHost();
  bool close = true, untouched = true;
  for (int e = 0; e < E; e++)
    for (int r = off[e]; r < off[e + 1]; r++)
      for (int n = 0; n < N; n++) {
        const uint16_t v = c[static_cast<size_t>(r) * N + n];
        if (e == 1) {
          untouched = untouched && v == 0x7FC1;
          continue;
        }
        double dot = 0, mag = 0;
        for (int k = 0; k < K; k++) {
          const double p = static_cast<double>(Bf(a[static_cast<size_t>(r) * K + k])) * Bf(w[e][static_cast<size_t>(n) * K + k]);
          dot += p, mag += std::fabs(p);
        }
        close = close && Close(v, dot, mag);
      }
  const std::string shp = " [" + std::to_string(N) + ", " + std::to_string(K) + "]";
  Check(close, "iqr bf16 moe_prefill within 2 ulp + 1e-5 sum|aw| of fp64" + shp);
  Check(untouched, "iqr bf16 moe_prefill leaves a null expert's rows untouched" + shp);
}
void TestPrefillW8(std::mt19937& rng, int N, int K) {
  const int E = 4;
  const std::vector<int> counts = {129, 0, 7, 64};  // expert 2 null
  std::vector<int32_t> off(E + 1, 0);
  for (int e = 0; e < E; e++) off[e + 1] = off[e] + counts[e];
  const int pairs = off[E];
  const int ng = K / 128;
  std::uniform_int_distribution<int> uq(-127, 127), um(0, 1023);
  std::vector<std::vector<int8_t>> q(E, std::vector<int8_t>(static_cast<size_t>(N) * K));
  std::vector<std::vector<uint16_t>> s(E, std::vector<uint16_t>(static_cast<size_t>(N) * ng));
  std::vector<DeviceBuffer<uint8_t>> wq_d;
  std::vector<DeviceBuffer<uint16_t>> ws_d;
  std::vector<uint64_t> qp(E), sp(E);
  for (int e = 0; e < E; e++) {
    for (auto& v : q[e]) v = static_cast<int8_t>(uq(rng));
    for (auto& v : s[e]) v = static_cast<uint16_t>(0x1C00 + um(rng));  // f16 in [2^-8, 2^-7): x 2^-12 -> ~1e-6
    const auto pq = w8a16_ref::PackWq(q[e], N, K);
    const auto ps = w8a16_ref::PackWs(s[e], N, K, 128);
    wq_d.emplace_back(pq.size());
    wq_d.back().CopyFromHost(pq);
    ws_d.emplace_back(ps.size());
    ws_d.back().CopyFromHost(ps);
    qp[e] = e == 2 ? 0 : static_cast<uint64_t>(P(wq_d.back().data()));
    sp[e] = static_cast<uint64_t>(P(ws_d.back().data()));
  }
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> a(static_cast<size_t>(pairs) * K);
  for (auto& v : a) v = ToBf(nd(rng) * 4.f);
  DeviceBuffer<uint64_t> qp_d(E), sp_d(E);
  qp_d.CopyFromHost(qp), sp_d.CopyFromHost(sp);
  DeviceBuffer<int32_t> off_d(E + 1);
  off_d.CopyFromHost(off);
  DeviceBuffer<uint16_t> a_d(a.size());
  a_d.CopyFromHost(a);
  std::vector<uint16_t> sentinel(static_cast<size_t>(pairs) * N, 0x7FC1);
  DeviceBuffer<uint16_t> c_d(sentinel.size());
  c_d.CopyFromHost(sentinel);
  r4dx_iqr_w8_moe_prefill(P(a_d.data()), P(qp_d.data()), P(sp_d.data()), P(off_d.data()), P(c_d.data()), pairs, E, K, N, 0);
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  const auto c = c_d.CopyToHost();
  bool close = true, untouched = true;
  for (int e = 0; e < E; e++)
    for (int r = off[e]; r < off[e + 1]; r++)
      for (int n = 0; n < N; n++) {
        const uint16_t v = c[static_cast<size_t>(r) * N + n];
        if (e == 2) {
          untouched = untouched && v == 0x7FC1;
          continue;
        }
        double dot = 0, mag = 0;
        for (int k = 0; k < K; k++) {
          const double w = static_cast<double>(q[e][static_cast<size_t>(n) * K + k]) *
                           w8a16_ref::F16ToFloat(s[e][static_cast<size_t>(n) * ng + k / 128]) / 4096.0;
          const double p = static_cast<double>(Bf(a[static_cast<size_t>(r) * K + k])) * w;
          dot += p, mag += std::fabs(p);
        }
        close = close && Close(v, dot, mag);
      }
  const std::string shp = " [" + std::to_string(N) + ", " + std::to_string(K) + "]";
  Check(close, "iqr w8 moe_prefill within 2 ulp + 1e-5 sum|aw| of fp64" + shp);
  Check(untouched, "iqr w8 moe_prefill leaves a null expert's rows untouched" + shp);
}
// The dense entry point over the same packing: M = 200 (3 full 64-row tiles + 8), N = 1040 (N % 128 != 0).
void TestDenseW8(std::mt19937& rng, int M, int N, int K) {
  const int ng = K / 128;
  std::uniform_int_distribution<int> uq(-127, 127), um(0, 1023);
  std::vector<int8_t> q(static_cast<size_t>(N) * K);
  std::vector<uint16_t> s(static_cast<size_t>(N) * ng);
  for (auto& v : q) v = static_cast<int8_t>(uq(rng));
  for (auto& v : s) v = static_cast<uint16_t>(0x1C00 + um(rng));
  const auto pq = w8a16_ref::PackWq(q, N, K);
  const auto ps = w8a16_ref::PackWs(s, N, K, 128);
  DeviceBuffer<uint8_t> wq_d(pq.size());
  wq_d.CopyFromHost(pq);
  DeviceBuffer<uint16_t> ws_d(ps.size());
  ws_d.CopyFromHost(ps);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> a(static_cast<size_t>(M) * K);
  for (auto& v : a) v = ToBf(nd(rng) * 4.f);
  DeviceBuffer<uint16_t> a_d(a.size()), c_d(static_cast<size_t>(M) * N);
  a_d.CopyFromHost(a);
  r4dx_iqr_w8_gemm(P(a_d.data()), P(wq_d.data()), P(ws_d.data()), P(c_d.data()), M, K, N, 0);
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  const auto c = c_d.CopyToHost();
  bool close = true;
  for (int r = 0; r < M; r++)
    for (int n = 0; n < N; n++) {
      double dot = 0, mag = 0;
      for (int k = 0; k < K; k++) {
        const double p = static_cast<double>(Bf(a[static_cast<size_t>(r) * K + k])) * q[static_cast<size_t>(n) * K + k] *
                         w8a16_ref::F16ToFloat(s[static_cast<size_t>(n) * ng + k / 128]) / 4096.0;
        dot += p, mag += std::fabs(p);
      }
      close = close && Close(c[static_cast<size_t>(r) * N + n], dot, mag);
    }
  Check(close, "iqr w8 dense gemm within 2 ulp + 1e-5 sum|aw| of fp64 [M " + std::to_string(M) + ", N " +
                   std::to_string(N) + ", K " + std::to_string(K) + "]");
}
}  // namespace

int main() {
  std::mt19937 rng(20261207);
  TestRot(rng);
  TestDecode(rng, 1024, 2048);
  TestDecode(rng, 2048, 512);
  TestDecode(rng, 512, 2048);  // TP2 rank shapes: gate_up [512, 2048], down [2048, 256]; K = 128 the smallest
  TestDecode(rng, 2048, 256);
  TestDecode(rng, 256, 128);
  TestPrefill(rng, 1024, 2048);
  TestPrefill(rng, 2048, 512);
  TestPrefill(rng, 512, 2048);
  TestPrefill(rng, 2048, 256);
  TestPrefillBf16(rng, 512, 2048);
  TestPrefillBf16(rng, 2048, 256);
  TestPrefillW8(rng, 512, 2048);
  TestPrefillW8(rng, 2048, 256);
  TestPrefillW8(rng, 1024, 2048);
  TestDenseW8(rng, 200, 1040, 512);
  TestDenseW8(rng, 65, 256, 2048);
  std::printf("%s\n", g_ok ? "ALL OK" : "FAILED");
  return g_ok ? 0 : 1;
}
