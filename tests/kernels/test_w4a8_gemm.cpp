// tests/kernels/test_w4a8_gemm.cpp -- GPU unit test for r4d_w4a8_quant_act_bf16 and
// r4d_gemm_w4a8_nt_m64[_g] against both an exact CPU int8-quantized reference and the existing
// r4d_gemm_w4a16_nt_m64_g GPU kernel on the same packed Wq + Wsz weights.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4d.h"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"
#include "r4dx/kernels/kernels.h"
#include "r4dx/model/attention/attn_kernels.h"
#include "r4dx_convert/quant_int4.hpp"

using namespace r4dx::core;

namespace {

int g_checks = 0;
int g_fails = 0;

void Check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) ++g_fails;
  std::printf("%-96s %s\n", msg.c_str(), ok ? "ok" : "FAIL");
  std::fflush(stdout);
}

struct RelL2 {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

RelL2 CompareBf16(const std::vector<uint16_t>& got, const std::vector<float>& ref) {
  double num = 0.0, den = 0.0, max_abs = 0.0;
  const size_t n = std::min(got.size(), ref.size());
  for (size_t i = 0; i < n; ++i) {
    const double g = static_cast<double>(Bf16ToFloat(got[i]));
    const double r = static_cast<double>(ref[i]);
    const double d = g - r;
    num += d * d;
    den += r * r;
    if (std::abs(d) > max_abs) max_abs = std::abs(d);
  }
  return {std::sqrt(num / std::max(den, 1e-30)), max_abs};
}

RelL2 CompareBf16Pair(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
  std::vector<float> rf(ref.size());
  for (size_t i = 0; i < ref.size(); ++i) rf[i] = Bf16ToFloat(ref[i]);
  return CompareBf16(got, rf);
}

// Exact CPU reference matching r4d_w4a8_quant_act_bf16 + r4d_gemm_w4a8_nt_m64_g.
void QuantizeActCpu(const std::vector<uint16_t>& x_bf16, int M, int K, int G,
                    std::vector<int8_t>& a8, std::vector<float>& sa_eff,
                    std::vector<float>& asum) {
  const int groups = K / G;
  a8.assign(static_cast<size_t>(M) * K, 0);
  sa_eff.assign(static_cast<size_t>(groups) * M, 0.0f);
  asum.assign(static_cast<size_t>(groups) * M, 0.0f);

  for (int m = 0; m < M; ++m) {
    for (int g = 0; g < groups; ++g) {
      float maxabs = 0.0f;
      float sum = 0.0f;
      for (int i = 0; i < G; ++i) {
        const float v = Bf16ToFloat(x_bf16[static_cast<size_t>(m) * K + g * G + i]);
        maxabs = std::max(maxabs, std::abs(v));
        sum += v;
      }
      const float inv_s = maxabs > 0.0f ? (127.0f / maxabs) : 0.0f;
      sa_eff[static_cast<size_t>(g) * M + m] = (maxabs / 127.0f) * 0.0625f;
      asum[static_cast<size_t>(g) * M + m] = sum;
      for (int i = 0; i < G; ++i) {
        const int k = g * G + i;
        const float v = Bf16ToFloat(x_bf16[static_cast<size_t>(m) * K + k]);
        int q = static_cast<int>(std::rint(v * inv_s));
        q = std::max(-127, std::min(127, q));
        a8[static_cast<size_t>(m) * K + k] = static_cast<int8_t>(q);
      }
    }
  }
}

void GemmRefCpu(const std::vector<int8_t>& a8, const std::vector<float>& sa_eff,
                const std::vector<float>& asum, const std::vector<uint8_t>& q_off,
                const std::vector<float>& scale_f32, const std::vector<uint8_t>& zero, int M,
                int K, int N, int G, const std::vector<int>& sample_cols,
                std::vector<float>& out) {
  const int groups = K / G;
  out.assign(static_cast<size_t>(M) * sample_cols.size(), 0.0f);
  for (int m = 0; m < M; ++m) {
    for (size_t si = 0; si < sample_cols.size(); ++si) {
      const int n = sample_cols[si];
      float acc = 0.0f;
      for (int g = 0; g < groups; ++g) {
        const size_t w_gidx = static_cast<size_t>(n) * groups + g;
        const float sc_w = F16ToFloat(FloatToF16(scale_f32[w_gidx]));
        const float z8 = 8.0f - static_cast<float>(zero[w_gidx]);
        const float sc_z = sc_w * z8;
        int32_t dot = 0;
        const int k0 = g * G;
        for (int i = 0; i < G; ++i) {
          const int32_t a = a8[static_cast<size_t>(m) * K + k0 + i];
          const int32_t b =
              16 * (static_cast<int32_t>(q_off[static_cast<size_t>(n) * K + k0 + i]) - 8);
          dot += a * b;
        }
        const float s_eff = sa_eff[static_cast<size_t>(g) * M + m];
        const float s_sum = asum[static_cast<size_t>(g) * M + m];
        acc = std::fmaf(static_cast<float>(dot) * s_eff, sc_w,
                        std::fmaf(s_sum, sc_z, acc));
      }
      out[static_cast<size_t>(m) * sample_cols.size() + si] = acc;
    }
  }
}

struct Geo {
  int WV, SK, MB, NPW, NT;
};

bool LegalGeo(const Geo& g, int K, int G) {
  const int kdiv = std::max(G, 64);
  const int smem = g.WV * g.NPW * g.SK * 256 * 4;
  return g.WV >= 1 && g.SK >= 1 && K % (g.SK * kdiv) == 0 && g.WV * g.SK * 32 <= 1024 &&
         g.MB >= 1 && g.MB <= 4 && (g.NPW == 1 || g.NPW == 2 || g.NPW == 4) &&
         smem <= 64 * 1024;
}

std::string GeoStr(const Geo& g) {
  return "WV" + std::to_string(g.WV) + " SK" + std::to_string(g.SK) + " MB" +
         std::to_string(g.MB) + " NPW" + std::to_string(g.NPW) + " NT" + std::to_string(g.NT);
}

struct WeightFixture {
  int N = 0;
  int K = 0;
  int G = 0;
  std::vector<uint8_t> q_off;
  std::vector<float> scale;
  std::vector<uint8_t> zero;
  DeviceBuffer<uint32_t> d_wq;
  DeviceBuffer<uint32_t> d_wsz;
};

WeightFixture MakeWeights(int N, int K, int G, bool symmetric, uint32_t seed) {
  WeightFixture wf;
  wf.N = N;
  wf.K = K;
  wf.G = G;
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  std::vector<float> w_f32(static_cast<size_t>(N) * K);
  for (auto& v : w_f32) v = dist(rng);

  if (symmetric) {
    const int groups = K / G;
    wf.q_off.resize(static_cast<size_t>(N) * K);
    wf.scale.resize(static_cast<size_t>(N) * groups);
    wf.zero.assign(static_cast<size_t>(N) * groups, 8);
    for (int n = 0; n < N; ++n) {
      for (int g = 0; g < groups; ++g) {
        float maxabs = 0.0f;
        for (int i = 0; i < G; ++i)
          maxabs = std::max(maxabs, std::abs(w_f32[static_cast<size_t>(n) * K + g * G + i]));
        const float s = std::max(maxabs / 7.0f, 1e-6f);
        wf.scale[static_cast<size_t>(n) * groups + g] = s;
        for (int i = 0; i < G; ++i) {
          const float v = w_f32[static_cast<size_t>(n) * K + g * G + i];
          const int q = r4dx_convert::ClampInt(
              r4dx_convert::RoundHalfAwayFromZero(v / s) + 8, 1, 15);
          wf.q_off[static_cast<size_t>(n) * K + g * G + i] = static_cast<uint8_t>(q);
        }
      }
    }
  } else {
    r4dx_convert::QuantizeInt4Asymmetric(w_f32.data(), N, K, G, /*nthreads=*/8, wf.q_off, wf.scale,
                                         wf.zero);
  }

  auto wq_h = r4dx_convert::PackW4Nibbles(wf.q_off, N, K, /*nthreads=*/8);
  auto wsz_h = r4dx_convert::PackW4A16Scales(wf.scale, wf.zero, N, K, G);
  wf.d_wq = DeviceBuffer<uint32_t>(wq_h.size());
  wf.d_wsz = DeviceBuffer<uint32_t>(wsz_h.size());
  wf.d_wq.CopyFromHost(wq_h.data(), wq_h.size());
  wf.d_wsz.CopyFromHost(wsz_h.data(), wsz_h.size());
  return wf;
}

void RunCase(const WeightFixture& wf, const std::vector<uint16_t>& x_bf16, int M, const Geo& geo,
             const std::vector<int>& sample_cols, hipStream_t stream,
             bool check_cpu_ref, bool zero_row_test = false) {
  const int N = wf.N, K = wf.K, G = wf.G;
  if (!LegalGeo(geo, K, G)) return;
  const int M_pad = ((M + 15) / 16) * 16;

  std::vector<uint16_t> x_f16(static_cast<size_t>(M) * K);
  for (size_t i = 0; i < x_f16.size(); ++i) x_f16[i] = FloatToF16(Bf16ToFloat(x_bf16[i]));

  DeviceBuffer<uint16_t> d_x_bf16(x_bf16.size());
  DeviceBuffer<uint16_t> d_x_f16(x_f16.size());
  DeviceBuffer<int8_t> d_a8(static_cast<size_t>(M_pad) * K);
  DeviceBuffer<float> d_sa(static_cast<size_t>(K / G) * M_pad * 2);
  DeviceBuffer<uint16_t> d_c8(static_cast<size_t>(M) * N);
  DeviceBuffer<uint16_t> d_c16(static_cast<size_t>(M) * N);
  d_x_bf16.CopyFromHost(x_bf16.data(), x_bf16.size());
  d_x_f16.CopyFromHost(x_f16.data(), x_f16.size());

  r4d::W4a8QuantActBf16(G, d_x_bf16.data(), d_a8.data(), d_sa.data(), M, K, stream);
  r4d::GemmW4a8NtM64G(G, d_a8.data(), d_sa.data(), wf.d_wq.data(), wf.d_wsz.data(), d_c8.data(), M,
                      K, N, geo.WV, geo.SK, geo.MB, geo.NPW, geo.NT, stream);
  const bool has_w16 = r4d_gemm_w4a16_nt_m64_has_group(G) != 0;
  std::vector<uint16_t> h_c8(static_cast<size_t>(M) * N);
  bool ok = true;
  std::string detail;
  if (has_w16) {
    // r4d_gemm_w4a16_nt_m64 supports NPW in {1, 4} only; compare against NPW=1 when geo.NPW==2.
    const int w16_npw = (geo.NPW == 2) ? 1 : geo.NPW;
    r4d::GemmW4a16NtM64G(G, d_x_f16.data(), wf.d_wq.data(), wf.d_wsz.data(), d_c16.data(), M, K, N,
                         geo.WV, geo.SK, geo.MB, w16_npw, geo.NT, stream);
    R4DX_HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<uint16_t> h_c16(static_cast<size_t>(M) * N);
    d_c8.CopyToHost(h_c8.data(), h_c8.size());
    d_c16.CopyToHost(h_c16.data(), h_c16.size());
    const auto vs_w4a16 = CompareBf16Pair(h_c8, h_c16);
    ok = std::isfinite(vs_w4a16.rel_l2) && vs_w4a16.rel_l2 < 0.015;
    detail = " vs_w4a16=" + std::to_string(vs_w4a16.rel_l2);
  } else {
    R4DX_HIP_CHECK(hipStreamSynchronize(stream));
    d_c8.CopyToHost(h_c8.data(), h_c8.size());
  }
  std::string label = "G" + std::to_string(G) + (zero_row_test ? " zrow" : "") + " " +
                      std::to_string(N) + "x" + std::to_string(K) + " M=" + std::to_string(M) +
                      " " + GeoStr(geo);

  if (check_cpu_ref) {
    // Check GPU quantizer bit-exactness against CPU quantizer.
    std::vector<int8_t> a8_ref;
    std::vector<float> sa_ref, asum_ref;
    QuantizeActCpu(x_bf16, M, K, G, a8_ref, sa_ref, asum_ref);

    std::vector<float> ref_vals;
    GemmRefCpu(a8_ref, sa_ref, asum_ref, wf.q_off, wf.scale, wf.zero, M, K, N, G, sample_cols,
               ref_vals);
    for (float& v : ref_vals) v = Bf16ToFloat(FloatToBf16(v));

    std::vector<uint16_t> got_sample(static_cast<size_t>(M) * sample_cols.size());
    for (int m = 0; m < M; ++m)
      for (size_t si = 0; si < sample_cols.size(); ++si)
        got_sample[static_cast<size_t>(m) * sample_cols.size() + si] =
            h_c8[static_cast<size_t>(m) * N + sample_cols[si]];
    const auto vs_cpu = CompareBf16(got_sample, ref_vals);
    ok = ok && std::isfinite(vs_cpu.rel_l2) && vs_cpu.rel_l2 < 2e-3;
    detail += " vs_cpu=" + std::to_string(vs_cpu.rel_l2);
  }
  if (zero_row_test) {
    double z_max = 0.0;
    for (int n = 0; n < N; ++n) z_max = std::max(z_max, static_cast<double>(std::abs(Bf16ToFloat(h_c8[n]))));
    ok = ok && (z_max == 0.0);
    detail += " zmax=" + std::to_string(z_max);
  }
  Check(ok, label + detail);
}

void RunCaseM256(const WeightFixture& wf, const std::vector<uint16_t>& x_bf16, int M, int RG,
                 int SKW, const std::vector<int>& sample_cols, hipStream_t stream,
                 bool check_cpu_ref) {
  const int N = wf.N, K = wf.K, G = wf.G;
  const int kdiv = std::max(G, 64);
  if (N % 32 != 0 || K % (SKW * kdiv) != 0) return;
  const int M_pad = ((M + 15) / 16) * 16;

  std::vector<uint16_t> x_f16(static_cast<size_t>(M) * K);
  for (size_t i = 0; i < x_f16.size(); ++i) x_f16[i] = FloatToF16(Bf16ToFloat(x_bf16[i]));

  DeviceBuffer<uint16_t> d_x_bf16(x_bf16.size());
  DeviceBuffer<uint16_t> d_x_f16(x_f16.size());
  DeviceBuffer<int8_t> d_a8(static_cast<size_t>(M_pad) * K);
  DeviceBuffer<float> d_sa(static_cast<size_t>(K / G) * M_pad * 2);
  DeviceBuffer<uint16_t> d_c8(static_cast<size_t>(M) * N);
  DeviceBuffer<uint16_t> d_c16(static_cast<size_t>(M) * N);
  d_x_bf16.CopyFromHost(x_bf16.data(), x_bf16.size());
  d_x_f16.CopyFromHost(x_f16.data(), x_f16.size());

  r4d::W4a8QuantActBf16(G, d_x_bf16.data(), d_a8.data(), d_sa.data(), M, K, stream);
  r4d::GemmW4a8NtM256G(G, d_a8.data(), d_sa.data(), wf.d_wq.data(), wf.d_wsz.data(), d_c8.data(),
                       M, K, N, RG, SKW, stream);
  const bool has_w16 = r4d_gemm_w4a16_nt_m64_has_group(G) != 0;
  std::vector<uint16_t> h_c8(static_cast<size_t>(M) * N);
  bool ok = true;
  std::string detail;
  if (has_w16) {
    r4d::GemmW4a16NtM64G(G, d_x_f16.data(), wf.d_wq.data(), wf.d_wsz.data(), d_c16.data(), M, K, N,
                         2, SKW, std::min(4, (M + 15) / 16), 4, 0, stream);
    R4DX_HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<uint16_t> h_c16(static_cast<size_t>(M) * N);
    d_c8.CopyToHost(h_c8.data(), h_c8.size());
    d_c16.CopyToHost(h_c16.data(), h_c16.size());
    const auto vs_w4a16 = CompareBf16Pair(h_c8, h_c16);
    ok = std::isfinite(vs_w4a16.rel_l2) && vs_w4a16.rel_l2 < 0.015;
    detail = " vs_w4a16=" + std::to_string(vs_w4a16.rel_l2);
  } else {
    R4DX_HIP_CHECK(hipStreamSynchronize(stream));
    d_c8.CopyToHost(h_c8.data(), h_c8.size());
  }
  std::string label = "m256 G" + std::to_string(G) + " " + std::to_string(N) + "x" +
                      std::to_string(K) + " M=" + std::to_string(M) + " RG" + std::to_string(RG) +
                      " SKW" + std::to_string(SKW);

  if (check_cpu_ref) {
    std::vector<int8_t> a8_ref;
    std::vector<float> sa_ref, asum_ref;
    QuantizeActCpu(x_bf16, M, K, G, a8_ref, sa_ref, asum_ref);
    std::vector<float> ref_vals;
    GemmRefCpu(a8_ref, sa_ref, asum_ref, wf.q_off, wf.scale, wf.zero, M, K, N, G, sample_cols,
               ref_vals);
    for (float& v : ref_vals) v = Bf16ToFloat(FloatToBf16(v));
    std::vector<uint16_t> got_sample(static_cast<size_t>(M) * sample_cols.size());
    for (int m = 0; m < M; ++m)
      for (size_t si = 0; si < sample_cols.size(); ++si)
        got_sample[static_cast<size_t>(m) * sample_cols.size() + si] =
            h_c8[static_cast<size_t>(m) * N + sample_cols[si]];
    const auto vs_cpu = CompareBf16(got_sample, ref_vals);
    ok = ok && std::isfinite(vs_cpu.rel_l2) && vs_cpu.rel_l2 < 2e-3;
    detail += " vs_cpu=" + std::to_string(vs_cpu.rel_l2);
  }
  Check(ok, label + detail);
}

std::vector<uint16_t> MakeAct(int M, int K, uint32_t seed, bool zero_first_row = false) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<uint16_t> x(static_cast<size_t>(M) * K);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) {
      float v = (zero_first_row && m == 0) ? 0.0f : dist(rng);
      x[static_cast<size_t>(m) * K + k] = FloatToBf16(v);
    }
  }
  return x;
}

void TestFusedProducers(hipStream_t stream) {
  auto P = [](const void* p) { return reinterpret_cast<int64_t>(p); };
  auto check_pair = [&](const std::string& label, const std::vector<int8_t>& a8_f,
                        const std::vector<int8_t>& a8_r, const std::vector<float>& sa_f,
                        const std::vector<float>& sa_r, int M, int K, int G) {
    int64_t a8_diff = 0;
    const int KT = K >> 4;
    for (int m = 0; m < M; ++m) {
      for (int kt = 0; kt < KT; ++kt) {
        const size_t base = (((size_t)(m >> 4) * KT + kt) * 32) * 8;
        const int r = m & 15;
        for (int h = 0; h < 2; ++h) {
          const size_t lane_off = base + static_cast<size_t>(r + 16 * h) * 8;
          for (int e = 0; e < 8; ++e) {
            if (a8_f[lane_off + e] != a8_r[lane_off + e]) ++a8_diff;
          }
        }
      }
    }
    const int M_pad = ((M + 15) / 16) * 16;
    const int groups = K / G;
    double sa_num = 0.0, sa_den = 0.0;
    for (int g = 0; g < groups; ++g) {
      for (int m = 0; m < M; ++m) {
        for (int plane = 0; plane < 2; ++plane) {
          const size_t idx = static_cast<size_t>(plane * groups + g) * M_pad + m;
          const double d = static_cast<double>(sa_f[idx]) - static_cast<double>(sa_r[idx]);
          sa_num += d * d;
          sa_den += static_cast<double>(sa_r[idx]) * static_cast<double>(sa_r[idx]);
        }
      }
    }
    const double sa_rel = std::sqrt(sa_num / std::max(sa_den, 1e-30));
    Check(a8_diff == 0 && sa_rel < 1e-5,
          label + " a8_diff=" + std::to_string(a8_diff) + " sa_rel=" + std::to_string(sa_rel));
  };

  for (int G : {64, 32, 128}) {
    for (int M : {1, 8, 16, 64, 256}) {
      const int M_pad = ((M + 15) / 16) * 16;
      const int K = 6656;
      auto x = MakeAct(M, K, 15000u + static_cast<uint32_t>(M + G));
      auto w = MakeAct(1, K, 16000u + static_cast<uint32_t>(G));
      DeviceBuffer<uint16_t> d_x(x.size()), d_w(w.size()), d_mid(x.size());
      DeviceBuffer<int8_t> d_a8_f(static_cast<size_t>(M_pad) * K),
          d_a8_r(static_cast<size_t>(M_pad) * K);
      DeviceBuffer<float> d_sa_f(static_cast<size_t>(K / G) * M_pad * 2),
          d_sa_r(static_cast<size_t>(K / G) * M_pad * 2);
      d_x.CopyFromHost(x.data(), x.size());
      d_w.CopyFromHost(w.data(), w.size());
      std::vector<int8_t> a8_f(d_a8_f.size()), a8_r(d_a8_r.size());
      std::vector<float> sa_f(d_sa_f.size()), sa_r(d_sa_r.size());

      // rmsnorm_w4a8 vs rmsnorm + w4a8_quant_act
      r4dx_rmsnorm_bf16(P(d_x.data()), P(d_w.data()), P(d_mid.data()), M, K, 1e-5f, P(stream));
      r4d::W4a8QuantActBf16(G, d_mid.data(), d_a8_r.data(), d_sa_r.data(), M, K, stream);
      r4dx_rmsnorm_w4a8_bf16(P(d_x.data()), P(d_w.data()), 0, P(d_a8_f.data()), P(d_sa_f.data()),
                             M, K, 1e-5f, G, P(stream));
      R4DX_HIP_CHECK(hipStreamSynchronize(stream));
      d_a8_f.CopyToHost(a8_f.data(), a8_f.size());
      d_a8_r.CopyToHost(a8_r.data(), a8_r.size());
      d_sa_f.CopyToHost(sa_f.data(), sa_f.size());
      d_sa_r.CopyToHost(sa_r.data(), sa_r.size());
      check_pair("fused rmsnorm G" + std::to_string(G) + " K=" + std::to_string(K) +
                     " M=" + std::to_string(M),
                 a8_f, a8_r, sa_f, sa_r, M, K, G);

      // attn_gate_mul_w4a8 vs attn_gate_mul + w4a8_quant_act
      auto gbuf = MakeAct(M, K, 17000u + static_cast<uint32_t>(M + G));
      DeviceBuffer<uint16_t> d_g(gbuf.size());
      d_g.CopyFromHost(gbuf.data(), gbuf.size());
      r4dx_model_attn_gate_mul_bf16(P(d_x.data()), P(d_g.data()), P(d_mid.data()),
                                    static_cast<int64_t>(M) * K, P(stream));
      r4d::W4a8QuantActBf16(G, d_mid.data(), d_a8_r.data(), d_sa_r.data(), M, K, stream);
      r4dx_attn_gate_mul_w4a8_bf16(P(d_x.data()), P(d_g.data()), P(d_a8_f.data()),
                                   P(d_sa_f.data()), M, K, G, P(stream));
      R4DX_HIP_CHECK(hipStreamSynchronize(stream));
      d_a8_f.CopyToHost(a8_f.data(), a8_f.size());
      d_a8_r.CopyToHost(a8_r.data(), a8_r.size());
      d_sa_f.CopyToHost(sa_f.data(), sa_f.size());
      d_sa_r.CopyToHost(sa_r.data(), sa_r.size());
      check_pair("fused attn_gate_mul G" + std::to_string(G) + " K=" + std::to_string(K) +
                     " M=" + std::to_string(M),
                 a8_f, a8_r, sa_f, sa_r, M, K, G);
    }

    // silu_mul_w4a8 vs silu_mul + w4a8_quant_act (I=19968)
    for (int M : {1, 8, 16, 64, 256}) {
      const int I = 19968;
      const int M_pad = ((M + 15) / 16) * 16;
      auto gu = MakeAct(M, 2 * I, 18000u + static_cast<uint32_t>(M + G));
      DeviceBuffer<uint16_t> d_gu(gu.size()), d_act(static_cast<size_t>(M) * I);
      DeviceBuffer<int8_t> d_a8_f(static_cast<size_t>(M_pad) * I),
          d_a8_r(static_cast<size_t>(M_pad) * I);
      DeviceBuffer<float> d_sa_f(static_cast<size_t>(I / G) * M_pad * 2),
          d_sa_r(static_cast<size_t>(I / G) * M_pad * 2);
      d_gu.CopyFromHost(gu.data(), gu.size());
      r4dx_silu_mul_bf16(P(d_gu.data()), P(d_act.data()), M, I, 2 * I, P(stream));
      r4d::W4a8QuantActBf16(G, d_act.data(), d_a8_r.data(), d_sa_r.data(), M, I, stream);
      r4dx_silu_mul_w4a8_bf16(P(d_gu.data()), P(d_a8_f.data()), P(d_sa_f.data()), M, I, 2 * I, G,
                              P(stream));
      R4DX_HIP_CHECK(hipStreamSynchronize(stream));
      std::vector<int8_t> a8_f(d_a8_f.size()), a8_r(d_a8_r.size());
      std::vector<float> sa_f(d_sa_f.size()), sa_r(d_sa_r.size());
      d_a8_f.CopyToHost(a8_f.data(), a8_f.size());
      d_a8_r.CopyToHost(a8_r.data(), a8_r.size());
      d_sa_f.CopyToHost(sa_f.data(), sa_f.size());
      d_sa_r.CopyToHost(sa_r.data(), sa_r.size());
      check_pair("fused silu_mul G" + std::to_string(G) + " I=" + std::to_string(I) +
                     " M=" + std::to_string(M),
                 a8_f, a8_r, sa_f, sa_r, M, I, G);
    }
  }
}

}  // namespace

int main() {
  try {
    int count = 0;
    R4DX_HIP_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) {
      std::printf("No HIP device found\n");
      return 77;
    }
    hipStream_t stream = nullptr;
    R4DX_HIP_CHECK(hipStreamCreate(&stream));

    Check(r4d_gemm_w4a8_nt_m64_has_group(32) == 1 && r4d_gemm_w4a8_nt_m64_has_group(64) == 1 &&
              r4d_gemm_w4a8_nt_m64_has_group(128) == 1,
          "has_group(32/64/128) == 1");
    Check(r4d_gemm_w4a8_nt_m64_has_group(16) == 0 && r4d_gemm_w4a8_nt_m64_has_group(256) == 0,
          "has_group(16/256) == 0");

    // 1. Exhaustive matrix on a fast shape (512 x 6656) for both G=64 and G=32.
    const std::vector<int> ms = {1, 7, 8, 15, 16, 17, 32, 48, 64, 128, 256};
    const std::vector<int> sample_cols_512 = {0, 1, 7, 15, 16, 31, 63, 128, 255, 511};
    for (int G : {64, 32}) {
      auto wf = MakeWeights(512, 6656, G, /*symmetric=*/false, 100u + static_cast<uint32_t>(G));
      // Full M sweep with CPU reference at default legal geo.
      for (int M : ms) {
        auto x = MakeAct(M, 6656, 2000u + static_cast<uint32_t>(M + G), /*zero_first_row=*/(M == 16));
        const int mb = std::min(4, (M + 15) / 16);
        const int npw = (M >= 32) ? 4 : 1;
        Geo geo{2, 2, mb, npw, (M < 32) ? 1 : 0};
        RunCase(wf, x, M, geo, sample_cols_512, stream, /*check_cpu_ref=*/true, /*zero_row_test=*/(M == 16));
      }
      // Sweep SK in {1,2,4}, MB in {1,2,3,4}, NPW in {1,2,4}, NT in {0,1} at M=48 (tests partial tail & clamping).
      auto x48 = MakeAct(48, 6656, 3000u + static_cast<uint32_t>(G));
      for (int SK : {1, 2, 4}) {
        for (int NPW : {1, 2, 4}) {
          for (int MB : {1, 2, 3, 4}) {
            for (int NT : {0, 1}) {
              int WV = (NPW == 4) ? 2 : 4;
              while (WV > 1 && (WV * SK * 32 > 1024 || WV * NPW * SK * 256 * 4 > 64 * 1024)) --WV;
              Geo geo{WV, SK, MB, NPW, NT};
              RunCase(wf, x48, 48, geo, sample_cols_512, stream, /*check_cpu_ref=*/(MB == 4 && NT == 0));
            }
          }
        }
      }
    }

    // 2. Symmetric (zero = 8) fixture check for G=64 and G=32.
    for (int G : {64, 32}) {
      auto wf_sym = MakeWeights(512, 6656, G, /*symmetric=*/true, 500u + static_cast<uint32_t>(G));
      auto x = MakeAct(32, 6656, 5100u + static_cast<uint32_t>(G));
      RunCase(wf_sym, x, 32, Geo{2, 2, 2, 4, 0}, sample_cols_512, stream, /*check_cpu_ref=*/true);
    }

    // 3. Real Glimmer shapes (G=64): (6656, 6656), (39936, 6656), (6656, 19968).
    struct Shape {
      int N, K;
    };
    const std::vector<Shape> glimmer_shapes = {{6656, 6656}, {39936, 6656}, {6656, 19968}};
    for (const auto& s : glimmer_shapes) {
      auto wf = MakeWeights(s.N, s.K, 64, /*symmetric=*/false, 700u + static_cast<uint32_t>(s.N));
      const std::vector<int> cols = {0, 15, 16, 127, 256, s.N / 2, s.N - 17, s.N - 1};
      for (int M : {1, 8, 16, 64, 256}) {
        auto x = MakeAct(M, s.K, 8000u + static_cast<uint32_t>(M + s.N));
        Geo geo = (M <= 16) ? Geo{4, 2, 1, 1, 1} : Geo{2, 2, 4, 4, 0};
        RunCase(wf, x, M, geo, cols, stream, /*check_cpu_ref=*/(M == 16));
      }
      for (int M : {64, 128, 192, 256}) {
        auto x = MakeAct(M, s.K, 9000u + static_cast<uint32_t>(M + s.N));
        RunCaseM256(wf, x, M, /*RG=*/(M >= 192 ? 4 : (M >= 128 ? 2 : 1)), /*SKW=*/2, cols, stream,
                    /*check_cpu_ref=*/(M == 64 || M == 256));
      }
    }

    // 4. Exhaustive m256 sweep on 512x6656 for G in {64, 32}, M in {48, 64, 128, 192, 256}.
    for (int G : {64, 32}) {
      auto wf = MakeWeights(512, 6656, G, /*symmetric=*/false, 1100u + static_cast<uint32_t>(G));
      for (int M : {48, 64, 128, 192, 256}) {
        auto x = MakeAct(M, 6656, 12000u + static_cast<uint32_t>(M + G));
        for (int RG : {1, 2, 4}) {
          for (int SKW : {1, 2, 4}) {
            RunCaseM256(wf, x, M, RG, SKW, sample_cols_512, stream, /*check_cpu_ref=*/(SKW == 2));
          }
        }
      }
    }

    // 4b. G=128 (m64 + m256) verified directly against CPU reference.
    {
      auto wf = MakeWeights(512, 6656, 128, /*symmetric=*/false, 1300u);
      for (int M : {1, 8, 16, 64}) {
        auto x = MakeAct(M, 6656, 13100u + static_cast<uint32_t>(M));
        Geo geo = (M <= 16) ? Geo{1, 4, 1, 2, 1} : Geo{2, 2, 4, 4, 0};
        RunCase(wf, x, M, geo, sample_cols_512, stream, /*check_cpu_ref=*/true);
      }
      for (int M : {64, 128, 192, 256}) {
        auto x = MakeAct(M, 6656, 13200u + static_cast<uint32_t>(M));
        for (int RG : {1, 2, 4}) {
          for (int SKW : {1, 2, 4}) {
            RunCaseM256(wf, x, M, RG, SKW, sample_cols_512, stream, /*check_cpu_ref=*/true);
          }
        }
      }
    }

    // 5. Fused W4A8 producers (rmsnorm, attn_gate_mul, silu_mul) vs 2-kernel chains.
    TestFusedProducers(stream);

    R4DX_HIP_CHECK(hipStreamDestroy(stream));
    std::printf("\nSummary: %d/%d passed, %d failed\n", g_checks - g_fails, g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 2;
  }
}
