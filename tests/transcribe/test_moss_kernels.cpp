#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "moss_kernels.h"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/stream.hpp"
#include "r4dx/kernels/kernels.h"

#define REQUIRE(cond)                                                                   \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "REQUIRE failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)

using r4dx::core::Bf16ToFloat;
using r4dx::core::DeviceBuffer;
using r4dx::core::FloatToBf16;
using r4dx::core::Stream;

namespace {

std::vector<uint16_t> RandBf16(size_t n, uint32_t seed, float scale = 0.25f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<uint16_t> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = FloatToBf16(dist(rng));
  }
  return out;
}

void CheckRelL2AndMaxAbs(const std::vector<float>& ref, const std::vector<float>& got,
                         double max_rel_l2, double max_abs_tol, const char* label) {
  REQUIRE(ref.size() == got.size());
  double diff2 = 0.0, ref2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    diff2 += d * d;
    ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    if (std::abs(d) > max_abs) max_abs = std::abs(d);
  }
  const double rel_l2 = (ref2 > 0.0) ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
  std::printf("[gpu] %-32s rel_L2=%.4e max_abs=%.4e\n", label, rel_l2, max_abs);
  REQUIRE(rel_l2 <= max_rel_l2);
  REQUIRE(max_abs <= max_abs_tol);
}

void CheckBf16Ref(const std::vector<float>& ref, const std::vector<uint16_t>& got_bf16,
                  double max_rel_l2, double max_abs_tol, const char* label) {
  std::vector<float> got(got_bf16.size());
  for (size_t i = 0; i < got_bf16.size(); ++i) got[i] = Bf16ToFloat(got_bf16[i]);
  CheckRelL2AndMaxAbs(ref, got, max_rel_l2, max_abs_tol, label);
}

void TestGemmCase(int M, int K, int N, Stream& s, const char* label) {
  const auto a_h = RandBf16(static_cast<size_t>(M) * K, 100 + M + K);
  const auto w_h = RandBf16(static_cast<size_t>(N) * K, 200 + N + K);

  DeviceBuffer<uint16_t> a_d(a_h.size()), w_d(w_h.size()), c_d(static_cast<size_t>(M) * N);
  a_d.CopyFromHost(a_h);
  w_d.CopyFromHost(w_h);

  const int rc = r4dx_moss_gemm_bf16_nt(reinterpret_cast<int64_t>(a_d.data()),
                                         reinterpret_cast<int64_t>(w_d.data()),
                                         reinterpret_cast<int64_t>(c_d.data()), M, K, N,
                                         reinterpret_cast<int64_t>(s.get()));
  REQUIRE(rc == 0);
  s.Synchronize();

  const auto c_got = c_d.CopyToHost();
  std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += Bf16ToFloat(a_h[static_cast<size_t>(m) * K + k]) *
               Bf16ToFloat(w_h[static_cast<size_t>(n) * K + k]);
      }
      ref[static_cast<size_t>(m) * N + n] = acc;
    }
  }
  CheckBf16Ref(ref, c_got, 1e-2, 0.05, label);
}

void TestGemmEpilogue(Stream& s) {
  const int64_t st = reinterpret_cast<int64_t>(s.get());
  // 1. M=75, K=240, N=1024 with bias + gelu_erf
  {
    const int M = 75, K = 240, N = 1024;
    const auto a_h = RandBf16(static_cast<size_t>(M) * K, 701);
    const auto w_h = RandBf16(static_cast<size_t>(N) * K, 702);
    const auto b_h = RandBf16(N, 703);
    DeviceBuffer<uint16_t> a_d(a_h.size()), w_d(w_h.size()), b_d(b_h.size()),
        c_d(static_cast<size_t>(M) * N);
    a_d.CopyFromHost(a_h);
    w_d.CopyFromHost(w_h);
    b_d.CopyFromHost(b_h);

    REQUIRE(r4dx_moss_gemm_bf16_epilogue_nt(
                reinterpret_cast<int64_t>(a_d.data()), reinterpret_cast<int64_t>(w_d.data()),
                reinterpret_cast<int64_t>(b_d.data()), 0, reinterpret_cast<int64_t>(c_d.data()),
                M, K, N, 1, st) == 0);
    s.Synchronize();
    const auto got = c_d.CopyToHost();
    std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = Bf16ToFloat(b_h[n]);
        for (int k = 0; k < K; ++k) {
          acc += Bf16ToFloat(a_h[m * K + k]) * Bf16ToFloat(w_h[n * K + k]);
        }
        ref[m * N + n] = 0.5f * acc * (1.0f + std::erff(acc * 0.7071067811865475f));
      }
    }
    CheckBf16Ref(ref, got, 1e-2, 0.05, "gemm_epilogue_bias_gelu");
  }

  // 2. M=129, K=1024, N=1024 with bias + in-place residual
  {
    const int M = 129, K = 1024, N = 1024;
    const auto a_h = RandBf16(static_cast<size_t>(M) * K, 711);
    const auto w_h = RandBf16(static_cast<size_t>(N) * K, 712);
    const auto b_h = RandBf16(N, 713);
    const auto r_h = RandBf16(static_cast<size_t>(M) * N, 714);
    DeviceBuffer<uint16_t> a_d(a_h.size()), w_d(w_h.size()), b_d(b_h.size()), r_d(r_h.size());
    a_d.CopyFromHost(a_h);
    w_d.CopyFromHost(w_h);
    b_d.CopyFromHost(b_h);
    r_d.CopyFromHost(r_h);

    REQUIRE(r4dx_moss_gemm_bf16_epilogue_nt(
                reinterpret_cast<int64_t>(a_d.data()), reinterpret_cast<int64_t>(w_d.data()),
                reinterpret_cast<int64_t>(b_d.data()), reinterpret_cast<int64_t>(r_d.data()),
                reinterpret_cast<int64_t>(r_d.data()), M, K, N, 0, st) == 0);
    s.Synchronize();
    const auto got = r_d.CopyToHost();
    std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = Bf16ToFloat(b_h[n]);
        for (int k = 0; k < K; ++k) {
          acc += Bf16ToFloat(a_h[m * K + k]) * Bf16ToFloat(w_h[n * K + k]);
        }
        ref[m * N + n] = acc + Bf16ToFloat(r_h[m * N + n]);
      }
    }
    CheckBf16Ref(ref, got, 1e-2, 0.05, "gemm_epilogue_bias_res_inplace");
  }
}

void TestConvIm2Col(Stream& s) {
  {
    const int C = 80, L = 64, N = 32;
    const auto x_h = RandBf16(static_cast<size_t>(C) * L, 11);
    const auto w_h = RandBf16(static_cast<size_t>(N) * C * 3, 12);
    const auto b_h = RandBf16(N, 13);

    DeviceBuffer<uint16_t> x_d(x_h.size()), im_d(static_cast<size_t>(L) * C * 3),
        w_d(w_h.size()), b_d(b_h.size()), out_d(static_cast<size_t>(L) * N);
    x_d.CopyFromHost(x_h);
    w_d.CopyFromHost(w_h);
    b_d.CopyFromHost(b_h);

    const int64_t st = reinterpret_cast<int64_t>(s.get());
    REQUIRE(r4dx_moss_im2col_chfirst_bf16(reinterpret_cast<int64_t>(x_d.data()),
                                          reinterpret_cast<int64_t>(im_d.data()), C, L, 1,
                                          st) == 0);
    REQUIRE(r4dx_moss_gemm_bf16_epilogue_nt(
                reinterpret_cast<int64_t>(im_d.data()), reinterpret_cast<int64_t>(w_d.data()),
                reinterpret_cast<int64_t>(b_d.data()), 0, reinterpret_cast<int64_t>(out_d.data()),
                L, C * 3, N, 1, st) == 0);
    s.Synchronize();

    const auto got = out_d.CopyToHost();
    std::vector<float> ref(static_cast<size_t>(L) * N, 0.0f);
    for (int t = 0; t < L; ++t) {
      for (int oc = 0; oc < N; ++oc) {
        float acc = Bf16ToFloat(b_h[oc]);
        for (int ic = 0; ic < C; ++ic) {
          for (int k = 0; k < 3; ++k) {
            int in_t = t + k - 1;
            float xv = (in_t >= 0 && in_t < L) ? Bf16ToFloat(x_h[ic * L + in_t]) : 0.0f;
            float wv = Bf16ToFloat(w_h[(oc * C + ic) * 3 + k]);
            acc += xv * wv;
          }
        }
        ref[t * N + oc] = 0.5f * acc * (1.0f + std::erff(acc / std::sqrt(2.0f)));
      }
    }
    CheckBf16Ref(ref, got, 1e-2, 0.05, "conv1_chfirst_gelu");
  }

  {
    const int L_in = 64, C = 64, N = 32, L_out = 32;
    const auto x_h = RandBf16(static_cast<size_t>(L_in) * C, 21);
    const auto w_h = RandBf16(static_cast<size_t>(N) * C * 3, 22);
    DeviceBuffer<uint16_t> x_d(x_h.size()), im_d(static_cast<size_t>(L_out) * C * 3),
        w_d(w_h.size()), out_d(static_cast<size_t>(L_out) * N);
    x_d.CopyFromHost(x_h);
    w_d.CopyFromHost(w_h);

    const int64_t st = reinterpret_cast<int64_t>(s.get());
    REQUIRE(r4dx_moss_im2col_timemajor_bf16(reinterpret_cast<int64_t>(x_d.data()),
                                            reinterpret_cast<int64_t>(im_d.data()), L_in, C, 2,
                                            st) == 0);
    REQUIRE(r4dx_moss_gemm_bf16_nt(reinterpret_cast<int64_t>(im_d.data()),
                                   reinterpret_cast<int64_t>(w_d.data()),
                                   reinterpret_cast<int64_t>(out_d.data()), L_out, C * 3, N,
                                   st) == 0);
    s.Synchronize();

    const auto got = out_d.CopyToHost();
    std::vector<float> ref(static_cast<size_t>(L_out) * N, 0.0f);
    for (int t = 0; t < L_out; ++t) {
      for (int oc = 0; oc < N; ++oc) {
        float acc = 0.0f;
        for (int ic = 0; ic < C; ++ic) {
          for (int k = 0; k < 3; ++k) {
            int in_t = t * 2 + k - 1;
            float xv = (in_t >= 0 && in_t < L_in) ? Bf16ToFloat(x_h[in_t * C + ic]) : 0.0f;
            float wv = Bf16ToFloat(w_h[(oc * C + ic) * 3 + k]);
            acc += xv * wv;
          }
        }
        ref[t * N + oc] = acc;
      }
    }
    CheckBf16Ref(ref, got, 1e-2, 0.05, "conv2_timemajor");
  }
}

void TestWhisperAttn(int T, Stream& s, const char* label) {
  const int H = 16, Hd = 64;
  const float scale = 0.125f;
  const auto q_h = RandBf16(static_cast<size_t>(T) * H * Hd, 301 + T, 0.5f);
  const auto k_h = RandBf16(static_cast<size_t>(T) * H * Hd, 302 + T, 0.5f);
  const auto v_h = RandBf16(static_cast<size_t>(T) * H * Hd, 303 + T, 0.5f);

  DeviceBuffer<uint16_t> q_d(q_h.size()), k_d(k_h.size()), v_d(v_h.size()), out_d(q_h.size());
  q_d.CopyFromHost(q_h);
  k_d.CopyFromHost(k_h);
  v_d.CopyFromHost(v_h);

  REQUIRE(r4dx_moss_whisper_attn_bf16(reinterpret_cast<int64_t>(q_d.data()),
                                      reinterpret_cast<int64_t>(k_d.data()),
                                      reinterpret_cast<int64_t>(v_d.data()),
                                      reinterpret_cast<int64_t>(out_d.data()), T, H, Hd, scale,
                                      reinterpret_cast<int64_t>(s.get())) == 0);
  s.Synchronize();
  const auto got = out_d.CopyToHost();

  std::vector<float> ref(q_h.size(), 0.0f);
  std::vector<float> scores(T);
  for (int h = 0; h < H; ++h) {
    for (int qi = 0; qi < T; ++qi) {
      float m = -1e30f;
      for (int ki = 0; ki < T; ++ki) {
        float dot = 0.0f;
        for (int d = 0; d < Hd; ++d) {
          dot += Bf16ToFloat(q_h[(qi * H + h) * Hd + d]) *
                 Bf16ToFloat(k_h[(ki * H + h) * Hd + d]);
        }
        scores[ki] = dot * scale;
        if (scores[ki] > m) m = scores[ki];
      }
      double sum_e = 0.0;
      for (int ki = 0; ki < T; ++ki) {
        scores[ki] = std::exp(scores[ki] - m);
        sum_e += scores[ki];
      }
      for (int d = 0; d < Hd; ++d) {
        double acc = 0.0;
        for (int ki = 0; ki < T; ++ki) {
          acc += scores[ki] * Bf16ToFloat(v_h[(ki * H + h) * Hd + d]);
        }
        ref[(qi * H + h) * Hd + d] = static_cast<float>(acc / sum_e);
      }
    }
  }
  CheckBf16Ref(ref, got, 1e-2, 0.05, label);
}

void TestSiluAndScatter(Stream& s) {
  const int64_t st = reinterpret_cast<int64_t>(s.get());
  const auto x_h = RandBf16(1024, 401, 2.0f);
  DeviceBuffer<uint16_t> x_d(x_h.size());
  x_d.CopyFromHost(x_h);
  REQUIRE(r4dx_moss_silu_bf16(reinterpret_cast<int64_t>(x_d.data()),
                              reinterpret_cast<int64_t>(x_d.data()), 1024, st) == 0);
  s.Synchronize();
  const auto got_silu = x_d.CopyToHost();
  std::vector<float> ref_silu(1024);
  for (size_t i = 0; i < 1024; ++i) {
    float v = Bf16ToFloat(x_h[i]);
    ref_silu[i] = v / (1.0f + std::exp(-v));
  }
  CheckBf16Ref(ref_silu, got_silu, 1e-2, 0.02, "silu_bf16");

  const int seq = 10, H = 128;
  std::vector<uint16_t> hid_h(seq * H, FloatToBf16(1.0f));
  const auto aud_h = RandBf16(3 * H, 402, 1.0f);
  const std::vector<int32_t> pos_h = {2, 5, 8};
  DeviceBuffer<uint16_t> hid_d(hid_h.size()), aud_d(aud_h.size());
  DeviceBuffer<int32_t> pos_d(pos_h.size());
  hid_d.CopyFromHost(hid_h);
  aud_d.CopyFromHost(aud_h);
  pos_d.CopyFromHost(pos_h);
  REQUIRE(r4dx_moss_scatter_audio_bf16(reinterpret_cast<int64_t>(hid_d.data()),
                                       reinterpret_cast<int64_t>(aud_d.data()),
                                       reinterpret_cast<int64_t>(pos_d.data()), 3, H, st) == 0);
  s.Synchronize();
  const auto hid_got = hid_d.CopyToHost();
  for (int i = 0; i < 3; ++i) {
    for (int d = 0; d < H; ++d) {
      REQUIRE(hid_got[pos_h[i] * H + d] == aud_h[i * H + d]);
    }
  }
  REQUIRE(hid_got[0] == FloatToBf16(1.0f));
  std::printf("[gpu] %-32s exact match\n", "scatter_audio_bf16");
}

void TestMatvecsAndPrecore(Stream& s) {
  const int64_t st = reinterpret_cast<int64_t>(s.get());

  // 1. r4dx_moss_matvec_qkv_m1_bf16
  {
    const int K = 1024, Q_dim = 2048, KV_dim = 1024, Tot = Q_dim + 2 * KV_dim;
    const auto x_h = RandBf16(K, 801);
    const auto w_h = RandBf16(static_cast<size_t>(Tot) * K, 802);
    DeviceBuffer<uint16_t> x_d(K), w_d(w_h.size()), q_d(Q_dim), k_d(KV_dim), v_d(KV_dim);
    x_d.CopyFromHost(x_h);
    w_d.CopyFromHost(w_h);
    REQUIRE(r4dx_moss_matvec_qkv_m1_bf16(reinterpret_cast<int64_t>(x_d.data()),
                                         reinterpret_cast<int64_t>(w_d.data()),
                                         reinterpret_cast<int64_t>(q_d.data()),
                                         reinterpret_cast<int64_t>(k_d.data()),
                                         reinterpret_cast<int64_t>(v_d.data()), K, Q_dim, KV_dim,
                                         st) == 0);
    s.Synchronize();
    std::vector<uint16_t> got_all;
    const auto qg = q_d.CopyToHost();
    const auto kg = k_d.CopyToHost();
    const auto vg = v_d.CopyToHost();
    got_all.insert(got_all.end(), qg.begin(), qg.end());
    got_all.insert(got_all.end(), kg.begin(), kg.end());
    got_all.insert(got_all.end(), vg.begin(), vg.end());
    std::vector<float> ref(Tot, 0.0f);
    for (int n = 0; n < Tot; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) acc += Bf16ToFloat(x_h[k]) * Bf16ToFloat(w_h[n * K + k]);
      ref[n] = acc;
    }
    CheckBf16Ref(ref, got_all, 1e-2, 0.05, "matvec_qkv_m1");
  }

  // 2. r4dx_moss_matvec_gate_up_silu_m1_bf16
  {
    const int K = 1024, I = 3072;
    const auto x_h = RandBf16(K, 811);
    const auto w_h = RandBf16(static_cast<size_t>(2 * I) * K, 812);
    DeviceBuffer<uint16_t> x_d(K), w_d(w_h.size()), act_d(I);
    x_d.CopyFromHost(x_h);
    w_d.CopyFromHost(w_h);
    REQUIRE(r4dx_moss_matvec_gate_up_silu_m1_bf16(reinterpret_cast<int64_t>(x_d.data()),
                                                  reinterpret_cast<int64_t>(w_d.data()),
                                                  reinterpret_cast<int64_t>(act_d.data()), K, I,
                                                  st) == 0);
    s.Synchronize();
    const auto got = act_d.CopyToHost();
    std::vector<float> ref(I, 0.0f);
    for (int i = 0; i < I; ++i) {
      float g = 0.0f, u = 0.0f;
      for (int k = 0; k < K; ++k) {
        g += Bf16ToFloat(x_h[k]) * Bf16ToFloat(w_h[i * K + k]);
        u += Bf16ToFloat(x_h[k]) * Bf16ToFloat(w_h[(I + i) * K + k]);
      }
      ref[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    CheckBf16Ref(ref, got, 1e-2, 0.05, "matvec_gate_up_silu_m1");
  }

  // 3. r4dx_moss_qwen3_attn_precore_dev_bf16
  {
    const int Qh = 16, KVh = 8, Hd = 128, pos = 42;
    const float eps = 1e-6f, theta = 1000000.0f;
    const auto q_h = RandBf16(Qh * Hd, 821, 1.0f);
    const auto k_h = RandBf16(KVh * Hd, 822, 1.0f);
    const auto v_h = RandBf16(KVh * Hd, 823, 1.0f);
    const auto qn_h = RandBf16(Hd, 824, 1.0f);
    const auto kn_h = RandBf16(Hd, 825, 1.0f);

    DeviceBuffer<uint16_t> q_d(q_h.size()), k_d(k_h.size()), v_d(v_h.size()), qn_d(Hd), kn_d(Hd);
    DeviceBuffer<uint16_t> kc(64 * KVh * Hd), vc(64 * KVh * Hd);
    DeviceBuffer<int32_t> pos_d(1);
    q_d.CopyFromHost(q_h);
    k_d.CopyFromHost(k_h);
    v_d.CopyFromHost(v_h);
    qn_d.CopyFromHost(qn_h);
    kn_d.CopyFromHost(kn_h);
    pos_d.CopyFromHost(&pos, 1);

    REQUIRE(r4dx_moss_qwen3_attn_precore_dev_bf16(
                reinterpret_cast<int64_t>(q_d.data()), reinterpret_cast<int64_t>(k_d.data()),
                reinterpret_cast<int64_t>(v_d.data()), reinterpret_cast<int64_t>(qn_d.data()),
                reinterpret_cast<int64_t>(kn_d.data()), reinterpret_cast<int64_t>(pos_d.data()),
                reinterpret_cast<int64_t>(kc.data()), reinterpret_cast<int64_t>(vc.data()), Qh, KVh,
                Hd, eps, theta, st) == 0);
    s.Synchronize();

    const auto q_got = q_d.CopyToHost();
    const auto kc_got = kc.CopyToHost();
    const auto vc_got = vc.CopyToHost();

    std::vector<float> q_ref(Qh * Hd), k_ref(KVh * Hd);
    auto norm_rope_head = [&](const uint16_t* src, const uint16_t* nw, float* dst) {
      double ss = 0.0;
      for (int d = 0; d < Hd; ++d) {
        double v = Bf16ToFloat(src[d]);
        ss += v * v;
      }
      double rstd = 1.0 / std::sqrt(ss / Hd + eps);
      for (int i = 0; i < Hd / 2; ++i) {
        double nx0 = Bf16ToFloat(src[i]) * rstd * Bf16ToFloat(nw[i]);
        double nx1 = Bf16ToFloat(src[i + 64]) * rstd * Bf16ToFloat(nw[i + 64]);
        double inv_f = std::pow(static_cast<double>(theta), -2.0 * i / Hd);
        double ang = pos * inv_f;
        dst[i] = static_cast<float>(nx0 * std::cos(ang) - nx1 * std::sin(ang));
        dst[i + 64] = static_cast<float>(nx1 * std::cos(ang) + nx0 * std::sin(ang));
      }
    };
    for (int h = 0; h < Qh; ++h) norm_rope_head(q_h.data() + h * Hd, qn_h.data(), q_ref.data() + h * Hd);
    for (int h = 0; h < KVh; ++h) norm_rope_head(k_h.data() + h * Hd, kn_h.data(), k_ref.data() + h * Hd);

    CheckBf16Ref(q_ref, q_got, 1e-2, 0.05, "qwen3_precore_q");
    std::vector<uint16_t> kc_slice(kc_got.begin() + pos * KVh * Hd,
                                   kc_got.begin() + (pos + 1) * KVh * Hd);
    std::vector<uint16_t> vc_slice(vc_got.begin() + pos * KVh * Hd,
                                   vc_got.begin() + (pos + 1) * KVh * Hd);
    CheckBf16Ref(k_ref, kc_slice, 1e-2, 0.05, "qwen3_precore_k_cache");
    REQUIRE(vc_slice == v_h);
  }
}

void TestCausalGqa(int T_pre, Stream& s, const char* pre_label) {
  const int Qh = 16, KVh = 8, Hd = 128;
  const int T_tot = T_pre + 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));
  const int64_t st = reinterpret_cast<int64_t>(s.get());

  const auto q_pre_h = RandBf16(static_cast<size_t>(T_pre) * Qh * Hd, 501 + T_pre, 0.4f);
  const auto k_pre_h = RandBf16(static_cast<size_t>(T_pre) * KVh * Hd, 502 + T_pre, 0.4f);
  const auto v_pre_h = RandBf16(static_cast<size_t>(T_pre) * KVh * Hd, 503 + T_pre, 0.4f);

  const auto q_dec_h = RandBf16(static_cast<size_t>(Qh) * Hd, 504 + T_pre, 0.4f);
  const auto k_dec_h = RandBf16(static_cast<size_t>(KVh) * Hd, 505 + T_pre, 0.4f);
  const auto v_dec_h = RandBf16(static_cast<size_t>(KVh) * Hd, 506 + T_pre, 0.4f);

  DeviceBuffer<uint16_t> k_cache(static_cast<size_t>(T_tot + 16) * KVh * Hd);
  DeviceBuffer<uint16_t> v_cache(static_cast<size_t>(T_tot + 16) * KVh * Hd);
  DeviceBuffer<uint16_t> q_pre_d(q_pre_h.size()), k_pre_d(k_pre_h.size()), v_pre_d(v_pre_h.size()),
      out_pre_d(q_pre_h.size());
  DeviceBuffer<uint16_t> q_dec_d(q_dec_h.size()), k_dec_d(k_dec_h.size()), v_dec_d(v_dec_h.size()),
      out_dec_d(q_dec_h.size());
  DeviceBuffer<int32_t> pos_d(1);
  pos_d.CopyFromHost(&T_pre, 1);

  q_pre_d.CopyFromHost(q_pre_h);
  k_pre_d.CopyFromHost(k_pre_h);
  v_pre_d.CopyFromHost(v_pre_h);
  q_dec_d.CopyFromHost(q_dec_h);
  k_dec_d.CopyFromHost(k_dec_h);
  v_dec_d.CopyFromHost(v_dec_h);

  REQUIRE(r4dx_moss_kv_append_bf16(reinterpret_cast<int64_t>(k_pre_d.data()),
                                   reinterpret_cast<int64_t>(v_pre_d.data()),
                                   reinterpret_cast<int64_t>(k_cache.data()),
                                   reinterpret_cast<int64_t>(v_cache.data()), 0, T_pre, KVh, Hd,
                                   st) == 0);
  REQUIRE(r4dx_moss_causal_gqa_prefill_bf16(
              reinterpret_cast<int64_t>(q_pre_d.data()), reinterpret_cast<int64_t>(k_cache.data()),
              reinterpret_cast<int64_t>(v_cache.data()), reinterpret_cast<int64_t>(out_pre_d.data()),
              0, T_pre, Qh, KVh, Hd, scale, st) == 0);

  REQUIRE(r4dx_moss_kv_append_bf16(reinterpret_cast<int64_t>(k_dec_d.data()),
                                   reinterpret_cast<int64_t>(v_dec_d.data()),
                                   reinterpret_cast<int64_t>(k_cache.data()),
                                   reinterpret_cast<int64_t>(v_cache.data()), T_pre, 1, KVh, Hd,
                                   st) == 0);
  REQUIRE(r4dx_moss_causal_gqa_decode_dev_bf16(
              reinterpret_cast<int64_t>(q_dec_d.data()), reinterpret_cast<int64_t>(k_cache.data()),
              reinterpret_cast<int64_t>(v_cache.data()), reinterpret_cast<int64_t>(out_dec_d.data()),
              reinterpret_cast<int64_t>(pos_d.data()), Qh, KVh, Hd, scale, st) == 0);
  s.Synchronize();

  const auto pre_got = out_pre_d.CopyToHost();
  const auto dec_got = out_dec_d.CopyToHost();

  std::vector<uint16_t> k_all = k_pre_h;
  k_all.insert(k_all.end(), k_dec_h.begin(), k_dec_h.end());
  std::vector<uint16_t> v_all = v_pre_h;
  v_all.insert(v_all.end(), v_dec_h.begin(), v_dec_h.end());

  auto run_ref = [&](const std::vector<uint16_t>& q_buf, int pos0, int T_q) {
    std::vector<float> ref(q_buf.size(), 0.0f);
    for (int qh = 0; qh < Qh; ++qh) {
      int kvh = qh / (Qh / KVh);
      for (int t = 0; t < T_q; ++t) {
        int qpos = pos0 + t;
        std::vector<float> sc(qpos + 1);
        float m = -1e30f;
        for (int kp = 0; kp <= qpos; ++kp) {
          float dot = 0.0f;
          for (int d = 0; d < Hd; ++d) {
            dot += Bf16ToFloat(q_buf[(t * Qh + qh) * Hd + d]) *
                   Bf16ToFloat(k_all[(kp * KVh + kvh) * Hd + d]);
          }
          sc[kp] = dot * scale;
          if (sc[kp] > m) m = sc[kp];
        }
        double sum_e = 0.0;
        for (int kp = 0; kp <= qpos; ++kp) {
          sc[kp] = std::exp(sc[kp] - m);
          sum_e += sc[kp];
        }
        for (int d = 0; d < Hd; ++d) {
          double acc = 0.0;
          for (int kp = 0; kp <= qpos; ++kp) {
            acc += sc[kp] * Bf16ToFloat(v_all[(kp * KVh + kvh) * Hd + d]);
          }
          ref[(t * Qh + qh) * Hd + d] = static_cast<float>(acc / sum_e);
        }
      }
    }
    return ref;
  };

  CheckBf16Ref(run_ref(q_pre_h, 0, T_pre), pre_got, 1e-2, 0.05, pre_label);
  CheckBf16Ref(run_ref(q_dec_h, T_pre, 1), dec_got, 1e-2, 0.05,
               T_pre == 75 ? "causal_gqa_decode_dev_75" : "causal_gqa_decode_dev_512");
}

void TestLmHeadPenalizedArgmax(Stream& s) {
  const int64_t st = reinterpret_cast<int64_t>(s.get());
  const int K = 1024, vocab = 151936;
  const auto x_h = RandBf16(K, 901, 0.25f);
  const auto w_h = RandBf16(static_cast<size_t>(vocab) * K, 902, 0.25f);

  std::vector<float> logits(vocab);
  int32_t raw_top = 0;
  for (int n = 0; n < vocab; ++n) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += Bf16ToFloat(x_h[k]) * Bf16ToFloat(w_h[static_cast<size_t>(n) * K + k]);
    logits[n] = acc;
    if (logits[n] > logits[raw_top]) raw_top = n;
  }

  std::vector<uint8_t> seen_h(vocab, 0);
  seen_h[raw_top] = 1;
  std::vector<int32_t> fcnt_h(vocab, 0);
  fcnt_h[raw_top] = 10;  // push raw_top way down so second-best wins

  const float rep_p = 1.10f, freq_a = 0.50f;
  int32_t ref_best = 0;
  float ref_best_v = -1e30f;
  for (int n = 0; n < vocab; ++n) {
    float v = logits[n];
    if (seen_h[n]) v = (v < 0.0f) ? (v * rep_p) : (v / rep_p);
    if (fcnt_h[n] > 0) v -= freq_a * fcnt_h[n];
    if (v > ref_best_v) {
      ref_best_v = v;
      ref_best = n;
    }
  }
  REQUIRE(ref_best != raw_top);

  DeviceBuffer<uint16_t> x_d(K), w_d(w_h.size());
  DeviceBuffer<uint8_t> seen_d(vocab);
  DeviceBuffer<int32_t> fcnt_d(vocab), p_id(512), out_tok(1);
  DeviceBuffer<float> p_val(512);
  x_d.CopyFromHost(x_h);
  w_d.CopyFromHost(w_h);
  seen_d.CopyFromHost(seen_h);
  fcnt_d.CopyFromHost(fcnt_h);

  REQUIRE(r4dx_moss_lm_head_penalized_argmax_f32(
              reinterpret_cast<int64_t>(x_d.data()), reinterpret_cast<int64_t>(w_d.data()),
              reinterpret_cast<int64_t>(seen_d.data()), reinterpret_cast<int64_t>(fcnt_d.data()),
              reinterpret_cast<int64_t>(p_val.data()), reinterpret_cast<int64_t>(p_id.data()),
              reinterpret_cast<int64_t>(out_tok.data()), K, vocab, rep_p, freq_a, st) == 0);
  s.Synchronize();

  int32_t got_tok = -1;
  out_tok.CopyToHost(&got_tok, 1);
  std::printf("[gpu] %-32s ref=%d got=%d\n", "lm_head_penalized_argmax", ref_best, got_tok);
  REQUIRE(got_tok == ref_best);
}

void TestCausalGqaSplitCase(int kv_len, int splits, Stream& s, const char* label) {
  const int64_t st = reinterpret_cast<int64_t>(s.get());
  const int Qh = 16, KVh = 8, Hd = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));

  const auto q_h = RandBf16(Qh * Hd, 931 + kv_len, 0.5f);
  const auto k_h = RandBf16(static_cast<size_t>(kv_len) * KVh * Hd, 932 + kv_len, 0.5f);
  const auto v_h = RandBf16(static_cast<size_t>(kv_len) * KVh * Hd, 933 + kv_len, 0.5f);

  DeviceBuffer<uint16_t> q_d(q_h.size()), kc(k_h.size()), vc(v_h.size()), out_d(Qh * Hd);
  DeviceBuffer<float> partial(static_cast<size_t>(Qh) * splits * 130);
  DeviceBuffer<int32_t> pos_d(1);
  const int32_t pos = kv_len - 1;
  q_d.CopyFromHost(q_h);
  kc.CopyFromHost(k_h);
  vc.CopyFromHost(v_h);
  pos_d.CopyFromHost(&pos, 1);

  REQUIRE(r4dx_moss_causal_gqa_decode_split_dev_bf16(
              reinterpret_cast<int64_t>(q_d.data()), reinterpret_cast<int64_t>(kc.data()),
              reinterpret_cast<int64_t>(vc.data()), reinterpret_cast<int64_t>(out_d.data()),
              reinterpret_cast<int64_t>(partial.data()), reinterpret_cast<int64_t>(pos_d.data()), Qh,
              KVh, Hd, splits, scale, st) == 0);
  s.Synchronize();
  const auto got = out_d.CopyToHost();

  std::vector<float> ref(Qh * Hd, 0.0f);
  for (int qh = 0; qh < Qh; ++qh) {
    const int kvh = qh / (Qh / KVh);
    std::vector<float> sc(kv_len);
    float m = -1e30f;
    for (int kp = 0; kp < kv_len; ++kp) {
      float dot = 0.0f;
      for (int d = 0; d < Hd; ++d) {
        dot += Bf16ToFloat(q_h[qh * Hd + d]) * Bf16ToFloat(k_h[(kp * KVh + kvh) * Hd + d]);
      }
      sc[kp] = dot * scale;
      if (sc[kp] > m) m = sc[kp];
    }
    double sum_e = 0.0;
    for (int kp = 0; kp < kv_len; ++kp) {
      sc[kp] = std::exp(sc[kp] - m);
      sum_e += sc[kp];
    }
    for (int d = 0; d < Hd; ++d) {
      double acc = 0.0;
      for (int kp = 0; kp < kv_len; ++kp) {
        acc += sc[kp] * Bf16ToFloat(v_h[(kp * KVh + kvh) * Hd + d]);
      }
      ref[qh * Hd + d] = static_cast<float>(acc / sum_e);
    }
  }
  CheckBf16Ref(ref, got, 1e-2, 0.05, label);
}

void TestFusedResRmsMatvecsAndStep(Stream& s) {
  const int64_t st = reinterpret_cast<int64_t>(s.get());
  const int K = 1024, Q_dim = 2048, KV_dim = 1024, Tot = 4096, I = 3072;
  const float eps = 1e-6f;

  // 1. r4dx_moss_res_rms_matvec_qkv_m1_bf16 with sub == 0 and sub != 0
  {
    const auto h_h = RandBf16(K, 951);
    const auto sub_h = RandBf16(K, 952);
    const auto nw_h = RandBf16(K, 953);
    const auto w_h = RandBf16(static_cast<size_t>(Tot) * K, 954);
    DeviceBuffer<uint16_t> h_d(K), sub_d(K), hout_d(K), nw_d(K), w_d(w_h.size());
    DeviceBuffer<uint16_t> q_d(Q_dim), k_d(KV_dim), v_d(KV_dim);
    h_d.CopyFromHost(h_h);
    sub_d.CopyFromHost(sub_h);
    nw_d.CopyFromHost(nw_h);
    w_d.CopyFromHost(w_h);

    auto compute_norm = [&](bool with_sub, std::vector<float>* h_ref, std::vector<float>* x_norm) {
      h_ref->resize(K);
      x_norm->resize(K);
      double ss = 0.0;
      for (int i = 0; i < K; ++i) {
        float v = Bf16ToFloat(h_h[i]) + (with_sub ? Bf16ToFloat(sub_h[i]) : 0.0f);
        (*h_ref)[i] = v;
        ss += static_cast<double>(v) * v;
      }
      const float rstd = static_cast<float>(1.0 / std::sqrt(ss / K + eps));
      for (int i = 0; i < K; ++i) {
        (*x_norm)[i] = Bf16ToFloat(FloatToBf16((*h_ref)[i] * rstd * Bf16ToFloat(nw_h[i])));
      }
    };

    // Case A: sub == 0
    REQUIRE(r4dx_moss_res_rms_matvec_qkv_m1_bf16(
                reinterpret_cast<int64_t>(h_d.data()), 0, 0, reinterpret_cast<int64_t>(nw_d.data()),
                reinterpret_cast<int64_t>(w_d.data()), reinterpret_cast<int64_t>(q_d.data()),
                reinterpret_cast<int64_t>(k_d.data()), reinterpret_cast<int64_t>(v_d.data()), K,
                Q_dim, KV_dim, eps, st) == 0);
    s.Synchronize();
    std::vector<float> h_ref, x_norm;
    compute_norm(false, &h_ref, &x_norm);
    std::vector<float> qkv_ref(Tot, 0.0f);
    for (int n = 0; n < Tot; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) acc += x_norm[k] * Bf16ToFloat(w_h[n * K + k]);
      qkv_ref[n] = acc;
    }
    std::vector<uint16_t> got_all;
    auto qg = q_d.CopyToHost(), kg = k_d.CopyToHost(), vg = v_d.CopyToHost();
    got_all.insert(got_all.end(), qg.begin(), qg.end());
    got_all.insert(got_all.end(), kg.begin(), kg.end());
    got_all.insert(got_all.end(), vg.begin(), vg.end());
    CheckBf16Ref(qkv_ref, got_all, 1e-2, 0.05, "res_rms_matvec_qkv_nosub");

    // Case B: sub != 0, writing hidden_out
    REQUIRE(r4dx_moss_res_rms_matvec_qkv_m1_bf16(
                reinterpret_cast<int64_t>(h_d.data()), reinterpret_cast<int64_t>(sub_d.data()),
                reinterpret_cast<int64_t>(hout_d.data()), reinterpret_cast<int64_t>(nw_d.data()),
                reinterpret_cast<int64_t>(w_d.data()), reinterpret_cast<int64_t>(q_d.data()),
                reinterpret_cast<int64_t>(k_d.data()), reinterpret_cast<int64_t>(v_d.data()), K,
                Q_dim, KV_dim, eps, st) == 0);
    s.Synchronize();
    compute_norm(true, &h_ref, &x_norm);
    for (int n = 0; n < Tot; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) acc += x_norm[k] * Bf16ToFloat(w_h[n * K + k]);
      qkv_ref[n] = acc;
    }
    got_all.clear();
    qg = q_d.CopyToHost();
    kg = k_d.CopyToHost();
    vg = v_d.CopyToHost();
    got_all.insert(got_all.end(), qg.begin(), qg.end());
    got_all.insert(got_all.end(), kg.begin(), kg.end());
    got_all.insert(got_all.end(), vg.begin(), vg.end());
    CheckBf16Ref(h_ref, hout_d.CopyToHost(), 1e-2, 0.05, "res_rms_qkv_hidden_out");
    CheckBf16Ref(qkv_ref, got_all, 1e-2, 0.05, "res_rms_matvec_qkv_sub");
  }

  // 2. r4dx_moss_res_rms_matvec_gate_up_silu_m1_bf16
  {
    const auto h_h = RandBf16(K, 961);
    const auto sub_h = RandBf16(K, 962);
    const auto nw_h = RandBf16(K, 963);
    const auto w_h = RandBf16(static_cast<size_t>(2 * I) * K, 964);
    DeviceBuffer<uint16_t> h_d(K), sub_d(K), hout_d(K), nw_d(K), w_d(w_h.size()), act_d(I);
    h_d.CopyFromHost(h_h);
    sub_d.CopyFromHost(sub_h);
    nw_d.CopyFromHost(nw_h);
    w_d.CopyFromHost(w_h);

    REQUIRE(r4dx_moss_res_rms_matvec_gate_up_silu_m1_bf16(
                reinterpret_cast<int64_t>(h_d.data()), reinterpret_cast<int64_t>(sub_d.data()),
                reinterpret_cast<int64_t>(hout_d.data()), reinterpret_cast<int64_t>(nw_d.data()),
                reinterpret_cast<int64_t>(w_d.data()), reinterpret_cast<int64_t>(act_d.data()), K,
                I, eps, st) == 0);
    s.Synchronize();

    std::vector<float> h_ref(K), x_norm(K);
    double ss = 0.0;
    for (int i = 0; i < K; ++i) {
      h_ref[i] = Bf16ToFloat(h_h[i]) + Bf16ToFloat(sub_h[i]);
      ss += static_cast<double>(h_ref[i]) * h_ref[i];
    }
    const float rstd = static_cast<float>(1.0 / std::sqrt(ss / K + eps));
    for (int i = 0; i < K; ++i) {
      x_norm[i] = Bf16ToFloat(FloatToBf16(h_ref[i] * rstd * Bf16ToFloat(nw_h[i])));
    }
    std::vector<float> act_ref(I);
    for (int i = 0; i < I; ++i) {
      float g = 0.0f, u = 0.0f;
      for (int k = 0; k < K; ++k) {
        g += x_norm[k] * Bf16ToFloat(w_h[i * K + k]);
        u += x_norm[k] * Bf16ToFloat(w_h[(I + i) * K + k]);
      }
      act_ref[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    CheckBf16Ref(h_ref, hout_d.CopyToHost(), 1e-2, 0.05, "res_rms_gu_hidden_out");
    CheckBf16Ref(act_ref, act_d.CopyToHost(), 1e-2, 0.05, "res_rms_matvec_gate_up_silu");
  }

  // 3. r4dx_moss_lm_head_res_rms_penalized_argmax_step_f32
  {
    const int vocab = 151936;
    const auto h_h = RandBf16(K, 971, 0.25f);
    const auto sub_h = RandBf16(K, 972, 0.25f);
    const auto nw_h = RandBf16(K, 973, 0.5f);
    const auto w_h = RandBf16(static_cast<size_t>(vocab) * K, 974, 0.25f);

    double ss = 0.0;
    std::vector<float> hv(K);
    for (int i = 0; i < K; ++i) {
      hv[i] = Bf16ToFloat(h_h[i]) + Bf16ToFloat(sub_h[i]);
      ss += static_cast<double>(hv[i]) * hv[i];
    }
    const float rstd = static_cast<float>(1.0 / std::sqrt(ss / K + eps));
    std::vector<float> xn(K);
    for (int i = 0; i < K; ++i) {
      xn[i] = Bf16ToFloat(FloatToBf16(hv[i] * rstd * Bf16ToFloat(nw_h[i])));
    }

    int32_t raw_top = 0;
    std::vector<float> logits(vocab);
    for (int n = 0; n < vocab; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) acc += xn[k] * Bf16ToFloat(w_h[static_cast<size_t>(n) * K + k]);
      logits[n] = acc;
      if (logits[n] > logits[raw_top]) raw_top = n;
    }

    std::vector<uint8_t> seen_h(vocab, 0), struct_h(vocab, 0);
    seen_h[raw_top] = 1;
    std::vector<int32_t> fcnt_h(vocab, 0);
    fcnt_h[raw_top] = 10;
    const float rep_p = 1.10f, freq_a = 0.50f;
    int32_t ref_best = 0;
    float ref_v = -1e30f;
    for (int n = 0; n < vocab; ++n) {
      float v = logits[n];
      if (seen_h[n]) v = (v < 0.0f) ? (v * rep_p) : (v / rep_p);
      if (fcnt_h[n] > 0) v -= freq_a * fcnt_h[n];
      if (v > ref_v) {
        ref_v = v;
        ref_best = n;
      }
    }
    REQUIRE(ref_best != raw_top);

    DeviceBuffer<uint16_t> h_d(K), sub_d(K), nw_d(K), w_d(w_h.size());
    DeviceBuffer<uint8_t> seen_d(vocab), struct_d(vocab);
    DeviceBuffer<int32_t> fcnt_d(vocab), ring_d(64), rhead_d(1), rfill_d(1), p_id(512), tok_d(1),
        pos_d(1);
    DeviceBuffer<float> p_val(512);
    h_d.CopyFromHost(h_h);
    sub_d.CopyFromHost(sub_h);
    nw_d.CopyFromHost(nw_h);
    w_d.CopyFromHost(w_h);
    seen_d.CopyFromHost(seen_h);
    struct_d.CopyFromHost(struct_h);
    fcnt_d.CopyFromHost(fcnt_h);
    ring_d.ZeroAsync(s);
    rhead_d.ZeroAsync(s);
    rfill_d.ZeroAsync(s);
    const int32_t init_pos = 100;
    pos_d.CopyFromHost(&init_pos, 1);

    REQUIRE(r4dx_moss_lm_head_res_rms_penalized_argmax_step_f32(
                reinterpret_cast<int64_t>(h_d.data()), reinterpret_cast<int64_t>(sub_d.data()),
                reinterpret_cast<int64_t>(nw_d.data()), reinterpret_cast<int64_t>(w_d.data()),
                reinterpret_cast<int64_t>(seen_d.data()),
                reinterpret_cast<int64_t>(struct_d.data()),
                reinterpret_cast<int64_t>(ring_d.data()),
                reinterpret_cast<int64_t>(fcnt_d.data()),
                reinterpret_cast<int64_t>(rhead_d.data()),
                reinterpret_cast<int64_t>(rfill_d.data()),
                reinterpret_cast<int64_t>(p_val.data()), reinterpret_cast<int64_t>(p_id.data()),
                reinterpret_cast<int64_t>(tok_d.data()), reinterpret_cast<int64_t>(pos_d.data()), K,
                vocab, eps, rep_p, freq_a, 64, st) == 0);
    s.Synchronize();

    int32_t got_tok = -1, got_pos = -1, got_rfill = -1;
    tok_d.CopyToHost(&got_tok, 1);
    pos_d.CopyToHost(&got_pos, 1);
    rfill_d.CopyToHost(&got_rfill, 1);
    const auto seen_after = seen_d.CopyToHost();
    const auto fcnt_after = fcnt_d.CopyToHost();
    std::printf("[gpu] %-32s ref=%d got=%d pos=%d\n", "lm_head_res_rms_step", ref_best, got_tok,
                got_pos);
    REQUIRE(got_tok == ref_best);
    REQUIRE(got_pos == init_pos + 1);
    REQUIRE(got_rfill == 1);
    REQUIRE(seen_after[got_tok] == 1);
    REQUIRE(fcnt_after[got_tok] == 1);
  }
}

}  // namespace

int main() {
  R4DX_HIP_CHECK(hipSetDevice(0));
  Stream s;

  TestGemmCase(1, 1024, 1024, s, "gemm_M1_K1024_N1024");
  TestGemmCase(17, 240, 1024, s, "gemm_M17_K240_N1024");
  TestGemmCase(64, 3072, 1024, s, "gemm_M64_K3072_N1024");
  TestGemmCase(250, 4096, 1024, s, "gemm_M250_K4096_N1024");
  TestGemmCase(1500, 1024, 4096, s, "gemm_M1500_K1024_N4096");
  TestGemmEpilogue(s);

  TestConvIm2Col(s);
  TestWhisperAttn(128, s, "whisper_attn_T128");
  TestWhisperAttn(1500, s, "whisper_attn_T1500");
  TestSiluAndScatter(s);
  TestMatvecsAndPrecore(s);
  TestCausalGqa(75, s, "causal_gqa_prefill_75");
  TestCausalGqa(512, s, "causal_gqa_prefill_512");
  TestCausalGqaSplitCase(3, 8, s, "causal_gqa_split_dev_3");
  TestCausalGqaSplitCase(75, 8, s, "causal_gqa_split_dev_75");
  TestCausalGqaSplitCase(512, 8, s, "causal_gqa_split_dev_512");
  TestLmHeadPenalizedArgmax(s);
  TestFusedResRmsMatvecsAndStep(s);

  std::printf("ALL test_moss_kernels CHECKS PASSED\n");
  return 0;
}
