// test_gemm_w4a4_decode_gpu: libr4d's dense small-M w4a4 decode GEMM (r4d_gemm_w4a4_decode,
// third_party/libr4d/r4d_gemm_w4a4_nt_m256.hip, wired into ApplyLinear for m < 128) against the exact
// fp64 contract chain, on weights built by the converter's own packers (r4d_w4a4_quant_act up front,
// then the GEMM over the A4/SA fragments -- FoldW4a4Rotation with svh = 1
// or a non-trivial svh, QuantizeW4A4, PackW4A4Nibbles, PackW4A4Scales,
// src/convert/include/r4dx_convert/quant_w4a4.hpp) from deterministic-seed random weights and random
// bf16 activations:
//
//   accuracy     every shape below: every bf16 element within 2 ulp of the fp64 reference
//                (dequantized packed weights q = stored ^ 8, w = scale * (q - zp) with
//                zp = zoff + 8; symmetric per-(row,128) activation quant; matmul; FWHT-128 per
//                128-col block; *svh; one bf16 rounding) and relL2 < 1e-2; the K-split partials
//                meet in ws through zeroed tickets (tickets reset checked), and an end-to-end
//                sanity of the kernel output against the plain bf16 W@x (relL2 < 0.25, the
//                int4-noise bound, cf. the convert test's 0.134).
//   refusals     the check names K % 128, N % 128 and M <= 0; a decode with M <= 0 launches nothing.
//   rows         the model's own dense shapes (N,K) in (2048,512), (4096,2048), (2048,8192),
//                (2048,4096) at M = 1, plus (3,512,256), (17,2048,512), (40,256,256), (1,256,128)
//                and (2,4096,2048): the 17- and 40-row shapes cover partial 16-row blocks.
//
// Skips (77) when there is no HIP device. Needs no golden data. Device 1 only, through the ctest
// environment (HIP_VISIBLE_DEVICES=1).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "r4d.h"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/r4d.hpp"
#include "r4dx_convert/quant_w4a4.hpp"

namespace {

using r4dx::core::Bf16ToFloat;
using r4dx::core::F16ToFloat;
using r4dx::core::FloatToBf16;

int g_fail = 0;
#define CHECK(cond, ...)                                                    \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                      \
      std::printf(__VA_ARGS__);                                             \
      std::printf("\n");                                                    \
      ++g_fail;                                                             \
    }                                                                       \
  } while (0)
#define HIP(x)                                                                            \
  do {                                                                                    \
    const hipError_t e_ = (x);                                                            \
    if (e_ != hipSuccess) {                                                               \
      std::printf("HIP error %s at %d: %s\n", #x, __LINE__, hipGetErrorString(e_));       \
      return 2;                                                                           \
    }                                                                                     \
  } while (0)

template <typename T>
T* DevAlloc(size_t n) {
  T* p = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)) != hipSuccess) return nullptr;
  return p;
}

// Ordered-integer ulp distance between two bf16 bit patterns (zeros normalized: +0 == -0).
int UlpDist(uint16_t a, uint16_t b) {
  if ((a & 0x7FFFu) == 0) a = 0;
  if ((b & 0x7FFFu) == 0) b = 0;
  const uint16_t oa = (a & 0x8000u) ? static_cast<uint16_t>(~a) : static_cast<uint16_t>(a ^ 0x8000u);
  const uint16_t ob = (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
  return oa >= ob ? oa - ob : ob - oa;
}

// The exact fp64 contract chain: dequantize the PACKED weights (q = stored ^ 8,
// w = scale * (q - zp), zp = zoff + 8), quantize the bf16 activations per (row, 128) symmetric over
// [-8, 7], matmul in fp64, FWHT-128 per 128-col block, *svh, one bf16 rounding.
void RefDecode(const std::vector<uint16_t>& xb, const std::vector<uint32_t>& wq,
               const std::vector<uint32_t>& wsz, const std::vector<float>& svh, int M, int K, int N,
               std::vector<uint16_t>& out) {
  const int gpr = K / 128, nkb32 = K / 32;
  std::vector<double> W((size_t)N * K);
  for (int n = 0; n < N; ++n)
    for (int g = 0; g < gpr; ++g) {
      const unsigned zw = wsz[((size_t)(n >> 4) * gpr + g) * 16 + (n & 15)];
      const double sc = F16ToFloat(static_cast<uint16_t>(zw & 0xFFFFu));
      const double zoff = F16ToFloat(static_cast<uint16_t>(zw >> 16));
      const double zp = zoff + 8.0;
      for (int k = 0; k < 128; ++k) {
        // the iu4 K=32 fragment map: tile n >> 4, block (g * 128 + k) / 32, lane and reg from the
        // global k, nibble k & 7 (LSB first) -- mirrors w4a4_frag_word / PackW4A4Nibbles.
        const int kk = g * 128 + k;
        const int lane = (n & 15) + 16 * ((kk >> 4) & 1);
        const size_t wi = (((size_t)(n >> 4) * nkb32 + kk / 32) * 32 + lane) * 2 + ((kk >> 3) & 1);
        const unsigned stored = (wq[wi] >> (4 * (kk & 7))) & 0xFu;
        W[(size_t)n * K + kk] = sc * ((double)(stored ^ 8u) - zp);
      }
    }
  std::vector<double> C((size_t)M * N, 0.0);
  for (int m = 0; m < M; ++m)
    for (int g = 0; g < gpr; ++g) {
      double amax = 0.0;
      for (int k = 0; k < 128; ++k)
        amax = fmax(amax, fabs((double)Bf16ToFloat(xb[(size_t)m * K + g * 128 + k])));
      const double s = amax > 0.0 ? amax / 8.0 : 0.0;
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < 128; ++k) {
          const double xv = Bf16ToFloat(xb[(size_t)m * K + g * 128 + k]);
          const int qa = s > 0.0 ? std::max(-8, std::min(7, (int)std::rint(xv / s))) : 0;
          acc += (double)qa * W[(size_t)n * K + g * 128 + k];
        }
        C[(size_t)m * N + n] += s * acc;
      }
    }
  out.assign((size_t)M * N, 0);
  for (int m = 0; m < M; ++m)
    for (int gb = 0; gb < N / 128; ++gb) {
      double v[128];
      for (int j = 0; j < 128; ++j) v[j] = C[(size_t)m * N + gb * 128 + j];
      for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += h << 1)
          for (int j = 0; j < h; ++j) {
            const double a = v[i + j], b = v[i + j + h];
            v[i + j] = a + b;
            v[i + j + h] = a - b;
          }
      for (int j = 0; j < 128; ++j)
        out[(size_t)m * N + gb * 128 + j] = FloatToBf16((float)(v[j] * svh[gb * 128 + j]));
    }
}

int RunCase(int M, int K, int N, uint32_t seed, bool trivial_svh) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.8f);
  std::vector<float> W((size_t)N * K);
  for (size_t i = 0; i < W.size(); ++i) W[i] = nd(rng);
  std::vector<float> svh(N);
  if (trivial_svh) {
    for (int n = 0; n < N; ++n) svh[n] = 1.0f;
  } else {
    for (int n = 0; n < N; ++n) svh[n] = (rng() & 1 ? -1.f : 1.f) * (0.5f + (rng() % 1000) / 1000.f);
  }
  // The converter's own chain: output-side fold, asymmetric int4 quant, fragment-map packing.
  std::vector<float> Qp;
  r4dx_convert::FoldW4a4Rotation(W.data(), N, K, trivial_svh ? nullptr : svh.data(), Qp, 4);
  std::vector<uint8_t> q;
  std::vector<float> scale;
  std::vector<uint8_t> zero;
  r4dx_convert::QuantizeW4A4(Qp.data(), N, K, 4, q, scale, zero);
  const std::vector<uint32_t> wq = r4dx_convert::PackW4A4Nibbles(q, N, K, 4);
  const std::vector<uint32_t> wsz = r4dx_convert::PackW4A4Scales(scale, zero, N, K);
  // Random bf16 activations, with one all-zero (row, 128) block when K allows it (the s = 0 path).
  std::vector<uint16_t> xb((size_t)M * K);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = FloatToBf16(nd(rng));
  if (K >= 256) {
    for (int k = 0; k < 128; ++k) xb[(size_t)(M - 1) * K + K - 128 + k] = 0;
  }

  const size_t ws_floats = r4d_gemm_w4a4_decode_ws_bytes(M, K, N) / sizeof(float);
  const size_t tk_elems = r4d_gemm_w4a4_decode_tickets_bytes(M, N) / sizeof(unsigned);
  uint32_t* dwq = DevAlloc<uint32_t>(wq.size());
  uint32_t* dwsz = DevAlloc<uint32_t>(wsz.size());
  float* dsvh = DevAlloc<float>(svh.size());
  uint16_t* dxb = DevAlloc<uint16_t>(xb.size());
  const int rb = (M + 15) / 16;
  uint32_t* da4 = DevAlloc<uint32_t>((size_t)rb * 16 * (size_t)K / 8);
  float* dsa = DevAlloc<float>((size_t)(K / 128) * (size_t)M);
  uint16_t* dout = DevAlloc<uint16_t>((size_t)M * N);
  float* dws = DevAlloc<float>(ws_floats);
  unsigned* dtk = DevAlloc<unsigned>(tk_elems);
  if (!dwq || !dwsz || !dsvh || !dxb || !da4 || !dsa || !dout || !dws || !dtk) {
    std::printf("SKIP: device alloc failed (M %d K %d N %d)\n", M, K, N);
    return 77;
  }
  HIP(hipMemcpy(dwq, wq.data(), wq.size() * 4, hipMemcpyHostToDevice));
  HIP(hipMemcpy(dwsz, wsz.data(), wsz.size() * 4, hipMemcpyHostToDevice));
  HIP(hipMemcpy(dsvh, svh.data(), svh.size() * 4, hipMemcpyHostToDevice));
  HIP(hipMemcpy(dxb, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
  HIP(hipMemset(dout, 0xFF, (size_t)M * N * 2));
  HIP(hipMemset(dtk, 0, tk_elems * 4));
  // The activation is quantized once, up front (what ApplyLinear runs per chunk); the GEMM reads
  // the A4/SA fragments. sa_stride = M: the producer writes exactly the M rows, the GEMM reads
  // rows < M only.
  r4dx::core::r4d::W4a4QuantAct(dxb, da4, dsa, M, K, M, nullptr);
  HIP(hipDeviceSynchronize());
  r4dx::core::r4d::GemmW4a4Decode(dwq, dwsz, dsvh, da4, dsa, dout, dws, dtk, M, K, N, M, nullptr);
  HIP(hipDeviceSynchronize());
  std::vector<uint16_t> got((size_t)M * N);
  HIP(hipMemcpy(got.data(), dout, got.size() * 2, hipMemcpyDeviceToHost));
  std::vector<unsigned> tk(tk_elems);
  HIP(hipMemcpy(tk.data(), dtk, tk.size() * 4, hipMemcpyDeviceToHost));
  (void)hipFree(dwq);
  (void)hipFree(dwsz);
  (void)hipFree(dsvh);
  (void)hipFree(dxb);
  (void)hipFree(da4);
  (void)hipFree(dsa);
  (void)hipFree(dout);
  (void)hipFree(dws);
  (void)hipFree(dtk);
  for (size_t i = 0; i < tk.size(); ++i) CHECK(tk[i] == 0, "ticket %zu not reset", i);

  std::vector<uint16_t> ref;
  RefDecode(xb, wq, wsz, svh, M, K, N, ref);
  int worst_ulp = 0;
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    worst_ulp = std::max(worst_ulp, UlpDist(got[i], ref[i]));
    const double g = Bf16ToFloat(got[i]), r = Bf16ToFloat(ref[i]);
    num += (g - r) * (g - r);
    den += r * r;
  }
  const double rel_l2 = std::sqrt(num / (den > 0 ? den : 1));
  // End-to-end sanity: the kernel output against the plain bf16 W@x (the fold + FWHT reproduce the
  // linear pre-quantization, up to int4 noise).
  double n2 = 0, d2 = 0;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += (double)W[(size_t)n * K + k] * Bf16ToFloat(xb[(size_t)m * K + k]);
      const double g = Bf16ToFloat(got[(size_t)m * N + n]);
      n2 += (g - acc) * (g - acc);
      d2 += acc * acc;
    }
  const double e2e = std::sqrt(n2 / (d2 > 0 ? d2 : 1));
  std::printf("    M %-3d K %-5d N %-5d svh %-8s: worst %d ulp, relL2 %.3e, e2e-vs-bf16 %.3e\n", M, K, N,
              trivial_svh ? "1" : "nontriv", worst_ulp, rel_l2, e2e);
  CHECK(worst_ulp <= 2, "M %d K %d N %d: worst %d ulp > 2", M, K, N, worst_ulp);
  CHECK(rel_l2 < 1e-2, "M %d K %d N %d: relL2 %.3e >= 1e-2", M, K, N, rel_l2);
  CHECK(e2e < 0.25, "M %d K %d N %d: e2e relL2 %.3e >= 0.25", M, K, N, e2e);
  return 0;
}

  }  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  if (hipSetDevice(0) != hipSuccess) {
    std::printf("SKIP: hipSetDevice(0) failed\n");
    return 77;
  }
  // Host-side refusals: the check names the first rule a launch would break.
  {
    CHECK(r4d_gemm_w4a4_decode_check(1, 256, 128) == nullptr, "M 1 K 256 N 128 must be legal");
    const char* m0 = r4d_gemm_w4a4_decode_check(0, 256, 128);
    CHECK(m0 != nullptr && std::strstr(m0, "M") != nullptr, "M = 0 must be refused: %s",
          m0 ? m0 : "(accepted)");
    const char* badk = r4d_gemm_w4a4_decode_check(1, 100, 128);
    CHECK(badk != nullptr && std::strstr(badk, "K") != nullptr, "K = 100 must be refused: %s",
          badk ? badk : "(accepted)");
    const char* badn = r4d_gemm_w4a4_decode_check(1, 128, 100);
    CHECK(badn != nullptr && std::strstr(badn, "N") != nullptr, "N = 100 must be refused: %s",
          badn ? badn : "(accepted)");
  // M <= 0 launches nothing (the MoE decode's convention), even with null buffers.
  r4d_gemm_w4a4_decode(0, 0, 0, 0, 0, 0, 0, 0, 0, 256, 128, 0, 0);
  r4d_gemm_w4a4_decode(0, 0, 0, 0, 0, 0, 0, 0, -3, 256, 128, 0, 0);
  std::printf("host checks: refusals name their rule; M <= 0 launches nothing\n");
  }
  // The model's own dense shapes (logged from ApplyLinear: N x K per m < 128 chunk) plus small
  // edge shapes: partial 16-row blocks (17, 40 rows) and a wide K = 4096 / N = 2048 case.
  const struct {
    int M, K, N;
  } kShapes[] = {{1, 2048, 512},   {1, 4096, 2048}, {1, 2048, 8192}, {1, 2048, 4096},
                 {3, 512, 256},    {17, 2048, 512}, {40, 256, 256},  {1, 256, 128},
                 {1, 256, 4096},   {5, 2048, 4096}};
  for (const auto& s : kShapes) {
    const int rc = RunCase(s.M, s.K, s.N, 1000u + (uint32_t)s.M * 7919u + (uint32_t)s.K * 13u +
                                                   (uint32_t)s.N * 29u,
                           false);
    if (rc != 0) return rc;
  }
  // svh = 1 (no output-side vector) and a wide shape with K = 4096 and N = 2048.
  if (RunCase(3, 512, 256, 4242u, true) != 0) return 1;
  if (RunCase(2, 4096, 2048, 777u, false) != 0) return 1;
  if (g_fail != 0) {
    std::printf("test_gemm_w4a4_decode_gpu: %d FAILED\n", g_fail);
    return 1;
  }
  std::printf("test_gemm_w4a4_decode_gpu: PASS (10 shapes + svh=1 + K4096/N2048 vs the fp64 chain)\n");
  return 0;
}
