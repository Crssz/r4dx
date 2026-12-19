// tests/kernels/test_gemm_w4a4_emu.cpp -- pure CPU (no HIP call, no device). Runs the w4a4 prefill GEMM's
// KERNEL SOURCE (third_party/libr4d/r4d_gemm_w4a4_nt_m256.hip, the very source of the production unit,
// compiled as plain C++ with W4A4_EMU: one OS thread per GPU thread, workgroup barriers, shared memory,
// a software iu4 WMMA of the contract's fragment map; see w4a4_host_emu.h) against exact references of
// the w4a4 contract v1:
//   * the fragment-map bijections: (lane, reg, nibble) -> (row, k) of the iu4 K=32 map covers every
//     16 x 32 element once, the accumulator map (lane, e) -> (row, col) covers every 16 x 16 element
//     once, and the fragment word map is a bijection onto the buffer's words;
//   * the kernel, every instantiation (M 128 / 256, skw 2 / 4 / 8, skg, a k-tile tail, two A parts),
//     against the kernel's own fp32 epilogue chain mirrored op for op (byte for byte) and against an
//     exact fp64 reference of the contract formulas (weight dequant scale * (q - zp), act s_a from the
//     symmetric [-8, 7] per-128 quantizer, per-K=32-block epilogue out += acc * (sa * sw) - zoff *
//     rowQA * (sa * sw), FWHT-128 + svh + out_scale): the fp32 chain stays within ~1e-5 of the output
//     RMS of the fp64 reference and the bf16 bytes within its rounding;
//   * the tickets are back at zero after every launch.
// What this does not cover: the hardware (the iu4 WMMA, DPP: the device's job) and the converter /
// loader halves of the layout (the other slices of the w4a4 work).
#define W4A4_EMU 1
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "r4d_gemm_w4a4_nt_m256.hip"   // the production kernel source, as plain C++

namespace {

bool g_ok = true;
int g_checks = 0;
void Check(bool cond, const char* what) {
  ++g_checks;
  if (!cond || std::getenv("W4A4_EMU_VERBOSE")) std::printf("%-110s %s\n", what, cond ? "ok" : "FAIL");
  g_ok = g_ok && cond;
}

unsigned short F32ToF16(float f) { return __builtin_bit_cast(unsigned short, (_Float16)f); }
float F16ToF32(unsigned short h) { return (float)__builtin_bit_cast(_Float16, h); }
float Bf16ToF(unsigned short b) { return __builtin_bit_cast(float, (unsigned)b << 16); }
constexpr float kOutScale = 0.0883883f;

struct Problem {
  int M, K, N;
  std::vector<float> X;                 // [M][K] activations
  std::vector<float> W;                 // [N][K] weights
  std::vector<unsigned char> qa;        // [M][K] symmetric [-8, 7] act codes + 8 (the stored nibble)
  std::vector<float> sa;                // [K/128][M]
  std::vector<unsigned char> qb;        // [N][K] offset-binary 0..15 weight codes
  std::vector<float> wsc;               // [N][K/128] group scales
  std::vector<int> zp;                  // [N][K/128] group zero points
  std::vector<unsigned> a4, wq;         // fragment-map buffers
  std::vector<unsigned> wsz;            // [N/16][K/128][16]
  std::vector<float> svh;
  float out_scale = kOutScale;          // the launch's out_scale (the rotation case runs 1.0)
  std::vector<double> ref64;            // [M][N] exact reference (FWHT + svh + out_scale applied)
};

// the contract's quantizers: weights per (row, group of 128) asymmetric, acts per (row, 128 k)
// symmetric over [-8, 7] (an all-zero block: s = 1, q = 0)
void Quantize(Problem& p) {
  const int nkb = p.K / 128;
  p.qa.assign((size_t)p.M * p.K, 0);
  p.sa.assign((size_t)nkb * p.M, 0.f);
  p.qb.assign((size_t)p.N * p.K, 0);
  p.wsc.assign((size_t)p.N * nkb, 0.f);
  p.zp.assign((size_t)p.N * nkb, 0);
  for (int r = 0; r < p.M; ++r)
    for (int g = 0; g < nkb; ++g) {
      float amax = 0.f;
      for (int k = 0; k < 128; ++k) amax = std::fmax(amax, std::fabs(p.X[(size_t)r * p.K + g * 128 + k]));
      const float s = amax > 0.f ? amax / 8.f : 1.f;
      p.sa[(size_t)g * p.M + r] = s;
      for (int k = 0; k < 128; ++k) {
        const float q = std::rint(p.X[(size_t)r * p.K + g * 128 + k] / s);
        p.qa[(size_t)r * p.K + g * 128 + k] = (unsigned char)(std::max(-8, std::min(7, (int)q)) + 8);
      }
    }
  for (int n = 0; n < p.N; ++n)
    for (int g = 0; g < nkb; ++g) {
      float wmin = p.W[(size_t)n * p.K + g * 128], wmax = wmin;
      for (int k = 1; k < 128; ++k) {
        wmin = std::fmin(wmin, p.W[(size_t)n * p.K + g * 128 + k]);
        wmax = std::fmax(wmax, p.W[(size_t)n * p.K + g * 128 + k]);
      }
      const float sc = (wmax - wmin) / 15.f;
      const int z = std::max(0, std::min(15, (int)std::rint(-wmin / sc)));
      p.wsc[(size_t)n * nkb + g] = sc;
      p.zp[(size_t)n * nkb + g] = z;
      for (int k = 0; k < 128; ++k) {
        const int q = std::max(0, std::min(15, (int)std::rint(p.W[(size_t)n * p.K + g * 128 + k] / sc) + z));
        p.qb[(size_t)n * p.K + g * 128 + k] = (unsigned char)q;
      }
    }
}

// pack the codes into the contract's buffers: A4 / WQ in the iu4 K=32 fragment map, each nibble the
// two's-complement representation of the signed code the WMMA reads back (the acts' q, stored q & 15;
// the weights' q - 8, stored q ^ 8), WSZ in PackW4A16Scales' (tile, group, row-in-tile) order
void Pack(Problem& p) {
  const int nkb32 = p.K / 32, nkb = p.K / 128;
  p.a4.assign((size_t)p.M / 16 * nkb32 * 64, 0u);
  p.wq.assign((size_t)p.N / 16 * nkb32 * 64, 0u);
  p.wsz.assign((size_t)p.N / 16 * nkb * 16, 0u);
  for (int r = 0; r < p.M; ++r)
    for (int k = 0; k < p.K; ++k) {
      const int rt = r / 16, kb = k / 32;
      const int lane = (r & 15) + 16 * ((k >> 4) & 1), reg = (k >> 3) & 1, nib = k & 7;
      // p.qa holds q + 8; the stored nibble is q & 15
      p.a4[w4a4_frag_word(rt, kb, nkb32, lane, reg)] |=
          (unsigned)((p.qa[(size_t)r * p.K + k] - 8) & 0xFu) << (4 * nib);
    }
  for (int n = 0; n < p.N; ++n)
    for (int k = 0; k < p.K; ++k) {
      const int ct = n / 16, kb = k / 32;
      const int lane = (n & 15) + 16 * ((k >> 4) & 1), reg = (k >> 3) & 1, nib = k & 7;
      p.wq[w4a4_frag_word(ct, kb, nkb32, lane, reg)] |= (unsigned)(p.qb[(size_t)n * p.K + k] ^ 8u) << (4 * nib);
    }
  for (int t = 0; t < p.N / 16; ++t)
    for (int g = 0; g < nkb; ++g)
      for (int r = 0; r < 16; ++r) {
        const int n = t * 16 + r;
        const unsigned sc16 = F32ToF16(p.wsc[(size_t)n * nkb + g]);
        const unsigned zo16 = F32ToF16((float)(p.zp[(size_t)n * nkb + g] - 8));
        p.wsz[((size_t)t * nkb + g) * 16 + r] = sc16 | (zo16 << 16);
      }
}

// the exact fp64 reference of the contract: raw = sum_k sa * sw * qa * (qb - zp) per 128 block, then
// FWHT-128, svh, out_scale (all in fp64)
void Ref64(Problem& p) {
  const int nkb = p.K / 128;
  p.ref64.assign((size_t)p.M * p.N, 0.0);
  for (int m = 0; m < p.M; ++m)
    for (int n = 0; n < p.N; ++n) {
      double acc = 0;
      for (int g = 0; g < nkb; ++g) {
        const double sa = p.sa[(size_t)g * p.M + m];
        const double sw = F16ToF32((unsigned short)(p.wsz[((size_t)(n / 16) * nkb + g) * 16 + (n & 15)] & 0xFFFFu));
        const double zoff = F16ToF32((unsigned short)(p.wsz[((size_t)(n / 16) * nkb + g) * 16 + (n & 15)] >> 16));
        for (int k = 0; k < 128; ++k) {
          const int qa = (int)p.qa[(size_t)m * p.K + g * 128 + k] - 8;
          const int qb = (int)p.qb[(size_t)n * p.K + g * 128 + k];
          acc += sa * sw * (double)qa * (double)(qb - 8 - (int)zoff);
        }
      }
      p.ref64[(size_t)m * p.N + n] = acc;
    }
  for (int m = 0; m < p.M; ++m) {
    double v[128];
    for (int g = 0; g < p.N / 128; ++g) {
      for (int j = 0; j < 128; ++j) v[j] = p.ref64[(size_t)m * p.N + g * 128 + j];
      for (int lg = 0; lg < 7; ++lg) {
        const int h = 1 << lg;
        for (int pp = 0; pp < 64; ++pp) {
          const int i = ((pp >> lg) << (lg + 1)) | (pp & (h - 1));
          const double a = v[i], b = v[i + h];
          v[i] = a + b;
          v[i + h] = a - b;
        }
      }
      for (int j = 0; j < 128; ++j) p.ref64[(size_t)m * p.N + g * 128 + j] = v[j] * p.svh[g * 128 + j] * p.out_scale;
    }
  }
}

// the kernel's fp32 epilogue chain, mirrored op for op (per-K=32-block rescale and offset corrections,
// slice order from 0.f, y order from 0.f, the FWHT stages, svh, out_scale, the one bf16 rounding)
void RefFp32Mirror(const Problem& p, int skw, int skg, std::vector<unsigned short>& out,
                   std::vector<float>* mirror32 = nullptr) {
#pragma clang fp contract(off)
  const int nkb32 = p.K / 32, nkb = p.K / 128;
  const int ktb = nkb32 / (skw * skg);
  for (int m = 0; m < p.M; ++m)
    for (int g = 0; g < p.N / 128; ++g) {
      float v[128] = {0.f};
      for (int y = 0; y < skg; ++y) {
        // the kernel's order: the owner of each y sums its SKW slices from 0.f into ws[y], then the
        // last block sums the y partials in y order -- mirror that association exactly
        float vy[128] = {0.f};
        for (int s = 0; s < skw; ++s) {
          float ts[128] = {0.f};
          for (int kb = (y * skw + s) * ktb; kb < (y * skw + s) * ktb + ktb; ++kb) {
            const int kb128 = kb >> 2;
            for (int j = 0; j < 128; ++j) {
              const int n = g * 128 + j;
              int acc = 0, rqa = 0;
              for (int k = 0; k < 32; ++k) {
                const int kk = kb * 32 + k;
                const int qa = (int)p.qa[(size_t)m * p.K + kk] - 8;
                const int qb = (int)p.qb[(size_t)n * p.K + kk];
                acc += qa * (qb - 8);
                rqa += qa;
              }
              const unsigned zw = p.wsz[((size_t)(n / 16) * nkb + kb128) * 16 + (n & 15)];
              const float sc = F16ToF32((unsigned short)(zw & 0xFFFFu));
              const int zoff = (int)F16ToF32((unsigned short)(zw >> 16));
              const float sa = p.sa[(size_t)kb128 * p.M + m];
              const float ssc = sa * sc;
              ts[j] = ts[j] + (float)acc * ssc - (float)(zoff * rqa) * ssc;
            }
          }
          for (int j = 0; j < 128; ++j) vy[j] = vy[j] + ts[j];
        }
        for (int j = 0; j < 128; ++j) v[j] = v[j] + vy[j];
      }
      for (int lg = 0; lg < 7; ++lg) {
        const int h = 1 << lg;
        for (int pp = 0; pp < 64; ++pp) {
          const int i = ((pp >> lg) << (lg + 1)) | (pp & (h - 1));
          const float a = v[i], b = v[i + h];
          v[i] = a + b;
          v[i + h] = a - b;
        }
      }
      for (int j = 0; j < 128; ++j) {
        const float fv = (v[j] * p.svh[g * 128 + j]) * p.out_scale;
        if (mirror32) (*mirror32)[(size_t)m * p.N + g * 128 + j] = fv;
        out[(size_t)m * p.N + g * 128 + j] = w4a4_bf16_rn(fv);
      }
    }
}

void BuildProblem(Problem& p, int M, int K, int N, uint32_t seed) {
  p.M = M; p.K = K; p.N = N;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.8f);
  p.X.resize((size_t)M * K);
  p.W.resize((size_t)N * K);
  for (size_t i = 0; i < p.X.size(); ++i) p.X[i] = nd(rng);
  for (size_t i = 0; i < p.W.size(); ++i) p.W[i] = nd(rng);
  for (int k = 0; k < 128; ++k) { p.X[(size_t)7 * K + 128 + k] = 0.f; }   // an all-zero act block
  p.svh.resize(N);
  for (int n = 0; n < N; ++n) p.svh[n] = (rng() & 1 ? -1.f : 1.f) * (0.5f + (rng() % 1000) / 1000.f);
  Quantize(p);
  Pack(p);
  Ref64(p);
}

}  // namespace

int main() {
  const auto t0 = std::chrono::steady_clock::now();
  char what[256];

  // ---- the fragment-map bijections ------------------------------------------------------------------------
  {
    int cnt[16][32] = {};
    for (int lane = 0; lane < 32; ++lane)
      for (int reg = 0; reg < 2; ++reg)
        for (int nib = 0; nib < 8; ++nib) {
          int row, k;
          w4a4_frag_rc(lane, reg, nib, row, k);
          ++cnt[row][k];
        }
    bool bi = true;
    for (int r = 0; r < 16 && bi; ++r)
      for (int k = 0; k < 32 && bi; ++k) bi = cnt[r][k] == 1;
    Check(bi, "iu4 K=32 fragment map: (lane, reg, nibble) -> (row, k) is a bijection onto 16 x 32");
    int dc[16][16] = {};
    for (int lane = 0; lane < 32; ++lane)
      for (int e = 0; e < 8; ++e) {
        int row, col;
        w4a4_d_rowcol(lane, e, row, col);
        ++dc[row][col];
      }
    bool bi2 = true;
    for (int r = 0; r < 16 && bi2; ++r)
      for (int c = 0; c < 16 && bi2; ++c) bi2 = dc[r][c] == 1;
    Check(bi2, "accumulator map: (lane, e) -> (row, col) is a bijection onto 16 x 16");
    // the fragment word map: distinct (tile, kb, lane, reg) give distinct in-range words, and every word
    // of the buffer is hit (N = 128, K = 128: 8 tiles x 4 blocks x 64 words = N * K / 8)
    const int nkb32 = 4;
    std::vector<char> seen(8 * nkb32 * 64, 0);
    bool bi3 = true;
    for (int tile = 0; tile < 8 && bi3; ++tile)
      for (int kb = 0; kb < nkb32 && bi3; ++kb)
        for (int lane = 0; lane < 32 && bi3; ++lane)
          for (int reg = 0; reg < 2 && bi3; ++reg) {
            const size_t w = w4a4_frag_word(tile, kb, nkb32, lane, reg);
            bi3 = w < seen.size() && !seen[w];
            if (bi3) seen[w] = 1;
          }
    for (size_t i = 0; i < seen.size() && bi3; ++i) bi3 = seen[i];
    Check(bi3, "fragment word map: (tile, kb, lane, reg) is a bijection onto the N * K / 8 words");
  }

  // ---- the kernel against the mirrored fp32 chain (byte for byte) and the exact fp64 reference --------------
  std::vector<unsigned short> C, Cref;
  std::vector<float> Cref32, ws;
  std::vector<unsigned> tk;
  int ran = 0, bad = 0, bad64 = 0;
  double worst64 = 0, worstmirror = 0;
  for (int M : {256, 128})
    for (int K : {1024, 1280})
      for (int skw : {2, 4, 8})
        for (int skg : {1, 2, 4}) {
          if (r4d_gemm_w4a4_nt_m256_check(M, K, 128, 128, skw, skg)) continue;
          Problem p;
          BuildProblem(p, M, K, 128, 100 + M + K + skw + skg);
          C.assign((size_t)M * 128, 0xFFFF);
          Cref.assign((size_t)M * 128, 0);
          Cref32.assign((size_t)M * 128, 0.f);
          ws.assign(r4d_gemm_w4a4_nt_m256_ws_bytes(M, 128, skg), 0.f);
          tk.assign(1, 0u);
          r4d_gemm_w4a4_nt_m256((int64_t)p.a4.data(), (int64_t)p.sa.data(), 0, 0, 128, (int64_t)p.wq.data(),
                                (int64_t)p.wsz.data(), (int64_t)p.svh.data(), (int64_t)C.data(),
                                (int64_t)ws.data(), (int64_t)tk.data(), M, K, 128, skw, skg, p.out_scale, 0);
          RefFp32Mirror(p, skw, skg, Cref, &Cref32);
          ++ran;
          size_t diff = 0;
          for (size_t i = 0; i < C.size(); ++i) diff += C[i] != Cref[i];
          // fp64: the bf16 bytes within their rounding, and the mirrored fp32 chain within ~1e-5 of the RMS
          double rms = 0, w1 = 0, w2 = 0;
          for (size_t i = 0; i < C.size(); ++i) rms += (double)Bf16ToF(C[i]) * Bf16ToF(C[i]);
          rms = std::sqrt(rms / C.size());
          for (size_t i = 0; i < C.size(); ++i) {
            const double got = Bf16ToF(C[i]), ref = p.ref64[i];
            w1 = std::fmax(w1, std::fabs(got - ref) / rms);
            w2 = std::fmax(w2, std::fabs((double)Cref32[i] - ref) / rms);   // the fp32 chain vs the exact fp64
            if (std::fabs(got - ref) > 1e-5 * rms + 0.004 * std::fabs(ref)) ++bad64;
          }
          worst64 = std::fmax(worst64, w1);
          worstmirror = std::fmax(worstmirror, w2);
          bool tk_reset = tk[0] == 0u;
          if (diff || bad64 || !tk_reset) {
            ++bad;
            std::printf("    FAIL M%d K%d skw%d skg%d: %zu bytes != mirror, %d outside fp64 tol, tickets %s\n", M,
                        K, skw, skg, diff, bad64, tk_reset ? "reset" : "NOT reset");
          }
        }
  std::snprintf(what, sizeof what,
                "%d emulated runs (M 128/256, K 1024/1280 incl. a k-tile tail, skw 2/4/8, skg) == the mirrored fp32 "
                "chain byte for byte, within fp64 tolerance (worst %.1e / %.1e of RMS), tickets reset",
                ran, worst64, worstmirror);
  Check(bad == 0 && ran > 0 && worstmirror < 1e-4, what);

  // ---- two A parts (n_split): each half against its own reference, and the two single-part launches -----------
  {
    const int M = 256, K = 1024, N2 = 256;
    Problem p0, p1;
    BuildProblem(p0, M, K, N2, 300);
    p1 = p0;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.3f);
    for (size_t i = 0; i < p1.X.size(); ++i) p1.X[i] = nd(rng);
    Quantize(p1);
    Pack(p1);
    Ref64(p1);
    std::vector<unsigned short> Cp((size_t)M * N2), Ca((size_t)M * N2), Cb((size_t)M * N2);
    std::vector<float> ws2(r4d_gemm_w4a4_nt_m256_ws_bytes(M, N2, 1), 0.f);
    std::vector<unsigned> tk2(2, 0u);
    r4d_gemm_w4a4_nt_m256((int64_t)p0.a4.data(), (int64_t)p0.sa.data(), (int64_t)p1.a4.data(),
                          (int64_t)p1.sa.data(), 128, (int64_t)p0.wq.data(), (int64_t)p0.wsz.data(),
                          (int64_t)p0.svh.data(), (int64_t)Cp.data(), (int64_t)ws2.data(), (int64_t)tk2.data(), M,
                          K, N2, 4, 1, kOutScale, 0);
    r4d_gemm_w4a4_nt_m256((int64_t)p0.a4.data(), (int64_t)p0.sa.data(), 0, 0, N2, (int64_t)p0.wq.data(),
                          (int64_t)p0.wsz.data(), (int64_t)p0.svh.data(), (int64_t)Ca.data(),
                          (int64_t)ws2.data(), (int64_t)tk2.data(), M, K, N2, 4, 1, kOutScale, 0);
    r4d_gemm_w4a4_nt_m256((int64_t)p1.a4.data(), (int64_t)p1.sa.data(), 0, 0, N2, (int64_t)p0.wq.data(),
                          (int64_t)p0.wsz.data(), (int64_t)p0.svh.data(), (int64_t)Cb.data(),
                          (int64_t)ws2.data(), (int64_t)tk2.data(), M, K, N2, 4, 1, kOutScale, 0);
    bool same = true;
    for (int r = 0; r < M; ++r)
      for (int n = 0; n < N2; ++n) same = same && Cp[(size_t)r * N2 + n] == (n < 128 ? Ca : Cb)[(size_t)r * N2 + n];
    // each half against its own part's fp64 reference
    size_t badp = 0;
    for (int r = 0; r < M; ++r)
      for (int n = 0; n < N2; ++n) {
        const double ref = (n < 128 ? p0 : p1).ref64[(size_t)r * N2 + n];
        badp += std::fabs((double)Bf16ToF(Cp[(size_t)r * N2 + n]) - ref) > 1e-5 + 0.004 * std::fabs(ref);
      }
    Check(same && badp == 0 && tk2[0] == 0 && tk2[1] == 0,
          "two A parts (n_split 128 of 256): each half matches its part's reference, == the two single-part launches");
  }

  // ---- the activation producer (r4d_w4a4_quant_act): bf16 -> A4 / SA, the contract's quantizer ------------------
  {
    const int M = 256, K = 1024;
    Problem p;
    BuildProblem(p, M, K, 128, 909);
    // the producer reads bf16: round the problem's activations to bf16 first, and reference that
    std::vector<unsigned short> xb((size_t)M * K);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = w4a4_bf16_rn(p.X[i]);
    std::vector<unsigned> a4((size_t)M / 16 * (K / 32) * 64, 0xDEADu);
    std::vector<float> sa((size_t)(K / 128) * M, -1.f);
    r4d_w4a4_quant_act((int64_t)xb.data(), (int64_t)a4.data(), (int64_t)sa.data(), M, K, M, 0);
    // the reference: the same symmetric [-8, 7] per-(row, 128 k) quantizer on the bf16 values
    size_t bada = 0, bads = 0;
    for (int r = 0; r < M; ++r)
      for (int g = 0; g < K / 128; ++g) {
        float amax = 0.f;
        for (int k = 0; k < 128; ++k)
          amax = std::fmax(amax, std::fabs(Bf16ToF(xb[(size_t)r * K + g * 128 + k])));
        const float srf = amax > 0.f ? amax / 8.f : 1.f;
        if (sa[(size_t)g * M + r] != srf) ++bads;
        for (int k = 0; k < 128; ++k) {
          const int kk = g * 128 + k;
          const float v = Bf16ToF(xb[(size_t)r * K + kk]);
          const int q = std::max(-8, std::min(7, (int)std::rint(v / srf)));
          const int lane = (r & 15) + 16 * ((kk >> 4) & 1), reg = (kk >> 3) & 1;
          const unsigned shift = (unsigned)(4 * (kk & 7));
          if ((a4[w4a4_frag_word(r / 16, kk / 32, K / 32, lane, reg)] & (0xFu << shift)) !=
              ((unsigned)(q & 15) << shift))
            ++bada;
        }
      }
    Check(bada == 0 && bads == 0,
          "r4d_w4a4_quant_act: A4 nibbles (q & 15) and SA (amax / 8, 1 for an all-zero block) == the "
          "contract's quantizer on the bf16 input");
  }

  // ---- w4a4 v2 rotation: the fold Q' = diag(suh).(Q.H)/128 reproduces the trellis chain exactly, and
  // the kernel runs the folded weight with the trellis svh and out_scale 1.0 --------------------------------
  {
    const int M = 128, K = 256, N = 128;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 0.8f);
    std::vector<float> X((size_t)M * K), W((size_t)N * K), suh(K), svh(N);
    for (size_t i = 0; i < X.size(); ++i) X[i] = nd(rng);
    for (size_t i = 0; i < W.size(); ++i) W[i] = nd(rng);
    for (int k = 0; k < K; ++k) suh[k] = (k & 1 ? -1.f : 1.f) * (0.5f + (k % 7) * 0.25f);
    for (int n = 0; n < N; ++n) svh[n] = (n & 2 ? -1.f : 1.f) * (0.5f + (n % 5) * 0.25f);
    const int s = 3;  // a non-trivial trellis prescale log2 (it cancels: input 2^s, out_scale 2^-s)
    auto fwht128 = [](double* v) {
      for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += h << 1)
          for (int j = 0; j < h; ++j) {
            const double a = v[i + j], b = v[i + j + h];
            v[i + j] = a + b;
            v[i + j + h] = a - b;
          }
    };
    // the fold, fp64: Qp[n,k] = suh[k] * (W H)[n,k] / 128, H the unnormalised Sylvester per 128 block.
    std::vector<double> Qp((size_t)N * K);
    for (int n = 0; n < N; ++n)
      for (int g = 0; g < K / 128; ++g) {
        double v[128];
        for (int j = 0; j < 128; ++j) v[j] = W[(size_t)n * K + g * 128 + j];
        fwht128(v);
        for (int j = 0; j < 128; ++j) Qp[(size_t)n * K + g * 128 + j] = v[j] * suh[g * 128 + j] / 128.0;
      }
    // The trellis chain (fp64, exact x): C = svh * FWHT_N((x*suh) H 2^s/sqrt128 W^T) * 2^-s/sqrt128.
    // The fold side: C = svh * FWHT_N(x Qp^T) * 1.0. Equal to the last bit of fp64 -- that IS the fold.
    const double twop = std::ldexp(1.0, s);
    const double in_scale = twop / std::sqrt(128.0), out_scale = 1.0 / (twop * std::sqrt(128.0));
    double worst_fold = 0;
    for (int m = 0; m < M; ++m) {
      std::vector<double> t(N, 0.0), f(N, 0.0);
      for (int n = 0; n < N; ++n) {
        double acc = 0;
        for (int k = 0; k < K; ++k) {
          double u = 0;  // (H (x*suh))[k]
          for (int j = 0; j < K; ++j)
            if ((k >> 7) == (j >> 7))  // H is block-diagonal over 128-K blocks
              u += (((__builtin_popcount((unsigned)(k & 127) & (unsigned)(j & 127)) & 1) ? -1.0 : 1.0)) *
                   X[(size_t)m * K + j] * suh[j];
          acc += u * W[(size_t)n * K + k];
        }
        t[n] = acc * in_scale;
        f[n] = 0;
        for (int k = 0; k < K; ++k) f[n] += X[(size_t)m * K + k] * Qp[(size_t)n * K + k];
      }
      for (int g = 0; g < N / 128; ++g) {
        fwht128(t.data() + g * 128);
        fwht128(f.data() + g * 128);
        for (int j = 0; j < 128; ++j) {
          t[g * 128 + j] *= svh[g * 128 + j] * out_scale;
          f[g * 128 + j] *= svh[g * 128 + j];
        }
      }
      for (int n = 0; n < N; ++n)
        worst_fold = std::fmax(worst_fold, std::fabs(t[n] - f[n]) / (1.0 + std::fabs(f[n])));
    }
    Check(worst_fold < 1e-12, "w4a4 v2 fold: FWHT_N(x Q'^T)*svh == the trellis chain to fp64 (s = 3)");
    // the kernel on the folded weight (fp32 fold, as the converter runs), svh, out_scale 1.0
    Problem p;
    p.M = M;
    p.K = K;
    p.N = N;
    p.X = X;
    p.W.assign(Qp.begin(), Qp.end());
    p.svh = svh;
    p.out_scale = 1.0f;
    Quantize(p);
    Pack(p);
    Ref64(p);
    std::vector<unsigned short> C((size_t)M * N), Cref((size_t)M * N);
    std::vector<float> ws(r4d_gemm_w4a4_nt_m256_ws_bytes(M, N, 1), 0.f);
    std::vector<unsigned> tk(1, 0u);
    r4d_gemm_w4a4_nt_m256((int64_t)p.a4.data(), (int64_t)p.sa.data(), 0, 0, N, (int64_t)p.wq.data(),
                          (int64_t)p.wsz.data(), (int64_t)p.svh.data(), (int64_t)C.data(),
                          (int64_t)ws.data(), (int64_t)tk.data(), M, K, N, 2, 1, 1.0f, 0);
    RefFp32Mirror(p, 2, 1, Cref, nullptr);
    size_t diff = 0, bad64 = 0;
    for (size_t i = 0; i < C.size(); ++i) {
      diff += C[i] != Cref[i];
      bad64 += std::fabs((double)Bf16ToF(C[i]) - p.ref64[i]) > 1e-5 + 0.004 * std::fabs(p.ref64[i]);
    }
    Check(diff == 0 && bad64 == 0 && tk[0] == 0u,
          "w4a4 v2 rotated weight: kernel == mirrored fp32 chain byte for byte, fp64 within tolerance");
  }

  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%s (%d checks, %.1f s)\n", g_ok ? "ALL OK" : "FAILED", g_checks, s);
  return g_ok ? 0 : 1;
}