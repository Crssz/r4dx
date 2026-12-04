// GPU unit test: the WMMA prefill attention kernel (Q4QsaAttnArgs::wmma = 1) against the scalar kernel on random data
// (random fp8 KV, random bf16 q / gate, random ascending token lists, dense and sparse rows, several splits). The scalar kernel is
// the fp32 reference; the WMMA kernel rounds the softmax probabilities to f16, so the outputs agree to a few bf16 ulps.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "r4dx/core/error.hpp"
#include "r4dx/model/qwen4moe/qsa_kernels.h"

namespace {

uint16_t ToBf(float f) {
  const uint32_t u = __builtin_bit_cast(uint32_t, f);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float FromBf(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }

template <typename T>
T* Upload(const std::vector<T>& v) {
  T* d = nullptr;
  R4DX_HIP_CHECK(hipMalloc(&d, v.size() * sizeof(T)));
  R4DX_HIP_CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

int RunCase(int heads_kv, int gqa, int T, int tiles_per_split, int ctx, std::mt19937& rng) {
  constexpr int kHD = 256, kRatio = 4, kBudget = 2048, kTopk = kBudget / kRatio, kSelStride = kBudget + kRatio - 1;
  const int heads_q = heads_kv * gqa;
  const int nblocks = (ctx + 15) / 16;
  const int first = ctx - T;  // the T queries are the last T positions
  std::vector<int32_t> pos(T), cnt(T), table(nblocks), sel(static_cast<size_t>(T) * kSelStride, 0);
  std::iota(table.begin(), table.end(), 0);
  int max_tok = 0;
  for (int t = 0; t < T; ++t) {
    pos[t] = first + t;
    const int p = pos[t];
    const bool sparse = (p + 1) / kRatio > kTopk;
    if (sparse) {
      // a random ascending list: kTopk blocks of 4 consecutive tokens (some t get a shorter list to vary the tail tile)
      const int nb = (p + 1) / kRatio;
      std::vector<int> blocks(nb);
      std::iota(blocks.begin(), blocks.end(), 0);
      std::shuffle(blocks.begin(), blocks.end(), rng);
      const int take = (t % 5 == 0) ? 77 + t % 11 : kTopk;
      blocks.resize(take);
      std::sort(blocks.begin(), blocks.end());
      int n = 0;
      for (int b : blocks)
        for (int j = 0; j < kRatio; ++j) sel[static_cast<size_t>(t) * kSelStride + n++] = b * kRatio + j;
      for (int tk = nb * kRatio; tk <= p && n < kSelStride; ++tk) sel[static_cast<size_t>(t) * kSelStride + n++] = tk;
      cnt[t] = n;
      max_tok = std::max(max_tok, n);
    } else {
      cnt[t] = -1;
      max_tok = std::max(max_tok, p + 1);
    }
  }
  const int ntiles = (max_tok + 255) / 256;
  const int tps = std::min(tiles_per_split, ntiles);
  const int nsplit = (ntiles + tps - 1) / tps;

  const size_t kv_bytes = static_cast<size_t>(nblocks) * heads_kv * 16 * 512;
  std::vector<uint8_t> kv(kv_bytes);
  std::uniform_int_distribution<int> ud(0, 255);
  for (auto& b : kv) {
    const int s = ud(rng) & 0x80, e = 3 + ud(rng) % 7, m = ud(rng) & 7;  // |x| in 2^-4 .. 2^3 (no NaN encodings)
    b = static_cast<uint8_t>(s | (e << 3) | m);
  }
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> q(static_cast<size_t>(T) * heads_q * kHD), qg(static_cast<size_t>(T) * heads_q * 2 * kHD);
  for (auto& v : q) v = ToBf(nd(rng));
  for (auto& v : qg) v = ToBf(nd(rng));
  std::vector<float> kd(heads_kv), vd(heads_kv);
  for (int g = 0; g < heads_kv; ++g) {
    kd[g] = 0.4f + 0.1f * g;
    vd[g] = 0.02f * (g + 1);
  }

  Q4QsaAttnArgs a{};
  a.q = Upload(q);
  a.qg = Upload(qg);
  a.kv_cache = Upload(kv);
  a.block_table = Upload(table);
  a.positions = Upload(pos);
  a.sel_tokens = Upload(sel);
  a.sel_count = Upload(cnt);
  a.k_descale = Upload(kd);
  a.v_descale = Upload(vd);
  const size_t part = static_cast<size_t>(T) * heads_kv * nsplit * gqa;
  float *pacc = nullptr, *pml = nullptr;
  R4DX_HIP_CHECK(hipMalloc(&pacc, part * kHD * sizeof(float)));
  R4DX_HIP_CHECK(hipMalloc(&pml, part * 2 * sizeof(float)));
  a.part_acc = pacc;
  a.part_ml = pml;
  uint16_t* out[2];
  for (auto& o : out) R4DX_HIP_CHECK(hipMalloc(&o, static_cast<size_t>(T) * heads_q * kHD * 2));
  a.T = T;
  a.heads_q = heads_q;
  a.heads_kv = heads_kv;
  a.sel_stride = kSelStride;
  a.ratio = kRatio;
  a.topk = kTopk;
  a.tiles_per_split = tps;
  a.nsplit = nsplit;
  a.head_split = 1;
  a.kv_block_stride = static_cast<int64_t>(heads_kv) * 16 * 512;
  a.kv_head_stride = 16 * 512;
  std::vector<uint16_t> res[2];
  for (int w = 0; w < 2; ++w) {
    a.wmma = w;
    a.out = out[w];
    R4DX_HIP_CHECK(hipMemset(pacc, 0xff, part * kHD * sizeof(float)));  // NaN-poison: unwritten partials show up
    R4DX_HIP_CHECK(r4dx_q4_qsa_attn(&a, nullptr));  // warm-up / result
    R4DX_HIP_CHECK(hipDeviceSynchronize());
    if (T >= 256) {
      hipEvent_t e0, e1;
      R4DX_HIP_CHECK(hipEventCreate(&e0));
      R4DX_HIP_CHECK(hipEventCreate(&e1));
      R4DX_HIP_CHECK(hipEventRecord(e0, nullptr));
      for (int it = 0; it < 5; ++it) R4DX_HIP_CHECK(r4dx_q4_qsa_attn(&a, nullptr));
      R4DX_HIP_CHECK(hipEventRecord(e1, nullptr));
      R4DX_HIP_CHECK(hipEventSynchronize(e1));
      float ms = 0;
      R4DX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
      std::printf("  %s kernel: %.3f ms per call (T=%d, nsplit=%d)\n", w ? "wmma" : "scalar", ms / 5, T, nsplit);
    }
    res[w].resize(static_cast<size_t>(T) * heads_q * kHD);
    R4DX_HIP_CHECK(hipMemcpy(res[w].data(), out[w], res[w].size() * 2, hipMemcpyDeviceToHost));
  }
  double ss = 0, sd = 0, maxd = 0;
  size_t bad = 0;
  for (size_t i = 0; i < res[0].size(); ++i) {
    const double r = FromBf(res[0][i]), n = FromBf(res[1][i]);
    ss += r * r;
    const double d = std::fabs(r - n);
    if (!(d <= 0.05 * std::fabs(r) + 1e-3)) ++bad;
    sd += d * d;
    maxd = std::max(maxd, d);
  }
  const double rms = std::sqrt(ss / res[0].size()), rmsd = std::sqrt(sd / res[0].size());
  std::printf("  kv=%d gqa=%d T=%d tps=%d nsplit=%d ctx=%d: rms %.4g, diff rms %.3g (rel %.3g), max %.3g, outliers %zu\n", heads_kv, gqa, T,
              tps, nsplit, ctx, rms, rmsd, rmsd / rms, maxd, bad);
  hipFree(const_cast<uint16_t*>(a.q));
  hipFree(const_cast<uint16_t*>(a.qg));
  hipFree(const_cast<uint8_t*>(a.kv_cache));
  hipFree(const_cast<int32_t*>(a.block_table));
  hipFree(const_cast<int32_t*>(a.positions));
  hipFree(const_cast<int32_t*>(a.sel_tokens));
  hipFree(const_cast<int32_t*>(a.sel_count));
  hipFree(const_cast<float*>(a.k_descale));
  hipFree(const_cast<float*>(a.v_descale));
  hipFree(pacc);
  hipFree(pml);
  hipFree(out[0]);
  hipFree(out[1]);
  return (rmsd / rms < 3e-3 && bad == 0) ? 0 : 1;
}

}  // namespace

int main() {
  std::mt19937 rng(1234);
  int failures = 0;
  failures += RunCase(2, 12, 96, 1000, 6500, rng);  // dense + sparse rows (p 6404..6499 sparse: use ctx below for dense)
  failures += RunCase(2, 12, 96, 1000, 2100, rng);  // dense rows (p+1 <= 2052) and the first sparse rows
  failures += RunCase(2, 12, 70, 2, 6500, rng);     // several splits
  failures += RunCase(2, 8, 100, 3, 6500, rng);     // gqa 8
  failures += RunCase(2, 12, 65, 1000, 300, rng);   // short context, partial tiles
  failures += RunCase(2, 12, 256, 1000, 32768, rng);  // timing at the real prefill shape
  failures += RunCase(2, 12, 256, 5, 32768, rng);
  std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
