// GPU unit test: r4dx_q4_qsa_select (exact top-k blocks by score descending, block index descending; ascending token lists
// plus the incomplete tail) against a CPU reference, on every kernel path: the many-CU form (Q4QsaSelectArgs::coop, rows <= 4),
// the one-workgroup-a-row forms (registers up to 128 keys a thread, else the strided global-memory kernel), dense rows mixed
// with sparse ones, smooth scores, heavy ties and all-equal scores. The many-CU form's scratch must come back zeroed.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "r4dx/core/error.hpp"
#include "r4dx/model/qwen4moe/qsa_kernels.h"

namespace {

constexpr int kRatio = 4, kTopk = 512, kSelStride = kTopk * kRatio + kRatio - 1;

// dist 0: |N(0, 3)| with 30% exact zeros; 1: the same rounded to 0.25 (heavy ties); 2: every score 1.0 (one big tie).
float Score(int dist, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, 1.f);
  float x = std::fabs(nd(rng)) * 3.0f;
  if (dist == 1) x = std::round(x * 4.0f) / 4.0f;
  if (dist == 2) return 1.0f;
  return (rng() % 10 < 3) ? 0.0f : x;
}

// Returns the number of mismatching rows.
int RunCase(const std::vector<int32_t>& pos, int dist, bool coop, hipStream_t st, std::mt19937& rng) {
  const int rows = static_cast<int>(pos.size());
  const int pmax = *std::max_element(pos.begin(), pos.end());
  const int nbmax = (pmax + 1) / kRatio;
  std::vector<float> sc(static_cast<size_t>(rows) * std::max(nbmax, 1));
  for (auto& v : sc) v = Score(dist, rng);
  float* dsc = nullptr;
  int32_t *dpos = nullptr, *dtok = nullptr, *dcnt = nullptr;
  uint32_t* dcoop = nullptr;
  R4DX_HIP_CHECK(hipMalloc(&dsc, sc.size() * 4));
  R4DX_HIP_CHECK(hipMalloc(&dpos, rows * 4));
  R4DX_HIP_CHECK(hipMalloc(&dtok, static_cast<size_t>(rows) * kSelStride * 4));
  R4DX_HIP_CHECK(hipMalloc(&dcnt, rows * 4));
  R4DX_HIP_CHECK(hipMemcpy(dsc, sc.data(), sc.size() * 4, hipMemcpyHostToDevice));
  R4DX_HIP_CHECK(hipMemcpy(dpos, pos.data(), rows * 4, hipMemcpyHostToDevice));
  R4DX_HIP_CHECK(hipMemset(dtok, 0xFF, static_cast<size_t>(rows) * kSelStride * 4));
  const size_t coop_words = static_cast<size_t>(rows) * Q4_QSA_COOP_WORDS;
  if (coop) {
    R4DX_HIP_CHECK(hipMalloc(&dcoop, coop_words * 4));
    R4DX_HIP_CHECK(hipMemset(dcoop, 0, coop_words * 4));
  }
  R4DX_HIP_CHECK(hipDeviceSynchronize());  // hipMemset is not ordered with the non-blocking stream below

  Q4QsaSelectArgs a{};
  a.scores = dsc;
  a.positions = dpos;
  a.sel_tokens = dtok;
  a.sel_count = dcnt;
  a.row0 = 0;
  a.rows = rows;
  a.score_stride = std::max(nbmax, 1);
  a.sel_stride = kSelStride;
  a.ratio = kRatio;
  a.topk = kTopk;
  a.blocks_max = nbmax;
  a.coop = dcoop;
  int bad = 0;
  for (int rep = 0; rep < 2; ++rep) {  // twice: the second launch runs on the scratch the first one left
    R4DX_HIP_CHECK(r4dx_q4_qsa_select(&a, st));
    R4DX_HIP_CHECK(hipStreamSynchronize(st));
    std::vector<int32_t> tok(static_cast<size_t>(rows) * kSelStride), cnt(rows);
    R4DX_HIP_CHECK(hipMemcpy(tok.data(), dtok, tok.size() * 4, hipMemcpyDeviceToHost));
    R4DX_HIP_CHECK(hipMemcpy(cnt.data(), dcnt, rows * 4, hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      const int p = pos[r], nb = (p + 1) / kRatio;
      if (nb <= kTopk) {
        if (cnt[r] != -1) {
          std::printf("    row %d (p %d): dense row, count %d instead of -1\n", r, p, cnt[r]);
          ++bad;
        }
        continue;
      }
      std::vector<int> idx(nb);
      for (int b = 0; b < nb; ++b) idx[b] = b;
      const float* s = sc.data() + static_cast<size_t>(r) * a.score_stride;
      std::partial_sort(idx.begin(), idx.begin() + kTopk, idx.end(),
                        [&](int x, int y) { return s[x] != s[y] ? s[x] > s[y] : x > y; });
      std::vector<int> keep(idx.begin(), idx.begin() + kTopk);
      std::sort(keep.begin(), keep.end());
      std::vector<int32_t> want;
      for (int b : keep)
        for (int j = 0; j < kRatio; ++j) want.push_back(b * kRatio + j);
      for (int t = nb * kRatio; t <= p; ++t) want.push_back(t);
      const int32_t* got = tok.data() + static_cast<size_t>(r) * kSelStride;
      if (cnt[r] != static_cast<int>(want.size()) || std::memcmp(want.data(), got, want.size() * 4) != 0) {
        size_t d = 0;
        while (d < want.size() && got[d] == want[d]) ++d;
        std::printf("    row %d (p %d, launch %d): count %d vs %zu, first difference at %zu\n", r, p, rep, cnt[r], want.size(), d);
        ++bad;
      }
    }
  }
  if (coop) {
    std::vector<uint32_t> cz(coop_words);
    R4DX_HIP_CHECK(hipMemcpy(cz.data(), dcoop, cz.size() * 4, hipMemcpyDeviceToHost));
    if (std::any_of(cz.begin(), cz.end(), [](uint32_t v) { return v != 0; })) {
      std::printf("    coop scratch not zeroed after the launch\n");
      ++bad;
    }
    R4DX_HIP_CHECK(hipFree(dcoop));
  }
  R4DX_HIP_CHECK(hipFree(dsc));
  R4DX_HIP_CHECK(hipFree(dpos));
  R4DX_HIP_CHECK(hipFree(dtok));
  R4DX_HIP_CHECK(hipFree(dcnt));
  return bad;
}

}  // namespace

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    std::printf("[SKIP] no HIP device\n");
    return 77;
  }
  hipStream_t st;
  R4DX_HIP_CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
  std::mt19937 rng(1234);
  // Row position sets: consecutive decode / verify rows at several lengths (2051: just sparse; 1800: dense), a dense row
  // mixed with sparse ones, a verify batch of 7 and a long prefill-like batch (one-workgroup paths), and > 128 keys a thread.
  const std::vector<std::vector<int32_t>> sets = {
      {2051},          {1800},          {4096},           {32770},          {131073},         {262147},
      {32769, 32770, 32771},            {131073, 131074, 131075, 131076}, {1500, 70000, 70001},
      {9000, 9001, 9002, 9003, 9004, 9005, 9006},           {600001},         {600001, 600002}};
  int fails = 0, cases = 0;
  for (const auto& pos : sets) {
    for (int dist = 0; dist < 3; ++dist) {
      for (int coop = 0; coop < 2; ++coop) {
        const int bad = RunCase(pos, dist, coop == 1, st, rng);
        ++cases;
        if (bad) {
          std::printf("  FAIL: rows %zu first p %d dist %d coop %d: %d bad rows\n", pos.size(), pos[0], dist, coop, bad);
          ++fails;
        }
      }
    }
  }
  std::printf("%d / %d select cases exact\n", cases - fails, cases);
  R4DX_HIP_CHECK(hipStreamDestroy(st));
  std::printf(fails ? "FAIL\n" : "PASS\n");
  return fails ? 1 : 0;
}
