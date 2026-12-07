// HIP-free VRAM budget and split-selection arithmetic for qwen4_moe hybrid prefill (docs/qwen4moe-hybrid.md).
// Header-only so CPU tests (tests/model/test_qwen4moe_hybrid_budget_cpu.cpp) verify every case without a GPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace r4dx::model::qwen4moe {

constexpr int64_t kHybridGiB = int64_t{1} << 30;
constexpr int64_t kHybridMiB = int64_t{1} << 20;

// Default prompt length threshold below which hybrid prefill falls back to TP2 (at 4k TP2 is 7-9% faster;
// at 8k+ hybrid wins by +2-55%). Overridable via R4DX_Q4_HYBRID_MIN.
constexpr int64_t kHybridDefaultMinRows = 8192;

// Default fixed non-weight, non-KV runtime overhead per rank (GDN state, activation arena, scratch, HIP runtime).
// Measured at 8k ctx: ~0.9 GiB buffers + ~0.3 GiB HIP runtime = ~1.2 GiB.
constexpr int64_t kHybridFixedOverheadBytes = static_cast<int64_t>(1.2 * kHybridGiB);

// Default safety headroom kept free on each card after loading both TP rank + complement + KV caches.
// Because DXGI QueryVideoMemoryInfo already subtracts desktop apps and OS reserve from `budget_bytes`,
// a 1.5 GiB reserve covers allocator slack and transient desktop fluctuations.
constexpr int64_t kHybridDefaultReserveBytes = static_cast<int64_t>(1.5 * kHybridGiB);

// Exact per-QSA-layer device bytes at `max_ctx` for one TP2 shard (PagedKvCache + QsaLayerCore).
// Matches PagedKvCache(kv_heads_rank, head_dim, 16, max_ctx) + QsaLayerCore(raw_keys, block_keys, rope_table, scores).
inline int64_t EstimateQsaBytesPerLayer(int64_t max_ctx, int64_t kv_heads_rank, int64_t head_dim,
                                        int64_t indexer_head_dim, int64_t compress_ratio) {
  if (max_ctx <= 0 || kv_heads_rank <= 0 || head_dim <= 0) return 0;
  constexpr int64_t kKvBlock = 16;
  constexpr int64_t kScoreScratchCap = 16 * kHybridMiB;
  constexpr int64_t kMaxChunk = 256;
  const int64_t kv_blocks = (max_ctx + kKvBlock - 1) / kKvBlock;
  const int64_t kv_bytes = kv_blocks * kv_heads_rank * kKvBlock * 2 * head_dim + kv_blocks * 4;
  int64_t idx_bytes = 0;
  if (indexer_head_dim > 0 && compress_ratio > 0) {
    const int64_t idx_blocks = (max_ctx + compress_ratio - 1) / compress_ratio;
    const int64_t raw_keys = max_ctx * indexer_head_dim * 2;
    const int64_t block_keys = idx_blocks * indexer_head_dim * 2;
    const int64_t rope_table = max_ctx * 3 * 4;
    const int64_t row_bytes = idx_blocks * 4;
    const int64_t score_rows = row_bytes > 0 ? std::clamp<int64_t>(kScoreScratchCap / row_bytes, 4, kMaxChunk) : 4;
    const int64_t scores = score_rows * row_bytes;
    idx_bytes = raw_keys + block_keys + rope_table + scores;
  }
  return kv_bytes + idx_bytes;
}

struct HybridSplitInput {
  int64_t num_layers = 0;
  int64_t max_ple_layer = -1;  // highest 0-based PLE layer index (-1 if none); k must be > max_ple_layer
  std::vector<int64_t> rank_layer_bytes;  // [num_layers]: per-layer weight bytes of one TP2 rank
  std::vector<int64_t> comp_layer_bytes;  // [num_layers]: per-layer weight bytes of the complement shard (no PLE)
  std::vector<bool> is_qsa;               // [num_layers]: true if layer is QSA
  int64_t tail_bytes = 0;                 // hc_final + lm_head / 2
  int64_t qsa_bytes_per_layer = 0;        // EstimateQsaBytesPerLayer(...)
  int64_t fixed_overhead_bytes = kHybridFixedOverheadBytes;
  int64_t free_bytes[2] = {0, 0};     // effective free VRAM on rank 0 and rank 1 BEFORE load
  int64_t reserve_bytes[2] = {kHybridDefaultReserveBytes, kHybridDefaultReserveBytes};
  // Maximum fraction of layers assigned to either stage when num_layers >= 10 (e.g. 0.65 -> k in [14, 26] for L=40).
  // Prevents choosing an extremely lopsided split that would be slower than TP2.
  double max_imbalance = 0.65;
};

struct HybridSplitPlan {
  int64_t split = 0;                     // 0 = fall back to TP2; else [0, split) on rank 0, [split, L) on rank 1
  int64_t needed_bytes[2] = {0, 0};      // estimated total VRAM on rank 0 / rank 1 at `split` (or closest candidate)
  int64_t free_after_bytes[2] = {0, 0};  // free_bytes[r] - needed_bytes[r]
  std::string reason;                    // non-empty when split == 0
};

inline HybridSplitPlan ChooseHybridSplit(const HybridSplitInput& in) {
  HybridSplitPlan out;
  const int64_t L = in.num_layers;
  if (L < 3 || static_cast<int64_t>(in.rank_layer_bytes.size()) != L ||
      static_cast<int64_t>(in.comp_layer_bytes.size()) != L || static_cast<int64_t>(in.is_qsa.size()) != L) {
    out.reason = "invalid layer geometry for hybrid split";
    return out;
  }

  const int64_t k_min = std::max<int64_t>(2, in.max_ple_layer + 1);
  const int64_t k_max = L - 1;
  int64_t k_lo = k_min, k_hi = k_max;
  if (L >= 10 && in.max_imbalance >= 0.5 && in.max_imbalance < 1.0) {
    const int64_t max_side = static_cast<int64_t>(std::ceil(in.max_imbalance * static_cast<double>(L)));
    k_lo = std::max(k_lo, L - max_side);
    k_hi = std::min(k_hi, max_side);
  }
  if (k_lo > k_hi) {
    out.reason = "no valid split boundary satisfies PLE and balance constraints";
    return out;
  }

  int64_t own_weights = in.tail_bytes;
  int64_t total_comp = 0;
  int64_t total_qsa = 0;
  for (int64_t l = 0; l < L; ++l) {
    own_weights += in.rank_layer_bytes[static_cast<size_t>(l)];
    total_comp += in.comp_layer_bytes[static_cast<size_t>(l)];
    if (in.is_qsa[static_cast<size_t>(l)]) ++total_qsa;
  }

  std::vector<int64_t> comp_pref(static_cast<size_t>(L + 1), 0);
  std::vector<int64_t> qsa_pref(static_cast<size_t>(L + 1), 0);
  for (int64_t l = 0; l < L; ++l) {
    comp_pref[static_cast<size_t>(l + 1)] = comp_pref[static_cast<size_t>(l)] + in.comp_layer_bytes[static_cast<size_t>(l)];
    qsa_pref[static_cast<size_t>(l + 1)] = qsa_pref[static_cast<size_t>(l)] + (in.is_qsa[static_cast<size_t>(l)] ? 1 : 0);
  }

  const int64_t k_target = L / 2;
  int64_t best_k = 0;
  int64_t best_dist = L + 1;
  int64_t best_slack = INT64_MIN;

  // Also track the candidate with the largest minimum slack (even if negative) for a clear diagnostic on fallback.
  int64_t closest_k = k_lo;
  int64_t closest_slack = INT64_MIN;
  int64_t closest_needed[2] = {0, 0};
  int64_t closest_free_after[2] = {0, 0};

  for (int64_t k = k_lo; k <= k_hi; ++k) {
    const int64_t comp0 = comp_pref[static_cast<size_t>(k)];
    const int64_t comp1 = total_comp - comp0;
    const int64_t qsa0 = qsa_pref[static_cast<size_t>(k)];
    const int64_t qsa1 = total_qsa - qsa0;

    const int64_t need0 = own_weights + comp0 + (total_qsa + qsa0) * in.qsa_bytes_per_layer + in.fixed_overhead_bytes;
    const int64_t need1 = own_weights + comp1 + (total_qsa + qsa1) * in.qsa_bytes_per_layer + in.fixed_overhead_bytes;
    const int64_t free0 = in.free_bytes[0] - need0;
    const int64_t free1 = in.free_bytes[1] - need1;
    const int64_t slack0 = free0 - in.reserve_bytes[0];
    const int64_t slack1 = free1 - in.reserve_bytes[1];
    const int64_t min_slack = std::min(slack0, slack1);

    if (min_slack > closest_slack) {
      closest_slack = min_slack;
      closest_k = k;
      closest_needed[0] = need0;
      closest_needed[1] = need1;
      closest_free_after[0] = free0;
      closest_free_after[1] = free1;
    }

    if (slack0 >= 0 && slack1 >= 0) {
      const int64_t dist = std::abs(k - k_target);
      if (best_k == 0 || dist < best_dist || (dist == best_dist && min_slack > best_slack)) {
        best_k = k;
        best_dist = dist;
        best_slack = min_slack;
        out.needed_bytes[0] = need0;
        out.needed_bytes[1] = need1;
        out.free_after_bytes[0] = free0;
        out.free_after_bytes[1] = free1;
      }
    }
  }

  if (best_k > 0) {
    out.split = best_k;
    return out;
  }

  out.needed_bytes[0] = closest_needed[0];
  out.needed_bytes[1] = closest_needed[1];
  out.free_after_bytes[0] = closest_free_after[0];
  out.free_after_bytes[1] = closest_free_after[1];
  char buf[256];
  std::snprintf(buf, sizeof buf,
                "insufficient free VRAM for hybrid (best k=%lld needs rank 0 %.2f/%.2f GiB, rank 1 %.2f/%.2f GiB, "
                "reserve %.2f/%.2f GiB)",
                static_cast<long long>(closest_k),
                static_cast<double>(closest_needed[0]) / kHybridGiB,
                static_cast<double>(in.free_bytes[0]) / kHybridGiB,
                static_cast<double>(closest_needed[1]) / kHybridGiB,
                static_cast<double>(in.free_bytes[1]) / kHybridGiB,
                static_cast<double>(in.reserve_bytes[0]) / kHybridGiB,
                static_cast<double>(in.reserve_bytes[1]) / kHybridGiB);
  out.reason = buf;
  return out;
}

}  // namespace r4dx::model::qwen4moe
