// CPU-only unit test for src/model/qwen4moe_hybrid_budget.h (auto split selection + TP2 fallback).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "qwen4moe_hybrid_budget.h"

namespace {

using namespace r4dx::model::qwen4moe;

void Check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

HybridSplitInput MakeQwen4Moe(double per_layer_gib, int64_t max_ctx, double free0_gib, double free1_gib) {
  HybridSplitInput in;
  in.num_layers = 40;
  in.max_ple_layer = 2;  // PLE at layer 2 (1-indexed 3)
  in.rank_layer_bytes.assign(40, static_cast<int64_t>(per_layer_gib * kHybridGiB));
  in.comp_layer_bytes.assign(40, static_cast<int64_t>(per_layer_gib * kHybridGiB));
  in.is_qsa.assign(40, false);
  for (int i = 3; i < 40; i += 4) in.is_qsa[static_cast<size_t>(i)] = true;
  in.tail_bytes = static_cast<int64_t>(0.25 * kHybridGiB);
  in.qsa_bytes_per_layer = EstimateQsaBytesPerLayer(max_ctx, /*kv_heads_rank=*/1, /*head_dim=*/256,
                                                    /*indexer_head_dim=*/128, /*compress_ratio=*/16);
  in.free_bytes[0] = static_cast<int64_t>(free0_gib * kHybridGiB);
  in.free_bytes[1] = static_cast<int64_t>(free1_gib * kHybridGiB);
  return in;
}

}  // namespace

int main() {
  // 1. iq4r (~0.23 GiB/layer): balanced k=20 from 8k all the way to 512k even with 6 GiB desktop usage on rank 1.
  {
    const auto p8k = ChooseHybridSplit(MakeQwen4Moe(0.23, 8192, 31.7, 25.5));
    Check(p8k.split == 20, "iq4r 8k picks balanced split 20");
    const auto p512k = ChooseHybridSplit(MakeQwen4Moe(0.23, 540672, 31.7, 25.5));
    Check(p512k.split == 20, "iq4r 512k still fits balanced split 20");
  }

  // 2. iq8r (~0.418 GiB/layer): at 32k with ~6 GiB desktop on rank 1 (25.8 GiB avail), k=20 overflows rank 1's reserve,
  //    so auto-split shifts layers to headless rank 0 (e.g. k=23..26).
  {
    const auto p32k = ChooseHybridSplit(MakeQwen4Moe(0.418, 36864, 31.7, 26.5));
    Check(p32k.split > 20 && p32k.split <= 26, "iq8r 32k shifts split > 20 to relieve desktop card");
    Check(p32k.free_after_bytes[0] >= kHybridDefaultReserveBytes, "iq8r 32k honors rank 0 reserve");
    Check(p32k.free_after_bytes[1] >= kHybridDefaultReserveBytes, "iq8r 32k honors rank 1 reserve");
  }

  // 3. iq8r at 128k with desktop on rank 1 (25.5 GiB avail): cannot fit within reserve + balance band -> TP2 fallback.
  {
    const auto p128k = ChooseHybridSplit(MakeQwen4Moe(0.418, 139264, 31.7, 25.5));
    Check(p128k.split == 0, "iq8r 128k falls back to TP2");
    Check(!p128k.reason.empty(), "iq8r 128k fallback explains why");
  }

  // 4. iq8r at 256k with desktop usage on rank 1 (28.5 GiB avail), or 512k even with both cards completely free -> TP2 fallback.
  {
    const auto p256k = ChooseHybridSplit(MakeQwen4Moe(0.418, 274432, 31.7, 28.5));
    Check(p256k.split == 0, "iq8r 256k with desktop usage falls back to TP2");
    const auto p512k = ChooseHybridSplit(MakeQwen4Moe(0.418, 540672, 31.7, 31.7));
    Check(p512k.split == 0, "iq8r 512k falls back to TP2 even with both cards free");
  }

  // 5. PLE constraint: k must stay strictly above max_ple_layer.
  {
    auto in = MakeQwen4Moe(0.23, 8192, 31.7, 31.7);
    in.max_ple_layer = 22;
    const auto p = ChooseHybridSplit(in);
    Check(p.split == 23, "PLE at layer 22 forces split >= 23");
  }

  // 6. Default min-rows threshold is above 4k so 4k prompts fall back to TP2.
  Check(kHybridDefaultMinRows > 4102 && kHybridDefaultMinRows <= 8192, "default min_rows skips 4k and enables 8k+");

  std::printf("test_qwen4moe_hybrid_budget_cpu: ALL OK\n");
  return 0;
}
