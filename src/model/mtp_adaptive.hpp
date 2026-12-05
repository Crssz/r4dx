// Adaptive per-request MTP draft-length controller (lossless: draft_k in [1, k_max] stays within model->DecodeStepMtp*
// acceptance semantics). R4DX_MTP_ADAPTIVE=0 disables adaptation and holds fixed k_max.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace r4dx::model {

class MtpAdaptiveController {
 public:
  static bool DefaultEnabled() {
    const char* e = std::getenv("R4DX_MTP_ADAPTIVE");
    return !(e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0));
  }

  explicit MtpAdaptiveController(int64_t k_max, bool enabled = DefaultEnabled())
      : k_max_(k_max),
        enabled_(enabled),
        cur_k_((enabled && k_max > 1) ? std::min<int64_t>(k_max, 2) : k_max) {}

  int64_t NextK() const { return cur_k_; }
  bool Enabled() const { return enabled_; }
  double Ema() const { return ema_; }

  void RecordRound(int64_t drafted, int64_t accepted) {
    if (!enabled_ || k_max_ <= 1 || drafted <= 0) return;
    const double rate = static_cast<double>(accepted) / static_cast<double>(drafted);
    // Per-draft acceptance falls as k grows, so one pair of cutoffs makes k oscillate. Measured on Qwen4-35B TP2
    // (2026-12-04): k=2 beats k=1 only when k=1 accepts >~80% (technical text: k=1 86%, k=2 62% per draft); on prose
    // (k=1 ~55%, k=2 ~35%) k=1 is ~8% faster, and k>=3 never wins. Hence: leave k=1 only on a high rate, leave k>=2
    // on a moderate one, and a slow EMA so a few lucky rounds do not flip k.
    ema_ = 0.9 * ema_ + 0.1 * rate;
    if (cur_k_ > 1 && ema_ < 0.50) {
      --cur_k_;
    } else if (cur_k_ < k_max_ && ema_ > (cur_k_ == 1 ? 0.75 : 0.80)) {
      ++cur_k_;
    }
  }

 private:
  int64_t k_max_ = 0;
  bool enabled_ = true;
  int64_t cur_k_ = 0;
  double ema_ = 0.55;
};

}  // namespace r4dx::model
