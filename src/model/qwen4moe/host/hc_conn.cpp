#include "r4dx/model/qwen4moe/hc_conn.h"

#include <stdexcept>
#include <string>

#include "r4dx/core/error.hpp"
#include "r4dx/model/qwen4moe/common.h"
#include "r4dx/model/qwen4moe/fuse_flags.h"
#include "r4dx/model/qwen4moe/hc_bf16_gemm.h"
#include "r4dx/model/qwen4moe/hc_fused.h"
#include "r4dx/model/qwen4moe/hc_kernels.h"
#include "r4dx/model/qwen4moe/hc_prefill.h"
#include <cstdlib>

namespace r4dx::model::qwen4moe {

namespace {

constexpr const char* kCtx = "qwen4moe::HyperConn";

[[noreturn]] void Fail(const std::string& msg) { qwen4moe::Fail(kCtx, msg); }
void Check(int code, const char* what) { qwen4moe::Check(kCtx, code, what); }

// Prefill path (hc_prefill.h): large row counts only; R4DX_Q4_HC_LEGACY=1 keeps the old chain for A/B.
constexpr int64_t kPrefillMinRows = 128;
bool LegacyHc() {
  const char* e = std::getenv("R4DX_Q4_HC_LEGACY");
  return e != nullptr && e[0] == '1' && e[1] == 0;
}

// R4DX_Q4_PROF_SKIP containing "hc": profiling only (qwen4moe_stage.cpp ProfSkip); Prep writes nothing.
bool SkipHc() {
  static const bool on = [] {
    const char* e = std::getenv("R4DX_Q4_PROF_SKIP");
    return e != nullptr && ("," + std::string(e) + ",").find(",hc,") != std::string::npos;
  }();
  return on;
}

void Mark(const char* p) {
  auto& h = HcMarkHook();
  if (h) h(p);
}

}  // namespace

std::function<void(const char*)>& HcMarkHook() {
  thread_local std::function<void(const char*)> hook;
  return hook;
}

HyperConn::HyperConn(const HyperConnConfig& cfg, const HyperConnWeights& w) : cfg_(cfg), w_(w) {
  if (cfg.hc < 1 || cfg.hidden < 1 || cfg.lowrank < 1) Fail("non-positive dimension in the config");
  if (w.norm == nullptr) Fail("missing norm weight");
  const int64_t wide = static_cast<int64_t>(cfg.hc) * cfg.hidden;
  CheckLinear(kCtx, w.down, "down", cfg.lowrank, wide);
  CheckLinear(kCtx, w.up, "up", wide, cfg.lowrank);
  if (w.inject != nullptr) CheckLinear(kCtx, w.inject, "inject", cfg.hc, wide);
  if ((w.down_mx != nullptr) != (w.up_mx != nullptr)) Fail("down_mx and up_mx come together");
  if (w.down_mx != nullptr) {
    CheckLinear(kCtx, w.down_mx, "down_mx", cfg.lowrank, wide);
    CheckLinear(kCtx, w.up_mx, "up_mx", wide, cfg.lowrank);
    // kMxfp8 (R4DX_Q4_HC_FP8) or kW8a16 = the int8 tile packing of q4x_hc_pack_i8_bf16 (R4DX_Q4_HC_I8; codes in w8_wq,
    // f16 scales in w8_ws)
    const bool mx = w.down_mx->layout == Layout::kMxfp8 && w.up_mx->layout == Layout::kMxfp8;
    const bool i8 = w.down_mx->layout == Layout::kW8a16 && w.up_mx->layout == Layout::kW8a16;
    if (!mx && !i8) Fail("down_mx / up_mx must both be mxfp8 or both the int8 packing");
  }
}

size_t HyperConn::ArenaBytes(int64_t rows) const {
  const size_t r = static_cast<size_t>(rows), wide = static_cast<size_t>(cfg_.hc) * cfg_.hidden;
  return Padded(r * wide * 2) +                              // n
         Padded(r * static_cast<size_t>(cfg_.lowrank) * 2) +  // silu(down(n) / hc)
         Padded(r * wide * 2) +                              // up(...)
         Padded(r * static_cast<size_t>(cfg_.hc) * 2) +      // inj of ApplyBlock
         Padded(r * static_cast<size_t>(cfg_.hidden) * 2) +   // x of ApplyBlock
         Padded(r * static_cast<size_t>(cfg_.hidden) * 2);    // block_out of ApplyBlock
}

bool HyperConn::CanPrefillStatsFused(int64_t rows) const {
  return rows >= kPrefillMinRows && !LegacyHc() && q4x_hc_pf_supported(cfg_.hc, cfg_.hidden, cfg_.lowrank) != 0 &&
         w_.down->layout == Layout::kBf16 && w_.up->layout == Layout::kBf16 &&
         (w_.inject == nullptr || w_.inject->layout == Layout::kBf16);
}

void HyperConn::PrepWithInv(hipStream_t stream, core::Arena& arena, const uint16_t* h, const float* inv_in,
                            int64_t rows, uint16_t* x_out, uint16_t* inj_out) const {
  if (rows <= 0 || SkipHc()) return;
  if ((w_.inject != nullptr) != (inj_out != nullptr)) {
    Fail(w_.inject != nullptr ? "inj_out is required (this block has inject weights)"
                              : "inj_out given but this block has no inject weights");
  }
  if (!CanPrefillStatsFused(rows)) {
    Prep(stream, arena, h, rows, x_out, inj_out);
    return;
  }
  uint16_t* mid_pf = arena.Alloc<uint16_t>(static_cast<size_t>(rows * cfg_.lowrank));
  float* scratch = arena.Alloc<float>(static_cast<size_t>(q4x_hc_pf_scratch_floats(rows, cfg_.hidden)));
  Check(q4x_hc_pf_gemm1(h, inv_in, w_.norm, w_.down->bf16_w.data(), w_.inject != nullptr ? w_.inject->bf16_w.data() : nullptr,
                        mid_pf, inj_out, scratch, rows, cfg_.hidden, stream),
        "hc pf gemm1");
  Mark("hc.down");
  Check(q4x_hc_pf_up_mix(mid_pf, w_.up->bf16_w.data(), h, inv_in, w_.norm, x_out, rows, cfg_.hidden, stream), "hc pf up/mix");
  Mark("hc.up");
}

void HyperConn::Prep(hipStream_t stream, core::Arena& arena, const uint16_t* h, int64_t rows, uint16_t* x_out,
                     uint16_t* inj_out) const {
  if (rows <= 0 || SkipHc()) return;
  if ((w_.inject != nullptr) != (inj_out != nullptr)) {
    Fail(w_.inject != nullptr ? "inj_out is required (this block has inject weights)"
                              : "inj_out given but this block has no inject weights");
  }
  const int64_t wide = static_cast<int64_t>(cfg_.hc) * cfg_.hidden;
  if (rows >= kPrefillMinRows && !LegacyHc() && q4x_hc_pf_supported(cfg_.hc, cfg_.hidden, cfg_.lowrank) != 0 &&
      w_.down->layout == Layout::kBf16 && w_.up->layout == Layout::kBf16 &&
      (w_.inject == nullptr || w_.inject->layout == Layout::kBf16)) {
    float* inv = arena.Alloc<float>(static_cast<size_t>(rows * cfg_.hc));
    uint16_t* mid_pf = arena.Alloc<uint16_t>(static_cast<size_t>(rows * cfg_.lowrank));
    float* scratch = arena.Alloc<float>(static_cast<size_t>(q4x_hc_pf_scratch_floats(rows, cfg_.hidden)));
    Check(q4x_hc_pf_stats(h, inv, rows, cfg_.eps, cfg_.hidden, stream), "hc pf stats");
    Mark("hc.norm");
    Check(q4x_hc_pf_gemm1(h, inv, w_.norm, w_.down->bf16_w.data(), w_.inject != nullptr ? w_.inject->bf16_w.data() : nullptr,
                          mid_pf, inj_out, scratch, rows, cfg_.hidden, stream),
          "hc pf gemm1");
    Mark("hc.down");
    Check(q4x_hc_pf_up_mix(mid_pf, w_.up->bf16_w.data(), h, inv, w_.norm, x_out, rows, cfg_.hidden, stream), "hc pf up/mix");
    Mark("hc.up");
    return;
  }
  uint16_t* n = arena.Alloc<uint16_t>(static_cast<size_t>(rows * wide));
  Check(q4x_grouped_rmsnorm_bf16(h, w_.norm, n, rows, cfg_.hc, cfg_.hidden, cfg_.eps, stream), "hc norm");
  Mark("hc.norm");
  PrepFromNormed(stream, arena, n, rows, x_out, inj_out);
}

void HyperConn::PrepFromNormed(hipStream_t stream, core::Arena& arena, const uint16_t* n_in, int64_t rows,
                               uint16_t* x_out, uint16_t* inj_out) const {
  if (rows <= 0 || SkipHc()) return;
  if ((w_.inject != nullptr) != (inj_out != nullptr)) {
    Fail(w_.inject != nullptr ? "inj_out is required (this block has inject weights)"
                              : "inj_out given but this block has no inject weights");
  }
  const int64_t wide = static_cast<int64_t>(cfg_.hc) * cfg_.hidden;
  uint16_t* mid = arena.Alloc<uint16_t>(static_cast<size_t>(rows * cfg_.lowrank));
  // Small chunks (decode + speculative verify, rows in [1, kPrefillMinRows)): down GEMM + silu + inject GEMM + gate
  // and up GEMM + mix collapse into two launches (hc_fused.h; bit-identical, R4DX_Q4_FUSE_HC=0 switches it off).
  if (rows >= 1 && rows < kPrefillMinRows && w_.down_mx != nullptr && w_.up_mx != nullptr &&
      q4x_hc_fused_mx_supported(cfg_.hc, cfg_.hidden, cfg_.lowrank) != 0 &&
      (w_.inject == nullptr || w_.inject->layout == Layout::kBf16)) {
    if (w_.down_mx->layout == Layout::kW8a16) {
      Check(q4x_hc_prep_gemm1_rows_i8(n_in, w_.down_mx->w8_wq.data(), w_.down_mx->w8_ws.data(),
                                      w_.inject != nullptr ? w_.inject->bf16_w.data() : nullptr, mid, inj_out, cfg_.hc,
                                      cfg_.hidden, cfg_.lowrank, static_cast<int>(rows), 1.0f / static_cast<float>(cfg_.hc),
                                      stream),
            "hc fused down / inject (int8)");
      Check(q4x_hc_prep_up_mix_rows_i8(mid, w_.up_mx->w8_wq.data(), w_.up_mx->w8_ws.data(), n_in, x_out, cfg_.hc,
                                       cfg_.hidden, cfg_.lowrank, static_cast<int>(rows), stream),
            "hc fused up / mix (int8)");
      return;
    }
    Check(q4x_hc_prep_gemm1_rows_mxfp8(n_in, w_.down_mx->mx_wq.data(), w_.down_mx->mx_ws.data(),
                                       w_.inject != nullptr ? w_.inject->bf16_w.data() : nullptr, mid, inj_out, cfg_.hc,
                                       cfg_.hidden, cfg_.lowrank, static_cast<int>(rows), 1.0f / static_cast<float>(cfg_.hc),
                                       stream),
          "hc fused down / inject (mxfp8)");
    Check(q4x_hc_prep_up_mix_rows_mxfp8(mid, w_.up_mx->mx_wq.data(), w_.up_mx->mx_ws.data(), n_in, x_out, cfg_.hc,
                                        cfg_.hidden, cfg_.lowrank, static_cast<int>(rows), stream),
          "hc fused up / mix (mxfp8)");
    return;
  }
  if (rows >= 1 && rows < kPrefillMinRows && (FuseMask() & kFuseHc) != 0 &&
      q4x_hc_fused_supported(cfg_.hc, cfg_.hidden, cfg_.lowrank) != 0 && w_.down->layout == Layout::kBf16 &&
      w_.up->layout == Layout::kBf16 && (w_.inject == nullptr || w_.inject->layout == Layout::kBf16)) {
    Check(q4x_hc_prep_gemm1_rows_bf16(n_in, w_.down->bf16_w.data(),
                                      w_.inject != nullptr ? w_.inject->bf16_w.data() : nullptr, mid, inj_out, cfg_.hc,
                                      cfg_.hidden, cfg_.lowrank, static_cast<int>(rows),
                                      1.0f / static_cast<float>(cfg_.hc), stream),
          "hc fused down / inject");
    Check(q4x_hc_prep_up_mix_rows_bf16(mid, w_.up->bf16_w.data(), n_in, x_out, cfg_.hc, cfg_.hidden, cfg_.lowrank,
                                       static_cast<int>(rows), stream),
          "hc fused up / mix");
    return;
  }
  uint16_t* up = arena.Alloc<uint16_t>(static_cast<size_t>(rows * wide));
  ApplyBf16Linear(stream, arena, *w_.down, n_in, mid, rows);
  Mark("hc.down");
  Check(q4x_hc_silu_scaled_bf16(mid, mid, rows * cfg_.lowrank, 1.0f / static_cast<float>(cfg_.hc), stream),
        "hc silu");
  Mark("hc.silu");
  ApplyBf16Linear(stream, arena, *w_.up, mid, up, rows);
  Mark("hc.up");
  Check(q4x_hc_mix_bf16(n_in, up, x_out, rows, cfg_.hc, cfg_.hidden, stream), "hc mix");
  Mark("hc.mix");
  if (w_.inject != nullptr) {
    ApplyBf16Linear(stream, arena, *w_.inject, n_in, inj_out, rows);
    Mark("hc.injgemm");
    Check(q4x_hc_inject_gate_bf16(inj_out, inj_out, rows * cfg_.hc, cfg_.hc, stream), "hc inject gate");
    Mark("hc.injgate");
  }
}

void HyperConn::Inject(hipStream_t stream, const uint16_t* h, const uint16_t* block_out, const uint16_t* inj,
                       int64_t rows, uint16_t* h_out) const {
  if (rows >= kPrefillMinRows && !LegacyHc() && q4x_hc_pf_supported(cfg_.hc, cfg_.hidden, cfg_.lowrank) != 0) {
    Check(q4x_hc_pf_inject(h, block_out, inj, h_out, rows, cfg_.hidden, stream), "hc pf inject");
    Mark("hc.inject");
    return;
  }
  Check(q4x_hc_inject_bf16(h, block_out, inj, h_out, rows, cfg_.hc, cfg_.hidden, stream), "hc inject");
  Mark("hc.inject");
}

void HyperConn::InjectAndStats(hipStream_t stream, const uint16_t* h, const uint16_t* block_out, const uint16_t* inj,
                               int64_t rows, float next_eps, uint16_t* h_out, float* inv_out) const {
  if (rows >= kPrefillMinRows && !LegacyHc() && q4x_hc_pf_supported(cfg_.hc, cfg_.hidden, cfg_.lowrank) != 0) {
    Check(q4x_hc_pf_inject_stats(h, block_out, inj, h_out, inv_out, rows, next_eps, cfg_.hidden, stream),
          "hc pf inject+stats");
    Mark("hc.inject");
    return;
  }
  Inject(stream, h, block_out, inj, rows, h_out);
}

void HyperConn::Mix(hipStream_t stream, core::Arena& arena, const uint16_t* h, int64_t rows,
                    uint16_t* x_out) const {
  if (w_.inject != nullptr) Fail("Mix is the final mixer; this block has inject weights (use Prep / ApplyBlock)");
  Prep(stream, arena, h, rows, x_out, nullptr);
}

void HyperConn::ApplyBlock(hipStream_t stream, core::Arena& arena, uint16_t* h, int64_t rows,
                           const BlockFn& block) const {
  if (w_.inject == nullptr) Fail("ApplyBlock needs inject weights");
  if (rows <= 0) return;
  uint16_t* x = arena.Alloc<uint16_t>(static_cast<size_t>(rows * cfg_.hidden));
  uint16_t* inj = arena.Alloc<uint16_t>(static_cast<size_t>(rows * cfg_.hc));
  uint16_t* block_out = arena.Alloc<uint16_t>(static_cast<size_t>(rows * cfg_.hidden));
  Prep(stream, arena, h, rows, x, inj);
  block(x, block_out);
  Inject(stream, h, block_out, inj, rows, h);
}

void EmbedRepeat(hipStream_t stream, const uint16_t* table, int64_t vocab, const int32_t* ids, int64_t rows,
                 int hidden, int hc, uint16_t* out) {
  Check(q4x_embed_gather_repeat_bf16(table, ids, out, rows, vocab, hidden, hc, stream), "embed gather");
}

}  // namespace r4dx::model::qwen4moe
