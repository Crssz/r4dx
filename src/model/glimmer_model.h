// r4dx::model::GlimmerModel -- the single-device dense Muse Glimmer 1.5 (`muse_glimmer`,
// Muse-Glimmer-1.5-30B) text engine (docs/glimmer-plan.md 3.1-3.3, task G1-6), and one tensor-parallel rank of it
// (G1-7; GlimmerTpModel drives two). A separate class from Model, GemmaModel and Lfm2Model on purpose: 52 layers of
// gated GQA (sliding + global) + SwiGLU MLP, one sequence, no vision. v1 has no speculative drafter
// (docs/glimmer-plan.md 2.3). Its public surface is GlimmerModel's minus the ShortConv / MoE debug hooks, so
// GlimmerTpModel is a copy-adapt of Lfm2TpModel.
//
// Per decoder layer (bf16 residual stream, docs/glimmer-plan.md 3.2):
//     x = input_layernorm(h)                        r4dx_rmsnorm_bf16 (centered 1 + w, fp32, one rounding)
//     m = GlimmerAttnLayer(x)                       q/k/v/gate, weightless QK norm, rope-or-NoPE, bf16 KV,
//                                                   windowed reference attention, sigmoid gate, o_proj
//     m = post_attention_layernorm(m);  h = h + m   (post norm BEFORE the add, not fused)
//     x = pre_feedforward_layernorm(h)              r4dx_rmsnorm_bf16 (centered 1 + w)
//     f = down(silu(gate(x)) * up(x))               mlp.gate_up gate rows first
//     [TP] all-reduce(f);  f = post_feedforward_layernorm(f);  h = h + f
// then the plain final norm on the last row, the untied lm_head (the rank's vocab slice under TP),
// logits x output_multiplier then tanh softcap 20, fp32 logits. Columns >= RealVocab() are -inf when a mask is
// set (off by default: HF does not mask, and the KL gate compares against HF). The greedy path argmaxes the
// pre-softcap row (mult > 0 and tanh are strictly increasing, so the argmax is the softcapped row's).
//
// State: KV (bf16, contiguous, one cache per layer) is positional, so SaveCheckpoint / RestoreCheckpoint only move the
// position (prompt_checkpoint): nothing is copied.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "dflash_draft.h"
#include "glimmer_container.h"
#include "glimmer_vision_tower.h"
#include "model_types.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/pinned_buffer.hpp"
#include "r4dx/core/stream.hpp"
#include "r4dx/core/tp_comm.hpp"
#include "r4dx/kernels/summary_sampler.hpp"
#include "r4dx/model/attention/glimmer_attention_layer.hpp"
#include "r4dx/model/attention/sliding_kv_cache.hpp"
#include "tp/tp_submit.h"  // tp::SubmitBounder (inert at TP=1)
#include "tp/tp_vocab.h"   // tp::ArgmaxPair, the vocab-split merges

namespace r4dx::model {

class SpanAccumulator;  // profile_span.h

struct GlimmerModelOptions {
  std::string container_path;
  Layout layout = Layout::kBf16;
  int64_t layer_limit = -1;     // tiny fixtures, glimmer-l8
  int64_t max_ctx = 0;          // <= 0: GlimmerConfig::ResolveMaxCtx's default (32768)
  int prefill_chunk = 256;      // rows per prefill chunk, [1, 256]
  bool prompt_checkpoint = false;  // SaveCheckpoint / RestoreCheckpoint allowed (positional: no copy)
  // Logit columns >= real_vocab are -inf. 0 (default): no mask; > 0: that count. R4DX_GLIMMER_REAL_VOCAB overrides.
  int64_t real_vocab = 0;
  // Tensor parallel (GlimmerTpModel fills these per rank; nothing else should): rank `tp_rank` of `tp_world` (1 or 2),
  // the row-parallel sublayer outputs (attn.o, mlp.down) all-reduced through `tp_comm`.
  int tp_world = 1;
  int tp_rank = 0;
  core::TpComm* tp_comm = nullptr;
  int tp_submit_layers = 0;
  int tp_max_inflight_units = 0;
  // DFlash2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant converted with `r4dx-convert --dflash-hf`).
  // Non-empty: load it, capture the target residual at its `target_layers` and inject every committed row.
  // `dflash_draft_k` in [1, 15] (the verify window is k + 1 <= 16 rows).
  std::string dflash_container;
  int64_t dflash_draft_k = 0;
  // TP only: the process's one host copy of the selector codebooks (DflashDraft::LoadHostCodebooks), shared by the ranks.
  std::shared_ptr<const DflashHostCodebooks> dflash_codebooks;
  // Vision (0 = auto, 1 = on, -1 = off). Under TP=2 only rank 0 loads vision weights.
  int vision_mode = 0;
  bool vision_weights_on_this_rank = true;
};

// What DebugLayerForward reports besides the layer output (host copies; device synchronized).
struct GlimmerLayerDebug {
  std::vector<uint16_t> input_norm_out;  // [T, hidden]
  std::vector<uint16_t> attn_out;        // [T, hidden] (after the TP all-reduce)
  std::vector<uint16_t> mid_residual;    // [T, hidden]
  std::vector<uint16_t> post_norm_out;   // [T, hidden]
  std::vector<uint16_t> mlp_out;         // [T, hidden]
};

class GlimmerModel {
 public:
  static GlimmerModel Load(const GlimmerModelOptions& opts);

  GlimmerModel(GlimmerModel&&) = default;
  GlimmerModel& operator=(GlimmerModel&&) = default;

  const GlimmerConfig& Config() const { return container_.Config(); }  // rank-local under TP (vocab_size global)
  const GlimmerContainer& GetContainer() const { return container_; }
  int64_t MaxCtx() const { return max_ctx_; }
  int64_t PositionCount() const { return pos_; }
  int64_t SampledFallbackRows() const { return sampled_fallback_rows_; }
  int64_t KvBytes() const { return kv_bytes_; }
  int64_t RealVocab() const { return real_vocab_; }  // 0 = no mask
  int TpWorld() const { return opts_.tp_world; }
  int TpRank() const { return opts_.tp_rank; }
  int64_t VocabLocal() const { return vocab_local_; }
  tp::SubmitBounder::Stats TpSubmitStats() const { return submit_.GetStats(); }

  // TP only: the load-time warm-up (docs/tp.md 2.9 step 9): one full prefill chunk, a 64-row prefill, a greedy, a sampled
  // and a full-logits step. Ends with Reset(). A lockstep collective.
  void TpWarmup();
  static int64_t WarmupPositions(const GlimmerModelOptions& o);

  void Reset();
  void SaveCheckpoint();     // needs prompt_checkpoint: records the position (KV is positional)
  void RestoreCheckpoint();
  int64_t CheckpointPosition() const { return ckpt_pos_; }

  // Feeds `token_ids` in chunks of <= prefill_chunk rows; returns the fp32 logits[vocab] of the last row
  // (x output_multiplier, tanh-softcapped).
  bool HasVision() const { return vision_.has_value() && vision_->Loaded(); }
  void EncodeImages(const float* pixel_values, int64_t total_patches,
                    const std::vector<vision::GridThw>& grids,
                    core::DeviceBuffer<uint16_t>* out_bf16);
  std::vector<float> Prefill(const std::vector<int32_t>& token_ids);
  std::vector<float> PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                       const std::vector<ImageSpan>& images);
  std::vector<float> DecodeStep(int32_t token_id);
  int32_t DecodeStepGreedy(int32_t token_id);
  int32_t DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng);

  // ---- DFlash2 speculative decode (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) -------------------------------
  // KV is positional, so a verify window needs no rollback: its rejected rows are overwritten by whatever is fed next.
  // Only PositionCount() and the drafter's frontier need care, and both advance only on commit.
  bool DflashEnabled() const { return dflash_.has_value(); }
  int64_t DflashDraftK() const { return dflash_draft_k_; }
  const DflashDraft& Drafter() const { return dflash_.value(); }
  // Off: the feature capture's injection is skipped (a request that never drafts); the next injection then opens a gap
  // in the drafter's ring (DflashDraft::InjectFeatures), correct but cold.
  void SetDflashInjectionEnabled(bool enabled) { dflash_injection_enabled_ = enabled; }
  // One round: draft up to `k` tokens after `token_id` (the last committed token, NOT yet fed), verify [token_id, drafts]
  // in one window, commit the longest prefix the target confirms plus the correction / bonus token, inject the committed
  // rows into the drafter. Greedy: confirmation is the target's argmax (of the softcapped row; the softcap is monotone
  // so it is the pre-softcap row's argmax too). Sampled (temperature > 0): sample-and-match -- each verify row draws one
  // token from the target's own distribution (one rng draw per emitted token, like plain DecodeStepSampled) and a draft
  // is accepted iff it equals that draw, so the output is distributed exactly as plain sampled decode. Under TP every
  // rank runs the same round (replicated drafter, merged vocab shards) and returns the same tokens. `walk_len_out`:
  // tokens the selector walk drafted.
  std::vector<int32_t> DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                              int64_t* walk_len_out = nullptr);
  std::vector<int32_t> DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                               const kernels::SampleParams& params, std::mt19937_64& rng,
                                               int64_t* walk_len_out = nullptr);

  StepProfile DecodeStepProfiled(int32_t token_id);
  StepProfile PrefillProfiled(const std::vector<int32_t>& token_ids);

  // ---- rung-3 test hook (tests/model/test_glimmer_layers.cpp; TP=1 only) ---------------------------------------------
  // Decoder layer `layer` alone on `x_rows` ([T, hidden] bf16 host, T <= prefill_chunk) at absolute position
  // `start_pos`: the layer's own KV continues from earlier calls. Returns the layer output. Does not touch
  // PositionCount().
  std::vector<uint16_t> DebugLayerForward(int64_t layer, const std::vector<uint16_t>& x_rows, int64_t T, int64_t start_pos,
                                          GlimmerLayerDebug* dbg = nullptr);

 private:
  GlimmerModel() = default;
  struct SummaryRequest {
    float inv_temperature = 1.0f;
    kernels::RowSummary* out = nullptr;
  };
  // A verify window (`verify` non-null, 1..8 rows): final norm + lm_head on EVERY row, then per row the argmax
  // (verify->argmax) or, with verify->inv_temperature > 0, the top-64 + logsumexp summary (verify->summaries). pos_ is NOT
  // advanced and nothing is injected.
  struct VerifyRequest {
    float inv_temperature = 0.0f;  // 0: greedy (argmax)
    bool skip_softcap = false;     // true only when params == nullptr (true greedy; never on low-temp fallback)
    std::vector<int32_t>* argmax = nullptr;
    std::vector<kernels::RowSummary>* summaries = nullptr;
  };
  std::vector<float> RunChunk(const std::vector<int32_t>& token_ids, bool want_logits, int32_t* greedy_out,
                              const SummaryRequest* summary_out, SpanAccumulator* prof, bool is_prefill = false,
                              const VerifyRequest* verify = nullptr,
                              const std::vector<ImageSpan>* images = nullptr, int64_t chunk_tok_off = 0);
  std::vector<int32_t> DecodeStepDflashImpl(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                            const kernels::SampleParams* params, std::mt19937_64* rng,
                                            int64_t* walk_len_out);
  void InjectDflashRows(int64_t rows, int64_t start_pos);  // features_dev_ rows [0, rows) -> the drafter
  void MergeVerifyPairs(int64_t rows, std::vector<int32_t>* out);
  void ReadVerifyLogitsRow(int64_t row, std::vector<float>* full);  // the full (TP: gathered) fp32 row of the last window
  void RunLayer(int64_t i, uint16_t* h, int64_t T, int64_t start_pos, SpanAccumulator* prof,
                GlimmerLayerDebug* dbg = nullptr, const int32_t* seqused_rows = nullptr,
                const PreQuantizedActivation* pre_attn_in = nullptr,
                PreQuantizedActivation* pre_attn_next_out = nullptr,
                int64_t num_layers_total = 0);
  void UploadPositions(int64_t start_pos, int64_t T,
                       bool upload_seqused_rows = false);  // positions + optional seqused rows + scalar seqused_k
  void MaskPaddingLogits(float* logits_local, int64_t rows, int64_t row_stride);
  int32_t MergeGreedyPair();
  void MergeSummary(kernels::RowSummary* out);
  void GatherVocabRow(std::vector<float>* full);
  void FetchRowSummary(float inv_temperature, kernels::RowSummary* out);
  void RequireNotTp(const char* what) const;

  GlimmerModelOptions opts_;
  GlimmerContainer container_;
  core::Stream stream_;
  core::Arena arena_;
  int64_t max_ctx_ = 0;
  int max_chunk_ = 256;
  int64_t pos_ = 0;
  bool started_ = false;
  bool prefill_int8_ = false;  // R4DX_PREFILL_INT8: super-chunks run the int8 trellis GEMM
  int64_t sampled_fallback_rows_ = 0;
  int64_t kv_bytes_ = 0;
  int64_t real_vocab_ = 0;

  core::TpComm* comm_ = nullptr;
  int64_t vocab_local_ = 0, vocab_offset_ = 0;
  tp::SubmitBounder submit_;
  int submit_layers_ = 0;
  core::DeviceBuffer<int32_t> argmax_pair_dev_;
  core::DeviceBuffer<uint8_t> topk_lse_ws_;
  std::vector<float> gather_shard_host_;

  std::vector<attention::GlimmerAttnLayer> attn_;   // per layer
  std::optional<attention::SlidingRingGeometry> geo_;
  std::optional<attention::SlidingBlockTable> ring_table_;       // shared by every sliding layer
  std::vector<attention::GemmaKvCache> kv_;         // per layer (bf16: contiguous global, ring sliding)
  std::vector<std::optional<attention::GemmaKvCache>> kv_ckpt_;  // sliding-layer checkpoint copies
  int64_t ckpt_pos_ = -1;

  core::DeviceBuffer<uint16_t> zeros_hidden_;    // bf16 [hidden] zeros: the weightless norms' (1 + w), w = 0
  core::DeviceBuffer<uint16_t> zeros_head_dim_;  // bf16 [head_dim] zeros: the QK norm's (1 + w), w = 0
  core::DeviceBuffer<uint8_t> next_a8_dev_;      // cross-layer fused input_norm_w4a8 staging
  core::DeviceBuffer<float> next_sa_dev_;        // cross-layer fused input_norm_w4a8 scales

  core::PinnedBuffer<int32_t> ids_host_, positions_host_, seqused_rows_host_, seqused_k_host_;
  core::DeviceBuffer<int32_t> ids_dev_, positions_dev_;
  core::DeviceBuffer<int32_t> seqused_rows_dev_;  // [max_chunk]: start_pos + t + 1 (fast-path verify rows)
  core::DeviceBuffer<int32_t> seqused_k_dev_;    // [1]: start_pos + T (fast-path scalar ctx)
  core::DeviceBuffer<uint16_t> buf_h_;  // bf16 residual [max_chunk, hidden]
  core::DeviceBuffer<float> logits_dev_;
  core::DeviceBuffer<int32_t> argmax_dev_, summary_ids_dev_;
  core::DeviceBuffer<float> summary_vals_dev_, summary_lse_dev_;
  std::vector<float> sampled_row_scratch_;

  // ---- Vision ----
  std::optional<GlimmerVisionTower> vision_;

  // ---- DFlash2 ----
  std::optional<DflashDraft> dflash_;
  int64_t dflash_draft_k_ = 0;
  bool dflash_injection_enabled_ = true;
  float dflash_embed_scale_ = 1.0f;
  std::vector<int64_t> feature_layers_;            // layer-INPUT indices captured (the residual entering layer L)
  core::DeviceBuffer<uint16_t> features_dev_;      // [rows, n_layers * hidden] bf16, rows of the last chunk
  int64_t feature_rows_ = 0;
  core::DeviceBuffer<float> verify_logits_dev_;    // [k+1 <= 16, vocab_local_] fp32
  core::DeviceBuffer<int32_t> verify_argmax_dev_;  // [k+1 <= 16] (TP=1)
  core::DeviceBuffer<int32_t> verify_pair_dev_;    // [k+1 <= 16, 2] {local idx, value bits} (TP)
  core::DeviceBuffer<int32_t> verify_sum_ids_dev_;   // [k+1 <= 16, 64]
  core::DeviceBuffer<float> verify_sum_vals_dev_;    // [k+1 <= 16, 64]
  core::DeviceBuffer<float> verify_sum_lse_dev_;     // [k+1 <= 16]
  std::vector<kernels::RowSummary> round_summaries_;

  struct VerifyGraphHandle {
    hipGraphExec_t exec = nullptr;
    VerifyGraphHandle() = default;
    ~VerifyGraphHandle() { Destroy(); }
    VerifyGraphHandle(const VerifyGraphHandle&) = delete;
    VerifyGraphHandle& operator=(const VerifyGraphHandle&) = delete;
    VerifyGraphHandle(VerifyGraphHandle&& o) noexcept : exec(o.exec) { o.exec = nullptr; }
    VerifyGraphHandle& operator=(VerifyGraphHandle&& o) noexcept {
      if (this != &o) {
        Destroy();
        exec = o.exec;
        o.exec = nullptr;
      }
      return *this;
    }
    void Destroy() noexcept {
      if (exec != nullptr) {
        static_cast<void>(hipGraphExecDestroy(exec));
        exec = nullptr;
      }
    }
  };
  VerifyGraphHandle verify_graph_;
  const void* verify_graph_arena_base_ = nullptr;
  int64_t verify_graph_T_ = 0;
  int verify_graph_splits_ = -1;
  bool verify_graph_inv_t_ = false;
  bool verify_graph_skip_softcap_ = false;
  bool verify_graph_capture_ = false;
  int64_t verify_graph_rounds_seen_ = 0;
};

}  // namespace r4dx::model
