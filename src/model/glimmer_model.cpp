#include "glimmer_model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "dflash_draft_weights.h"
#include "fake_quant_act.h"  // R4DX_FAKEQ_ACT (the int8 GEMM would quantize twice)
#include "fake_quant_w.h"    // R4DX_FAKEQ_W (same)
#include "kernels/model_kernels.h"
#include "linear.h"
#include "lt_gemm.h"       // LtWarmup for hybrid kBf16 body linears (prefill)
#include "prefill_int8.h"  // R4DX_PREFILL_INT8 (super-chunks run the int8 trellis GEMM)
#include "profile_span.h"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/kernels.h"

namespace r4dx::model {

namespace {

inline int64_t P(const void* p) { return reinterpret_cast<int64_t>(p); }

bool DflashTimingEnabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("R4DX_DFLASH_TIMING");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  }();
  return enabled;
}

struct DflashTimingAccum {
  int64_t rounds = 0;
  double draft_ms = 0.0;
  double layers_ms = 0.0;
  double head_ms = 0.0;
  double inject_ms = 0.0;
  ~DflashTimingAccum() {
    if (rounds > 0) {
      const double n = static_cast<double>(rounds);
      const double total = draft_ms + layers_ms + head_ms + inject_ms;
      std::fprintf(stderr,
                   "[dflash-timing] rounds=%lld | draft=%.2f ms | verify_layers=%.2f ms | verify_lm_head=%.2f ms | inject=%.2f ms | sum=%.2f ms/round\n",
                   static_cast<long long>(rounds), draft_ms / n, layers_ms / n, head_ms / n, inject_ms / n,
                   total / n);
    }
  }
};

DflashTimingAccum& DflashTiming() {
  static DflashTimingAccum acc;
  return acc;
}

// Below this temperature the device summary is skipped (the full-logits path takes the draw), as Lfm2Model / Model.
constexpr float kMinSummaryTemperature = 0.01f;

float SummaryInvTemperature(const kernels::SampleParams& params) {
  if (!(params.temperature > 0.0f)) return 0.0f;
  if (params.temperature < kMinSummaryTemperature) return 0.0f;
  const float inv = 1.0f / params.temperature;
  if (!(inv > 0.0f) || !(inv < std::numeric_limits<float>::infinity())) return 0.0f;
  return inv;
}

int64_t ResolveRealVocab(const GlimmerModelOptions& o, int64_t vocab) {
  int64_t rv = o.real_vocab;
  if (const char* e = std::getenv("R4DX_GLIMMER_REAL_VOCAB"); e != nullptr && *e != '\0') rv = std::stoll(e);
  if (rv < 0 || rv >= vocab) rv = 0;  // nothing to mask
  return rv;
}

constexpr uint32_t kNegInfBits = 0xFF800000u;

}  // namespace

// ---- load -----------------------------------------------------------------------------------------------------------

GlimmerModel GlimmerModel::Load(const GlimmerModelOptions& opts) {
  if (opts.prefill_chunk < 1 || opts.prefill_chunk > 256) {
    throw std::invalid_argument("GlimmerModel::Load: prefill_chunk must be in [1, 256]");
  }
  // Wide w8a16 prefill (linear.h): one WMMA launch per M-row chunk instead of one per 64-row slice.
  EnableW8WidePrefill();
  const bool is_tp = opts.tp_world > 1;
  if (opts.tp_world < 1 || opts.tp_world > 2 || opts.tp_rank < 0 || opts.tp_rank >= opts.tp_world) {
    throw std::invalid_argument("GlimmerModel::Load: tp_world must be 1 or 2 and 0 <= tp_rank < tp_world, got " +
                                std::to_string(opts.tp_world) + ", " + std::to_string(opts.tp_rank));
  }
  if (!is_tp && (opts.tp_comm != nullptr || opts.tp_submit_layers != 0 || opts.tp_max_inflight_units != 0)) {
    throw std::invalid_argument("GlimmerModel::Load: tp_comm / tp_submit_layers / tp_max_inflight_units are tensor-parallel "
                                "options (tp_world > 1 only)");
  }
  if (is_tp && (opts.tp_comm == nullptr || opts.tp_comm->World() != opts.tp_world || opts.tp_comm->Rank() != opts.tp_rank)) {
    throw std::invalid_argument("GlimmerModel::Load: tp_world > 1 needs a TpComm endpoint of the same world and rank");
  }
  if (opts.tp_submit_layers < 0 || opts.tp_submit_layers > 64 || opts.tp_max_inflight_units < 0 ||
      opts.tp_max_inflight_units > 64) {
    throw std::invalid_argument("GlimmerModel::Load: tp_submit_layers and tp_max_inflight_units must be in [0, 64]");
  }
  // The per-rank tuning table for a TP rank's thread (docs/tp.md 2.7), cleared again if this load throws.
  SetTp2TuningForThisThread(is_tp);
  struct Tp2FlagOnThrow {
    int uncaught = std::uncaught_exceptions();
    ~Tp2FlagOnThrow() {
      if (std::uncaught_exceptions() > uncaught) SetTp2TuningForThisThread(false);
    }
  } tp2_flag_on_throw;

  GlimmerModel m;
  m.opts_ = opts;
  m.comm_ = opts.tp_comm;
  GlimmerLoadOptions lo;
  lo.layout = opts.layout;
  lo.lm_head_layout = opts.layout;
  lo.layer_limit = opts.layer_limit;
  lo.tp_world = opts.tp_world;
  lo.tp_rank = opts.tp_rank;
  m.container_ = GlimmerContainer::Load(opts.container_path, lo);
  const GlimmerConfig& cfg = m.container_.Config();  // rank-local
  const int64_t hidden = cfg.hidden_size;
  const int64_t layers = m.container_.NumLoadedLayers();
  m.max_ctx_ = cfg.ResolveMaxCtx(opts.max_ctx);
  m.max_chunk_ = opts.prefill_chunk;
  m.vocab_local_ = m.container_.LmHead().N;
  m.vocab_offset_ = cfg.VocabShardBegin();
  if (m.vocab_local_ * opts.tp_world != cfg.vocab_size) {
    throw std::runtime_error("GlimmerModel::Load: lm_head has " + std::to_string(m.vocab_local_) +
                             " rows, not vocab_size / tp_world = " + std::to_string(cfg.vocab_size / opts.tp_world));
  }
  m.real_vocab_ = ResolveRealVocab(opts, cfg.vocab_size);

  const int64_t rows = std::max<int64_t>(m.max_chunk_, 64);  // the warm-up's 64-row prefill
  if (opts.dflash_draft_k < 0) throw std::invalid_argument("GlimmerModel::Load: dflash_draft_k must be >= 0");
  m.ids_host_ = core::PinnedBuffer<int32_t>(static_cast<size_t>(rows));
  m.positions_host_ = core::PinnedBuffer<int32_t>(static_cast<size_t>(rows));
  m.seqused_rows_host_ = core::PinnedBuffer<int32_t>(static_cast<size_t>(rows));
  m.seqused_k_host_ = core::PinnedBuffer<int32_t>(1);
  m.ids_dev_ = core::DeviceBuffer<int32_t>(static_cast<size_t>(rows));
  m.positions_dev_ = core::DeviceBuffer<int32_t>(static_cast<size_t>(rows));
  m.seqused_rows_dev_ = core::DeviceBuffer<int32_t>(static_cast<size_t>(rows));
  m.seqused_k_dev_ = core::DeviceBuffer<int32_t>(1);
  m.buf_h_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(rows * hidden));
  const int64_t m_pad_max = ((rows + 15) / 16) * 16;
  m.next_a8_dev_ = core::DeviceBuffer<uint8_t>(static_cast<size_t>(m_pad_max * hidden));
  m.next_sa_dev_ = core::DeviceBuffer<float>(static_cast<size_t>((hidden / 32) * m_pad_max * 2));
  m.logits_dev_ = core::DeviceBuffer<float>(static_cast<size_t>(m.vocab_local_));
  m.argmax_dev_ = core::DeviceBuffer<int32_t>(1);
  if (is_tp) {
    m.argmax_pair_dev_ = core::DeviceBuffer<int32_t>(2);
    m.topk_lse_ws_ = core::DeviceBuffer<uint8_t>(static_cast<size_t>(r4dx_topk_lse_workspace_bytes()));
    if (opts.tp_submit_layers > 0) {
      m.submit_ = tp::SubmitBounder(opts.tp_max_inflight_units);
      m.submit_layers_ = opts.tp_submit_layers;
    }
  }
  m.summary_ids_dev_ = core::DeviceBuffer<int32_t>(R4DX_TOPK_LSE_K);
  m.summary_vals_dev_ = core::DeviceBuffer<float>(R4DX_TOPK_LSE_K);
  m.summary_lse_dev_ = core::DeviceBuffer<float>(1);
  // The weightless norms' (1 + w) with w = 0: one shared zero row each (docs/glimmer-plan.md 3.2).
  m.zeros_hidden_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(hidden));
  m.zeros_hidden_.Zero();
  m.zeros_head_dim_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(cfg.head_dim));
  m.zeros_head_dim_.Zero();
  // The widest 256-row layer scratch: the MLP gate_up 256 x 39936 bf16 (19.5 MiB at TP=1) + act, or q/k/v/gate +
  // attention out (3 x 256 x 4096 + 256 x 256), plus the GEMM scratch (w8a16 split-K partials, a few MiB).
  m.arena_.Reserve(256ull * 1024 * 1024);

  m.geo_.emplace(static_cast<int>(cfg.sliding_window), /*max_chunk_rows=*/256,
                 attention::GemmaKvCache::kBlockSize, static_cast<int>(m.max_ctx_));
  m.ring_table_.emplace(*m.geo_);
  m.attn_.reserve(static_cast<size_t>(layers));
  m.kv_.reserve(static_cast<size_t>(layers));
  m.kv_ckpt_.resize(static_cast<size_t>(layers));
  const int kvh = static_cast<int>(cfg.num_key_value_heads), hd = static_cast<int>(cfg.head_dim);
  for (int64_t i = 0; i < layers; ++i) {
    const bool full = cfg.IsFullLayer(i);
    if (full) {
      m.kv_.push_back(attention::GemmaKvCache::Contiguous(kvh, hd, m.max_ctx_, attention::GemmaKvDtype::kBf16));
    } else {
      m.kv_.push_back(attention::GemmaKvCache::Ring(kvh, hd, *m.geo_, m.ring_table_->Data(),
                                                    m.ring_table_->Entries(), attention::GemmaKvDtype::kBf16));
      if (opts.prompt_checkpoint) {
        m.kv_ckpt_[static_cast<size_t>(i)].emplace(attention::GemmaKvCache::Ring(
            kvh, hd, *m.geo_, m.ring_table_->Data(), m.ring_table_->Entries(), attention::GemmaKvDtype::kBf16));
      }
    }
    m.kv_bytes_ += static_cast<int64_t>(m.kv_.back().Bytes());
    attention::GlimmerAttnConfig ac;
    ac.hidden = static_cast<int>(hidden);
    ac.heads = static_cast<int>(cfg.num_attention_heads);
    ac.kv_heads = kvh;
    ac.head_dim = hd;
    ac.rope_theta = static_cast<float>(cfg.rope_theta);
    ac.qk_scale_factor = static_cast<float>(cfg.qk_scale_factor);
    ac.rms_norm_eps = static_cast<float>(cfg.rms_norm_eps);
    // A --layers prefix keeps the global rhythm (layer_types is global), so the per-layer kind is positional.
    ac.use_rope = !full;
    ac.sliding_window = ac.use_rope ? static_cast<int>(cfg.sliding_window) : 0;
    m.attn_.emplace_back(ac);
  }
  // ---- DFlash2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant): its own weights + ring, fed by the
  // feature capture. The verify window is k + 1 <= 16 rows (k in [1, 15]).
  if (!opts.dflash_container.empty()) {
    if (opts.dflash_draft_k <= 0 || opts.dflash_draft_k > 15)
      throw std::invalid_argument("GlimmerModel::Load: dflash_draft_k must be in [1, 15], got " +
                                  std::to_string(opts.dflash_draft_k));
    if (m.max_chunk_ < opts.dflash_draft_k + 1)
      throw std::invalid_argument("GlimmerModel::Load: DFlash needs prefill_chunk >= dflash_draft_k + 1 (the verify window)");
    const DflashDraftWeights peek = DflashDraftWeights::Open(opts.dflash_container);  // CPU: metadata + directory only
    const Dflash2Config& dc = peek.Config();
    if (dc.layout.empty()) throw std::runtime_error("GlimmerModel::Load: dflash container has no layout in its __metadata__.dflash2 block");
    if (dc.hidden_size != hidden) {
      throw std::runtime_error("GlimmerModel::Load: dflash container hidden_size " + std::to_string(dc.hidden_size) +
                               " != the target's " + std::to_string(hidden));
    }
    if (dc.vocab_size != cfg.vocab_size) {
      throw std::runtime_error("GlimmerModel::Load: dflash container vocab_size " + std::to_string(dc.vocab_size) +
                               " != the target's " + std::to_string(cfg.vocab_size) + " (it shares the target embedding)");
    }
    if (opts.dflash_draft_k > dc.block_size - 1) {
      throw std::invalid_argument("GlimmerModel::Load: dflash_draft_k " + std::to_string(opts.dflash_draft_k) +
                                  " must be <= block_size - 1 = " + std::to_string(dc.block_size - 1));
    }
    // target_layers are layer-INPUT indices (the converter stores HF hidden_states[id + 1] as id + 1): the residual
    // ENTERING layer L, i.e. layer L-1's output; L == layers is the last layer's output (before the final norm).
    for (size_t i = 0; i < dc.target_layers.size(); ++i) {
      const int64_t l = dc.target_layers[i];
      if (l < 0 || l > layers || (i > 0 && l <= dc.target_layers[i - 1])) {
        throw std::runtime_error("GlimmerModel::Load: dflash target layers must be ascending in [0, " + std::to_string(layers) +
                                 "], got " + std::to_string(l));
      }
    }
    DflashDraftOptions d;
    d.container_path = opts.dflash_container;
    d.layout = LayoutFromName(dc.layout);
    d.max_inject_rows = 64;
    // The TARGET lm_head's rows: the whole vocabulary at TP=1, this rank's slice under TP (the drafter merges its per-rank
    // top-k with the peer's, docs/tp.md 8.2).
    d.lm_head_vocab = m.vocab_local_;
    if (is_tp) {
      d.vocab_offset = m.vocab_offset_;
      d.global_vocab = cfg.vocab_size;
      d.comm = m.comm_;
      d.shared_codebooks = opts.dflash_codebooks;
    }
    m.dflash_ = DflashDraft::Load(d);
    m.dflash_draft_k_ = opts.dflash_draft_k;
    m.dflash_embed_scale_ = static_cast<float>(dc.embed_scale);
    m.feature_layers_ = dc.target_layers;
    m.features_dev_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(rows) * m.feature_layers_.size() *
                                                   static_cast<size_t>(hidden));
    const int64_t kW = opts.dflash_draft_k + 1;
    m.verify_logits_dev_ = core::DeviceBuffer<float>(static_cast<size_t>(kW * m.vocab_local_));
    m.verify_argmax_dev_ = core::DeviceBuffer<int32_t>(kW);
    m.verify_pair_dev_ = core::DeviceBuffer<int32_t>(2 * kW);
    m.verify_sum_ids_dev_ = core::DeviceBuffer<int32_t>(kW * R4DX_TOPK_LSE_K);
    m.verify_sum_vals_dev_ = core::DeviceBuffer<float>(kW * R4DX_TOPK_LSE_K);
    m.verify_sum_lse_dev_ = core::DeviceBuffer<float>(kW);
    if (m.topk_lse_ws_.size() == 0) {
      m.topk_lse_ws_ = core::DeviceBuffer<uint8_t>(static_cast<size_t>(r4dx_topk_lse_workspace_bytes()));
    }
    std::cerr << "[r4dx::model::GlimmerModel] DFlash drafter loaded: " << opts.dflash_container << " (layout " << dc.layout
              << ", " << dc.block_count << " layers, block " << dc.block_size << ", k " << opts.dflash_draft_k
              << ", selector top-" << dc.selector_top_k << ", target layers [";
    for (size_t i = 0; i < dc.target_layers.size(); ++i) std::cerr << (i ? "," : "") << dc.target_layers[i];
    std::cerr << "])\n";
  }
  // ---- Vision tower (optional; rank 0 only under TP=2) ----
  if (opts.vision_mode >= 0 && opts.vision_weights_on_this_rank) {
    GlimmerVisionTower vt = GlimmerVisionTower::TryLoad(opts.container_path, hidden);
    if (vt.Loaded()) {
      m.vision_.emplace(std::move(vt));
    } else if (opts.vision_mode == 1) {
      throw std::runtime_error("GlimmerModel::Load: --vision on, but container has no vision_tower tensors");
    }
  }
  // R4DX_PREFILL_INT8 (prefill_int8.h; ON by default): 256-row super-chunks run the int8 trellis GEMM.
  // No ModelOptions override on this arch (env only); 64-row chunks and tails always run f16.
  m.prefill_int8_ = false;
  {
    const char* why = nullptr;
    PrefillInt8Inputs i8_in;
    i8_in.requested = PrefillInt8Request();
    i8_in.wide = m.max_chunk_ == 256;
    i8_in.tp_world = opts.tp_world;
    i8_in.tp2_enabled = ResolvePrefillInt8Tp2(-1);
    i8_in.has_trellis = m.container_.HasTrellis();
    i8_in.rotated_container = false;
    i8_in.fakeq_active =
        FakeQuantActRequest() != kFakeQuantOff || FakeQuantWRequest() != kFakeQuantWOff;
    i8_in.tables_built = -1;
    if (DecidePrefillInt8(i8_in, &why)) {
      const int coarse = ResolvePrefillInt8Scales(-1);
      int total = 0;
      const int built =
          m.container_.BuildTrellisI8Scales(m.stream_.get(), &total, coarse == kPrefillInt8ScalesCoarse);
      m.stream_.Synchronize();
      // Re-decide with the real count: any shape without a table row and the Model stays f16.
      i8_in.tables_built = built;
      if (DecidePrefillInt8(i8_in, &why)) m.prefill_int8_ = true;
      std::cerr << "[r4dx::model::GlimmerModel] R4DX_PREFILL_INT8 scales=" << PrefillInt8ScalesName(coarse)
                << " tables " << built << "/" << total << (m.prefill_int8_ ? ": super-chunks run int8" : ": f16")
                << (why != nullptr ? std::string(" (") + why + ")" : std::string()) << "\n";
    } else if (why != nullptr) {
      std::cerr << "[r4dx::model::GlimmerModel] R4DX_PREFILL_INT8 off (" << why << ")\n";
    }
  }
  // hipBLASLt for hybrid containers that keep some body linears in bf16 (e.g. mixed-K EXL3 imports):
  // weights are already bf16 in VRAM, so pass w8_bytes = 0 (never duplicates w8a16 weights). Pure w8a16
  // or pure trellis containers have no bf16 body linears and skip warmup completely.
  {
    std::vector<std::pair<int64_t, int64_t>> bf16_shapes;
    const auto add_bf16 = [&](const QuantLinear& q) {
      if (q.layout != Layout::kBf16 || q.N < 64) return;
      const auto p = std::make_pair(q.N, q.K);
      if (std::find(bf16_shapes.begin(), bf16_shapes.end(), p) == bf16_shapes.end()) bf16_shapes.push_back(p);
    };
    for (int64_t i = 0; i < layers; ++i) {
      const auto& lw = m.container_.Layer(i);
      add_bf16(lw.attn.q);
      add_bf16(lw.attn.k);
      add_bf16(lw.attn.v);
      add_bf16(lw.attn.o);
      add_bf16(lw.attn.gate);
      add_bf16(lw.mlp.gate_up);
      add_bf16(lw.mlp.down);
    }
    if (!bf16_shapes.empty()) {
      LtWarmup(m.stream_.get(), bf16_shapes, /*w8_bytes=*/0, m.max_chunk_, /*min_rows=*/64);
      std::cerr << "[r4dx::model::GlimmerModel] hipBLASLt bf16 prefill warmup: " << bf16_shapes.size()
                << " shape(s) (w8_bytes=0, min_rows=64, no weight copy)\n";
    }
  }
  m.stream_.Synchronize();
  const bool fast_attn = (hd == 128 && cfg.Gqa() == 16 && !attention::GlimmerAttnForceRef());
  std::cerr << "[r4dx::model::GlimmerModel] " << layers << " layers (" << cfg.NumFullLayers() << " global + "
            << (layers - cfg.NumFullLayers()) << " sliding), max_ctx " << m.max_ctx_ << ", KV bf16 = "
            << (static_cast<double>(m.kv_bytes_) / (1024.0 * 1024.0 * 1024.0)) << " GiB, "
            << (fast_attn ? "attention libr4d h128-gqa16" : "attention reference kernel")
            << " (head_dim " << hd << ", GQA " << cfg.Gqa() << ", " << (attention::GlimmerAttnConfig{}.qk_scale_factor)
            << " q-scale, sliding window " << cfg.sliding_window << "), residual bf16"
            << (m.container_.HasTrellis() ? ", trellis body" : "") << ", logit mask "
            << (m.real_vocab_ > 0 ? ">= " + std::to_string(m.real_vocab_) : std::string("off"));
  if (is_tp) std::cerr << ", TP rank " << opts.tp_rank << "/" << opts.tp_world << " (vocab shard " << m.vocab_local_ << ")";
  std::cerr << "\n";
  return m;
}

// ---- sequence state -------------------------------------------------------------------------------------------------

void GlimmerModel::Reset() {
  // KV is positional: every write lands before anything reads it, so nothing is cleared.
  container_.ZeroTrellisTickets(stream_.get());
  stream_.Synchronize();
  pos_ = 0;
  started_ = false;
  arena_.Reset();
  ckpt_pos_ = -1;
  submit_.Reset();
  feature_rows_ = 0;
  if (comm_ != nullptr) verify_graph_.Destroy();
  if (dflash_.has_value()) dflash_->Reset();
}

void GlimmerModel::SaveCheckpoint() {
  if (!opts_.prompt_checkpoint) throw std::runtime_error("GlimmerModel::SaveCheckpoint: loaded without prompt_checkpoint");
  if (!started_) throw std::runtime_error("GlimmerModel::SaveCheckpoint: nothing has been fed yet");
  stream_.Synchronize();
  for (size_t i = 0; i < kv_.size(); ++i) {
    if (kv_ckpt_[i]) kv_ckpt_[i]->CopyFrom(kv_[i]);
  }
  ckpt_pos_ = pos_;
}

void GlimmerModel::RestoreCheckpoint() {
  if (!opts_.prompt_checkpoint) throw std::runtime_error("GlimmerModel::RestoreCheckpoint: loaded without prompt_checkpoint");
  if (ckpt_pos_ < 0) throw std::runtime_error("GlimmerModel::RestoreCheckpoint: no checkpoint since Load()/Reset()");
  stream_.Synchronize();
  for (size_t i = 0; i < kv_.size(); ++i) {
    if (kv_ckpt_[i]) kv_[i].CopyFrom(*kv_ckpt_[i]);
  }
  pos_ = ckpt_pos_;
  started_ = true;
  arena_.Reset();
  feature_rows_ = 0;
  if (dflash_.has_value() && dflash_->InjectedCount() > pos_) dflash_->Rewind(pos_);
}

void GlimmerModel::UploadPositions(int64_t start_pos, int64_t T, bool upload_seqused_rows) {
  for (int64_t t = 0; t < T; ++t) positions_host_[static_cast<size_t>(t)] = static_cast<int32_t>(start_pos + t);
  positions_dev_.CopyFromHostAsync(positions_host_.data(), static_cast<size_t>(T), stream_);
  // The libr4d fast path's device-side context lengths (GlimmerAttnLayer::Forward): the verify rows'
  // own ctx (start_pos + t + 1, only read when verify != nullptr) and the scalar ctx (start_pos + T).
  if (upload_seqused_rows) {
    for (int64_t t = 0; t < T; ++t) seqused_rows_host_[static_cast<size_t>(t)] = static_cast<int32_t>(start_pos + t + 1);
    seqused_rows_dev_.CopyFromHostAsync(seqused_rows_host_.data(), static_cast<size_t>(T), stream_);
  }
  seqused_k_host_[0] = static_cast<int32_t>(start_pos + T);
  seqused_k_dev_.CopyFromHostAsync(seqused_k_host_.data(), 1, stream_);
}

void GlimmerModel::MaskPaddingLogits(float* logits_local, int64_t rows, int64_t row_stride) {
  if (real_vocab_ <= 0) return;
  const int64_t first = std::max<int64_t>(0, real_vocab_ - vocab_offset_);  // first masked LOCAL column
  if (first >= vocab_local_) return;
  for (int64_t r = 0; r < rows; ++r) {
    R4DX_HIP_CHECK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(logits_local + r * row_stride + first),
                                     static_cast<int>(kNegInfBits), static_cast<size_t>(vocab_local_ - first),
                                     stream_.get()));
  }
}

// ---- one decoder layer ----------------------------------------------------------------------------------------------

void GlimmerModel::RunLayer(int64_t i, uint16_t* h, int64_t T, int64_t start_pos, SpanAccumulator* prof,
                          GlimmerLayerDebug* dbg, const int32_t* seqused_rows,
                          const PreQuantizedActivation* pre_attn_in,
                          PreQuantizedActivation* pre_attn_next_out,
                          int64_t num_layers_total) {
  const GlimmerConfig& cfg = container_.Config();
  const int64_t hidden = cfg.hidden_size;
  const int64_t I = cfg.intermediate_size;  // the rank's
  const float eps = static_cast<float>(cfg.rms_norm_eps);
  const float post_eps = static_cast<float>(cfg.post_norm_eps);
  const hipStream_t s_raw = stream_.get();
  const int64_t s = P(s_raw);
  const GlimmerLayerWeights& lw = container_.Layer(i);
  const size_t n = static_cast<size_t>(T * hidden);
  const auto take = [&](std::vector<uint16_t>* dst, const uint16_t* src) {
    if (dbg == nullptr) return;
    stream_.Synchronize();
    dst->resize(n);
    R4DX_HIP_CHECK(hipMemcpy(dst->data(), src, n * sizeof(uint16_t), hipMemcpyDeviceToHost));
  };

  uint16_t* x = arena_.Alloc<uint16_t>(n, 16);
  uint16_t* sub = arena_.Alloc<uint16_t>(n, 16);
  // ---- attention half: post norm BEFORE the residual add (not fused) ----
  const int g_q = EffectiveW4a16Group(lw.attn.q.w4a16_group);
  const bool fuse_attn_w4a8 =
      hidden % 64 == 0 && W4a8UseFor(lw.attn.q, T) && W4a8UseFor(lw.attn.k, T) &&
      W4a8UseFor(lw.attn.v, T) && W4a8UseFor(lw.attn.gate, T) &&
      EffectiveW4a16Group(lw.attn.k.w4a16_group) == g_q &&
      EffectiveW4a16Group(lw.attn.v.w4a16_group) == g_q &&
      EffectiveW4a16Group(lw.attn.gate.w4a16_group) == g_q;
  PreQuantizedActivation pre_attn;
  if (pre_attn_in != nullptr && pre_attn_in->a8 != nullptr && pre_attn_in->w4a8_group == g_q) {
    pre_attn = *pre_attn_in;
  } else if (fuse_attn_w4a8) {
    const int64_t m_pad = ((T + 15) / 16) * 16;
    uint8_t* a8 = arena_.Alloc<uint8_t>(static_cast<size_t>(m_pad * hidden), 16);
    float* sa = arena_.Alloc<float>(static_cast<size_t>((hidden / g_q) * m_pad * 2), 16);
    ProfiledCall(prof, s_raw, "layer.input_norm_w4a8", [&] {
      r4dx_rmsnorm_w4a8_bf16(P(h), P(lw.input_norm.data()), dbg ? P(x) : 0, P(a8), P(sa), T, hidden,
                             eps, g_q, s);
    });
    pre_attn.a8 = a8;
    pre_attn.sa = sa;
    pre_attn.w4a8_group = g_q;
  } else {
    ProfiledCall(prof, s_raw, "layer.input_norm",
                 [&] { r4dx_rmsnorm_bf16(P(h), P(lw.input_norm.data()), P(x), T, hidden, eps, s); });
  }
  take(dbg ? &dbg->input_norm_out : nullptr, x);
  attention::GlimmerAttnLayerWeights aw;
  aw.q = &lw.attn.q;
  aw.k = &lw.attn.k;
  aw.v = &lw.attn.v;
  aw.o = &lw.attn.o;
  aw.gate = &lw.attn.gate;
  aw.zeros_head_dim = zeros_head_dim_.data();  // the weightless QK norm's (1 + w), w = 0
  attn_[static_cast<size_t>(i)].Forward(arena_, x, sub, aw, kv_[static_cast<size_t>(i)], static_cast<int>(T),
                                        static_cast<int>(start_pos), positions_dev_.data(), seqused_k_dev_.data(),
                                        s_raw, prof, comm_, seqused_rows, fuse_attn_w4a8 ? &pre_attn : nullptr);
  uint16_t* gu = arena_.Alloc<uint16_t>(static_cast<size_t>(T * 2 * I), 16);
  if (dbg == nullptr && hidden % 64 == 0 && W4a8UseFor(lw.mlp.gate_up, T)) {
    const int g_gu = EffectiveW4a16Group(lw.mlp.gate_up.w4a16_group);
    const int64_t m_pad = ((T + 15) / 16) * 16;
    uint8_t* a8 = arena_.Alloc<uint8_t>(static_cast<size_t>(m_pad * hidden), 16);
    float* sa = arena_.Alloc<float>(static_cast<size_t>((hidden / g_gu) * m_pad * 2), 16);
    ProfiledCall(prof, s_raw, "layer.post_res_pre_ffn_w4a8", [&] {
      r4dx_post_norm_res_pre_norm_w4a8_bf16(P(sub), P(lw.post_attn_norm.data()), P(h),
                                            P(lw.pre_ffn_norm.data()), P(a8), P(sa), T, hidden,
                                            post_eps, eps, g_gu, s);
    });
    PreQuantizedActivation pre_ffn;
    pre_ffn.a8 = a8;
    pre_ffn.sa = sa;
    pre_ffn.w4a8_group = g_gu;
    ProfiledCall(prof, s_raw, "gemm:mlp.gate_up",
                 [&] { ApplyLinear(s_raw, arena_, lw.mlp.gate_up, x, gu, T, &pre_ffn); });
  } else {
    ProfiledCall(prof, s_raw, "layer.post_attn_norm",
                 [&] { r4dx_rmsnorm_bf16(P(sub), P(lw.post_attn_norm.data()), P(sub), T, hidden, post_eps, s); });
    take(dbg ? &dbg->attn_out : nullptr, sub);
    ProfiledCall(prof, s_raw, "layer.residual_add", [&] { r4dx_residual_add_bf16(P(h), P(sub), P(h), T * hidden, s); });
    take(dbg ? &dbg->mid_residual : nullptr, h);
    // ---- MLP half: x = pre_ffn(h); f = post_ffn(down(silu(gate(x)) * up(x))); h += f ----
    if (hidden % 64 == 0 && W4a8UseFor(lw.mlp.gate_up, T)) {
      const int g_gu = EffectiveW4a16Group(lw.mlp.gate_up.w4a16_group);
      const int64_t m_pad = ((T + 15) / 16) * 16;
      uint8_t* a8 = arena_.Alloc<uint8_t>(static_cast<size_t>(m_pad * hidden), 16);
      float* sa = arena_.Alloc<float>(static_cast<size_t>((hidden / g_gu) * m_pad * 2), 16);
      ProfiledCall(prof, s_raw, "layer.pre_ffn_norm_w4a8", [&] {
        r4dx_rmsnorm_w4a8_bf16(P(h), P(lw.pre_ffn_norm.data()), dbg ? P(x) : 0, P(a8), P(sa), T,
                               hidden, eps, g_gu, s);
      });
      take(dbg ? &dbg->post_norm_out : nullptr, x);
      PreQuantizedActivation pre_ffn;
      pre_ffn.a8 = a8;
      pre_ffn.sa = sa;
      pre_ffn.w4a8_group = g_gu;
      ProfiledCall(prof, s_raw, "gemm:mlp.gate_up",
                   [&] { ApplyLinear(s_raw, arena_, lw.mlp.gate_up, x, gu, T, &pre_ffn); });
    } else {
      ProfiledCall(prof, s_raw, "layer.pre_ffn_norm",
                   [&] { r4dx_rmsnorm_bf16(P(h), P(lw.pre_ffn_norm.data()), P(x), T, hidden, eps, s); });
      take(dbg ? &dbg->post_norm_out : nullptr, x);
      ProfiledCall(prof, s_raw, "gemm:mlp.gate_up", [&] { ApplyLinear(s_raw, arena_, lw.mlp.gate_up, x, gu, T); });
    }
  }
  if (I % 64 == 0 && W4a8UseFor(lw.mlp.down, T)) {
    const int g_dn = EffectiveW4a16Group(lw.mlp.down.w4a16_group);
    const int64_t m_pad = ((T + 15) / 16) * 16;
    uint8_t* a8 = arena_.Alloc<uint8_t>(static_cast<size_t>(m_pad * I), 16);
    float* sa = arena_.Alloc<float>(static_cast<size_t>((I / g_dn) * m_pad * 2), 16);
    ProfiledCall(prof, s_raw, "mlp.silu_mul_w4a8",
                 [&] { r4dx_silu_mul_w4a8_bf16(P(gu), P(a8), P(sa), T, I, 2 * I, g_dn, s); });
    PreQuantizedActivation pre_down;
    pre_down.a8 = a8;
    pre_down.sa = sa;
    pre_down.w4a8_group = g_dn;
    ProfiledCall(prof, s_raw, "gemm:mlp.down",
                 [&] { ApplyLinear(s_raw, arena_, lw.mlp.down, gu, sub, T, &pre_down); });
  } else {
    uint16_t* act = arena_.Alloc<uint16_t>(static_cast<size_t>(T * I), 16);
    ProfiledCall(prof, s_raw, "mlp.silu_mul", [&] { r4dx_silu_mul_bf16(P(gu), P(act), T, I, 2 * I, s); });
    ProfiledCall(prof, s_raw, "gemm:mlp.down", [&] { ApplyLinear(s_raw, arena_, lw.mlp.down, act, sub, T); });
  }
  if (comm_ != nullptr) {
    ProfiledCall(prof, s_raw, "tp.allreduce", [&] {
      if (T >= 64 && (hidden % 16) == 0 && attention::GlimmerTpFp8ArEnabled()) {
        comm_->AllReduceSumBf16RowsFp8(sub, T, hidden, s_raw);
      } else {
        comm_->AllReduceSumBf16Rows(sub, T, hidden, s_raw);
      }
    });
  }
  bool fused_next = false;
  if (pre_attn_next_out != nullptr && dbg == nullptr && i + 1 < num_layers_total && hidden % 64 == 0) {
    const GlimmerLayerWeights& nl = container_.Layer(i + 1);
    const int ng = EffectiveW4a16Group(nl.attn.q.w4a16_group);
    const bool next_ok =
        W4a8UseFor(nl.attn.q, T) && W4a8UseFor(nl.attn.k, T) && W4a8UseFor(nl.attn.v, T) &&
        W4a8UseFor(nl.attn.gate, T) && EffectiveW4a16Group(nl.attn.k.w4a16_group) == ng &&
        EffectiveW4a16Group(nl.attn.v.w4a16_group) == ng &&
        EffectiveW4a16Group(nl.attn.gate.w4a16_group) == ng;
    if (next_ok) {
      ProfiledCall(prof, s_raw, "layer.post_res_next_in_w4a8", [&] {
        r4dx_post_norm_res_pre_norm_w4a8_bf16(P(sub), P(lw.post_ffn_norm.data()), P(h),
                                              P(nl.input_norm.data()), P(next_a8_dev_.data()),
                                              P(next_sa_dev_.data()), T, hidden, post_eps, eps, ng,
                                              s);
      });
      pre_attn_next_out->a8 = next_a8_dev_.data();
      pre_attn_next_out->sa = next_sa_dev_.data();
      pre_attn_next_out->w4a8_group = ng;
      fused_next = true;
    }
  }
  if (!fused_next) {
    if (pre_attn_next_out != nullptr) *pre_attn_next_out = PreQuantizedActivation{};
    ProfiledCall(prof, s_raw, "layer.post_ffn_norm",
                 [&] { r4dx_rmsnorm_bf16(P(sub), P(lw.post_ffn_norm.data()), P(sub), T, hidden, post_eps, s); });
    take(dbg ? &dbg->mlp_out : nullptr, sub);
    ProfiledCall(prof, s_raw, "layer.residual_add", [&] { r4dx_residual_add_bf16(P(h), P(sub), P(h), T * hidden, s); });
  }
  arena_.Reset();
}

std::vector<uint16_t> GlimmerModel::DebugLayerForward(int64_t layer, const std::vector<uint16_t>& x_rows, int64_t T,
                                                    int64_t start_pos, GlimmerLayerDebug* dbg) {
  RequireNotTp("DebugLayerForward");
  const int64_t hidden = container_.Config().hidden_size;
  if (layer < 0 || layer >= container_.NumLoadedLayers()) throw std::out_of_range("GlimmerModel::DebugLayerForward: layer");
  if (T < 1 || T > max_chunk_ || static_cast<int64_t>(x_rows.size()) != T * hidden) {
    throw std::invalid_argument("GlimmerModel::DebugLayerForward: x_rows must be [T, hidden] with 1 <= T <= prefill_chunk");
  }
  if (start_pos < 0 || start_pos + T > max_ctx_) throw std::invalid_argument("GlimmerModel::DebugLayerForward: position");
  stream_.Synchronize();
  buf_h_.CopyFromHost(x_rows.data(), x_rows.size());
  UploadPositions(start_pos, T);
  RunLayer(layer, buf_h_.data(), T, start_pos, nullptr, dbg);
  stream_.Synchronize();
  std::vector<uint16_t> out(x_rows.size());
  buf_h_.CopyToHost(out.data(), out.size());
  return out;
}

// ---- one chunk ------------------------------------------------------------------------------------------------------

std::vector<float> GlimmerModel::RunChunk(const std::vector<int32_t>& token_ids, bool want_logits, int32_t* greedy_out,
                                        const SummaryRequest* summary_out, SpanAccumulator* prof, bool is_prefill,
                                        const VerifyRequest* verify,
                                        const std::vector<ImageSpan>* images, int64_t chunk_tok_off) {
  const int64_t T = static_cast<int64_t>(token_ids.size());
  if (verify != nullptr && (T > 16 || prof != nullptr || want_logits || greedy_out != nullptr || summary_out != nullptr)) {
    throw std::logic_error("GlimmerModel::RunChunk: a verify window is 1..16 rows, unprofiled, with no other logits request");
  }
  if (T < 1 || T > max_chunk_) {
    throw std::runtime_error("GlimmerModel::RunChunk: token_ids.size() must be in [1, " + std::to_string(max_chunk_) + "]");
  }
  if (pos_ + T > max_ctx_) {
    throw std::runtime_error("GlimmerModel::RunChunk: position " + std::to_string(pos_ + T) + " exceeds max_ctx " +
                             std::to_string(max_ctx_));
  }
  const GlimmerConfig& cfg = container_.Config();
  const int64_t hidden = cfg.hidden_size;
  const int64_t num_layers = container_.NumLoadedLayers();
  const float eps = static_cast<float>(cfg.rms_norm_eps);
  const hipStream_t s_raw = stream_.get();
  const int64_t s = P(s_raw);
  for (int32_t id : token_ids) {
    if (id < 0 || id >= cfg.vocab_size) {
      throw std::invalid_argument("GlimmerModel::RunChunk: token id " + std::to_string(id) + " outside [0, " +
                                  std::to_string(cfg.vocab_size) + ")");
    }
  }

  // ---- embedding gather + the weightless embedding RMSNorm (docs/glimmer-plan.md 3.2) ----
  std::copy(token_ids.begin(), token_ids.end(), ids_host_.data());
  ids_dev_.CopyFromHostAsync(ids_host_.data(), static_cast<size_t>(T), stream_);
  uint16_t* h = buf_h_.data();
  UploadPositions(pos_, T, /*upload_seqused_rows=*/verify != nullptr);

  // DFlash feature capture: the residual ENTERING each listed layer, packed [T, n_layers * hidden] (the drafter's fc input).
  const bool capture = !feature_layers_.empty() && prof == nullptr;
  const int64_t n_feat = static_cast<int64_t>(feature_layers_.size());
  const auto capture_layer_input = [&](int64_t layer) {
    if (!capture) return;
    const auto it = std::find(feature_layers_.begin(), feature_layers_.end(), layer);
    if (it == feature_layers_.end()) return;
    const int64_t col = std::distance(feature_layers_.begin(), it);
    R4DX_HIP_CHECK(hipMemcpy2DAsync(features_dev_.data() + col * hidden, static_cast<size_t>(n_feat * hidden) * sizeof(uint16_t),
                                    h, static_cast<size_t>(hidden) * sizeof(uint16_t),
                                    static_cast<size_t>(hidden) * sizeof(uint16_t), static_cast<size_t>(T),
                                    hipMemcpyDeviceToDevice, s_raw));
  };

  // ---- verify window: optionally HIP-graph-captured across embed + 52 layers + lm_head + argmax/topk ----
  static const bool kGlimmerGraphOn = [] {
    const char* e = std::getenv("R4DX_GLIMMER_GRAPH");
    return e == nullptr || *e == '\0' || std::string(e) != "0";
  }();
  const bool use_verify_graph =
      kGlimmerGraphOn && verify != nullptr && T > 8 &&
      (comm_ == nullptr || comm_->SupportsGraphCapture()) && prof == nullptr &&
      !want_logits && greedy_out == nullptr && summary_out == nullptr && arena_.used_bytes() == 0;

  if (use_verify_graph) {
    const bool dt = DflashTimingEnabled();
    const auto dt_t0 = dt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int global_splits = attention::Lfm2PrefillSplits(
        static_cast<int>(pos_ + T), static_cast<int>(T), static_cast<int>(cfg.num_key_value_heads));
    const bool inv_t_pos = verify->inv_temperature > 0.0f;
    const bool skip_softcap = verify->skip_softcap;
    const float mult = static_cast<float>(cfg.output_multiplier);
    const float cap = static_cast<float>(cfg.final_logit_softcapping);
    const int64_t vocab = vocab_local_;

    auto run_verify_body = [&]() {
      r4dx_embedding_gather_bf16(P(container_.EmbedTokensDevice().data()), P(ids_dev_.data()), P(h), T, hidden,
                                 cfg.vocab_size, s);
      r4dx_rmsnorm_bf16(P(h), P(zeros_hidden_.data()), P(h), T, hidden, eps, s);
      PreQuantizedActivation pre_in, pre_next;
      for (int64_t i = 0; i < num_layers; ++i) {
        capture_layer_input(i);
        RunLayer(i, h, T, pos_, nullptr, nullptr, seqused_rows_dev_.data(),
                 pre_in.a8 != nullptr ? &pre_in : nullptr, &pre_next, num_layers);
        pre_in = pre_next;
      }
      capture_layer_input(num_layers);
      uint16_t* xn = arena_.Alloc<uint16_t>(static_cast<size_t>(T * hidden), 16);
      uint16_t* logits_bf16 = arena_.Alloc<uint16_t>(static_cast<size_t>(T * vocab), 16);
      r4dx_rmsnorm_plain_bf16(P(h), P(container_.FinalNorm().data()), P(xn), T, hidden, eps, 0, s);
      ApplyLinear(stream_, arena_, container_.LmHead(), xn, logits_bf16, T);
      if (cap > 0.0f && !skip_softcap) {
        r4dx_model_widen_mult_softcap_bf16_to_f32(P(logits_bf16), P(verify_logits_dev_.data()), T * vocab, mult, cap, s);
      } else {
        r4dx_model_widen_bf16_to_f32(P(logits_bf16), P(verify_logits_dev_.data()), T * vocab, s);
      }
      MaskPaddingLogits(verify_logits_dev_.data(), T, vocab);
      if (inv_t_pos) {
        for (int64_t off = 0; off < T; off += 8) {
          const int chunk = static_cast<int>(std::min<int64_t>(8, T - off));
          r4dx_topk_lse_f32_ws(P(verify_logits_dev_.data() + off * vocab),
                               P(verify_sum_ids_dev_.data() + off * R4DX_TOPK_LSE_K),
                               P(verify_sum_vals_dev_.data() + off * R4DX_TOPK_LSE_K),
                               P(verify_sum_lse_dev_.data() + off), chunk, vocab, verify->inv_temperature, s,
                               P(topk_lse_ws_.data()));
        }
      } else {
        for (int64_t t = 0; t < T; ++t) {
          if (comm_ != nullptr) {
            r4dx_argmax_val_f32(P(verify_logits_dev_.data() + t * vocab), P(verify_pair_dev_.data() + 2 * t),
                                P(verify_pair_dev_.data() + 2 * t + 1), vocab, s);
          } else {
            r4dx_argmax_f32(P(verify_logits_dev_.data() + t * vocab), P(verify_argmax_dev_.data() + t), vocab, s);
          }
        }
      }
    };

    if (verify_graph_.exec != nullptr &&
        (verify_graph_arena_base_ != arena_.base() || verify_graph_T_ != T ||
         verify_graph_splits_ != global_splits || verify_graph_inv_t_ != inv_t_pos ||
         verify_graph_skip_softcap_ != skip_softcap || verify_graph_capture_ != capture)) {
      stream_.Synchronize();
      verify_graph_.Destroy();
      verify_graph_rounds_seen_ = 0;
    }
    if (verify_graph_.exec == nullptr && verify_graph_rounds_seen_ >= 1) {
      const void* base_before = arena_.base();
      if (hipStreamBeginCapture(s_raw, hipStreamCaptureModeThreadLocal) == hipSuccess) {
        struct CaptureGuard {
          hipStream_t st;
          bool capturing = true;
          hipGraph_t graph = nullptr;
          ~CaptureGuard() {
            if (capturing) {
              static_cast<void>(hipStreamEndCapture(st, &graph));
              static_cast<void>(hipGetLastError());
            }
            if (graph != nullptr) static_cast<void>(hipGraphDestroy(graph));
          }
        } guard{s_raw};
        run_verify_body();
        guard.capturing = false;
        if (hipStreamEndCapture(s_raw, &guard.graph) == hipSuccess && guard.graph != nullptr) {
          if (arena_.base() == base_before) {
            hipGraphExec_t exec = nullptr;
            if (hipGraphInstantiate(&exec, guard.graph, nullptr, nullptr, 0) == hipSuccess) {
              verify_graph_.exec = exec;
              verify_graph_arena_base_ = base_before;
              verify_graph_T_ = T;
              verify_graph_splits_ = global_splits;
              verify_graph_inv_t_ = inv_t_pos;
              verify_graph_skip_softcap_ = skip_softcap;
              verify_graph_capture_ = capture;
            } else {
              static_cast<void>(hipGetLastError());
            }
          }
        } else {
          static_cast<void>(hipGetLastError());
        }
      } else {
        static_cast<void>(hipGetLastError());
      }
      if (verify_graph_.exec != nullptr) {
        R4DX_HIP_CHECK(hipGraphLaunch(verify_graph_.exec, s_raw));
      } else {
        arena_.Reset();
        run_verify_body();
      }
    } else if (verify_graph_.exec != nullptr) {
      R4DX_HIP_CHECK(hipGraphLaunch(verify_graph_.exec, s_raw));
    } else {
      run_verify_body();
    }
    ++verify_graph_rounds_seen_;
    arena_.Reset();
    stream_.Synchronize();
    if (dt) {
      const auto dt_t2 = std::chrono::steady_clock::now();
      DflashTiming().layers_ms += std::chrono::duration<double, std::milli>(dt_t2 - dt_t0).count();
    }
    if (inv_t_pos) {
      std::vector<int32_t> ids(static_cast<size_t>(T * R4DX_TOPK_LSE_K));
      std::vector<float> vals(static_cast<size_t>(T * R4DX_TOPK_LSE_K)), lse(static_cast<size_t>(T));
      verify_sum_ids_dev_.CopyToHost(ids.data(), ids.size());
      verify_sum_vals_dev_.CopyToHost(vals.data(), vals.size());
      verify_sum_lse_dev_.CopyToHost(lse.data(), lse.size());
      verify->summaries->resize(static_cast<size_t>(T));
      const int32_t offset = comm_ != nullptr ? static_cast<int32_t>(vocab_offset_) : 0;
      for (int64_t t = 0; t < T; ++t) {
        kernels::RowSummary& r = (*verify->summaries)[static_cast<size_t>(t)];
        r.k = R4DX_TOPK_LSE_K;
        r.vocab = vocab;
        r.inv_temperature = verify->inv_temperature;
        r.lse = lse[static_cast<size_t>(t)];
        for (int j = 0; j < R4DX_TOPK_LSE_K; ++j) {
          r.ids[j] = ids[static_cast<size_t>(t * R4DX_TOPK_LSE_K + j)] + offset;
          r.vals[j] = vals[static_cast<size_t>(t * R4DX_TOPK_LSE_K + j)];
        }
      }
      if (comm_ != nullptr) {
        static_assert(std::is_trivially_copyable_v<kernels::RowSummary>,
                      "row summaries cross the host exchange as raw bytes");
        const int world = comm_->World();
        constexpr int64_t kW = 16;
        std::array<kernels::RowSummary, 2 * kW> all{};
        comm_->HostAllGather(verify->summaries->data(), static_cast<size_t>(T) * sizeof(kernels::RowSummary),
                             all.data());
        std::array<kernels::RowSummary, 2> per_rank{};
        for (int64_t t = 0; t < T; ++t) {
          for (int w = 0; w < world; ++w) {
            per_rank[static_cast<size_t>(w)] = all[static_cast<size_t>(w * T + t)];
          }
          (*verify->summaries)[static_cast<size_t>(t)] =
              tp::MergeRowSummaries(per_rank.data(), world, container_.Config().vocab_size);
        }
      }
    } else {
      verify->argmax->resize(static_cast<size_t>(T));
      if (comm_ != nullptr) {
        MergeVerifyPairs(T, verify->argmax);
      } else {
        verify_argmax_dev_.CopyToHost(verify->argmax->data(), static_cast<size_t>(T));
      }
    }
    feature_rows_ = capture ? T : 0;
    started_ = true;
    return {};
  }

  ProfiledCall(prof, s_raw, "embed", [&] {
    r4dx_embedding_gather_bf16(P(container_.EmbedTokensDevice().data()), P(ids_dev_.data()), P(h), T, hidden,
                               cfg.vocab_size, s);
    r4dx_rmsnorm_bf16(P(h), P(zeros_hidden_.data()), P(h), T, hidden, eps, s);
  });
  if (images != nullptr && !images->empty()) {
    const int64_t c0 = chunk_tok_off;
    const int64_t c1 = chunk_tok_off + T;
    for (const ImageSpan& sp : *images) {
      const int64_t s0 = sp.offset;
      const int64_t s1 = sp.offset + sp.tokens;
      const int64_t ov0 = std::max(c0, s0);
      const int64_t ov1 = std::min(c1, s1);
      if (ov0 >= ov1) continue;
      const int64_t dst_row = ov0 - c0;
      const int64_t src_row = ov0 - s0;
      const int64_t cnt = ov1 - ov0;
      R4DX_HIP_CHECK(hipMemcpyAsync(
          h + dst_row * hidden, sp.embeds + src_row * hidden,
          static_cast<size_t>(cnt * hidden) * sizeof(uint16_t),
          sp.embeds_on_host ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice, s_raw));
    }
  }

  // R4DX_PREFILL_INT8 (+ the M = 256 f16 path): a full 256-row prefill chunk is a super-chunk; tails,
  // decode rows and verify windows run the slicing path. Mirrors Model::Prefill's scopes.
  const bool super = is_prefill && T == 256 && max_chunk_ == 256;
  const ScopedTrellisM256 trellis_m256_scope(super);
  const ScopedTrellisI8 trellis_i8_scope(super && prefill_int8_);
  // Bounded prefill submission under TP (tp/tp_submit.h), cut the same way on both ranks.
  const bool bounded = comm_ != nullptr && is_prefill && submit_.Active();
  int64_t unit_layers = bounded ? tp::UnitLayersForContext(submit_layers_, pos_ + T) : 0;
  if (bounded && T > 64) unit_layers = std::max<int64_t>(1, unit_layers * 64 / T);
  if (bounded) submit_.Reset();
  const bool dt = (verify != nullptr) && DflashTimingEnabled();
  const auto dt_t0 = dt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  PreQuantizedActivation pre_in, pre_next;
  for (int64_t i = 0; i < num_layers; ++i) {
    if (bounded && i > 0 && i % unit_layers == 0) submit_.EndUnit(s_raw);
    capture_layer_input(i);
    RunLayer(i, h, T, pos_, prof, nullptr, verify != nullptr ? seqused_rows_dev_.data() : nullptr,
             pre_in.a8 != nullptr ? &pre_in : nullptr, &pre_next, num_layers);
    pre_in = pre_next;
  }
  capture_layer_input(num_layers);

  // ---- verify window: final norm + lm_head + softcap on EVERY row, then per-row argmax or row summaries ----
  if (verify != nullptr) {
    std::chrono::steady_clock::time_point dt_t1{};
    if (dt) {
      stream_.Synchronize();
      dt_t1 = std::chrono::steady_clock::now();
      DflashTiming().layers_ms += std::chrono::duration<double, std::milli>(dt_t1 - dt_t0).count();
    }
    const float mult = static_cast<float>(cfg.output_multiplier);
    const float cap = static_cast<float>(cfg.final_logit_softcapping);
    const int64_t vocab = vocab_local_;
    uint16_t* xn = arena_.Alloc<uint16_t>(static_cast<size_t>(T * hidden), 16);
    uint16_t* logits_bf16 = arena_.Alloc<uint16_t>(static_cast<size_t>(T * vocab), 16);
    r4dx_rmsnorm_plain_bf16(P(h), P(container_.FinalNorm().data()), P(xn), T, hidden, eps, 0, s);
    ApplyLinear(stream_, arena_, container_.LmHead(), xn, logits_bf16, T);
    if (cap > 0.0f && !verify->skip_softcap) {
      r4dx_model_widen_mult_softcap_bf16_to_f32(P(logits_bf16), P(verify_logits_dev_.data()), T * vocab, mult, cap, s);
    } else {
      r4dx_model_widen_bf16_to_f32(P(logits_bf16), P(verify_logits_dev_.data()), T * vocab, s);
    }
    MaskPaddingLogits(verify_logits_dev_.data(), T, vocab);
    if (verify->inv_temperature > 0.0f) {
      for (int64_t off = 0; off < T; off += 8) {
        const int chunk = static_cast<int>(std::min<int64_t>(8, T - off));
        r4dx_topk_lse_f32_ws(P(verify_logits_dev_.data() + off * vocab),
                             P(verify_sum_ids_dev_.data() + off * R4DX_TOPK_LSE_K),
                             P(verify_sum_vals_dev_.data() + off * R4DX_TOPK_LSE_K),
                             P(verify_sum_lse_dev_.data() + off), chunk, vocab, verify->inv_temperature, s,
                             P(topk_lse_ws_.data()));
      }
    } else {
      for (int64_t t = 0; t < T; ++t) {
        if (comm_ != nullptr) {
          r4dx_argmax_val_f32(P(verify_logits_dev_.data() + t * vocab), P(verify_pair_dev_.data() + 2 * t),
                              P(verify_pair_dev_.data() + 2 * t + 1), vocab, s);
        } else {
          r4dx_argmax_f32(P(verify_logits_dev_.data() + t * vocab), P(verify_argmax_dev_.data() + t), vocab, s);
        }
      }
    }
    arena_.Reset();
    stream_.Synchronize();
    if (dt) {
      const auto dt_t2 = std::chrono::steady_clock::now();
      DflashTiming().head_ms += std::chrono::duration<double, std::milli>(dt_t2 - dt_t1).count();
    }
    if (verify->inv_temperature > 0.0f) {
      std::vector<int32_t> ids(static_cast<size_t>(T * R4DX_TOPK_LSE_K));
      std::vector<float> vals(static_cast<size_t>(T * R4DX_TOPK_LSE_K)), lse(static_cast<size_t>(T));
      verify_sum_ids_dev_.CopyToHost(ids.data(), ids.size());
      verify_sum_vals_dev_.CopyToHost(vals.data(), vals.size());
      verify_sum_lse_dev_.CopyToHost(lse.data(), lse.size());
      verify->summaries->resize(static_cast<size_t>(T));
      const int32_t offset = comm_ != nullptr ? static_cast<int32_t>(vocab_offset_) : 0;
      for (int64_t t = 0; t < T; ++t) {
        kernels::RowSummary& r = (*verify->summaries)[static_cast<size_t>(t)];
        r.k = R4DX_TOPK_LSE_K;
        r.vocab = vocab;
        r.inv_temperature = verify->inv_temperature;
        r.lse = lse[static_cast<size_t>(t)];
        for (int j = 0; j < R4DX_TOPK_LSE_K; ++j) {
          r.ids[j] = ids[static_cast<size_t>(t * R4DX_TOPK_LSE_K + j)] + offset;
          r.vals[j] = vals[static_cast<size_t>(t * R4DX_TOPK_LSE_K + j)];
        }
      }
      if (comm_ != nullptr) {
        // Batched collective: one HostAllGather across all T rows instead of T separate exchanges.
        static_assert(std::is_trivially_copyable_v<kernels::RowSummary>,
                      "row summaries cross the host exchange as raw bytes");
        const int world = comm_->World();
        constexpr int64_t kW = 16;
        std::array<kernels::RowSummary, 2 * kW> all{};
        comm_->HostAllGather(verify->summaries->data(), static_cast<size_t>(T) * sizeof(kernels::RowSummary),
                             all.data());
        std::array<kernels::RowSummary, 2> per_rank{};
        for (int64_t t = 0; t < T; ++t) {
          for (int w = 0; w < world; ++w) {
            per_rank[static_cast<size_t>(w)] = all[static_cast<size_t>(w * T + t)];
          }
          (*verify->summaries)[static_cast<size_t>(t)] =
              tp::MergeRowSummaries(per_rank.data(), world, container_.Config().vocab_size);
        }
      }
    } else {
      verify->argmax->resize(static_cast<size_t>(T));
      if (comm_ != nullptr) {
        MergeVerifyPairs(T, verify->argmax);  // collective
      } else {
        verify_argmax_dev_.CopyToHost(verify->argmax->data(), static_cast<size_t>(T));
      }
    }
    feature_rows_ = capture ? T : 0;
    started_ = true;
    return {};  // pos_ stays put until the round commits
  }

  // ---- final norm + lm_head on the LAST row ----
  // The final logits are cap * tanh(mult * x / cap); the greedy path argmaxes the pre-softcap widened
  // row (mult > 0 and tanh are strictly increasing, so the argmax is the softcapped row's).
  if (want_logits) {
    const float mult = static_cast<float>(cfg.output_multiplier);
    const float cap = static_cast<float>(cfg.final_logit_softcapping);
    const uint16_t* last = h + (T - 1) * hidden;
    uint16_t* xn = arena_.Alloc<uint16_t>(static_cast<size_t>(hidden), 16);
    uint16_t* logits_bf16 = arena_.Alloc<uint16_t>(static_cast<size_t>(vocab_local_), 16);
    ProfiledCall(prof, s_raw, "final_norm", [&] {
      r4dx_rmsnorm_plain_bf16(P(last), P(container_.FinalNorm().data()), P(xn), 1, hidden, eps, 0, s);
    });
    ProfiledCall(prof, s_raw, "gemm:lm_head", [&] { ApplyLinear(stream_, arena_, container_.LmHead(), xn, logits_bf16, 1); });
    if (greedy_out != nullptr) {
      // The monotone path: raw widened row, mask, argmax. No softcap launch.
      ProfiledCall(prof, s_raw, "lm_head.widen", [&] {
        r4dx_model_widen_bf16_to_f32(P(logits_bf16), P(logits_dev_.data()), vocab_local_, s);
      });
    } else {
      ProfiledCall(prof, s_raw, "lm_head.widen_softcap", [&] {
        if (cap > 0.0f) {
          r4dx_model_widen_mult_softcap_bf16_to_f32(P(logits_bf16), P(logits_dev_.data()), vocab_local_, mult, cap, s);
        } else {
          r4dx_model_widen_bf16_to_f32(P(logits_bf16), P(logits_dev_.data()), vocab_local_, s);
        }
      });
    }
    MaskPaddingLogits(logits_dev_.data(), 1, vocab_local_);
    if (greedy_out != nullptr && comm_ != nullptr) {
      r4dx_argmax_val_f32(P(logits_dev_.data()), P(argmax_pair_dev_.data()), P(argmax_pair_dev_.data() + 1), vocab_local_, s);
    } else if (greedy_out != nullptr) {
      r4dx_argmax_f32(P(logits_dev_.data()), P(argmax_dev_.data()), vocab_local_, s);
    } else if (summary_out != nullptr) {
      r4dx_topk_lse_f32_ws(P(logits_dev_.data()), P(summary_ids_dev_.data()), P(summary_vals_dev_.data()),
                           P(summary_lse_dev_.data()), 1, vocab_local_, summary_out->inv_temperature, s,
                           comm_ != nullptr ? P(topk_lse_ws_.data()) : 0);
    }
    arena_.Reset();
  }
  if (prof == nullptr) stream_.Synchronize();

  std::vector<float> logits;
  if (want_logits && prof == nullptr && comm_ != nullptr) {
    if (greedy_out != nullptr) {
      *greedy_out = MergeGreedyPair();
    } else if (summary_out != nullptr) {
      FetchRowSummary(summary_out->inv_temperature, summary_out->out);
      MergeSummary(summary_out->out);
    } else {
      GatherVocabRow(&logits);
    }
  } else if (want_logits && prof == nullptr) {
    if (greedy_out != nullptr) {
      argmax_dev_.CopyToHost(greedy_out, 1);
    } else if (summary_out != nullptr) {
      FetchRowSummary(summary_out->inv_temperature, summary_out->out);
    } else {
      logits.resize(static_cast<size_t>(cfg.vocab_size));
      logits_dev_.CopyToHost(logits.data(), logits.size());
    }
  }
  if (capture) feature_rows_ = T;
  // Feed the drafter every committed row (a prefill chunk, a plain decode step); not while injection is off.
  if (capture && dflash_.has_value() && dflash_injection_enabled_) InjectDflashRows(T, pos_);
  pos_ += T;
  started_ = true;
  return logits;
}

void GlimmerModel::FetchRowSummary(float inv_temperature, kernels::RowSummary* out) {
  int32_t ids[R4DX_TOPK_LSE_K];
  float vals[R4DX_TOPK_LSE_K];
  float lse = 0.0f;
  summary_ids_dev_.CopyToHost(ids, R4DX_TOPK_LSE_K);
  summary_vals_dev_.CopyToHost(vals, R4DX_TOPK_LSE_K);
  summary_lse_dev_.CopyToHost(&lse, 1);
  out->k = R4DX_TOPK_LSE_K;
  out->vocab = vocab_local_;
  out->inv_temperature = inv_temperature;
  out->lse = lse;
  for (int j = 0; j < R4DX_TOPK_LSE_K; ++j) {
    out->ids[j] = ids[j];
    out->vals[j] = vals[j];
  }
}

// ---- public forward -------------------------------------------------------------------------------------------------

void GlimmerModel::EncodeImages(const float* pixel_values, int64_t total_patches,
                                const std::vector<vision::GridThw>& grids,
                                core::DeviceBuffer<uint16_t>* out_bf16) {
  if (!HasVision()) {
    throw std::runtime_error("GlimmerModel::EncodeImages: no vision tower loaded");
  }
  const float eps = static_cast<float>(container_.Config().rms_norm_eps);
  // Reuse arena_ for typical images (<= 2048 patches ~ 90 MiB scratch); allocate a temporary arena for larger ones.
  if (total_patches <= 2048) {
    vision_->Encode(pixel_values, total_patches, grids, out_bf16, stream_, arena_, eps);
  } else {
    core::Arena tmp;
    const size_t need = static_cast<size_t>(total_patches) * 40960ull + 64ull * 1024 * 1024;
    tmp.Reserve(need);
    vision_->Encode(pixel_values, total_patches, grids, out_bf16, stream_, tmp, eps);
  }
}

std::vector<float> GlimmerModel::PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                                   const std::vector<ImageSpan>& images) {
  if (images.empty()) return Prefill(token_ids);
  if (token_ids.empty()) throw std::runtime_error("GlimmerModel::PrefillMultimodal: token_ids is empty");
  // Zero out <|patch|> rows before embedding lookup (matches modeling_muse_glimmer.py:995); real rows are spliced after norm.
  std::vector<int32_t> clean_ids = token_ids;
  for (const ImageSpan& sp : images) {
    if (sp.embeds == nullptr || sp.tokens <= 0 || sp.offset < 0 ||
        sp.offset + sp.tokens > static_cast<int64_t>(clean_ids.size())) {
      throw std::runtime_error("GlimmerModel::PrefillMultimodal: invalid image span");
    }
    for (int64_t k = 0; k < sp.tokens; ++k) {
      clean_ids[static_cast<size_t>(sp.offset + k)] = 0;
    }
  }
  std::vector<float> logits;
  for (size_t off = 0; off < clean_ids.size();) {
    const size_t n = std::min(static_cast<size_t>(max_chunk_), clean_ids.size() - off);
    const std::vector<int32_t> chunk(clean_ids.begin() + static_cast<ptrdiff_t>(off),
                                     clean_ids.begin() + static_cast<ptrdiff_t>(off + n));
    const bool last = off + n == clean_ids.size();
    std::vector<float> l = RunChunk(chunk, last, nullptr, nullptr, nullptr, /*is_prefill=*/true,
                                    nullptr, &images, static_cast<int64_t>(off));
    off += n;
    if (last) logits = std::move(l);
  }
  return logits;
}

std::vector<float> GlimmerModel::Prefill(const std::vector<int32_t>& token_ids) {
  if (token_ids.empty()) throw std::runtime_error("GlimmerModel::Prefill: token_ids is empty");
  std::vector<float> logits;
  for (size_t off = 0; off < token_ids.size();) {
    const size_t n = std::min(static_cast<size_t>(max_chunk_), token_ids.size() - off);
    const std::vector<int32_t> chunk(token_ids.begin() + static_cast<ptrdiff_t>(off),
                                     token_ids.begin() + static_cast<ptrdiff_t>(off + n));
    const bool last = off + n == token_ids.size();
    off += n;
    std::vector<float> l = RunChunk(chunk, last, nullptr, nullptr, nullptr, /*is_prefill=*/true);
    if (last) logits = std::move(l);
  }
  return logits;
}

std::vector<float> GlimmerModel::DecodeStep(int32_t token_id) { return RunChunk({token_id}, true, nullptr, nullptr, nullptr); }

int32_t GlimmerModel::DecodeStepGreedy(int32_t token_id) {
  int32_t next = -1;
  RunChunk({token_id}, true, &next, nullptr, nullptr);
  return next;
}

int32_t GlimmerModel::DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) {
  const float inv_t = SummaryInvTemperature(params);
  if (params.temperature <= 0.0f) return DecodeStepGreedy(token_id);
  const int64_t vocab = container_.Config().vocab_size;
  if (inv_t == 0.0f || vocab_local_ <= R4DX_TOPK_LSE_K) {
    const std::vector<float> logits = DecodeStep(token_id);
    return kernels::SampleCanonical(logits.data(), vocab, params, kernels::DrawUniform01(rng));
  }
  kernels::RowSummary summary;
  const SummaryRequest req{inv_t, &summary};
  RunChunk({token_id}, true, nullptr, &req, nullptr);
  const double u = kernels::DrawUniform01(rng);
  const kernels::SummarySampleResult r = kernels::SampleFromSummary(summary, params, u);
  if (r.resolved) return r.token;
  ++sampled_fallback_rows_;
  if (comm_ != nullptr) {
    GatherVocabRow(&sampled_row_scratch_);
  } else {
    sampled_row_scratch_.resize(static_cast<size_t>(vocab));
    logits_dev_.CopyToHost(sampled_row_scratch_.data(), static_cast<size_t>(vocab));
  }
  return kernels::SampleCanonical(sampled_row_scratch_.data(), vocab, params, u);
}

// ---- tensor parallel ------------------------------------------------------------------------------------------------

void GlimmerModel::RequireNotTp(const char* what) const {
  if (comm_ != nullptr) {
    throw core::TpUnsupportedError(std::string("GlimmerModel::") + what + ": not supported under tensor parallelism");
  }
}

int32_t GlimmerModel::MergeGreedyPair() {
  tp::ArgmaxPair mine{};
  static_assert(sizeof(tp::ArgmaxPair) == 2 * sizeof(int32_t), "{idx, value} pair is two 32-bit words");
  R4DX_HIP_CHECK(hipMemcpy(&mine, argmax_pair_dev_.data(), sizeof(mine), hipMemcpyDeviceToHost));
  mine.idx += static_cast<int32_t>(vocab_offset_);
  std::array<tp::ArgmaxPair, 2> all{};
  comm_->HostAllGather(&mine, sizeof(mine), all.data());
  return tp::MergeArgmax(all.data(), comm_->World());
}

void GlimmerModel::MergeSummary(kernels::RowSummary* out) {
  static_assert(std::is_trivially_copyable_v<kernels::RowSummary>, "row summaries cross the host exchange as raw bytes");
  const int world = comm_->World();
  for (int j = 0; j < out->k; ++j) out->ids[j] += static_cast<int32_t>(vocab_offset_);
  std::array<kernels::RowSummary, 2> all{};
  comm_->HostAllGather(out, sizeof(kernels::RowSummary), all.data());
  *out = tp::MergeRowSummaries(all.data(), world, container_.Config().vocab_size);
}

void GlimmerModel::GatherVocabRow(std::vector<float>* full) {
  gather_shard_host_.resize(static_cast<size_t>(vocab_local_));
  R4DX_HIP_CHECK(hipMemcpy(gather_shard_host_.data(), logits_dev_.data(), static_cast<size_t>(vocab_local_) * sizeof(float),
                           hipMemcpyDeviceToHost));
  full->resize(static_cast<size_t>(container_.Config().vocab_size));
  comm_->HostAllGather(gather_shard_host_.data(), static_cast<size_t>(vocab_local_) * sizeof(float), full->data());
}

int64_t GlimmerModel::WarmupPositions(const GlimmerModelOptions& o) {
  // TpWarmup: one full chunk, then (after a Reset) a 64-row chunk and three decode steps; with a drafter one greedy and one
  // sampled DFlash round (8-row verify windows each) after them.
  return std::max<int64_t>(o.prefill_chunk, 64 + 3 + (o.dflash_container.empty() ? 0 : 16));
}

// ---- DFlash2 ----

void GlimmerModel::InjectDflashRows(int64_t rows, int64_t start_pos) {
  const int64_t cols = static_cast<int64_t>(feature_layers_.size()) * container_.Config().hidden_size;
  for (int64_t row0 = 0; row0 < rows; row0 += 64) {
    const int64_t n = std::min<int64_t>(64, rows - row0);
    dflash_->InjectFeatures(stream_, arena_, features_dev_.data() + row0 * cols, n, start_pos + row0);
    // InjectFeatures stages the slice's rope positions in one pinned host array, uploaded asynchronously: the next slice
    // must not overwrite it first. Also keeps RunChunk's "device idle on return".
    stream_.Synchronize();
  }
  arena_.Reset();
}

void GlimmerModel::MergeVerifyPairs(int64_t rows, std::vector<int32_t>* out) {
  static_assert(sizeof(tp::ArgmaxPair) == 8, "8 B per greedy row (docs/tp.md 7.3)");
  constexpr int64_t kW = 16;
  if (rows < 1 || rows > kW) throw std::logic_error("GlimmerModel::MergeVerifyPairs: 1..16 rows");
  std::array<tp::ArgmaxPair, kW> mine{};
  R4DX_HIP_CHECK(hipMemcpy(mine.data(), verify_pair_dev_.data(), static_cast<size_t>(rows) * sizeof(tp::ArgmaxPair),
                           hipMemcpyDeviceToHost));
  for (int64_t t = 0; t < rows; ++t) mine[static_cast<size_t>(t)].idx += static_cast<int32_t>(vocab_offset_);
  const int world = comm_->World();
  std::array<tp::ArgmaxPair, 2 * kW> all{};  // [world <= 2][kW]: every rank contributes a fixed kW-pair block
  comm_->HostAllGather(mine.data(), mine.size() * sizeof(tp::ArgmaxPair), all.data());
  std::array<tp::ArgmaxPair, 2 * kW> packed{};
  for (int r = 0; r < world; ++r) {
    for (int64_t t = 0; t < rows; ++t) packed[static_cast<size_t>(r * rows + t)] = all[static_cast<size_t>(r * kW + t)];
  }
  out->resize(static_cast<size_t>(rows));
  tp::MergeArgmaxRows(packed.data(), world, static_cast<int>(rows), out->data());
}

void GlimmerModel::ReadVerifyLogitsRow(int64_t row, std::vector<float>* full) {
  const float* src = verify_logits_dev_.data() + row * vocab_local_;
  if (comm_ == nullptr) {
    full->resize(static_cast<size_t>(vocab_local_));
    R4DX_HIP_CHECK(hipMemcpy(full->data(), src, static_cast<size_t>(vocab_local_) * sizeof(float), hipMemcpyDeviceToHost));
    return;
  }
  gather_shard_host_.resize(static_cast<size_t>(vocab_local_));
  R4DX_HIP_CHECK(hipMemcpy(gather_shard_host_.data(), src, static_cast<size_t>(vocab_local_) * sizeof(float),
                           hipMemcpyDeviceToHost));
  full->resize(static_cast<size_t>(container_.Config().vocab_size));
  comm_->HostAllGather(gather_shard_host_.data(), static_cast<size_t>(vocab_local_) * sizeof(float), full->data());
}

std::vector<int32_t> GlimmerModel::DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                        int64_t* walk_len_out) {
  return DecodeStepDflashImpl(token_id, k, p_min, n_min, nullptr, nullptr, walk_len_out);
}

std::vector<int32_t> GlimmerModel::DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                         const kernels::SampleParams& params, std::mt19937_64& rng,
                                                         int64_t* walk_len_out) {
  // A greedy request keeps the greedy path exactly, consuming no draw.
  const bool greedy = params.temperature <= 0.0f;
  return DecodeStepDflashImpl(token_id, k, p_min, n_min, greedy ? nullptr : &params, greedy ? nullptr : &rng, walk_len_out);
}

std::vector<int32_t> GlimmerModel::DecodeStepDflashImpl(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                      const kernels::SampleParams* params, std::mt19937_64* rng,
                                                      int64_t* walk_len_out) {
  if (!dflash_.has_value()) throw std::runtime_error("GlimmerModel::DecodeStepDflash: no drafter (GlimmerModelOptions::dflash_container)");
  if (k < 0 || k > dflash_draft_k_) {
    throw std::runtime_error("GlimmerModel::DecodeStepDflash: k must be in [0, " + std::to_string(dflash_draft_k_) + "]");
  }
  if (!dflash_injection_enabled_) {
    throw std::runtime_error("GlimmerModel::DecodeStepDflash: drafter injection is disabled (SetDflashInjectionEnabled(false))");
  }
  if (dflash_->InjectedCount() != pos_) {
    throw std::runtime_error("GlimmerModel::DecodeStepDflash: drafter frontier (" + std::to_string(dflash_->InjectedCount()) +
                             ") != PositionCount() (" + std::to_string(pos_) + ")");
  }
  if (pos_ + 1 > max_ctx_) {
    throw std::runtime_error("GlimmerModel::DecodeStepDflash: position " + std::to_string(pos_ + 1) + " exceeds max_ctx " +
                             std::to_string(max_ctx_));
  }
  k = std::min<int64_t>(k, max_ctx_ - pos_ - 1);  // near the end of the context draft fewer (k = 0 verifies the anchor)
  const GlimmerConfig& cfg = container_.Config();
  const DflashEmbeddingProvider embed = MakeEmbeddingProviderFromTable(container_.EmbedTokensDevice().data(), cfg.hidden_size,
                                                                       cfg.vocab_size, dflash_embed_scale_);
  const DflashLmHeadProvider lm_head = MakeLmHeadProviderFromLinear(&container_.LmHead());
  const bool dt = DflashTimingEnabled();
  const auto dt_d0 = dt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const DflashDraftResult draft = dflash_->DraftRound(stream_, arena_, token_id, k, p_min, n_min, embed, lm_head);
  if (dt) {
    stream_.Synchronize();
    const auto dt_d1 = std::chrono::steady_clock::now();
    DflashTiming().draft_ms += std::chrono::duration<double, std::milli>(dt_d1 - dt_d0).count();
  }
  arena_.Reset();
  if (walk_len_out != nullptr) *walk_len_out = draft.walk_len;

  std::vector<int32_t> cands;
  cands.reserve(draft.tokens.size() + 1);
  cands.push_back(token_id);
  cands.insert(cands.end(), draft.tokens.begin(), draft.tokens.end());

  // Sampled: the row summaries at the request's temperature; a temperature with no usable reciprocal takes the full rows
  // (SampleCanonical), as DecodeStepSampled does. Greedy: per-row argmax.
  const float inv_t = params != nullptr ? SummaryInvTemperature(*params) : 0.0f;
  std::vector<int32_t> argmax;
  VerifyRequest vr;
  vr.inv_temperature = inv_t;
  vr.skip_softcap = (params == nullptr);
  vr.argmax = &argmax;
  vr.summaries = &round_summaries_;
  RunChunk(cands, /*want_logits=*/false, nullptr, nullptr, nullptr, /*is_prefill=*/false, &vr);

  const int64_t vocab = cfg.vocab_size;
  const int64_t m = static_cast<int64_t>(draft.tokens.size());
  std::vector<int32_t> result;
  result.reserve(static_cast<size_t>(m + 1));
  int64_t i = 0;
  for (;; ++i) {
    int32_t tok;
    if (params == nullptr) {
      tok = argmax[static_cast<size_t>(i)];
    } else {
      // ONE draw per emitted token, taken before either branch (docs/sampling.md section 2), so the round emits the same
      // tokens plain sampled decode would for the same rng stream.
      const double u = kernels::DrawUniform01(*rng);
      kernels::SummarySampleResult r{};
      if (inv_t > 0.0f) r = kernels::SampleFromSummary(round_summaries_[static_cast<size_t>(i)], *params, u);
      if (inv_t > 0.0f && r.resolved) {
        tok = r.token;
      } else {
        if (inv_t > 0.0f) ++sampled_fallback_rows_;
        ReadVerifyLogitsRow(i, &sampled_row_scratch_);  // collective under TP: every rank takes the same branch
        tok = kernels::SampleCanonical(sampled_row_scratch_.data(), vocab, *params, u);
      }
    }
    result.push_back(tok);
    if (i < m && tok == draft.tokens[static_cast<size_t>(i)]) continue;  // draft i confirmed
    break;
  }
  const int64_t committed = i + 1;  // the anchor + the accepted drafts

  // Inject the committed rows' features (rows 0..committed-1 of the window just captured) at the drafter's frontier, then
  // commit. Rejected rows are never injected; their KV rows are overwritten by the next feed.
  if (feature_rows_ < committed) throw std::runtime_error("GlimmerModel::DecodeStepDflash: internal error, capture short");
  const auto dt_i0 = dt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  InjectDflashRows(committed, dflash_->InjectedCount());
  if (dt) {
    stream_.Synchronize();
    const auto dt_i1 = std::chrono::steady_clock::now();
    DflashTiming().inject_ms += std::chrono::duration<double, std::milli>(dt_i1 - dt_i0).count();
    ++DflashTiming().rounds;
  }
  pos_ += committed;
  return result;
}

// ---- tensor parallel ------------------------------------------------------------------------------------------------

void GlimmerModel::TpWarmup() {
  if (comm_ == nullptr) throw std::logic_error("GlimmerModel::TpWarmup: only a tensor-parallel rank (tp_world > 1) warms up");
  const int64_t warm_positions = WarmupPositions(opts_);
  if (max_ctx_ < warm_positions) {
    throw std::invalid_argument("GlimmerModel::TpWarmup: max_ctx " + std::to_string(max_ctx_) + " < " +
                                std::to_string(warm_positions) + " warm-up positions");
  }
  const GlimmerConfig& cfg = container_.Config();
  const auto ids = [&](int64_t n) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) v[static_cast<size_t>(i)] = static_cast<int32_t>(i % cfg.vocab_size);
    return v;
  };
  (void)Prefill(ids(max_chunk_));  // the M = 256 GEMMs and the sliced all-reduces
  Reset();
  (void)Prefill(ids(64));
  (void)DecodeStepGreedy(0);
  kernels::SampleParams sp;  // temperature 1: the summary path and its merge
  std::mt19937_64 rng(0x7e57);
  (void)DecodeStepSampled(1, sp, rng);
  (void)DecodeStep(2);  // the full-row gather
  if (dflash_.has_value()) {
    // The drafter's first-use kernels, the per-round top-k host merge and both verify merges; n_min 0 so the walk always
    // drafts dflash_draft_k_ tokens.
    (void)DecodeStepDflashGreedy(3, dflash_draft_k_, /*p_min=*/0.0f, /*n_min=*/0);
    (void)DecodeStepDflashSampled(4, dflash_draft_k_, 0.0f, 0, sp, rng);
  }
  Reset();
}

// ---- profiling ------------------------------------------------------------------------------------------------------

namespace {
std::vector<ProfileEntry> ToEntries(std::vector<SpanEntry> raw) {
  std::vector<ProfileEntry> out;
  out.reserve(raw.size());
  for (auto& e : raw) out.push_back({std::move(e.name), e.ms, e.count});
  return out;
}
}  // namespace

StepProfile GlimmerModel::DecodeStepProfiled(int32_t token_id) {
  RequireNotTp("DecodeStepProfiled");
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  r4dx_kernel_launch_counter_reset();
  SpanAccumulator acc;
  RunChunk({token_id}, true, nullptr, nullptr, &acc);
  const auto enq = Clock::now();
  StepProfile sp;
  sp.entries = ToEntries(acc.Finish());
  const auto fin = Clock::now();
  for (const auto& e : sp.entries) sp.gpu_sum_ms += e.ms;
  sp.host_enqueue_ms = std::chrono::duration<double, std::milli>(enq - t0).count();
  sp.finish_wait_ms = std::chrono::duration<double, std::milli>(fin - enq).count();
  sp.wall_ms = std::chrono::duration<double, std::milli>(fin - t0).count();
  sp.r4dx_kernel_launches = r4dx_kernel_launch_counter_get();
  return sp;
}

StepProfile GlimmerModel::PrefillProfiled(const std::vector<int32_t>& token_ids) {
  RequireNotTp("PrefillProfiled");
  using Clock = std::chrono::steady_clock;
  if (token_ids.empty()) throw std::runtime_error("GlimmerModel::PrefillProfiled: token_ids is empty");
  const auto t0 = Clock::now();
  r4dx_kernel_launch_counter_reset();
  SpanAccumulator acc;
  std::vector<SpanEntry> merged;
  for (size_t off = 0; off < token_ids.size();) {
    const size_t n = std::min(static_cast<size_t>(max_chunk_), token_ids.size() - off);
    const std::vector<int32_t> chunk(token_ids.begin() + static_cast<ptrdiff_t>(off),
                                     token_ids.begin() + static_cast<ptrdiff_t>(off + n));
    off += n;
    RunChunk(chunk, /*want_logits=*/false, nullptr, nullptr, &acc, /*is_prefill=*/true);
    for (SpanEntry& e : acc.Finish()) {
      auto it = std::find_if(merged.begin(), merged.end(), [&](const SpanEntry& m) { return m.name == e.name; });
      if (it == merged.end()) merged.push_back(std::move(e));
      else {
        it->ms += e.ms;
        it->count += e.count;
      }
    }
  }
  StepProfile sp;
  sp.entries = ToEntries(std::move(merged));
  for (const auto& e : sp.entries) sp.gpu_sum_ms += e.ms;
  sp.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  sp.r4dx_kernel_launches = r4dx_kernel_launch_counter_get();
  return sp;
}

}  // namespace r4dx::model
