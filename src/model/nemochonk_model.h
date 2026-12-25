// r4dx::model::NemoChonkModel -- 1-GPU or 2-GPU layer-split engine for NemoChonk-Nano-95B-A7B-Preview.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "dflash_draft.h"
#include "model_types.h"
#include "nemochonk_container.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/pinned_buffer.hpp"
#include "r4dx/core/stream.hpp"
#include "r4dx/kernels/sampler.hpp"

namespace r4dx::model {

struct NemoChonkModelOptions {
  std::string container_path;
  int64_t max_ctx = 0;         // 0 -> cfg.ResolveMaxCtx(0)
  int prefill_chunk = 256;
  bool prompt_checkpoint = false;
  // Layer split across stages:
  //   split_devices empty & split_layer <= 0 -> single stage on current device.
  //   split_layer > 0 with 1 device -> emulated 2-stage split (tests pinned host transfer on 1 GPU).
  //   split_devices.size() == 2 -> real 2-GPU layer split (stage 0 on split_devices[0], stage 1 on [1]).
  std::vector<int> split_devices;
  int64_t split_layer = -1;
  // Optional DFlash2 speculative drafter (TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
  std::string dflash_container;
  int64_t dflash_draft_k = 0;
};

class NemoChonkModel {
 public:
  static NemoChonkModel Load(const NemoChonkModelOptions& opts);

  NemoChonkModel(NemoChonkModel&&) = default;
  NemoChonkModel& operator=(NemoChonkModel&&) = default;

  const NemoChonkConfig& Config() const { return stages_.front().container.Config(); }
  const NemoChonkContainer& FirstContainer() const { return stages_.front().container; }
  const ModelConfig& GenericConfig() const { return stages_.front().container.GenericConfig(); }
  const std::string& ModelId() const { return stages_.front().container.ModelId(); }
  int NumStages() const { return static_cast<int>(stages_.size()); }
  int64_t MaxCtx() const { return max_ctx_; }
  int64_t PositionCount() const { return pos_; }
  int64_t NumLoadedLayers() const { return num_layers_; }
  int64_t SampledFallbackRows() const { return 0; }
  bool DflashEnabled() const { return dflash_.has_value(); }

  void Reset();
  void SaveCheckpoint();
  void RestoreCheckpoint();
  void SetDflashInjectionEnabled(bool enabled) { dflash_injection_enabled_ = enabled; }

  std::vector<float> Prefill(const std::vector<int32_t>& token_ids);
  std::vector<float> DecodeStep(int32_t token_id);
  int32_t DecodeStepGreedy(int32_t token_id);
  int32_t DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng);
  std::vector<int32_t> DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                              int64_t* walk_len_out = nullptr);
  std::vector<int32_t> DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                               const kernels::SampleParams& params, std::mt19937_64& rng,
                                               int64_t* walk_len_out = nullptr);

  // Returns logits for every token position [T, vocab] (for tiny golden validation).
  std::vector<std::vector<float>> ForwardAllLogits(const std::vector<int32_t>& token_ids);

 private:
  struct HipEvent {
    int device = 0;
    hipEvent_t ev = nullptr;
    HipEvent() = default;
    explicit HipEvent(int dev);
    ~HipEvent();
    HipEvent(const HipEvent&) = delete;
    HipEvent& operator=(const HipEvent&) = delete;
    HipEvent(HipEvent&& o) noexcept : device(o.device), ev(o.ev) { o.ev = nullptr; }
    HipEvent& operator=(HipEvent&& o) noexcept;
    void Reset();
  };

  struct GraphExec {
    int device = 0;
    hipGraphExec_t exec = nullptr;
    GraphExec() = default;
    ~GraphExec();
    GraphExec(const GraphExec&) = delete;
    GraphExec& operator=(const GraphExec&) = delete;
    GraphExec(GraphExec&& o) noexcept : device(o.device), exec(o.exec) { o.exec = nullptr; }
    GraphExec& operator=(GraphExec&& o) noexcept;
    void Reset();
  };

  struct TapSlot {
    int64_t local_layer = -1;
    int64_t tap_idx = -1;
    core::DeviceBuffer<float> w_read;  // [S] fp32 (used when dflash_tap_mode_ == 0)
  };

  struct LayerState {
    bool is_recr = false;
    core::DeviceBuffer<float> conv_state;     // [(K-1) * ch]
    core::DeviceBuffer<float> ssm_state;      // [gh * d * v]
    core::DeviceBuffer<uint8_t> k_cache;      // [max_ctx * hd] fp8 e4m3fn
    core::DeviceBuffer<uint8_t> v_cache;      // [max_ctx * hd] fp8 e4m3fn
    core::DeviceBuffer<float> k_scale;        // [max_ctx] fp32
    core::DeviceBuffer<float> v_scale;        // [max_ctx] fp32
    core::DeviceBuffer<uint16_t> idx_k_cache; // [max_ctx * idim] bf16

    // Checkpoint slot (allocated on demand when SaveCheckpoint is called)
    core::DeviceBuffer<float> ckpt_conv;
    core::DeviceBuffer<float> ckpt_ssm;

    // DFlash verify-window rollback snapshots (allocated when dflash_ is enabled)
    core::DeviceBuffer<float> conv_hist;      // [kMaxVerifyWindow * (K-1) * ch]
    core::DeviceBuffer<float> ssm_hist;       // [kMaxVerifyWindow * gh * d * v]
  };

  struct Stage {
    int device = 0;
    NemoChonkContainer container;
    core::Stream stream;
    core::Stream aux_stream;
    core::Arena arena;
    core::Arena aux_arena;
    std::vector<LayerState> states;

    // Double-buffered for overlapped 2-GPU chunked prefill; slot 0 is used for decode/single-chunk.
    core::DeviceBuffer<uint16_t> streams_buf[2];  // [max_chunk * S * H]
    core::DeviceBuffer<int32_t> ids_dev[2];       // [max_chunk]
    core::PinnedBuffer<int32_t> ids_host[2];      // [max_chunk]
    core::PinnedBuffer<uint16_t> xfer_host[2];    // [max_chunk * S * H]
    HipEvent xfer_done_ev[2];
    HipEvent h2d_done_ev[2];

    HipEvent moe_fork_ev;
    HipEvent moe_join_ev;

    core::DeviceBuffer<uint16_t> logits_bf16;  // [max_chunk * vocab]
    core::DeviceBuffer<float> logits_f32;      // [max_chunk * vocab]
    core::DeviceBuffer<int32_t> argmax_dev;    // [1]
    core::PinnedBuffer<int32_t> argmax_host;   // [1]
    core::DeviceBuffer<int32_t> pos_dev;       // [1]
    core::PinnedBuffer<int32_t> pos_host;      // [1]

    // DFlash2 feature capture & verify scratch
    std::vector<TapSlot> dflash_taps;
    core::DeviceBuffer<uint16_t> feat_dev;         // [max_chunk * n_taps * H]
    core::PinnedBuffer<uint16_t> feat_host;        // [max_chunk * n_taps * H] (2-stage transfer)
    core::DeviceBuffer<uint16_t> dflash_embed_dev; // [16 * H] (2-stage embed gather on stage 0)
    core::PinnedBuffer<uint16_t> dflash_embed_host;// [16 * H]
    core::DeviceBuffer<int32_t> verify_argmax_dev; // [16]
    core::PinnedBuffer<int32_t> verify_argmax_host;// [16]
    core::DeviceBuffer<int32_t> tree_parent_dev;   // [16] (Tree-DFlash2)
    core::DeviceBuffer<uint32_t> tree_mask_dev;    // [16] (Tree-DFlash2)
    core::DeviceBuffer<uint16_t> tree_feat_compact;// [16 * n_taps * H]

    GraphExec decode_graph_dense;
    GraphExec decode_graph_sparse;
    bool decode_graph_dense_failed = false;
    bool decode_graph_sparse_failed = false;
  };

  NemoChonkModel() = default;
  void RunStage(Stage& st, int slot, int64_t T, int64_t start_pos, const int32_t* pos_dev,
                bool want_logits, bool all_rows, bool capture_argmax,
                bool allow_aux = true, bool record_gdp_hist = false, bool force_indexer = false,
                const int32_t* tree_parent_dev = nullptr, const uint32_t* tree_mask_dev = nullptr);
  void RunLinear(hipStream_t s, core::Arena& arena, const QuantLinear& w,
                 const uint16_t* x, uint16_t* out, int64_t T);
  std::vector<float> RunChunk(const std::vector<int32_t>& token_ids, bool want_logits);
  void InjectDflashRows(int64_t rows, int64_t start_pos, const uint16_t* feat_override = nullptr);
  std::vector<int32_t> VerifyWindow(const std::vector<int32_t>& candidates,
                                    const std::vector<int32_t>* tree_parent = nullptr,
                                    const std::vector<uint32_t>* tree_mask = nullptr);
  void CommitVerifiedWindow(int64_t committed);
  void CommitVerifiedTree(const std::vector<int32_t>& path);

  NemoChonkModelOptions opts_;
  std::vector<Stage> stages_;
  int64_t max_ctx_ = 0;
  int64_t max_chunk_ = 256;
  int64_t num_layers_ = 0;
  int64_t pos_ = 0;
  int64_t ckpt_pos_ = -1;

  std::optional<DflashDraft> dflash_;
  int64_t dflash_draft_k_ = 0;
  int64_t dflash_n_taps_ = 0;
  int dflash_tap_mode_ = 0;  // 0: weighted (head/next), 1: mean, 2: sum
  bool dflash_injection_enabled_ = true;
  bool p2p_enabled_ = false;
  int64_t verified_rows_ = 0;
};

}  // namespace r4dx::model
