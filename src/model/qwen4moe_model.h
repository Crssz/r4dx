// r4dx::model::Qwen4MoeModel -- the qwen4_moe (Qwen3.8-Flash-Next) forward pass over one or two devices
// (docs/qwen4moe-plan.md 3.3, 4.5, 4.11 item 4, tasks M1-16 .. M1-18).
//
// Two Qwen4MoeStage objects (qwen4moe_stage.h): stage 0 holds layers [0, k) -- the host embedding gather, the n-gram rows
// and the PLE layer are driven from here -- and stage 1 layers [k, L), the final mixer and the lm_head. k comes from the
// loader's ChooseSplit (bytes balanced per card) unless asked for. The two are driven in sequence on the calling thread:
// stage 0 runs a chunk, its residual [rows, 4 * hidden] bf16 goes through pinned host memory (D2H on stage 0's
// stream, synchronize, H2D on stage 1's), stage 1 runs it. When both stages sit on one device and no split was asked for
// there is a single stage with everything. The hand-off copies bytes, so a two-stage run equals the one-stage run bit for
// bit.
//
// A chunk is up to 256 rows (QSA's limit; ApplyLinear slices M internally): a prompt is prefilled in chunks of 256, a
// decode step is a chunk of one row. Per chunk: the n-gram ids of the tokens (host, NgramIds) -> asynchronous NVMe row
// reads into pinned memory (NgramReader) that overlap the layers below the PLE layer -> the embedding gather ->
// the stages. Logits come from the LAST row of the last chunk only (the mixer and the lm_head are row-independent).
//
// State: GDN recurrent + conv state and the PLE conv state per layer, the paged fp8 KV and QSA block-key buffers of the
// attention layers, the 2-token n-gram history, and the position. Reset() clears them; SaveCheckpoint /
// RestoreCheckpoint keep Qwen3.5's contract (ModelOptions::prompt_checkpoint, one slot, valid right after a Prefill):
// the checkpoint copies the GDN + PLE state and the n-gram history, and a restore rewinds the position and the QSA
// bookkeeping (KV and block keys beyond the position are overwritten before they are read).
//
// Not thread-safe; callers must serialize. Both stages are driven in sequence on the calling thread. After an exception
// out of Prefill / Decode*, call Reset().
#pragma once

#include <cstdint>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "batch_plan.h"  // batch::SlotTable (HIP-free slot bookkeeping)
#include "batch_row.h"   // BatchDecodeRow
#include "dflash_draft.h"
#include "model_types.h"  // ImageSpan
#include "qwen35moe_vision.h"  // the tower (same as Qwen3.5's; docs/qwen4moe-vision.md)
#include "model_config.h"
#include "qwen4moe_config.h"
#include "qwen4moe_container.h"
#include "text_model.h"  // VramReport
#include "qwen4moe_stage.h"
#include "quant_linear.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/pinned_buffer.hpp"
#include "r4dx/core/stream.hpp"
#include "r4dx/core/tp_comm.hpp"
#include "r4dx/kernels/sampler.hpp"
#include "r4dx/model/qwen4moe/ngram_ids.h"
#include "r4dx/model/qwen4moe/ngram_cache.h"
#include "r4dx/model/qwen4moe/ngram_sidecar.h"
#include "tp/tp_submit.h"
namespace r4dx::model {

// TP: both ranks need the same n-gram rows for the same tokens. Rank 0 (the leader) owns the only NgramReader and
// publishes each chunk's rows (pinned host pointer) once its reads landed; rank 1 (the follower) copies them into its own
// pinned buffer. Chunks are numbered by a serial that both ranks count identically. The leader reuses a row buffer only
// after the follower copied the chunk that last used it (WaitConsumed).
class Qwen4MoeNgramShare {
 public:
  // Serials stay monotonic across Qwen4MoeModel::Reset (the ranks cross Reset
  // asynchronously; zeroing published_/consumed_ could strand a follower in
  // WaitPublished for a pre-Reset serial). Only the failure flag is cleared.
  void Reset() {
    std::lock_guard<std::mutex> lk(mu_);
    failed_ = false;
    cv_.notify_all();
  }
  void Fail() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      failed_ = true;
    }
    cv_.notify_all();
  }
  void Publish(uint64_t serial, const uint16_t* rows) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ptr_[serial & 3] = rows;
      published_ = std::max(published_, serial);
    }
    cv_.notify_all();
  }
  const uint16_t* WaitPublished(uint64_t serial, core::TpComm* comm) {
    std::unique_lock<std::mutex> lk(mu_);
    WaitLocked(lk, [&] { return published_ >= serial; }, comm);
    return ptr_[serial & 3];
  }
  void Consumed(uint64_t serial) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      consumed_ = std::max(consumed_, serial);
    }
    cv_.notify_all();
  }
  void WaitConsumed(uint64_t serial, core::TpComm* comm) {
    if (serial == 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    WaitLocked(lk, [&] { return consumed_ >= serial; }, comm);
  }

 private:
  template <class Pred>
  void WaitLocked(std::unique_lock<std::mutex>& lk, Pred pred, core::TpComm* comm) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!pred()) {
      if (failed_) throw core::TpAbortedError("n-gram share: the other rank failed");
      if (comm != nullptr && comm->Aborted()) throw core::TpAbortedError("n-gram share: the TP group aborted");
      if (std::chrono::steady_clock::now() > deadline) throw core::TpTimeoutError("n-gram share: wait timed out");
      cv_.wait_for(lk, std::chrono::milliseconds(20));
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  uint64_t published_ = 0, consumed_ = 0;
  const uint16_t* ptr_[4] = {nullptr, nullptr, nullptr, nullptr};
  bool failed_ = false;
};

// docs/qwen4moe-hybrid.md: what the two rank threads of a hybrid prefill share (Qwen4MoeTpModel owns it). Rank 0 runs layers
// [0, split) with both shards on its GPU and hands each chunk's residual to rank 1 through a two-slot host ring; rank 1 runs
// [split, L) and hands the last row back for the (ordinary, collective) head; then each rank sends the other the state of the
// complement shards it computed. Every wait gives up on an abort of the TP group, a failed peer or a 10-minute deadline, and
// bumps this rank's heartbeat so the facade's progress watchdog sees a live rank.
class Qwen4MoeHybridShared {
 public:
  enum Counter { kFilled = 0, kConsumed, kLastRow, kWarmPosted, kWarmDone, kStatePosted, kStateDone, kCounters };
  std::atomic<uint64_t>* heartbeat[2] = {nullptr, nullptr};  // the facade's rank workers' (set at load)
  uint64_t leader_ngram_serial = 0;  // rank 0's n-gram serial after the chunks (written before kStatePosted, read after it)
  const uint16_t* tap_host[2] = {nullptr, nullptr};  // DFlash2 tap rings (written before kStatePosted, copied before kStateDone)

  void Reset() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& c : c_) c = 0;
    failed_ = false;
  }
  void Fail() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      failed_ = true;
    }
    cv_.notify_all();
  }
  void Set(Counter c, int64_t v) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      c_[c] = std::max(c_[c], v);
    }
    cv_.notify_all();
  }
  void Add(Counter c) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++c_[c];
    }
    cv_.notify_all();
  }
  void WaitAtLeast(Counter c, int64_t v, int rank, core::TpComm* comm) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    while (c_[c] < v) {
      if (failed_) throw core::TpAbortedError("hybrid prefill: the other rank failed");
      if (comm != nullptr && comm->Aborted()) throw core::TpAbortedError("hybrid prefill: the TP group aborted");
      if (std::chrono::steady_clock::now() > deadline) throw core::TpTimeoutError("hybrid prefill: wait timed out");
      Beat(rank);
      cv_.wait_for(lk, std::chrono::milliseconds(20));
    }
  }
  void Beat(int rank) {
    if (rank >= 0 && rank < 2 && heartbeat[rank] != nullptr) heartbeat[rank]->fetch_add(1, std::memory_order_relaxed);
  }
  // Pinned scratch, sized on first use by whichever rank gets there first.
  uint16_t* Slot(int b, size_t elems) { return Grow(slot_[b], elems); }
  uint16_t* Tail(size_t elems) { return Grow(tail_, elems); }
  std::vector<uint8_t>& Blob(int rank) { return blob_[rank]; }

 private:
  uint16_t* Grow(core::PinnedBuffer<uint16_t>& b, size_t elems) {
    std::lock_guard<std::mutex> lk(alloc_mu_);
    if (b.size() < elems) b = core::PinnedBuffer<uint16_t>(elems);
    return b.data();
  }
  std::mutex mu_, alloc_mu_;
  std::condition_variable cv_;
  int64_t c_[kCounters] = {};
  bool failed_ = false;
  core::PinnedBuffer<uint16_t> slot_[2], tail_;
  std::vector<uint8_t> blob_[2];
};

struct Qwen4MoeModelOptions {
  std::string container_path;
  // Body layout (GDN / QSA / expert linears): the container's own -- trellis for a trellis container, bf16 or w4a16 for
  // the tiny ones (Qwen4MoeContainer::Load refuses a mismatch). lm_head: empty = the container's.
  Layout layout = Layout::kBf16;
  std::optional<Layout> lm_head_layout;
  int64_t max_ctx = 262144;      // KV / QSA capacity in tokens (<= the checkpoint's max_position_embeddings)
  bool prompt_checkpoint = false;
  // HIP ordinals {stage 0, stage 1}. Empty = R4DX_Q4_DEVICES ("a,b"), else {0, 1} when two devices are visible, else {0, 0}.
  std::vector<int> devices;
  // The layer boundary k of a two-stage run. 0 = R4DX_Q4_SPLIT, else ChooseSplit when the devices differ, else no split
  // (one stage). A non-zero split with equal devices runs two stages on one device (tests).
  int64_t split = 0;
  int64_t weight_cap_bytes = kQwen4MoeDefaultWeightCapBytes;  // ChooseSplit's per-card cap
  // GDN layers prefill through the recurrent decode kernels, one token at a time, instead of libr4d's chunked scan: the slow
  // reference path (see Qwen4MoeGdnCall::prefill_recurrent). Also on when R4DX_Q4_GDN_PREFILL=recurrent.
  bool gdn_prefill_recurrent = false;

  // speculative decoding / MTP
  int64_t mtp_draft_k = 0;  // --mtp K (0 = off; requires a container converted with --mtp on)
  int64_t spec_window = 1;  // max verify window rows (raised to >= mtp_draft_k + 1 when mtp_draft_k > 0)

  // DFlash2 drafter (docs/dflash2.md, docs/qwen4moe-dflash.md): a dflash2_draft container ("" = none; exclusive of MTP) and the longest
  // draft it is asked for (1 .. block_size - 1). The drafter lives on the LAST stage's device next to the lm_head it shares; the
  // residual entering its `target_layers` is tapped by the stages (R4DX_Q4_DFLASH_TAP picks how the 4 hyper-connection streams
  // collapse to one vector, see Qwen4MoeTapMode), copied to pinned host memory and injected into the drafter after each committed
  // chunk. spec_window is raised to >= dflash_draft_k + 1.
  std::string dflash_container;
  int64_t dflash_draft_k = 0;
  std::vector<int64_t> dflash_target_layers;  // test hook: read these layer inputs instead of the drafter's own
  std::shared_ptr<const DflashHostCodebooks> dflash_codebooks;  // TP: the process's one host copy of the drafter's codebooks

  // ---- tensor parallelism (--tp 2; qwen4moe_tp_model.h drives one of these per rank) --------------------------------------
  int tp_world = 1;
  int tp_rank = 0;
  int tp_device = -1;
  core::TpComm* tp_comm = nullptr;
  std::shared_ptr<const core::PinnedBuffer<uint16_t>> shared_embed_host;
  int tp_submit_layers = 0;
  int tp_max_inflight_units = 0;
  // Both ranks of a TP group get the same share: rank 0 reads the n-gram rows, rank 1 copies them (null = own reader).
  std::shared_ptr<Qwen4MoeNgramShare> ngram_share;
  // Optional pre-inspected container info (avoids re-parsing the header across ranks).
  const Qwen4MoeContainerInfo* pre_inspected = nullptr;
  // Optional TP=2 shared expert batch reader.
  std::shared_ptr<TpExpertBatchShare> tp_expert_share;
  // ---- hybrid prefill (docs/qwen4moe-hybrid.md; --tp 2 only). hybrid_split > 0: rank 0 also loads rank 1's shards of layers
  // [0, hybrid_split), rank 1 rank 0's shards of [hybrid_split, L), and PrefillHybrid runs the prompt as a two-GPU pipeline
  // over them. Both ranks get the same `hybrid`.
  int64_t hybrid_split = 0;
  std::shared_ptr<Qwen4MoeHybridShared> hybrid;

  // ---- batched decode (docs/qwen4moe-batch.md) ----
  // 0 = off (nothing allocated, no code path differs). 1..16 sizes that many batch slots of `batch_ctx` tokens next to the single sequence on
  // every stage: refused with MTP / DFlash2 / a speculative window. batch_ctx: a multiple of 16 in [16, max_ctx].
  int batch_slots = 0;
  int64_t batch_ctx = 32768;

  // ---- vision (docs/qwen4moe-vision.md) ----
  // -1 auto (load the tower iff the container has vision.*), 0 off, 1 on (throws without one). Under TP only the rank with
  // vision_on_rank == tp_rank loads it (-1 = rank 0); the others take host rows.
  int vision = -1;
  int vision_device = -1;  // -1 = R4DX_Q4_VISION_DEVICE, else the last stage's device
  bool vision_load_tower = true;  // false: never load the tower (a TP follower rank); images still prefill from host rows
};

class Qwen4MoeModel {
 public:
  static constexpr int64_t kChunkRows = 256;
  // The prompt prefill's chunk (R4DX_Q4_PREFILL_CHUNK overrides): 1024 rows halve the MoE GEMM time vs 256 (32k, TP1).
  static constexpr int64_t kPrefillChunkRows = 1024;

  // Loads the container (one range per stage), builds the stages and the n-gram path, zeroes the state. Prints one
  // line per stage to stderr (layers, device, bytes).
  static std::unique_ptr<Qwen4MoeModel> Load(const Qwen4MoeModelOptions& options);

  ~Qwen4MoeModel();
  Qwen4MoeModel(const Qwen4MoeModel&) = delete;
  Qwen4MoeModel& operator=(const Qwen4MoeModel&) = delete;

  const Qwen4MoeConfig& Config() const { return cfg_; }  // the rank-local config under TP
  const Qwen4MoeConfig& GlobalConfig() const { return global_cfg_; }
  bool IsTp() const { return opt_.tp_world > 1; }
  static constexpr int64_t WarmupPositions() { return kChunkRows; }
  void TpWarmup();
  tp::SubmitBounder::Stats TpSubmitStats() const;
  const ModelConfig& GenericConfig() const { return generic_config_; }
  const std::string& ModelId() const { return model_id_; }
  int NumStages() const { return static_cast<int>(stages_.size()); }
  int64_t SplitLayer() const { return split_; }  // k; == num_hidden_layers for a single stage
  int StageDevice(int stage) const { return stages_.at(static_cast<size_t>(stage))->Device(); }
  int64_t StageFirstLayer(int stage) const { return stages_.at(static_cast<size_t>(stage))->FirstLayer(); }
  int64_t StageEndLayer(int stage) const { return stages_.at(static_cast<size_t>(stage))->EndLayer(); }
  int64_t NumLoadedLayers() const { return cfg_.num_hidden_layers; }
  int64_t StageWeightBytes(int stage) const { return containers_.at(static_cast<size_t>(stage))->DeviceBytes(); }
  int64_t PositionCount() const { return pos_; }
  int64_t MaxCtx() const { return opt_.max_ctx; }
  int64_t SampledFallbackRows() const { return sampled_fallback_rows_; }
  bool MtpEnabled() const { return mtp_draft_k_ > 0; }
  // ---- DFlash2 ----------------------------------------------------------------------------------------------------------
  bool DflashEnabled() const { return dflash_.has_value(); }
  int64_t DflashDraftK() const { return dflash_k_; }
  int64_t DflashBlockSize() const { return dflash_ ? dflash_->BlockSize() : 0; }
  int64_t DflashInjectedCount() const;
  Qwen4MoeTapMode DflashTapMode() const { return tap_mode_; }
  // false: the stages stop tapping and the drafter is not fed (plain decode / sampled requests); the drafter's frontier then lags
  // the position until the next Prefill (a gap) or Reset.
  void SetDflashInjectionEnabled(bool enabled);
  // One round: draft k tokens after `token_id`, verify [token_id, drafts...] as one window, accept the longest prefix the target's own
  // argmax confirms, inject the committed rows' taps into the drafter, commit. Returns the accepted drafts then the bonus token
  // (1..k+1 tokens): the greedy continuation, up to the verify window's batched-GEMM rounding.
  std::vector<int32_t> DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min, int64_t* walk_len_out = nullptr);
  // temperature > 0: sample-and-match over the verify rows (as DecodeStepMtpSampled); same emitted sequence as plain sampling.
  std::vector<int32_t> DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                               const kernels::SampleParams& params, std::mt19937_64& rng,
                                               int64_t* walk_len_out = nullptr);
  const std::vector<int32_t>& LastDrafts() const { return last_drafts_; }
  struct DflashStats {
    int64_t rounds = 0, tokens = 0, drafted = 0, accepted = 0;
    double total_ms = 0, draft_ms = 0, verify_ms = 0, inject_ms = 0, commit_ms = 0;
    // Per verify-window size T (rows = 1 + drafts): rounds and summed verify ms (R4DX_Q4_DFLASH_STATS=1 prints them).
    int64_t win_rounds[16] = {};
    double win_verify_ms[16] = {};
  };
  const DflashStats& GetDflashStats() const { return dflash_stats_; }
  std::string DflashStatsLine() const;
  int64_t MtpDraftK() const { return mtp_draft_k_; }
  int64_t SpecWindow() const { return spec_window_; }

  // ---- vision ------------------------------------------------------------------------------------------------------------
  bool HasVision() const { return vision_ != nullptr; }
  int64_t ImageTokenId() const { return image_token_id_; }
  int64_t VideoTokenId() const { return video_token_id_; }
  int64_t VisionMergeSize() const { return vision_ ? vision_->MergeSize() : 2; }
  // HOST bf16 rows [merged tokens, hidden]. A video is encoded frame by frame as grids (1, h, w) (HF: the tower attends per
  // temporal patch, so this is the same computation).
  void EncodeImages(const float* pixel_values, int64_t total_patches, const std::vector<vision::GridThw>& grids,
                    std::vector<uint16_t>* rows, vision::VisionEncodeStats* stats = nullptr);
  // Prefill with image rows spliced over the placeholder tokens and 3-axis M-RoPE positions (HF get_rope_index). Every span
  // is one image or one video frame (grid t == 1, the token under it the image or the video placeholder id); the spans need
  // host rows. Later tokens rope at index + delta on every axis until Reset.
  std::vector<float> PrefillMultimodal(const std::vector<int32_t>& token_ids, const std::vector<ImageSpan>& images);
  bool MropeActive() const { return mrope_active_; }
  int64_t MropeDelta() const { return mrope_delta_; }

  // ---- batched decode (docs/qwen4moe-batch.md) ---------------------------------------------------------------------------
  // The contract of TextModel::BatchImport / DecodeBatch for this architecture. BatchImport(slot) copies the state the last Prefill /
  // PrefillMultimodal built (every stage's GDN + PLE conv state, the QSA KV prefix and key state, the n-gram history, the position and the
  // M-RoPE delta) into slot `slot`; DecodeBatch feeds one token into each listed slot and returns each sequence's next token (greedy rows
  // draw nothing, a sampled row exactly one draw from its own rng). The single-sequence state is never touched by either.
  int BatchSlots() const { return batch_slots_.Slots(); }
  int64_t BatchSlotCtx() const { return batch_slots_.SlotCtx(); }
  bool BatchSlotActive(int slot) const { return batch_slots_.Active(slot); }
  int64_t BatchSlotPosition(int slot) const { return batch_slots_.Pos(slot); }
  void BatchImport(int slot);
  void BatchRelease(int slot);
  std::vector<int32_t> DecodeBatch(const std::vector<BatchDecodeRow>& rows);
  // Device bytes of the batch state on this model's stages (0 when off).
  int64_t BatchBytes() const;
  // Every row count 1..N greedy, then one sampled step, on slots imported from the state the caller left (>= 2 * N + 4 positions
  // of room): the first touch of the batch kernels / tunings happens here, not inside a request. Releases its slots; the single-sequence
  // state is Reset() by the caller (TpWarmup does).
  void BatchWarmup();
  // The TP=1 start-up warm-up: Reset, prefill a short prompt, BatchWarmup, Reset (a TP rank does the same inside TpWarmup).
  void BatchWarmupFromScratch();

  // ---- sequence state -----------------------------------------------------------------------------------------------
  void Reset();
  void SaveCheckpoint();
  void RestoreCheckpoint();

  // ---- forward --------------------------------------------------------------------------------------------------------
  // Feeds `token_ids` (>= 1) in chunks of 256 and returns the fp32 logits [vocab] of the last one (the lm_head's bf16
  // output widened). Continues the sequence at PositionCount().
  std::vector<float> Prefill(const std::vector<int32_t>& token_ids);
  // docs/qwen4moe-hybrid.md: the same prefill as a two-GPU layer pipeline over both ranks' shards (collective: both ranks call
  // it with the same tokens; needs hybrid_split > 0, no MTP / DFlash / images / batch slots). Leaves both ranks exactly where
  // Prefill would, and returns the same logits.
  bool HybridReady() const { return hybrid_ != nullptr; }
  std::vector<float> PrefillHybrid(const std::vector<int32_t>& token_ids);
  std::vector<float> DecodeStep(int32_t token_id);
  int32_t DecodeStepGreedy(int32_t token_id);
  int32_t DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng);
  std::vector<int32_t> DecodeStepMtpGreedy(int32_t token_id, int64_t k);
  std::vector<int32_t> DecodeStepMtpSampled(int32_t token_id, int64_t k, const kernels::SampleParams& params,
                                            std::mt19937_64& rng);
  // ---- diagnostics / tests --------------------------------------------------------------------------------------------
  // Installs `fn` on every stage (see Qwen4MoeCapture). With a capture installed every chunk of a Prefill also runs the
  // head so `mixer_out` / `logits` cover all rows. An empty function removes it.
  void SetCapture(Qwen4MoeCaptureFn fn);

  // Layer-isolated forward (tests, docs/qwen4moe-plan.md 4.11): Reset()s the sequence, then feeds `token_ids` in chunks of 256
  // through ONLY layer `layer` (global index): each chunk's residual input is the caller's `residual_in` rows
  // [T, hc * hidden] bf16 (HOST; e.g. the HF golden's `layer{L}.residual_in`), not the previous layer's output, so the layer
  // is judged on its own error. The layer's own state (GDN recurrent / conv state, PLE conv state, KV, QSA block keys) carries
  // from chunk to chunk exactly as in a prefill; the tokens only feed the n-gram rows of a PLE layer. No logits. Captures
  // (SetCapture) see that layer's points; call Reset() before the next normal Prefill.
  void RunLayerIsolated(const std::vector<int32_t>& token_ids, int64_t layer, const uint16_t* residual_in);

  struct Timings {
    double total_ms = 0;       // the whole call
    double embed_ms = 0;       // n-gram ids + submit + embedding gather (host work before the first stage)
    // RunLayers per stage, host wall. A prefill chunk synchronizes inside RunLayers (full time); a decode step only enqueues,
    // so there it is the host time to issue the stage's layers (+ the PLE rows wait) and the GPU time shows up in
    // handoff_ms (stage 0: the wait for its stream) and head_ms (the last stage).
    double stage_ms[2] = {0, 0};
    double ple_wait_ms = 0;    // time the PLE layer waited for the n-gram reader
    double handoff_ms = 0;     // host wall of the residual hand-off between the stages (includes the wait for stage 0's GPU)
    double head_ms = 0;        // final mixer + lm_head + readback (host wall, includes the wait for the last stage's GPU)
    double gpu_ms[2] = {0, 0}; // R4DX_Q4_PROFILE=1 only: stream time of each stage's RunLayers (kernels + launch gaps)
    double head_gpu_ms = 0;    // R4DX_Q4_PROFILE=1 only: stream time of the argmax head (greedy decode steps)
    double idle_gpu_ms = 0, pre_gpu_ms = 0;  // R4DX_Q4_PROFILE=1, one stage: Qwen4MoeStage::LastStepGapsMs
    int64_t gap_steps = 0;
    int64_t rows = 0;          // rows of the LAST chunk
    int64_t chunks = 0;
  };
  // Accumulated over the chunks of the last Prefill / Decode* call (`rows` is the last chunk's).
  const Timings& LastTimings() const { return last_; }

  // VRAM of each stage's device (hipMemGetInfo is device-wide) next to this process's own DeviceBuffer bytes.
  std::vector<VramReport> Vram() const;

 private:
  Qwen4MoeModel() = default;

  struct HeadOut {
    std::vector<float> logits;
    int32_t token = -1;
    kernels::RowSummary summary;
  };
  // One chunk end to end. `head` null: no logits wanted. `iso` (RunLayerIsolated): skip the embedding and the other layers.
  struct IsolatedLayer {
    int64_t layer;
    const uint16_t* residual_in;  // this chunk's rows [rows, hc * hidden]
  };
  void RunChunk(const int32_t* tokens, int64_t rows, bool is_prefill, const Qwen4MoeHeadRequest* head, HeadOut* out,
                const IsolatedLayer* iso = nullptr, bool verify = false);
  // Feeds the first `rows` tapped rows (positions start_pos ...) from the tap ring to the drafter. Rows below `min_pos` are skipped.
  void InjectCaptured(int64_t rows, int64_t start_pos, int64_t min_pos = 0, bool sync_after = true,
                      bool stage_synced = false);
  // Synchronizes `*dflash_stream_` if an async DFlash2 feature injection is still in flight (prevents races on tap_dev_/k_store_).
  void SyncDflashInject();
  std::vector<int32_t> DecodeStepMtpImpl(int32_t token_id, int64_t k, const kernels::SampleParams* params,
                                         std::mt19937_64* rng);
  std::vector<int32_t> DecodeStepDflashImpl(int32_t token_id, int64_t k, float p_min, int64_t n_min, int64_t* walk_len_out,
                                            const kernels::SampleParams* params, std::mt19937_64* rng);
  const uint16_t* WaitNgramRows();  // the PLE rows callback
  void DrainNgram() noexcept;
  // R4DX_Q4_PROFILE=1: every decode step's Timings is summed; the mean is printed to stderr by Reset() and the destructor.
  void ProfileDecodeStep();
  void ReportDecodeProfile() noexcept;
  // R4DX_Q4_PREFILL_PROFILE=1: every Prefill's Timings is summed; printed to stderr by Reset() and the destructor (the
  // stages print their own per-phase GPU breakdown next to it).
  void ReportPrefillProfile() noexcept;
  bool pf_profile_ = false;
  bool pf_trace_ = false;  // R4DX_Q4_PREFILL_TRACE=1: per-chunk pipelined prefill timing trace
  // Prefill chunk rows: R4DX_Q4_PREFILL_CHUNK (1..kStageMaxRows), default kPrefillChunkRows. Decode / verify are unaffected.
  int64_t chunk_rows_ = kPrefillChunkRows;
  int64_t hybrid_chunk_rows_ = kPrefillChunkRows;
  Timings pf_sum_;
  int64_t pf_rows_ = 0;

  Qwen4MoeModelOptions opt_;
  Qwen4MoeConfig cfg_;
  Qwen4MoeConfig global_cfg_;
  ModelConfig generic_config_;
  std::string model_id_;
  int64_t split_ = 0;

  // Declaration order is destruction order reversed: the stages (which borrow the containers' weights) go first.
  std::vector<std::unique_ptr<Qwen4MoeContainer>> containers_;
  std::unique_ptr<Qwen4MoeContainer> comp_container_;  // hybrid: the other rank's shards of this rank's pipeline range
  std::vector<std::unique_ptr<Qwen4MoeStage>> stages_;
  std::shared_ptr<Qwen4MoeHybridShared> hybrid_;
  bool ngram_solo_ = false;  // hybrid prefill on the n-gram leader: the follower takes no rows, so no publish / consume waits
  // n-gram path
  bool ple_enabled_ = false;
  bool gdn_recurrent_ = false;
  std::optional<qwen4moe::NgramSidecarHeader> ngram_header_;
  // v2 sidecar (docs/qwen4moe-iqr.md): fp8 e4m3 rows, read packed into the bf16 buffer and widened in place by this table
  bool ngram_fp8_ = false;
  std::array<uint16_t, 256> ngram_fp8_lut_{};
  std::unique_ptr<qwen4moe::NgramIds> ngram_ids_;
  std::unique_ptr<qwen4moe::NgramCachedReader> ngram_reader_;
  // Two buffer pairs: chunk k reads into ngram_cur_, the prefetch of chunk k + 1 into the other one.
  core::PinnedBuffer<int64_t> ngram_ids_host_[2];    // [chunk_rows_, 16]
  core::PinnedBuffer<uint16_t> ngram_rows_host_[2];  // [chunk_rows_, ple_embed_dim]
  int ngram_cur_ = 0;
  // TP share (null when single-rank). Leader (rank 0) owns the reader; the follower has none and copies the leader's rows.
  std::shared_ptr<Qwen4MoeNgramShare> ngram_share_;
  bool ngram_follower_ = false;
  core::TpComm* ngram_comm_ = nullptr;
  uint64_t ngram_serial_ = 0;         // PrepChunkHost calls that took the n-gram path, for the model's lifetime (same on both ranks)
  uint64_t ngram_buf_serial_[2] = {0, 0};  // leader: serial of the chunk whose rows were last submitted into each buffer
  std::optional<qwen4moe::NgramCachedReader::Handle> ngram_pending_;
  double ngram_wait_ms_ = 0;
  // Prefill's look-ahead: the next chunk's n-gram reads, submitted once the current chunk's rows have arrived (WaitNgramRows
  // runs ngram_next_), consumed by the RunChunk at `pos` with `rows` rows. `pre` is the id generator's state before the
  // prefetch generated, restored when the prefetch is dropped unused. R4DX_Q4_NGRAM_PREFETCH=0 turns it off.
  struct NgramPrefetch {
    qwen4moe::NgramCachedReader::Handle handle;
    int buf;
    int64_t pos;
    int64_t rows;
    qwen4moe::NgramIds::State pre;
    uint64_t serial = 0;  // the serial the chunk gets when it is consumed
  };
  int64_t ngram_chunk_rows_ = 0;
  std::optional<NgramPrefetch> ngram_prefetch_;
  std::function<void()> ngram_next_;
  bool ngram_prefetch_on_ = true;
  void PrefetchNgram(const int32_t* tokens, int64_t rows, int64_t pos);
  void DropNgramPrefetch() noexcept;

  // Two of each: the pipelined prefill (PrefillPipelined) fills [k & 1] for chunk k while stage 1 still reads chunk k - 1's.
  // Every other path uses [0].
  core::PinnedBuffer<uint16_t> embed_rows_host_[2];  // [chunk_rows_, hidden]
  core::PinnedBuffer<uint16_t> handoff_host_[2];     // [chunk_rows_, hc * hidden]
  // Two-stage prefill with stage 0 on chunk k + 1 while stage 1 runs chunk k (a worker thread drives stage 1).
  // R4DX_Q4_PREFILL_PIPELINE=0 turns it off.
  bool pipeline_on_ = true;
  std::vector<float> PrefillPipelined(const std::vector<int32_t>& token_ids);
  // The host half of a chunk's start: embedding rows into `embed_dst` (validates the ids), n-gram ids + reads.
  // `batch_slots` (DecodeBatch): row r is the next token of the sequence in that batch slot, so its n-gram ids come from the slot's own
  // history (batch_ngram_) and the single-sequence history is left as it was.
  void PrepChunkHost(const int32_t* tokens, int64_t rows, uint16_t* embed_dst, const int* batch_slots = nullptr);

  // ---- DFlash2 (the drafter and its staging are on the last stage's device) ----
  std::optional<DflashDraft> dflash_;
  std::unique_ptr<core::Stream> dflash_stream_;
  core::Arena dflash_arena_;
  core::DeviceBuffer<uint16_t> dflash_feat_dev_;   // [64, feat_cols_] injection staging
  core::PinnedBuffer<uint16_t> feat_stage_host_;   // [64, feat_cols_]
  core::PinnedBuffer<uint16_t> tap_host_;          // [n_taps][tap_ring_][hidden]: host tap ring (multi-stage / hybrid)
  core::DeviceBuffer<uint16_t> tap_dev_;           // [n_taps][tap_ring_][hidden]: on-device tap ring (single-stage)
  bool tap_on_device_ = false;
  core::PinnedBuffer<uint16_t> dflash_embed_host_; // [block_size, hidden] mapped pinned staging for DraftRound embed
  void* dflash_embed_host_dev_ = nullptr;
  hipEvent_t dflash_tap_ev_ = nullptr;
  bool dflash_inject_pending_ = false;
  int64_t feat_cols_ = 0, n_taps_ = 0, tap_ring_ = 0;
  int64_t dflash_k_ = 0;
  bool dflash_injection_ = true;
  Qwen4MoeTapMode tap_mode_ = Qwen4MoeTapMode::kMix;
  int64_t tap_min_pos_ = 0;  // RunChunk skips the taps of positions below this (a long prompt's rows older than the drafter's window)
  std::vector<int32_t> last_drafts_;
  // R4DX_Q4_LOOKUP_MAX > 0: prompt / context lookup drafts merged into DFlash rounds. lookup_hist_[p] = the token at
  // position p for p < lookup_hist_.size() (kept equal to pos_ by NoteTokens; a gap clears it until the next Reset).
  std::vector<int32_t> lookup_hist_;
  int64_t lookup_rounds_ = 0;  // rounds that verified lookup drafts
  void NoteTokens(const int32_t* tokens, int64_t n, int64_t at);
  DflashStats dflash_stats_;

  // ---- vision state ----
  std::unique_ptr<Qwen35MoeVision> vision_;
  int64_t image_token_id_ = -1, video_token_id_ = -1;
  bool vision_rows_ok_ = false;  // the container is a vision model: PrefillMultimodal takes host rows even without a tower here
  bool mrope_active_ = false;    // a conversation that has seen an image: every chunk carries explicit rope rows
  int64_t mrope_delta_ = 0;
  std::vector<int32_t> mrope_block_;  // axis-major [3][n]: the PrefillMultimodal block's rows
  int64_t mrope_block_base_ = 0;
  std::vector<ImageSpan> mrope_block_images_;
  bool ckpt_mrope_active_ = false;
  int64_t ckpt_mrope_delta_ = 0;
  std::vector<int32_t> rope_rows_scratch_[2];  // per chunk buffer b: axis-major [3][rows]
  // axis-major [3][rows] rope rows of sequence [start, start + rows) into out (Qwen35MoeModel::RopeRowsHost's rule)
  void RopeRowsHost(int64_t start, int64_t rows, std::vector<int32_t>* out3) const;
  void SpliceImageRows(int64_t start, int64_t rows, uint16_t* embed_dst) const;
  // The chunk's rope rows (null for a text-only conversation) for sequence [start, start + rows), into scratch b.
  const int32_t* ChunkRope(int64_t start, int64_t rows, int b);

  // batched decode: the slot table (positions, M-RoPE) and each slot's n-gram history (the last 2 tokens)
  batch::SlotTable batch_slots_;
  std::vector<qwen4moe::NgramIds::State> batch_ngram_;

  int64_t pos_ = 0;
  std::vector<int64_t> tap_layers_;  // global layer index of each DFlash2 tap slot (for hybrid tap exchange)
  int64_t mtp_draft_k_ = 0;
  int64_t spec_window_ = 1;
  bool at_prefill_end_ = false;
  bool prompt_checkpoint_ = false;
  int64_t ckpt_pos_ = -1;
  qwen4moe::NgramIds::State ckpt_ngram_;
  int64_t sampled_fallback_rows_ = 0;
  bool capture_active_ = false;
  Timings last_;
  bool profile_ = false;  // R4DX_Q4_PROFILE=1 at Load
  int64_t profile_steps_ = 0;
  Timings profile_sum_;
  int64_t mtp_rounds_ = 0;
  int64_t mtp_committed_ = 0;
  double mtp_draft_ms_ = 0;
  double mtp_verify_ms_ = 0;
  double mtp_verify_gpu_ms_[2] = {0, 0};
  double mtp_head_ms_ = 0;
  double mtp_commit_ms_ = 0;
  double mtp_total_ms_ = 0;
};

}  // namespace r4dx::model
