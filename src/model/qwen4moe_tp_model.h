// r4dx::model::Qwen4MoeTpModel -- the tensor-parallel (`--tp 2`) TextModel of a qwen4_moe (Qwen4-35B-A3B) container
// (mirroring qwen35moe_tp_model.h / docs/qwen35moe-tp-design.md P3). Owns one rank thread per rank, each holding
// that rank's Qwen4MoeModel (ONE stage with all 40 layers, no hand-off), TpComm endpoint and device buffers; the facade
// never computes or calls HIP directly after load -- every call is broadcast as one command and compared across ranks.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "model_config.h"
#include "qwen4moe_hybrid_budget.h"
#include "qwen4moe_model.h"
#include "r4dx/core/stream.hpp"
#include "r4dx/core/tp_alloc_guard.hpp"
#include "r4dx/core/tp_comm.hpp"
#include "text_model.h"
#include "tp/tp_group.h"
#include "tp/tp_rank_worker.h"

namespace r4dx::model {

struct ModelOptions;  // model.h

class Qwen4MoeTpModel final : public TextModel, public TpDiagnostics {
 public:
  enum class State { kReady, kNeedsRecovery, kFatal };

  static std::unique_ptr<Qwen4MoeTpModel> Load(const ModelOptions& opts, const TpOptions& tp);
  ~Qwen4MoeTpModel() override;
  Qwen4MoeTpModel(const Qwen4MoeTpModel&) = delete;
  Qwen4MoeTpModel& operator=(const Qwen4MoeTpModel&) = delete;

  // ---- identity / capabilities: cached at load, legal in every state ------------------------------
  const ModelConfig& Config() const override { return global_config_; }
  const std::string& ModelId() const override { return model_id_; }
  int64_t ImageTokenId() const override { return image_token_id_; }
  int64_t VisionMergeSize() const override { return vision_merge_; }
  bool HasVision() const override { return has_vision_; }
  int64_t VideoTokenId() const override { return has_vision_ ? video_token_id_ : -1; }
  bool MtpEnabled() const override { return mtp_enabled_; }
  bool MtpUsingReducedVocabDraft() const override { return false; }
  bool DflashEnabled() const override { return dflash_enabled_; }
  int64_t SampledFallbackRows() const override { return cached_fallback_rows_; }
  int64_t PositionCount() const override { return cached_position_; }
  int64_t NumLoadedLayers() const override { return num_loaded_layers_; }
  int TpWorld() const override { return 2; }
  std::vector<VramReport> Vram() const override;

  // ---- sequence state -------------------------------------------------------------------------
  void Reset() override;
  void SetDflashInjectionEnabled(bool enabled) override;
  void SaveCheckpoint() override;
  void RestoreCheckpoint() override;

  void EncodeImages(const float*, int64_t, const std::vector<vision::GridThw>&, ImageRows*,
                    vision::VisionEncodeStats* = nullptr) override;

  // ---- forward: one collective command each; results compared across ranks ------------------------
  std::vector<float> Prefill(const std::vector<int32_t>& token_ids) override;
  std::vector<float> PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                       const std::vector<ImageSpan>& images) override;
  std::vector<float> DecodeStep(int32_t token_id) override;
  int32_t DecodeStepGreedy(int32_t token_id) override;
  int32_t DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) override;
  std::vector<int32_t> DecodeStepMtpGreedy(int32_t token_id, int64_t k) override;
  std::vector<int32_t> DecodeStepMtpSampled(int32_t token_id, int64_t k, const kernels::SampleParams& params,
                                            std::mt19937_64& rng) override;
  std::vector<int32_t> DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                              int64_t* walk_len_out = nullptr) override;
  std::vector<int32_t> DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                               const kernels::SampleParams& params, std::mt19937_64& rng,
                                               int64_t* walk_len_out = nullptr) override;

  // ---- batched decode (docs/qwen4moe-batch.md): each a collective command; the rows' rngs are copied per rank and compared after ----
  int BatchSlots() const override { return lopts_.batch_slots; }
  int64_t BatchSlotCtx() const override { return lopts_.batch_slots > 0 ? lopts_.batch_ctx : 0; }
  void BatchImport(int slot) override;
  void BatchRelease(int slot) override;
  std::vector<int32_t> DecodeBatch(const std::vector<BatchDecodeRow>& rows) override;

  // Profiling is not supported under tensor parallelism: core::TpUnsupportedError.
  StepProfile DecodeStepProfiled(int32_t token_id) override;
  StepProfile PrefillProfiled(const std::vector<int32_t>& token_ids) override;

  // TpDiagnostics (text_model.h).
  Health GroupHealth() const override { return static_cast<Health>(static_cast<int>(state_)); }
  const TpOptions& GroupOptions() const override { return tp_; }
  std::string GroupStatsLine() override { return StatsLine(); }

  // ---- tensor-parallel diagnostics (tests, tools, --stats) --------------------------------------
  State GetState() const { return state_; }
  const TpOptions& Options() const { return tp_; }
  int NumRankThreads() const { return static_cast<int>(ranks_.size()); }
  std::vector<std::array<uint64_t, 2>> CallCounts();
  std::vector<core::TpCommStats> CommStats();
  std::vector<tp::SubmitBounder::Stats> SubmitStats();
  std::string StatsLine();
  void ArmFaultInjection(int rank, int64_t at_allreduce, int kind);
  void RunCollectiveForTest(const std::function<void(Qwen4MoeModel&, int)>& fn);

 private:
  struct RankSlot {
    int index = 0;
    int rank = 0;
    int device = 0;
    std::unique_ptr<tp::RankWorker> worker;
    std::unique_ptr<tp::TpEndpoint> endpoint;  // emulate / real
    std::unique_ptr<core::TpComm> noop;        // noop
    std::optional<core::Stream> aux_stream;
    std::unique_ptr<Qwen4MoeModel> model;
    core::TpComm* facade_comm = nullptr;
    core::TpComm* Comm() const { return endpoint ? static_cast<core::TpComm*>(endpoint.get()) : noop.get(); }
  };
  enum class CmdKind { kCollective, kPlain };

  Qwen4MoeTpModel() = default;

  std::vector<int> AllSlots() const;
  void Run(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind,
           std::chrono::milliseconds stall);
  void Run(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind) {
    Run(slots, body, kind, stall_limit_);
  }
  void RunGuarded(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind,
                  std::chrono::milliseconds stall);
  void RunGuarded(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind) {
    RunGuarded(slots, body, kind, stall_limit_);
  }
  void RequireReady() const;
  void AbortAllFromFacade(uint32_t code, const char* why) noexcept;
  void Recover();
  [[noreturn]] void Diverged(const std::string& what);
  template <class T>
  void RequireAllEqual(const std::vector<T>& v, const char* what);
  void RequireRngsEqual(const std::vector<std::mt19937_64>& rngs, const char* what);
  std::vector<VramReport> VramImpl();

  template <class Fn>
  struct CmdState {
    using R = std::invoke_result_t<std::decay_t<Fn>&, Qwen4MoeModel&, int>;
    using Slot = std::optional<std::conditional_t<std::is_void_v<R>, char, R>>;
    CmdState(Fn&& f, size_t n) : fn(std::forward<Fn>(f)), out(n) {}
    std::decay_t<Fn> fn;
    std::vector<Slot> out;
    int64_t pos0 = 0, fallback0 = 0;
    auto Take() {
      std::vector<std::conditional_t<std::is_void_v<R>, char, R>> v;
      v.reserve(out.size());
      for (auto& o : out) v.push_back(std::move(*o));
      return v;
    }
  };

  template <class Fn>
  auto RunCollective(Fn&& fn)
      -> std::conditional_t<std::is_void_v<std::invoke_result_t<std::decay_t<Fn>&, Qwen4MoeModel&, int>>, void,
                            std::vector<std::invoke_result_t<std::decay_t<Fn>&, Qwen4MoeModel&, int>>> {
    using St = CmdState<Fn>;
    RequireReady();
    auto st = std::make_shared<St>(std::forward<Fn>(fn), ranks_.size());
    RunGuarded(AllSlots(),
               [st](RankSlot& s) {
                 core::TpCollectiveScope scope;
                 if constexpr (std::is_void_v<typename St::R>) {
                   st->fn(*s.model, s.index);
                 } else {
                   st->out[static_cast<size_t>(s.index)].emplace(st->fn(*s.model, s.index));
                 }
                 if (s.index == 0) {
                   st->pos0 = s.model->PositionCount();
                   st->fallback0 = s.model->SampledFallbackRows();
                 }
               },
               CmdKind::kCollective);
    cached_position_ = st->pos0;
    cached_fallback_rows_ = st->fallback0;
    if constexpr (std::is_void_v<typename St::R>) {
      return;
    } else {
      return st->Take();
    }
  }

  template <class Fn>
  auto RunAll(Fn&& fn)
      -> std::conditional_t<std::is_void_v<std::invoke_result_t<std::decay_t<Fn>&, Qwen4MoeModel&, int>>, void,
                            std::vector<std::invoke_result_t<std::decay_t<Fn>&, Qwen4MoeModel&, int>>> {
    using St = CmdState<Fn>;
    auto st = std::make_shared<St>(std::forward<Fn>(fn), ranks_.size());
    Run(AllSlots(),
        [st](RankSlot& s) {
          if constexpr (std::is_void_v<typename St::R>) {
            st->fn(*s.model, s.rank);
          } else {
            st->out[static_cast<size_t>(s.index)].emplace(st->fn(*s.model, s.rank));
          }
        },
        CmdKind::kPlain);
    if constexpr (std::is_void_v<typename St::R>) {
      return;
    } else {
      return st->Take();
    }
  }

  Qwen4MoeModelOptions lopts_;
  ModelConfig global_config_;
  TpOptions tp_;
  State state_ = State::kReady;
  tp::CompletionGroup done_;
  tp::WorkerTiming timing_;
  std::chrono::milliseconds stall_limit_{60000};
  std::unique_ptr<tp::TpGroup> group_;
  std::vector<std::unique_ptr<RankSlot>> ranks_;
  std::shared_ptr<Qwen4MoeHybridShared> hybrid_;  // docs/qwen4moe-hybrid.md (null = off)
  int64_t hybrid_min_rows_ = qwen4moe::kHybridDefaultMinRows;

  std::string model_id_;
  int64_t num_loaded_layers_ = 0;
  int64_t cached_position_ = 0;
  int64_t cached_fallback_rows_ = 0;
  bool mtp_enabled_ = false;
  bool has_vision_ = false;  // rank 0 loaded the tower
  int vision_slot_ = 0;
  int64_t image_token_id_ = -1;
  int64_t video_token_id_ = -1;
  int64_t vision_merge_ = 2;
  bool dflash_enabled_ = false;
  mutable std::vector<VramReport> cached_vram_;
};

}  // namespace r4dx::model
