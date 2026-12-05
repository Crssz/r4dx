// r4dx::model::Qwen4MoeLocalTextModel -- the TextModel of a qwen4_moe container (docs/qwen4moe-plan.md 4.1, 4.11 item 4,
// task M1-16): one Qwen4MoeModel, which itself drives its one or two stages (devices) on the calling thread, every method a
// forward to the Qwen4MoeModel method of the same name. Images and video frames are supported when the container carries
// the tower (vision.*, r4dx-convert --vision on; docs/qwen4moe-vision.md). Audio is not. MTP and the DFlash2 drafter are
// wired up, exclusive of each other. TpWorld() is 1: the two cards are a layer split inside the model, not tensor parallelism.
// LoadQwen4MoeTextModel (declared in text_model.h) is the qwen4_moe branch of LoadTextModel.
#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "qwen4moe_model.h"
#include "text_model.h"

namespace r4dx::model {

struct ModelOptions;  // model.h

class Qwen4MoeLocalTextModel final : public TextModel {
 public:
  explicit Qwen4MoeLocalTextModel(std::unique_ptr<Qwen4MoeModel> m) : m_(std::move(m)) {}

  Qwen4MoeModel& model() { return *m_; }
  const Qwen4MoeModel& model() const { return *m_; }

  const ModelConfig& Config() const override { return m_->GenericConfig(); }
  const std::string& ModelId() const override { return m_->ModelId(); }
  int64_t ImageTokenId() const override { return m_->ImageTokenId(); }
  int64_t VisionMergeSize() const override { return m_->VisionMergeSize(); }  // 2 without a vision tower
  bool HasVision() const override { return m_->HasVision(); }
  int64_t VideoTokenId() const override { return m_->HasVision() ? m_->VideoTokenId() : -1; }
  bool MtpEnabled() const override { return m_->MtpEnabled(); }
  bool MtpUsingReducedVocabDraft() const override { return false; }
  bool DflashEnabled() const override { return m_->DflashEnabled(); }
  int64_t SampledFallbackRows() const override { return m_->SampledFallbackRows(); }
  int64_t PositionCount() const override { return m_->PositionCount(); }
  int64_t NumLoadedLayers() const override { return m_->NumLoadedLayers(); }
  int TpWorld() const override { return 1; }
  std::vector<VramReport> Vram() const override { return m_->Vram(); }

  void Reset() override { m_->Reset(); }
  void SetDflashInjectionEnabled(bool enabled) override;
  void SaveCheckpoint() override { m_->SaveCheckpoint(); }
  void RestoreCheckpoint() override { m_->RestoreCheckpoint(); }

  void EncodeImages(const float*, int64_t, const std::vector<vision::GridThw>&, ImageRows*,
                    vision::VisionEncodeStats* = nullptr) override;

  std::vector<float> Prefill(const std::vector<int32_t>& token_ids) override { return m_->Prefill(token_ids); }
  std::vector<float> PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                       const std::vector<ImageSpan>& images) override;
  std::vector<float> DecodeStep(int32_t token_id) override { return m_->DecodeStep(token_id); }
  int32_t DecodeStepGreedy(int32_t token_id) override { return m_->DecodeStepGreedy(token_id); }
  int32_t DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) override {
    return m_->DecodeStepSampled(token_id, params, rng);
  }
  std::vector<int32_t> DecodeStepMtpGreedy(int32_t token_id, int64_t k) override;
  std::vector<int32_t> DecodeStepMtpSampled(int32_t token_id, int64_t k, const kernels::SampleParams& params,
                                            std::mt19937_64& rng) override;
  std::vector<int32_t> DecodeStepDflashGreedy(int32_t, int64_t, float, int64_t, int64_t* = nullptr) override;
  std::vector<int32_t> DecodeStepDflashSampled(int32_t, int64_t, float, int64_t, const kernels::SampleParams&,
                                               std::mt19937_64&, int64_t* = nullptr) override;

  // ---- batched decode (docs/qwen4moe-batch.md): Qwen4MoeModel::BatchImport / DecodeBatch, plain decode only ----
  int BatchSlots() const override { return m_->BatchSlots(); }
  int64_t BatchSlotCtx() const override { return m_->BatchSlotCtx(); }
  void BatchImport(int slot) override { m_->BatchImport(slot); }
  void BatchRelease(int slot) override { m_->BatchRelease(slot); }
  std::vector<int32_t> DecodeBatch(const std::vector<BatchDecodeRow>& rows) override { return m_->DecodeBatch(rows); }

  StepProfile DecodeStepProfiled(int32_t token_id) override;
  StepProfile PrefillProfiled(const std::vector<int32_t>& token_ids) override;

 private:
  std::unique_ptr<Qwen4MoeModel> m_;
};

// ModelOptions + the R4DX_Q4_* environment (devices, split) -> the engine's options, with the requests this arch does not
// serve (vision on, a partial layer load, a tensor-parallel rank) refused by name. The layout is the
// container's own rule (Qwen4MoeContainer::Load): trellis for a trellis container, bf16 / w4a16 otherwise.
Qwen4MoeModelOptions MakeQwen4MoeModelOptions(const ModelOptions& opts);

}  // namespace r4dx::model
