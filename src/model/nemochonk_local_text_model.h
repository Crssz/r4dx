// r4dx::model::NemoChonkLocalTextModel -- TextModel wrapper for NemoChonkModel (1-GPU or 2-GPU layer split).
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "nemochonk_model.h"
#include "text_model.h"

namespace r4dx::model {

struct ModelOptions;
struct TpOptions;

class NemoChonkLocalTextModel final : public TextModel {
 public:
  explicit NemoChonkLocalTextModel(NemoChonkModel m) : m_(std::move(m)) {}

  const ModelConfig& Config() const override { return m_.GenericConfig(); }
  const std::string& ModelId() const override { return m_.ModelId(); }
  int64_t ImageTokenId() const override { return -1; }
  int64_t VisionMergeSize() const override { return 2; }
  bool HasVision() const override { return false; }
  bool MtpEnabled() const override { return false; }
  bool MtpUsingReducedVocabDraft() const override { return false; }
  bool DflashEnabled() const override { return m_.DflashEnabled(); }
  int64_t SampledFallbackRows() const override { return m_.SampledFallbackRows(); }
  int64_t PositionCount() const override { return m_.PositionCount(); }
  int64_t NumLoadedLayers() const override { return m_.NumLoadedLayers(); }
  int TpWorld() const override { return m_.NumStages(); }
  std::vector<VramReport> Vram() const override;

  void Reset() override { m_.Reset(); }
  void SetDflashInjectionEnabled(bool enabled) override { m_.SetDflashInjectionEnabled(enabled); }
  void SaveCheckpoint() override { m_.SaveCheckpoint(); }
  void RestoreCheckpoint() override { m_.RestoreCheckpoint(); }

  void EncodeImages(const float*, int64_t, const std::vector<vision::GridThw>&, ImageRows*,
                    vision::VisionEncodeStats* = nullptr) override;

  std::vector<float> Prefill(const std::vector<int32_t>& token_ids) override { return m_.Prefill(token_ids); }
  std::vector<float> PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                       const std::vector<ImageSpan>& images) override;
  std::vector<float> DecodeStep(int32_t token_id) override { return m_.DecodeStep(token_id); }
  int32_t DecodeStepGreedy(int32_t token_id) override { return m_.DecodeStepGreedy(token_id); }
  int32_t DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) override {
    return m_.DecodeStepSampled(token_id, params, rng);
  }
  std::vector<int32_t> DecodeStepMtpGreedy(int32_t, int64_t) override;
  std::vector<int32_t> DecodeStepMtpSampled(int32_t, int64_t, const kernels::SampleParams&, std::mt19937_64&) override;
  std::vector<int32_t> DecodeStepDflashGreedy(int32_t, int64_t, float, int64_t, int64_t* = nullptr) override;
  std::vector<int32_t> DecodeStepDflashSampled(int32_t, int64_t, float, int64_t, const kernels::SampleParams&,
                                               std::mt19937_64&, int64_t* = nullptr) override;

  StepProfile DecodeStepProfiled(int32_t token_id) override;
  StepProfile PrefillProfiled(const std::vector<int32_t>& token_ids) override;

 private:
  NemoChonkModel m_;
};

std::unique_ptr<TextModel> LoadNemoChonkTextModel(const ModelOptions& opts, const TpOptions& tp);

}  // namespace r4dx::model
