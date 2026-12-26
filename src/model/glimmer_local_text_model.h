// r4dx::model::GlimmerLocalTextModel -- the TP=1 TextModel of a glimmer container (docs/glimmer-plan.md 3.1, task G1-8): one
// GlimmerModel on the calling thread's current HIP device, every method a forward to the GlimmerModel method of the same name.
// No vision, audio or MTP: HasVision() / MtpEnabled() are false, an image span or an MTP decode throws naming the
// feature. DFlash2 forwards to GlimmerModel. LoadGlimmerTextModel (glimmer_local_text_model.cpp) is the Glimmer branch
// of LoadTextModel.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "glimmer_model.h"
#include "text_model.h"

namespace r4dx::model {

struct ModelOptions;  // model.h

class GlimmerLocalTextModel final : public TextModel {
 public:
  explicit GlimmerLocalTextModel(GlimmerModel m) : m_(std::move(m)) {}

  GlimmerModel& model() { return m_; }
  const GlimmerModel& model() const { return m_; }

  const ModelConfig& Config() const override { return m_.GetContainer().GenericConfig(); }
  const std::string& ModelId() const override { return m_.GetContainer().ModelId(); }
  int64_t ImageTokenId() const override { return 200092; }      // <|patch|>
  int64_t ImageBoiTokenId() const override { return 200080; }   // <|image_start|>
  int64_t ImageEoiTokenId() const override { return 200081; }   // <|image_end|>
  int64_t VisionMergeSize() const override { return 2; }
  bool HasVision() const override { return m_.HasVision(); }
  bool MtpEnabled() const override { return false; }
  bool MtpUsingReducedVocabDraft() const override { return false; }
  bool DflashEnabled() const override { return m_.DflashEnabled(); }
  int64_t SampledFallbackRows() const override { return m_.SampledFallbackRows(); }
  int64_t PositionCount() const override { return m_.PositionCount(); }
  int64_t NumLoadedLayers() const override { return m_.GetContainer().NumLoadedLayers(); }
  int TpWorld() const override { return 1; }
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

  StepProfile DecodeStepProfiled(int32_t token_id) override { return m_.DecodeStepProfiled(token_id); }
  StepProfile PrefillProfiled(const std::vector<int32_t>& token_ids) override { return m_.PrefillProfiled(token_ids); }

 private:
  GlimmerModel m_;
};

// ModelOptions -> the engine's options (shared by the TP=1 wrapper and GlimmerTpModel, which then fills the per-rank tp_*
// fields). Refuses what Glimmer does not have: MTP, --vision on. Context: ModelOptions::max_ctx is honoured when it
// differs from its Qwen default (262144); the default itself means GlimmerConfig's default (min(32768,
// max_position_embeddings)). The prefill chunk: ModelOptions::prefill_chunk when in [1, 256], else 256.
GlimmerModelOptions MakeGlimmerModelOptions(const ModelOptions& opts);

}  // namespace r4dx::model
