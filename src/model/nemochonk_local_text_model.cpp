#include "nemochonk_local_text_model.h"

#include <hip/hip_runtime.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "model.h"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/error.hpp"

namespace r4dx::model {

std::vector<VramReport> NemoChonkLocalTextModel::Vram() const {
  VramReport r;
  r.rank = 0;
  R4DX_HIP_CHECK(hipGetDevice(&r.device));
  size_t free_b = 0, total_b = 0;
  R4DX_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  r.used_gib = static_cast<double>(total_b - free_b) / kGiB;
  r.free_gib = static_cast<double>(free_b) / kGiB;
  r.total_gib = static_cast<double>(total_b) / kGiB;
  r.buffers_gib = static_cast<double>(core::DeviceBufferBytes(r.device)) / kGiB;
  return {r};
}

void NemoChonkLocalTextModel::EncodeImages(const float*, int64_t, const std::vector<vision::GridThw>&, ImageRows*,
                                           vision::VisionEncodeStats*) {
  throw std::runtime_error("NemoChonkLocalTextModel: nemochonk is text only");
}

std::vector<float> NemoChonkLocalTextModel::PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                                              const std::vector<ImageSpan>& images) {
  if (!images.empty()) {
    throw std::runtime_error("NemoChonkLocalTextModel::PrefillMultimodal: nemochonk is text only");
  }
  return m_.Prefill(token_ids);
}

std::vector<int32_t> NemoChonkLocalTextModel::DecodeStepMtpGreedy(int32_t, int64_t) {
  throw std::runtime_error("NemoChonkLocalTextModel: MTP is not supported for nemochonk");
}

std::vector<int32_t> NemoChonkLocalTextModel::DecodeStepMtpSampled(int32_t, int64_t, const kernels::SampleParams&,
                                                                   std::mt19937_64&) {
  throw std::runtime_error("NemoChonkLocalTextModel: MTP is not supported for nemochonk");
}

std::vector<int32_t> NemoChonkLocalTextModel::DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min,
                                                                    int64_t n_min, int64_t* walk_len_out) {
  return m_.DecodeStepDflashGreedy(token_id, k, p_min, n_min, walk_len_out);
}

std::vector<int32_t> NemoChonkLocalTextModel::DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min,
                                                                      int64_t n_min,
                                                                      const kernels::SampleParams& params,
                                                                      std::mt19937_64& rng,
                                                                      int64_t* walk_len_out) {
  return m_.DecodeStepDflashSampled(token_id, k, p_min, n_min, params, rng, walk_len_out);
}

StepProfile NemoChonkLocalTextModel::DecodeStepProfiled(int32_t token_id) {
  (void)m_.DecodeStep(token_id);
  return StepProfile{};
}

StepProfile NemoChonkLocalTextModel::PrefillProfiled(const std::vector<int32_t>& token_ids) {
  (void)m_.Prefill(token_ids);
  return StepProfile{};
}

std::unique_ptr<TextModel> LoadNemoChonkTextModel(const ModelOptions& opts, const TpOptions& tp) {
  NemoChonkModelOptions o;
  o.container_path = opts.container_path;
  o.prompt_checkpoint = opts.prompt_checkpoint;
  o.dflash_container = opts.dflash_container;
  o.dflash_draft_k = opts.dflash_draft_k;
  const ModelOptions defaults;
  if (opts.max_ctx != defaults.max_ctx) o.max_ctx = opts.max_ctx;
  if (opts.prefill_chunk >= 1 && opts.prefill_chunk <= 256) o.prefill_chunk = opts.prefill_chunk;
  if (tp.world == 2) {
    if (tp.devices.size() == 2) {
      o.split_devices = tp.devices;
    } else {
      o.split_devices = {0, 1};
    }
  }
  return std::make_unique<NemoChonkLocalTextModel>(NemoChonkModel::Load(o));
}

}  // namespace r4dx::model
