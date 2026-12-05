#include "qwen4moe_local_text_model.h"
#include "qwen4moe_tp_model.h"

#include <stdexcept>
#include <string>

#include "model.h"  // ModelOptions

namespace r4dx::model {

namespace {

[[noreturn]] void Unsupported(const std::string& feature, const std::string& why) {
  throw std::runtime_error("Qwen4MoeLocalTextModel: " + feature + " is not available for qwen4_moe (" + why + ")");
}

}  // namespace

void Qwen4MoeLocalTextModel::SetDflashInjectionEnabled(bool enabled) {
  // The server calls this with `true` only when a drafter container is configured (DflashEnabled()).
  m_->SetDflashInjectionEnabled(enabled);
}

void Qwen4MoeLocalTextModel::EncodeImages(const float* pixel_values, int64_t total_patches,
                                          const std::vector<vision::GridThw>& grids, ImageRows* out,
                                          vision::VisionEncodeStats* stats) {
  // host rows: the qwen4_moe embedding path is a host gather (Qwen4MoeModel::SpliceImageRows)
  m_->EncodeImages(pixel_values, total_patches, grids, &out->host, stats);
  out->SetFilled(/*on_host=*/true, static_cast<int64_t>(out->host.size()) / m_->Config().hidden_size);
}

std::vector<float> Qwen4MoeLocalTextModel::PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                                             const std::vector<ImageSpan>& images) {
  return m_->PrefillMultimodal(token_ids, images);  // no images: a plain Prefill (through the conversation's mrope delta)
}

std::vector<int32_t> Qwen4MoeLocalTextModel::DecodeStepMtpGreedy(int32_t token_id, int64_t k) {
  return m_->DecodeStepMtpGreedy(token_id, k);
}

std::vector<int32_t> Qwen4MoeLocalTextModel::DecodeStepMtpSampled(int32_t token_id, int64_t k,
                                                                  const kernels::SampleParams& params,
                                                                  std::mt19937_64& rng) {
  return m_->DecodeStepMtpSampled(token_id, k, params, rng);
}

std::vector<int32_t> Qwen4MoeLocalTextModel::DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                                     int64_t* walk_len_out) {
  return m_->DecodeStepDflashGreedy(token_id, k, p_min, n_min, walk_len_out);
}

std::vector<int32_t> Qwen4MoeLocalTextModel::DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                                     const kernels::SampleParams& params,
                                                                     std::mt19937_64& rng, int64_t* walk_len_out) {
  return m_->DecodeStepDflashSampled(token_id, k, p_min, n_min, params, rng, walk_len_out);
}

StepProfile Qwen4MoeLocalTextModel::DecodeStepProfiled(int32_t) {
  Unsupported("the per-block step profile", "Qwen4MoeModel::LastTimings() reports per-stage wall times instead");
}

StepProfile Qwen4MoeLocalTextModel::PrefillProfiled(const std::vector<int32_t>&) {
  Unsupported("the per-block prefill profile", "Qwen4MoeModel::LastTimings() reports per-stage wall times instead");
}

Qwen4MoeModelOptions MakeQwen4MoeModelOptions(const ModelOptions& opts) {
  if (opts.mtp_draft_k < 0 || opts.mtp_draft_k > 15) {
    throw std::invalid_argument("LoadTextModel: --mtp must be in [0, 15] for qwen4_moe, got " +
                                std::to_string(opts.mtp_draft_k));
  }
  if (opts.dflash_container.empty() != (opts.dflash_draft_k <= 0)) {
    throw std::invalid_argument("LoadTextModel: --dflash <container> and --dflash-k N go together for qwen4_moe");
  }
  if (!opts.dflash_container.empty() && opts.mtp_draft_k > 0) {
    throw std::invalid_argument("LoadTextModel: --dflash and --mtp are exclusive for qwen4_moe");
  }
  if (opts.batch_slots > 0 && (opts.mtp_draft_k > 0 || !opts.dflash_container.empty())) {
    throw std::invalid_argument("LoadTextModel: --batch N runs plain decode for qwen4_moe and cannot be combined with --mtp or --dflash "
                                "(drop the speculation flags, or run without --batch)");
  }
  if (opts.layer_limit >= 0) {
    throw std::invalid_argument("LoadTextModel: layer_limit is not supported for qwen4_moe (the container is loaded whole)");
  }
  if (opts.tp.world != 1) {
    throw std::invalid_argument("LoadTextModel: a tensor-parallel rank is not supported for qwen4_moe");
  }
  if (opts.stage_only.role != stage::Role::kOff) {
    throw std::invalid_argument("LoadTextModel: stage-only loads (hybrid mode) are not supported for qwen4_moe");
  }
  Qwen4MoeModelOptions o;
  o.container_path = opts.container_path;
  o.layout = opts.layout;
  o.max_ctx = opts.max_ctx;
  o.prompt_checkpoint = opts.prompt_checkpoint;
  o.mtp_draft_k = opts.mtp_draft_k;
  o.spec_window = opts.mtp_draft_k > 0 ? opts.mtp_draft_k + 1 : 1;
  o.dflash_container = opts.dflash_container;
  o.dflash_draft_k = opts.dflash_draft_k;
  o.batch_slots = opts.batch_slots;
  o.batch_ctx = opts.batch_ctx;
  // --vision auto|on|off (docs/qwen4moe-vision.md)
  o.vision = opts.vision == ModelOptions::VisionMode::kOn ? 1 : opts.vision == ModelOptions::VisionMode::kOff ? 0 : -1;
  // devices / split: Qwen4MoeModel::Load reads R4DX_Q4_DEVICES / R4DX_Q4_SPLIT (ModelOptions has no field for them)
  return o;
}

std::unique_ptr<TextModel> LoadQwen4MoeTextModel(const ModelOptions& opts, const TpOptions& tp) {
  if (tp.world == 2) return Qwen4MoeTpModel::Load(opts, tp);
  if (tp.world != 1) {
    throw std::invalid_argument("LoadTextModel: --tp " + std::to_string(tp.world) +
                                " is not supported for qwen4_moe (only --tp 1 and --tp 2 are supported)");
  }
  const TpOptions d;
  if (tp.mode != d.mode || !tp.devices.empty() || tp.noop_rank != d.noop_rank || tp.ar_timeout_ms != d.ar_timeout_ms ||
      tp.ar_nb_small != d.ar_nb_small || tp.ar_nb_large != d.ar_nb_large || tp.submit_layers != d.submit_layers ||
      tp.max_inflight_units != d.max_inflight_units || tp.fault_rank != d.fault_rank ||
      tp.fault_at_allreduce != d.fault_at_allreduce || tp.fault_kind != d.fault_kind) {
    throw std::invalid_argument("LoadTextModel: the TpOptions besides `world` are tensor-parallel options (not supported "
                                "for qwen4_moe; the layer split is R4DX_Q4_DEVICES / R4DX_Q4_SPLIT)");
  }
  std::unique_ptr<Qwen4MoeModel> m = Qwen4MoeModel::Load(MakeQwen4MoeModelOptions(opts));
  m->BatchWarmupFromScratch();  // no-op without --batch: the first touch of the batch kernels happens here, not inside a request
  return std::make_unique<Qwen4MoeLocalTextModel>(std::move(m));
}

}  // namespace r4dx::model
