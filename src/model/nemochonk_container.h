// r4dx::model::NemoChonkContainer -- loads a full or layer-slice nemochonk .r4dx container into device memory.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nemochonk_config.h"
#include "nemochonk_container_info.h"
#include "quant_linear.h"
#include "r4dx/core/device_buffer.hpp"

namespace r4dx::model {

struct NemoChonkExpertsWeights {
  bool is_w4a16 = false;
  bool is_iq3xxs = false;
  int w4a16_group = 64;
  int64_t num_experts = 0;
  int64_t latent_size = 0;
  int64_t ffn_size = 0;
  // bf16: [E, N, K] uint16
  core::DeviceBuffer<uint16_t> up_bf16;
  core::DeviceBuffer<uint16_t> down_bf16;
  // w4a16: contiguous packed slices per expert
  core::DeviceBuffer<uint32_t> up_wq, up_wsz;
  core::DeviceBuffer<uint32_t> down_wq, down_wsz;
  uint64_t up_wq_dwords_per_exp = 0, up_wsz_dwords_per_exp = 0;
  uint64_t down_wq_dwords_per_exp = 0, down_wsz_dwords_per_exp = 0;
  // native GGUF raw blocks: fmt 1=IQ3_XXS(98/256), 2=IQ2_XS(74/256), 3=IQ2_XXS(66/256), 4=MXFP4(17/32)
  int up_native_fmt = 0;
  int down_native_fmt = 0;
  core::DeviceBuffer<uint8_t> up_iq3xxs;
  core::DeviceBuffer<uint8_t> down_iq3xxs;
};

struct NemoChonkLayerWeights {
  bool is_recr = false;
  bool has_dense_ffn = false;
  bool has_moe = false;

  core::DeviceBuffer<uint16_t> attn_norm;
  core::DeviceBuffer<float> hc_attn_read, hc_attn_write, hc_attn_mix;

  // GDP (is_recr == true)
  QuantLinear gdp_q, gdp_k, gdp_v, gdp_o, gdp_gate, gdp_alpha, gdp_beta;
  core::DeviceBuffer<uint16_t> gdp_conv1d;
  core::DeviceBuffer<float> gdp_a, gdp_dt_bias, gdp_norm;

  // MQA + DSA (is_recr == false)
  QuantLinear attn_q, attn_k, attn_v, attn_o;
  core::DeviceBuffer<float> idx_q_norm, idx_q_norm_bias, idx_k_norm, idx_k_norm_bias;
  QuantLinear idx_q_proj, idx_k_proj;
  core::DeviceBuffer<uint16_t> idx_w_proj;

  // FFN hyper-connection (when has_dense_ffn || has_moe)
  core::DeviceBuffer<uint16_t> ffn_norm;
  core::DeviceBuffer<float> hc_ffn_read, hc_ffn_write, hc_ffn_mix;

  // Dense FFN
  QuantLinear mlp_up, mlp_down;

  // Shortcut latent MoE
  core::DeviceBuffer<float> hc_moe_read;
  core::DeviceBuffer<uint16_t> moe_pre_exp_norm, moe_routed_norm;
  core::DeviceBuffer<float> moe_router, moe_expert_bias;
  QuantLinear moe_latent_down, moe_latent_up, moe_shared_up, moe_shared_down;
  NemoChonkExpertsWeights moe_experts;
};

struct NemoChonkLoadOptions {
  int64_t layer_begin = 0;
  int64_t layer_end = -1;  // -1 = all layers
  bool load_embed = true;
  bool load_head = true;
};

class NemoChonkContainer {
 public:
  NemoChonkContainer() = default;
  static NemoChonkContainerInfo Inspect(const std::string& path, int64_t layer_limit = -1) {
    return InspectNemoChonkContainer(path, layer_limit);
  }
  static NemoChonkContainer Load(const std::string& path,
                                 const NemoChonkLoadOptions& o = NemoChonkLoadOptions());

  NemoChonkContainer(NemoChonkContainer&&) = default;
  NemoChonkContainer& operator=(NemoChonkContainer&&) = default;

  const NemoChonkContainerInfo& Info() const { return info_; }
  const NemoChonkConfig& Config() const { return info_.config; }
  const ModelConfig& GenericConfig() const { return info_.model_config; }
  const std::string& ModelId() const { return info_.model_id; }

  int64_t LayerBegin() const { return layer_begin_; }
  int64_t LayerEnd() const { return layer_end_; }
  int64_t NumLoadedLayers() const { return static_cast<int64_t>(layers_.size()); }
  const NemoChonkLayerWeights& LayerByLocalIdx(int64_t local) const {
    return layers_.at(static_cast<size_t>(local));
  }
  const NemoChonkLayerWeights& Layer(int64_t global_idx) const {
    return layers_.at(static_cast<size_t>(global_idx - layer_begin_));
  }

  bool HasEmbed() const { return !embed_tokens_.empty(); }
  bool HasHead() const { return !final_norm_.empty(); }
  const core::DeviceBuffer<uint16_t>& EmbedTokensDevice() const { return embed_tokens_; }
  const core::DeviceBuffer<uint16_t>& FinalNorm() const { return final_norm_; }
  const core::DeviceBuffer<float>& HcHeadRead() const { return hc_head_read_; }
  const QuantLinear& LmHead() const { return lm_head_; }

 private:
  NemoChonkContainerInfo info_;
  int64_t layer_begin_ = 0;
  int64_t layer_end_ = 0;
  core::DeviceBuffer<uint16_t> embed_tokens_, final_norm_;
  core::DeviceBuffer<float> hc_head_read_;
  QuantLinear lm_head_;
  std::vector<NemoChonkLayerWeights> layers_;
};

}  // namespace r4dx::model
