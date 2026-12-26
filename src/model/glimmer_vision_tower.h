// r4dx::model::GlimmerVisionTower -- Muse Glimmer 1.5 50-layer ViT-G/14 vision encoder + adapter + projection.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "quant_linear.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/stream.hpp"
#include "preprocess.h"

namespace r4dx::model {

struct GlimmerVisionConfig {
  int64_t hidden_size = 1536;
  int64_t intermediate_size = 8960;
  int64_t num_layers = 50;
  int64_t num_heads = 16;
  int64_t head_dim = 96;
  int64_t patch_size = 14;
  int64_t patch_temporal = 2;
  int64_t merge_size = 2;
  int64_t pos_emb_height = 32;
  int64_t pos_emb_width = 32;
  int64_t out_hidden_size = 6144;
  int64_t projector_hidden_size = 4096;
  int64_t text_hidden_size = 6656;
  float layer_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
};

class GlimmerVisionTower {
 public:
  GlimmerVisionTower() = default;

  // Loads vision_tower.*, vision_adapter.*, vision_projection.weight from the container if present.
  // Returns an unloaded tower (Loaded() == false) when the container has no vision tensors.
  static GlimmerVisionTower TryLoad(const std::string& container_path, int64_t text_hidden_size);

  bool Loaded() const { return loaded_; }
  const GlimmerVisionConfig& Config() const { return cfg_; }

  // Encodes `grids` into `out_bf16` ([sum((h/2)*(w/2)), text_hidden_size] bf16 on device).
  // `pixel_values` is host fp32 [total_patches, 1176]. Stream is synchronized on return.
  void Encode(const float* pixel_values, int64_t total_patches,
              const std::vector<vision::GridThw>& grids, core::DeviceBuffer<uint16_t>* out_bf16,
              core::Stream& stream, core::Arena& arena, float text_rms_eps) const;

 private:
  struct Layer {
    core::DeviceBuffer<uint16_t> ln1_w, ln1_b, ln2_w, ln2_b;
    QuantLinear q_proj, k_proj, v_proj, proj;
    core::DeviceBuffer<uint16_t> q_b, k_b, v_b, proj_b;
    QuantLinear fc1, fc2;
    core::DeviceBuffer<uint16_t> fc1_b, fc2_b;
  };

  bool loaded_ = false;
  GlimmerVisionConfig cfg_;
  QuantLinear patch_emb_;
  core::DeviceBuffer<uint16_t> pos_table_;
  core::DeviceBuffer<uint16_t> ln_pre_w_, ln_pre_b_, ln_post_w_, ln_post_b_;
  std::vector<Layer> layers_;
  QuantLinear adapter_fc1_, adapter_fc2_, vision_proj_;
  core::DeviceBuffer<uint16_t> zeros_text_hidden_;
};

}  // namespace r4dx::model
