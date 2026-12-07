// qwen4_moe runtime residual-writer edit (docs/qwen4moe-edit.md): rank-k output projections W' = W - s B B^T W
// (OpenUncensored's directional ablation) carried by the container (tools/qwen4moe/rad/embed_edit.py) and applied to block
// outputs instead of to the weights, so a container quantized from the unedited checkpoint runs the edited model.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace r4dx::model {

struct Qwen4MoeEditBlock {
  std::vector<float> basis;  // [hidden, k] fp32 row-major
  float strength = 0.0f;
};

struct Qwen4MoeEditLayer {
  int k = 0;
  bool has_mixer = false, has_moe = false;
  Qwen4MoeEditBlock mixer;  // the layer's attention / GDN output projection
  Qwen4MoeEditBlock moe;    // the routed + shared experts' down projections (one edit: the MoE output is their sum)
};

struct Qwen4MoeEdit {
  std::string source;
  int64_t hidden = 0;
  std::map<int64_t, Qwen4MoeEditLayer> layers;  // global layer index -> edit
};

// The container's embedded edit (`__metadata__.edit` + edit.layers.<i>.{mixer,moe}.{basis,strength}), or null when it
// carries none. `metadata` is the container's parsed __metadata__ (Qwen4MoeContainerInfo::metadata). Throws on a malformed
// edit (missing tensor, wrong shape or dtype, layer out of range).
std::shared_ptr<const Qwen4MoeEdit> LoadQwen4MoeEdit(const std::string& container_path, const nlohmann::json& metadata,
                                                     int64_t hidden, int64_t num_layers);

}  // namespace r4dx::model
