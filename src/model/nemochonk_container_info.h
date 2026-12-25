// r4dx::model::NemoChonkContainerInfo -- CPU-only header/directory inspection for nemochonk .r4dx containers.
#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model_config.h"
#include "nemochonk_config.h"
#include "nlohmann/json.hpp"

namespace r4dx::model {

struct NemoChonkContainerInfo {
  std::string path, model_id;
  nlohmann::json metadata;
  NemoChonkConfig config;
  ModelConfig model_config;
  std::string expert_layout = "bf16";
  int expert_w4a16_group = 64;
  bool has_w8a16 = false;
  int w8a16_group = 128;
};

inline std::string NemoChonkLayerBase(int64_t layer) {
  return "text.layers." + std::to_string(layer) + ".";
}

inline NemoChonkContainerInfo InspectNemoChonkContainer(const std::string& path, int64_t layer_limit = -1) {
  const std::string who = "r4dx::model::NemoChonkContainer: " + path + ": ";
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(who + "cannot open file");
  uint64_t header_len = 0;
  f.read(reinterpret_cast<char*>(&header_len), 8);
  if (!f || header_len == 0 || header_len > (uint64_t{1} << 30)) {
    throw std::runtime_error(who + "bad safetensors header length");
  }
  std::string header_json(static_cast<size_t>(header_len), '\0');
  f.read(header_json.data(), static_cast<std::streamsize>(header_len));
  if (!f) throw std::runtime_error(who + "truncated header");
  const nlohmann::json header = nlohmann::json::parse(header_json, nullptr, /*allow_exceptions=*/false);
  if (!header.is_object() || !header.contains("__metadata__")) {
    throw std::runtime_error(who + "missing __metadata__");
  }
  const nlohmann::json metadata = header.at("__metadata__");
  if (!metadata.is_object()) throw std::runtime_error(who + "__metadata__ is not an object");
  if (metadata.value("model_arch", std::string()) != "nemochonk") {
    throw std::runtime_error(who + "__metadata__.model_arch is not 'nemochonk'");
  }
  if (!metadata.contains("model_config")) throw std::runtime_error(who + "no __metadata__.model_config");

  NemoChonkContainerInfo info;
  info.path = path;
  info.metadata = metadata;
  info.model_id = metadata.value("model_id", std::string());
  info.config = NemoChonkConfig::FromModelConfig(metadata.at("model_config"));
  info.model_config = info.config.ToModelConfig();
  info.expert_layout = metadata.value("expert_layout", std::string("bf16"));
  info.expert_w4a16_group = metadata.value("expert_w4a16_group", 64);
  if (metadata.contains("quant") && metadata.at("quant").is_object() &&
      metadata.at("quant").contains("w8a16") && metadata.at("quant").at("w8a16").is_object()) {
    info.has_w8a16 = true;
    info.w8a16_group = metadata.at("quant").at("w8a16").value("group", 128);
  }
  const int64_t layers = layer_limit >= 0 ? layer_limit : info.config.num_hidden_layers;
  if (layers <= 0 || layers > info.config.num_hidden_layers) {
    throw std::runtime_error(who + "layer_limit out of range");
  }
  return info;
}

// Picks layer split index k in [1, n_layers - 1] balancing device tensor bytes between
// stage 0 (embed + layers [0, k)) and stage 1 (layers [k, n_layers) + head).
inline int64_t ChooseNemoChonkSplit(const NemoChonkContainerInfo& info, int64_t n_layers = -1) {
  const int64_t L = n_layers >= 0 ? n_layers : info.config.num_hidden_layers;
  if (L <= 1) return L;
  const auto& c = info.config;
  const int64_t H = c.hidden_size;
  const double exp_bpw = (info.expert_layout == "iq3xxs" || info.expert_layout == "native") ? 0.39
                         : (info.expert_layout == "w4a16") ? 0.5625
                         : 2.0;
  const double embed_bytes = static_cast<double>(c.vocab_size) * H * 2.0;
  const double head_bytes = static_cast<double>(c.vocab_size) * H * (info.has_w8a16 ? 1.015625 : 2.0);
  std::vector<double> layer_bytes(static_cast<size_t>(L), 0.0);
  double total = embed_bytes + head_bytes;
  for (int64_t i = 0; i < L; ++i) {
    double b = 0.0;
    if (c.IsRecurrent(i)) {
      b += static_cast<double>(c.GdpQDim() + c.GdpKDim() + c.GdpVDim() + c.ssm_d_inner) * H;
      b += static_cast<double>(H) * c.ssm_d_inner;
    } else {
      b += static_cast<double>(c.QDim() + 2 * c.KvDim()) * H + static_cast<double>(H) * c.QDim();
    }
    if (c.HasDenseFfn(i)) {
      b += 2.0 * static_cast<double>(c.feed_forward_length[static_cast<size_t>(i)]) * H;
    } else if (c.HasMoe(i)) {
      const double eff = static_cast<double>(c.expert_feed_forward_length[static_cast<size_t>(i)]);
      b += 2.0 * eff * H;
      b += 2.0 * eff * static_cast<double>(c.moe_latent_size) * static_cast<double>(c.num_experts) * exp_bpw;
    }
    layer_bytes[static_cast<size_t>(i)] = b;
    total += b;
  }
  int64_t best_k = L / 2;
  double best_diff = 1e300;
  double prefix = embed_bytes;
  for (int64_t k = 1; k < L; ++k) {
    prefix += layer_bytes[static_cast<size_t>(k - 1)];
    const double diff = std::abs(prefix - (total - prefix));
    if (diff < best_diff) {
      best_diff = diff;
      best_k = k;
    }
  }
  return best_k;
}

}  // namespace r4dx::model
