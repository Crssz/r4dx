// r4dx::model::NemoChonkConfig -- geometry of Mistral's NemoChonk-Nano-95B-A7B-Preview
// (`nemochonk`), parsed from __metadata__.model_config. Header-only and HIP-free.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "model_config.h"
#include "nlohmann/json.hpp"

namespace r4dx::model {

struct NemoChonkConfig {
  static constexpr int64_t kDefaultMaxCtx = 32768;

  int64_t hidden_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t vocab_size = 0;
  int64_t max_position_embeddings = 1048576;
  double rms_norm_eps = 1e-5;
  double layer_norm_eps = 1e-6;
  int64_t num_streams = 3;
  float relu_clamp = 16.0f;

  // MQA + DSA indexer
  int64_t num_attention_heads = 16;
  int64_t head_dim = 256;
  int64_t indexer_n_heads = 4;
  int64_t indexer_head_dim = 128;
  int64_t indexer_top_k = 2048;

  // Gated DeltaProduct (GDP)
  int64_t ssm_n_group = 24;
  int64_t ssm_d_state = 128;
  int64_t ssm_d_inner = 1536;
  int64_t ssm_conv_kernel = 4;
  int64_t ssm_householder_count = 3;
  float ssm_decay_min = 0.0f;  // < 0 clamps decay g to [ssm_decay_min, 0]

  // Shortcut latent MoE
  int64_t num_experts = 512;
  int64_t num_experts_per_tok = 10;
  int64_t num_shared_experts = 1;
  int64_t moe_latent_size = 768;
  float expert_weights_scale = 3.16f;
  bool expert_weights_norm = true;
  bool router_bias_on_logits = false;  // false when router_bias_space == "score"

  // Per-layer arrays (length num_hidden_layers)
  std::vector<int64_t> head_count_kv;               // 0 = GDP recurrent, 1 = MQA+DSA
  std::vector<int64_t> feed_forward_length;         // > 0 = dense ReLU^2 FFN
  std::vector<int64_t> expert_feed_forward_length;  // > 0 = shortcut latent MoE

  int64_t bos_token_id = 1;
  int64_t eos_token_id = 2;
  int64_t pad_token_id = 11;

  bool IsRecurrent(int64_t i) const { return head_count_kv.at(static_cast<size_t>(i)) == 0; }
  bool HasDenseFfn(int64_t i) const { return feed_forward_length.at(static_cast<size_t>(i)) > 0; }
  bool HasMoe(int64_t i) const { return expert_feed_forward_length.at(static_cast<size_t>(i)) > 0; }
  bool HasFfn(int64_t i) const { return HasDenseFfn(i) || HasMoe(i); }

  int64_t GdpVHeadDim() const { return ssm_d_inner / ssm_n_group; }
  int64_t GdpQDim() const { return ssm_n_group * ssm_d_state; }
  int64_t GdpKDim() const { return ssm_householder_count * ssm_n_group * ssm_d_state; }
  int64_t GdpVDim() const { return ssm_householder_count * ssm_d_inner; }
  int64_t GdpConvChannels() const { return GdpQDim() + GdpKDim() + GdpVDim(); }

  int64_t QDim() const { return num_attention_heads * head_dim; }
  int64_t KvDim() const { return head_dim; }  // MQA: 1 kv head
  int64_t IndexerQDim() const { return indexer_n_heads * indexer_head_dim; }

  int64_t ResolveMaxCtx(int64_t requested) const {
    const int64_t native = max_position_embeddings;
    if (requested <= 0) return std::min(kDefaultMaxCtx, native);
    if (requested <= native) return requested;
    throw std::invalid_argument("NemoChonkConfig::ResolveMaxCtx: " + std::to_string(requested) +
                                " exceeds max_position_embeddings (" + std::to_string(native) + ")");
  }

  ModelConfig ToModelConfig() const {
    ModelConfig m;
    m.arch = Arch::kNemoChonk;
    m.hidden_size = hidden_size;
    m.num_hidden_layers = num_hidden_layers;
    m.num_attention_heads = num_attention_heads;
    m.num_key_value_heads = 1;
    m.head_dim = head_dim;
    m.num_experts = num_experts;
    m.vocab_size = vocab_size;
    m.rms_norm_eps = rms_norm_eps;
    return m;
  }

  static NemoChonkConfig FromModelConfig(const nlohmann::json& mc) {
    const std::string who = "NemoChonkConfig::FromModelConfig: ";
    if (!mc.is_object()) throw std::runtime_error(who + "model_config is not an object");
    auto req_int = [&](const char* k) -> int64_t {
      if (!mc.contains(k) || !mc.at(k).is_number_integer())
        throw std::runtime_error(who + "missing/non-integer '" + k + "'");
      return mc.at(k).get<int64_t>();
    };
    auto req_int_vec = [&](const char* k, int64_t n) -> std::vector<int64_t> {
      if (!mc.contains(k) || !mc.at(k).is_array())
        throw std::runtime_error(who + "missing/non-array '" + k + "'");
      const auto& arr = mc.at(k);
      if (static_cast<int64_t>(arr.size()) != n)
        throw std::runtime_error(who + "'" + k + "' length mismatch (got " + std::to_string(arr.size()) +
                                 ", expected " + std::to_string(n) + ")");
      std::vector<int64_t> out;
      out.reserve(arr.size());
      for (const auto& v : arr) {
        if (!v.is_number_integer())
          throw std::runtime_error(who + "non-integer element in '" + k + "'");
        out.push_back(v.get<int64_t>());
      }
      return out;
    };

    NemoChonkConfig c;
    c.hidden_size = req_int("hidden_size");
    c.num_hidden_layers = req_int("num_hidden_layers");
    c.vocab_size = req_int("vocab_size");
    c.max_position_embeddings = mc.value("max_position_embeddings", int64_t{1048576});
    c.rms_norm_eps = mc.value("rms_norm_eps", 1e-5);
    c.layer_norm_eps = mc.value("layer_norm_eps", 1e-6);
    c.num_streams = mc.value("num_streams", int64_t{3});
    c.relu_clamp = static_cast<float>(mc.value("relu_clamp", 16.0));

    c.num_attention_heads = req_int("num_attention_heads");
    c.head_dim = req_int("head_dim");
    c.indexer_n_heads = req_int("indexer_n_heads");
    c.indexer_head_dim = req_int("indexer_head_dim");
    c.indexer_top_k = req_int("indexer_top_k");

    c.ssm_n_group = req_int("ssm_n_group");
    c.ssm_d_state = req_int("ssm_d_state");
    c.ssm_d_inner = req_int("ssm_d_inner");
    c.ssm_conv_kernel = mc.value("ssm_conv_kernel", int64_t{4});
    c.ssm_householder_count = mc.value("ssm_householder_count", int64_t{3});
    c.ssm_decay_min = static_cast<float>(mc.value("ssm_decay_min", 0.0));

    c.num_experts = req_int("num_experts");
    c.num_experts_per_tok = req_int("num_experts_per_tok");
    c.num_shared_experts = mc.value("num_shared_experts", int64_t{1});
    c.moe_latent_size = req_int("moe_latent_size");
    c.expert_weights_scale = static_cast<float>(mc.value("expert_weights_scale", 3.16));
    c.expert_weights_norm = mc.value("expert_weights_norm", true);
    if (mc.contains("router_bias_on_logits")) {
      c.router_bias_on_logits = mc.at("router_bias_on_logits").get<bool>();
    } else {
      const std::string space = mc.value("router_bias_space", std::string("score"));
      if (space != "score" && space != "logit")
        throw std::runtime_error(who + "unsupported router_bias_space '" + space + "'");
      c.router_bias_on_logits = (space == "logit");
    }

    c.bos_token_id = mc.value("bos_token_id", int64_t{1});
    c.eos_token_id = mc.value("eos_token_id", int64_t{2});
    c.pad_token_id = mc.value("pad_token_id", int64_t{11});

    c.head_count_kv = req_int_vec("head_count_kv", c.num_hidden_layers);
    c.feed_forward_length = req_int_vec("feed_forward_length", c.num_hidden_layers);
    c.expert_feed_forward_length = req_int_vec("expert_feed_forward_length", c.num_hidden_layers);

    if (c.hidden_size <= 0 || c.num_hidden_layers <= 0 || c.vocab_size <= 0 ||
        c.max_position_embeddings <= 0 || c.num_streams != 3 ||
        c.num_attention_heads <= 0 || c.head_dim <= 0 ||
        c.indexer_n_heads <= 0 || c.indexer_head_dim <= 0 || c.indexer_top_k <= 0 ||
        c.ssm_n_group <= 0 || c.ssm_d_state <= 0 || c.ssm_d_inner <= 0 ||
        c.ssm_d_inner % c.ssm_n_group != 0 || c.ssm_conv_kernel < 2 ||
        c.ssm_householder_count <= 0 ||
        c.num_experts <= 0 || c.num_experts_per_tok <= 0 || c.num_experts_per_tok > c.num_experts ||
        c.num_shared_experts != 1 || c.moe_latent_size <= 0) {
      throw std::runtime_error(who + "invalid NemoChonk geometry");
    }

    for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
      const int64_t kvh = c.head_count_kv[static_cast<size_t>(i)];
      const int64_t dff = c.feed_forward_length[static_cast<size_t>(i)];
      const int64_t eff = c.expert_feed_forward_length[static_cast<size_t>(i)];
      if (kvh != 0 && kvh != 1)
        throw std::runtime_error(who + "head_count_kv[" + std::to_string(i) + "] must be 0 or 1");
      if (dff < 0 || eff < 0)
        throw std::runtime_error(who + "negative FFN size at layer " + std::to_string(i));
      if (dff > 0 && eff > 0)
        throw std::runtime_error(who + "layer " + std::to_string(i) + " cannot be both dense FFN and MoE");
    }
    return c;
  }
};

}  // namespace r4dx::model
