// r4dx::model::GlimmerConfig -- the text-model geometry of Muse Glimmer 1.5 (`muse_glimmer`,
// MuseGlimmerForConditionalGeneration; first user: Meta Muse-Glimmer-1.5-30B), parsed STRICTLY from
// a container's `__metadata__.model_config` (the verbatim config.json: a top-level object holding
// "text_config") (docs/glimmer-plan.md 3.1, task G1-2).
//
// Header-only, HIP-free (like llama_config.h): tests/model/test_glimmer_config.cpp runs it on the real config.
//
// The stack: 52 identical-shape layers, 3 sliding + 1 global repeating (the last layer is global),
// each `h += post_attn_norm(attn(x)) ; h += post_ffn_norm(mlp(x))` with centered (1 + w) pre AND post
// norms, gated GQA attention (weightless per-head QK RMSNorm, q x 3.87, RoPE on sliding layers only,
// NoPE globals, sliding window 2048) and a SwiGLU MLP; weightless embedding RMSNorm, plain final
// RMSNorm, UNTIED lm_head, logits x output_multiplier then tanh softcap 20. Everything the runtime
// does not implement is refused here rather than loaded wrongly: rope scaling, biases, a tied head,
// an activation other than silu, a qk_scale_factor <= 0, a non-positive output multiplier / softcap.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "model_config.h"
#include "nlohmann/json.hpp"

namespace r4dx::model {

struct GlimmerConfig {
  // The context a run gets without --max-ctx. Not the checkpoint's max_position_embeddings (Glimmer 1.5:
  // 1048576): v1 keeps a contiguous KV cache on every layer (no sliding ring yet, docs/glimmer-plan.md 2.2),
  // so the default is what both shipping layouts hold comfortably.
  static constexpr int64_t kDefaultMaxCtx = 32768;
  // v1 contiguous-KV cap for an explicit --max-ctx (docs/glimmer-plan.md 2.2, open question 1).
  static constexpr int64_t kMaxSupportedCtx = 131072;
  static constexpr const char* kSliding = "sliding_attention";
  static constexpr const char* kFull = "full_attention";

  int64_t hidden_size = 0;
  int64_t num_hidden_layers = 0;
  std::vector<std::string> layer_types;  // "sliding_attention" | "full_attention", per layer

  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim = 0;

  int64_t intermediate_size = 0;

  int64_t vocab_size = 0;
  int64_t max_position_embeddings = 0;
  int64_t sliding_window = 2048;
  double rms_norm_eps = 1e-5;
  double post_norm_eps = 1e-8;  // the sandwich post norms' epsilon (input/pre-feedforward use rms_norm_eps)
  double rope_theta = 500000.0;  // sliding layers only; global layers are NoPE (layer_rope_theta 0)
  double qk_scale_factor = 3.87;  // applied to Q after the weightless QK norm (baked into the attn scale)
  double output_multiplier = 0.19611613513818404;  // logits x this before the tanh softcap
  double final_logit_softcapping = 20.0;           // tanh(x / cap) * cap; 0 = none
  bool tie_word_embeddings = false;

  int64_t bos_token_id = -1;
  int64_t eos_token_id = -1;
  int64_t pad_token_id = -1;

  // ---- tensor parallel -------------------------------------------------------------------------------------
  // GLOBAL (tp_world == 1) or the rank-local view Shard() returns: heads, kv heads and intermediate_size divided by
  // tp_world; vocab_size stays GLOBAL (VocabShardSize() is the rank's lm_head slice); hidden_size stays (the residual is
  // replicated).
  int tp_world = 1;
  int tp_rank = 0;
  int64_t VocabShardSize() const { return vocab_size / tp_world; }
  int64_t VocabShardBegin() const { return tp_rank * VocabShardSize(); }
  bool IsShard() const { return tp_world > 1; }

  // ---- derived shapes ----------------------------------------------------------------------------------------
  int64_t Gqa() const { return num_attention_heads / num_key_value_heads; }
  int64_t QDim() const { return num_attention_heads * head_dim; }   // q/gate/o rows; o_proj K
  int64_t KvDim() const { return num_key_value_heads * head_dim; }  // k_proj / v_proj rows
  int64_t GateUpRows() const { return 2 * intermediate_size; }      // gate rows first, then up
  // The 3:1 rhythm, full at 3, 7, ..., 51 (every 4th layer counting from 0, the last layer global).
  bool IsFullLayer(int64_t i) const {
    if (i < 0 || i >= static_cast<int64_t>(layer_types.size()))
      throw std::out_of_range("GlimmerConfig::IsFullLayer: layer index out of range");
    return layer_types[static_cast<size_t>(i)] == kFull;
  }
  // Sliding layers rotate the whole head_dim; global layers are NoPE.
  bool UsesRope(int64_t i) const { return !IsFullLayer(i); }
  int64_t NumFullLayers() const {
    int64_t n = 0;
    for (const auto& t : layer_types) n += t == kFull ? 1 : 0;
    return n;
  }

  // The context a run gets: `requested` <= 0 -> kDefaultMaxCtx (32768); an explicit value up to
  // kMaxSupportedCtx (131072) is allowed; above it throws (v1 has no sliding ring: the contiguous KV
  // of every layer is 52 KiB per token, docs/glimmer-plan.md 2.2).
  int64_t ResolveMaxCtx(int64_t requested) const {
    if (requested <= 0) return std::min(kDefaultMaxCtx, max_position_embeddings);
    if (requested <= kMaxSupportedCtx && requested <= max_position_embeddings) return requested;
    throw std::invalid_argument("GlimmerConfig::ResolveMaxCtx: " + std::to_string(requested) +
                                " exceeds the v1 supported maximum " + std::to_string(kMaxSupportedCtx) +
                                " (contiguous KV, no sliding ring yet; native max_position_embeddings is " +
                                std::to_string(max_position_embeddings) + ")");
  }

  // The thin generic view TextModel::Config() hands the CLI and server and tp::RuleFor reads: GDN and MoE fields 0,
  // `arch` says Glimmer.
  ModelConfig ToModelConfig() const {
    ModelConfig m;
    m.arch = Arch::kGlimmer;
    m.hidden_size = hidden_size;
    m.num_hidden_layers = num_hidden_layers;
    m.layer_types = layer_types;
    m.num_attention_heads = num_attention_heads;
    m.num_key_value_heads = num_key_value_heads;
    m.head_dim = head_dim;
    m.global_head_dim = 0;
    m.attn_output_gate = true;  // the sigmoid gate on the attention output
    m.intermediate_size = intermediate_size;
    m.moe_intermediate_size = 0;
    m.num_experts = 0;
    m.num_dense_layers = num_hidden_layers;
    m.partial_rotary_factor = 1.0;  // sliding layers rotate the whole head_dim; globals are NoPE
    m.rope_theta = rope_theta;
    m.mrope_interleaved = false;
    m.mrope_section.clear();
    m.linear_num_key_heads = m.linear_num_value_heads = 0;
    m.linear_key_head_dim = m.linear_value_head_dim = 0;
    m.linear_conv_kernel_dim = 0;
    m.rms_norm_eps = rms_norm_eps;
    m.vocab_size = vocab_size;
    m.tie_word_embeddings = tie_word_embeddings;
    m.mtp_num_hidden_layers = 0;
    m.tp_world = tp_world;
    m.tp_rank = tp_rank;
    return m;
  }

  // `model_config` is the container's verbatim config.json (a top-level object holding "text_config");
  // a bare text_config object is accepted too.
  static GlimmerConfig FromModelConfig(const nlohmann::json& model_config) {
    if (model_config.is_object() && model_config.contains("text_config"))
      return FromJson(model_config.at("text_config"));
    return FromJson(model_config);
  }

  // `cfg` is config.json's text_config. Every field the geometry depends on is required; unsupported variants throw.
  // The layer rhythm (3 sliding + 1 full, last layer full) and the NoPE globals (layer_rope_theta 0 on full layers,
  // rope_theta on sliding ones) are asserted, not trusted.
  static GlimmerConfig FromJson(const nlohmann::json& cfg) {
    const std::string who = "GlimmerConfig::FromJson: ";
    if (!cfg.is_object()) throw std::runtime_error(who + "text_config is not an object");
    auto req = [&](const char* key) -> const nlohmann::json& {
      if (!cfg.contains(key)) throw std::runtime_error(who + "text_config missing '" + key + "'");
      return cfg.at(key);
    };
    auto req_int = [&](const char* key) {
      const nlohmann::json& v = req(key);
      if (!v.is_number_integer()) throw std::runtime_error(who + "'" + key + "' is not an integer");
      return v.get<int64_t>();
    };
    auto positive = [&](const char* key) {
      const int64_t v = req_int(key);
      if (v <= 0) throw std::runtime_error(who + "'" + key + "' must be > 0, got " + std::to_string(v));
      return v;
    };
    auto refuse_if = [&](bool bad, const std::string& why) {
      if (bad) throw std::runtime_error(who + "unsupported: " + why);
    };
    auto flag = [&](const char* key) {  // an absent or null boolean key is false
      return cfg.contains(key) && cfg.at(key).is_boolean() && cfg.at(key).get<bool>();
    };

    if (cfg.contains("model_type")) {
      const std::string mt = cfg.at("model_type").get<std::string>();
      refuse_if(mt != "muse_glimmer_text", "model_type '" + mt + "' (want muse_glimmer_text)");
    }

    GlimmerConfig c;
    c.hidden_size = positive("hidden_size");
    c.num_hidden_layers = positive("num_hidden_layers");
    for (const auto& lt : req("layer_types")) {
      const std::string t = lt.get<std::string>();
      if (t != kSliding && t != kFull) throw std::runtime_error(who + "unknown layer type '" + t + "'");
      c.layer_types.push_back(t);
    }
    if (static_cast<int64_t>(c.layer_types.size()) != c.num_hidden_layers)
      throw std::runtime_error(who + "layer_types length " + std::to_string(c.layer_types.size()) +
                               " does not match num_hidden_layers " + std::to_string(c.num_hidden_layers));
    // The 3:1 rhythm, full at 3, 7, ..., 51: the KV sizing, the kernel dispatch and the per-layer tensor
    // shapes all assume it, so assert it rather than trust it.
    for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
      const bool want_full = (i + 1) % 4 == 0;
      if ((c.layer_types[static_cast<size_t>(i)] == kFull) != want_full)
        throw std::runtime_error(who + "layer_types[" + std::to_string(i) + "] is '" +
                                 c.layer_types[static_cast<size_t>(i)] +
                                 "' but the 3 sliding : 1 full pattern (full at 3, 7, ...) wants '" +
                                 (want_full ? kFull : kSliding) + "'");
    }

    c.num_attention_heads = positive("num_attention_heads");
    c.num_key_value_heads = positive("num_key_value_heads");
    if (c.num_attention_heads % c.num_key_value_heads != 0)
      throw std::runtime_error(who + "num_attention_heads is not a multiple of num_key_value_heads");
    if (cfg.contains("head_dim") && !cfg.at("head_dim").is_null()) {
      c.head_dim = positive("head_dim");
    } else {
      if (c.hidden_size % c.num_attention_heads != 0)
        throw std::runtime_error(who + "hidden_size is not a multiple of num_attention_heads (no head_dim key)");
      c.head_dim = c.hidden_size / c.num_attention_heads;
    }
    if (c.head_dim % 2 != 0) throw std::runtime_error(who + "head_dim must be even (rotate-half)");

    c.intermediate_size = positive("intermediate_size");
    const std::string act = cfg.contains("hidden_activation") ? cfg.at("hidden_activation").get<std::string>()
                                                              : std::string("silu");
    refuse_if(act != "silu", "hidden_activation '" + act + "' (want silu)");
    refuse_if(flag("attention_bias"), "attention_bias=true (the attention linears have no bias)");
    refuse_if(flag("mlp_bias"), "mlp_bias=true (the MLP linears have no bias)");

    c.vocab_size = positive("vocab_size");
    c.max_position_embeddings = positive("max_position_embeddings");
    if (cfg.contains("sliding_window") && !cfg.at("sliding_window").is_null())
      c.sliding_window = positive("sliding_window");
    c.rms_norm_eps = req("rms_norm_eps").get<double>();
    if (cfg.contains("post_norm_eps") && !cfg.at("post_norm_eps").is_null())
      c.post_norm_eps = cfg.at("post_norm_eps").get<double>();
    if (!(c.post_norm_eps > 0.0)) throw std::runtime_error(who + "post_norm_eps must be > 0");
    c.tie_word_embeddings = flag("tie_word_embeddings");
    refuse_if(c.tie_word_embeddings, "tie_word_embeddings=true (the runtime reads lm_head as its own tensor)");

    if (cfg.contains("rope_parameters") && cfg.at("rope_parameters").is_object()) {
      const nlohmann::json& rp = cfg.at("rope_parameters");
      refuse_if(rp.value("rope_type", std::string("default")) != "default",
                "rope_type '" + rp.value("rope_type", std::string()) + "' (want default: no scaling)");
      if (!rp.contains("rope_theta")) throw std::runtime_error(who + "rope_parameters missing 'rope_theta'");
      c.rope_theta = rp.at("rope_theta").get<double>();
    } else if (cfg.contains("rope_theta") && !cfg.at("rope_theta").is_null()) {
      c.rope_theta = cfg.at("rope_theta").get<double>();
    } else {
      throw std::runtime_error(who + "config missing rope_parameters.rope_theta");
    }
    refuse_if(cfg.contains("rope_scaling") && !cfg.at("rope_scaling").is_null(), "rope_scaling");
    refuse_if(!(c.rope_theta > 0.0), "rope_theta <= 0");

    // Per-layer RoPE table: sliding layers carry rope_theta, full (global) layers 0 (NoPE).
    if (cfg.contains("layer_rope_theta") && !cfg.at("layer_rope_theta").is_null()) {
      const nlohmann::json& lrt = cfg.at("layer_rope_theta");
      if (!lrt.is_array() || static_cast<int64_t>(lrt.size()) != c.num_hidden_layers)
        throw std::runtime_error(who + "layer_rope_theta must list one entry per layer");
      for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
        const double theta = lrt.at(static_cast<size_t>(i)).get<double>();
        const bool full = c.layer_types[static_cast<size_t>(i)] == kFull;
        if (full && theta != 0.0)
          throw std::runtime_error(who + "layer_rope_theta[" + std::to_string(i) +
                                   "] is non-zero on a full layer (want 0: NoPE globals)");
        if (!full && theta != c.rope_theta)
          throw std::runtime_error(who + "layer_rope_theta[" + std::to_string(i) + "] is " +
                                   std::to_string(theta) + " on a sliding layer (want rope_theta " +
                                   std::to_string(c.rope_theta) + ")");
      }
    }
    if (cfg.contains("qk_scale_factor") && !cfg.at("qk_scale_factor").is_null())
      c.qk_scale_factor = cfg.at("qk_scale_factor").get<double>();
    refuse_if(!(c.qk_scale_factor > 0.0), "qk_scale_factor <= 0");
    if (cfg.contains("output_multiplier") && !cfg.at("output_multiplier").is_null())
      c.output_multiplier = cfg.at("output_multiplier").get<double>();
    refuse_if(!(c.output_multiplier > 0.0), "output_multiplier <= 0");
    if (cfg.contains("final_logit_softcapping") && !cfg.at("final_logit_softcapping").is_null())
      c.final_logit_softcapping = cfg.at("final_logit_softcapping").get<double>();
    refuse_if(c.final_logit_softcapping < 0.0, "final_logit_softcapping < 0");

    auto opt_id = [&](const char* key, int64_t* out) {
      if (cfg.contains(key) && cfg.at(key).is_number_integer()) *out = cfg.at(key).get<int64_t>();
    };
    opt_id("bos_token_id", &c.bos_token_id);
    opt_id("eos_token_id", &c.eos_token_id);
    // eos_token_id may be a list (Glimmer 1.5: [200001, 200008]); the first entry is the primary id.
    if (cfg.contains("eos_token_id") && cfg.at("eos_token_id").is_array() &&
        !cfg.at("eos_token_id").empty())
      c.eos_token_id = cfg.at("eos_token_id").at(0).get<int64_t>();
    opt_id("pad_token_id", &c.pad_token_id);
    return c;
  }

  // The rank-local config of `global` for TP world `world`, rank `rank` (docs/glimmer-plan.md 3.4). Throws
  // std::invalid_argument naming the failing field unless every shape a rank's kernels see is legal:
  //   world in {1,2}; 0 <= rank < world; global.tp_world == 1 (no double sharding);
  //   heads, kv heads and intermediate_size divide by world; the GQA is unchanged (Glimmer: 16);
  //   row-parallel rank K % 256 == 0 (FallbackTuning's rule, linear.cpp): attn.o (heads/world * head_dim),
  //   mlp.down (intermediate_size/world);
  //   column-parallel rank rows % 16 == 0: q/gate (heads/world * head_dim), k/v (kv/world * head_dim),
  //   each gate_up segment;
  //   vocab_size % (16 * world) == 0 (the lm_head shard is whole 16-row tiles).
  static GlimmerConfig Shard(const GlimmerConfig& global, int world, int rank) {
    const std::string where = "GlimmerConfig::Shard(world=" + std::to_string(world) + ", rank=" +
                              std::to_string(rank) + "): ";
    const auto fail = [&](const std::string& what) { throw std::invalid_argument(where + what); };
    const auto require_div = [&](const char* field, int64_t value, int64_t divisor) {
      if (divisor <= 0 || value % divisor != 0)
        fail(std::string(field) + " = " + std::to_string(value) + " is not divisible by " +
             std::to_string(divisor));
    };
    if (world != 1 && world != 2) fail("world must be 1 or 2");
    if (rank < 0 || rank >= world) fail("rank must be in [0, world)");
    if (global.tp_world != 1) fail("tp_world = " + std::to_string(global.tp_world) + " -- `global` is already a rank shard");

    require_div("num_attention_heads", global.num_attention_heads, world);
    require_div("num_key_value_heads", global.num_key_value_heads, world);
    require_div("intermediate_size", global.intermediate_size, world);

    GlimmerConfig r = global;
    r.tp_world = world;
    r.tp_rank = rank;
    r.num_attention_heads = global.num_attention_heads / world;
    r.num_key_value_heads = global.num_key_value_heads / world;
    r.intermediate_size = global.intermediate_size / world;

    if (r.Gqa() != global.Gqa())
      fail("the GQA changes from " + std::to_string(global.Gqa()) + " to " + std::to_string(r.Gqa()));

    require_div("attn.o rank K (heads/world * head_dim)", r.QDim(), 256);
    require_div("mlp.down rank K (intermediate_size/world)", r.intermediate_size, 256);

    require_div("attn.q/gate rank rows (heads/world * head_dim)", r.QDim(), 16);
    require_div("attn.k/v rank rows (kv/world * head_dim)", r.KvDim(), 16);
    require_div("mlp.gate_up rank segment (intermediate_size/world)", r.intermediate_size, 16);
    require_div("vocab_size (lm_head rank shard in whole 16-row tiles)", global.vocab_size,
                16 * static_cast<int64_t>(world));
    return r;
  }
};

}  // namespace r4dx::model
