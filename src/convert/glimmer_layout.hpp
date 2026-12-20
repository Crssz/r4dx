// r4dx-convert's Glimmer branch (docs/glimmer-plan.md 4, task G1-4): which HF tensors of the Muse Glimmer 1.5
// checkpoint (MuseGlimmerForConditionalGeneration; first user meta-models/Muse-Glimmer-1.5-30B) become which
// container tensors, with the shape cross-checks and the coverage audit.
//
// Same shell as lfm2_layout.hpp: the Qwen path of RunConvert (main.cpp) is not refactored; AddTextStack drives a `Kit`
// -- std::function handles onto RunConvert's own closures (add_bf16, add_linear) -- so the quantization, --keep-bf16 /
// --ldlq machinery, the plan/emit job lists and the writer are the ones Qwen uses, and
// tests/convert/test_glimmer_layout.cpp can drive the layout against a recording Kit without a single weight byte.
// config.json is NESTED: ParseConfig takes the text_config object (model_type "muse_glimmer_text"), like the runtime's
// GlimmerConfig::FromJson; RunConvert passes it explicitly (main.cpp keeps passing the flat config to the llama branch).
//
// HF names (VERIFIED against the Muse-Glimmer-1.5-30B index, 1436 tensors: 627 language_model + lm_head + 808 vision):
//   model.language_model.embed_tokens.weight                          bf16 [vocab, hidden]
//   model.language_model.norm.weight                                  bf16 [hidden]
//   lm_head.weight                                                    bf16 [vocab, hidden]   (UNTIED)
//   model.language_model.layers.{i}.input_layernorm.weight / post_attention_layernorm.weight   bf16 [hidden]
//   model.language_model.layers.{i}.pre_feedforward_layernorm.weight / post_feedforward_layernorm.weight
//   model.language_model.layers.{i}.self_attn.{q,k,v,o,gate}_proj.weight   no bias
//   model.language_model.layers.{i}.mlp.{gate,up,down}_proj.weight    no bias
//
// Container tensors ({L} = the layout suffix the converter appends: .bf16.w, .w4a16.wq/.wsz, .w8a16.wq/.ws, .trellis.*):
//   text.embed_tokens                       bf16 [vocab, hidden], no scale (the runtime applies a weightless RMSNorm)
//   text.final_norm                         bf16 [hidden], plain weight
//   lm_head.{L}                             lm_head.weight (the --lm-head layout set)
//   text.layers.{i}.input_norm / post_attn_norm / pre_ffn_norm / post_ffn_norm   bf16 [hidden], centered weights
//   text.layers.{i}.attn.{q,k,v,o,gate}.{L}  self_attn.{q,k,v,o,gate}_proj (gate is column-parallel like q)
//   text.layers.{i}.mlp.gate_up.{L}         gate_proj rows then up_proj rows (N = 2I)
//   text.layers.{i}.mlp.down.{L}            down_proj
//   text.layers.{i}.attn.{k,v}_descale      fp32 [kv_heads], --kv-calib only (amax / 448; K post-rope, V raw)
// Norms are stored raw: the runtime uses the centered RMSNorm (x * rstd * (1 + w)) on the four sandwich norms,
// the weightless RMSNorm (x * rstd) on the embedding and the QK norm, and the plain RMSNorm (x * rstd * w) on the
// final norm. The vision tower (model.vision_*, model.vision_projection, model.vision_adapter.*) is NOT converted
// (text-only v1, docs/glimmer-plan.md 2.3): UnconsumedTensors allow-lists it.
#pragma once

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace r4dx_convert::glimmer {

constexpr const char* kModelArch = "muse_glimmer";

// The text_config's own model_type, which ParseConfig (taking the nested text_config) checks.
constexpr const char* kTextModelType = "muse_glimmer_text";

// What the converter needs of config.json. Shapes of the tensors come from the safetensors headers; this is only what
// they are cross-checked against.
struct TextShape {
  int64_t hidden = 0;
  int64_t layers_total = 0;
  int64_t heads = 0, kv_heads = 0, head_dim = 0;
  int64_t intermediate = 0;
  int64_t vocab = 0;
};

// Strict: a missing key, model_type other than muse_glimmer_text, a tied head (lm_head.weight would be absent),
// attention or MLP biases, rope scaling, an activation other than silu, or a layer rhythm other than 3 sliding +
// 1 full (last layer full) throws std::runtime_error. `head_dim` is hidden / heads when absent. `cfg` is the nested
// text_config object.
TextShape ParseConfig(const nlohmann::json& cfg);

struct Kit {
  // The checkpoint.
  std::function<std::vector<std::string>()> all_names;
  std::function<bool(const std::string&)> has;
  std::function<std::vector<int64_t>(const std::string&)> shape;
  // One plan job + one emit job each (RunConvert's add_* closures).
  std::function<void(const std::string& hf, const std::string& name)> add_bf16;
  // A quantizable linear; several hf names are fused on the output axis in order. `head`: lm_head (the --lm-head
  // layout set applies instead of --layouts).
  std::function<void(const std::vector<std::string>& hf, const std::string& base, bool head)> add_linear;
  // fp8 KV dequant scales (N5-2): set by RunConvert only under --kv-calib, so a container converted without it has no
  // descale tensors and is byte-identical to one from before. Empty = not called.
  std::function<void(const std::string& name, int n_kv, int layer_idx, const char* kind)> add_descale;
};

// Registers every tensor of the first `layers` layers, then the embedding table, the final norm and lm_head. Throws
// before anything is planned when a tensor is missing or its shape disagrees with the config. Returns every HF tensor
// name it consumed.
std::set<std::string> AddTextStack(Kit& kit, const TextShape& s, int64_t layers);

// The coverage audit: checkpoint tensors AddTextStack did not consume and that are not allow-listed. Allow-listed:
// layers >= `layers` (--layers), `*.self_attn.rotary_emb.inv_freq` (the runtime computes the rope), and the whole
// vision tower (`model.vision_tower.*`, `model.vision_projection.*`, `model.vision_adapter.*`: text-only v1 does not
// convert it, docs/glimmer-plan.md 2.3). Anything else -- a mis-guessed name, a tensor the checkpoint grew -- must
// fail the run before a long conversion.
std::vector<std::string> UnconsumedTensors(const std::vector<std::string>& all_names,
                                           const std::set<std::string>& consumed, int64_t layers);

}  // namespace r4dx_convert::glimmer
