// tests/model/test_glimmer_config.cpp -- CPU-only (no GPU, no container, no HIP). docs/glimmer-plan.md G1-1 / G1-2.
//
//   * GlimmerConfig::FromJson on the real Muse-Glimmer-1.5-30B text_config (values inlined so the test is hermetic):
//     every field, the derived shapes, the 3:1 rhythm, the NoPE globals, and every refusal;
//   * GlimmerConfig::Shard at TP=2 on the real geometry (heads 16 / kv 1, GQA 16, FFN 9984, vocab shard 101024) and the
//     K % 256 / rows % 16 legality, plus its refusals;
//   * ToModelConfig carries arch kGlimmer with the gated attention flag;
//   * DetectArchFromMetadata for muse_glimmer (model_arch, model_type, architectures spellings).
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "arch.h"
#include "glimmer_config.h"
#include "model_config.h"
#include "nlohmann/json.hpp"

using nlohmann::json;
using r4dx::model::Arch;
using r4dx::model::GlimmerConfig;
using r4dx::model::ModelConfig;

namespace {

int g_failures = 0;

void Check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  } else {
    std::printf("PASS: %s\n", what.c_str());
  }
}

template <class F>
bool Throws(F&& f, const std::string& substr = "") {
  try {
    f();
  } catch (const std::exception& e) {
    return substr.empty() || std::string(e.what()).find(substr) != std::string::npos;
  }
  return false;
}

// meta-models/Muse-Glimmer-1.5-30B config.json's text_config (fetched 2026-12-20; layer_types / layer_rope_theta built
// by the same rule the file carries: full at 3, 7, ..., 51 with theta 0, sliding with theta 500000).
json RealTextConfig() {
  json lt = json::array();
  json lrt = json::array();
  for (int i = 0; i < 52; ++i) {
    const bool full = (i + 1) % 4 == 0;
    lt.push_back(full ? "full_attention" : "sliding_attention");
    lrt.push_back(full ? 0 : 500000.0);
  }
  return {{"attention_bias", false},
          {"attention_dropout", 0.0},
          {"bos_token_id", 200000},
          {"eos_token_id", {200001, 200008}},
          {"final_logit_softcapping", 20.0},
          {"head_dim", 128},
          {"hidden_activation", "silu"},
          {"hidden_size", 6656},
          {"initializer_range", 0.02},
          {"intermediate_size", 19968},
          {"layer_rope_theta", lrt},
          {"layer_types", lt},
          {"max_position_embeddings", 1048576},
          {"model_type", "muse_glimmer_text"},
          {"num_attention_heads", 32},
          {"num_hidden_layers", 52},
          {"num_key_value_heads", 2},
          {"output_multiplier", 0.19611613513818404},
          {"pad_token_id", 200018},
          {"post_norm_eps", 1e-08},
          {"qk_scale_factor", 3.87},
          {"rms_norm_eps", 1e-05},
          {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
          {"sliding_window", 2048},
          {"tie_word_embeddings", false},
          {"use_cache", true},
          {"vocab_size", 202048}};
}

void TestFromJson() {
  const GlimmerConfig c = GlimmerConfig::FromJson(RealTextConfig());
  Check(c.hidden_size == 6656, "hidden 6656");
  Check(c.num_hidden_layers == 52, "52 layers");
  Check(c.num_attention_heads == 32 && c.num_key_value_heads == 2, "32 q / 2 kv heads");
  Check(c.head_dim == 128, "head_dim 128");
  Check(c.intermediate_size == 19968, "intermediate 19968");
  Check(c.vocab_size == 202048, "vocab 202048");
  Check(c.max_position_embeddings == 1048576, "max_pos 1048576");
  Check(c.sliding_window == 2048, "sliding window 2048");
  Check(c.rope_theta == 500000.0, "rope theta 500000");
  Check(c.qk_scale_factor == 3.87, "qk_scale 3.87");
  Check(c.output_multiplier == 0.19611613513818404, "output multiplier");
  Check(c.final_logit_softcapping == 20.0, "softcap 20");
  Check(c.post_norm_eps == 1e-08, "post_norm_eps");
  Check(c.Gqa() == 16, "GQA 16");
  Check(c.QDim() == 4096 && c.KvDim() == 256, "Q/KV dims");
  Check(c.GateUpRows() == 39936, "gate_up rows");
  Check(c.NumFullLayers() == 13, "13 global layers");
  Check(c.IsFullLayer(3) && c.IsFullLayer(51) && !c.IsFullLayer(0) && !c.IsFullLayer(50), "3:1 rhythm, last global");
  Check(!c.UsesRope(3) && c.UsesRope(0), "NoPE globals, rope sliding");
  Check(c.bos_token_id == 200000 && c.eos_token_id == 200001 && c.pad_token_id == 200018, "special ids");
  const ModelConfig m = c.ToModelConfig();
  Check(m.arch == Arch::kGlimmer, "ToModelConfig arch kGlimmer");
  Check(m.attn_output_gate, "ToModelConfig gated attention");
  Check(m.hidden_size == 6656 && m.num_hidden_layers == 52, "ToModelConfig shapes");
  Check(m.layer_types.size() == 52 && m.layer_types[3] == "full_attention", "ToModelConfig layer types");
  Check(c.ResolveMaxCtx(0) == 32768, "default ctx 32768");
  Check(c.ResolveMaxCtx(131072) == 131072, "explicit 131072 allowed");

  Check(Throws([] { GlimmerConfig::FromJson(json::object()); }, "missing"), "empty object refused");
  json bad = RealTextConfig();
  bad["model_type"] = "llama";
  Check(Throws([&] { GlimmerConfig::FromJson(bad); }, "model_type"), "llama model_type refused");
  bad = RealTextConfig();
  bad["layer_types"][3] = "sliding_attention";
  Check(Throws([&] { GlimmerConfig::FromJson(bad); }, "3 sliding"), "broken rhythm refused");
  bad = RealTextConfig();
  bad["layer_rope_theta"][3] = 500000.0;
  Check(Throws([&] { GlimmerConfig::FromJson(bad); }, "NoPE"), "rope on a global layer refused");
  bad = RealTextConfig();
  bad["hidden_activation"] = "gelu";
  Check(Throws([&] { GlimmerConfig::FromJson(bad); }, "hidden_activation"), "gelu refused");
  bad = RealTextConfig();
  bad["tie_word_embeddings"] = true;
  Check(Throws([&] { GlimmerConfig::FromJson(bad); }, "tie_word_embeddings"), "tied head refused");
  bad = RealTextConfig();
  bad["qk_scale_factor"] = 0.0;
  Check(Throws([&] { GlimmerConfig::FromJson(bad); }, "qk_scale_factor"), "non-positive qk scale refused");
  Check(Throws([&] { GlimmerConfig().ResolveMaxCtx(131073); }, "131072"), "131073 refused");
  Check(Throws([&] { GlimmerConfig().ResolveMaxCtx(2000000); }, "supported maximum"), "2M refused");
  // Nested form (the verbatim config.json): FromModelConfig unwraps text_config.
  const GlimmerConfig n = GlimmerConfig::FromModelConfig(json{{"model_type", "muse_glimmer"},
                                                             {"text_config", RealTextConfig()}});
  Check(n.hidden_size == 6656 && n.num_hidden_layers == 52, "nested FromModelConfig");
}

void TestShard() {
  const GlimmerConfig g = GlimmerConfig::FromJson(RealTextConfig());
  const GlimmerConfig r = GlimmerConfig::Shard(g, 2, 0);
  Check(r.num_attention_heads == 16 && r.num_key_value_heads == 1, "TP=2 heads 16/1");
  Check(r.Gqa() == 16, "TP=2 GQA unchanged");
  Check(r.intermediate_size == 9984, "TP=2 intermediate 9984");
  Check(r.VocabShardSize() == 101024, "TP=2 vocab shard 101024");
  Check(r.tp_world == 2 && r.tp_rank == 0, "TP=2 shard marks");
  Check(Throws([&] { GlimmerConfig::Shard(g, 3, 0); }, "world"), "world 3 refused");
  Check(Throws([&] { GlimmerConfig::Shard(g, 2, 2); }, "rank"), "rank 2 refused");
  Check(Throws([&] { GlimmerConfig::Shard(r, 2, 0); }, "already a rank shard"), "double shard refused");
  GlimmerConfig odd = g;
  odd.num_key_value_heads = 3;
  Check(Throws([&] { GlimmerConfig::Shard(odd, 2, 0); }, "num_key_value_heads"), "undivisible kv heads refused");
}

void TestArch() {
  using r4dx::model::DetectArchFromMetadata;
  Check(DetectArchFromMetadata(json{{"model_arch", "muse_glimmer"}}) == Arch::kGlimmer, "model_arch muse_glimmer");
  Check(DetectArchFromMetadata(json{{"model_config", {{"model_type", "muse_glimmer"}}}}) == Arch::kGlimmer,
        "model_type muse_glimmer");
  Check(DetectArchFromMetadata(json{{"model_config",
                                    {{"architectures", {"MuseGlimmerForConditionalGeneration"}}}}}) == Arch::kGlimmer,
        "architectures MuseGlimmer");
  Check(DetectArchFromMetadata(json{{"model_arch", "llama"}}) == Arch::kLlama, "llama still llama");
  Check(Throws([] { DetectArchFromMetadata(json{{"model_arch", "muse_spark"}}); }, "unknown"),
        "unknown arch still throws");
  Check(std::string(r4dx::model::ArchName(Arch::kGlimmer)) == "muse_glimmer", "ArchName muse_glimmer");
}

}  // namespace

int main() {
  TestFromJson();
  TestShard();
  TestArch();
  std::printf("\n%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
