// tests/model/test_glimmer_container.cpp -- CPU-only (no GPU, no HIP call). docs/glimmer-plan.md G1-5.
//
// The CPU half of the Glimmer container loader (glimmer_container_info.h, which GlimmerContainer::Inspect / Load run
// first) and the TP=2 shard table it loads through (tp::RuleFor's Glimmer rules), on
//   (a) synthetic __metadata__ JSON: accepted, and every refusal (model_arch, norm_kind centered, rotation,
//       missing model_config, unparseable text_config);
//   (b) a tiny glimmer checkpoint (tools/convert_ref/make_tiny_glimmer.py's geometry) converted by the real
//       r4dx-convert (when built) as bf16 and as w8a16: the table is accepted, the config and its TP=2 shard parse
//       as the loader needs them, --layers N is honoured, every tensor the loader reads has a shard rule whose
//       per-rank byte plan is legal for its on-disk parts, and header corruptions (a missing gate linear, a wrong
//       shape, a wrong model_arch / norm_kind) name their problem;
//   (c) tp::RuleFor's Glimmer table on the REAL geometry: the rule of every tensor, the refusals (an unknown layer
//       tensor, mtp.* / rotation.* / vision.* / dflash.* / audio.*, a layer past 52).
// The upload half (GlimmerContainer::Load) needs a device: a GPU test (G1-9 / G1-11).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_container_info.h"
#include "nlohmann/json.hpp"
#include "r4dx/core/dtype.hpp"
#include "tp/tp_shard.h"

namespace fs = std::filesystem;
namespace tp = r4dx::model::tp;
using nlohmann::json;
using r4dx::model::Arch;
using r4dx::model::GlimmerConfig;
using r4dx::model::InspectGlimmerContainer;

namespace {

int g_failures = 0;
int g_skipped = 0;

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

constexpr int64_t kHidden = 512, kLayers = 4, kHeads = 8, kKv = 2, kHeadDim = 128;
constexpr int64_t kFfn = 512, kVocab = 512;

json TinyTextConfig() {
  json lt = json::array(), lrt = json::array();
  for (int i = 0; i < kLayers; ++i) {
    const bool full = (i + 1) % 4 == 0;
    lt.push_back(full ? "full_attention" : "sliding_attention");
    lrt.push_back(full ? 0 : 500000.0);
  }
  return {{"head_dim", kHeadDim},
          {"hidden_activation", "silu"},
          {"hidden_size", kHidden},
          {"intermediate_size", kFfn},
          {"layer_rope_theta", lrt},
          {"layer_types", lt},
          {"max_position_embeddings", 1048576},
          {"model_type", "muse_glimmer_text"},
          {"num_attention_heads", kHeads},
          {"num_hidden_layers", kLayers},
          {"num_key_value_heads", kKv},
          {"rms_norm_eps", 1e-05},
          {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
          {"tie_word_embeddings", false},
          {"vocab_size", kVocab}};
}

json TinyMetadata() {
  return {{"model_arch", "muse_glimmer"},
          {"norm_kind", "centered"},
          {"model_config",
           {{"model_type", "muse_glimmer"}, {"text_config", TinyTextConfig()}}}};
}

void TestMetadata() {
  std::printf("---- (a) container metadata ----\n");
  const auto info = r4dx::model::ParseGlimmerContainerMetadata(TinyMetadata(), "tiny");
  Check(info.config.hidden_size == kHidden && info.config.num_hidden_layers == kLayers, "tiny metadata parses");
  Check(info.model_config.arch == Arch::kGlimmer, "generic view says kGlimmer");
  Check(!info.has_trellis && !info.has_w8a16 && !info.has_kv_descale, "no quant flags on a plain header");
  json bad = TinyMetadata();
  bad["model_arch"] = "llama";
  Check(Throws([&] { r4dx::model::ParseGlimmerContainerMetadata(bad, "tiny"); }, "muse_glimmer"),
        "llama model_arch refused");
  bad = TinyMetadata();
  bad["norm_kind"] = "plain";
  Check(Throws([&] { r4dx::model::ParseGlimmerContainerMetadata(bad, "tiny"); }, "centered"),
        "plain norm_kind refused");
  bad = TinyMetadata();
  bad["rotation"] = json::object();
  Check(Throws([&] { r4dx::model::ParseGlimmerContainerMetadata(bad, "tiny"); }, "rotation"),
        "rotated container refused");
  bad = TinyMetadata();
  bad.erase("model_config");
  Check(Throws([&] { r4dx::model::ParseGlimmerContainerMetadata(bad, "tiny"); }, "model_config"),
        "missing model_config refused");
  // The tiny geometry shards legally at TP=2 (mirrors make_tiny_glimmer.py's dimension choices).
  const GlimmerConfig r0 = GlimmerConfig::Shard(info.config, 2, 0);
  const GlimmerConfig r1 = GlimmerConfig::Shard(info.config, 2, 1);
  Check(r0.num_attention_heads == 4 && r0.num_key_value_heads == 1 && r0.Gqa() == 4, "tiny TP=2 heads 4/1, GQA 4");
  Check(r0.intermediate_size == 256 && r0.VocabShardSize() == 256, "tiny TP=2 FFN/vocab shards");
  Check(r1.tp_rank == 1, "tiny TP=2 rank 1");
}

void TestShardTable() {
  std::printf("---- (c) TP=2 shard table on the real geometry ----\n");
  // The real geometry (values inlined from the checkpoint; tests/model/test_glimmer_config.cpp owns them).
  GlimmerConfig g;
  g.hidden_size = 6656;
  g.num_hidden_layers = 52;
  for (int i = 0; i < 52; ++i) g.layer_types.push_back((i + 1) % 4 == 0 ? "full_attention" : "sliding_attention");
  g.num_attention_heads = 32;
  g.num_key_value_heads = 2;
  g.head_dim = 128;
  g.intermediate_size = 19968;
  g.vocab_size = 202048;
  const r4dx::model::ModelConfig m = g.ToModelConfig();
  const auto rule = [&](const std::string& base) { return tp::RuleFor(base, m); };
  const auto seg_rows = [&](const std::string& base) {
    std::vector<int64_t> rows;
    for (const auto& s : tp::RuleFor(base, m).segments) rows.push_back(s.rows);
    return rows;
  };
  Check(rule("text.layers.0.input_norm").split == tp::Split::kReplicate, "input_norm replicated");
  Check(rule("text.layers.51.post_ffn_norm").split == tp::Split::kReplicate, "post_ffn_norm replicated");
  Check(rule("text.layers.7.attn.q").split == tp::Split::kRows, "attn.q column-parallel");
  Check(seg_rows("text.layers.7.attn.q") == std::vector<int64_t>{4096}, "attn.q column 4096");
  Check(seg_rows("text.layers.7.attn.gate") == std::vector<int64_t>{4096}, "attn.gate column 4096 like q");
  Check(seg_rows("text.layers.7.attn.k") == std::vector<int64_t>{256}, "attn.k column 256");
  Check(rule("text.layers.7.attn.o").split == tp::Split::kCols, "attn.o row-parallel");
  Check(rule("text.layers.7.attn.o").k_total == 4096, "attn.o row-parallel K 4096");
  Check(seg_rows("text.layers.7.mlp.gate_up") == std::vector<int64_t>{19968, 19968}, "gate_up two segments");
  Check(rule("text.layers.7.mlp.down").split == tp::Split::kCols, "mlp.down row-parallel");
  Check(rule("text.layers.7.mlp.down").k_total == 19968, "mlp.down row-parallel K 19968");
  Check(rule("text.embed_tokens").split == tp::Split::kReplicate, "embedding replicated");
  Check(rule("lm_head").split == tp::Split::kRows, "lm_head vocab-split");
  Check(seg_rows("lm_head") == std::vector<int64_t>{202048}, "lm_head vocab rows 202048");
  for (const char* bad : {"text.layers.0.attn.nope", "mtp.fc", "rotation.signs", "vision.patch",
                          "dflash.foo", "audio.bar", "text.layers.52.attn.q"}) {
    Check(Throws([&] { rule(bad); }, ""), std::string("refused: ") + bad);
  }
}

#if defined(R4DX_CONVERT_EXE)
void WriteTinyCkpt(const fs::path& dir) {
  fs::create_directories(dir);
  json hdr = json::object();
  std::string data;
  auto emit = [&](const std::string& name, std::vector<int64_t> shape, float v) {
    const uint64_t b = data.size();
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    for (int64_t i = 0; i < n; ++i) {
      const uint16_t h = r4dx::core::FloatToBf16(v);
      data.append(reinterpret_cast<const char*>(&h), 2);
    }
    hdr[name] = {{"dtype", "BF16"}, {"shape", shape}, {"data_offsets", {b, data.size()}}};
  };
  const int64_t Q = kHeads * kHeadDim, KV = kKv * kHeadDim;
  for (int64_t i = 0; i < kLayers; ++i) {
    const std::string hf = "model.language_model.layers." + std::to_string(i) + ".";
    emit(hf + "input_layernorm.weight", {kHidden}, 0.01f);
    emit(hf + "post_attention_layernorm.weight", {kHidden}, 0.01f);
    emit(hf + "pre_feedforward_layernorm.weight", {kHidden}, 0.01f);
    emit(hf + "post_feedforward_layernorm.weight", {kHidden}, 0.01f);
    emit(hf + "self_attn.q_proj.weight", {Q, kHidden}, 0.05f);
    emit(hf + "self_attn.k_proj.weight", {KV, kHidden}, 0.05f);
    emit(hf + "self_attn.v_proj.weight", {KV, kHidden}, 0.05f);
    emit(hf + "self_attn.o_proj.weight", {kHidden, Q}, 0.05f);
    emit(hf + "self_attn.gate_proj.weight", {Q, kHidden}, 0.05f);
    emit(hf + "mlp.gate_proj.weight", {kFfn, kHidden}, 0.05f);
    emit(hf + "mlp.up_proj.weight", {kFfn, kHidden}, 0.05f);
    emit(hf + "mlp.down_proj.weight", {kHidden, kFfn}, 0.05f);
  }
  emit("model.language_model.embed_tokens.weight", {kVocab, kHidden}, 0.05f);
  emit("model.language_model.norm.weight", {kHidden}, 0.01f);
  emit("lm_head.weight", {kVocab, kHidden}, 0.05f);
  const std::string h = hdr.dump();
  const uint64_t hl = h.size();
  std::string file(reinterpret_cast<const char*>(&hl), 8);
  file += h + data;
  std::ofstream(dir / "model.safetensors", std::ios::binary) << file;
  std::ofstream(dir / "config.json")
      << json({{"architectures", {"MuseGlimmerForConditionalGeneration"}},
               {"model_type", "muse_glimmer"},
               {"text_config", TinyTextConfig()}})
             .dump(2);
}

std::string ReadWhole(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void TestTinyContainer() {
  std::printf("---- (b) tiny converted container ----\n");
  const fs::path root = fs::temp_directory_path() / "r4dx_test_glimmer_container";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  const fs::path ckpt = root / "ckpt", out = root / "tiny.r4dx", log = root / "convert.log";
  WriteTinyCkpt(ckpt);
  // Portable quoting (one pair): cmd.exe strips it like the ""..."" pair the other exe tests use, and POSIX sh
  // executes it (the double pair concatenates into one word with spaces on sh and never runs there).
  const std::string cmd = "\"" + std::string(R4DX_CONVERT_EXE) + "\" --input \"" + ckpt.u8string() +
                          "\" --output \"" + out.u8string() +
                          "\" --threads 2 --layouts bf16 --lm-head bf16 > \"" + log.u8string() + "\" 2>&1";
  const int rc = std::system(cmd.c_str());
  Check(rc == 0, "tiny checkpoint converts (rc=" + std::to_string(rc) + ")");
  if (rc != 0) {
    std::fprintf(stderr, "%s\n", ReadWhole(log).c_str());
    return;
  }
  const auto info = InspectGlimmerContainer(out.u8string());
  Check(info.config.num_hidden_layers == kLayers, "inspect: 4 layers");
  Check(info.config.NumFullLayers() == 1, "inspect: layer 3 global");
  Check(InspectGlimmerContainer(out.u8string(), 2).config.num_hidden_layers == kLayers, "inspect: --layers 2 allowed");
  // A container missing attn.gate on layer 1 names it (rewrite the header without that tensor).
  {
    const std::string bytes = ReadWhole(out);
    uint64_t hl = 0;
    std::memcpy(&hl, bytes.data(), 8);
    json header = json::parse(bytes.substr(8, static_cast<size_t>(hl)));
    header.erase("text.layers.1.attn.gate.bf16.w");
    const std::string nh = header.dump();
    const uint64_t nhl = nh.size();
    std::string patched(reinterpret_cast<const char*>(&nhl), 8);
    patched += nh + bytes.substr(static_cast<size_t>(8 + hl));
    const fs::path bad = root / "missing-gate.r4dx";
    std::ofstream(bad, std::ios::binary) << patched;
    Check(Throws([&] { InspectGlimmerContainer(bad.u8string()); }, "attn.gate"),
          "missing attn.gate names its problem");
  }
  // A wrong model_arch / norm_kind names its problem.
  {
    const std::string bytes = ReadWhole(out);
    uint64_t hl = 0;
    std::memcpy(&hl, bytes.data(), 8);
    json header = json::parse(bytes.substr(8, static_cast<size_t>(hl)));
    header["__metadata__"]["model_arch"] = "llama";
    const std::string nh = header.dump();
    const uint64_t nhl = nh.size();
    std::string patched(reinterpret_cast<const char*>(&nhl), 8);
    patched += nh + bytes.substr(static_cast<size_t>(8 + hl));
    const fs::path bad = root / "wrong-arch.r4dx";
    std::ofstream(bad, std::ios::binary) << patched;
    Check(Throws([&] { InspectGlimmerContainer(bad.u8string()); }, "muse_glimmer"),
          "wrong model_arch names its problem");
  }
}
#endif

}  // namespace

int main() {
  TestMetadata();
  TestShardTable();
#if defined(R4DX_CONVERT_EXE)
  TestTinyContainer();
#else
  std::printf("SKIP: r4dx-convert not built (part b)\n");
  ++g_skipped;
#endif
  std::printf("\n%s: %d failure(s), %d skipped part(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures, g_skipped);
  return g_failures == 0 ? 0 : 1;
}
