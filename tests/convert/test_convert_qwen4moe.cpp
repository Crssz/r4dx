// tests/convert/test_convert_qwen4moe.cpp -- CPU-only test for qwen4_moe (Qwen/Qwen4-35B-A3B) converter
// layout, fused 3-D MoE expert virtual slicing, head_dim=128 / row_bytes=256 sidecar validation, and
// end-to-end r4dx-convert execution (bf16 + w4a16).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "qwen4moe_layout.hpp"
#include "r4dx_convert/safetensors_reader.hpp"
#include "r4dx_convert/sha256.hpp"

namespace fs = std::filesystem;
namespace qw = r4dx_convert::qwen4moe;
using nlohmann::json;
using r4dx_convert::SafetensorsReader;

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

uint16_t ToBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

struct TempDir {
  fs::path p;
  explicit TempDir(const std::string& tag) {
    p = fs::temp_directory_path() / ("r4dx_q4moe_cv_" + tag);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(p, ec);
  }
};

struct RawTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void WriteSafetensors(const fs::path& path, const std::vector<RawTensor>& tensors, const json& meta = json::object()) {
  json header = json::object();
  if (!meta.empty()) header["__metadata__"] = meta;
  uint64_t offset = 0;
  for (const auto& t : tensors) {
    header[t.name] = {
        {"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {offset, offset + t.bytes.size()}}};
    offset += t.bytes.size();
  }
  const std::string hdr = header.dump();
  const uint64_t hlen = hdr.size();
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hdr.data(), static_cast<std::streamsize>(hlen));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
  }
}

std::string WriteSidecar256(const fs::path& path, uint64_t rows, int64_t eos_id) {
  constexpr size_t kHeaderBytes = 4096;
  constexpr uint32_t kHeadDim = 128;
  constexpr uint32_t kRowBytes = kHeadDim * 2;
  std::vector<uint8_t> body(rows * kRowBytes);
  for (size_t i = 0; i < body.size(); ++i) body[i] = static_cast<uint8_t>((i * 131 + 7) & 0xFFu);
  const std::string sha_hex = r4dx_convert::Sha256Hex(std::string(reinterpret_cast<const char*>(body.data()), body.size()));
  uint8_t sha_bytes[32]{};
  auto hex_nibble = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    return static_cast<uint8_t>(10 + (c - 'a'));
  };
  for (int i = 0; i < 32; ++i) {
    sha_bytes[i] = static_cast<uint8_t>((hex_nibble(sha_hex[2 * i]) << 4) | hex_nibble(sha_hex[2 * i + 1]));
  }

  std::vector<uint8_t> hdr(kHeaderBytes, 0);
  size_t off = 0;
  auto put = [&](const void* p, size_t n) {
    std::memcpy(hdr.data() + off, p, n);
    off += n;
  };
  auto put32 = [&](uint32_t v) { put(&v, 4); };
  auto put64 = [&](uint64_t v) { put(&v, 8); };
  auto puti64 = [&](int64_t v) { put(&v, 8); };

  put("R4DXNGRM", 8);
  put32(1);          // version
  put64(rows);       // rows
  put32(kRowBytes);  // row_bytes (256)
  put32(16);         // heads
  put32(kHeadDim);   // head_dim (128)
  put32(3);          // ngram_size
  put32(8);          // heads_per_ngram
  puti64(eos_id);
  put64(1234);
  for (int i = 0; i < 3; ++i) puti64(101 + i * 2);
  const uint64_t per_head = rows / 16;
  for (int i = 0; i < 16; ++i) put64(static_cast<uint64_t>(i) * per_head);
  for (int i = 0; i < 16; ++i) put64(per_head);
  put64(rows);  // padded_rows
  put(sha_bytes, 32);

  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  f.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
  return sha_hex;
}

json MiniQwen4MoeConfig() {
  return {
      {"architectures", {"Qwen4MoeForConditionalGeneration"}},
      {"model_type", "qwen4_moe"},
      {"tie_word_embeddings", false},
      {"text_config",
       {{"model_type", "qwen4_moe_text"},
        {"hidden_size", 256},
        {"num_hidden_layers", 4},
        {"vocab_size", 512},
        {"rms_norm_eps", 1e-6},
        {"layer_types", {"linear_attention", "linear_attention", "linear_attention", "full_attention"}},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 2},
        {"head_dim", 256},
        {"num_experts", 4},
        {"num_experts_per_tok", 2},
        {"moe_intermediate_size", 128},
        {"shared_expert_intermediate_size", 128},
        {"hc_count", 4},
        {"hc_lowrank", 256},
        {"linear_num_key_heads", 4},
        {"linear_num_value_heads", 8},
        {"linear_key_head_dim", 128},
        {"linear_value_head_dim", 128},
        {"linear_conv_kernel_dim", 4},
        {"indexer_n_heads", 4},
        {"indexer_kv_heads", 1},
        {"indexer_head_dim", 128},
        {"indexer_budget", 64},
        {"indexer_compress_ratio", 4},
        {"ple_layer_ids", {2}},
        {"ple_embed_dim", 2048},
        {"ple_conv_kernel_size", 4},
        {"ngram_size", 3},
        {"heads_per_ngram", 8},
        {"ngram_vocab_size_base", 100},
        {"make_ngram_vocab_size_divisible_by", 16},
        {"split_ngram_parts", 2},
        {"eos_token_id", 248044},
        {"max_position_embeddings", 1048576},
        {"tie_word_embeddings", false}}},
  };
}

std::vector<uint8_t> MakeBf16Bytes(size_t count, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<uint8_t> out(count * 2);
  for (size_t i = 0; i < count; ++i) {
    const uint16_t v = ToBf16(nd(rng));
    std::memcpy(out.data() + i * 2, &v, 2);
  }
  return out;
}

}  // namespace

int main() {
  TempDir tmp("all");
  const json cfg = MiniQwen4MoeConfig();
  const qw::TextShape shape = qw::ParseTextConfig(cfg);
  const fs::path sidecar = tmp.p / "mini_q4moe.r4dx-ngram";
  const std::string sha = WriteSidecar256(sidecar, /*rows=*/512, /*eos_id=*/248044);

  const qw::NgramSidecar sc = qw::ReadNgramSidecar(sidecar.string(), shape, cfg);
  Check(sc.row_bytes == 256 && sc.head_dim == 128 && sc.rows == 512 && sc.sha256 == sha,
        "ReadNgramSidecar reads 128-dim (256-byte row) qwen4_moe sidecar");

#if defined(R4DX_CONVERT_EXE)
  const fs::path ckpt = tmp.p / "hf_ckpt";
  fs::create_directories(ckpt);
  {
    std::ofstream f(ckpt / "config.json", std::ios::binary | std::ios::trunc);
    f << cfg.dump(2);
  }

  std::mt19937 rng(2026);
  std::vector<RawTensor> tensors;
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> sh) {
    int64_t n = 1;
    for (int64_t d : sh) n *= d;
    tensors.push_back({name, "BF16", std::move(sh), MakeBf16Bytes(static_cast<size_t>(n), rng)});
  };

  const int64_t H = shape.hidden, W = shape.StreamWidth();
  const std::string P = "model.language_model.";
  add_bf16(P + "embed_tokens.weight", {shape.vocab, H});
  add_bf16(P + "hyper_connection_mixer.hc_norm.weight", {W});
  add_bf16(P + "hyper_connection_mixer.input_mix_weight_down.weight", {shape.hc_lowrank, W});
  add_bf16(P + "hyper_connection_mixer.input_mix_weight_up.weight", {W, shape.hc_lowrank});
  add_bf16("lm_head.weight", {shape.vocab, H});

  for (int i = 0; i < shape.layers_total; ++i) {
    const std::string hf = P + "layers." + std::to_string(i) + ".";
    for (const char* blk : {"attn", "mlp"}) {
      const std::string h = hf + blk + "_hyper_connection.";
      add_bf16(h + "hc_norm.weight", {W});
      add_bf16(h + "input_mix_weight_down.weight", {shape.hc_lowrank, W});
      add_bf16(h + "input_mix_weight_up.weight", {W, shape.hc_lowrank});
      add_bf16(h + "block_inject_weight.weight", {shape.hc_count, W});
    }
    if (shape.IsFull(i)) {
      const int64_t qrows = static_cast<int64_t>(shape.heads) * shape.head_dim;
      const int64_t kvrows = static_cast<int64_t>(shape.kv_heads) * shape.head_dim;
      add_bf16(hf + "self_attn.q_proj.weight", {2 * qrows, H});
      add_bf16(hf + "self_attn.k_proj.weight", {kvrows, H});
      add_bf16(hf + "self_attn.v_proj.weight", {kvrows, H});
      add_bf16(hf + "self_attn.o_proj.weight", {H, qrows});
      add_bf16(hf + "self_attn.q_norm.weight", {shape.head_dim});
      add_bf16(hf + "self_attn.k_norm.weight", {shape.head_dim});
      add_bf16(hf + "self_attn.indexer.index_qk_proj.weight",
               {static_cast<int64_t>(shape.indexer_heads + shape.indexer_kv_heads) * shape.indexer_head_dim, H});
      add_bf16(hf + "self_attn.indexer.q_layernorm.weight", {shape.indexer_head_dim});
      add_bf16(hf + "self_attn.indexer.k_layernorm.weight", {shape.indexer_head_dim});
    } else {
      const int64_t qkv = shape.QkvRows(), z = static_cast<int64_t>(shape.linear_value_heads) * shape.linear_value_dim;
      add_bf16(hf + "linear_attn.in_proj_qkv.weight", {qkv, H});
      add_bf16(hf + "linear_attn.in_proj_z.weight", {z, H});
      add_bf16(hf + "linear_attn.in_proj_b.weight", {shape.linear_value_heads, H});
      add_bf16(hf + "linear_attn.in_proj_a.weight", {shape.linear_value_heads, H});
      add_bf16(hf + "linear_attn.conv1d.weight", {qkv, 1, shape.conv_kernel});
      add_bf16(hf + "linear_attn.A_log", {shape.linear_value_heads});
      add_bf16(hf + "linear_attn.dt_bias", {shape.linear_value_heads});
      add_bf16(hf + "linear_attn.norm.weight", {shape.linear_value_dim});
      add_bf16(hf + "linear_attn.out_proj.weight", {H, z});
    }
    if (shape.HasPle(i)) {
      const std::string h = hf + "ple.";
      add_bf16(h + "key_proj.weight", {W, shape.ple_embed_dim});
      add_bf16(h + "value_proj.weight", {H, shape.ple_embed_dim});
      add_bf16(h + "norm_key.weight", {W});
      add_bf16(h + "norm_query.weight", {W});
      add_bf16(h + "norm_conv.weight", {W});
      add_bf16(h + "conv1d.weight", {W, 1, shape.ple_conv_kernel});
      add_bf16(h + "ple_embedding.ngram_embedding.shard_0.weight", {256, 128});
    }
    add_bf16(hf + "mlp.gate.weight", {shape.num_experts, H});
    add_bf16(hf + "mlp.shared_expert.gate_proj.weight", {shape.shared_inter, H});
    add_bf16(hf + "mlp.shared_expert.up_proj.weight", {shape.shared_inter, H});
    add_bf16(hf + "mlp.shared_expert.down_proj.weight", {H, shape.shared_inter});
    add_bf16(hf + "mlp.shared_expert_gate.weight", {1, H});
    // Fused 3-D expert tensors as shipped in Qwen/Qwen4-35B-A3B
    add_bf16(hf + "mlp.experts.gate_up_proj", {shape.num_experts, 2 * shape.moe_inter, H});
    add_bf16(hf + "mlp.experts.down_proj", {shape.num_experts, H, shape.moe_inter});
  }
  add_bf16("model.visual.dummy.weight", {4, 4});

  WriteSafetensors(ckpt / "model.safetensors", tensors);

  const fs::path out_bf16 = tmp.p / "out_bf16.r4dx";
  const fs::path out_w4 = tmp.p / "out_w4a16.r4dx";
  const fs::path log = tmp.p / "convert.log";
  auto run = [&](const std::string& args) {
    const std::string cmd =
        "\"\"" + std::string(R4DX_CONVERT_EXE) + "\" " + args + " > \"" + log.u8string() + "\" 2>&1\"";
    return std::system(cmd.c_str());
  };

  const std::string common = "--input \"" + ckpt.generic_string() + "\" --ngram-sidecar \"" +
                             sidecar.generic_string() + "\" --threads 2 ";
  Check(run(common + "--layouts bf16 --lm-head bf16 --output \"" + out_bf16.generic_string() + "\"") == 0,
        "r4dx-convert bf16 succeeds on fused 3-D qwen4_moe");
  Check(run(common + "--layouts w4a16 --no-bf16 --lm-head w4a16 --output \"" + out_w4.generic_string() + "\"") == 0,
        "r4dx-convert w4a16 succeeds on fused 3-D qwen4_moe");

  {
    SafetensorsReader r(out_bf16.wstring());
    const json hdr = json::parse(r.HeaderJson());
    const json& md = hdr.at("__metadata__");
    Check(md.value("model_arch", std::string()) == "qwen4_moe", "converted container model_arch is qwen4_moe");
    Check(md.at("ngram_sidecar").at("row_bytes") == 256 && md.at("ngram_sidecar").at("head_dim") == 128,
          "converted container ngram_sidecar records row_bytes=256, head_dim=128");
    // Verify fused 3-D gate_up_proj slice bytes match expert 2's gate then up rows in container
    const auto it = std::find_if(tensors.begin(), tensors.end(),
                                 [](const RawTensor& t) { return t.name == "model.language_model.layers.0.mlp.experts.gate_up_proj"; });
    Check(it != tensors.end(), "source fused gate_up_proj located");
    if (it != tensors.end()) {
      const size_t expert_bytes = static_cast<size_t>(2 * shape.moe_inter * H) * 2;
      const uint8_t* got = r.Data("text.layers.0.moe.experts.2.gate_up.bf16.w");
      Check(std::memcmp(got, it->bytes.data() + 2 * expert_bytes, expert_bytes) == 0,
            "fused gate_up_proj slice matches converted expert 2 bytes");
    }
  }
  {
    SafetensorsReader r(out_w4.wstring());
    Check(r.Has("text.layers.3.attn.qg.w4a16.wq") && !r.Has("text.layers.3.attn.qg.bf16.w"),
          "w4a16 --no-bf16 emits w4a16 without bf16 companion");
    Check(r.Has("text.layers.0.moe.experts.3.gate_up.w4a16.wq") && r.Has("text.layers.0.moe.experts.3.down.w4a16.wq"),
          "w4a16 converts fused 3-D experts");
  }
#endif

  if (g_failures != 0) {
    std::fprintf(stderr, "test_convert_qwen4moe: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_convert_qwen4moe: all checks passed\n");
  return 0;
}
