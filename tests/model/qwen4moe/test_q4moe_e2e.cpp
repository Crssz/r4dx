// Mini 4-layer qwen4_moe E2E test (kept in a separate TU from moe_block.h / qsa.h because qwen4moe_weights.h and
// those low-level headers define structs named MoeWeights / QsaWeights in r4dx::model::qwen4moe).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "arch.h"
#include "nlohmann/json.hpp"
#include "q4moe_test_util.h"
#include "qwen4moe_container.h"
#include "qwen4moe_model.h"
#include "r4dx/model/qwen4moe/ngram_sidecar.h"

namespace fs = std::filesystem;
using nlohmann::json;

namespace r4dx::test_q4moe {

void RunMiniQwen4MoeE2E(const fs::path& dir, int& failures) {
  using namespace r4dx::model;
  using namespace r4dx::model::qwen4moe;
  auto CheckHere = [&](bool ok, const std::string& what) { Check(failures, ok, what); };

  std::printf("\n== TestMiniQwen4MoeE2E ==\n");
  constexpr int64_t H = 2048, L = 4, V = 512, Hq = 16, Hkv = 2, HD = 256;
  constexpr int64_t E = 16, K = 8, I = 512, SI = 512, HC = 4, LR = 256, W = HC * H;
  constexpr int64_t Lkh = 16, Lvh = 32, Lkd = 128, Lvd = 128, Conv = 4;
  constexpr int64_t Ih = 4, Ikv = 1, Ihd = 128, PleDim = 2048;

  const SidecarInfo sc = WriteTestSidecar256(dir / "e2e_256.r4dx-ngram", /*rows=*/128, /*eos=*/248044);
  const json mc = {
      {"architectures", {"Qwen4MoeForConditionalGeneration"}},
      {"model_type", "qwen4_moe"},
      {"tie_word_embeddings", false},
      {"text_config",
       {{"model_type", "qwen4_moe_text"},
        {"hidden_size", H},
        {"num_hidden_layers", L},
        {"vocab_size", V},
        {"rms_norm_eps", 1e-6},
        {"layer_types", {"linear_attention", "linear_attention", "linear_attention", "full_attention"}},
        {"num_attention_heads", Hq},
        {"num_key_value_heads", Hkv},
        {"head_dim", HD},
        {"num_experts", E},
        {"num_experts_per_tok", K},
        {"moe_intermediate_size", I},
        {"shared_expert_intermediate_size", SI},
        {"hc_count", HC},
        {"hc_lowrank", LR},
        {"linear_num_key_heads", Lkh},
        {"linear_num_value_heads", Lvh},
        {"linear_key_head_dim", Lkd},
        {"linear_value_head_dim", Lvd},
        {"linear_conv_kernel_dim", Conv},
        {"indexer_n_heads", Ih},
        {"indexer_kv_heads", Ikv},
        {"indexer_head_dim", Ihd},
        {"indexer_budget", 64},
        {"indexer_compress_ratio", 4},
        {"output_gate_type", "sigmoid"},
        {"partial_rotary_factor", 0.25},
        {"rope_parameters", {{"rope_type", "default"}, {"rope_theta", 1e7}, {"partial_rotary_factor", 0.25},
                             {"mrope_section", {11, 11, 10}}, {"mrope_interleaved", true}}},
        {"ple_layer_ids", {2}},
        {"ple_embed_dim", PleDim},
        {"ple_conv_kernel_size", 4},
        {"ngram_size", 3},
        {"heads_per_ngram", 8},
        {"ngram_vocab_size_base", 8},
        {"make_ngram_vocab_size_divisible_by", 8},
        {"split_ngram_parts", 1},
        {"eos_token_id", 248044},
        {"max_position_embeddings", 1048576},
        {"tie_word_embeddings", false}}},
  };
  const NgramSidecarHeader nh = NgramSidecar::Open(sc.path).header();
  json sc_meta = {
      {"path", sc.path.string()},
      {"sha256", sc.sha_hex},
      {"rows", sc.rows},
      {"row_bytes", 256},
      {"version", 1},
      {"heads", 16},
      {"head_dim", 128},
      {"ngram_size", 3},
      {"heads_per_ngram", 8},
      {"eos_token_id", 248044},
      {"seed", 1234},
      {"padded_rows", sc.rows},
      {"multipliers", std::vector<int64_t>(nh.multipliers.begin(), nh.multipliers.end())},
      {"head_offsets", std::vector<uint64_t>(nh.head_offsets.begin(), nh.head_offsets.end())},
      {"head_primes", std::vector<uint64_t>(nh.head_primes.begin(), nh.head_primes.end())},
  };
  const json metadata = {
      {"r4dx_format_version", "1"},
      {"model_id", "Qwen/Qwen4-35B-A3B-mini"},
      {"model_arch", "qwen4_moe"},
      {"model_config", mc},
      {"ngram_sidecar", sc_meta},
  };

  struct TensorBlob {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<TensorBlob> blobs;
  std::mt19937 rng(42);
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> dims, float sd = 0.02f) {
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    auto v = RandBf16(n, rng, sd);
    std::vector<uint8_t> b(n * 2);
    std::memcpy(b.data(), v.data(), b.size());
    dims.push_back(2);
    blobs.push_back({name, std::move(dims), std::move(b)});
  };
  auto add_f32 = [&](const std::string& name, std::vector<int64_t> dims, float val) {
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    std::vector<float> v(n, val);
    std::vector<uint8_t> b(n * 4);
    std::memcpy(b.data(), v.data(), b.size());
    dims.push_back(4);
    blobs.push_back({name, std::move(dims), std::move(b)});
  };

  add_bf16("text.embed_tokens", {V, H}, 0.05f);
  add_bf16("text.hc_final.norm", {W}, 0.05f);
  add_bf16("text.hc_final.down", {LR, W});
  add_bf16("text.hc_final.up", {W, LR});
  add_bf16("lm_head.bf16.w", {V, H});

  for (int64_t i = 0; i < L; ++i) {
    const std::string p = "text.layers." + std::to_string(i) + ".";
    for (const char* blk : {"attn", "mlp"}) {
      const std::string hb = p + "hc." + blk + ".";
      add_bf16(hb + "norm", {W});
      add_bf16(hb + "down", {LR, W});
      add_bf16(hb + "up", {W, LR});
      add_bf16(hb + "inject", {HC, W});
    }
    if (i == 3) {
      add_bf16(p + "attn.qg.bf16.w", {2 * Hq * HD, H});
      add_bf16(p + "attn.k.bf16.w", {Hkv * HD, H});
      add_bf16(p + "attn.v.bf16.w", {Hkv * HD, H});
      add_bf16(p + "attn.o.bf16.w", {H, Hq * HD});
      add_bf16(p + "attn.q_norm", {HD});
      add_bf16(p + "attn.k_norm", {HD});
      add_f32(p + "attn.k_descale", {Hkv}, 1.0f);
      add_f32(p + "attn.v_descale", {Hkv}, 1.0f);
      add_bf16(p + "attn.indexer.qk", {(Ih + Ikv) * Ihd, H});
      add_bf16(p + "attn.indexer.q_norm", {Ihd});
      add_bf16(p + "attn.indexer.k_norm", {Ihd});
    } else {
      const int64_t qkv = 2 * Lkh * Lkd + Lvh * Lvd, z = Lvh * Lvd;
      add_bf16(p + "gdn.in_proj_qkv.bf16.w", {qkv, H});
      add_bf16(p + "gdn.in_proj_z.bf16.w", {z, H});
      add_bf16(p + "gdn.in_proj_a", {Lvh, H});
      add_bf16(p + "gdn.in_proj_b", {Lvh, H});
      add_bf16(p + "gdn.conv1d_weight", {qkv, 1, Conv});
      add_f32(p + "gdn.A_log", {Lvh}, -1.0f);
      add_f32(p + "gdn.dt_bias", {Lvh}, 0.1f);
      add_bf16(p + "gdn.norm_weight", {Lvd});
      add_bf16(p + "gdn.out_proj.bf16.w", {H, z});
    }
    if (i == 1) {
      add_bf16(p + "ple.key_proj", {W, PleDim});
      add_bf16(p + "ple.value_proj", {H, PleDim});
      add_bf16(p + "ple.norm_key", {W});
      add_bf16(p + "ple.norm_query", {W});
      add_bf16(p + "ple.norm_conv", {W});
      add_bf16(p + "ple.conv1d", {W, 1, 4});
    }
    add_bf16(p + "moe.router", {E, H});
    add_bf16(p + "moe.shared_gate", {1, H});
    add_bf16(p + "moe.shared.gate.bf16.w", {SI, H});
    add_bf16(p + "moe.shared.up.bf16.w", {SI, H});
    add_bf16(p + "moe.shared.down.bf16.w", {H, SI});
    for (int64_t e = 0; e < E; ++e) {
      add_bf16(p + "moe.experts." + std::to_string(e) + ".gate_up.bf16.w", {2 * I, H});
      add_bf16(p + "moe.experts." + std::to_string(e) + ".down.bf16.w", {H, I});
    }
  }

  const fs::path r4dx_path = dir / "mini_q4moe.r4dx";
  {
    json hdr = json::object();
    hdr["__metadata__"] = metadata;
    uint64_t off = 0;
    for (const auto& tb : blobs) {
      hdr[tb.name] = {{"dtype", "U8"}, {"shape", tb.shape}, {"data_offsets", {off, off + tb.bytes.size()}}};
      off += tb.bytes.size();
    }
    const std::string hs = hdr.dump();
    const uint64_t hlen = hs.size();
    std::ofstream f(r4dx_path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hs.data(), static_cast<std::streamsize>(hlen));
    for (const auto& tb : blobs) f.write(reinterpret_cast<const char*>(tb.bytes.data()), static_cast<std::streamsize>(tb.bytes.size()));
  }

  CheckHere(DetectArch(r4dx_path.string()) == Arch::kQwen4Moe, "E2E container DetectArch == kQwen4Moe");
  CheckHere(ContainerModelArchName(r4dx_path.string()) == "qwen4_moe", "E2E ContainerModelArchName == qwen4_moe");

  Qwen4MoeModelOptions mo;
  mo.container_path = r4dx_path.string();
  mo.layout = Layout::kBf16;
  mo.lm_head_layout = Layout::kBf16;
  mo.max_ctx = 128;
  mo.devices = {0, 0};  // single visible device (HIP_VISIBLE_DEVICES=1)
  mo.prompt_checkpoint = true;

  auto m1 = Qwen4MoeModel::Load(mo);
  CheckHere(m1->NumStages() == 1 && m1->GenericConfig().hidden_size == H, "E2E 1-stage load succeeds");

  const std::vector<int32_t> prompt = {1, 5, 19, 42, 7, 3, 88, 12};
  const std::vector<float> p1 = m1->Prefill(prompt);
  CheckHere(p1.size() == static_cast<size_t>(V) &&
                std::all_of(p1.begin(), p1.end(), [](float x) { return std::isfinite(x); }),
            "E2E Prefill produces finite logits");
  m1->SaveCheckpoint();
  const std::vector<float> d1 = m1->DecodeStep(17);
  const int32_t g1 = m1->DecodeStepGreedy(23);
  CheckHere(d1.size() == static_cast<size_t>(V) && std::isfinite(d1[0]), "E2E DecodeStep produces finite logits");

  m1->RestoreCheckpoint();
  const std::vector<float> d1_re = m1->DecodeStep(17);
  CheckHere(d1 == d1_re, "E2E SaveCheckpoint/RestoreCheckpoint produces bit-identical decode logits");
  CheckHere(g1 >= 0 && g1 < V, "E2E DecodeStepGreedy returns valid token id");

  mo.split = 2;
  auto m2 = Qwen4MoeModel::Load(mo);
  CheckHere(m2->NumStages() == 2 && m2->SplitLayer() == 2, "E2E 2-stage emulated load succeeds");
  const std::vector<float> p2 = m2->Prefill(prompt);
  const std::vector<float> d2 = m2->DecodeStep(17);
  CheckHere(p1 == p2 && d1 == d2, "E2E 1-stage vs 2-stage emulated logits are bit-identical");
}

}  // namespace r4dx::test_q4moe
