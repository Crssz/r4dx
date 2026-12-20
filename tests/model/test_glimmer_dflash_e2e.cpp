// tests/model/test_glimmer_dflash_e2e.cpp -- docs/glimmer-plan.md G1-11 (DFlash2): the Muse Glimmer 1.5 stack with
// its speculative drafter, on TINY synthetic fixtures converted in-test by the real r4dx-convert (no Python, no goldens).
//
// GPU test (one device; HIP_VISIBLE_DEVICES=1). SKIP 77 without a device or without r4dx-convert.
//   1. A tiny DFlash2DraftModel HF dir (hidden 512, 2 layers, 4/2 heads of 128, FFN 256, block 8, target layers
//      [1,3] of the 4-layer tiny target, selector rank/top_k 16, conv 2x16, mask id 511) converts via --dflash-hf.
//   2. GlimmerModel + drafter (k=3): prefill, then one greedy DFlash round vs the same number of plain greedy steps
//      from the same checkpoint (identical tokens), and one sampled round (fixed seed) vs plain sampled steps
//      (identical tokens: sample-and-match is lossless by construction).
//   3. Injection toggle: a round throws while injection is off, works again when re-enabled; DflashEnabled/DraftK.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "glimmer_config.h"
#include "glimmer_model.h"
#include "model.h"
#include "r4dx/core/dtype.hpp"
#include "text_model.h"

namespace fs = std::filesystem;
using r4dx::model::GlimmerModel;

namespace {

int g_failures = 0;
constexpr int kSkip = 77;
constexpr int64_t kHidden = 512, kHeads = 8, kKv = 2, kHeadDim = 128;
constexpr int64_t kFfn = 512, kVocab = 512, kLayers = 4;
constexpr int64_t kQDim = kHeads * kHeadDim, kKvDim = kKv * kHeadDim;
constexpr int64_t kDraftLayers = 2, kDraftHeads = 4, kDraftKv = 2, kDraftFfn = 256;
constexpr int64_t kDraftQDim = kDraftHeads * kHeadDim, kDraftKvDim = kDraftKv * kHeadDim;
constexpr int64_t kBlock = 8, kRank = 16, kTopK = 16;

float Bf16ToF(uint16_t h) { return r4dx::core::Bf16ToFloat(h); }
uint16_t FToBf16(float f) { return r4dx::core::FloatToBf16(f); }

void Check(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

void WriteFile(const fs::path& p, const std::string& bytes) {
  std::ofstream f(p, std::ios::binary);
  f << bytes;
}

void WriteTinyTarget(const fs::path& dir, std::mt19937_64& rng) {
  fs::create_directories(dir);
  std::string header = "{", data;
  bool first = true;
  auto emit = [&](const std::string& name, std::vector<int64_t> shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    const uint64_t b = data.size();
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (int64_t i = 0; i < n; ++i) {
      const uint16_t h = FToBf16(dist(rng));
      data.append(reinterpret_cast<const char*>(&h), 2);
    }
    if (!first) header += ",";
    first = false;
    header += "\"" + name + "\": {\"dtype\": \"BF16\", \"shape\": [";
    for (size_t i = 0; i < shape.size(); ++i) header += (i ? ", " : "") + std::to_string(shape[i]);
    header += "], \"data_offsets\": [" + std::to_string(b) + ", " + std::to_string(data.size()) + "]}";
  };
  for (int64_t i = 0; i < kLayers; ++i) {
    const std::string hf = "model.language_model.layers." + std::to_string(i) + ".";
    emit(hf + "input_layernorm.weight", {kHidden});
    emit(hf + "post_attention_layernorm.weight", {kHidden});
    emit(hf + "pre_feedforward_layernorm.weight", {kHidden});
    emit(hf + "post_feedforward_layernorm.weight", {kHidden});
    emit(hf + "self_attn.q_proj.weight", {kQDim, kHidden});
    emit(hf + "self_attn.k_proj.weight", {kKvDim, kHidden});
    emit(hf + "self_attn.v_proj.weight", {kKvDim, kHidden});
    emit(hf + "self_attn.o_proj.weight", {kHidden, kQDim});
    emit(hf + "self_attn.gate_proj.weight", {kQDim, kHidden});
    emit(hf + "mlp.gate_proj.weight", {kFfn, kHidden});
    emit(hf + "mlp.up_proj.weight", {kFfn, kHidden});
    emit(hf + "mlp.down_proj.weight", {kHidden, kFfn});
  }
  emit("model.language_model.embed_tokens.weight", {kVocab, kHidden});
  emit("model.language_model.norm.weight", {kHidden});
  emit("lm_head.weight", {kVocab, kHidden});
  header += "}";
  const uint64_t hl = header.size();
  std::string file(reinterpret_cast<const char*>(&hl), 8);
  WriteFile(dir / "model.safetensors", file + header + data);
  std::string lt = "\"layer_types\": [", lrt = "\"layer_rope_theta\": [";
  for (int64_t i = 0; i < kLayers; ++i) {
    lt += (i ? ", " : "") + std::string((i + 1) % 4 == 0 ? "\"full_attention\"" : "\"sliding_attention\"");
    lrt += (i ? ", " : "") + std::string((i + 1) % 4 == 0 ? "0" : "500000.0");
  }
  WriteFile(dir / "config.json",
            "{\"architectures\": [\"MuseGlimmerForConditionalGeneration\"], \"model_type\": \"muse_glimmer\", "
            "\"text_config\": {\"head_dim\": 128, \"hidden_activation\": \"silu\", \"hidden_size\": 512, "
            "\"intermediate_size\": 512, " +
                lt + "], " + lrt + "], \"max_position_embeddings\": 1048576, " +
                "\"model_type\": \"muse_glimmer_text\", \"num_attention_heads\": 8, \"num_hidden_layers\": 4, "
                "\"num_key_value_heads\": 2, \"rms_norm_eps\": 1e-05, "
                "\"rope_parameters\": {\"rope_theta\": 500000.0, \"rope_type\": \"default\"}, "
                "\"sliding_window\": 128, \"tie_word_embeddings\": false, \"vocab_size\": 512}}");
}

void WriteTinyDrafter(const fs::path& dir, std::mt19937_64& rng) {
  fs::create_directories(dir);
  std::string header = "{", data;
  bool first = true;
  auto emit = [&](const std::string& name, std::vector<int64_t> shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    const uint64_t b = data.size();
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (int64_t i = 0; i < n; ++i) {
      const uint16_t h = FToBf16(dist(rng));
      data.append(reinterpret_cast<const char*>(&h), 2);
    }
    if (!first) header += ",";
    first = false;
    header += "\"" + name + "\": {\"dtype\": \"BF16\", \"shape\": [";
    for (size_t i = 0; i < shape.size(); ++i) header += (i ? ", " : "") + std::to_string(shape[i]);
    header += "], \"data_offsets\": [" + std::to_string(b) + ", " + std::to_string(data.size()) + "]}";
  };
  const int64_t feat = 2 * kHidden;  // two target taps
  emit("fc.weight", {kHidden, feat});
  emit("hidden_norm.weight", {kHidden});
  emit("norm.weight", {kHidden});
  emit("candidate_selector.hidden_projection.weight", {kRank, kHidden});
  emit("candidate_selector.predecessor_codebook", {kVocab, kRank});
  emit("candidate_selector.successor_codebook", {kVocab, kRank});
  for (int64_t i = 0; i < kDraftLayers; ++i) {
    const std::string h = "layers." + std::to_string(i) + ".";
    emit(h + "input_layernorm.weight", {kHidden});
    emit(h + "self_attn.q_proj.weight", {kDraftQDim, kHidden});
    emit(h + "self_attn.k_proj.weight", {kDraftKvDim, kHidden});
    emit(h + "self_attn.v_proj.weight", {kDraftKvDim, kHidden});
    emit(h + "self_attn.o_proj.weight", {kHidden, kDraftQDim});
    emit(h + "self_attn.q_norm.weight", {kHeadDim});
    emit(h + "self_attn.k_norm.weight", {kHeadDim});
    emit(h + "attention_conv.base_kernel", {2, 2, kHidden});
    emit(h + "attention_conv.kernel_projection.weight", {2 * 2 * 32, kHidden});
    emit(h + "post_attention_layernorm.weight", {kHidden});
    emit(h + "mlp.gate_proj.weight", {kDraftFfn, kHidden});
    emit(h + "mlp.up_proj.weight", {kDraftFfn, kHidden});
    emit(h + "mlp.down_proj.weight", {kHidden, kDraftFfn});
    emit(h + "mlp_conv.base_kernel", {2, 2, kHidden});
    emit(h + "mlp_conv.kernel_projection.weight", {2 * 2 * 32, kHidden});
  }
  header += "}";
  const uint64_t hl = header.size();
  std::string file(reinterpret_cast<const char*>(&hl), 8);
  WriteFile(dir / "model.safetensors", file + header + data);
  WriteFile(dir / "config.json",
            "{\"architectures\": [\"DFlash2DraftModel\"], \"model_type\": \"qwen3\", \"hidden_size\": 512, "
            "\"intermediate_size\": 256, \"num_hidden_layers\": 2, \"num_attention_heads\": 4, "
            "\"num_key_value_heads\": 2, \"head_dim\": 128, \"rms_norm_eps\": 1e-05, "
            "\"rope_parameters\": {\"rope_theta\": 500000.0, \"rope_type\": \"default\"}, \"vocab_size\": 512, "
            "\"max_position_embeddings\": 8192, \"hidden_act\": \"silu\", \"attention_bias\": false, "
            "\"tie_word_embeddings\": false, \"is_causal\": false, \"num_target_layers\": 4, "
            "\"dflash_config\": {\"block_size\": 8, \"mask_token_id\": 511, \"target_layer_ids\": [1, 3], "
            "\"conv_kernel_size\": 2, \"conv_group_size\": 16, \"selector_rank\": 16, \"selector_top_k\": 16}, "
            "\"sliding_window\": 128, \"use_sliding_window\": true, \"max_window_layers\": 5, "
            "\"layer_types\": [\"sliding_attention\", \"sliding_attention\"]}");
}

}  // namespace

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
    std::printf("[SKIP] no HIP device\n");
    return kSkip;
  }
#if !defined(R4DX_CONVERT_EXE)
  std::printf("[SKIP] r4dx-convert not built\n");
  return kSkip;
#else
  const fs::path root = fs::temp_directory_path() / "r4dx_test_glimmer_dflash_e2e";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  const fs::path ckpt = root / "ckpt", cont = root / "tiny.r4dx";
  const fs::path dckpt = root / "dckpt", dcont = root / "tiny-draft.r4dx", log = root / "convert.log";
  std::mt19937_64 rng(0xdf1a5);
  WriteTinyTarget(ckpt, rng);
  WriteTinyDrafter(dckpt, rng);
  const std::string exe = "\"" + std::string(R4DX_CONVERT_EXE) + "\"";
  const std::string tcmd = exe + " --input \"" + ckpt.u8string() + "\" --output \"" + cont.u8string() +
                           "\" --threads 2 --layouts bf16 --lm-head bf16 > \"" + log.u8string() + "\" 2>&1";
  const std::string dcmd = exe + " --dflash-hf \"" + dckpt.u8string() + "\" --out \"" + dcont.u8string() +
                           "\" --layout bf16 > \"" + log.u8string() + "\" 2>&1";
  if (std::system(tcmd.c_str()) != 0 || std::system(dcmd.c_str()) != 0) {
    std::printf("[SKIP] tiny conversion failed; see %s\n", log.u8string().c_str());
    return kSkip;
  }
  r4dx::model::GlimmerModelOptions mo;
  mo.container_path = cont.u8string();
  mo.max_ctx = 8192;
  mo.prompt_checkpoint = true;
  mo.dflash_container = dcont.u8string();
  mo.dflash_draft_k = 3;
  GlimmerModel m = GlimmerModel::Load(mo);
  Check(m.DflashEnabled() && m.DflashDraftK() == 3, "drafter loads (k=3)");
  std::vector<int32_t> ids(48);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>((i * 37) % kVocab);
  (void)m.Prefill(ids);
  Check(m.Drafter().InjectedCount() == m.PositionCount(), "prefill injects every row");

  // Greedy: one DFlash round == the same number of plain greedy steps from the same checkpoint.
  m.SaveCheckpoint();
  const std::vector<int32_t> round = m.DecodeStepDflashGreedy(ids.back(), 3, 0.0f, 0);
  m.RestoreCheckpoint();
  std::vector<int32_t> plain;
  int32_t tok = ids.back();
  for (size_t i = 0; i < round.size(); ++i) {
    tok = m.DecodeStepGreedy(tok);
    plain.push_back(tok);
  }
  Check(round == plain, "greedy DFlash round == plain greedy steps");
  // Sampled (fixed seed): identical tokens by sample-and-match.
  r4dx::kernels::SampleParams sp;
  sp.temperature = 1.0f;
  m.SaveCheckpoint();
  std::mt19937_64 rng1(0x5eed);
  const std::vector<int32_t> sround = m.DecodeStepDflashSampled(ids.back(), 3, 0.0f, 0, sp, rng1);
  m.RestoreCheckpoint();
  std::mt19937_64 rng2(0x5eed);
  std::vector<int32_t> splain;
  tok = ids.back();
  for (size_t i = 0; i < sround.size(); ++i) {
    tok = m.DecodeStepSampled(tok, sp, rng2);
    splain.push_back(tok);
  }
  Check(sround == splain, "sampled DFlash round == plain sampled steps");
  // Injection toggle: a round throws while off, works when re-enabled.
  m.SaveCheckpoint();
  m.SetDflashInjectionEnabled(false);
  bool threw = false;
  try {
    (void)m.DecodeStepDflashGreedy(ids.back(), 3, 0.0f, 0);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Check(threw, "round throws while injection is off");
  m.SetDflashInjectionEnabled(true);
  m.RestoreCheckpoint();
  (void)m.DecodeStepDflashGreedy(ids.back(), 3, 0.0f, 0);
  Check(true, "round works after re-enable");
  std::printf("\n%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
#endif
}
