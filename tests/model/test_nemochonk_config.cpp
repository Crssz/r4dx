#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "arch.h"
#include "nemochonk_config.h"

using r4dx::model::Arch;
using r4dx::model::ArchName;
using r4dx::model::DetectArchFromMetadata;
using r4dx::model::NemoChonkConfig;

namespace {

int g_checks = 0;

void Check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

nlohmann::json RealConfig() {
  nlohmann::json mc;
  mc["model_type"] = "nemochonk";
  mc["architectures"] = nlohmann::json::array({"NemoChonkForCausalLM"});
  mc["hidden_size"] = 3072;
  mc["num_hidden_layers"] = 40;
  mc["vocab_size"] = 262144;
  mc["max_position_embeddings"] = 1048576;
  mc["rms_norm_eps"] = 1e-5;
  mc["layer_norm_eps"] = 1e-6;
  mc["num_streams"] = 3;
  mc["relu_clamp"] = 16.0;
  mc["num_attention_heads"] = 16;
  mc["head_dim"] = 256;
  mc["indexer_n_heads"] = 4;
  mc["indexer_head_dim"] = 128;
  mc["indexer_top_k"] = 2048;
  mc["ssm_n_group"] = 24;
  mc["ssm_d_state"] = 128;
  mc["ssm_d_inner"] = 1536;
  mc["ssm_conv_kernel"] = 4;
  mc["ssm_householder_count"] = 3;
  mc["num_experts"] = 512;
  mc["num_experts_per_tok"] = 10;
  mc["num_shared_experts"] = 1;
  mc["moe_latent_size"] = 768;
  mc["expert_weights_scale"] = 3.16;
  mc["expert_weights_norm"] = true;
  mc["router_bias_space"] = "score";
  mc["bos_token_id"] = 1;
  mc["eos_token_id"] = 2;
  mc["pad_token_id"] = 11;
  mc["head_count_kv"] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
                         0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  mc["feed_forward_length"] = {12288, 12288, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                               0,     0,     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12288, 12288};
  mc["expert_feed_forward_length"] = {0,    0,    0,    4096, 4096, 4096, 0,    4096, 4096, 4096,
                                      4096, 0,    4096, 4096, 4096, 4096, 0,    4096, 4096, 4096,
                                      4096, 0,    4096, 4096, 4096, 4096, 0,    4096, 4096, 4096,
                                      4096, 0,    4096, 4096, 4096, 0,    4096, 4096, 0,    0};
  return mc;
}

}  // namespace

int main() {
  const auto mc = RealConfig();
  const auto c = NemoChonkConfig::FromModelConfig(mc);
  Check(c.hidden_size == 3072 && c.num_hidden_layers == 40, "real dims");
  Check(c.GdpVHeadDim() == 64, "GDP v head dim");
  Check(c.GdpConvChannels() == 16896, "GDP conv channels");
  Check(c.IsRecurrent(0) && c.HasDenseFfn(0) && !c.HasMoe(0), "block 0 GDP+Dense");
  Check(c.IsRecurrent(2) && !c.HasFfn(2), "block 2 GDP-only");
  Check(!c.IsRecurrent(3) && c.HasMoe(3), "block 3 MQA+MoE");
  Check(c.IsRecurrent(4) && c.HasMoe(4), "block 4 GDP+MoE");
  Check(c.IsRecurrent(39) && c.HasDenseFfn(39), "block 39 GDP+Dense");
  Check(!c.router_bias_on_logits, "router_bias_space=score");

  int n_recr = 0, n_attn = 0, n_dense = 0, n_moe = 0;
  for (int i = 0; i < 40; ++i) {
    if (c.IsRecurrent(i)) ++n_recr; else ++n_attn;
    if (c.HasDenseFfn(i)) ++n_dense;
    if (c.HasMoe(i)) ++n_moe;
  }
  Check(n_recr == 32 && n_attn == 8 && n_dense == 4 && n_moe == 28, "real block counts");

  Check(c.ResolveMaxCtx(0) == 32768, "default max_ctx");
  Check(c.ResolveMaxCtx(65536) == 65536, "explicit max_ctx");
  bool threw = false;
  try {
    (void)c.ResolveMaxCtx(1048577);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "max_ctx over limit throws");

  Check(std::string(ArchName(Arch::kNemoChonk)) == "nemochonk", "ArchName");
  Check(DetectArchFromMetadata({{"model_arch", "nemochonk"}}) == Arch::kNemoChonk, "DetectArch model_arch");
  Check(DetectArchFromMetadata({{"model_config", mc}}) == Arch::kNemoChonk, "DetectArch model_config");

  const auto m = c.ToModelConfig();
  Check(m.arch == Arch::kNemoChonk && m.hidden_size == 3072 && m.num_key_value_heads == 1, "ToModelConfig");

  // Reject invalid head_count_kv
  auto bad = mc;
  bad["head_count_kv"][0] = 2;
  threw = false;
  try {
    (void)NemoChonkConfig::FromModelConfig(bad);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Check(threw, "reject head_count_kv=2");

  // Reject both dense and MoE on same layer
  bad = mc;
  bad["expert_feed_forward_length"][0] = 4096;
  threw = false;
  try {
    (void)NemoChonkConfig::FromModelConfig(bad);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Check(threw, "reject dense+MoE on same layer");

  std::cout << "test_nemochonk_config: PASS (" << g_checks << " checks)\n";
  return 0;
}
