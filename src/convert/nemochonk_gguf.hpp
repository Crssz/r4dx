// r4dx-convert --gguf <nemochonk .gguf> --out <container.r4dx>
//
// Converts a GGUF v3 nemochonk (NemoChonk-Nano-95B-A7B-Preview) checkpoint directly into an
// .r4dx container. Emits __metadata__.model_arch = "nemochonk" and __metadata__.model_config
// matching r4dx::model::NemoChonkConfig::FromModelConfig.
//
// Global tensors:
//   text.embed_tokens                           bf16 [vocab, hidden]
//   text.final_norm                             bf16 [hidden]
//   text.hc_head_read                           fp32 [3]
//   lm_head.{L}                                 [vocab, hidden]
//
// Per block i:
//   text.layers.{i}.attn_norm                   bf16 [hidden]
//   text.layers.{i}.hc_attn_read                fp32 [3]
//   text.layers.{i}.hc_attn_write               fp32 [3]
//   text.layers.{i}.hc_attn_mix                 fp32 [3, 3]
//   If GDP (head_count_kv[i] == 0):
//     gdp.{q,k,v,o,gate,alpha,beta}.{L}
//     gdp.conv1d                                bf16 [channels, conv_kernel]
//     gdp.a, gdp.dt_bias                        fp32 [ssm_n_group]
//     gdp.norm                                  fp32 [ssm_d_inner]
//   If MQA+DSA (head_count_kv[i] == 1):
//     attn.{q,k,v,o}.{L}
//     indexer.q_norm, indexer.q_norm_bias       fp32 [hidden]
//     indexer.k_norm, indexer.k_norm_bias       fp32 [indexer_head_dim]
//     indexer.q_proj.{L}                        [indexer_n_heads * indexer_head_dim, hidden]
//     indexer.k_proj.{L}                        [indexer_head_dim, hidden]
//     indexer.w_proj                            bf16 [indexer_n_heads, hidden]
//   If HasFfn(i):
//     ffn_norm                                  bf16 [hidden]
//     hc_ffn_read, hc_ffn_write                 fp32 [3]
//     hc_ffn_mix                                fp32 [3, 3]
//   If dense FFN:
//     mlp.up.{L}, mlp.down.{L}
//   If MoE:
//     hc_moe_read                               fp32 [3]
//     moe.pre_exp_norm                          bf16 [hidden]
//     moe.router                                fp32 [E, hidden]
//     moe.expert_bias                           fp32 [E]
//     moe.latent_down.{L}, moe.latent_up.{L}
//     moe.routed_norm                           bf16 [moe_latent_size]
//     moe.shared_up.{L}, moe.shared_down.{L}
//     moe.experts.up.{E_L}                      contiguous [E, F, L] (bf16.w or w4a16.{wq,wsz})
//     moe.experts.down.{E_L}                    contiguous [E, L, F] (bf16.w or w4a16.{wq,wsz})
#pragma once

#include <cstdint>
#include <string>

#include "nlohmann/json.hpp"
#include "r4dx_convert/linear_layouts.hpp"
#include "r4dx_convert/quant_search.hpp"

namespace r4dx_convert {

struct NemoChonkGgufOptions {
  std::string gguf_path;
  std::string out_path;
  LayoutSet body_layouts;     // non-expert linears (default w8a16 g128)
  LayoutSet expert_layouts;   // routed experts (default w4a16 g64; bf16 for tiny)
  LayoutSet lm_head_layouts;  // lm_head (default w8a16 g128)
  bool expert_iq3xxs = false; // lossless raw GGUF IQ3_XXS passthrough for experts
  QuantMode quant_mode = QuantMode::kSearch;
  int64_t layers = -1;  // -1 = all layers
  int threads = 0;
  nlohmann::json quant_metadata;
};

void ConvertNemoChonkGguf(const NemoChonkGgufOptions& opts);

}  // namespace r4dx_convert
