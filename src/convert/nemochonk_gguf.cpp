#include "nemochonk_gguf.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4dx/core/dtype.hpp"
#include "r4dx_convert/container_writer.hpp"
#include "r4dx_convert/gguf_reader.hpp"
#include "r4dx_convert/linear_layouts.hpp"
#include "r4dx_convert/quant_int4.hpp"
#include "r4dx_convert/quant_search.hpp"
#include "r4dx_convert/tensor_codec.hpp"

namespace r4dx_convert {

namespace {

struct NemoChonkGgufMeta {
  int64_t hidden = 0;
  int64_t layers = 0;
  int64_t vocab_size = 0;
  int64_t max_ctx = 1048576;
  double rms_norm_eps = 1e-5;
  double layer_norm_eps = 1e-6;
  int64_t num_streams = 3;
  double relu_clamp = 16.0;

  int64_t heads = 16;
  int64_t head_dim = 256;
  int64_t indexer_n_heads = 4;
  int64_t indexer_head_dim = 128;
  int64_t indexer_top_k = 2048;

  int64_t ssm_n_group = 24;
  int64_t ssm_d_state = 128;
  int64_t ssm_d_inner = 1536;
  int64_t ssm_conv_kernel = 4;
  int64_t ssm_householder_count = 3;
  double ssm_decay_min = 0.0;

  int64_t num_experts = 512;
  int64_t num_experts_per_tok = 10;
  int64_t num_shared_experts = 1;
  int64_t moe_latent_size = 768;
  double expert_weights_scale = 3.16;
  bool expert_weights_norm = true;
  std::string router_bias_space = "score";

  std::vector<int64_t> head_count_kv;
  std::vector<int64_t> feed_forward_length;
  std::vector<int64_t> expert_feed_forward_length;

  int64_t bos_token_id = 1;
  int64_t eos_token_id = 2;
  int64_t pad_token_id = 11;
};

std::vector<int64_t> GetIntOrArr(const GgufReader& gguf, const std::string& key, int64_t n) {
  const auto& kv = gguf.Kv(key);
  if (kv.type == GgufValueType::kArray) {
    auto arr = kv.AsIntArray();
    if (static_cast<int64_t>(arr.size()) != n) {
      throw std::runtime_error("r4dx-convert --gguf: key '" + key + "' length mismatch");
    }
    return arr;
  }
  return std::vector<int64_t>(static_cast<size_t>(n), kv.AsInt());
}

NemoChonkGgufMeta ReadNemoChonkMeta(const GgufReader& gguf) {
  const std::string arch = gguf.GetString("general.architecture");
  if (arch != "nemochonk") {
    throw std::runtime_error("r4dx-convert --gguf: expected general.architecture == 'nemochonk', got '" + arch + "'");
  }
  NemoChonkGgufMeta m;
  m.hidden = gguf.GetInt("nemochonk.embedding_length");
  m.layers = gguf.GetInt("nemochonk.block_count");
  m.max_ctx = gguf.GetInt("nemochonk.context_length");
  m.rms_norm_eps = gguf.GetFloat("nemochonk.attention.layer_norm_rms_epsilon");
  m.layer_norm_eps = gguf.GetFloat("nemochonk.attention.layer_norm_epsilon");
  m.num_streams = gguf.GetInt("nemochonk.hyper_connection.count");
  m.heads = gguf.GetInt("nemochonk.attention.head_count");
  m.head_dim = gguf.GetInt("nemochonk.attention.key_length");
  m.indexer_n_heads = gguf.GetInt("nemochonk.attention.indexer.head_count");
  m.indexer_head_dim = gguf.GetInt("nemochonk.attention.indexer.key_length");
  m.indexer_top_k = gguf.GetInt("nemochonk.attention.indexer.top_k");

  m.ssm_n_group = gguf.GetInt("nemochonk.ssm.group_count");
  m.ssm_d_state = gguf.GetInt("nemochonk.ssm.state_size");
  m.ssm_d_inner = gguf.GetInt("nemochonk.ssm.inner_size");
  m.ssm_conv_kernel = gguf.GetInt("nemochonk.ssm.conv_kernel");
  if (gguf.HasKey("nemochonk.ssm.decay_min")) m.ssm_decay_min = gguf.GetFloat("nemochonk.ssm.decay_min");

  m.num_experts = gguf.GetInt("nemochonk.expert_count");
  m.num_experts_per_tok = gguf.GetInt("nemochonk.expert_used_count");
  m.num_shared_experts = gguf.GetInt("nemochonk.expert_shared_count");
  m.moe_latent_size = gguf.GetInt("nemochonk.moe_latent_size");
  m.expert_weights_scale = gguf.GetFloat("nemochonk.expert_weights_scale");
  m.expert_weights_norm = gguf.GetBool("nemochonk.expert_weights_norm");
  m.router_bias_space = gguf.GetString("nemochonk.router_bias_space");

  m.head_count_kv = GetIntOrArr(gguf, "nemochonk.attention.head_count_kv", m.layers);
  m.feed_forward_length = GetIntOrArr(gguf, "nemochonk.feed_forward_length", m.layers);
  m.expert_feed_forward_length = GetIntOrArr(gguf, "nemochonk.expert_feed_forward_length", m.layers);

  const auto& emb = gguf.TensorInfo("token_embd.weight");
  if (emb.ne.size() < 2 || emb.ne[0] != m.hidden) {
    throw std::runtime_error("r4dx-convert --gguf: unexpected token_embd.weight shape");
  }
  for (size_t d = 2; d < emb.ne.size(); ++d) {
    if (emb.ne[d] != 1) throw std::runtime_error("r4dx-convert --gguf: unexpected token_embd.weight trailing dim");
  }
  m.vocab_size = emb.ne[1];
  if (gguf.HasKey("tokenizer.ggml.bos_token_id")) m.bos_token_id = gguf.GetInt("tokenizer.ggml.bos_token_id");
  if (gguf.HasKey("tokenizer.ggml.eos_token_id")) m.eos_token_id = gguf.GetInt("tokenizer.ggml.eos_token_id");
  if (gguf.HasKey("tokenizer.ggml.padding_token_id")) m.pad_token_id = gguf.GetInt("tokenizer.ggml.padding_token_id");
  return m;
}

nlohmann::json BuildNemoChonkModelConfig(const NemoChonkGgufMeta& m, int64_t n_layers) {
  nlohmann::json mc;
  mc["model_type"] = "nemochonk";
  mc["architectures"] = nlohmann::json::array({"NemoChonkForCausalLM"});
  mc["hidden_size"] = m.hidden;
  mc["num_hidden_layers"] = n_layers;
  mc["vocab_size"] = m.vocab_size;
  mc["max_position_embeddings"] = m.max_ctx;
  mc["rms_norm_eps"] = m.rms_norm_eps;
  mc["layer_norm_eps"] = m.layer_norm_eps;
  mc["num_streams"] = m.num_streams;
  mc["relu_clamp"] = m.relu_clamp;
  mc["num_attention_heads"] = m.heads;
  mc["head_dim"] = m.head_dim;
  mc["indexer_n_heads"] = m.indexer_n_heads;
  mc["indexer_head_dim"] = m.indexer_head_dim;
  mc["indexer_top_k"] = m.indexer_top_k;
  mc["ssm_n_group"] = m.ssm_n_group;
  mc["ssm_d_state"] = m.ssm_d_state;
  mc["ssm_d_inner"] = m.ssm_d_inner;
  mc["ssm_conv_kernel"] = m.ssm_conv_kernel;
  mc["ssm_householder_count"] = m.ssm_householder_count;
  mc["ssm_decay_min"] = m.ssm_decay_min;
  mc["num_experts"] = m.num_experts;
  mc["num_experts_per_tok"] = m.num_experts_per_tok;
  mc["num_shared_experts"] = m.num_shared_experts;
  mc["moe_latent_size"] = m.moe_latent_size;
  mc["expert_weights_scale"] = m.expert_weights_scale;
  mc["expert_weights_norm"] = m.expert_weights_norm;
  mc["router_bias_space"] = m.router_bias_space;
  mc["router_bias_on_logits"] = (m.router_bias_space == "logit");
  mc["head_count_kv"] = std::vector<int64_t>(m.head_count_kv.begin(), m.head_count_kv.begin() + n_layers);
  mc["feed_forward_length"] =
      std::vector<int64_t>(m.feed_forward_length.begin(), m.feed_forward_length.begin() + n_layers);
  mc["expert_feed_forward_length"] =
      std::vector<int64_t>(m.expert_feed_forward_length.begin(), m.expert_feed_forward_length.begin() + n_layers);
  mc["bos_token_id"] = m.bos_token_id;
  mc["eos_token_id"] = m.eos_token_id;
  mc["pad_token_id"] = m.pad_token_id;
  return mc;
}

bool TrailingOnes(const std::vector<int64_t>& ne, size_t from) {
  for (size_t i = from; i < ne.size(); ++i) {
    if (ne[i] != 1) return false;
  }
  return true;
}

void Check2D(const GgufReader& gguf, const std::string& name, int64_t K, int64_t N) {
  const auto& info = gguf.TensorInfo(name);
  if (info.ne.size() < 2 || info.ne[0] != K || info.ne[1] != N || !TrailingOnes(info.ne, 2)) {
    throw std::runtime_error("r4dx-convert --gguf: '" + name + "' expected [" + std::to_string(K) + "," +
                             std::to_string(N) + "]");
  }
}

void Check1D(const GgufReader& gguf, const std::string& name, int64_t N) {
  const auto& info = gguf.TensorInfo(name);
  if (info.ne.size() < 1 || info.ne[0] != N || !TrailingOnes(info.ne, 1)) {
    throw std::runtime_error("r4dx-convert --gguf: '" + name + "' expected [" + std::to_string(N) + "]");
  }
}

void Check3D(const GgufReader& gguf, const std::string& name, int64_t K, int64_t N, int64_t E) {
  const auto& info = gguf.TensorInfo(name);
  if (info.ne.size() < 3 || info.ne[0] != K || info.ne[1] != N || info.ne[2] != E || !TrailingOnes(info.ne, 3)) {
    throw std::runtime_error("r4dx-convert --gguf: '" + name + "' expected [" + std::to_string(K) + "," +
                             std::to_string(N) + "," + std::to_string(E) + "]");
  }
}

// Check if a linear shape satisfies the body layout's divisibility rules; if not, fall back to bf16.
LayoutSet ResolveLinearLayout(const LayoutSet& desired, int64_t N, int64_t K) {
  if (desired.w8a16) {
    if (N % w8a16::kTileRows == 0 && K % desired.w8a16_group == 0 && K % w8a16::kKBlock == 0) return desired;
    return KeptBf16LayoutSet();
  }
  if (desired.w4a16) {
    if (N % 16 == 0 && K % desired.w4a16_group == 0 && K % 64 == 0) return desired;
    return KeptBf16LayoutSet();
  }
  if (desired.mxfp8) {
    if (N % w8a16::kTileRows == 0 && K % mxfp8::kGroup == 0) return desired;
    return KeptBf16LayoutSet();
  }
  return desired;
}

}  // namespace

void ConvertNemoChonkGguf(const NemoChonkGgufOptions& opts) {
  if (opts.out_path.empty()) throw std::runtime_error("r4dx-convert --gguf requires --out");
  GgufReader gguf(Utf8ToWide(opts.gguf_path));
  const NemoChonkGgufMeta m = ReadNemoChonkMeta(gguf);
  const int64_t n_layers = opts.layers >= 0 ? opts.layers : m.layers;
  if (n_layers <= 0 || n_layers > m.layers) {
    throw std::runtime_error("r4dx-convert --gguf: --layers " + std::to_string(n_layers) + " out of range");
  }

  QuantOptions qopts;
  qopts.mode = opts.quant_mode;

  const int64_t H = m.hidden;
  const int64_t S = m.num_streams;
  const int64_t Q = m.heads * m.head_dim;
  const int64_t KV = m.head_dim;
  const int64_t IQ = m.indexer_n_heads * m.indexer_head_dim;
  const int64_t ID = m.indexer_head_dim;
  const int64_t IH = m.indexer_n_heads;

  const int64_t G_H = m.ssm_n_group;
  const int64_t G_D = m.ssm_d_state;
  const int64_t G_V = m.ssm_d_inner;
  const int64_t G_R = m.ssm_householder_count;
  const int64_t G_QD = G_H * G_D;
  const int64_t G_KD = G_R * G_QD;
  const int64_t G_VD = G_R * G_V;
  const int64_t G_CH = G_QD + G_KD + G_VD;
  const int64_t G_K = m.ssm_conv_kernel;

  const int64_t E = m.num_experts;
  const int64_t L = m.moe_latent_size;

  const bool exp_iq3 = opts.expert_iq3xxs;
  const bool exp_w4 = !exp_iq3 && opts.expert_layouts.w4a16;
  const bool exp_bf16 = !exp_iq3 && !exp_w4;
  const int exp_g = opts.expert_layouts.w4a16_group;
  if (exp_w4 && !IsW4A16GroupSupported(exp_g)) {
    throw std::runtime_error("r4dx-convert --gguf: unsupported expert w4a16 group " + std::to_string(exp_g));
  }

  ContainerWriter writer;

  auto plan_bf16 = [&](const std::string& name, const std::vector<int64_t>& shape) {
    uint64_t elems = 1;
    for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
    std::vector<int64_t> s = shape;
    s.push_back(2);
    writer.Plan(name, s, elems * 2);
  };
  auto plan_fp32 = [&](const std::string& name, const std::vector<int64_t>& shape) {
    uint64_t elems = 1;
    for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
    std::vector<int64_t> s = shape;
    s.push_back(4);
    writer.Plan(name, s, elems * 4);
  };
  auto plan_lin = [&](const std::string& base, int64_t N, int64_t K, const LayoutSet& desired) {
    PlanLinearLayouts(writer, base, static_cast<int>(N), static_cast<int>(K), ResolveLinearLayout(desired, N, K));
  };
  auto native_exp_fmt = [&](const std::string& gguf_name, const char** suffix, int64_t* blk_elems,
                          int64_t* blk_bytes) {
    const GgmlType t = gguf.TensorInfo(gguf_name).type;
    if (t == GgmlType::kIQ3_XXS) {
      *suffix = ".iq3xxs.raw"; *blk_elems = 256; *blk_bytes = 98;
    } else if (t == GgmlType::kIQ2_XS) {
      *suffix = ".iq2xs.raw"; *blk_elems = 256; *blk_bytes = 74;
    } else if (t == GgmlType::kIQ2_XXS) {
      *suffix = ".iq2xxs.raw"; *blk_elems = 256; *blk_bytes = 66;
    } else if (t == GgmlType::kMXFP4) {
      *suffix = ".mxfp4.raw"; *blk_elems = 32; *blk_bytes = 17;
    } else {
      throw std::runtime_error("r4dx-convert --gguf: --layout iq3xxs unsupported expert type '" +
                               std::string(GgmlTypeName(t)) + "' for '" + gguf_name + "'");
    }
  };
  auto plan_exps = [&](const std::string& gguf_name, const std::string& base, int64_t N, int64_t K) {
    if (exp_iq3) {
      const char* suffix = nullptr;
      int64_t blk_elems = 0, blk_bytes = 0;
      native_exp_fmt(gguf_name, &suffix, &blk_elems, &blk_bytes);
      RequireDivisible(K, static_cast<int>(blk_elems), "expert native K", base.c_str());
      const uint64_t raw_bytes = static_cast<uint64_t>(E) * N * (K / blk_elems) * blk_bytes;
      writer.Plan(base + suffix, {static_cast<int64_t>(raw_bytes)}, raw_bytes);
    } else if (exp_bf16) {
      writer.Plan(base + ".bf16.w", {E, N, K, 2}, static_cast<uint64_t>(E) * N * K * 2);
    } else {
      RequireDivisible(N, 16, "expert N", base.c_str());
      RequireDivisible(K, exp_g, "expert K", base.c_str());
      RequireDivisible(K, 64, "expert K", base.c_str());
      const uint64_t wq_bytes = static_cast<uint64_t>(E) * N * K / 2;
      const uint64_t wsz_elems = static_cast<uint64_t>(E) * N * K / exp_g;
      writer.Plan(base + ".w4a16.wq", {static_cast<int64_t>(wq_bytes)}, wq_bytes);
      writer.Plan(W4a16WszName(base, exp_g), {static_cast<int64_t>(wsz_elems), 4}, wsz_elems * 4);
    }
  };

  // Global tensors
  Check2D(gguf, "token_embd.weight", H, m.vocab_size);
  Check1D(gguf, "output_norm.weight", H);
  Check1D(gguf, "hc_head_read.weight", S);
  Check2D(gguf, "output.weight", H, m.vocab_size);

  plan_bf16("text.embed_tokens", {m.vocab_size, H});
  plan_bf16("text.final_norm", {H});
  plan_fp32("text.hc_head_read", {S});
  plan_lin("lm_head", m.vocab_size, H, opts.lm_head_layouts);

  // Per-layer planning
  for (int64_t i = 0; i < n_layers; ++i) {
    const std::string g = "blk." + std::to_string(i) + ".";
    const std::string b = "text.layers." + std::to_string(i) + ".";
    const bool is_recr = (m.head_count_kv[static_cast<size_t>(i)] == 0);
    const int64_t dff = m.feed_forward_length[static_cast<size_t>(i)];
    const int64_t eff = m.expert_feed_forward_length[static_cast<size_t>(i)];

    Check1D(gguf, g + "attn_norm.weight", H);
    Check1D(gguf, g + "hc_attn_read.weight", S);
    Check1D(gguf, g + "hc_attn_write.weight", S);
    Check2D(gguf, g + "hc_attn_mix.weight", S, S);
    plan_bf16(b + "attn_norm", {H});
    plan_fp32(b + "hc_attn_read", {S});
    plan_fp32(b + "hc_attn_write", {S});
    plan_fp32(b + "hc_attn_mix", {S, S});

    if (is_recr) {
      Check2D(gguf, g + "attn_q.weight", H, G_QD);
      Check2D(gguf, g + "attn_k.weight", H, G_KD);
      Check2D(gguf, g + "attn_v.weight", H, G_VD);
      Check2D(gguf, g + "attn_output.weight", G_V, H);
      Check2D(gguf, g + "attn_gate.weight", H, G_V);
      Check2D(gguf, g + "ssm_conv1d.weight", G_K, G_CH);
      Check2D(gguf, g + "ssm_alpha.weight", H, G_H);
      Check2D(gguf, g + "ssm_beta.weight", H, G_H * G_R);
      Check1D(gguf, g + "ssm_a.weight", G_H);
      Check1D(gguf, g + "ssm_dt.bias", G_H);
      Check1D(gguf, g + "ssm_norm.weight", G_V);

      plan_lin(b + "gdp.q", G_QD, H, opts.body_layouts);
      plan_lin(b + "gdp.k", G_KD, H, opts.body_layouts);
      plan_lin(b + "gdp.v", G_VD, H, opts.body_layouts);
      plan_lin(b + "gdp.o", H, G_V, opts.body_layouts);
      plan_lin(b + "gdp.gate", G_V, H, opts.body_layouts);
      plan_bf16(b + "gdp.conv1d", {G_CH, G_K});
      plan_lin(b + "gdp.alpha", G_H, H, opts.body_layouts);
      plan_lin(b + "gdp.beta", G_H * G_R, H, opts.body_layouts);
      plan_fp32(b + "gdp.a", {G_H});
      plan_fp32(b + "gdp.dt_bias", {G_H});
      plan_fp32(b + "gdp.norm", {G_V});
    } else {
      Check2D(gguf, g + "attn_q.weight", H, Q);
      Check2D(gguf, g + "attn_k.weight", H, KV);
      Check2D(gguf, g + "attn_v.weight", H, KV);
      Check2D(gguf, g + "attn_output.weight", Q, H);
      Check1D(gguf, g + "indexer.q_norm.weight", H);
      Check1D(gguf, g + "indexer.q_norm.bias", H);
      Check1D(gguf, g + "indexer.k_norm.weight", ID);
      Check1D(gguf, g + "indexer.k_norm.bias", ID);
      Check2D(gguf, g + "indexer.attn_q_b.weight", H, IQ);
      Check2D(gguf, g + "indexer.attn_k.weight", H, ID);
      Check2D(gguf, g + "indexer.proj.weight", H, IH);

      plan_lin(b + "attn.q", Q, H, opts.body_layouts);
      plan_lin(b + "attn.k", KV, H, opts.body_layouts);
      plan_lin(b + "attn.v", KV, H, opts.body_layouts);
      plan_lin(b + "attn.o", H, Q, opts.body_layouts);
      plan_fp32(b + "indexer.q_norm", {H});
      plan_fp32(b + "indexer.q_norm_bias", {H});
      plan_fp32(b + "indexer.k_norm", {ID});
      plan_fp32(b + "indexer.k_norm_bias", {ID});
      plan_lin(b + "indexer.q_proj", IQ, H, opts.body_layouts);
      plan_lin(b + "indexer.k_proj", ID, H, opts.body_layouts);
      plan_bf16(b + "indexer.w_proj", {IH, H});
    }

    if (dff > 0 || eff > 0) {
      Check1D(gguf, g + "ffn_norm.weight", H);
      Check1D(gguf, g + "hc_ffn_read.weight", S);
      Check1D(gguf, g + "hc_ffn_write.weight", S);
      Check2D(gguf, g + "hc_ffn_mix.weight", S, S);
      plan_bf16(b + "ffn_norm", {H});
      plan_fp32(b + "hc_ffn_read", {S});
      plan_fp32(b + "hc_ffn_write", {S});
      plan_fp32(b + "hc_ffn_mix", {S, S});

      if (dff > 0) {
        Check2D(gguf, g + "ffn_up.weight", H, dff);
        Check2D(gguf, g + "ffn_down.weight", dff, H);
        plan_lin(b + "mlp.up", dff, H, opts.body_layouts);
        plan_lin(b + "mlp.down", H, dff, opts.body_layouts);
      } else {
        Check1D(gguf, g + "hc_moe_read.weight", S);
        Check1D(gguf, g + "ffn_pre_exp_norm.weight", H);
        Check2D(gguf, g + "ffn_gate_inp.weight", H, E);
        Check1D(gguf, g + "exp_probs_b.bias", E);
        Check2D(gguf, g + "ffn_latent_down.weight", H, L);
        Check2D(gguf, g + "ffn_latent_up.weight", L, H);
        Check1D(gguf, g + "ffn_routed_norm.weight", L);
        Check2D(gguf, g + "ffn_up_shexp.weight", H, eff);
        Check2D(gguf, g + "ffn_down_shexp.weight", eff, H);
        Check3D(gguf, g + "ffn_up_exps.weight", L, eff, E);
        Check3D(gguf, g + "ffn_down_exps.weight", eff, L, E);

        plan_fp32(b + "hc_moe_read", {S});
        plan_bf16(b + "moe.pre_exp_norm", {H});
        plan_fp32(b + "moe.router", {E, H});
        plan_fp32(b + "moe.expert_bias", {E});
        plan_lin(b + "moe.latent_down", L, H, opts.body_layouts);
        plan_lin(b + "moe.latent_up", H, L, opts.body_layouts);
        plan_bf16(b + "moe.routed_norm", {L});
        plan_lin(b + "moe.shared_up", eff, H, opts.body_layouts);
        plan_lin(b + "moe.shared_down", H, eff, opts.body_layouts);
        plan_exps(g + "ffn_up_exps.weight", b + "moe.experts.up", eff, L);
        plan_exps(g + "ffn_down_exps.weight", b + "moe.experts.down", L, eff);
      }
    }
  }

  nlohmann::json metadata;
  metadata["r4dx_format_version"] = "1";
  metadata["model_arch"] = "nemochonk";
  metadata["model_id"] = "jikadafu/NemoChonk-Nano-95B-A7B-Preview-NSFW-Uncensored-GSQ-RCO";
  metadata["produced_by"] = "r4dx-convert --gguf (r4dx dev build)";
  metadata["source_gguf"] = {
      {"filename", opts.gguf_path.substr(opts.gguf_path.find_last_of("/\\") + 1)},
  };
  metadata["model_config"] = BuildNemoChonkModelConfig(m, n_layers);
  metadata["quant"] = opts.quant_metadata;
  if (exp_iq3) {
    metadata["expert_layout"] = "native";
  } else if (exp_w4) {
    metadata["expert_layout"] = "w4a16";
    metadata["expert_w4a16_group"] = exp_g;
  } else {
    metadata["expert_layout"] = "bf16";
  }

  const auto t0 = std::chrono::steady_clock::now();
  writer.FinalizeHeader(opts.out_path, metadata);
  std::cout << "[r4dx-convert --gguf] nemochonk: planned " << writer.PlannedTensorCount() << " tensors, "
            << writer.PlannedDataBytes() << " data bytes\n";

  auto emit_bf16 = [&](const std::string& gguf_name, const std::string& cname) {
    const std::vector<uint16_t> bf = gguf.DequantToBf16(gguf_name);
    writer.WriteTensor(cname, bf.data(), bf.size() * sizeof(uint16_t));
  };
  auto emit_fp32 = [&](const std::string& gguf_name, const std::string& cname) {
    const std::vector<float> f = gguf.DequantToF32(gguf_name);
    writer.WriteTensor(cname, f.data(), f.size() * sizeof(float));
  };
  auto emit_lin = [&](const std::string& gguf_name, const std::string& base, int64_t N, int64_t K,
                      const LayoutSet& desired) {
    const std::vector<float> w = gguf.DequantToF32(gguf_name);
    EmitLinearLayouts(writer, base, w, static_cast<int>(N), static_cast<int>(K),
                      ResolveLinearLayout(desired, N, K), opts.threads, qopts);
  };
  auto emit_exps = [&](const std::string& gguf_name, const std::string& base, int64_t N, int64_t K) {
    const int64_t slice_elems = N * K;
    if (exp_iq3) {
      const char* suffix = nullptr;
      int64_t blk_elems = 0, blk_bytes = 0;
      native_exp_fmt(gguf_name, &suffix, &blk_elems, &blk_bytes);
      const uint64_t raw_bytes = static_cast<uint64_t>(E) * N * (K / blk_elems) * blk_bytes;
      writer.WriteTensor(base + suffix, gguf.TensorData(gguf_name), raw_bytes);
    } else if (exp_bf16) {
      const uint64_t slice_bytes = static_cast<uint64_t>(slice_elems) * 2;
      for (int64_t e = 0; e < E; ++e) {
        const std::vector<float> w = gguf.DequantSliceToF32(gguf_name, e, slice_elems);
        const std::vector<uint8_t> bf = EncodeBf16(w);
        writer.WriteTensorSlice(base + ".bf16.w", static_cast<uint64_t>(e) * slice_bytes, bf.data(), bf.size(),
                                e + 1 == E);
      }
    } else {
      const std::string wq_name = base + ".w4a16.wq";
      const std::string wsz_name = W4a16WszName(base, exp_g);
      const uint64_t wq_slice_bytes = static_cast<uint64_t>(N) * K / 2;
      const uint64_t wsz_slice_bytes = static_cast<uint64_t>(N) * K / exp_g * 4;
      for (int64_t e = 0; e < E; ++e) {
        const std::vector<float> w = gguf.DequantSliceToF32(gguf_name, e, slice_elems);
        std::vector<uint8_t> q, zero;
        std::vector<float> scale;
        if (qopts.mode == QuantMode::kSearch) {
          QuantizeInt4AsymmetricSearch(w.data(), static_cast<int>(N), static_cast<int>(K), exp_g, qopts.importance,
                                       opts.threads, q, scale, zero);
        } else {
          QuantizeInt4Asymmetric(w.data(), static_cast<int>(N), static_cast<int>(K), exp_g, opts.threads, q, scale,
                                 zero);
        }
        const auto wq = PackW4Nibbles(q, static_cast<int>(N), static_cast<int>(K), opts.threads);
        uint64_t flushed = 0;
        for (size_t gi = 0; gi < scale.size(); ++gi) {
          if (scale[gi] != 0.0f && r4dx::core::F16ToFloat(r4dx::core::FloatToF16(scale[gi])) == 0.0f) {
            scale[gi] = 0.0f;
            zero[gi] = 0;
            ++flushed;
          }
        }
        if (flushed > 0) {
          static bool warned = false;
          if (!warned) {
            std::cerr << "[r4dx-convert --gguf] note: flushing sub-f16 expert scales (<~6e-8) to 0 (first at "
                      << gguf_name << " expert " << e << ": " << flushed << " group(s))\n";
            warned = true;
          }
        }
        const auto wsz = PackW4A16Scales(scale, zero, static_cast<int>(N), static_cast<int>(K), exp_g);
        writer.WriteTensorSlice(wq_name, static_cast<uint64_t>(e) * wq_slice_bytes, wq.data(), wq.size() * 4,
                                e + 1 == E);
        writer.WriteTensorSlice(wsz_name, static_cast<uint64_t>(e) * wsz_slice_bytes, wsz.data(), wsz.size() * 4,
                                e + 1 == E);
      }
    }
  };

  emit_bf16("token_embd.weight", "text.embed_tokens");
  emit_bf16("output_norm.weight", "text.final_norm");
  emit_fp32("hc_head_read.weight", "text.hc_head_read");
  emit_lin("output.weight", "lm_head", m.vocab_size, H, opts.lm_head_layouts);

  for (int64_t i = 0; i < n_layers; ++i) {
    const std::string g = "blk." + std::to_string(i) + ".";
    const std::string b = "text.layers." + std::to_string(i) + ".";
    const bool is_recr = (m.head_count_kv[static_cast<size_t>(i)] == 0);
    const int64_t dff = m.feed_forward_length[static_cast<size_t>(i)];
    const int64_t eff = m.expert_feed_forward_length[static_cast<size_t>(i)];

    emit_bf16(g + "attn_norm.weight", b + "attn_norm");
    emit_fp32(g + "hc_attn_read.weight", b + "hc_attn_read");
    emit_fp32(g + "hc_attn_write.weight", b + "hc_attn_write");
    emit_fp32(g + "hc_attn_mix.weight", b + "hc_attn_mix");

    if (is_recr) {
      emit_lin(g + "attn_q.weight", b + "gdp.q", G_QD, H, opts.body_layouts);
      emit_lin(g + "attn_k.weight", b + "gdp.k", G_KD, H, opts.body_layouts);
      emit_lin(g + "attn_v.weight", b + "gdp.v", G_VD, H, opts.body_layouts);
      emit_lin(g + "attn_output.weight", b + "gdp.o", H, G_V, opts.body_layouts);
      emit_lin(g + "attn_gate.weight", b + "gdp.gate", G_V, H, opts.body_layouts);
      emit_bf16(g + "ssm_conv1d.weight", b + "gdp.conv1d");
      emit_lin(g + "ssm_alpha.weight", b + "gdp.alpha", G_H, H, opts.body_layouts);
      emit_lin(g + "ssm_beta.weight", b + "gdp.beta", G_H * G_R, H, opts.body_layouts);
      emit_fp32(g + "ssm_a.weight", b + "gdp.a");
      emit_fp32(g + "ssm_dt.bias", b + "gdp.dt_bias");
      emit_fp32(g + "ssm_norm.weight", b + "gdp.norm");
    } else {
      emit_lin(g + "attn_q.weight", b + "attn.q", Q, H, opts.body_layouts);
      emit_lin(g + "attn_k.weight", b + "attn.k", KV, H, opts.body_layouts);
      emit_lin(g + "attn_v.weight", b + "attn.v", KV, H, opts.body_layouts);
      emit_lin(g + "attn_output.weight", b + "attn.o", H, Q, opts.body_layouts);
      emit_fp32(g + "indexer.q_norm.weight", b + "indexer.q_norm");
      emit_fp32(g + "indexer.q_norm.bias", b + "indexer.q_norm_bias");
      emit_fp32(g + "indexer.k_norm.weight", b + "indexer.k_norm");
      emit_fp32(g + "indexer.k_norm.bias", b + "indexer.k_norm_bias");
      emit_lin(g + "indexer.attn_q_b.weight", b + "indexer.q_proj", IQ, H, opts.body_layouts);
      emit_lin(g + "indexer.attn_k.weight", b + "indexer.k_proj", ID, H, opts.body_layouts);
      emit_bf16(g + "indexer.proj.weight", b + "indexer.w_proj");
    }

    if (dff > 0 || eff > 0) {
      emit_bf16(g + "ffn_norm.weight", b + "ffn_norm");
      emit_fp32(g + "hc_ffn_read.weight", b + "hc_ffn_read");
      emit_fp32(g + "hc_ffn_write.weight", b + "hc_ffn_write");
      emit_fp32(g + "hc_ffn_mix.weight", b + "hc_ffn_mix");

      if (dff > 0) {
        emit_lin(g + "ffn_up.weight", b + "mlp.up", dff, H, opts.body_layouts);
        emit_lin(g + "ffn_down.weight", b + "mlp.down", H, dff, opts.body_layouts);
      } else {
        emit_fp32(g + "hc_moe_read.weight", b + "hc_moe_read");
        emit_bf16(g + "ffn_pre_exp_norm.weight", b + "moe.pre_exp_norm");
        emit_fp32(g + "ffn_gate_inp.weight", b + "moe.router");
        emit_fp32(g + "exp_probs_b.bias", b + "moe.expert_bias");
        emit_lin(g + "ffn_latent_down.weight", b + "moe.latent_down", L, H, opts.body_layouts);
        emit_lin(g + "ffn_latent_up.weight", b + "moe.latent_up", H, L, opts.body_layouts);
        emit_bf16(g + "ffn_routed_norm.weight", b + "moe.routed_norm");
        emit_lin(g + "ffn_up_shexp.weight", b + "moe.shared_up", eff, H, opts.body_layouts);
        emit_lin(g + "ffn_down_shexp.weight", b + "moe.shared_down", H, eff, opts.body_layouts);
        emit_exps(g + "ffn_up_exps.weight", b + "moe.experts.up", eff, L);
        emit_exps(g + "ffn_down_exps.weight", b + "moe.experts.down", L, eff);
      }
    }

    if ((i + 1) % 4 == 0 || i + 1 == n_layers) {
      std::cout << "[r4dx-convert --gguf] nemochonk layer " << (i + 1) << "/" << n_layers << "\n";
    }
  }

  writer.Finish();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "[r4dx-convert --gguf] wrote " << opts.out_path << " in " << secs << " s\n";
}

}  // namespace r4dx_convert
