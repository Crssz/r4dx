#include "qwen4moe_gguf_source.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

#include "r4dx/core/dtype.hpp"

namespace r4dx_convert::qwen4moe_gguf {

namespace {

const std::string kWho = "r4dx-convert (qwen4_moe --gguf-source): ";
const std::string kText = "model.language_model.";
const std::string kPleTable = "per_layer_token_embd.weight";

std::string Dims(const std::vector<int64_t>& v) { return nlohmann::json(v).dump(); }

int64_t ReqInt(const nlohmann::json& t, const char* key) {
  if (!t.contains(key) || !t.at(key).is_number_integer())
    throw std::runtime_error(kWho + "text_config." + key + " is missing or not an integer");
  return t.at(key).get<int64_t>();
}

bool StartsWith(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }

// HF grouped V order (K key heads, r value heads per key head, d elements per head) -> the GGUF's tiled order:
// map[hf] = gguf with hf = (k * r + v) * d + j and gguf = (v * K + k) * d + j (inverse of llama.cpp's
// _reorder_v_heads, which reshapes [K, r, d] and swaps the first two axes).
std::vector<int64_t> VPerm(int64_t K, int64_t r, int64_t d, int64_t offset = 0) {
  std::vector<int64_t> m(static_cast<size_t>(K * r * d));
  for (int64_t k = 0; k < K; ++k)
    for (int64_t v = 0; v < r; ++v)
      for (int64_t j = 0; j < d; ++j) m[static_cast<size_t>((k * r + v) * d + j)] = offset + (v * K + k) * d + j;
  return m;
}

std::vector<int64_t> Iota(int64_t n, int64_t offset = 0) {
  std::vector<int64_t> m(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) m[static_cast<size_t>(i)] = offset + i;
  return m;
}

// The bytes of one row of a GGUF tensor's 2-D view (ne0 elements).
struct SrcView {
  GgmlType type = GgmlType::kF32;
  const uint8_t* base = nullptr;
  int64_t ne0 = 0, rows = 0;
  uint64_t row_bytes = 0;
};

SrcView View(const GgufReader& g, const std::string& name, int64_t expert) {
  const GgufTensorInfo& info = g.TensorInfo(name);
  SrcView v;
  v.type = info.type;
  v.ne0 = info.ne.at(0);
  const int64_t block = GgmlBlockSize(info.type);
  if (v.ne0 % block != 0)
    throw std::runtime_error(kWho + "'" + name + "' row length " + std::to_string(v.ne0) + " is not a multiple of its " +
                             GgmlTypeName(info.type) + " block " + std::to_string(block));
  v.row_bytes = static_cast<uint64_t>((v.ne0 / block) * GgmlTypeSize(info.type));
  v.rows = info.ne.size() >= 2 ? info.ne[1] : 1;
  v.base = g.TensorData(name);
  if (expert >= 0) {
    if (info.ne.size() != 3 || expert >= info.ne[2])
      throw std::logic_error(kWho + "expert " + std::to_string(expert) + " of '" + name + "' " + Dims(info.ne));
    v.base += static_cast<uint64_t>(expert) * static_cast<uint64_t>(v.rows) * v.row_bytes;
  }
  return v;
}

}  // namespace

std::shared_ptr<GgufOverlay> GgufOverlay::Create(const std::string& gguf_path, const nlohmann::json& config) {
  std::shared_ptr<GgufOverlay> self(new GgufOverlay());
  self->gguf_ = std::make_unique<GgufReader>(Utf8ToWide(gguf_path));
  const GgufReader& g = *self->gguf_;
  if (!config.contains("text_config")) throw std::runtime_error(kWho + "config.json has no text_config");
  const nlohmann::json& t = config.at("text_config");

  // ---- hyperparameters: the GGUF must be this config's model ----
  const std::string arch = g.HasKey("general.architecture") ? g.GetString("general.architecture") : "";
  if (arch != "qwen4exp")
    throw std::runtime_error(kWho + gguf_path + " has general.architecture '" + arch +
                             "', expected llama.cpp's 'qwen4exp' (Qwen4 / Qwen3.8-Flash-Next)");
  const int64_t H = ReqInt(t, "hidden_size"), L = ReqInt(t, "num_hidden_layers");
  const int64_t n_mtp = t.contains("mtp_num_hidden_layers") ? ReqInt(t, "mtp_num_hidden_layers") : 0;
  const int64_t heads = ReqInt(t, "num_attention_heads"), kv = ReqInt(t, "num_key_value_heads");
  const int64_t hd = ReqInt(t, "head_dim"), E = ReqInt(t, "num_experts"), I = ReqInt(t, "moe_intermediate_size");
  const int64_t Is = ReqInt(t, "shared_expert_intermediate_size"), vocab = ReqInt(t, "vocab_size");
  const int64_t hc = ReqInt(t, "hc_count"), lr = ReqInt(t, "hc_lowrank"), W = H * hc;
  const int64_t Kh = ReqInt(t, "linear_num_key_heads"), Vh = ReqInt(t, "linear_num_value_heads");
  const int64_t dk = ReqInt(t, "linear_key_head_dim"), dv = ReqInt(t, "linear_value_head_dim");
  const int64_t ck = ReqInt(t, "linear_conv_kernel_dim"), ple_dim = ReqInt(t, "ple_embed_dim");
  const int64_t ple_k = ReqInt(t, "ple_conv_kernel_size");
  const int64_t ih = ReqInt(t, "indexer_n_heads"), ikv = ReqInt(t, "indexer_kv_heads"), idim = ReqInt(t, "indexer_head_dim");
  if (Vh % Kh != 0) throw std::runtime_error(kWho + "linear_num_value_heads is not a multiple of linear_num_key_heads");
  const int64_t vr = Vh / Kh;
  const std::vector<std::string> layer_types = t.at("layer_types").get<std::vector<std::string>>();
  std::set<int64_t> ple_layers;
  for (const auto& id : t.at("ple_layer_ids")) ple_layers.insert(id.get<int64_t>() - 1);

  auto kv_int = [&](const std::string& key, int64_t want) {
    const std::string k = "qwen4exp." + key;
    if (!g.HasKey(k)) throw std::runtime_error(kWho + "GGUF has no '" + k + "'");
    const int64_t got = g.GetInt(k);
    if (got != want)
      throw std::runtime_error(kWho + "GGUF " + k + " = " + std::to_string(got) + ", config says " + std::to_string(want));
  };
  kv_int("embedding_length", H);
  kv_int("block_count", L + n_mtp);
  kv_int("nextn_predict_layers", n_mtp);
  kv_int("attention.head_count", heads);
  kv_int("attention.head_count_kv", kv);
  kv_int("attention.key_length", hd);
  kv_int("attention.value_length", hd);
  kv_int("expert_count", E);
  kv_int("expert_used_count", ReqInt(t, "num_experts_per_tok"));
  kv_int("expert_feed_forward_length", I);
  kv_int("expert_shared_feed_forward_length", Is);
  kv_int("ssm.conv_kernel", ck);
  kv_int("ssm.state_size", dk);
  kv_int("ssm.group_count", Kh);
  kv_int("ssm.time_step_rank", Vh);
  kv_int("ssm.inner_size", Vh * dv);
  kv_int("hyper_connection.count", hc);
  kv_int("hyper_connection.low_rank", lr);
  kv_int("attention.indexer.head_count", ih);
  kv_int("attention.indexer.key_length", idim);
  {
    const std::vector<bool> rec = g.GetBoolArray("qwen4exp.attention.recurrent_layers");
    if (static_cast<int64_t>(rec.size()) != L + n_mtp)
      throw std::runtime_error(kWho + "qwen4exp.attention.recurrent_layers has " + std::to_string(rec.size()) + " entries");
    for (int64_t i = 0; i < L; ++i)
      if (rec[static_cast<size_t>(i)] != (layer_types.at(static_cast<size_t>(i)) == "linear_attention"))
        throw std::runtime_error(kWho + "layer " + std::to_string(i) + " is " + layer_types[static_cast<size_t>(i)] +
                                 " in config.json but the GGUF says otherwise");
    std::vector<int64_t> gple = g.GetIntArray("qwen4exp.ple.layers");
    if (std::set<int64_t>(gple.begin(), gple.end()) != ple_layers)
      throw std::runtime_error(kWho + "qwen4exp.ple.layers " + Dims(gple) + " != config ple_layer_ids - 1");
  }

  // ---- recipes ----
  std::set<std::string> used;
  auto need = [&](const std::string& name, std::vector<int64_t> ne) {
    if (!g.HasTensor(name)) throw std::runtime_error(kWho + "GGUF has no tensor '" + name + "'");
    const auto& info = g.TensorInfo(name);
    if (info.ne != ne)
      throw std::runtime_error(kWho + "GGUF '" + name + "' is " + Dims(info.ne) + ", expected " + Dims(ne));
    used.insert(name);
  };
  auto put = [&](const std::string& hf, Recipe r, std::vector<int64_t> shape, const char* dtype = "BF16") {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    if (n != r.rows * r.cols) throw std::logic_error(kWho + "recipe for " + hf + " has the wrong element count");
    if (!r.row_map.empty() && static_cast<int64_t>(r.row_map.size()) != r.rows)
      throw std::logic_error(kWho + "row map size for " + hf);
    if (!r.col_map.empty() && static_cast<int64_t>(r.col_map.size()) != r.cols)
      throw std::logic_error(kWho + "col map size for " + hf);
    r.meta.dtype = dtype;
    r.meta.shape = std::move(shape);
    r.meta.begin = 0;
    r.meta.end = static_cast<uint64_t>(n) * (std::string(dtype) == "F32" ? 4u : 2u);
    if (!self->recipes_.emplace(hf, std::move(r)).second) throw std::logic_error(kWho + "duplicate recipe " + hf);
  };
  // A whole 2-D GGUF tensor [ne1 rows, ne0 cols] (or rows [row0, row0 + rows) of it).
  auto plain = [&](const std::string& gname, int64_t rows, int64_t cols, int64_t row0 = 0,
                   Recipe::Op op = Recipe::Op::kNone) {
    Recipe r;
    r.gguf = gname;
    r.rows = rows;
    r.cols = cols;
    r.row0 = row0;
    r.op = op;
    return r;
  };
  // A 1-D GGUF tensor [n] as one row.
  auto vec = [&](const std::string& gname, int64_t n, Recipe::Op op = Recipe::Op::kNone) {
    need(gname, {n});
    return plain(gname, 1, n, 0, op);
  };
  const auto kM1 = Recipe::Op::kMinusOne;

  // One transformer block (a text layer or the MTP block): HF prefix `hf` ("model.language_model.layers.3." or
  // "mtp.layers.0."), GGUF prefix `b` ("blk.3.").
  auto block = [&](const std::string& hf, const std::string& b, bool full, bool ple) {
    for (const auto& [hfb, gb] : {std::pair<std::string, std::string>{"attn", "attn"}, {"mlp", "ffn"}}) {
      const std::string h = hf + hfb + "_hyper_connection.";
      put(h + "hc_norm.weight", vec(b + "hc_" + gb + "_norm.weight", W, kM1), {W});
      const std::string di = b + "hc_" + gb + "_down_inject.weight";
      need(di, {W, lr + hc});
      put(h + "input_mix_weight_down.weight", plain(di, lr, W, 0), {lr, W});
      put(h + "block_inject_weight.weight", plain(di, hc, W, lr), {hc, W});
      const std::string up = b + "hc_" + gb + "_up.weight";
      need(up, {lr, W});
      put(h + "input_mix_weight_up.weight", plain(up, W, lr), {W, lr});
    }
    if (full) {
      const int64_t q = heads * hd, kvr = kv * hd;
      need(b + "attn_q.weight", {H, 2 * q});
      put(hf + "self_attn.q_proj.weight", plain(b + "attn_q.weight", 2 * q, H), {2 * q, H});
      need(b + "attn_k.weight", {H, kvr});
      put(hf + "self_attn.k_proj.weight", plain(b + "attn_k.weight", kvr, H), {kvr, H});
      need(b + "attn_v.weight", {H, kvr});
      put(hf + "self_attn.v_proj.weight", plain(b + "attn_v.weight", kvr, H), {kvr, H});
      need(b + "attn_output.weight", {q, H});
      put(hf + "self_attn.o_proj.weight", plain(b + "attn_output.weight", H, q), {H, q});
      put(hf + "self_attn.q_norm.weight", vec(b + "attn_q_norm.weight", hd, kM1), {hd});
      put(hf + "self_attn.k_norm.weight", vec(b + "attn_k_norm.weight", hd, kM1), {hd});
      // index_qk_proj = [q_proj ; k_proj] rows from two GGUF tensors: its recipe is added after the layer loop.
      need(b + "indexer.q_proj.weight", {H, ih * idim});
      need(b + "indexer.k_proj.weight", {H, ikv * idim});
      put(hf + "self_attn.indexer.q_layernorm.weight", vec(b + "indexer.q_norm.weight", idim, kM1), {idim});
      put(hf + "self_attn.indexer.k_layernorm.weight", vec(b + "indexer.k_norm.weight", idim, kM1), {idim});
    } else {
      const int64_t qk = 2 * Kh * dk, vrows = Vh * dv, qkv = qk + vrows;
      const std::string qg = b + "attn_qkv_gate.weight";
      need(qg, {H, qkv + vrows});
      Recipe r = plain(qg, qkv, H);
      r.row_map = Iota(qk);
      const std::vector<int64_t> vp = VPerm(Kh, vr, dv, qk);
      r.row_map.insert(r.row_map.end(), vp.begin(), vp.end());
      put(hf + "linear_attn.in_proj_qkv.weight", std::move(r), {qkv, H});
      Recipe z = plain(qg, vrows, H);
      z.row_map = VPerm(Kh, vr, dv, qkv);
      put(hf + "linear_attn.in_proj_z.weight", std::move(z), {vrows, H});
      const std::string ba = b + "ssm_beta_alpha.weight";
      need(ba, {H, 2 * Vh});
      Recipe rb = plain(ba, Vh, H);
      rb.row_map = VPerm(Kh, vr, 1, 0);
      put(hf + "linear_attn.in_proj_b.weight", std::move(rb), {Vh, H});
      Recipe ra = plain(ba, Vh, H);
      ra.row_map = VPerm(Kh, vr, 1, Vh);
      put(hf + "linear_attn.in_proj_a.weight", std::move(ra), {Vh, H});
      need(b + "ssm_conv1d.weight", {ck, qkv});
      Recipe c = plain(b + "ssm_conv1d.weight", qkv, ck);
      c.row_map = Iota(qk);
      const std::vector<int64_t> cp = VPerm(Kh, vr, dv, qk);
      c.row_map.insert(c.row_map.end(), cp.begin(), cp.end());
      put(hf + "linear_attn.conv1d.weight", std::move(c), {qkv, 1, ck});
      Recipe a = vec(b + "ssm_a", Vh, Recipe::Op::kLogNeg);
      a.col_map = VPerm(Kh, vr, 1);
      put(hf + "linear_attn.A_log", std::move(a), {Vh}, "F32");
      Recipe dt = vec(b + "ssm_dt.bias", Vh);
      dt.col_map = VPerm(Kh, vr, 1);
      put(hf + "linear_attn.dt_bias", std::move(dt), {Vh}, "F32");
      put(hf + "linear_attn.norm.weight", vec(b + "ssm_norm.weight", dv), {dv});  // stored raw, no +1
      need(b + "ssm_out.weight", {vrows, H});
      Recipe o = plain(b + "ssm_out.weight", H, vrows);
      o.col_map = VPerm(Kh, vr, dv);
      put(hf + "linear_attn.out_proj.weight", std::move(o), {H, vrows});
    }
    if (ple) {
      need(b + "ple_key.weight", {ple_dim, W});
      put(hf + "ple.key_proj.weight", plain(b + "ple_key.weight", W, ple_dim), {W, ple_dim});
      need(b + "ple_value.weight", {ple_dim, H});
      put(hf + "ple.value_proj.weight", plain(b + "ple_value.weight", H, ple_dim), {H, ple_dim});
      put(hf + "ple.norm_key.weight", vec(b + "ple_norm_key.weight", W, kM1), {W});
      put(hf + "ple.norm_query.weight", vec(b + "ple_norm_query.weight", W, kM1), {W});
      put(hf + "ple.norm_conv.weight", vec(b + "ple_norm_conv.weight", W, kM1), {W});
      need(b + "ple_conv1d.weight", {ple_k, W});
      put(hf + "ple.conv1d.weight", plain(b + "ple_conv1d.weight", W, ple_k), {W, 1, ple_k});
    }
    need(b + "ffn_gate_inp.weight", {H, E});
    put(hf + "mlp.gate.weight", plain(b + "ffn_gate_inp.weight", E, H), {E, H});
    need(b + "ffn_gate_shexp.weight", {H, Is});
    put(hf + "mlp.shared_expert.gate_proj.weight", plain(b + "ffn_gate_shexp.weight", Is, H), {Is, H});
    need(b + "ffn_up_shexp.weight", {H, Is});
    put(hf + "mlp.shared_expert.up_proj.weight", plain(b + "ffn_up_shexp.weight", Is, H), {Is, H});
    need(b + "ffn_down_shexp.weight", {Is, H});
    put(hf + "mlp.shared_expert.down_proj.weight", plain(b + "ffn_down_shexp.weight", H, Is), {H, Is});
    put(hf + "mlp.shared_expert_gate.weight", vec(b + "ffn_gate_inp_shexp.weight", H), {1, H});
    need(b + "ffn_gate_exps.weight", {H, I, E});
    need(b + "ffn_up_exps.weight", {H, I, E});
    need(b + "ffn_down_exps.weight", {I, H, E});
    for (int64_t e = 0; e < E; ++e) {
      const std::string p = hf + "mlp.experts." + std::to_string(e) + ".";
      Recipe rg = plain(b + "ffn_gate_exps.weight", I, H);
      rg.expert = e;
      put(p + "gate_proj.weight", std::move(rg), {I, H});
      Recipe ru = plain(b + "ffn_up_exps.weight", I, H);
      ru.expert = e;
      put(p + "up_proj.weight", std::move(ru), {I, H});
      Recipe rd = plain(b + "ffn_down_exps.weight", H, I);
      rd.expert = e;
      put(p + "down_proj.weight", std::move(rd), {H, I});
    }
  };

  for (int64_t i = 0; i < L; ++i) {
    const bool full = layer_types.at(static_cast<size_t>(i)) == "full_attention";
    block(kText + "layers." + std::to_string(i) + ".", "blk." + std::to_string(i) + ".", full, ple_layers.count(i) != 0);
  }
  need("token_embd.weight", {H, vocab});
  put(kText + "embed_tokens.weight", plain("token_embd.weight", vocab, H), {vocab, H});
  need("output.weight", {H, vocab});
  put("lm_head.weight", plain("output.weight", vocab, H), {vocab, H});
  put(kText + "hyper_connection_mixer.hc_norm.weight", vec("output_hc_norm.weight", W, kM1), {W});
  need("output_hc_down.weight", {W, lr});
  put(kText + "hyper_connection_mixer.input_mix_weight_down.weight", plain("output_hc_down.weight", lr, W), {lr, W});
  need("output_hc_up.weight", {lr, W});
  put(kText + "hyper_connection_mixer.input_mix_weight_up.weight", plain("output_hc_up.weight", W, lr), {W, lr});

  // MTP: one full-attention block after the trunk (blk.<L>), plus its input projection and norms.
  for (int64_t m = 0; m < n_mtp; ++m) {
    const std::string b = "blk." + std::to_string(L + m) + ".";
    block("mtp.layers." + std::to_string(m) + ".", b, true, false);
    if (m != 0) continue;  // the shared MTP head tensors exist once (llama.cpp writes them on the first MTP block)
    const std::string eh = b + "nextn.eh_proj.weight";
    need(eh, {2 * H, H});
    Recipe fe = plain(eh, H, H);
    fe.col0 = 0;
    put("mtp.fc_embedding.weight", std::move(fe), {H, H});
    Recipe fh = plain(eh, H, H);
    fh.col0 = H;
    put("mtp.fc_hidden.weight", std::move(fh), {H, H});
    put("mtp.pre_fc_norm_embedding.weight", vec(b + "nextn.enorm.weight", H, kM1), {H});
    put("mtp.pre_fc_norm_hidden.weight", vec(b + "nextn.hnorm.weight", W, kM1), {W});
    put("mtp.hyper_connection_mixer.hc_norm.weight", vec(b + "nextn.hc_head_norm.weight", W, kM1), {W});
    need(b + "nextn.hc_head_down.weight", {W, lr});
    put("mtp.hyper_connection_mixer.input_mix_weight_down.weight", plain(b + "nextn.hc_head_down.weight", lr, W), {lr, W});
    need(b + "nextn.hc_head_up.weight", {lr, W});
    put("mtp.hyper_connection_mixer.input_mix_weight_up.weight", plain(b + "nextn.hc_head_up.weight", W, lr), {W, lr});
  }

  // index_qk_proj: rows [0, ih*idim) from indexer.q_proj, the rest from indexer.k_proj. Expressed as a recipe on a
  // pseudo-source "<b>indexer.q_proj.weight|<b>indexer.k_proj.weight" that Fill() splits.
  for (int64_t i = 0; i < L + n_mtp; ++i) {
    const bool is_mtp = i >= L;
    if (!is_mtp && layer_types.at(static_cast<size_t>(i)) != "full_attention") continue;
    const std::string b = "blk." + std::to_string(i) + ".";
    const std::string hf = is_mtp ? "mtp.layers." + std::to_string(i - L) + "." : kText + "layers." + std::to_string(i) + ".";
    Recipe r = plain(b + "indexer.q_proj.weight|" + b + "indexer.k_proj.weight", (ih + ikv) * idim, H);
    put(hf + "self_attn.indexer.index_qk_proj.weight", std::move(r), {(ih + ikv) * idim, H});
  }

  // Every GGUF tensor but the n-gram table must feed some recipe.
  std::vector<std::string> unused;
  for (const std::string& n : g.TensorNames())
    if (n != kPleTable && used.count(n) == 0) unused.push_back(n);
  if (!unused.empty()) {
    std::string msg;
    for (size_t i = 0; i < unused.size() && i < 8; ++i) msg += "\n  " + unused[i];
    throw std::runtime_error(kWho + std::to_string(unused.size()) + " GGUF tensor(s) map to no HF tensor:" + msg);
  }
  if (!g.HasTensor(kPleTable) && !ple_layers.empty())
    throw std::runtime_error(kWho + "the GGUF has no " + kPleTable + " (the n-gram table) but the config has PLE layers");
  return self;
}

bool GgufOverlay::Provides(const std::string& name) const { return recipes_.count(name) != 0; }

const Recipe& GgufOverlay::RecipeOf(const std::string& name) const {
  const auto it = recipes_.find(name);
  if (it == recipes_.end()) throw std::runtime_error(kWho + "no virtual tensor " + name);
  return it->second;
}

const TensorMeta& GgufOverlay::Meta(const std::string& name) const { return RecipeOf(name).meta; }

std::vector<float> GgufOverlay::RowsF32(const std::string& name, int64_t row0, int64_t nrows) const {
  const Recipe& r = RecipeOf(name);
  if (row0 < 0 || nrows < 0 || row0 > r.rows || nrows > r.rows - row0)
    throw std::invalid_argument(kWho + "'" + name + "' rows [" + std::to_string(row0) + ", +" + std::to_string(nrows) +
                                ") outside " + std::to_string(r.rows));
  std::vector<float> out(static_cast<size_t>(nrows * r.cols));
  // Sources: one GGUF tensor, or "a|b" (rows of a, then rows of b: index_qk_proj).
  const size_t bar = r.gguf.find('|');
  const SrcView first = View(*gguf_, bar == std::string::npos ? r.gguf : r.gguf.substr(0, bar), r.expert);
  SrcView second;
  if (bar != std::string::npos) second = View(*gguf_, r.gguf.substr(bar + 1), r.expert);
  thread_local std::vector<float> row;
  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t hf_row = row0 + i;
    int64_t src = r.row_map.empty() ? r.row0 + hf_row : r.row_map[static_cast<size_t>(hf_row)];
    const SrcView* v = &first;
    if (bar != std::string::npos && src >= first.rows) {
      src -= first.rows;
      v = &second;
    }
    if (src < 0 || src >= v->rows) throw std::logic_error(kWho + "source row out of range for " + name);
    row.resize(static_cast<size_t>(v->ne0));
    GgufReader::DequantRawToF32(v->type, v->base + static_cast<uint64_t>(src) * v->row_bytes, v->ne0, row.data(), name);
    float* o = out.data() + i * r.cols;
    for (int64_t j = 0; j < r.cols; ++j) {
      const int64_t c = r.col_map.empty() ? r.col0 + j : r.col_map[static_cast<size_t>(j)];
      if (c < 0 || c >= v->ne0) throw std::logic_error(kWho + "source column out of range for " + name);
      float x = row[static_cast<size_t>(c)];
      if (r.op == Recipe::Op::kMinusOne) x -= 1.0f;
      else if (r.op == Recipe::Op::kLogNeg) x = std::log(-x);
      o[j] = x;
    }
  }
  return out;
}

namespace {
void Encode(const std::vector<float>& v, const std::string& dtype, uint8_t* out) {
  if (dtype == "F32") {
    std::memcpy(out, v.data(), v.size() * 4);
    return;
  }
  uint16_t* p = reinterpret_cast<uint16_t*>(out);
  for (size_t i = 0; i < v.size(); ++i) p[i] = r4dx::core::FloatToBf16(v[i]);
}
}  // namespace

const uint8_t* GgufOverlay::Data(const std::string& name) const {
  const Recipe& r = RecipeOf(name);
  thread_local std::vector<uint8_t> buffer;
  buffer.resize(static_cast<size_t>(r.meta.end));
  Encode(RowsF32(name, 0, r.rows), r.meta.dtype, buffer.data());
  return buffer.data();
}

const uint8_t* GgufOverlay::DataRows(const std::string& name, int64_t row0, int64_t nrows,
                                     std::vector<uint8_t>& scratch) const {
  const Recipe& r = RecipeOf(name);
  if (r.meta.shape.size() != 2)
    throw std::runtime_error(kWho + "DataRows on '" + name + "', which is not 2-D " + Dims(r.meta.shape));
  scratch.resize(static_cast<size_t>(nrows * r.cols) * (r.meta.dtype == "F32" ? 4u : 2u));
  Encode(RowsF32(name, row0, nrows), r.meta.dtype, scratch.data());
  return scratch.data();
}

void GgufOverlay::RewriteNames(std::vector<std::string>& names) const {
  names.erase(std::remove_if(names.begin(), names.end(),
                             [](const std::string& n) {
                               return StartsWith(n, kText) || StartsWith(n, "mtp.") || n == "lm_head.weight";
                             }),
              names.end());
  names.reserve(names.size() + recipes_.size());
  for (const auto& kv : recipes_) names.push_back(kv.first);
}

nlohmann::json GgufOverlay::SourceTypes() const {
  std::map<std::string, int> count;
  for (const std::string& n : gguf_->TensorNames()) ++count[GgmlTypeName(gguf_->TensorInfo(n).type)];
  return nlohmann::json(count);
}

std::shared_ptr<GgufOverlay> InstallGgufSource(ShardedModel& model, const std::string& gguf_path,
                                               const nlohmann::json& config) {
  std::shared_ptr<GgufOverlay> overlay = GgufOverlay::Create(gguf_path, config);
  model.SetOverlay(overlay);
  return overlay;
}

}  // namespace r4dx_convert::qwen4moe_gguf
