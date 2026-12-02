#include "inkling2_dspark.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

#include "linear.h"
#include "nlohmann/json.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/inkling2_kernels.h"
#include "r4dx/kernels/kernels.h"
#include "r4dx_convert/quant_mxfp8.hpp"

namespace r4dx::model {

namespace {

inline int64_t P(const void* p) { return reinterpret_cast<int64_t>(p); }

inline bool DsparkEnvFlag(const char* name, bool def = true) {
  const char* e = std::getenv(name);
  if (e == nullptr || *e == '\0') return def;
  return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0);
}

struct StEntry {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;
};

class SafetensorsReader {
 public:
  explicit SafetensorsReader(const std::string& path) : f_(path, std::ios::binary) {
    if (!f_) throw std::runtime_error("Inkling2DsparkDraft: cannot open " + path);
    uint64_t hdr_len = 0;
    f_.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f_ || hdr_len == 0 || hdr_len > (64ull << 20))
      throw std::runtime_error("Inkling2DsparkDraft: bad safetensors header length in " + path);
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    f_.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!f_) throw std::runtime_error("Inkling2DsparkDraft: truncated safetensors header in " + path);
    data_base_ = 8 + hdr_len;
    const auto j = nlohmann::json::parse(hdr_str);
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      StEntry e;
      e.dtype = it.value().at("dtype").get<std::string>();
      e.shape = it.value().at("shape").get<std::vector<int64_t>>();
      const auto& offs = it.value().at("data_offsets");
      e.begin = offs.at(0).get<uint64_t>();
      e.end = offs.at(1).get<uint64_t>();
      entries_.emplace(it.key(), std::move(e));
    }
    if (entries_.count("dspark.fuse_weight") > 0 && entries_.count("fuse_weight") == 0) {
      prefix_ = "dspark.";
    }
  }

  std::vector<uint16_t> ReadBf16(const std::string& name, const std::vector<int64_t>& expect_shape) {
    const std::string key = prefix_ + name;
    auto it = entries_.find(key);
    if (it == entries_.end()) throw std::runtime_error("Inkling2DsparkDraft: missing tensor " + key);
    const StEntry& e = it->second;
    int64_t elems = 1;
    for (int64_t d : expect_shape) elems *= d;
    const bool shape_ok = (e.dtype == "BF16" && e.shape == expect_shape) ||
                          (e.dtype == "U8" && e.end - e.begin == static_cast<uint64_t>(elems) * 2);
    if (!shape_ok) throw std::runtime_error("Inkling2DsparkDraft: unexpected dtype/shape for " + key);
    if (e.end - e.begin != static_cast<uint64_t>(elems) * 2)
      throw std::runtime_error("Inkling2DsparkDraft: byte length mismatch for " + key);
    std::vector<uint16_t> buf(static_cast<size_t>(elems));
    f_.seekg(static_cast<std::streamoff>(data_base_ + e.begin), std::ios::beg);
    f_.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 2));
    if (!f_) throw std::runtime_error("Inkling2DsparkDraft: read failed for " + key);
    return buf;
  }

  core::DeviceBuffer<uint16_t> ReadDevBf16(const std::string& name, const std::vector<int64_t>& expect_shape) {
    const std::vector<uint16_t> h = ReadBf16(name, expect_shape);
    core::DeviceBuffer<uint16_t> d(h.size());
    d.CopyFromHost(h);
    return d;
  }

  QuantLinear ReadBf16Linear(const std::string& name, int64_t N, int64_t K) {
    QuantLinear q;
    q.layout = Layout::kBf16;
    q.N = N;
    q.K = K;
    q.bf16_w = ReadDevBf16(name, {N, K});
    return q;
  }

  static QuantLinear MakeMxfp8LinearFromBf16(const std::vector<uint16_t>& bf16, int64_t N, int64_t K, const char* hint) {
    std::vector<float> f(bf16.size());
    for (size_t i = 0; i < bf16.size(); ++i) f[i] = core::Bf16ToFloat(bf16[i]);
    std::vector<uint8_t> codes, scales;
    r4dx_convert::QuantizeMxfp8(f.data(), static_cast<int>(N), static_cast<int>(K), 8, codes, scales, hint);
    const std::vector<uint8_t> wq = r4dx_convert::PackMxfp8Codes(codes, static_cast<int>(N), static_cast<int>(K), 8);
    const std::vector<uint8_t> ws = r4dx_convert::PackMxfp8Scales(scales, static_cast<int>(N), static_cast<int>(K));
    QuantLinear q;
    q.layout = Layout::kMxfp8;
    q.N = N;
    q.K = K;
    q.mx_wq = core::DeviceBuffer<uint8_t>(wq.size());
    q.mx_wq.CopyFromHost(wq);
    q.mx_ws = core::DeviceBuffer<uint8_t>(ws.size());
    q.mx_ws.CopyFromHost(ws);
    return q;
  }

  QuantLinear ReadDraftLinear(const std::string& name, int64_t N, int64_t K, bool use_mxfp8) {
    if (!use_mxfp8) return ReadBf16Linear(name, N, K);
    const std::vector<uint16_t> h = ReadBf16(name, {N, K});
    return MakeMxfp8LinearFromBf16(h, N, K, name.c_str());
  }

 private:
  std::ifstream f_;
  uint64_t data_base_ = 0;
  std::string prefix_;
  std::unordered_map<std::string, StEntry> entries_;
};

}  // namespace

Inkling2DsparkDraft Inkling2DsparkDraft::Load(const std::string& safetensors_path, int64_t max_ctx) {
  SafetensorsReader r(safetensors_path);
  Inkling2DsparkDraft d;
  const Inkling2DsparkConfig& c = d.cfg_;
  const int64_t H = c.hidden_size, Q = c.num_attention_heads * c.head_dim, KV = c.num_key_value_heads * c.head_dim;
  const int64_t I = c.intermediate_size, R = c.markov_rank;

  // fuse_weight [4, 4] -> softmax per row in fp32
  {
    const std::vector<uint16_t> fw = r.ReadBf16("fuse_weight", {4, 4});
    for (int row = 0; row < 4; ++row) {
      float v[4], m = -1e30f;
      for (int j = 0; j < 4; ++j) {
        v[j] = core::Bf16ToFloat(fw[static_cast<size_t>(row * 4 + j)]);
        m = std::max(m, v[j]);
      }
      float s = 0.0f;
      for (int j = 0; j < 4; ++j) {
        v[j] = std::exp(v[j] - m);
        s += v[j];
      }
      for (int j = 0; j < 4; ++j) d.fuse_alpha_[static_cast<size_t>(row)][static_cast<size_t>(j)] = v[j] / s;
    }
  }

  d.mask_embed_ = r.ReadDevBf16("mask_embed", {H});
  d.norm_ = r.ReadDevBf16("norm.weight", {H});

  const char* bf16_env = std::getenv("R4DX_INK_DSPARK_BF16");
  const bool use_mxfp8 = !(bf16_env != nullptr && std::strcmp(bf16_env, "1") == 0);
  d.use_mxfp8_ = use_mxfp8;

  d.layers_.resize(static_cast<size_t>(c.num_layers));
  for (int64_t l = 0; l < c.num_layers; ++l) {
    Layer& L = d.layers_[static_cast<size_t>(l)];
    const std::string p = "layers." + std::to_string(l) + ".";
    L.dflare_norm = r.ReadDevBf16(p + "dflare_norm.weight", {H});
    L.input_layernorm = r.ReadDevBf16(p + "input_layernorm.weight", {H});
    L.post_attention_layernorm = r.ReadDevBf16(p + "post_attention_layernorm.weight", {H});
    L.q_norm = r.ReadDevBf16(p + "self_attn.q_norm.weight", {c.head_dim});
    L.k_norm = r.ReadDevBf16(p + "self_attn.k_norm.weight", {c.head_dim});
    L.k_norm_ctx = r.ReadDevBf16(p + "self_attn.k_norm_ctx.weight", {c.head_dim});
    // Stack q_proj + k_proj + v_proj into qkv_proj [Q + 2*KV, H]
    {
      const std::vector<uint16_t> qw = r.ReadBf16(p + "self_attn.q_proj.weight", {Q, H});
      const std::vector<uint16_t> kw = r.ReadBf16(p + "self_attn.k_proj.weight", {KV, H});
      const std::vector<uint16_t> vw = r.ReadBf16(p + "self_attn.v_proj.weight", {KV, H});
      std::vector<uint16_t> qkv;
      qkv.reserve(qw.size() + kw.size() + vw.size());
      qkv.insert(qkv.end(), qw.begin(), qw.end());
      qkv.insert(qkv.end(), kw.begin(), kw.end());
      qkv.insert(qkv.end(), vw.begin(), vw.end());
      if (use_mxfp8) {
        L.qkv_proj = SafetensorsReader::MakeMxfp8LinearFromBf16(qkv, Q + 2 * KV, H, (p + "self_attn.qkv_proj").c_str());
      } else {
        L.qkv_proj.layout = Layout::kBf16;
        L.qkv_proj.N = Q + 2 * KV;
        L.qkv_proj.K = H;
        L.qkv_proj.bf16_w = core::DeviceBuffer<uint16_t>(qkv.size());
        L.qkv_proj.bf16_w.CopyFromHost(qkv);
      }
    }
    L.o_proj = r.ReadDraftLinear(p + "self_attn.o_proj.weight", H, Q, use_mxfp8);
    // Stack k_proj_ctx + v_proj_ctx into kv_proj_ctx [2*KV, H]
    {
      const std::vector<uint16_t> kw = r.ReadBf16(p + "self_attn.k_proj_ctx.weight", {KV, H});
      const std::vector<uint16_t> vw = r.ReadBf16(p + "self_attn.v_proj_ctx.weight", {KV, H});
      std::vector<uint16_t> kvc;
      kvc.reserve(kw.size() + vw.size());
      kvc.insert(kvc.end(), kw.begin(), kw.end());
      kvc.insert(kvc.end(), vw.begin(), vw.end());
      if (use_mxfp8) {
        L.kv_proj_ctx = SafetensorsReader::MakeMxfp8LinearFromBf16(kvc, 2 * KV, H, (p + "self_attn.kv_proj_ctx").c_str());
      } else {
        L.kv_proj_ctx.layout = Layout::kBf16;
        L.kv_proj_ctx.N = 2 * KV;
        L.kv_proj_ctx.K = H;
        L.kv_proj_ctx.bf16_w = core::DeviceBuffer<uint16_t>(kvc.size());
        L.kv_proj_ctx.bf16_w.CopyFromHost(kvc);
      }
    }
    // Stack gate_proj + up_proj into gate_up_proj [2*I, H]
    {
      const std::vector<uint16_t> gp = r.ReadBf16(p + "mlp.gate_proj.weight", {I, H});
      const std::vector<uint16_t> up = r.ReadBf16(p + "mlp.up_proj.weight", {I, H});
      std::vector<uint16_t> gu;
      gu.reserve(gp.size() + up.size());
      gu.insert(gu.end(), gp.begin(), gp.end());
      gu.insert(gu.end(), up.begin(), up.end());
      if (use_mxfp8) {
        L.gate_up_proj = SafetensorsReader::MakeMxfp8LinearFromBf16(gu, 2 * I, H, (p + "mlp.gate_up_proj").c_str());
      } else {
        L.gate_up_proj.layout = Layout::kBf16;
        L.gate_up_proj.N = 2 * I;
        L.gate_up_proj.K = H;
        L.gate_up_proj.bf16_w = core::DeviceBuffer<uint16_t>(gu.size());
        L.gate_up_proj.bf16_w.CopyFromHost(gu);
      }
    }
    L.down_proj = r.ReadDraftLinear(p + "mlp.down_proj.weight", H, I, use_mxfp8);

    const bool local = c.is_local[static_cast<size_t>(l)];
    L.window = local ? static_cast<int>(c.sliding_window) : 0;
    L.slots = local ? static_cast<int>(std::min<int64_t>(max_ctx, 2048)) : static_cast<int>(max_ctx);
    const size_t kv_elems = static_cast<size_t>(L.slots) * static_cast<size_t>(KV);
    const char* kv_fp8_env = std::getenv("R4DX_INK_KV_FP8");
    const bool use_kv_fp8 = !local && kv_fp8_env != nullptr &&
                            (std::strcmp(kv_fp8_env, "1") == 0 || std::strcmp(kv_fp8_env, "on") == 0 ||
                             std::strcmp(kv_fp8_env, "true") == 0);
    L.kv_fp8 = use_kv_fp8;
    if (use_kv_fp8) {
      L.k_store_fp8 = core::DeviceBuffer<uint8_t>(kv_elems);
      L.v_store_fp8 = core::DeviceBuffer<uint8_t>(kv_elems);
    } else {
      L.k_store = core::DeviceBuffer<uint16_t>(kv_elems);
      L.v_store = core::DeviceBuffer<uint16_t>(kv_elems);
    }
  }

  // Recurrent Markov head
  d.markov_dflare_norm_ = r.ReadDevBf16("markov_head.dflare_norm.weight", {H});
  const char* mk_host_env = std::getenv("R4DX_INK_DSPARK_MARKOV_HOST");
  const bool markov_on_host = (mk_host_env != nullptr && std::strcmp(mk_host_env, "1") == 0);
  if (markov_on_host) {
    d.markov_w1_host_ = r.ReadBf16("markov_head.markov_w1.weight", {c.vocab_size, R});
  } else {
    d.markov_w1_dev_ = r.ReadDevBf16("markov_head.markov_w1.weight", {c.vocab_size, R});
  }
  d.rnn_proj_ = r.ReadBf16Linear("markov_head.rnn_proj.weight", 3 * R, 2 * R + 2 * H);
  {
    const std::vector<uint16_t> rw = r.ReadBf16("markov_head.rnn_proj.weight", {3 * R, 2 * R + 2 * H});
    const int64_t row_stride = 2 * R + 2 * H;
    std::vector<uint16_t> w2r(static_cast<size_t>(3 * R * 2 * R));
    std::vector<uint16_t> whead(static_cast<size_t>(3 * R * H));
    std::vector<uint16_t> wfrnn(static_cast<size_t>(3 * R * H));
    for (int64_t row = 0; row < 3 * R; ++row) {
      const uint16_t* src = rw.data() + row * row_stride;
      std::memcpy(w2r.data() + row * (2 * R), src, static_cast<size_t>(2 * R) * 2);
      std::memcpy(whead.data() + row * H, src + 2 * R, static_cast<size_t>(H) * 2);
      std::memcpy(wfrnn.data() + row * H, src + 2 * R + H, static_cast<size_t>(H) * 2);
    }
    d.rnn_w2r_ = core::DeviceBuffer<uint16_t>(w2r.size());
    d.rnn_w2r_.CopyFromHost(w2r);
    d.rnn_whead_ = core::DeviceBuffer<uint16_t>(whead.size());
    d.rnn_whead_.CopyFromHost(whead);
    d.rnn_wfrnn_ = core::DeviceBuffer<uint16_t>(wfrnn.size());
    d.rnn_wfrnn_.CopyFromHost(wfrnn);
  }
  d.rnn_bias_bf16_ = r.ReadDevBf16("markov_head.rnn_proj.bias", {3 * R});
  {
    const std::vector<uint16_t> hw = r.ReadBf16("markov_head.hidden_out.weight", {H, R});
    d.hidden_out_w_ = core::DeviceBuffer<uint16_t>(hw.size());
    d.hidden_out_w_.CopyFromHost(hw);
    d.hidden_out_w_t_host_.resize(static_cast<size_t>(R * H));
    for (int64_t h = 0; h < H; ++h) {
      for (int64_t rk = 0; rk < R; ++rk) {
        d.hidden_out_w_t_host_[static_cast<size_t>(rk * H + h)] = hw[static_cast<size_t>(h * R + rk)];
      }
    }
  }
  d.hidden_out_b_ = r.ReadDevBf16("markov_head.hidden_out.bias", {H});

  d.zero_state_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R));
  d.zero_state_.Zero();
  d.frnn_proj_ = core::DeviceBuffer<float>(static_cast<size_t>(3 * R));
  d.frnn_proj_.Zero();
  d.f_rnn_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(H));
  d.f_rnn_.Zero();
  d.prev_emb_host_ = core::PinnedBuffer<uint16_t>(static_cast<size_t>(R));
  d.draft_pos_host_ = core::PinnedBuffer<int64_t>(1);
  d.draft_anchor_host_ = core::PinnedBuffer<int32_t>(1);
  d.drafted_dev_ = core::DeviceBuffer<int32_t>(static_cast<size_t>(c.block_size));
  d.drafted_host_ = core::PinnedBuffer<int32_t>(static_cast<size_t>(c.block_size));
  d.draft_pos_dev_ = core::DeviceBuffer<int64_t>(1);
  d.draft_resid_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(c.block_size * H));
  d.draft_head_h_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(c.block_size * H));

  std::cerr << "[r4dx::model::Inkling2DsparkDraft] loaded " << safetensors_path << " (3 layers "
            << (use_mxfp8 ? "mxfp8" : "bf16") << ", block " << c.block_size
            << ", markov_rank " << R << ", markov_w1 " << (markov_on_host ? "host" : "vram")
            << " 103 MB, KV slots " << d.layers_[0].slots << "/"
            << d.layers_[1].slots << "/" << d.layers_[2].slots << ")\n";
  return d;
}

void Inkling2DsparkDraft::ReleaseDraftGraph() {
  if (draft_graph_exec_ != nullptr) {
    (void)hipGraphExecDestroy(reinterpret_cast<hipGraphExec_t>(draft_graph_exec_));
    draft_graph_exec_ = nullptr;
  }
  if (draft_graph_ != nullptr) {
    (void)hipGraphDestroy(reinterpret_cast<hipGraph_t>(draft_graph_));
    draft_graph_ = nullptr;
  }
  draft_graph_attempted_ = false;
  for (size_t i = 0; i < draft_full_exec_.size(); ++i) {
    if (draft_full_exec_[i] != nullptr) {
      (void)hipGraphExecDestroy(reinterpret_cast<hipGraphExec_t>(draft_full_exec_[i]));
      draft_full_exec_[i] = nullptr;
    }
    if (draft_full_graph_[i] != nullptr) {
      (void)hipGraphDestroy(reinterpret_cast<hipGraph_t>(draft_full_graph_[i]));
      draft_full_graph_[i] = nullptr;
    }
    draft_full_attempted_[i] = false;
  }
}

Inkling2DsparkDraft::~Inkling2DsparkDraft() { ReleaseDraftGraph(); }

Inkling2DsparkDraft::Inkling2DsparkDraft(Inkling2DsparkDraft&& other) noexcept
    : cfg_(other.cfg_),
      fuse_alpha_(other.fuse_alpha_),
      mask_embed_(std::move(other.mask_embed_)),
      norm_(std::move(other.norm_)),
      layers_(std::move(other.layers_)),
      markov_dflare_norm_(std::move(other.markov_dflare_norm_)),
      markov_w1_host_(std::move(other.markov_w1_host_)),
      markov_w1_dev_(std::move(other.markov_w1_dev_)),
      rnn_proj_(std::move(other.rnn_proj_)),
      rnn_bias_bf16_(std::move(other.rnn_bias_bf16_)),
      hidden_out_w_(std::move(other.hidden_out_w_)),
      hidden_out_w_t_host_(std::move(other.hidden_out_w_t_host_)),
      hidden_out_b_(std::move(other.hidden_out_b_)),
      has_folded_lm_head_(other.has_folded_lm_head_),
      use_mxfp8_(other.use_mxfp8_),
      fold_vl_(other.fold_vl_),
      fold_w_(std::move(other.fold_w_)),
      fold_b_(std::move(other.fold_b_)),
      rnn_w2r_(std::move(other.rnn_w2r_)),
      rnn_whead_(std::move(other.rnn_whead_)),
      rnn_wfrnn_(std::move(other.rnn_wfrnn_)),
      zero_state_(std::move(other.zero_state_)),
      frnn_proj_(std::move(other.frnn_proj_)),
      frnn_proj_ckpt_(std::move(other.frnn_proj_ckpt_)),
      frnn_proj_valid_(other.frnn_proj_valid_),
      ckpt_frnn_proj_valid_(other.ckpt_frnn_proj_valid_),
      f_rnn_(std::move(other.f_rnn_)),
      f_rnn_ckpt_(std::move(other.f_rnn_ckpt_)),
      prev_emb_host_(std::move(other.prev_emb_host_)),
      draft_pos_host_(std::move(other.draft_pos_host_)),
      draft_anchor_host_(std::move(other.draft_anchor_host_)),
      drafted_dev_(std::move(other.drafted_dev_)),
      drafted_host_(std::move(other.drafted_host_)),
      draft_pos_dev_(std::move(other.draft_pos_dev_)),
      draft_resid_(std::move(other.draft_resid_)),
      draft_head_h_(std::move(other.draft_head_h_)),
      draft_graph_(other.draft_graph_),
      draft_graph_exec_(other.draft_graph_exec_),
      draft_graph_attempted_(other.draft_graph_attempted_),
      draft_full_graph_(other.draft_full_graph_),
      draft_full_exec_(other.draft_full_exec_),
      draft_full_attempted_(other.draft_full_attempted_),
      n_injected_(other.n_injected_),
      ckpt_injected_(other.ckpt_injected_),
      batch_slots_(std::move(other.batch_slots_)),
      batch_draft_toks_dev_(std::move(other.batch_draft_toks_dev_)),
      batch_draft_toks_host_(std::move(other.batch_draft_toks_host_)),
      batch_zero_state_(std::move(other.batch_zero_state_)) {
  other.draft_graph_ = nullptr;
  other.draft_graph_exec_ = nullptr;
  other.draft_graph_attempted_ = false;
  other.draft_full_graph_.fill(nullptr);
  other.draft_full_exec_.fill(nullptr);
  other.draft_full_attempted_.fill(false);
}

Inkling2DsparkDraft& Inkling2DsparkDraft::operator=(Inkling2DsparkDraft&& other) noexcept {
  if (this == &other) return *this;
  ReleaseDraftGraph();
  cfg_ = other.cfg_;
  fuse_alpha_ = other.fuse_alpha_;
  mask_embed_ = std::move(other.mask_embed_);
  norm_ = std::move(other.norm_);
  layers_ = std::move(other.layers_);
  markov_dflare_norm_ = std::move(other.markov_dflare_norm_);
  markov_w1_host_ = std::move(other.markov_w1_host_);
  markov_w1_dev_ = std::move(other.markov_w1_dev_);
  rnn_proj_ = std::move(other.rnn_proj_);
  rnn_bias_bf16_ = std::move(other.rnn_bias_bf16_);
  hidden_out_w_ = std::move(other.hidden_out_w_);
  hidden_out_w_t_host_ = std::move(other.hidden_out_w_t_host_);
  hidden_out_b_ = std::move(other.hidden_out_b_);
  has_folded_lm_head_ = other.has_folded_lm_head_;
  use_mxfp8_ = other.use_mxfp8_;
  fold_vl_ = other.fold_vl_;
  fold_w_ = std::move(other.fold_w_);
  fold_b_ = std::move(other.fold_b_);
  rnn_w2r_ = std::move(other.rnn_w2r_);
  rnn_whead_ = std::move(other.rnn_whead_);
  rnn_wfrnn_ = std::move(other.rnn_wfrnn_);
  zero_state_ = std::move(other.zero_state_);
  frnn_proj_ = std::move(other.frnn_proj_);
  frnn_proj_ckpt_ = std::move(other.frnn_proj_ckpt_);
  frnn_proj_valid_ = other.frnn_proj_valid_;
  ckpt_frnn_proj_valid_ = other.ckpt_frnn_proj_valid_;
  f_rnn_ = std::move(other.f_rnn_);
  f_rnn_ckpt_ = std::move(other.f_rnn_ckpt_);
  prev_emb_host_ = std::move(other.prev_emb_host_);
  draft_pos_host_ = std::move(other.draft_pos_host_);
  draft_anchor_host_ = std::move(other.draft_anchor_host_);
  drafted_dev_ = std::move(other.drafted_dev_);
  drafted_host_ = std::move(other.drafted_host_);
  draft_pos_dev_ = std::move(other.draft_pos_dev_);
  draft_resid_ = std::move(other.draft_resid_);
  draft_head_h_ = std::move(other.draft_head_h_);
  draft_graph_ = other.draft_graph_;
  draft_graph_exec_ = other.draft_graph_exec_;
  draft_graph_attempted_ = other.draft_graph_attempted_;
  draft_full_graph_ = other.draft_full_graph_;
  draft_full_exec_ = other.draft_full_exec_;
  draft_full_attempted_ = other.draft_full_attempted_;
  n_injected_ = other.n_injected_;
  ckpt_injected_ = other.ckpt_injected_;
  batch_slots_ = std::move(other.batch_slots_);
  batch_draft_toks_dev_ = std::move(other.batch_draft_toks_dev_);
  batch_draft_toks_host_ = std::move(other.batch_draft_toks_host_);
  batch_zero_state_ = std::move(other.batch_zero_state_);
  other.draft_graph_ = nullptr;
  other.draft_graph_exec_ = nullptr;
  other.draft_graph_attempted_ = false;
  other.draft_full_graph_.fill(nullptr);
  other.draft_full_exec_.fill(nullptr);
  other.draft_full_attempted_.fill(false);
  return *this;
}

void Inkling2DsparkDraft::Reset() {
  n_injected_ = 0;
  ckpt_injected_ = -1;
  frnn_proj_valid_ = false;
  ckpt_frnn_proj_valid_ = false;
}

void Inkling2DsparkDraft::SaveCheckpoint(core::Stream& stream) {
  const hipStream_t sr = stream.get();
  if (f_rnn_ckpt_.empty()) f_rnn_ckpt_ = core::DeviceBuffer<uint16_t>(f_rnn_.size());
  R4DX_HIP_CHECK(hipMemcpyAsync(f_rnn_ckpt_.data(), f_rnn_.data(), f_rnn_.bytes(), hipMemcpyDeviceToDevice, sr));
  if (!frnn_proj_.empty()) {
    if (frnn_proj_ckpt_.empty()) frnn_proj_ckpt_ = core::DeviceBuffer<float>(frnn_proj_.size());
    R4DX_HIP_CHECK(
        hipMemcpyAsync(frnn_proj_ckpt_.data(), frnn_proj_.data(), frnn_proj_.bytes(), hipMemcpyDeviceToDevice, sr));
  }
  ckpt_frnn_proj_valid_ = frnn_proj_valid_;
  for (Layer& L : layers_) {
    if (L.window > 0) {
      if (L.k_store_ckpt.empty()) {
        L.k_store_ckpt = core::DeviceBuffer<uint16_t>(L.k_store.size());
        L.v_store_ckpt = core::DeviceBuffer<uint16_t>(L.v_store.size());
      }
      R4DX_HIP_CHECK(hipMemcpyAsync(L.k_store_ckpt.data(), L.k_store.data(), L.k_store.bytes(),
                                    hipMemcpyDeviceToDevice, sr));
      R4DX_HIP_CHECK(hipMemcpyAsync(L.v_store_ckpt.data(), L.v_store.data(), L.v_store.bytes(),
                                    hipMemcpyDeviceToDevice, sr));
    }
  }
  ckpt_injected_ = n_injected_;
}

void Inkling2DsparkDraft::RestoreCheckpoint(core::Stream& stream) {
  if (ckpt_injected_ < 0) return;
  const hipStream_t sr = stream.get();
  R4DX_HIP_CHECK(hipMemcpyAsync(f_rnn_.data(), f_rnn_ckpt_.data(), f_rnn_.bytes(), hipMemcpyDeviceToDevice, sr));
  if (ckpt_frnn_proj_valid_ && !frnn_proj_ckpt_.empty()) {
    R4DX_HIP_CHECK(
        hipMemcpyAsync(frnn_proj_.data(), frnn_proj_ckpt_.data(), frnn_proj_.bytes(), hipMemcpyDeviceToDevice, sr));
  }
  frnn_proj_valid_ = ckpt_frnn_proj_valid_;
  for (Layer& L : layers_) {
    if (L.window > 0 && !L.k_store_ckpt.empty()) {
      R4DX_HIP_CHECK(hipMemcpyAsync(L.k_store.data(), L.k_store_ckpt.data(), L.k_store.bytes(),
                                    hipMemcpyDeviceToDevice, sr));
      R4DX_HIP_CHECK(hipMemcpyAsync(L.v_store.data(), L.v_store_ckpt.data(), L.v_store.bytes(),
                                    hipMemcpyDeviceToDevice, sr));
    }
  }
  n_injected_ = ckpt_injected_;
}

void Inkling2DsparkDraft::InitBatchSlots(int num_slots, int64_t batch_ctx) {
  const int64_t H = cfg_.hidden_size, KV = cfg_.num_key_value_heads * cfg_.head_dim, R = cfg_.markov_rank;
  batch_slots_.clear();
  if (num_slots <= 0) return;
  batch_slots_.resize(static_cast<size_t>(num_slots));
  for (BatchSlot& bs : batch_slots_) {
    bs.layers.resize(layers_.size());
    for (size_t l = 0; l < layers_.size(); ++l) {
      const Layer& src = layers_[l];
      BatchSlotLayer& dst = bs.layers[l];
      dst.slots = (src.window > 0) ? src.slots : static_cast<int>(std::min<int64_t>(batch_ctx, src.slots));
      const size_t elems = static_cast<size_t>(dst.slots) * static_cast<size_t>(KV);
      if (src.kv_fp8) {
        dst.k_store_fp8 = core::DeviceBuffer<uint8_t>(elems);
        dst.v_store_fp8 = core::DeviceBuffer<uint8_t>(elems);
      } else {
        dst.k_store = core::DeviceBuffer<uint16_t>(elems);
        dst.v_store = core::DeviceBuffer<uint16_t>(elems);
      }
    }
    bs.f_rnn = core::DeviceBuffer<uint16_t>(static_cast<size_t>(H));
    bs.f_rnn.Zero();
    bs.frnn_proj = core::DeviceBuffer<float>(static_cast<size_t>(3 * R));
    bs.frnn_proj.Zero();
    bs.frnn_proj_valid = false;
    bs.n_injected = 0;
    bs.live = false;
  }
  batch_draft_toks_dev_ = core::DeviceBuffer<int32_t>(static_cast<size_t>(16 * 9));
  batch_draft_toks_host_ = core::PinnedBuffer<int32_t>(static_cast<size_t>(16 * 9));
  batch_zero_state_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(std::min(16, std::max(1, num_slots))) * R);
  batch_zero_state_.Zero();
}

void Inkling2DsparkDraft::BatchImport(int slot, core::Stream& stream) {
  if (slot < 0 || slot >= static_cast<int>(batch_slots_.size()))
    throw std::out_of_range("Inkling2DsparkDraft::BatchImport: slot out of range");
  BatchSlot& bs = batch_slots_[static_cast<size_t>(slot)];
  const hipStream_t sr = stream.get();
  const int64_t KV = cfg_.num_key_value_heads * cfg_.head_dim;
  for (size_t l = 0; l < layers_.size(); ++l) {
    const Layer& src = layers_[l];
    BatchSlotLayer& dst = bs.layers[l];
    const int64_t copy_rows =
        (src.window == 0) ? std::min<int64_t>(n_injected_, dst.slots)
                          : (n_injected_ <= dst.slots ? n_injected_ : static_cast<int64_t>(dst.slots));
    if (copy_rows > 0) {
      const size_t elems = static_cast<size_t>(copy_rows) * static_cast<size_t>(KV);
      if (src.kv_fp8) {
        R4DX_HIP_CHECK(hipMemcpyAsync(dst.k_store_fp8.data(), src.k_store_fp8.data(), elems,
                                      hipMemcpyDeviceToDevice, sr));
        R4DX_HIP_CHECK(hipMemcpyAsync(dst.v_store_fp8.data(), src.v_store_fp8.data(), elems,
                                      hipMemcpyDeviceToDevice, sr));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(dst.k_store.data(), src.k_store.data(), elems * sizeof(uint16_t),
                                      hipMemcpyDeviceToDevice, sr));
        R4DX_HIP_CHECK(hipMemcpyAsync(dst.v_store.data(), src.v_store.data(), elems * sizeof(uint16_t),
                                      hipMemcpyDeviceToDevice, sr));
      }
    }
  }
  R4DX_HIP_CHECK(hipMemcpyAsync(bs.f_rnn.data(), f_rnn_.data(), f_rnn_.bytes(), hipMemcpyDeviceToDevice, sr));
  if (frnn_proj_valid_ && !frnn_proj_.empty()) {
    R4DX_HIP_CHECK(
        hipMemcpyAsync(bs.frnn_proj.data(), frnn_proj_.data(), frnn_proj_.bytes(), hipMemcpyDeviceToDevice, sr));
  }
  bs.frnn_proj_valid = frnn_proj_valid_;
  bs.n_injected = n_injected_;
  bs.live = true;
}

void Inkling2DsparkDraft::BatchRelease(int slot) {
  if (slot < 0 || slot >= static_cast<int>(batch_slots_.size())) return;
  BatchSlot& bs = batch_slots_[static_cast<size_t>(slot)];
  bs.live = false;
  bs.frnn_proj_valid = false;
  bs.n_injected = 0;
}

void Inkling2DsparkDraft::InitFoldedLmHead(int64_t vl, core::Stream& stream, core::Arena& arena,
                                           const DsparkLmHeadBatchFn& lm_head_batch) {
  const int64_t H = cfg_.hidden_size, R = cfg_.markov_rank;
  if (vl <= 0 || vl % 16 != 0 || R % 64 != 0 || hidden_out_w_t_host_.empty()) return;
  const hipStream_t sr = stream.get();
  const int64_t s = P(sr);
  const size_t mark = arena.Mark();
  uint16_t* w_t_dev = arena.Alloc<uint16_t>(static_cast<size_t>(R * H), 16);
  R4DX_HIP_CHECK(hipMemcpyAsync(w_t_dev, hidden_out_w_t_host_.data(), static_cast<size_t>(R * H) * 2,
                                hipMemcpyHostToDevice, sr));
  uint16_t* tmp_fold_t = arena.Alloc<uint16_t>(static_cast<size_t>(R * vl), 16);
  lm_head_batch(w_t_dev, R, tmp_fold_t);

  core::DeviceBuffer<uint16_t> fold_bf16(static_cast<size_t>(vl * R));
  r4dx_inkling2_dspark_transpose_bf16(P(tmp_fold_t), P(fold_bf16.data()), R, vl, s);

  fold_b_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(vl));
  lm_head_batch(hidden_out_b_.data(), 1, fold_b_.data());

  stream.Synchronize();
  if (use_mxfp8_) {
    if ((R % 32) == 0 && DsparkEnvFlag("R4DX_INK_GPU_FOLD_MXFP8", true)) {
      fold_w_.layout = Layout::kMxfp8;
      fold_w_.N = vl;
      fold_w_.K = R;
      fold_w_.mx_wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(vl * R));
      fold_w_.mx_ws = core::DeviceBuffer<uint8_t>(static_cast<size_t>(vl * (R / 32)));
      r4dx_inkling2_quantize_pack_mxfp8_bf16(P(fold_bf16.data()), P(fold_w_.mx_wq.data()),
                                             P(fold_w_.mx_ws.data()), static_cast<int>(vl), static_cast<int>(R), s);
      stream.Synchronize();
    } else {
      std::vector<uint16_t> fold_h(static_cast<size_t>(vl * R));
      R4DX_HIP_CHECK(hipMemcpy(fold_h.data(), fold_bf16.data(), fold_bf16.bytes(), hipMemcpyDeviceToHost));
      fold_w_ = SafetensorsReader::MakeMxfp8LinearFromBf16(fold_h, vl, R, "dspark.fold_w");
    }
  } else {
    fold_w_.layout = Layout::kBf16;
    fold_w_.N = vl;
    fold_w_.K = R;
    fold_w_.bf16_w = std::move(fold_bf16);
  }
  arena.Rewind(mark);
  std::vector<uint16_t>().swap(hidden_out_w_t_host_);
  fold_vl_ = vl;
  has_folded_lm_head_ = true;
}

void Inkling2DsparkDraft::InjectTaps(const uint16_t* tap0, const uint16_t* tap1, const uint16_t* tap2,
                                     const uint16_t* tap3, int64_t n, int64_t pos0, core::Stream& stream,
                                     core::Arena& arena, int batch_slot) {
  if (n <= 0) return;
  BatchSlot* bslot = (batch_slot >= 0) ? &batch_slots_.at(static_cast<size_t>(batch_slot)) : nullptr;
  core::DeviceBuffer<uint16_t>& active_frnn = bslot ? bslot->f_rnn : f_rnn_;
  core::DeviceBuffer<float>& active_frnn_proj = bslot ? bslot->frnn_proj : frnn_proj_;
  bool& active_frnn_valid = bslot ? bslot->frnn_proj_valid : frnn_proj_valid_;
  int64_t& active_injected = bslot ? bslot->n_injected : n_injected_;
  const auto layer_slots = [&](size_t l) -> int {
    return bslot ? bslot->layers[l].slots : layers_[l].slots;
  };
  const auto layer_k = [&](size_t l) -> int64_t {
    const Layer& L = layers_[l];
    return L.kv_fp8 ? P(bslot ? bslot->layers[l].k_store_fp8.data() : L.k_store_fp8.data())
                    : P(bslot ? bslot->layers[l].k_store.data() : L.k_store.data());
  };
  const auto layer_v = [&](size_t l) -> int64_t {
    const Layer& L = layers_[l];
    return L.kv_fp8 ? P(bslot ? bslot->layers[l].v_store_fp8.data() : L.v_store_fp8.data())
                    : P(bslot ? bslot->layers[l].v_store.data() : L.v_store.data());
  };
  const hipStream_t sr = stream.get();
  const int64_t s = P(sr);
  const int64_t H = cfg_.hidden_size, KV = cfg_.num_key_value_heads * cfg_.head_dim, R = cfg_.markov_rank;
  const size_t mark = arena.Mark();
  if (cfg_.num_layers == 3 && DsparkEnvFlag("R4DX_INK_DSPARK_FUSE_INJECT", true)) {
    uint16_t* ctx_all = arena.Alloc<uint16_t>(static_cast<size_t>(3 * n * H), 16);
    uint16_t* ctx3_tmp = (n > 1) ? arena.Alloc<uint16_t>(static_cast<size_t>(n * H), 16) : nullptr;
    uint16_t* kv_cat_all = arena.Alloc<uint16_t>(static_cast<size_t>(3 * n * 2 * KV), 16);

    float coeffs[16];
    int64_t weights[4];
    int64_t outs[4];
    for (int l = 0; l < 4; ++l) {
      for (int j = 0; j < 4; ++j) coeffs[l * 4 + j] = fuse_alpha_[static_cast<size_t>(l)][static_cast<size_t>(j)];
      weights[l] = (l < 3) ? P(layers_[static_cast<size_t>(l)].dflare_norm.data()) : P(markov_dflare_norm_.data());
      outs[l] = (l < 3) ? P(ctx_all + static_cast<size_t>(l) * n * H)
                        : ((n == 1) ? P(active_frnn.data()) : P(ctx3_tmp));
    }
    r4dx_inkling2_dspark_mix4_rmsnorm_bf16(P(tap0), P(tap1), P(tap2), P(tap3), coeffs, weights, outs,
                                           static_cast<int>(n), static_cast<int>(H), cfg_.rms_norm_eps, s);
    if (n > 1) {
      R4DX_HIP_CHECK(hipMemcpyAsync(active_frnn.data(), ctx3_tmp + (n - 1) * H, static_cast<size_t>(H) * 2,
                                    hipMemcpyDeviceToDevice, sr));
    }

    R4dxInkling2DsparkCtxKvArgs ca{};
    ca.n_layers = 3;
    ca.T = static_cast<int>(n);
    ca.kv_heads = static_cast<int>(cfg_.num_key_value_heads);
    ca.head_dim = static_cast<int>(cfg_.head_dim);
    ca.pos0 = pos0;
    ca.rope_theta = cfg_.rope_theta;
    ca.eps = cfg_.rms_norm_eps;
    for (int l = 0; l < 3; ++l) {
      const size_t lu = static_cast<size_t>(l);
      Layer& L = layers_[lu];
      uint16_t* kv_cat = kv_cat_all + static_cast<size_t>(l) * n * 2 * KV;
      ApplyLinear(sr, arena, L.kv_proj_ctx, ctx_all + static_cast<size_t>(l) * n * H, kv_cat, n);
      ca.slots[l] = layer_slots(lu);
      ca.kv_fp8[l] = L.kv_fp8 ? 1 : 0;
      ca.kv_in[l] = P(kv_cat);
      ca.k_norm[l] = P(L.k_norm_ctx.data());
      ca.v_norm[l] = 0;
      ca.k_store[l] = layer_k(lu);
      ca.v_store[l] = layer_v(lu);
    }
    r4dx_inkling2_dspark_ctx_kv_write(&ca, s);
  } else {
    uint16_t* ctx = arena.Alloc<uint16_t>(static_cast<size_t>(n * H), 16);
    uint16_t* kv_cat = arena.Alloc<uint16_t>(static_cast<size_t>(n * 2 * KV), 16);
    uint16_t* k = (n == 1) ? kv_cat : arena.Alloc<uint16_t>(static_cast<size_t>(n * KV), 16);
    uint16_t* v = (n == 1) ? (kv_cat + KV) : arena.Alloc<uint16_t>(static_cast<size_t>(n * KV), 16);

    for (int64_t l = 0; l < cfg_.num_layers; ++l) {
      const size_t lu = static_cast<size_t>(l);
      Layer& L = layers_[lu];
      const auto& al = fuse_alpha_[lu];
      r4dx_inkling2_dspark_mix_rmsnorm_bf16(P(tap0), P(tap1), P(tap2), P(tap3), al[0], al[1], al[2], al[3],
                                            P(L.dflare_norm.data()), P(ctx), static_cast<int>(n), static_cast<int>(H),
                                            cfg_.rms_norm_eps, s);
      ApplyLinear(sr, arena, L.kv_proj_ctx, ctx, kv_cat, n);
      if (n > 1) {
        r4dx_inkling2_qgrkv_split_bf16(P(kv_cat), 2 * KV, P(k), 0, KV, P(v), KV, KV, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                       static_cast<int>(n), s);
      }
      r4dx_inkling2_dspark_head_norm_rope_bf16(P(k), KV, P(L.k_norm_ctx.data()), static_cast<int>(n),
                                               static_cast<int>(cfg_.num_key_value_heads), static_cast<int>(cfg_.head_dim),
                                               pos0, cfg_.rope_theta, cfg_.rms_norm_eps, s);
      if (L.kv_fp8) {
        r4dx_inkling2_dspark_kv_write_fp8(P(k), P(v), layer_k(lu), layer_v(lu), static_cast<int>(n),
                                          static_cast<int>(cfg_.num_key_value_heads),
                                          static_cast<int>(cfg_.head_dim), pos0, layer_slots(lu), s);
      } else {
        r4dx_inkling2_dspark_kv_write_bf16(P(k), P(v), layer_k(lu), layer_v(lu), static_cast<int>(n),
                                           static_cast<int>(cfg_.num_key_value_heads), static_cast<int>(cfg_.head_dim),
                                           pos0, layer_slots(lu), s);
      }
    }
    // Update active_frnn from the last committed token (row n - 1).
    const auto& al3 = fuse_alpha_[3];
    const int64_t last_off = (n - 1) * H;
    r4dx_inkling2_dspark_mix_rmsnorm_bf16(P(tap0 + last_off), P(tap1 + last_off), P(tap2 + last_off),
                                          P(tap3 + last_off), al3[0], al3[1], al3[2], al3[3],
                                          P(markov_dflare_norm_.data()), P(active_frnn.data()), 1, static_cast<int>(H),
                                          cfg_.rms_norm_eps, s);
  }
  if (DsparkEnvFlag("R4DX_INK_DSPARK_SPLIT_RNN", true) && !rnn_wfrnn_.empty() && !active_frnn_proj.empty()) {
    r4dx_inkling2_dense_bf16(P(active_frnn.data()), H, P(rnn_wfrnn_.data()), P(active_frnn_proj.data()), 0, 3 * R, 1,
                             static_cast<int>(3 * R), static_cast<int>(H), s);
    active_frnn_valid = true;
  } else {
    active_frnn_valid = false;
  }
  arena.Rewind(mark);
  active_injected = pos0 + n;
}

void Inkling2DsparkDraft::InjectTapsBatch(const uint16_t* tap0, const uint16_t* tap1, const uint16_t* tap2,
                                          const uint16_t* tap3, const std::vector<InjectTapsBatchItem>& items,
                                          core::Stream& stream, core::Arena& arena) {
  if (items.empty()) return;
  if (items.size() == 1 || items.size() > 16 || cfg_.num_layers != 3 ||
      !DsparkEnvFlag("R4DX_INK_DSPARK_FUSE_INJECT", true)) {
    for (const InjectTapsBatchItem& it : items) {
      if (it.n_keep <= 0) continue;
      const int64_t off = static_cast<int64_t>(it.row_off) * cfg_.hidden_size;
      InjectTaps(tap0 + off, tap1 + off, tap2 + off, tap3 + off, it.n_keep, it.pos0, stream, arena, it.batch_slot);
    }
    return;
  }

  const int N = static_cast<int>(items.size());
  int total_keep = 0;
  R4dxInkling2BatchDesc desc{};
  desc.n_seqs = N;
  for (int i = 0; i < N; ++i) {
    const InjectTapsBatchItem& it = items[static_cast<size_t>(i)];
    if (it.n_keep <= 0) {
      throw std::invalid_argument("Inkling2DsparkDraft::InjectTapsBatch: n_keep must be > 0");
    }
    desc.row_off[i] = it.row_off;
    desc.len[i] = it.n_keep;
    desc.pos0[i] = static_cast<int>(it.pos0);
    desc.slot[i] = i;
    total_keep += it.n_keep;
  }
  desc.total_rows = total_keep;

  const hipStream_t sr = stream.get();
  const int64_t s = P(sr);
  const int64_t H = cfg_.hidden_size, KV = cfg_.num_key_value_heads * cfg_.head_dim, R = cfg_.markov_rank;
  const size_t mark = arena.Mark();

  uint16_t* ctx_all = arena.Alloc<uint16_t>(static_cast<size_t>(3 * total_keep * H), 16);
  uint16_t* frnn_tmp = arena.Alloc<uint16_t>(static_cast<size_t>(N * H), 16);
  uint16_t* kv_cat_all = arena.Alloc<uint16_t>(static_cast<size_t>(3 * total_keep * 2 * KV), 16);

  float coeffs[16];
  int64_t weights[4];
  int64_t outs[4];
  for (int l = 0; l < 4; ++l) {
    for (int j = 0; j < 4; ++j) coeffs[l * 4 + j] = fuse_alpha_[static_cast<size_t>(l)][static_cast<size_t>(j)];
    weights[l] = (l < 3) ? P(layers_[static_cast<size_t>(l)].dflare_norm.data()) : P(markov_dflare_norm_.data());
    outs[l] = (l < 3) ? P(ctx_all + static_cast<size_t>(l) * total_keep * H) : P(frnn_tmp);
  }
  r4dx_inkling2_dspark_mix4_rmsnorm_batch_bf16(P(tap0), P(tap1), P(tap2), P(tap3), coeffs, weights, outs, &desc, s,
                                               static_cast<int>(H), cfg_.rms_norm_eps);

  R4dxInkling2DsparkCtxKvBatchArgs ca{};
  ca.n_layers = 3;
  ca.kv_heads = static_cast<int>(cfg_.num_key_value_heads);
  ca.head_dim = static_cast<int>(cfg_.head_dim);
  ca.rope_theta = cfg_.rope_theta;
  ca.eps = cfg_.rms_norm_eps;
  ca.desc = desc;

  R4dxInkling2Ptrs16 frnn_ptrs{};
  R4dxInkling2Ptrs16 frnn_proj_ptrs{};
  for (int i = 0; i < N; ++i) {
    BatchSlot& bs = batch_slots_.at(static_cast<size_t>(items[static_cast<size_t>(i)].batch_slot));
    frnn_ptrs.p[i] = P(bs.f_rnn.data());
    frnn_proj_ptrs.p[i] = P(bs.frnn_proj.data());
  }

  for (int l = 0; l < 3; ++l) {
    const size_t lu = static_cast<size_t>(l);
    Layer& L = layers_[lu];
    uint16_t* kv_cat = kv_cat_all + static_cast<size_t>(l) * total_keep * 2 * KV;
    ApplyLinear(sr, arena, L.kv_proj_ctx, ctx_all + static_cast<size_t>(l) * total_keep * H, kv_cat, total_keep);
    ca.slots[l] = batch_slots_.at(static_cast<size_t>(items[0].batch_slot)).layers[lu].slots;
    ca.kv_fp8[l] = L.kv_fp8 ? 1 : 0;
    ca.kv_in[l] = P(kv_cat);
    ca.k_norm[l] = P(L.k_norm_ctx.data());
    ca.v_norm[l] = 0;
    for (int i = 0; i < N; ++i) {
      BatchSlot& bs = batch_slots_.at(static_cast<size_t>(items[static_cast<size_t>(i)].batch_slot));
      ca.k_stores[l].p[i] = L.kv_fp8 ? P(bs.layers[lu].k_store_fp8.data()) : P(bs.layers[lu].k_store.data());
      ca.v_stores[l].p[i] = L.kv_fp8 ? P(bs.layers[lu].v_store_fp8.data()) : P(bs.layers[lu].v_store.data());
    }
  }
  r4dx_inkling2_dspark_ctx_kv_write_batch(&ca, s);
  r4dx_inkling2_dspark_scatter_rows_bf16(P(frnn_tmp), &frnn_ptrs, N, static_cast<int>(H), s);

  const bool split_rnn = DsparkEnvFlag("R4DX_INK_DSPARK_SPLIT_RNN", true) && !rnn_wfrnn_.empty();
  if (split_rnn) {
    float* frnn_proj_tmp = arena.Alloc<float>(static_cast<size_t>(N * 3 * R), 16);
    r4dx_inkling2_dense_bf16(P(frnn_tmp), H, P(rnn_wfrnn_.data()), P(frnn_proj_tmp), 0, 3 * R, N,
                             static_cast<int>(3 * R), static_cast<int>(H), s);
    r4dx_inkling2_dspark_scatter_rows_f32(P(frnn_proj_tmp), &frnn_proj_ptrs, N, static_cast<int>(3 * R), s);
  }
  arena.Rewind(mark);
  for (const InjectTapsBatchItem& it : items) {
    BatchSlot& bs = batch_slots_.at(static_cast<size_t>(it.batch_slot));
    bs.frnn_proj_valid = split_rnn;
    bs.n_injected = it.pos0 + it.n_keep;
  }
}

std::vector<int32_t> Inkling2DsparkDraft::DraftGreedy(int32_t anchor_token, int64_t anchor_pos, int64_t max_steps,
                                                      core::Stream& stream, core::Arena& arena,
                                                      const DsparkAnchorEmbedFn& embed_anchor,
                                                      const DsparkLmHeadArgmaxFn& lm_head_argmax,
                                                      const DsparkLmHeadBatchFn& lm_head_batch,
                                                      const DsparkLogitsArgmaxFn& logits_argmax,
                                                      const DsparkLogitsArgmaxAsyncFn& logits_argmax_async,
                                                      bool* replayed_full_graph_out, int batch_slot) {
  if (replayed_full_graph_out != nullptr) *replayed_full_graph_out = false;
  BatchSlot* bslot = (batch_slot >= 0) ? &batch_slots_.at(static_cast<size_t>(batch_slot)) : nullptr;
  core::DeviceBuffer<uint16_t>& active_frnn = bslot ? bslot->f_rnn : f_rnn_;
  core::DeviceBuffer<float>& active_frnn_proj = bslot ? bslot->frnn_proj : frnn_proj_;
  bool& active_frnn_valid = bslot ? bslot->frnn_proj_valid : frnn_proj_valid_;
  const int64_t active_injected = bslot ? bslot->n_injected : n_injected_;
  const auto layer_slots = [&](size_t l) -> int {
    return bslot ? bslot->layers[l].slots : layers_[l].slots;
  };
  const auto layer_k = [&](size_t l) -> int64_t {
    const Layer& L = layers_[l];
    return L.kv_fp8 ? P(bslot ? bslot->layers[l].k_store_fp8.data() : L.k_store_fp8.data())
                    : P(bslot ? bslot->layers[l].k_store.data() : L.k_store.data());
  };
  const auto layer_v = [&](size_t l) -> int64_t {
    const Layer& L = layers_[l];
    return L.kv_fp8 ? P(bslot ? bslot->layers[l].v_store_fp8.data() : L.v_store_fp8.data())
                    : P(bslot ? bslot->layers[l].v_store.data() : L.v_store.data());
  };
  const hipStream_t sr = stream.get();
  const int64_t s = P(sr);
  const int64_t B = cfg_.block_size;
  const int64_t n_spec = B - 1;
  const int64_t n_steps = (max_steps > 0 && max_steps < n_spec) ? max_steps : n_spec;
  const int64_t H = cfg_.hidden_size, Q = cfg_.num_attention_heads * cfg_.head_dim;
  const int64_t KV = cfg_.num_key_value_heads * cfg_.head_dim, I = cfg_.intermediate_size, R = cfg_.markov_rank;
  const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
  const size_t mark = arena.Mark();

  const bool graph_ok = (batch_slot < 0) && DsparkEnvFlag("R4DX_INK_DSPARK_GRAPH", true);
  const bool full_graph_ok = graph_ok && DsparkEnvFlag("R4DX_INK_DSPARK_FULL_GRAPH", true);
  const bool split_rnn = DsparkEnvFlag("R4DX_INK_DSPARK_SPLIT_RNN", true) && !rnn_w2r_.empty() &&
                         !rnn_whead_.empty() && !rnn_wfrnn_.empty();
  const bool use_folded = has_folded_lm_head_ && static_cast<bool>(lm_head_batch) && static_cast<bool>(logits_argmax);
  const bool can_async_folded = use_folded && !markov_w1_dev_.empty() && static_cast<bool>(logits_argmax_async);

  uint16_t* resid = draft_resid_.data();
  uint16_t* head_h = draft_head_h_.data();
  embed_anchor(anchor_token, resid);

  auto run_body = [&](bool use_pos_dev) {
    const size_t body_mark = arena.Mark();
    uint16_t* x = arena.Alloc<uint16_t>(static_cast<size_t>(B * H), 16);
    uint16_t* qkv = arena.Alloc<uint16_t>(static_cast<size_t>(B * (Q + 2 * KV)), 16);
    uint16_t* q = arena.Alloc<uint16_t>(static_cast<size_t>(B * Q), 16);
    uint16_t* k = arena.Alloc<uint16_t>(static_cast<size_t>(B * KV), 16);
    uint16_t* v = arena.Alloc<uint16_t>(static_cast<size_t>(B * KV), 16);
    uint16_t* ao = arena.Alloc<uint16_t>(static_cast<size_t>(B * Q), 16);
    uint16_t* o = arena.Alloc<uint16_t>(static_cast<size_t>(B * H), 16);
    uint16_t* gu = arena.Alloc<uint16_t>(static_cast<size_t>(B * 2 * I), 16);
    uint16_t* act = arena.Alloc<uint16_t>(static_cast<size_t>(B * I), 16);
    r4dx_inkling2_dspark_fill_mask_bf16(P(resid), P(mask_embed_.data()), static_cast<int>(B), static_cast<int>(H), s);
    for (int64_t l = 0; l < cfg_.num_layers; ++l) {
      const size_t lu = static_cast<size_t>(l);
      const Layer& L = layers_[lu];
      r4dx_rmsnorm_plain_bf16(P(resid), P(L.input_layernorm.data()), P(x), B, H, cfg_.rms_norm_eps, 0, s);
      ApplyLinear(sr, arena, L.qkv_proj, x, qkv, B);
      r4dx_inkling2_qgrkv_split_bf16(P(qkv), Q + 2 * KV, P(q), 0, Q, P(k), Q, KV, P(v), Q + KV, KV, 0, 0, 0, 0, 0, 0,
                                     static_cast<int>(B), s);
      if (use_pos_dev) {
        r4dx_inkling2_dspark_head_norm_rope_posdev_bf16(P(q), Q, P(L.q_norm.data()), static_cast<int>(B),
                                                        static_cast<int>(cfg_.num_attention_heads),
                                                        static_cast<int>(cfg_.head_dim), P(draft_pos_dev_.data()),
                                                        cfg_.rope_theta, cfg_.rms_norm_eps, s);
        r4dx_inkling2_dspark_head_norm_rope_posdev_bf16(P(k), KV, P(L.k_norm.data()), static_cast<int>(B),
                                                        static_cast<int>(cfg_.num_key_value_heads),
                                                        static_cast<int>(cfg_.head_dim), P(draft_pos_dev_.data()),
                                                        cfg_.rope_theta, cfg_.rms_norm_eps, s);
        if (L.kv_fp8) {
          r4dx_inkling2_dspark_attn_fp8kv(P(q), P(k), P(v), layer_k(lu), layer_v(lu), P(ao),
                                          static_cast<int>(B), static_cast<int>(cfg_.num_attention_heads),
                                          static_cast<int>(cfg_.num_key_value_heads), static_cast<int>(cfg_.head_dim),
                                          0, P(draft_pos_dev_.data()), L.window, layer_slots(lu), scale, s);
        } else {
          r4dx_inkling2_dspark_attn_posdev_bf16(P(q), P(k), P(v), layer_k(lu), layer_v(lu), P(ao),
                                                static_cast<int>(B), static_cast<int>(cfg_.num_attention_heads),
                                                static_cast<int>(cfg_.num_key_value_heads),
                                                static_cast<int>(cfg_.head_dim), P(draft_pos_dev_.data()), L.window,
                                                layer_slots(lu), scale, s);
        }
      } else {
        r4dx_inkling2_dspark_head_norm_rope_bf16(P(q), Q, P(L.q_norm.data()), static_cast<int>(B),
                                                 static_cast<int>(cfg_.num_attention_heads),
                                                 static_cast<int>(cfg_.head_dim), anchor_pos, cfg_.rope_theta,
                                                 cfg_.rms_norm_eps, s);
        r4dx_inkling2_dspark_head_norm_rope_bf16(P(k), KV, P(L.k_norm.data()), static_cast<int>(B),
                                                 static_cast<int>(cfg_.num_key_value_heads),
                                                 static_cast<int>(cfg_.head_dim), anchor_pos, cfg_.rope_theta,
                                                 cfg_.rms_norm_eps, s);
        if (L.kv_fp8) {
          r4dx_inkling2_dspark_attn_fp8kv(P(q), P(k), P(v), layer_k(lu), layer_v(lu), P(ao),
                                          static_cast<int>(B), static_cast<int>(cfg_.num_attention_heads),
                                          static_cast<int>(cfg_.num_key_value_heads), static_cast<int>(cfg_.head_dim),
                                          static_cast<int>(active_injected), 0, L.window, layer_slots(lu), scale, s);
        } else {
          r4dx_inkling2_dspark_attn_bf16(P(q), P(k), P(v), layer_k(lu), layer_v(lu), P(ao),
                                         static_cast<int>(B), static_cast<int>(cfg_.num_attention_heads),
                                         static_cast<int>(cfg_.num_key_value_heads), static_cast<int>(cfg_.head_dim),
                                         static_cast<int>(active_injected), L.window, layer_slots(lu), scale, s);
        }
      }
      ApplyLinear(sr, arena, L.o_proj, ao, o, B);
      r4dx_residual_add_bf16(P(resid), P(o), P(resid), B * H, s);
      r4dx_rmsnorm_plain_bf16(P(resid), P(L.post_attention_layernorm.data()), P(x), B, H, cfg_.rms_norm_eps, 0, s);
      ApplyLinear(sr, arena, L.gate_up_proj, x, gu, B);
      r4dx_silu_mul_bf16(P(gu), P(act), B, I, 2 * I, s);
      ApplyLinear(sr, arena, L.down_proj, act, o, B);
      r4dx_residual_add_bf16(P(resid), P(o), P(resid), B * H, s);
    }
    r4dx_rmsnorm_plain_bf16(P(resid), P(norm_.data()), P(head_h), B, H, cfg_.rms_norm_eps, 0, s);
    arena.Rewind(body_mark);
  };

  auto run_async_folded_tail = [&](int32_t* drafted_dev) {
    uint16_t* base_lg = arena.Alloc<uint16_t>(static_cast<size_t>(n_steps * fold_vl_), 16);
    uint16_t* delta_lg = arena.Alloc<uint16_t>(static_cast<size_t>(fold_vl_), 16);
    uint16_t* latent = arena.Alloc<uint16_t>(static_cast<size_t>(R), 16);
    lm_head_batch(head_h + H, n_steps, base_lg);
    if (split_rnn) {
      uint16_t* st0 = arena.Alloc<uint16_t>(static_cast<size_t>(R), 16);
      uint16_t* st1 = arena.Alloc<uint16_t>(static_cast<size_t>(R), 16);
      float* head_proj = arena.Alloc<float>(static_cast<size_t>(n_steps * 3 * R), 16);
      r4dx_inkling2_dense_bf16(P(head_h + H), H, P(rnn_whead_.data()), P(head_proj), 0, 3 * R,
                               static_cast<int>(n_steps), static_cast<int>(3 * R), static_cast<int>(H), s);
      for (int64_t i = 0; i < n_steps; ++i) {
        const uint16_t* s_in = (i == 0) ? zero_state_.data() : ((i & 1) ? st0 : st1);
        uint16_t* s_out = (i & 1) ? st1 : st0;
        r4dx_inkling2_dspark_markov_step_bf16(P(markov_w1_dev_.data()), P(drafted_dev + i), cfg_.vocab_size, P(s_in),
                                              P(head_proj + i * 3 * R), P(active_frnn_proj.data()), P(rnn_w2r_.data()),
                                              P(rnn_bias_bf16_.data()), P(s_out), P(latent), static_cast<int>(R), s);
        ApplyLinear(sr, arena, fold_w_, latent, delta_lg, 1);
        logits_argmax_async(base_lg + i * fold_vl_, delta_lg, fold_b_.data(), drafted_dev + i + 1);
      }
    } else {
      uint16_t* rnn_in = arena.Alloc<uint16_t>(static_cast<size_t>(2 * R + 2 * H), 16);
      uint16_t* raw_bf16 = arena.Alloc<uint16_t>(static_cast<size_t>(3 * R), 16);
      for (int64_t i = 0; i < n_steps; ++i) {
        r4dx_inkling2_dspark_markov_prep_dev_bf16(P(rnn_in), P(markov_w1_dev_.data()), P(drafted_dev + i),
                                                  cfg_.vocab_size, P(head_h + (i + 1) * H),
                                                  i == 0 ? P(active_frnn.data()) : 0, i == 0 ? 1 : 0, static_cast<int>(R),
                                                  static_cast<int>(H), s);
        ApplyLinear(sr, arena, rnn_proj_, rnn_in, raw_bf16, 1);
        r4dx_inkling2_dspark_markov_gate_bf16(P(raw_bf16), P(rnn_bias_bf16_.data()), P(rnn_in), P(rnn_in), P(latent),
                                              static_cast<int>(R), s);
        ApplyLinear(sr, arena, fold_w_, latent, delta_lg, 1);
        logits_argmax_async(base_lg + i * fold_vl_, delta_lg, fold_b_.data(), drafted_dev + i + 1);
      }
    }
  };

  if (split_rnn && !active_frnn_valid) {
    r4dx_inkling2_dense_bf16(P(active_frnn.data()), H, P(rnn_wfrnn_.data()), P(active_frnn_proj.data()), 0, 3 * R, 1,
                             static_cast<int>(3 * R), static_cast<int>(H), s);
    active_frnn_valid = true;
  }

  // P2.3: full-round HIP graph capture (body + lm_head_batch + Markov + fold_w + argmax_async) when eligible.
  if (full_graph_ok && can_async_folded && active_injected == anchor_pos && mark == 0 && n_steps >= 1 && n_steps <= 8) {
    *draft_pos_host_.data() = anchor_pos;
    *draft_anchor_host_.data() = anchor_token;
    R4DX_HIP_CHECK(hipMemcpyAsync(draft_pos_dev_.data(), draft_pos_host_.data(), sizeof(int64_t),
                                  hipMemcpyHostToDevice, sr));
    R4DX_HIP_CHECK(hipMemcpyAsync(drafted_dev_.data(), draft_anchor_host_.data(), sizeof(int32_t),
                                  hipMemcpyHostToDevice, sr));
    const size_t gi = static_cast<size_t>(n_steps);
    bool launched = false;
    bool just_captured = false;
    if (draft_full_exec_[gi] != nullptr) {
      R4DX_HIP_CHECK(hipGraphLaunch(reinterpret_cast<hipGraphExec_t>(draft_full_exec_[gi]), sr));
      launched = true;
    } else if (!draft_full_attempted_[gi]) {
      draft_full_attempted_[gi] = true;
      hipGraph_t g = nullptr;
      hipGraphExec_t ge = nullptr;
      const hipError_t berr = hipStreamBeginCapture(sr, hipStreamCaptureModeRelaxed);
      if (berr == hipSuccess) {
        run_body(true);
        run_async_folded_tail(drafted_dev_.data());
        const hipError_t eerr = hipStreamEndCapture(sr, &g);
        if (eerr == hipSuccess && g != nullptr && hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess) {
          draft_full_graph_[gi] = reinterpret_cast<void*>(g);
          draft_full_exec_[gi] = reinterpret_cast<void*>(ge);
          R4DX_HIP_CHECK(hipGraphLaunch(ge, sr));
          launched = true;
          just_captured = true;
        } else {
          if (g != nullptr) (void)hipGraphDestroy(g);
        }
      }
    }
    if (launched) {
      if (replayed_full_graph_out != nullptr && !just_captured) *replayed_full_graph_out = true;
      R4DX_HIP_CHECK(hipMemcpyAsync(drafted_host_.data(), drafted_dev_.data() + 1,
                                    static_cast<size_t>(n_steps) * sizeof(int32_t), hipMemcpyDeviceToHost, sr));
      stream.Synchronize();
      arena.Rewind(mark);
      return std::vector<int32_t>(drafted_host_.data(), drafted_host_.data() + n_steps);
    }
  }

  if (graph_ok && n_injected_ == anchor_pos && mark == 0) {
    *draft_pos_host_.data() = anchor_pos;
    R4DX_HIP_CHECK(hipMemcpyAsync(draft_pos_dev_.data(), draft_pos_host_.data(), sizeof(int64_t),
                                  hipMemcpyHostToDevice, sr));
    if (draft_graph_exec_ != nullptr) {
      R4DX_HIP_CHECK(hipGraphLaunch(reinterpret_cast<hipGraphExec_t>(draft_graph_exec_), sr));
    } else if (!draft_graph_attempted_) {
      draft_graph_attempted_ = true;
      hipGraph_t g = nullptr;
      hipGraphExec_t ge = nullptr;
      const hipError_t berr = hipStreamBeginCapture(sr, hipStreamCaptureModeRelaxed);
      if (berr == hipSuccess) {
        run_body(true);
        const hipError_t eerr = hipStreamEndCapture(sr, &g);
        if (eerr == hipSuccess && g != nullptr && hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess) {
          draft_graph_ = reinterpret_cast<void*>(g);
          draft_graph_exec_ = reinterpret_cast<void*>(ge);
          R4DX_HIP_CHECK(hipGraphLaunch(ge, sr));
        } else {
          if (g != nullptr) (void)hipGraphDestroy(g);
          run_body(false);
        }
      } else {
        run_body(false);
      }
    } else {
      run_body(false);
    }
  } else {
    run_body(false);
  }

  // 4. Sequential recurrent Markov loop over steps i = 0..n_steps-1.
  std::vector<int32_t> drafted;
  drafted.reserve(static_cast<size_t>(n_steps));

  // Zero-sync async Markov loop when markov_w1 is in VRAM and caller provides device-side argmax (TP=1 or TP=2 mailbox).
  if (can_async_folded) {
    int32_t* drafted_dev = arena.Alloc<int32_t>(static_cast<size_t>(n_steps + 1), 16);
    *draft_anchor_host_.data() = anchor_token;
    R4DX_HIP_CHECK(hipMemcpyAsync(drafted_dev, draft_anchor_host_.data(), sizeof(int32_t), hipMemcpyHostToDevice, sr));
    run_async_folded_tail(drafted_dev);
    R4DX_HIP_CHECK(hipMemcpyAsync(drafted_host_.data(), drafted_dev + 1,
                                  static_cast<size_t>(n_steps) * sizeof(int32_t), hipMemcpyDeviceToHost, sr));
    stream.Synchronize();
    arena.Rewind(mark);
    return std::vector<int32_t>(drafted_host_.data(), drafted_host_.data() + n_steps);
  }

  const int64_t rnn_in_dim = 2 * R + 2 * H;
  uint16_t* rnn_in = arena.Alloc<uint16_t>(static_cast<size_t>(rnn_in_dim), 16);
  uint16_t* latent = arena.Alloc<uint16_t>(static_cast<size_t>(R), 16);
  uint16_t* raw_bf16 = arena.Alloc<uint16_t>(static_cast<size_t>(3 * R), 16);

  uint16_t* base_lg = nullptr;
  uint16_t* delta_lg = nullptr;
  uint16_t* delta_h = nullptr;
  uint16_t* h_eff = nullptr;
  if (use_folded) {
    base_lg = arena.Alloc<uint16_t>(static_cast<size_t>(n_steps * fold_vl_), 16);
    delta_lg = arena.Alloc<uint16_t>(static_cast<size_t>(fold_vl_), 16);
    lm_head_batch(head_h + H, n_steps, base_lg);
  } else {
    delta_h = arena.Alloc<uint16_t>(static_cast<size_t>(H), 16);
    h_eff = arena.Alloc<uint16_t>(static_cast<size_t>(H), 16);
  }

  int32_t prev = anchor_token;

  for (int64_t i = 0; i < n_steps; ++i) {
    const int64_t clamped = (prev >= 0 && prev < cfg_.vocab_size) ? prev : 0;
    int64_t prev_emb_dev = 0;
    if (!markov_w1_dev_.empty()) {
      prev_emb_dev = P(markov_w1_dev_.data() + clamped * R);
    } else {
      std::memcpy(prev_emb_host_.data(), markov_w1_host_.data() + clamped * R, static_cast<size_t>(R) * 2);
      R4DX_HIP_CHECK(hipMemcpyAsync(rnn_in + R, prev_emb_host_.data(), static_cast<size_t>(R) * 2,
                                    hipMemcpyHostToDevice, sr));
    }
    r4dx_inkling2_dspark_markov_prep_bf16(P(rnn_in), prev_emb_dev, P(head_h + (i + 1) * H),
                                          i == 0 ? P(active_frnn.data()) : 0, i == 0 ? 1 : 0, static_cast<int>(R),
                                          static_cast<int>(H), s);
    ApplyLinear(sr, arena, rnn_proj_, rnn_in, raw_bf16, 1);
    r4dx_inkling2_dspark_markov_gate_bf16(P(raw_bf16), P(rnn_bias_bf16_.data()), P(rnn_in), P(rnn_in), P(latent),
                                          static_cast<int>(R), s);
    if (use_folded) {
      ApplyLinear(sr, arena, fold_w_, latent, delta_lg, 1);
      prev = logits_argmax(base_lg + i * fold_vl_, delta_lg, fold_b_.data());
    } else {
      r4dx_inkling2_dense_bf16(P(latent), R, P(hidden_out_w_.data()), P(delta_h), 1, H, 1, static_cast<int>(H),
                               static_cast<int>(R), s);
      r4dx_inkling2_add_bf16(P(delta_h), P(hidden_out_b_.data()), P(delta_h), H, s);
      r4dx_inkling2_add_bf16(P(head_h + (i + 1) * H), P(delta_h), P(h_eff), H, s);
      prev = lm_head_argmax(h_eff);
    }
    drafted.push_back(prev);
  }

  arena.Rewind(mark);
  return drafted;
}

std::vector<std::vector<int32_t>> Inkling2DsparkDraft::DraftBatch(
    const std::vector<DraftBatchItem>& items, core::Stream& stream, core::Arena& arena,
    const DsparkAnchorEmbedFn& embed_anchor,
    const DsparkAnchorsEmbedBatchFn& embed_anchors_batch,
    const DsparkLmHeadArgmaxFn& lm_head_argmax,
    const DsparkLmHeadBatchFn& lm_head_batch,
    const DsparkLogitsArgmaxFn& logits_argmax,
    const DsparkLogitsArgmaxAsyncFn& logits_argmax_async,
    const DsparkLogitsArgmaxRowsAsyncFn& logits_argmax_rows_async,
    const DsparkBatchLogitsStepFn& per_seq_logits_step) {
  if (items.empty()) return {};
  const hipStream_t sr = stream.get();
  const int64_t s = P(sr);
  const int64_t B = cfg_.block_size;
  const int64_t n_spec = B - 1;
  const int64_t H = cfg_.hidden_size, Q = cfg_.num_attention_heads * cfg_.head_dim;
  const int64_t KV = cfg_.num_key_value_heads * cfg_.head_dim, I = cfg_.intermediate_size, R = cfg_.markov_rank;
  const bool split_rnn = DsparkEnvFlag("R4DX_INK_DSPARK_SPLIT_RNN", true) && !rnn_w2r_.empty() &&
                         !rnn_whead_.empty() && !rnn_wfrnn_.empty();
  const bool use_folded = has_folded_lm_head_ && static_cast<bool>(lm_head_batch) &&
                          (static_cast<bool>(logits_argmax) || static_cast<bool>(logits_argmax_rows_async) ||
                           static_cast<bool>(per_seq_logits_step));
  const bool can_async_folded =
      use_folded && !markov_w1_dev_.empty() && static_cast<bool>(logits_argmax_rows_async) && !per_seq_logits_step;

  if (items.size() == 1 || items.size() > 16 || !use_folded || !split_rnn || !embed_anchors_batch) {
    std::vector<std::vector<int32_t>> out;
    out.reserve(items.size());
    for (int i = 0; i < static_cast<int>(items.size()); ++i) {
      const DraftBatchItem& it = items[static_cast<size_t>(i)];
      int64_t step_idx = 0;
      const DsparkLogitsArgmaxFn lg_fn = per_seq_logits_step
          ? DsparkLogitsArgmaxFn([&](const uint16_t* base_bf16, const uint16_t* delta_bf16, const uint16_t* bias_bf16) {
              return per_seq_logits_step(i, step_idx++, base_bf16, delta_bf16, bias_bf16);
            })
          : logits_argmax;
      out.push_back(DraftGreedy(it.anchor_token, it.anchor_pos, it.k, stream, arena, embed_anchor, lm_head_argmax,
                                lm_head_batch, lg_fn, logits_argmax_async, nullptr, it.batch_slot));
    }
    return out;
  }

  const int N = static_cast<int>(items.size());
  int64_t max_k = 1;
  std::vector<BatchSlot*> bslots(static_cast<size_t>(N));
  std::vector<int32_t> anchor_ids(static_cast<size_t>(N));
  std::vector<int64_t> item_ks(static_cast<size_t>(N));
  int64_t pos0_arr[16]{};
  R4dxInkling2Ptrs16 frnn_ptrs{};

  for (int i = 0; i < N; ++i) {
    const DraftBatchItem& it = items[static_cast<size_t>(i)];
    BatchSlot& bs = batch_slots_.at(static_cast<size_t>(it.batch_slot));
    bslots[static_cast<size_t>(i)] = &bs;
    anchor_ids[static_cast<size_t>(i)] = it.anchor_token;
    pos0_arr[i] = it.anchor_pos;
    const int64_t ki = (it.k > 0 && it.k < n_spec) ? it.k : n_spec;
    item_ks[static_cast<size_t>(i)] = ki;
    max_k = std::max(max_k, ki);
    if (!bs.frnn_proj_valid) {
      r4dx_inkling2_dense_bf16(P(bs.f_rnn.data()), H, P(rnn_wfrnn_.data()), P(bs.frnn_proj.data()), 0, 3 * R, 1,
                               static_cast<int>(3 * R), static_cast<int>(H), s);
      bs.frnn_proj_valid = true;
    }
    frnn_ptrs.p[i] = P(bs.frnn_proj.data());
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
  const size_t mark = arena.Mark();
  const int64_t M = static_cast<int64_t>(N) * B;

  uint16_t* anchors_bf16 = arena.Alloc<uint16_t>(static_cast<size_t>(N * H), 16);
  embed_anchors_batch(anchor_ids, anchors_bf16);

  uint16_t* resid = arena.Alloc<uint16_t>(static_cast<size_t>(M * H), 16);
  uint16_t* head_h = arena.Alloc<uint16_t>(static_cast<size_t>(M * H), 16);
  r4dx_inkling2_dspark_init_resid_batch_bf16(P(anchors_bf16), P(mask_embed_.data()), P(resid), N, static_cast<int>(B),
                                             static_cast<int>(H), s);

  {
    const size_t body_mark = arena.Mark();
    uint16_t* x = arena.Alloc<uint16_t>(static_cast<size_t>(M * H), 16);
    uint16_t* qkv = arena.Alloc<uint16_t>(static_cast<size_t>(M * (Q + 2 * KV)), 16);
    uint16_t* q = arena.Alloc<uint16_t>(static_cast<size_t>(M * Q), 16);
    uint16_t* k = arena.Alloc<uint16_t>(static_cast<size_t>(M * KV), 16);
    uint16_t* v = arena.Alloc<uint16_t>(static_cast<size_t>(M * KV), 16);
    uint16_t* ao = arena.Alloc<uint16_t>(static_cast<size_t>(M * Q), 16);
    uint16_t* o = arena.Alloc<uint16_t>(static_cast<size_t>(M * H), 16);
    uint16_t* gu = arena.Alloc<uint16_t>(static_cast<size_t>(M * 2 * I), 16);
    uint16_t* act = arena.Alloc<uint16_t>(static_cast<size_t>(M * I), 16);

    for (int64_t l = 0; l < cfg_.num_layers; ++l) {
      const size_t lu = static_cast<size_t>(l);
      const Layer& L = layers_[lu];
      r4dx_rmsnorm_plain_bf16(P(resid), P(L.input_layernorm.data()), P(x), M, H, cfg_.rms_norm_eps, 0, s);
      ApplyLinear(sr, arena, L.qkv_proj, x, qkv, M);
      r4dx_inkling2_qgrkv_split_bf16(P(qkv), Q + 2 * KV, P(q), 0, Q, P(k), Q, KV, P(v), Q + KV, KV, 0, 0, 0, 0, 0, 0,
                                     static_cast<int>(M), s);
      r4dx_inkling2_dspark_head_norm_rope_batch_bf16(P(q), Q, P(L.q_norm.data()), static_cast<int>(B),
                                                     static_cast<int>(cfg_.num_attention_heads),
                                                     static_cast<int>(cfg_.head_dim), pos0_arr, N, cfg_.rope_theta,
                                                     cfg_.rms_norm_eps, s);
      r4dx_inkling2_dspark_head_norm_rope_batch_bf16(P(k), KV, P(L.k_norm.data()), static_cast<int>(B),
                                                     static_cast<int>(cfg_.num_key_value_heads),
                                                     static_cast<int>(cfg_.head_dim), pos0_arr, N, cfg_.rope_theta,
                                                     cfg_.rms_norm_eps, s);

      R4dxInkling2DsparkAttnBatchArgs aa{};
      aa.n_seqs = N;
      aa.B = static_cast<int>(B);
      aa.q_heads = static_cast<int>(cfg_.num_attention_heads);
      aa.kv_heads = static_cast<int>(cfg_.num_key_value_heads);
      aa.head_dim = static_cast<int>(cfg_.head_dim);
      aa.window = L.window;
      aa.slots = bslots[0]->layers[lu].slots;
      aa.kv_fp8 = L.kv_fp8 ? 1 : 0;
      aa.scale = scale;
      aa.q = P(q);
      aa.k_block = P(k);
      aa.v_block = P(v);
      aa.out = P(ao);
      for (int i = 0; i < N; ++i) {
        const BatchSlot* bsp = bslots[static_cast<size_t>(i)];
        aa.k_store[i] = L.kv_fp8 ? P(bsp->layers[lu].k_store_fp8.data()) : P(bsp->layers[lu].k_store.data());
        aa.v_store[i] = L.kv_fp8 ? P(bsp->layers[lu].v_store_fp8.data()) : P(bsp->layers[lu].v_store.data());
        aa.n_injected[i] = static_cast<int>(bsp->n_injected);
      }
      r4dx_inkling2_dspark_attn_batch(&aa, s);

      ApplyLinear(sr, arena, L.o_proj, ao, o, M);
      r4dx_residual_add_bf16(P(resid), P(o), P(resid), M * H, s);
      r4dx_rmsnorm_plain_bf16(P(resid), P(L.post_attention_layernorm.data()), P(x), M, H, cfg_.rms_norm_eps, 0, s);
      ApplyLinear(sr, arena, L.gate_up_proj, x, gu, M);
      r4dx_silu_mul_bf16(P(gu), P(act), M, I, 2 * I, s);
      ApplyLinear(sr, arena, L.down_proj, act, o, M);
      r4dx_residual_add_bf16(P(resid), P(o), P(resid), M * H, s);
    }
    r4dx_rmsnorm_plain_bf16(P(resid), P(norm_.data()), P(head_h), M, H, cfg_.rms_norm_eps, 0, s);
    arena.Rewind(body_mark);
  }

  uint16_t* head_spec = arena.Alloc<uint16_t>(static_cast<size_t>(N * max_k * H), 16);
  r4dx_inkling2_dspark_gather_spec_bf16(P(head_h), P(head_spec), N, static_cast<int>(B), static_cast<int>(max_k),
                                         static_cast<int>(H), s);

  uint16_t* base_lg = arena.Alloc<uint16_t>(static_cast<size_t>(N * max_k * fold_vl_), 16);
  lm_head_batch(head_spec, N * max_k, base_lg);

  float* head_proj = arena.Alloc<float>(static_cast<size_t>(N * max_k * 3 * R), 16);
  r4dx_inkling2_dense_bf16(P(head_spec), H, P(rnn_whead_.data()), P(head_proj), 0, 3 * R,
                           static_cast<int>(N * max_k), static_cast<int>(3 * R), static_cast<int>(H), s);

  std::vector<std::vector<int32_t>> out(static_cast<size_t>(N));
  if (can_async_folded) {
    for (int i = 0; i < N; ++i) batch_draft_toks_host_.data()[i] = anchor_ids[static_cast<size_t>(i)];
    R4DX_HIP_CHECK(hipMemcpyAsync(batch_draft_toks_dev_.data(), batch_draft_toks_host_.data(),
                                  static_cast<size_t>(N) * sizeof(int32_t), hipMemcpyHostToDevice, sr));
    uint16_t* st0 = arena.Alloc<uint16_t>(static_cast<size_t>(N * R), 16);
    uint16_t* st1 = arena.Alloc<uint16_t>(static_cast<size_t>(N * R), 16);
    uint16_t* latent = arena.Alloc<uint16_t>(static_cast<size_t>(N * R), 16);
    uint16_t* delta_lg = arena.Alloc<uint16_t>(static_cast<size_t>(N * fold_vl_), 16);
    for (int64_t step = 0; step < max_k; ++step) {
      const uint16_t* s_in = (step == 0) ? batch_zero_state_.data() : ((step & 1) ? st0 : st1);
      uint16_t* s_out = (step & 1) ? st1 : st0;
      r4dx_inkling2_dspark_markov_step_batch_bf16(
          P(markov_w1_dev_.data()), P(batch_draft_toks_dev_.data() + step * N), cfg_.vocab_size, P(s_in),
          P(head_proj + step * 3 * R), max_k * 3 * R, &frnn_ptrs, P(rnn_w2r_.data()), P(rnn_bias_bf16_.data()),
          P(s_out), P(latent), N, static_cast<int>(R), s);
      ApplyLinear(sr, arena, fold_w_, latent, delta_lg, N);
      logits_argmax_rows_async(base_lg + step * fold_vl_, max_k * fold_vl_, delta_lg, fold_vl_, fold_b_.data(),
                               batch_draft_toks_dev_.data() + (step + 1) * N, N);
    }
    R4DX_HIP_CHECK(hipMemcpyAsync(batch_draft_toks_host_.data() + N, batch_draft_toks_dev_.data() + N,
                                  static_cast<size_t>(max_k * N) * sizeof(int32_t), hipMemcpyDeviceToHost, sr));
    stream.Synchronize();
    for (int i = 0; i < N; ++i) {
      const int64_t ki = item_ks[static_cast<size_t>(i)];
      out[static_cast<size_t>(i)].reserve(static_cast<size_t>(ki));
      for (int64_t step = 0; step < ki; ++step) {
        out[static_cast<size_t>(i)].push_back(batch_draft_toks_host_.data()[(step + 1) * N + i]);
      }
    }
    arena.Rewind(mark);
    return out;
  }

  // Sampled or non-async fallback still reuses the batched 3-layer body + batched lm_head/head_proj.
  uint16_t* st0 = arena.Alloc<uint16_t>(static_cast<size_t>(R), 16);
  uint16_t* st1 = arena.Alloc<uint16_t>(static_cast<size_t>(R), 16);
  uint16_t* latent = arena.Alloc<uint16_t>(static_cast<size_t>(R), 16);
  uint16_t* delta_lg = arena.Alloc<uint16_t>(static_cast<size_t>(fold_vl_), 16);
  int32_t* tok_dev = arena.Alloc<int32_t>(1, 16);
  for (int i = 0; i < N; ++i) {
    const int64_t ki = item_ks[static_cast<size_t>(i)];
    out[static_cast<size_t>(i)].reserve(static_cast<size_t>(ki));
    int32_t prev = anchor_ids[static_cast<size_t>(i)];
    const float* hp_seq = head_proj + static_cast<int64_t>(i) * max_k * 3 * R;
    const uint16_t* base_seq = base_lg + static_cast<int64_t>(i) * max_k * fold_vl_;
    for (int64_t step = 0; step < ki; ++step) {
      *draft_anchor_host_.data() = prev;
      R4DX_HIP_CHECK(hipMemcpyAsync(tok_dev, draft_anchor_host_.data(), sizeof(int32_t), hipMemcpyHostToDevice, sr));
      const uint16_t* s_in = (step == 0) ? zero_state_.data() : ((step & 1) ? st0 : st1);
      uint16_t* s_out = (step & 1) ? st1 : st0;
      r4dx_inkling2_dspark_markov_step_bf16(P(markov_w1_dev_.data()), P(tok_dev), cfg_.vocab_size, P(s_in),
                                            P(hp_seq + step * 3 * R), frnn_ptrs.p[i], P(rnn_w2r_.data()),
                                            P(rnn_bias_bf16_.data()), P(s_out), P(latent), static_cast<int>(R), s);
      ApplyLinear(sr, arena, fold_w_, latent, delta_lg, 1);
      const uint16_t* base_row = base_seq + step * fold_vl_;
      prev = per_seq_logits_step ? per_seq_logits_step(i, step, base_row, delta_lg, fold_b_.data())
                                 : logits_argmax(base_row, delta_lg, fold_b_.data());
      out[static_cast<size_t>(i)].push_back(prev);
    }
  }
  arena.Rewind(mark);
  return out;
}

}  // namespace r4dx::model
