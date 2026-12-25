#include "nemochonk_container.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "container_load_util.h"
#include "r4dx/core/error.hpp"

namespace r4dx::model {

using namespace container_util;

namespace {

QuantLinear LoadAnyLinear(const SafetensorsReader& reader, const LinearLoadMeta& meta,
                          const std::string& base, int64_t N, int64_t K) {
  Layout lay = Layout::kBf16;
  if (reader.Has(base + ".w8a16.wq")) {
    lay = Layout::kW8a16;
  } else if (reader.Has(base + ".w4a16.wq")) {
    lay = Layout::kW4a16;
  } else if (reader.Has(base + ".bf16.w")) {
    lay = Layout::kBf16;
  } else {
    throw std::runtime_error("NemoChonkContainer: missing linear '" + base + "'");
  }
  return LoadQuantLinearWithFallback(reader, meta, base, lay, N, K, nullptr);
}

NemoChonkExpertsWeights LoadExperts(const SafetensorsReader& reader, const std::string& base,
                                    int64_t E, int64_t L, int64_t F, int w4_group) {
  NemoChonkExpertsWeights ex;
  ex.num_experts = E;
  ex.latent_size = L;
  ex.ffn_size = F;
  auto try_load_native = [&](const std::string& pfx, int64_t N, int64_t K,
                             int* fmt_out, core::DeviceBuffer<uint8_t>* buf_out) -> bool {
    struct Spec { const char* sfx; int fmt; int64_t be; int64_t bb; };
    static constexpr Spec kSpecs[] = {
        {".iq3xxs.raw", 1, 256, 98},
        {".iq2xs.raw", 2, 256, 74},
        {".iq2xxs.raw", 3, 256, 66},
        {".mxfp4.raw", 4, 32, 17},
    };
    for (const auto& sp : kSpecs) {
      if (reader.Has(pfx + sp.sfx)) {
        if ((K % sp.be) != 0) {
          throw std::runtime_error("NemoChonkContainer: expert native K not divisible by block size at " + pfx);
        }
        *fmt_out = sp.fmt;
        *buf_out = UploadRawU8(reader, pfx + sp.sfx);
        const size_t expected = static_cast<size_t>(E) * static_cast<size_t>(N) *
                                static_cast<size_t>(K / sp.be) * static_cast<size_t>(sp.bb);
        if (buf_out->size() != expected) {
          throw std::runtime_error("NemoChonkContainer: expert native tensor size mismatch at " + pfx + sp.sfx);
        }
        return true;
      }
    }
    return false;
  };
  if (try_load_native(base + ".up", F, L, &ex.up_native_fmt, &ex.up_iq3xxs)) {
    if (!try_load_native(base + ".down", L, F, &ex.down_native_fmt, &ex.down_iq3xxs)) {
      throw std::runtime_error("NemoChonkContainer: missing native down expert tensor at " + base);
    }
    ex.is_iq3xxs = true;
  } else if (reader.Has(base + ".up.w4a16.wq")) {
    ex.is_w4a16 = true;
    ex.w4a16_group = w4_group;
    const std::string wsz_suffix = (w4_group == 64) ? ".w4a16.wsz" : (".w4a16.wsz.g" + std::to_string(w4_group));
    ex.up_wq = UploadRawU32(reader, base + ".up.w4a16.wq");
    ex.up_wsz = UploadRawU32(reader, base + ".up" + wsz_suffix);
    ex.down_wq = UploadRawU32(reader, base + ".down.w4a16.wq");
    ex.down_wsz = UploadRawU32(reader, base + ".down" + wsz_suffix);
    ex.up_wq_dwords_per_exp = static_cast<uint64_t>(F) * L / 8;
    ex.up_wsz_dwords_per_exp = static_cast<uint64_t>(F) * L / w4_group;
    ex.down_wq_dwords_per_exp = static_cast<uint64_t>(L) * F / 8;
    ex.down_wsz_dwords_per_exp = static_cast<uint64_t>(L) * F / w4_group;
    if (ex.up_wq.size() != static_cast<size_t>(E) * ex.up_wq_dwords_per_exp ||
        ex.up_wsz.size() != static_cast<size_t>(E) * ex.up_wsz_dwords_per_exp ||
        ex.down_wq.size() != static_cast<size_t>(E) * ex.down_wq_dwords_per_exp ||
        ex.down_wsz.size() != static_cast<size_t>(E) * ex.down_wsz_dwords_per_exp) {
      throw std::runtime_error("NemoChonkContainer: expert w4a16 tensor size mismatch at " + base);
    }
  } else {
    ex.is_w4a16 = false;
    ex.up_bf16 = UploadRawU16(reader, base + ".up.bf16.w");
    ex.down_bf16 = UploadRawU16(reader, base + ".down.bf16.w");
    const size_t expected = static_cast<size_t>(E) * F * L;
    if (ex.up_bf16.size() != expected || ex.down_bf16.size() != expected) {
      throw std::runtime_error("NemoChonkContainer: expert bf16 tensor size mismatch at " + base);
    }
  }
  return ex;
}

}  // namespace

NemoChonkContainer NemoChonkContainer::Load(const std::string& path, const NemoChonkLoadOptions& o) {
  NemoChonkContainer c;
  c.info_ = Inspect(path);
  const NemoChonkConfig& cfg = c.info_.config;
  const int64_t end = o.layer_end >= 0 ? o.layer_end : cfg.num_hidden_layers;
  if (o.layer_begin < 0 || end < o.layer_begin || end > cfg.num_hidden_layers) {
    throw std::runtime_error("NemoChonkContainer::Load: invalid layer range [" + std::to_string(o.layer_begin) +
                             ", " + std::to_string(end) + ")");
  }
  c.layer_begin_ = o.layer_begin;
  c.layer_end_ = end;

  LinearLoadMeta meta;
  meta.path = path;
  meta.w4a16 = CheckQuantGroups(c.info_.metadata, path,
                                c.info_.expert_layout == "w4a16" ? Layout::kW4a16 : Layout::kBf16,
                                Layout::kBf16, Layout::kBf16);
  if (c.info_.has_w8a16) {
    W8a16Spec spec;
    spec.group = c.info_.w8a16_group;
    spec.scale_log2_bias = r4dx_gemm_w8a16_scale_log2_bias();
    CheckW8a16Meta(spec.group, spec.scale_log2_bias, path);
    meta.w8a16 = spec;
  }

  SafetensorsReader reader(Utf8ToWide(path));
  CheckW4a16GroupTensors(reader, meta.w4a16.groups, path);

  const int64_t H = cfg.hidden_size;
  if (o.load_embed) {
    c.embed_tokens_ = UploadRawU16(reader, "text.embed_tokens");
  }

  c.layers_.reserve(static_cast<size_t>(end - o.layer_begin));
  for (int64_t i = o.layer_begin; i < end; ++i) {
    const std::string b = NemoChonkLayerBase(i);
    NemoChonkLayerWeights lw;
    lw.is_recr = cfg.IsRecurrent(i);
    lw.has_dense_ffn = cfg.HasDenseFfn(i);
    lw.has_moe = cfg.HasMoe(i);

    lw.attn_norm = UploadRawU16(reader, b + "attn_norm");
    lw.hc_attn_read = UploadRawF32(reader, b + "hc_attn_read");
    lw.hc_attn_write = UploadRawF32(reader, b + "hc_attn_write");
    lw.hc_attn_mix = UploadRawF32(reader, b + "hc_attn_mix");

    if (lw.is_recr) {
      lw.gdp_q = LoadAnyLinear(reader, meta, b + "gdp.q", cfg.GdpQDim(), H);
      lw.gdp_k = LoadAnyLinear(reader, meta, b + "gdp.k", cfg.GdpKDim(), H);
      lw.gdp_v = LoadAnyLinear(reader, meta, b + "gdp.v", cfg.GdpVDim(), H);
      lw.gdp_o = LoadAnyLinear(reader, meta, b + "gdp.o", H, cfg.ssm_d_inner);
      lw.gdp_gate = LoadAnyLinear(reader, meta, b + "gdp.gate", cfg.ssm_d_inner, H);
      lw.gdp_conv1d = UploadRawU16(reader, b + "gdp.conv1d");
      lw.gdp_alpha = LoadAnyLinear(reader, meta, b + "gdp.alpha", cfg.ssm_n_group, H);
      lw.gdp_beta = LoadAnyLinear(reader, meta, b + "gdp.beta", cfg.ssm_n_group * cfg.ssm_householder_count, H);
      lw.gdp_a = UploadRawF32(reader, b + "gdp.a");
      lw.gdp_dt_bias = UploadRawF32(reader, b + "gdp.dt_bias");
      lw.gdp_norm = UploadRawF32(reader, b + "gdp.norm");
    } else {
      lw.attn_q = LoadAnyLinear(reader, meta, b + "attn.q", cfg.QDim(), H);
      lw.attn_k = LoadAnyLinear(reader, meta, b + "attn.k", cfg.KvDim(), H);
      lw.attn_v = LoadAnyLinear(reader, meta, b + "attn.v", cfg.KvDim(), H);
      lw.attn_o = LoadAnyLinear(reader, meta, b + "attn.o", H, cfg.QDim());
      lw.idx_q_norm = UploadRawF32(reader, b + "indexer.q_norm");
      lw.idx_q_norm_bias = UploadRawF32(reader, b + "indexer.q_norm_bias");
      lw.idx_k_norm = UploadRawF32(reader, b + "indexer.k_norm");
      lw.idx_k_norm_bias = UploadRawF32(reader, b + "indexer.k_norm_bias");
      lw.idx_q_proj = LoadAnyLinear(reader, meta, b + "indexer.q_proj", cfg.IndexerQDim(), H);
      lw.idx_k_proj = LoadAnyLinear(reader, meta, b + "indexer.k_proj", cfg.indexer_head_dim, H);
      lw.idx_w_proj = UploadRawU16(reader, b + "indexer.w_proj");
    }

    if (lw.has_dense_ffn || lw.has_moe) {
      lw.ffn_norm = UploadRawU16(reader, b + "ffn_norm");
      lw.hc_ffn_read = UploadRawF32(reader, b + "hc_ffn_read");
      lw.hc_ffn_write = UploadRawF32(reader, b + "hc_ffn_write");
      lw.hc_ffn_mix = UploadRawF32(reader, b + "hc_ffn_mix");
      if (lw.has_dense_ffn) {
        const int64_t dff = cfg.feed_forward_length[static_cast<size_t>(i)];
        lw.mlp_up = LoadAnyLinear(reader, meta, b + "mlp.up", dff, H);
        lw.mlp_down = LoadAnyLinear(reader, meta, b + "mlp.down", H, dff);
      } else {
        const int64_t eff = cfg.expert_feed_forward_length[static_cast<size_t>(i)];
        lw.hc_moe_read = UploadRawF32(reader, b + "hc_moe_read");
        lw.moe_pre_exp_norm = UploadRawU16(reader, b + "moe.pre_exp_norm");
        lw.moe_router = UploadRawF32(reader, b + "moe.router");
        lw.moe_expert_bias = UploadRawF32(reader, b + "moe.expert_bias");
        lw.moe_latent_down = LoadAnyLinear(reader, meta, b + "moe.latent_down", cfg.moe_latent_size, H);
        lw.moe_latent_up = LoadAnyLinear(reader, meta, b + "moe.latent_up", H, cfg.moe_latent_size);
        lw.moe_routed_norm = UploadRawU16(reader, b + "moe.routed_norm");
        lw.moe_shared_up = LoadAnyLinear(reader, meta, b + "moe.shared_up", eff, H);
        lw.moe_shared_down = LoadAnyLinear(reader, meta, b + "moe.shared_down", H, eff);
        lw.moe_experts = LoadExperts(reader, b + "moe.experts", cfg.num_experts, cfg.moe_latent_size, eff,
                                     c.info_.expert_w4a16_group);
      }
    }
    c.layers_.push_back(std::move(lw));
  }

  if (o.load_head) {
    c.final_norm_ = UploadRawU16(reader, "text.final_norm");
    c.hc_head_read_ = UploadRawF32(reader, "text.hc_head_read");
    c.lm_head_ = LoadAnyLinear(reader, meta, "lm_head", cfg.vocab_size, H);
  }
  return c;
}

}  // namespace r4dx::model
