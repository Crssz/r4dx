#include "glimmer_vision_tower.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "container_load_util.h"
#include "linear.h"
#include "lt_gemm.h"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/inkling2_kernels.h"
#include "r4dx/kernels/kernels.h"
#include "r4dx_convert/safetensors_reader.hpp"

namespace r4dx::model {

namespace {

inline int64_t P(const void* p) { return reinterpret_cast<int64_t>(p); }

core::DeviceBuffer<uint16_t> LoadDevBf16(const r4dx_convert::SafetensorsReader& r,
                                         const std::string& name, int64_t elems) {
  if (!r.Has(name)) throw std::runtime_error("GlimmerVisionTower: missing tensor " + name);
  const auto& m = r.Meta(name);
  if (m.end - m.begin != static_cast<uint64_t>(elems) * 2) {
    throw std::runtime_error("GlimmerVisionTower: byte length mismatch for " + name);
  }
  core::DeviceBuffer<uint16_t> d(static_cast<size_t>(elems));
  d.CopyFromHost(reinterpret_cast<const uint16_t*>(r.Data(name)), static_cast<size_t>(elems));
  return d;
}

QuantLinear LoadBf16Linear(const r4dx_convert::SafetensorsReader& r, const std::string& name,
                           int64_t N, int64_t K) {
  QuantLinear q;
  q.layout = Layout::kBf16;
  q.N = N;
  q.K = K;
  q.bf16_w = LoadDevBf16(r, name, N * K);
  return q;
}

void BuildBilinearAxisTaps(int64_t index, int64_t size, int64_t side, int32_t taps[2],
                           float weights[2]) {
  const float src = (static_cast<float>(index) + 0.5f) * static_cast<float>(side) /
                        static_cast<float>(size) -
                    0.5f;
  const float fl = std::floor(src);
  const int64_t base = static_cast<int64_t>(fl);
  for (int k = 0; k < 2; ++k) {
    const int64_t raw = base + k;
    int64_t clamped = raw;
    if (clamped < 0) clamped = 0;
    if (clamped >= side) clamped = side - 1;
    taps[k] = static_cast<int32_t>(clamped);
    const float dist = std::fabs(src - fl - static_cast<float>(k));
    float w = std::max(0.0f, 1.0f - dist);
    if (raw < 0 || raw >= side) w = 0.0f;  // padding_mode="zeros"
    weights[k] = w;
  }
}

}  // namespace

GlimmerVisionTower GlimmerVisionTower::TryLoad(const std::string& container_path,
                                               int64_t text_hidden_size) {
  GlimmerVisionTower t;
  r4dx_convert::SafetensorsReader r(container_util::Utf8ToWide(container_path));
  if (!r.Has("vision_tower.patch_embedder.patch_embedding.weight")) return t;

  GlimmerVisionConfig& c = t.cfg_;
  c.text_hidden_size = text_hidden_size;
  const int64_t D = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t Pdim = c.patch_temporal * 3 * c.patch_size * c.patch_size;

  t.patch_emb_ = LoadBf16Linear(r, "vision_tower.patch_embedder.patch_embedding.weight", D, Pdim);
  t.pos_table_ = LoadDevBf16(r, "vision_tower.patch_embedder.position_embedding_table.weight",
                             c.pos_emb_height * c.pos_emb_width * D);
  t.ln_pre_w_ = LoadDevBf16(r, "vision_tower.ln_pre.weight", D);
  t.ln_pre_b_ = LoadDevBf16(r, "vision_tower.ln_pre.bias", D);
  t.ln_post_w_ = LoadDevBf16(r, "vision_tower.ln_post.weight", D);
  t.ln_post_b_ = LoadDevBf16(r, "vision_tower.ln_post.bias", D);

  t.layers_.resize(static_cast<size_t>(c.num_layers));
  for (int64_t l = 0; l < c.num_layers; ++l) {
    Layer& L = t.layers_[static_cast<size_t>(l)];
    const std::string p = "vision_tower.layers." + std::to_string(l) + ".";
    L.ln1_w = LoadDevBf16(r, p + "norm1.weight", D);
    L.ln1_b = LoadDevBf16(r, p + "norm1.bias", D);
    L.ln2_w = LoadDevBf16(r, p + "norm2.weight", D);
    L.ln2_b = LoadDevBf16(r, p + "norm2.bias", D);
    L.q_proj = LoadBf16Linear(r, p + "attn.q_proj.weight", D, D);
    L.q_b = LoadDevBf16(r, p + "attn.q_proj.bias", D);
    L.k_proj = LoadBf16Linear(r, p + "attn.k_proj.weight", D, D);
    L.k_b = LoadDevBf16(r, p + "attn.k_proj.bias", D);
    L.v_proj = LoadBf16Linear(r, p + "attn.v_proj.weight", D, D);
    L.v_b = LoadDevBf16(r, p + "attn.v_proj.bias", D);
    L.proj = LoadBf16Linear(r, p + "attn.proj.weight", D, D);
    L.proj_b = LoadDevBf16(r, p + "attn.proj.bias", D);
    L.fc1 = LoadBf16Linear(r, p + "mlp.fc1.weight", I, D);
    L.fc1_b = LoadDevBf16(r, p + "mlp.fc1.bias", I);
    L.fc2 = LoadBf16Linear(r, p + "mlp.fc2.weight", D, I);
    L.fc2_b = LoadDevBf16(r, p + "mlp.fc2.bias", D);
  }

  t.adapter_fc1_ = LoadBf16Linear(r, "vision_adapter.fc1.weight", c.projector_hidden_size,
                                  c.out_hidden_size);
  t.adapter_fc2_ = LoadBf16Linear(r, "vision_adapter.fc2.weight", c.projector_hidden_size,
                                  c.projector_hidden_size);
  t.vision_proj_ = LoadBf16Linear(r, "vision_projection.weight", c.text_hidden_size,
                                  c.projector_hidden_size);
  t.zeros_text_hidden_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(c.text_hidden_size));
  R4DX_HIP_CHECK(hipMemset(t.zeros_text_hidden_.data(), 0,
                           static_cast<size_t>(c.text_hidden_size) * sizeof(uint16_t)));

  t.loaded_ = true;
  std::cerr << "[r4dx::model::GlimmerVisionTower] loaded 50-layer ViT (hidden " << D << ", patch "
            << c.patch_size << ", merge " << c.merge_size << "x" << c.merge_size << " -> "
            << c.text_hidden_size << ")\n";
  return t;
}

void GlimmerVisionTower::Encode(const float* pixel_values, int64_t total_patches,
                                const std::vector<vision::GridThw>& grids,
                                core::DeviceBuffer<uint16_t>* out_bf16,
                                core::Stream& stream, core::Arena& arena,
                                float text_rms_eps) const {
  if (!loaded_) throw std::runtime_error("GlimmerVisionTower::Encode: no vision weights loaded");
  if (pixel_values == nullptr || out_bf16 == nullptr) {
    throw std::invalid_argument("GlimmerVisionTower::Encode: null pointer");
  }
  const GlimmerVisionConfig& c = cfg_;
  const int64_t D = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t Htxt = c.text_hidden_size;
  const int64_t Pdim = c.patch_temporal * 3 * c.patch_size * c.patch_size;
  const int64_t side = c.pos_emb_height;  // 32 == pos_emb_width
  const int64_t win_sz = side;            // window_size (448) / patch_size (14) / 1 = 32
  const int64_t heads = c.num_heads;
  const int64_t hd = c.head_dim;          // 96
  const int64_t spatial_dim = hd / 2;     // 48
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

  int64_t sum_patches = 0;
  int64_t total_merged = 0;
  for (const auto& g : grids) {
    if (g.t != 1 || g.h <= 0 || g.w <= 0 || (g.h % c.merge_size) != 0 ||
        (g.w % c.merge_size) != 0) {
      throw std::invalid_argument("GlimmerVisionTower::Encode: invalid grid_thw");
    }
    sum_patches += g.h * g.w;
    total_merged += (g.h / c.merge_size) * (g.w / c.merge_size);
  }
  if (sum_patches != total_patches) {
    throw std::invalid_argument("GlimmerVisionTower::Encode: total_patches mismatch");
  }

  // Precompute host index/metadata buffers across all packed images.
  std::vector<int32_t> interp_idx(static_cast<size_t>(total_patches) * 4);
  std::vector<float> interp_w(static_cast<size_t>(total_patches) * 4);
  std::vector<int32_t> cu_full = {0};
  std::vector<int32_t> cu_win = {0};
  std::vector<int32_t> window_idx;
  window_idx.reserve(static_cast<size_t>(total_patches));
  std::vector<int32_t> shuffle_idx;
  shuffle_idx.reserve(static_cast<size_t>(total_patches));
  std::vector<int32_t> raw_pos_h;  // raster h coord per patch
  std::vector<int32_t> raw_pos_w;  // raster w coord per patch
  raw_pos_h.reserve(static_cast<size_t>(total_patches));
  raw_pos_w.reserve(static_cast<size_t>(total_patches));

  int64_t off = 0;
  for (const auto& g : grids) {
    const int64_t gh = g.h, gw = g.w;
    const int64_t np = gh * gw;
    cu_full.push_back(cu_full.back() + static_cast<int32_t>(np));

    // Bilinear pos_embed with swapped grid [t, w, h], matching modeling_muse_glimmer.py:684.
    for (int64_t within = 0; within < np; ++within) {
      const int64_t srow = within / gh;
      const int64_t scol = within % gh;
      int32_t ht[2], wt[2];
      float hw[2], ww[2];
      BuildBilinearAxisTaps(srow, gw, side, ht, hw);
      BuildBilinearAxisTaps(scol, gh, side, wt, ww);
      const size_t base4 = static_cast<size_t>(off + within) * 4;
      for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
          interp_idx[base4 + a * 2 + b] = ht[a] * static_cast<int32_t>(side) + wt[b];
          interp_w[base4 + a * 2 + b] = hw[a] * ww[b];
        }
      }
    }

    // Raster (h, w) for 2D axial RoPE.
    for (int64_t r = 0; r < gh; ++r) {
      for (int64_t col = 0; col < gw; ++col) {
        raw_pos_h.push_back(static_cast<int32_t>(r));
        raw_pos_w.push_back(static_cast<int32_t>(col));
      }
    }

    // Window index (spatial_merge_size=1, window=32x32 patches).
    const int64_t pad_h = win_sz - (gh % win_sz);
    const int64_t pad_w = win_sz - (gw % win_sz);
    const int64_t num_wh = (gh + pad_h) / win_sz;
    const int64_t num_ww = (gw + pad_w) / win_sz;
    for (int64_t wh = 0; wh < num_wh; ++wh) {
      for (int64_t ww = 0; ww < num_ww; ++ww) {
        int32_t cnt = 0;
        for (int64_t ih = 0; ih < win_sz; ++ih) {
          const int64_t y = wh * win_sz + ih;
          if (y >= gh) continue;
          for (int64_t iw = 0; iw < win_sz; ++iw) {
            const int64_t x = ww * win_sz + iw;
            if (x >= gw) continue;
            window_idx.push_back(static_cast<int32_t>(off + y * gw + x));
            ++cnt;
          }
        }
        if (cnt > 0) cu_win.push_back(cu_win.back() + cnt);
      }
    }

    // pixel_shuffle gather index (2x2 spatial blocks per frame).
    const int64_t mh = gh / c.merge_size;
    const int64_t mw = gw / c.merge_size;
    for (int64_t by = 0; by < mh; ++by) {
      for (int64_t bx = 0; bx < mw; ++bx) {
        for (int64_t dy = 0; dy < c.merge_size; ++dy) {
          for (int64_t dx = 0; dx < c.merge_size; ++dx) {
            const int64_t y = by * c.merge_size + dy;
            const int64_t x = bx * c.merge_size + dx;
            shuffle_idx.push_back(static_cast<int32_t>(off + y * gw + x));
          }
        }
      }
    }

    off += np;
  }

  std::vector<int32_t> rev_idx(static_cast<size_t>(total_patches));
  for (int64_t i = 0; i < total_patches; ++i) {
    rev_idx[static_cast<size_t>(window_idx[static_cast<size_t>(i)])] = static_cast<int32_t>(i);
  }

  // Build 2D axial RoPE cos/sin reordered by window_idx; position_ids = flip([h, w]) + 1 = [w+1, h+1].
  const int64_t n_freq = spatial_dim / 2;  // 24
  std::vector<float> inv_freq(static_cast<size_t>(n_freq));
  for (int64_t j = 0; j < n_freq; ++j) {
    inv_freq[static_cast<size_t>(j)] =
        1.0f / std::pow(c.rope_theta, static_cast<float>(2 * j) / static_cast<float>(spatial_dim));
  }
  std::vector<float> rope_cos(static_cast<size_t>(total_patches * hd));
  std::vector<float> rope_sin(static_cast<size_t>(total_patches * hd));
  for (int64_t i = 0; i < total_patches; ++i) {
    const size_t src_i = static_cast<size_t>(window_idx[static_cast<size_t>(i)]);
    const float p0 = static_cast<float>(raw_pos_w[src_i] + 1);
    const float p1 = static_cast<float>(raw_pos_h[src_i] + 1);
    float* cc = rope_cos.data() + static_cast<size_t>(i * hd);
    float* ss = rope_sin.data() + static_cast<size_t>(i * hd);
    for (int64_t j = 0; j < n_freq; ++j) {
      const float a0 = p0 * inv_freq[static_cast<size_t>(j)];
      const float a1 = p1 * inv_freq[static_cast<size_t>(j)];
      const float c0 = std::cos(a0), s0 = std::sin(a0);
      const float c1 = std::cos(a1), s1 = std::sin(a1);
      cc[j] = c0;
      cc[j + spatial_dim] = c0;
      ss[j] = s0;
      ss[j + spatial_dim] = s0;
      cc[j + n_freq] = c1;
      cc[j + n_freq + spatial_dim] = c1;
      ss[j + n_freq] = s1;
      ss[j + n_freq + spatial_dim] = s1;
    }
  }

  const hipStream_t sr = stream.get();
  const int64_t s = P(sr);
  const size_t mark = arena.Mark();

  // Convert patches fp32 -> bf16 and upload.
  std::vector<uint16_t> pv_bf16(static_cast<size_t>(total_patches * Pdim));
  for (size_t i = 0; i < pv_bf16.size(); ++i) pv_bf16[i] = core::FloatToBf16(pixel_values[i]);

  auto* pv_dev = arena.Alloc<uint16_t>(pv_bf16.size(), 16);
  auto* idx4_dev = arena.Alloc<int32_t>(interp_idx.size(), 16);
  auto* w4_dev = arena.Alloc<float>(interp_w.size(), 16);
  auto* win_idx_dev = arena.Alloc<int32_t>(window_idx.size(), 16);
  auto* rev_idx_dev = arena.Alloc<int32_t>(rev_idx.size(), 16);
  auto* shuf_idx_dev = arena.Alloc<int32_t>(shuffle_idx.size(), 16);
  auto* cu_full_dev = arena.Alloc<int32_t>(cu_full.size(), 16);
  auto* cu_win_dev = arena.Alloc<int32_t>(cu_win.size(), 16);
  auto* cos_dev = arena.Alloc<float>(rope_cos.size(), 16);
  auto* sin_dev = arena.Alloc<float>(rope_sin.size(), 16);

  R4DX_HIP_CHECK(hipMemcpyAsync(pv_dev, pv_bf16.data(), pv_bf16.size() * 2, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(idx4_dev, interp_idx.data(), interp_idx.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(w4_dev, interp_w.data(), interp_w.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(win_idx_dev, window_idx.data(), window_idx.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(rev_idx_dev, rev_idx.data(), rev_idx.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(shuf_idx_dev, shuffle_idx.data(), shuffle_idx.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(cu_full_dev, cu_full.data(), cu_full.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(cu_win_dev, cu_win.data(), cu_win.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(cos_dev, rope_cos.data(), rope_cos.size() * 4, hipMemcpyHostToDevice, sr));
  R4DX_HIP_CHECK(hipMemcpyAsync(sin_dev, rope_sin.data(), rope_sin.size() * 4, hipMemcpyHostToDevice, sr));

  // Scratch buffers.
  auto* h0 = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* h1 = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* x = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* q = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* k = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* v = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* ao = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* o = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * D), 16);
  auto* fc = arena.Alloc<uint16_t>(static_cast<size_t>(total_patches * I), 16);

  // 1. patch_embedding (K=1176, not a multiple of 64) + bilinear pos_embed + ln_pre + window reorder.
  if (!LtGemmBf16(sr, pv_dev, patch_emb_.bf16_w.data(), h0, total_patches, D, Pdim)) {
    r4dx_inkling2_dense_bf16(P(pv_dev), Pdim, P(patch_emb_.bf16_w.data()), P(h0), /*out_bf16=*/1,
                             D, static_cast<int>(total_patches), static_cast<int>(D),
                             static_cast<int>(Pdim), s);
  }
  r4dx_vision_pos_embed_bf16(P(pos_table_.data()), P(idx4_dev), P(w4_dev), P(h0), 0, P(h0),
                             total_patches, D, 4, side * side, s);
  r4dx_layernorm_bf16(P(h0), P(ln_pre_w_.data()), P(ln_pre_b_.data()), P(h0), total_patches, D,
                      c.layer_norm_eps, s);
  r4dx_glimmer_vit_gather_bf16(P(h0), P(win_idx_dev), P(h1), total_patches, D, s);

  const int num_segs_full = static_cast<int>(cu_full.size()) - 1;
  const int num_segs_win = static_cast<int>(cu_win.size()) - 1;

  // 2. 50 ViT encoder layers.
  for (int64_t l = 0; l < c.num_layers; ++l) {
    const Layer& L = layers_[static_cast<size_t>(l)];
    const bool is_full = ((l + 1) % 4 == 0) || (l == c.num_layers - 1);
    const int32_t* cu_ptr = is_full ? cu_full_dev : cu_win_dev;
    const int num_segs = is_full ? num_segs_full : num_segs_win;

    r4dx_layernorm_bf16(P(h1), P(L.ln1_w.data()), P(L.ln1_b.data()), P(x), total_patches, D,
                        c.layer_norm_eps, s);
    ApplyLinear(sr, arena, L.q_proj, x, q, total_patches);
    ApplyLinear(sr, arena, L.k_proj, x, k, total_patches);
    ApplyLinear(sr, arena, L.v_proj, x, v, total_patches);
    r4dx_bias_add_bf16(P(q), P(L.q_b.data()), P(q), total_patches, D, s);
    r4dx_bias_add_bf16(P(k), P(L.k_b.data()), P(k), total_patches, D, s);
    r4dx_bias_add_bf16(P(v), P(L.v_b.data()), P(v), total_patches, D, s);
    r4dx_glimmer_vit_rope_bf16(P(q), P(k), P(cos_dev), P(sin_dev),
                               static_cast<int>(total_patches), static_cast<int>(heads),
                               static_cast<int>(hd), s);
    r4dx_glimmer_vit_attn_bf16(P(q), P(k), P(v), P(ao), P(cu_ptr),
                               static_cast<int>(total_patches), num_segs,
                               static_cast<int>(heads), static_cast<int>(hd), attn_scale, s);
    ApplyLinear(sr, arena, L.proj, ao, o, total_patches);
    r4dx_bias_add_bf16(P(o), P(L.proj_b.data()), P(o), total_patches, D, s);
    r4dx_residual_add_bf16(P(h1), P(o), P(h1), total_patches * D, s);

    r4dx_layernorm_bf16(P(h1), P(L.ln2_w.data()), P(L.ln2_b.data()), P(x), total_patches, D,
                        c.layer_norm_eps, s);
    ApplyLinear(sr, arena, L.fc1, x, fc, total_patches);
    r4dx_bias_add_bf16(P(fc), P(L.fc1_b.data()), P(fc), total_patches, I, s);
    r4dx_gelu_erf_bf16(P(fc), P(fc), total_patches * I, s);
    ApplyLinear(sr, arena, L.fc2, fc, o, total_patches);
    r4dx_bias_add_bf16(P(o), P(L.fc2_b.data()), P(o), total_patches, D, s);
    r4dx_residual_add_bf16(P(h1), P(o), P(h1), total_patches * D, s);
  }

  // 3. Reverse window reorder -> ln_post -> pixel_shuffle.
  r4dx_glimmer_vit_gather_bf16(P(h1), P(rev_idx_dev), P(h0), total_patches, D, s);
  r4dx_layernorm_bf16(P(h0), P(ln_post_w_.data()), P(ln_post_b_.data()), P(h0), total_patches, D,
                      c.layer_norm_eps, s);
  auto* shuffled = arena.Alloc<uint16_t>(static_cast<size_t>(total_merged * c.out_hidden_size), 16);
  r4dx_glimmer_vit_pixel_shuffle_bf16(P(h0), P(shuf_idx_dev), P(shuffled), total_merged, D,
                                      static_cast<int>(c.merge_size), s);

  // 4. Adapter (fc1 -> gelu -> fc2 -> gelu) -> projection -> weightless RMSNorm.
  auto* ad1 = arena.Alloc<uint16_t>(static_cast<size_t>(total_merged * c.projector_hidden_size), 16);
  auto* ad2 = arena.Alloc<uint16_t>(static_cast<size_t>(total_merged * c.projector_hidden_size), 16);
  ApplyLinear(sr, arena, adapter_fc1_, shuffled, ad1, total_merged);
  r4dx_gelu_erf_bf16(P(ad1), P(ad1), total_merged * c.projector_hidden_size, s);
  ApplyLinear(sr, arena, adapter_fc2_, ad1, ad2, total_merged);
  r4dx_gelu_erf_bf16(P(ad2), P(ad2), total_merged * c.projector_hidden_size, s);

  *out_bf16 = core::DeviceBuffer<uint16_t>(static_cast<size_t>(total_merged * Htxt));
  ApplyLinear(sr, arena, vision_proj_, ad2, out_bf16->data(), total_merged);
  r4dx_rmsnorm_bf16(P(out_bf16->data()), P(zeros_text_hidden_.data()), P(out_bf16->data()),
                    total_merged, Htxt, text_rms_eps, s);

  stream.Synchronize();
  arena.Rewind(mark);
}

}  // namespace r4dx::model
