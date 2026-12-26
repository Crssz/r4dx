// r4dx::model::attention::GlimmerAttnLayer -- the attention mixer of one Muse Glimmer 1.5 decoder layer
// (docs/glimmer-plan.md 3.3, task G1-6). LlamaAttnLayer (dense full attention, no QK norm, no output gate) is not
// reused: Glimmer adds a weightless per-head QK RMSNorm, a sigmoid output gate, RoPE on sliding layers only
// (NoPE globals) and a sliding window.
//
// What Forward computes, given the layer's already-normed input (`x_normed` = input_layernorm(h), the caller's):
//   q = q_proj(x_normed);  k = k_proj(x_normed);  v = v_proj(x_normed);  g = gate_proj(x_normed)   (no bias)
//   q = rms(q) * qk_scale;  k = rms(k)            (weightless RMSNorm, eps rms_norm_eps, per head row)
//   q, k = rope(q, k)       sliding layers only: rotate-half pairs over all head_dim dims, theta 500000
//                           (global layers are NoPE: q/k stay as the normed projections)
//   KV write (post-rope K, raw V) into the layer's cache at the absolute positions, BEFORE the attention call
//   o = softmax(q k^T * qk_scale/sqrt(head_dim) [causal, + sliding window on sliding layers]) v   (GQA)
//   o = o * sigmoid(g);  o_out = o_proj(o)       [TP: row-parallel, all-reduced here]
// The post-attention norm, the residual add and the gate's own GEMM input are the CALLER's (the gate GEMM reads
// the same x_normed this takes; the sigmoid multiply is here, next to the attention output it scales).
//
// KV: GemmaKvCache::Contiguous(kv_heads, head_dim, max_ctx), bf16 (v1 has no fp8 KV: no descales are read).
// Attention backend: the libr4d h128-gqa16 kernels (plain for the NoPE globals, windowed for the sliding
// layers) when D == 128, GQA == 16 and the caller passes seqused (below); else the stage-0 reference kernel
// (attn_ref.h; exact, any geometry, window-aware). R4DX_GLIMMER_ATTN=ref forces the reference.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <cstdlib>

#include "kernels/model_kernels.h"
#include "linear.h"
#include "profile_span.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"
#include "r4dx/core/tp_comm.hpp"
#include "r4dx/kernels/kernels.h"
#include "r4dx/model/attention/attn_kernels.h"  // r4dx_model_attn_gate_mul_bf16 (the sigmoid output gate)
#include "r4dx/model/attention/attn_ref.h"
#include "r4dx/model/attention/gemma_attention_layer.hpp"  // GemmaKvCache (contiguous bf16 paged cache)
#include "r4dx/model/attention/lfm2_attention_layer.hpp"   // Lfm2PrefillSplits (the split-KV prefill law)

namespace r4dx::model::attention {

// The h128-gqa16 decode kernels hold q_len x gqa <= 64 rows: T <= 4 at GQA 16 (plain decode is T = 1,
// a DFlash verify window runs one q_len = 1 launch per row).
inline constexpr int kGlimmerDecodeMaxRows = 4;

// R4DX_GLIMMER_ATTN=ref forces the reference kernel (read once).
inline bool GlimmerAttnForceRef() {
  static const bool v = [] {
    const char* e = std::getenv("R4DX_GLIMMER_ATTN");
    return e != nullptr && std::string(e) == "ref";
  }();
  return v;
}

struct GlimmerAttnConfig {
  int hidden = 6656;
  int heads = 32;     // q heads (the rank's under TP)
  int kv_heads = 2;   // kv heads (the rank's under TP)
  int head_dim = 128;
  float rope_theta = 5.0e5f;    // sliding layers only; globals run with use_rope=false
  float qk_scale_factor = 3.87f;  // applied to Q after the weightless QK norm (baked into the attn scale)
  float rms_norm_eps = 1e-5f;     // the QK norm's epsilon
  bool use_rope = true;           // false on global (NoPE) layers
  int sliding_window = 2048;      // 0: full attention (global layers)
  bool IsSliding() const { return sliding_window > 0; }
  int Gqa() const { return heads / kv_heads; }
  // The Q scaling (qk_scale_factor) commutes with the rotation (RoPE is linear), so it is baked into the
  // attention scale: logits are (3.87 R q).(R k) / sqrt(d) either way.
  float Scale() const {
    return qk_scale_factor / std::sqrt(static_cast<float>(head_dim));
  }
};

struct GlimmerAttnLayerWeights {
  const QuantLinear* q = nullptr;
  const QuantLinear* k = nullptr;
  const QuantLinear* v = nullptr;
  const QuantLinear* o = nullptr;
  const QuantLinear* gate = nullptr;
  const uint16_t* zeros_head_dim = nullptr;  // bf16 [head_dim] zeros: the weightless QK norm's (1 + w) with w = 0
};

inline bool GlimmerTpFp8ArEnabled() {
  static const bool kOn = [] {
    const char* e = std::getenv("R4DX_TP_FP8_AR");
    return e != nullptr && std::string(e) == "1";
  }();
  return kOn;
}

class GlimmerAttnLayer {
 public:
  explicit GlimmerAttnLayer(const GlimmerAttnConfig& cfg) : cfg_(cfg) {
    if (cfg_.heads <= 0 || cfg_.kv_heads <= 0 || cfg_.head_dim <= 0 || cfg_.heads % cfg_.kv_heads != 0 ||
        cfg_.head_dim % 2 != 0) {
      throw std::invalid_argument("GlimmerAttnLayer: bad head geometry");
    }
    if (!(cfg_.qk_scale_factor > 0.0f)) throw std::invalid_argument("GlimmerAttnLayer: qk_scale_factor must be > 0");
    if (cfg_.sliding_window < 0) throw std::invalid_argument("GlimmerAttnLayer: sliding_window must be >= 0");
  }

  // x_normed: [T, hidden] bf16. o_out: [T, hidden] bf16 (the o_proj output; all-reduced when comm != null).
  // positions: device int32 [T] -- the absolute positions, which are also the KV write slots (contiguous cache).
  // start_pos: tokens already cached before this call (ctx = start_pos + T).
  // seqused_k: device int32 [1] == ctx (the libr4d kernels read the context length on device). Non-null:
  // the fast path may run (D == 128, GQA == 16, not forced to ref).
  // seqused_rows (a DFlash verify window, T <= 8): device int32 [T] == start_pos + t + 1. Non-null: the fast
  // path runs once per row at that row's own context length (one q_len = 1 launch each), which is exactly what
  // plain decode computed for that position (a q_len = T launch would partition the keys differently and the
  // rows would drift by rounding). Costs T reads of the KV instead of one.
  void Forward(core::Arena& arena, const uint16_t* x_normed, uint16_t* o_out, const GlimmerAttnLayerWeights& w,
               GemmaKvCache& kv, int T, int start_pos, const int32_t* positions, const int32_t* seqused_k,
               hipStream_t stream, SpanAccumulator* prof = nullptr, core::TpComm* comm = nullptr,
               const int32_t* seqused_rows = nullptr,
               const PreQuantizedActivation* x_pre = nullptr) const {
    const int H = cfg_.heads, Hk = cfg_.kv_heads, D = cfg_.head_dim;
    if (T < 1) throw std::invalid_argument("GlimmerAttnLayer::Forward: T must be >= 1");
    if (kv.KvHeads() != Hk || kv.HeadDim() != D) {
      throw std::invalid_argument("GlimmerAttnLayer::Forward: cache geometry mismatch");
    }
    if (w.q == nullptr || w.k == nullptr || w.v == nullptr || w.o == nullptr || w.gate == nullptr ||
        w.zeros_head_dim == nullptr) {
      throw std::invalid_argument("GlimmerAttnLayer::Forward: missing weights");
    }
    const int64_t s = reinterpret_cast<int64_t>(stream);
    const auto P = [](const void* p) { return reinterpret_cast<int64_t>(p); };
    const float eps = cfg_.rms_norm_eps;

    uint16_t* q = arena.Alloc<uint16_t>(static_cast<size_t>(T) * H * D, 16);
    uint16_t* k = arena.Alloc<uint16_t>(static_cast<size_t>(T) * Hk * D, 16);
    uint16_t* v = arena.Alloc<uint16_t>(static_cast<size_t>(T) * Hk * D, 16);
    uint16_t* g = arena.Alloc<uint16_t>(static_cast<size_t>(T) * H * D, 16);
    ProfiledCall(prof, stream, "gemm:attn.q_proj", [&] { ApplyLinear(stream, arena, *w.q, x_normed, q, T, x_pre); });
    ProfiledCall(prof, stream, "gemm:attn.k_proj", [&] { ApplyLinear(stream, arena, *w.k, x_normed, k, T, x_pre); });
    ProfiledCall(prof, stream, "gemm:attn.v_proj", [&] { ApplyLinear(stream, arena, *w.v, x_normed, v, T, x_pre); });
    ProfiledCall(prof, stream, "gemm:attn.gate_proj", [&] { ApplyLinear(stream, arena, *w.gate, x_normed, g, T, x_pre); });
    if (D == 128) {
      ProfiledCall(prof, stream, "attn.qk_norm_rope_kv", [&] {
        const int ring_cap = kv.IsRing() ? static_cast<int>(kv.Blocks() * GemmaKvCache::kBlockSize) : 0;
        r4dx_glimmer_qk_norm_rope_kv_write_bf16(P(q), P(k), P(v), P(positions), P(kv.Data()), T, H,
                                                Hk, D, eps, cfg_.use_rope ? 1 : 0, cfg_.rope_theta,
                                                GemmaKvCache::kBlockSize, kv.KvBlockStride(),
                                                kv.KvHeadStride(), s, ring_cap);
      });
    } else {
      // Weightless QK RMSNorm, in place (r4dx_rmsnorm_bf16's x==out path, the (1 + w) with w = 0 is x * rstd).
      ProfiledCall(prof, stream, "attn.qk_norm", [&] {
        r4dx_rmsnorm_bf16(P(q), P(w.zeros_head_dim), P(q), static_cast<int64_t>(T) * H, D, eps, s);
        r4dx_rmsnorm_bf16(P(k), P(w.zeros_head_dim), P(k), static_cast<int64_t>(T) * Hk, D, eps, s);
      });
      if (cfg_.use_rope) {
        ProfiledCall(prof, stream, "attn.rope", [&] {
          r4dx_rope_neox_bf16(P(q), P(k), P(positions), T, H, Hk, D, cfg_.rope_theta, s);
        });
      }
      ProfiledCall(prof, stream, "attn.kv_write", [&] {
        r4dx_model_kv_write_paged_bf16_hnd(P(k), P(v), P(positions), P(kv.Data()), T, Hk, D,
                                           GemmaKvCache::kBlockSize, kv.KvBlockStride(), kv.KvHeadStride(), s);
      });
    }

    uint16_t* attn_out = arena.Alloc<uint16_t>(static_cast<size_t>(T) * H * D, 16);
    const int ctx = start_pos + T;
    if (D == 128 && cfg_.Gqa() == 16 && seqused_k != nullptr && !GlimmerAttnForceRef()) {
      if (cfg_.IsSliding()) {
        core::r4d::ArgsW w16{};
        w16.q = q;
        w16.kv = kv.Data();
        w16.block_table = kv.BlockTable();
        w16.seqused_k = seqused_k;
        w16.out = attn_out;
        w16.k_descale = nullptr;
        w16.v_descale = nullptr;
        w16.q_descale = nullptr;
        w16.scratch = nullptr;
        w16.num_seqs = 1;
        w16.q_len = T;
        w16.q_heads = H;
        w16.kv_heads = Hk;
        w16.head_dim = D;
        w16.block_size = GemmaKvCache::kBlockSize;
        w16.max_blocks = kv.TableEntries();
        w16.kv_block_stride = kv.KvBlockStride();
        w16.kv_head_stride = kv.KvHeadStride();
        w16.scale = cfg_.Scale();
        w16.splits = 0;
        w16.max_ctx = ctx;
        w16.window = cfg_.sliding_window;
        w16.klimit_ext = nullptr;
        if (seqused_rows != nullptr && T > 1 && T <= 8) {
          core::r4d::ArgsW r = w16;
          r.q_len = 1;
          r.max_ctx = start_pos + T;  // the largest row's: sizes the scratch for every row
          r.scratch = arena.Alloc<uint8_t>(static_cast<size_t>(core::r4d::AttnDecodeWindowH128Gqa16ScratchBytes(r)), 16);
          ProfiledCall(prof, stream, "attn.core_decode", [&] {
            for (int t = 0; t < T; ++t) {
              r.q = q + static_cast<size_t>(t) * H * D;
              r.out = attn_out + static_cast<size_t>(t) * H * D;
              r.seqused_k = seqused_rows + t;
              r.max_ctx = start_pos + t + 1;
              core::r4d::AttnDecodeWindowH128Gqa16Bf16Kv(r, stream);
            }
          });
        } else if (T <= kGlimmerDecodeMaxRows) {
          w16.scratch =
              arena.Alloc<uint8_t>(static_cast<size_t>(core::r4d::AttnDecodeWindowH128Gqa16ScratchBytes(w16)), 16);
          ProfiledCall(prof, stream, "attn.core_decode", [&] {
            core::r4d::AttnDecodeWindowH128Gqa16Bf16Kv(w16, stream);
          });
        } else {
          ProfiledCall(prof, stream, "attn.core_prefill", [&] {
            core::r4d::AttnPrefillWindowH128Gqa16Bf16Kv(w16, stream);
          });
        }
      } else {
        core::r4d::Args a{};
        a.q = q;
        a.kv = kv.Data();
        a.block_table = kv.BlockTable();
        a.seqused_k = seqused_k;
        a.out = attn_out;
        a.k_descale = nullptr;
        a.v_descale = nullptr;
        a.q_descale = nullptr;
        a.scratch = nullptr;
        a.num_seqs = 1;
        a.q_len = T;
        a.q_heads = H;
        a.kv_heads = Hk;
        a.head_dim = D;
        a.block_size = GemmaKvCache::kBlockSize;
        a.max_blocks = kv.TableEntries();
        a.kv_block_stride = kv.KvBlockStride();
        a.kv_head_stride = kv.KvHeadStride();
        a.scale = cfg_.Scale();
        a.splits = 0;
        a.max_ctx = ctx;
        if (seqused_rows != nullptr && T > 1 && T <= 8) {
          core::r4d::Args r = a;
          r.q_len = 1;
          r.max_ctx = start_pos + T;  // the largest row's: sizes the scratch for every row
          r.scratch = arena.Alloc<uint8_t>(static_cast<size_t>(core::r4d::AttnDecodeH128Gqa16ScratchBytes(r)), 16);
          ProfiledCall(prof, stream, "attn.core_decode", [&] {
            for (int t = 0; t < T; ++t) {
              r.q = q + static_cast<size_t>(t) * H * D;
              r.out = attn_out + static_cast<size_t>(t) * H * D;
              r.seqused_k = seqused_rows + t;
              r.max_ctx = start_pos + t + 1;
              core::r4d::AttnDecodeH128Gqa16Bf16Kv(r, stream);
            }
          });
        } else if (T <= kGlimmerDecodeMaxRows) {
          a.scratch = arena.Alloc<uint8_t>(static_cast<size_t>(core::r4d::AttnDecodeH128Gqa16ScratchBytes(a)), 16);
          ProfiledCall(prof, stream, "attn.core_decode", [&] {
            core::r4d::AttnDecodeH128Gqa16Bf16Kv(a, stream);
          });
        } else {
          const int splits = Lfm2PrefillSplits(ctx, T, Hk);
          if (splits > 1) {
            a.splits = splits;
            a.scratch =
                arena.Alloc<uint8_t>(static_cast<size_t>(core::r4d::AttnPrefillSplitKvH128Gqa16ScratchBytes(a)), 256);
            ProfiledCall(prof, stream, "attn.core_prefill", [&] {
              core::r4d::AttnPrefillSplitKvH128Gqa16Bf16Kv(a, stream);
            });
          } else {
            ProfiledCall(prof, stream, "attn.core_prefill", [&] {
              core::r4d::AttnPrefillH128Gqa16Bf16Kv(a, stream);
            });
          }
        }
      }
    } else {
      R4dxGemmaAttnRefArgs a{};
      a.q = P(q);
      a.kv = P(kv.Data());
      a.block_table = P(kv.BlockTable());
      a.out = P(attn_out);
      a.k_descale = 0;
      a.v_descale = 0;
      a.klimit_ext = 0;
      a.q_len = T;
      a.q_heads = H;
      a.kv_heads = Hk;
      a.head_dim = D;
      a.block_size = GemmaKvCache::kBlockSize;
      a.ctx = ctx;
      a.window = cfg_.IsSliding() ? cfg_.sliding_window : 0;
      a.scale = cfg_.Scale();
      a.kv_block_stride = kv.KvBlockStride();
      a.kv_head_stride = kv.KvHeadStride();
      ProfiledCall(prof, stream, "attn.core_ref", [&] {
        const int rc = r4dx_gemma_attn_ref_bf16kv(&a, s);
        if (rc != 0) throw std::runtime_error("GlimmerAttnLayer: the reference attention kernel returned " + std::to_string(rc));
      });
    }
    // The sigmoid output gate: o = attn_out * sigmoid(gate_proj(x_normed)), then o_proj.
    const int64_t hd = static_cast<int64_t>(H) * D;
    if (W4a8UseFor(*w.o, T) && hd % 64 == 0) {
      const int g_o = EffectiveW4a16Group(w.o->w4a16_group);
      const int64_t m_pad = ((static_cast<int64_t>(T) + 15) / 16) * 16;
      uint8_t* a8 = arena.Alloc<uint8_t>(static_cast<size_t>(m_pad * hd), 16);
      float* sa = arena.Alloc<float>(static_cast<size_t>((hd / g_o) * m_pad * 2), 16);
      ProfiledCall(prof, stream, "attn.gate_mul_w4a8", [&] {
        r4dx_attn_gate_mul_w4a8_bf16(P(attn_out), P(g), P(a8), P(sa), T, hd, g_o, s);
      });
      PreQuantizedActivation pre_o;
      pre_o.a8 = a8;
      pre_o.sa = sa;
      pre_o.w4a8_group = g_o;
      ProfiledCall(prof, stream, "gemm:attn.o_proj",
                   [&] { ApplyLinear(stream, arena, *w.o, attn_out, o_out, T, &pre_o); });
    } else {
      ProfiledCall(prof, stream, "attn.gate_mul", [&] {
        r4dx_model_attn_gate_mul_bf16(P(attn_out), P(g), P(attn_out), static_cast<int64_t>(T) * hd, s);
      });
      ProfiledCall(prof, stream, "gemm:attn.o_proj", [&] { ApplyLinear(stream, arena, *w.o, attn_out, o_out, T); });
    }
    if (comm != nullptr) {
      ProfiledCall(prof, stream, "tp.allreduce", [&] {
        if (T >= 64 && (cfg_.hidden % 16) == 0 && GlimmerTpFp8ArEnabled()) {
          comm->AllReduceSumBf16RowsFp8(o_out, T, cfg_.hidden, stream);
        } else {
          comm->AllReduceSumBf16Rows(o_out, T, cfg_.hidden, stream);
        }
      });
    }
  }

  const GlimmerAttnConfig& Config() const { return cfg_; }

 private:
  GlimmerAttnConfig cfg_;
};

}  // namespace r4dx::model::attention
