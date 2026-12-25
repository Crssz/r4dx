// r4dx::kernels -- device kernels for NemoChonk-Nano-95B-A7B-Preview (`nemochonk`).
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

extern "C" {

// Repeats embed_tokens[ids[t]] across S streams: out [T, S, H] bf16.
void r4dx_nc_embed_repeat_bf16(const uint16_t* embed_tokens, const int32_t* ids, uint16_t* streams_out,
                               int64_t T, int64_t S, int64_t H, hipStream_t stream);

// Hyper-connection read + RMSNorm:
//   acc[t, j] = sum_{s=0..S-1} w_read[s] * streams[t, s, j]
//   out[t, j] = acc[t, j] * rsqrt(mean(acc^2) + eps) * norm_w[j]
void r4dx_nc_hc_read_norm_bf16(const uint16_t* streams, const float* w_read, const uint16_t* norm_w,
                               uint16_t* out, int64_t T, int64_t S, int64_t H, float eps, hipStream_t stream);

// Hyper-connection write + mix:
//   streams_out[t, s, j] = sum_{k=0..S-1} mix[s*S + k] * streams[t, k, j] + w_write[s] * update[t, j]
// Safe when streams_out == streams (uses local copies of the S scalars per (t, j)).
void r4dx_nc_hc_write_mix_bf16(const uint16_t* streams, const float* mix, const float* w_write,
                               const uint16_t* update, uint16_t* streams_out,
                               int64_t T, int64_t S, int64_t H, hipStream_t stream);

// Fused hyper-connection write + mix followed immediately by 1 or 2 read + RMSNorm passes.
// out1 / w_read1 / norm_w1 must be non-null; out2 / w_read2 / norm_w2 are optional (may be nullptr).
// Safe when streams_out == streams.
void r4dx_nc_hc_write_mix_read_norm_bf16(
    const uint16_t* streams, const float* mix, const float* w_write, const uint16_t* update,
    uint16_t* streams_out,
    const float* w_read1, const uint16_t* norm_w1, uint16_t* out1,
    const float* w_read2, const uint16_t* norm_w2, uint16_t* out2,
    int64_t T, int64_t S, int64_t H, float eps, hipStream_t stream);

// Hyper-connection read without norm, written into out[t * out_stride + j] (for DFlash feature taps).
// mode 0: use w_read[s]; mode 1: uniform 1/S (mean); mode 2: uniform 1 (sum).
void r4dx_nc_hc_read_bf16(const uint16_t* streams, const float* w_read, uint16_t* out,
                          int64_t T, int64_t S, int64_t H, int64_t out_stride, int mode,
                          hipStream_t stream);

// Concatenates q[T, q_dim], k[T, k_dim], v[T, v_dim] (bf16), runs causal depthwise conv1d (kernel K)
// updating conv_state[(K-1) * ch] (fp32), applies SiLU, writes mixed[T, ch] (fp32).
// If conv_hist_out != nullptr, saves post-token-t conv_state into conv_hist_out[t * (K-1) * ch].
void r4dx_nc_gdp_concat_conv_silu_f32(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                      const uint16_t* conv_w, float* conv_state, float* mixed_out,
                                      int64_t T, int64_t q_dim, int64_t k_dim, int64_t v_dim,
                                      int64_t conv_k, hipStream_t stream,
                                      float* conv_hist_out = nullptr,
                                      const int32_t* tree_parent = nullptr);

// Gated DeltaProduct (GDP) recurrent update over T tokens sequentially per head.
// mixed: [T, gh*(d + r*(d + v))] fp32 (normalized in-place on sharded path)
// alpha: [T, gh] bf16, beta: [T, gh*r] bf16, gate: [T, gh*v] bf16
// ssm_a: [gh] fp32, dt_bias: [gh] fp32, ssm_norm: [gh*v] fp32
// state: [gh, v, d] fp32 when d==128 && v%16==0 (transposed sharded fast path), else [gh, d, v]
// out:   [T, gh*v] bf16
// If ssm_hist_out != nullptr, saves post-token-t state into ssm_hist_out[t * gh * d * v].
// raw_out_scratch [T*gh*v], decay_scratch [T*gh], beta_scratch [T*gh*r] used on sharded path.
void r4dx_nc_gdp_recurrent_bf16(const float* mixed, const uint16_t* alpha, const uint16_t* beta,
                                const uint16_t* gate, const float* ssm_a, const float* dt_bias,
                                const float* ssm_norm, float* state, uint16_t* out,
                                int64_t T, int64_t gh, int64_t d, int64_t v, int64_t r,
                                float rms_eps, float decay_min, hipStream_t stream,
                                float* ssm_hist_out = nullptr,
                                float* raw_out_scratch = nullptr,
                                float* decay_scratch = nullptr,
                                float* beta_scratch = nullptr,
                                const int32_t* tree_parent = nullptr);

// Full LayerNorm (mean + var) from bf16 input to bf16 output (for indexer q_norm on hidden x).
void r4dx_nc_layernorm_bf16(const uint16_t* x, const float* w, const float* b, uint16_t* out,
                            int64_t T, int64_t D, float eps, hipStream_t stream);

// Full LayerNorm (mean + var) from bf16 input into a bf16 cache at [pos, pos + T).
// If pos_dev != nullptr, reads base position from device memory (graph-capture safe).
void r4dx_nc_layernorm_bf16_cache(const uint16_t* x, const float* w, const float* b, uint16_t* cache,
                                  int64_t T, int64_t start_pos, const int32_t* pos_dev,
                                  int64_t D, float eps, hipStream_t stream);

// Appends K, V [T, hd] bf16 to fp8 e4m3fn KV cache [max_ctx, hd] with per-position fp32 scale.
// If pos_dev != nullptr, reads base position from device memory (graph-capture safe).
void r4dx_nc_append_kv_fp8(const uint16_t* k, const uint16_t* v,
                           uint8_t* k_cache, uint8_t* v_cache,
                           float* k_scale, float* v_scale,
                           int64_t T, int64_t start_pos, const int32_t* pos_dev,
                           int64_t hd, hipStream_t stream);

// Parallel 2-pass DSA lightning indexer (bf16 k_idx_cache, radix top-k selection).
// score_scratch: [T * max_n_kv] fp32.
// If pos_dev != nullptr, always launches and early-returns on device when n_kv <= top_k.
void r4dx_nc_indexer_topk(const uint16_t* q_idx, const uint16_t* k_idx_cache, const uint16_t* w_idx,
                          int32_t* selected_out, float* score_scratch,
                          int64_t T, int64_t start_pos, const int32_t* pos_dev,
                          int64_t ih, int64_t idim, int64_t top_k, int64_t max_n_kv,
                          hipStream_t stream);

// Causal warp-per-head MQA attention over fp8 e4m3fn KV cache (NoPE), with optional split-KV for T==1.
// When T == 1 and split_kv > 1, uses split_o [n_heads * split_kv * hd], split_m/l [n_heads * split_kv].
// If pos_dev != nullptr, reads base position from device memory (graph-capture safe).
void r4dx_nc_mqa_attn_fp8(const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
                          const float* k_scale, const float* v_scale,
                          const int32_t* selected_indices, uint16_t* out,
                          float* split_o, float* split_m, float* split_l,
                          int64_t T, int64_t start_pos, const int32_t* pos_dev,
                          int64_t n_heads, int64_t hd, int64_t top_k, int64_t split_kv,
                          float scale, hipStream_t stream,
                          const uint32_t* tree_mask = nullptr);

// Smooth tanh-clamped squared ReLU: y = limit * tanh(x / limit); out = (y > 0) ? y * y : 0.
void r4dx_nc_relu_sqr_tanh_clamp_bf16(const uint16_t* in, uint16_t* out, int64_t n, float limit,
                                      hipStream_t stream);

// NemoChonk MoE router: logits = router[E, H] @ shortcut[T, H]^T (fp32), sigmoid, warp-parallel top-K.
// prob_scratch / sel_scratch: [T * E] fp32 each.
void r4dx_nc_router_topk_f32(const uint16_t* shortcut, const float* router_w, const float* bias,
                             int32_t* topk_ids, float* topk_weights,
                             float* prob_scratch, float* sel_scratch,
                             int64_t T, int64_t H, int64_t E, int64_t K,
                             bool norm_weights, bool bias_on_logits, float scale, hipStream_t stream);

// Routed MoE experts forward (bf16): accumulates weighted expert outputs into latent_out[T, L] fp32.
void r4dx_nc_moe_experts_bf16(const uint16_t* latent_in, const int32_t* topk_ids, const float* topk_weights,
                              const uint16_t* up_all, const uint16_t* down_all,
                              float* exp_act_scratch, float* latent_out,
                              int64_t T, int64_t L, int64_t F, int64_t K, float clamp_limit,
                              hipStream_t stream);

// Routed MoE experts forward (w4a16) using gfx1201 WMMA 16x16x16 f16 for T==1 and T>=2 grouped.
// latent_f16_scratch: [T * L] uint16 (f16). exp_act_f16_scratch: [T * K * F] uint16 (f16).
// down_scratch: [T * K * L] fp32.
// Group-plan buffers (used when T >= 2):
//   exp_counts [E], exp_offsets [E + 1], sorted_tk [T * K],
//   grp_expert [max_g], grp_start [max_g], grp_count [max_g], plan_meta [1] (max_g = min(T*K, E + T*K/16)).
// If routed_norm_w != nullptr && lat_norm_out != nullptr, fuses K-reduce + RMSNorm into lat_norm_out (bf16).
void r4dx_nc_moe_experts_w4a16(const uint16_t* latent_in, const int32_t* topk_ids, const float* topk_weights,
                               const uint32_t* up_wq, const uint32_t* up_wsz,
                               const uint32_t* down_wq, const uint32_t* down_wsz,
                               uint16_t* latent_f16_scratch, uint16_t* exp_act_f16_scratch,
                               float* down_scratch,
                               int32_t* exp_counts, int32_t* exp_offsets, int32_t* sorted_tk,
                               int32_t* grp_expert, int32_t* grp_start, int32_t* grp_count, int32_t* plan_meta,
                               const uint16_t* routed_norm_w, uint16_t* lat_norm_out, float* latent_out_f32,
                               int64_t T, int64_t L, int64_t E, int64_t F, int64_t K, int group,
                               float clamp_limit, float rms_eps, hipStream_t stream);

// Routed MoE experts forward (native raw GGUF blocks: fmt 1=IQ3_XXS, 2=IQ2_XS, 3=IQ2_XXS, 4=MXFP4).
// exp_act_f32_scratch: [T * K * F] fp32. down_scratch: [T * K * L] fp32.
// When T >= 2 and group-plan buffers + f16 scratches are provided, uses grouped gfx1201 WMMA 16x16x16 f16.
void r4dx_nc_moe_experts_iq3xxs(const uint16_t* latent_in, const int32_t* topk_ids, const float* topk_weights,
                                const uint8_t* up_iq3xxs, const uint8_t* down_iq3xxs,
                                int up_fmt, int down_fmt,
                                float* exp_act_f32_scratch, float* down_scratch,
                                const uint16_t* routed_norm_w, uint16_t* lat_norm_out, float* latent_out_f32,
                                int64_t T, int64_t L, int64_t E, int64_t F, int64_t K,
                                float clamp_limit, float rms_eps, hipStream_t stream,
                                uint16_t* latent_f16_scratch = nullptr,
                                uint16_t* exp_act_f16_scratch = nullptr,
                                int32_t* exp_counts = nullptr,
                                int32_t* exp_offsets = nullptr,
                                int32_t* sorted_tk = nullptr,
                                int32_t* grp_expert = nullptr,
                                int32_t* grp_start = nullptr,
                                int32_t* grp_count = nullptr,
                                int32_t* plan_meta = nullptr);

// RMSNorm from fp32 input to bf16 output (for MoE routed_norm on bf16 experts path).
void r4dx_nc_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                                 int64_t T, int64_t D, float eps, hipStream_t stream);

// Elementwise add bf16: out[i] = a[i] + b[i].
void r4dx_nc_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n, hipStream_t stream);

// Widen bf16 -> fp32 (for unemb_logits_in_fp32).
void r4dx_nc_bf16_to_f32(const uint16_t* in, float* out, int64_t n, hipStream_t stream);

// General bf16 linear (supports any N, K without alignment restrictions, e.g. indexer.w_proj N=4, gdp.alpha N=24).
void r4dx_nc_linear_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int64_t T, int64_t N, int64_t K, hipStream_t stream);

}  // extern "C"
