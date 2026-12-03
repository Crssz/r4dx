// src/transcribe/moss_kernels.h -- C ABI HIP kernels for MOSS-Transcribe-Diarize on gfx1201.
// All entry points take device pointers and stream as int64_t and return 0 on success, negative on error.
#pragma once

#include <cstdint>

extern "C" {

// Epilogue activations for r4dx_moss_gemm_bf16_epilogue_nt:
//   0 = none, 1 = gelu_erf, 2 = silu
int r4dx_moss_gemm_bf16_epilogue_nt(int64_t a, int64_t w, int64_t bias, int64_t residual,
                                    int64_t c, int M, int K, int N, int act, int64_t stream);

// C[M, N] = A[M, K] @ W[N, K]^T, all BF16 row-major, fp32 accumulate.
// Requires M >= 1, K >= 16, N >= 16, K % 16 == 0, N % 16 == 0.
int r4dx_moss_gemm_bf16_nt(int64_t a, int64_t w, int64_t c, int M, int K, int N, int64_t stream);

// Splits fused [T, q_dim + 2 * kv_dim] BF16 into contiguous q[T, q_dim], k[T, kv_dim], v[T, kv_dim].
int r4dx_moss_split_qkv_bf16(int64_t qkv, int64_t q, int64_t k, int64_t v, int T, int q_dim,
                             int kv_dim, int64_t stream);

// im2col for Whisper conv1 (channel-first input [C_in, L_in] BF16 -> [L_out, C_in * 3] BF16,
// kernel_size=3, padding=1).
int r4dx_moss_im2col_chfirst_bf16(int64_t in_cl, int64_t out_lk, int C_in, int L_in, int stride,
                                  int64_t stream);

// im2col for Whisper conv2 (time-major input [L_in, C_in] BF16 -> [L_out, C_in * 3] BF16,
// kernel_size=3, padding=1).
int r4dx_moss_im2col_timemajor_bf16(int64_t in_lc, int64_t out_lk, int L_in, int C_in, int stride,
                                    int64_t stream);

// WMMA FlashAttention bidirectional MHA for Whisper encoder (head_dim == 64).
// q, k, v, out: [T, heads, 64] BF16 contiguous.
int r4dx_moss_whisper_attn_bf16(int64_t q, int64_t k, int64_t v, int64_t out, int T, int heads,
                                int head_dim, float scale, int64_t stream);

// Elementwise SiLU: out[i] = bf16(x[i] / (1 + expf(-x[i]))). Supports in-place (out == x).
int r4dx_moss_silu_bf16(int64_t x, int64_t out, int64_t n, int64_t stream);

// Overwrites hidden[audio_positions[i], :] with audio_embeds[i, :] for i in [0, n_audio).
int r4dx_moss_scatter_audio_bf16(int64_t hidden, int64_t audio_embeds, int64_t audio_positions,
                                 int n_audio, int hidden_size, int64_t stream);

// Appends k_in, v_in [T, kv_heads, head_dim] BF16 into k_cache, v_cache at rows [pos0, pos0 + T).
int r4dx_moss_kv_append_bf16(int64_t k_in, int64_t v_in, int64_t k_cache, int64_t v_cache, int pos0,
                             int T, int kv_heads, int head_dim, int64_t stream);

// WMMA FlashAttention causal GQA prefill for Qwen3 (head_dim == 128, q_heads % kv_heads == 0).
// q, out: [T, q_heads, 128] BF16; k_cache, v_cache: [>= pos0 + T, kv_heads, 128] BF16.
int r4dx_moss_causal_gqa_prefill_bf16(int64_t q, int64_t k_cache, int64_t v_cache, int64_t out,
                                      int pos0, int T, int q_heads, int kv_heads, int head_dim,
                                      float scale, int64_t stream);

// Causal GQA decode for Qwen3 (T == 1, head_dim == 128, q_heads % kv_heads == 0).
int r4dx_moss_causal_gqa_decode_bf16(int64_t q, int64_t k_cache, int64_t v_cache, int64_t out,
                                     int kv_len, int q_heads, int kv_heads, int head_dim,
                                     float scale, int64_t stream);

// Device-position causal GQA decode (reads kv_len = *pos_dev + 1 on device; HIP-Graph capturable).
int r4dx_moss_causal_gqa_decode_dev_bf16(int64_t q, int64_t k_cache, int64_t v_cache, int64_t out,
                                         int64_t pos_dev, int q_heads, int kv_heads, int head_dim,
                                         float scale, int64_t stream);

// Split-K GQA decode across kv_heads * splits blocks (head_dim == 128; HIP-Graph capturable).
// partial_buf must hold >= q_heads * splits * 130 floats.
int r4dx_moss_causal_gqa_decode_split_dev_bf16(int64_t q, int64_t k_cache, int64_t v_cache,
                                               int64_t out, int64_t partial_buf, int64_t pos_dev,
                                               int q_heads, int kv_heads, int head_dim, int splits,
                                               float scale, int64_t stream);

// Peak-bandwidth M = 1 BF16 matvec: out[n] = bf16(sum_k x[k] * w[n, k]). K % 8 == 0.
int r4dx_moss_matvec_bf16(int64_t x, int64_t w, int64_t out, int K, int N, int64_t stream);

// Fused M = 1 QKV matvec reading x once from w_qkv [q_dim + 2*kv_dim, K] into q, k, v.
int r4dx_moss_matvec_qkv_m1_bf16(int64_t x, int64_t w_qkv, int64_t q_out, int64_t k_out,
                                 int64_t v_out, int K, int q_dim, int kv_dim, int64_t stream);

// Fused M = 1 (optional residual add -> hidden_out) + RMSNorm + QKV matvec.
// When sub != 0 and hidden_out != 0, caller must ensure hidden_out != hidden_in.
int r4dx_moss_res_rms_matvec_qkv_m1_bf16(int64_t hidden_in, int64_t sub, int64_t hidden_out,
                                         int64_t norm_w, int64_t w_qkv, int64_t q_out,
                                         int64_t k_out, int64_t v_out, int K, int q_dim,
                                         int kv_dim, float eps, int64_t stream);

// Fused M = 1 gate_up + silu_mul: act[i] = bf16(silu(x @ w_gate[i]) * (x @ w_up[i])).
int r4dx_moss_matvec_gate_up_silu_m1_bf16(int64_t x, int64_t w_gate_up, int64_t act_out, int K,
                                          int intermediate, int64_t stream);

// Fused M = 1 (optional residual add -> hidden_out) + RMSNorm + gate_up + silu_mul.
// When sub != 0 and hidden_out != 0, caller must ensure hidden_out != hidden_in.
int r4dx_moss_res_rms_matvec_gate_up_silu_m1_bf16(int64_t hidden_in, int64_t sub,
                                                  int64_t hidden_out, int64_t norm_w,
                                                  int64_t w_gate_up, int64_t act_out, int K,
                                                  int intermediate, float eps, int64_t stream);

// Fused M = 1 Qwen3 attention precore using device *pos_dev (HIP-Graph capturable):
// per-head plain RMSNorm on Q & K, NeoX RoPE on Q & K, and append roped K + raw V to cache.
int r4dx_moss_qwen3_attn_precore_dev_bf16(int64_t q, int64_t k, int64_t v, int64_t q_norm,
                                         int64_t k_norm, int64_t pos_dev, int64_t k_cache,
                                         int64_t v_cache, int q_heads, int kv_heads, int head_dim,
                                         float rms_eps, float rope_theta, int64_t stream);

// M = 1 BF16 matvec with FP32 output logits: logits_f32[n] = sum_k hidden[k] * embed_w[n, k].
int r4dx_moss_lm_head_f32(int64_t hidden, int64_t embed_w, int64_t logits_f32, int K, int vocab,
                          int64_t stream);

// Subtracts alpha * counts[i] from logits_f32[token_ids[i]] for i in [0, n_entries).
int r4dx_moss_apply_freq_penalty_f32(int64_t logits_f32, int64_t token_ids, int64_t counts,
                                     int n_entries, int vocab, float alpha, int64_t stream);

// Fused LM head + repetition penalty (seen_mask[vocab] u8) + optional freq penalty (freq_counts[vocab] i32)
// + argmax -> *out_tok_dev (HIP-Graph capturable). partial_vals/ids need >= 512 elements.
int r4dx_moss_lm_head_penalized_argmax_f32(int64_t hidden, int64_t embed_w, int64_t seen_mask,
                                           int64_t freq_counts, int64_t partial_vals,
                                           int64_t partial_ids, int64_t out_tok_dev, int K,
                                           int vocab, float rep_penalty, float freq_alpha,
                                           int64_t stream);

// Fused (hidden_in + sub) + RMSNorm(norm_w) + LM head + penalized argmax + post_decode_step.
// partial_vals/ids need >= 512 elements.
int r4dx_moss_lm_head_res_rms_penalized_argmax_step_f32(
    int64_t hidden_in, int64_t sub, int64_t norm_w, int64_t embed_w, int64_t seen_mask,
    int64_t structural_mask, int64_t freq_ring, int64_t freq_counts, int64_t ring_head_dev,
    int64_t ring_filled_dev, int64_t partial_vals, int64_t partial_ids, int64_t cur_tok_dev,
    int64_t cur_pos_dev, int K, int vocab, float eps, float rep_penalty, float freq_alpha,
    int freq_window, int64_t stream);

// Sets seen_mask[token_ids[i]] = 1 for i in [0, n).
int r4dx_moss_mark_seen_u8(int64_t token_ids, int n, int64_t seen_mask, int vocab, int64_t stream);

// Graph-tail bookkeeping: marks seen_mask[*cur_tok_dev]=1, updates recent-window freq ring/counts
// when freq_window > 0, and increments *cur_pos_dev.
int r4dx_moss_post_decode_step(int64_t cur_tok_dev, int64_t cur_pos_dev, int64_t seen_mask,
                               int64_t structural_mask, int64_t freq_ring, int64_t freq_counts,
                               int64_t ring_head_dev, int64_t ring_filled_dev, int freq_window,
                               int vocab, int64_t stream);

}  // extern "C"
