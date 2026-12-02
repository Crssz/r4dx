// Inkling2 (inkling2_loop) device pieces (docs/inkling2-plan.md 3.3, 5). Same plain C ABI as lfm2_kernels.h:
// device pointers and the stream as int64_t, shapes / strides in ELEMENTS, fp32 math. Implemented in
// src/kernels/src/inkling2_kernels.hip (its own hipcc object, r4dx_kernels.hip's flags, -ffp-contract=off). The
// SPEC of every entry point is the CPU reference r4dx/kernels/inkling2_ref.hpp (HF semantics); the kernels evaluate
// the same expressions, with block-reduction sum orders (the GPU tests compare with a tolerance). Every entry point
// counts one launch into r4dx_kernel_launch_counter (after its early return for empty work) and throws
// std::runtime_error on a violated precondition (callers: /EHc- or the model's own checks).
//
// REUSED, no new kernel (the math matches HF exactly):
//   embedding + embed_norm      r4dx_embedding_gather_bf16 + r4dx_rmsnorm_plain_bf16 (out_fp32 = 1): h fp32
//   attn_norm / q,k,v_input_norm / mlp_norm / final norm on the fp32 residual
//                               r4dx_rmsnorm_plain_f32in_bf16 (bf16 out = the GEMM input, plain weight w)
//   fp32 -> bf16                r4dx_f32_to_bf16
//   MoE sort / gather / combine r4dx_lfm2_moe_sort, r4dx_lfm2_moe_gather_bf16, r4dx_lfm2_moe_combine_bf16 (fp32
//                               combine in slot order, one bf16 rounding; <= 256 experts)
// NEW (below): the attention residual, the static and dynamic short convolutions (with the fp32 residual add fused),
// the per-head clip / rms (optionally writing into the paged bf16 KV cache), the relative-bias bank mix, the sigmoid
// output gate, the message gate, the sigmoid top-k router (Inkling's 1e-20 and up to 256 experts: LFM2's router has
// 1e-6 and <= 64), the softcapped SwiGLU, the final logit softcap, and the reference attention with bias + sink.
#pragma once

#include <cstdint>

extern "C" {

// ---- attention residual (inkling2_ref::AttnRes) --------------------------------------------------------------------
// out[q][t][:] = sum_i softmax_i((queries[q] . rms(S_i[t])) / sqrt(H)) * rms(S_i[t]),  S_i = states[i] (fp32 [T, H],
// row stride H). `states`: a HOST array of n_states device pointers (1..6), in stack order (blocks..., partial).
// queries: fp32 [nq, H], nq 1..4. out: fp32 [nq, T, H]. eps: 1e-6. One workgroup per token. H <= 8192.
void r4dx_inkling2_attnres_f32(const int64_t* states, int n_states, int64_t queries, int nq, int64_t out, int T,
                               int H, float eps, int64_t stream);

// Same as r4dx_inkling2_attnres_f32, but takes pre-computed per-token inverse RMS pointers `inv_rms[i]` (each fp32 [T]
// holding rsqrt(mean(S_i[t]^2) + eps), or 0 to compute on the fly). When `norm_weight != 0` and `out_bf16 != 0`
// (for nq == 1), also fuses the downstream RMSNorm `out_bf16[t, :] = bf16(rms(out[t, :]) * norm_weight[:])` into the
// same kernel launch (if `out == 0`, skips writing the fp32 intermediate altogether).
void r4dx_inkling2_attnres_prenorm_f32(const int64_t* states, const int64_t* inv_rms, int n_states, int64_t queries,
                                       int nq, int64_t out, int64_t norm_weight, int64_t out_bf16, int T, int H,
                                       float eps, int64_t stream);

// Compute per-row inverse RMS `inv_out[t] = rsqrt(mean(x[t, :]^2) + eps)` over x fp32 [T, H].
void r4dx_inkling2_row_inv_rms_f32(int64_t x, int64_t inv_out, int T, int H, float eps, int64_t stream);

// Fused decode (T == 1) static short convolution + residual add + inverse RMS `inv_out[0] = rsqrt(mean(out^2) + eps)`.
void r4dx_inkling2_sconv_static_hist_norm_f32(int64_t x, int x_bf16, int64_t weight, int64_t state, int64_t residual,
                                              int64_t out, int64_t hist, int64_t inv_out, int T, int C, float eps,
                                              int64_t stream);

// Paired K and V static short convolution in a single kernel launch (x_k, x_v: [T, C] bf16 or fp32).
void r4dx_inkling2_sconv_static_pair_hist_f32(int64_t x_k, int64_t x_v, int x_bf16, int64_t w_k, int64_t w_v,
                                              int64_t state_k, int64_t state_v, int64_t out_k, int64_t out_v,
                                              int64_t hist_k, int64_t hist_v, int T, int C, int64_t stream);

// Fused sliding-layer K/V static short convolution + K head_clip + V head_rms + paged bf16 KV write in one launch.
// Eliminates intermediate fp32 kc/vc buffers and 2 kernel launches per sliding visit (hd == 128, C == kv_heads * 128).
void r4dx_inkling2_sconv_kv_paged_bf16(int64_t x_k, int64_t x_v, int64_t w_k, int64_t w_v, int64_t state_k,
                                       int64_t state_v, int64_t hist_k, int64_t hist_v, float qk_clip, float eps,
                                       int64_t pos0, int64_t pos_dev, int64_t kv_out, int64_t block_table,
                                       int block_size, int64_t kv_block_stride, int64_t kv_head_stride, int T,
                                       int kv_heads, int64_t stream);

// Batched 2-way small dense GEMM for full-layer K/V dynamic conv projections (M <= 16).
void r4dx_inkling2_dense2_bf16(int64_t x0, int64_t x1, int64_t w0, int64_t w1, int64_t out0, int64_t out1, int M, int N,
                               int K, int64_t stream);

// Fused full-layer K/V dynamic short convolution + K head_clip + V head_rms + paged KV write (bf16 or fp8) in 1 launch.
void r4dx_inkling2_sconv_dyn_kv_paged(int64_t x_k, int64_t x_v, int64_t dyn_k, int64_t dyn_v, int64_t sw_k,
                                      int64_t sw_v, int64_t state_k, int64_t state_v, int64_t hist_k, int64_t hist_v,
                                      float qk_clip, float eps, int64_t pos0, int64_t pos_dev, int64_t kv_out,
                                      int out_fp8, int64_t block_table, int block_size, int64_t kv_block_stride,
                                      int64_t kv_head_stride, int T, int kv_heads, int64_t stream);

// Fill rows 1..B-1 of resid [B, H] bf16 with mask_embed [H] bf16 in a single launch.
void r4dx_inkling2_dspark_fill_mask_bf16(int64_t resid, int64_t mask_embed, int B, int H, int64_t stream);

// Fused Q (bf16 out) + R (fp32 out) head_clip in a single launch (both read bf16 inputs and share pos0/log_scaling).
void r4dx_inkling2_head_clip_qr(int64_t q_in, int64_t q_in_stride, int64_t q_scale, float q_thresh, int64_t q_out,
                                int q_d, int64_t r_in, int64_t r_in_stride, int64_t r_scale, float r_thresh,
                                int64_t r_out, int r_d, int64_t pos0, int64_t pos_dev, float log_alpha, float log_floor,
                                int T, int heads, int64_t stream);

// Batched 3-gate (Q, K, V) MsgGate prep, down GEMM, apply, and RMSNorm -> bf16 in 4 launches instead of 12.
// If x_stride == 0 (sliding layers), all 3 gates share the single [T, H] input `x`; if x_stride == T * H (full layers),
// gate g reads `x + g * T * H`. `m_all` is `[3, T, H]` fp32 contiguous (`msg(0..2)`).
void r4dx_inkling2_msg_gate_prep3_bf16(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t out_cat, int T, int H,
                                       float eps, int64_t stream);
void r4dx_inkling2_dense3_bf16(int64_t x_all, int64_t w0, int64_t w1, int64_t w2, int64_t out_all, int M, int N, int K,
                               int64_t stream);
void r4dx_inkling2_msg_gate_apply3_f32(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t g_all, int64_t forget0,
                                       int64_t forget1, int64_t forget2, int64_t gain0, int64_t gain1, int64_t gain2,
                                       int64_t out_all, int T, int H, int R, int64_t stream);
void r4dx_inkling2_rmsnorm3_f32in_bf16(int64_t x_all, int64_t w0, int64_t w1, int64_t w2, int64_t out0, int64_t out1,
                                       int64_t out2, int T, int H, float eps, int64_t stream);

// Dedicated Inkling2 MoE sort, uint4-vectorized gather, and uint4-vectorized combine (separated from LFM2).
void r4dx_inkling2_moe_sort(int64_t ids, int T, int top_k, int n_experts, int64_t expert_counts,
                            int64_t expert_offsets, int64_t sorted_pairs, int64_t pos_of_pair, int64_t stream);
void r4dx_inkling2_moe_gather_bf16(int64_t x, int64_t sorted_pairs, int64_t out, int n_pairs, int top_k, int hidden,
                                   int64_t x_row_stride, int64_t valid_pairs, int64_t stream);
void r4dx_inkling2_moe_gather_fp8(int64_t x_fp8, int64_t x_scale, int64_t sorted_pairs, int64_t out_fp8,
                                  int64_t out_scale, int n_pairs, int top_k, int hidden, int64_t x_row_stride,
                                  int64_t valid_pairs, int64_t stream);
void r4dx_inkling2_moe_combine_bf16(int64_t y, int64_t pos_of_pair, int64_t w, int64_t out, int T, int top_k,
                                    int hidden, int64_t stream);

// ---- static short convolution (inkling2_ref::SconvStatic) ---------------------------------------------------------
// out_t = [residual_t +] (w0 x_{t-3} + w1 x_{t-2} + w2 x_{t-1} + w3 x_t + x_t) / sqrt(5), per channel, fp32.
// x: [T, C] bf16 (x_bf16 != 0) or fp32, row stride C. weight: fp32 [C, 4] (tap 3 = current). state: fp32 [3, C]
// (x_{t-3}, x_{t-2}, x_{t-1} before the chunk), updated IN PLACE to the chunk's last three inputs (a T < 3 chunk
// shifts). residual: fp32 [T, C] or 0. out: fp32 [T, C]; may alias residual (in place h += conv(o)), not x.
// Chunked prefill == decode, bit for bit. One thread per channel walks the chunk.
void r4dx_inkling2_sconv_static_f32(int64_t x, int x_bf16, int64_t weight, int64_t state, int64_t residual,
                                    int64_t out, int T, int C, int64_t stream);

// ---- dynamic short convolution (inkling2_ref::SconvDynamic) -------------------------------------------------------
// tap[t][c][lag] = static_w[lag][c] + dyn[t][head(c) * 4 + lag] (lag 0 = current, head(c) = c / (C / heads));
// out_t = (x_t tap0 + x_{t-1} tap1 + x_{t-2} tap2 + x_{t-3} tap3 + x_t) / 3. x: [T, C] bf16 or fp32. dyn:
// [T, heads * 4] bf16 (dyn_bf16 != 0) or fp32 (= z @ weight_proj^T). static_w: fp32 [4, C]. state, out as above.
// C % heads == 0.
void r4dx_inkling2_sconv_dynamic_f32(int64_t x, int x_bf16, int64_t dyn, int dyn_bf16, int64_t static_w,
                                     int64_t state, int64_t out, int T, int C, int heads, int64_t stream);

// ---- per-head ops (inkling2_ref::HeadClip / HeadRms) ---------------------------------------------------------------
// Where the head vectors go. kind 0: dense, element out[t * out_row_stride + h * d + i] (out_row_stride = heads * d
// when contiguous), bf16 or fp32. kind 1: the paged bf16 KV cache of the reference attention (attn_ref.h's
// layout): element (block_table[p / block_size] * kv_block_stride + h * kv_head_stride + (p % block_size) * 2 * d +
// col_offset + i), p = pos0 + t (col_offset 0 = K, d = V). kind 1 writes bf16 only.
struct R4dxInkling2HeadOut {
  int kind;               // 0 dense, 1 paged KV
  int out_bf16;           // dense only: 1 bf16, 0 fp32
  int64_t out;            // dense: the output; paged: the cache base (uint16)
  int64_t out_row_stride; // dense: elements per token
  int64_t block_table;    // paged: int32
  int block_size;         // paged
  int col_offset;         // paged: 0 (K) or d (V)
  int64_t kv_block_stride, kv_head_stride;  // paged, elements
  int64_t pos_dev;        // optional device int32* holding pos0 (0 = use host pos0); for HIP graph capture
  int out_fp8;            // paged only: 1 write fp8 e4m3fn (uint8), 0 write bf16 (uint16)
};
// v = x * scale[h] (scale fp32 [heads, d] or 0 = none); out = v * min(1, threshold / (||v|| + 1e-6)), times
// 1 + log_alpha * ln(max((pos0 + t + 1) / log_floor, 1)) when log_alpha != 0. x: [T, heads * d] bf16 or fp32 with row
// stride x_row_stride. d % 4 == 0, d <= 512.
void r4dx_inkling2_head_clip(int64_t x, int x_bf16, int64_t x_row_stride, int64_t scale, float threshold,
                             int64_t pos0, float log_alpha, float log_floor, const R4dxInkling2HeadOut* out, int T,
                             int heads, int d, int64_t stream);
// out = x * (1 / sqrt(mean over the head of x^2 + eps)) (the value norm), same addressing.
void r4dx_inkling2_head_rms(int64_t x, int x_bf16, int64_t x_row_stride, float eps, int64_t pos0,
                            const R4dxInkling2HeadOut* out, int T, int heads, int d, int64_t stream);

// ---- relative-bias bank mix (inkling2_ref::RelLogits) --------------------------------------------------------------
// rel[row][e] = sum_j r[row][j] * proj[j][e] for rows = T * heads. r fp32 [rows, d_rel], proj fp32 [d_rel, extent],
// rel fp32 [rows, extent]. d_rel <= 64.
void r4dx_inkling2_rel_logits_f32(int64_t r, int64_t proj, int64_t rel, int rows, int d_rel, int extent,
                                  int64_t stream);

// ---- sigmoid output gate -------------------------------------------------------------------------------------------
// out[i] = bf16(float(o[i]) * sigmoid(float(g[i]))), n elements; o, g, out bf16 (out may alias o).
void r4dx_inkling2_sigmoid_gate_mul_bf16(int64_t o, int64_t g, int64_t out, int64_t n, int64_t stream);

// ---- message gate (inkling2_ref::MsgGatePrep / MsgGateApply) -------------------------------------------------------
// prep: out[t] = bf16([rms(x[t]) | rms(m[t])]), x, m fp32 [T, H]; out bf16 [T, 2H] (the input of the down GEMM).
void r4dx_inkling2_msg_gate_prep_bf16(int64_t x, int64_t m, int64_t out, int T, int H, float eps, int64_t stream);
// apply: out = (1 - tanh(g @ forget^T)) * x + tanh(g @ gain^T) * m. g: [T, R] bf16 (g_bf16) or fp32; forget, gain
// fp32 [H, R]; x, m, out fp32 [T, H] (out may alias x or m). R <= 256.
void r4dx_inkling2_msg_gate_apply_f32(int64_t x, int64_t m, int64_t g, int g_bf16, int64_t forget, int64_t gain,
                                      int64_t out, int T, int H, int R, int64_t stream);

// ---- router (inkling2_ref::Router) ---------------------------------------------------------------------------------
// logits[e] = x . gate_w[e] (fp32 over bf16 operands); s = sigmoid; top_k of s + bias descending, ties -> lower index;
// w[slot] = s / (sum + 1e-20) * route_scale. x bf16 [T, H] (row stride x_row_stride), gate_w bf16 [E, H], bias fp32
// [E] (or 0), ids int32 [T, top_k], w fp32 [T, top_k], logits_out fp32 [T, E] or 0. 1 <= E <= 256,
// 1 <= top_k <= min(16, E), H <= 8192.
void r4dx_inkling2_router_f32(int64_t x, int64_t gate_w, int64_t bias, int64_t ids, int64_t w, int T, int H, int E,
                              int top_k, float route_scale, int64_t x_row_stride, int64_t logits_out, int64_t stream);

// ---- softcapped SwiGLU (inkling2_ref::SwigluSoftcap) ---------------------------------------------------------------
// out[r, i] = bf16((4 tanh(g/4) * sigmoid(g)) * 25 tanh(u/25)), g = gate_up[r, i], u = gate_up[r, intermediate + i]
// (row stride in_row_stride >= 2 * intermediate); out [rows, intermediate] contiguous. r4dx_silu_mul_bf16's layout.
void r4dx_inkling2_swiglu_softcap_bf16(int64_t gate_up, int64_t out, int64_t rows, int64_t intermediate,
                                       int64_t in_row_stride, int64_t stream);
void r4dx_inkling2_swiglu_softcap_fp8(int64_t gate_up, int64_t out_fp8, int64_t out_scale, int64_t rows,
                                      int64_t intermediate, int64_t in_row_stride, int64_t stream);

// ---- final logit softcap -------------------------------------------------------------------------------------------
// out[r, i] = tanh(x[r, i] / cap) * cap for i < n; x bf16 (x_bf16) or fp32 with row stride x_row_stride, out fp32 with
// row stride out_row_stride (may alias an fp32 x).
void r4dx_inkling2_logit_softcap_f32(int64_t x, int x_bf16, int64_t x_row_stride, int64_t out, int64_t out_row_stride,
                                     int rows, int n, float cap, int64_t stream);

// ---- small dense GEMM (no tiling: one wave per output element) ------------------------------------------------------
// out[m][n] = sum_k x[m][k] * w[n][k] (fp32, k in lane-strided order then a wave reduction), x bf16 [M, K] (row stride
// x_row_stride), w bf16 [N, K] contiguous, out fp32 (out_bf16 == 0) or bf16 (RNE) with row stride out_row_stride. Any
// N, K >= 1 (the shapes the tiled GEMMs do not take: the sink [heads, H], the dynamic-conv weight_proj [kv*4, H], the
// message-gate down [rank, 2H], and tiny-fixture linears with K % 64 != 0). M <= 65535.
void r4dx_inkling2_dense_bf16(int64_t x, int64_t x_row_stride, int64_t w, int64_t out, int out_bf16,
                              int64_t out_row_stride, int M, int N, int K, int64_t stream);

// ---- reference attention with relative bias and sinks (inkling2_ref::Attention) -----------------------------------
// The stage-0 oracle, derived from r4dx_gemma_attn_ref_bf16kv (attn_ref.h; that entry point is unchanged): one
// workgroup per (query row, q head), fp32 two-pass softmax, bf16 paged KV in attn_ref.h's layout (num_blocks,
// kv_heads, block_size, 2 * head_dim; K then V; key p in block block_table[p / block_size], slot p % block_size, so a
// ring is just its block table). Query row t is at qpos = ctx - q_len + t and sees keys klow..qpos,
// klow = window > 0 ? max(0, qpos - window + 1) : 0. Score s_j = (q . k_j) * scale + bias, bias =
// rel[t][h][qpos - j] when rel != 0 and qpos - j < rel_extent, else 0. With sink != 0, one more softmax column
// sink[t][h] whose value row is zero. out = softmax . V, one bf16 rounding.
struct R4dxInkling2AttnRefArgs {
  int64_t q;            // [q_len, q_heads, head_dim] bf16
  int64_t kv;           // paged bf16 cache
  int64_t block_table;  // int32
  int64_t out;          // [q_len, q_heads, head_dim] bf16
  int64_t rel;          // fp32 [q_len, q_heads, rel_extent] or 0
  int64_t sink;         // fp32 [q_len, q_heads] or 0
  int q_len, q_heads, kv_heads, head_dim, block_size;
  int ctx;
  int window;           // 0 = full causal
  int rel_extent;       // > 0 when rel != 0
  float scale;          // head_dim^-0.5
  int64_t kv_block_stride;
  int64_t kv_head_stride;
};
// 0 on success; negative for a shape it does not serve (head_dim not in [8, 512] or not a multiple of 8,
// q_heads % kv_heads, non-positive sizes, window < 0, ctx < q_len, rel without rel_extent > 0, null pointers).
int r4dx_inkling2_attn_ref_bf16kv(const R4dxInkling2AttnRefArgs* a, int64_t stream);

// ---- fused h128 attention with on-the-fly relative bias, sink, window, paged bf16 KV (S3) --------------------------
// Computes the same fp32 attention as r4dx_inkling2_attn_ref_bf16kv, without materializing rel[T, H, extent]:
// bias(t, h, dist) = sum_{j=0..d_rel-1} r[t, h, j] * rel_proj[j, dist] for 0 <= dist < rel_extent.
// Decode (q_len == 1) uses split-K over context (needs workspace of q_heads * max_splits * (head_dim + 2) floats
// when ctx > 128); prefill (q_len > 1) tiles K/V in LDS with online softmax across 4 query rows x GQA heads.
// Supports head_dim == 128, q_heads % kv_heads == 0, 1 <= q_heads/kv_heads <= 8, d_rel <= 32. Returns < 0 otherwise.
struct R4dxInkling2AttnFusedArgs {
  int64_t q;            // [q_len, q_heads, 128] bf16
  int64_t kv;           // paged bf16 cache
  int64_t block_table;  // int32
  int64_t out;          // [q_len, q_heads, 128] bf16
  int64_t r;            // fp32 [q_len, q_heads, d_rel] or 0
  int64_t rel_proj;     // fp32 [d_rel, rel_extent] or 0
  int64_t sink;         // fp32 [q_len, q_heads] or 0
  int64_t workspace;    // fp32 [q_heads * max_splits * (head_dim + 2)] (for q_len == 1 split-K)
  int q_len, q_heads, kv_heads, head_dim, block_size;
  int ctx;
  int window;           // 0 = full causal
  int d_rel;            // <= 32 (16 for Inkling2)
  int rel_extent;       // > 0 when r != 0
  int max_splits;       // >= 1 (e.g. 32)
  float scale;          // head_dim^-0.5
  int64_t kv_block_stride;
  int64_t kv_head_stride;
  int64_t pos_dev;      // optional device int32* holding pos0 (0 = use host ctx - q_len)
  int kv_fp8;           // 1 = kv cache stores fp8 e4m3fn (uint8), 0 = bf16 (uint16)
  int64_t gate;         // optional [q_len, q_heads, 128] bf16 output gate (0 = none; fuses out *= sigmoid(gate))
  int64_t q_row_stride;     // optional q row stride in bf16 elements (0 = q_heads * 128)
  int64_t gate_row_stride;  // optional gate row stride in bf16 elements (0 = q_heads * 128)
  int fp8_wmma;             // 1 = opt-in lossy native fp8 WMMA prefill (q_len >= 16, d_rel <= 16); 0 = bf16 WMMA
  int64_t kv_fp8_scratch;   // optional dense [n_kv, kv_heads, 2, 128] uint8 pre-quantized K/V (0 = use paged kv)
  int64_t kv_fp8_scale;     // optional dense [n_kv, kv_heads, 2] fp32 per-(k, kv_head) K/V scales
  int kv_fp8_k0;            // starting global key position corresponding to index 0 of kv_fp8_scratch
  int kv_identity_table;    // 1 = block_table[b] == b (skip block_table loads); 0 = read block_table
};
int r4dx_inkling2_attn_fused_bf16kv(const R4dxInkling2AttnFusedArgs* a, int64_t stream);

// ---- Inkling2 DSpark / MTP drafter kernels (mtp.safetensors) -------------------------------------------------------
// Mix 4 target tap buffers (each [T, H] bf16 contiguous) with softmax weights (a0..a3) and apply plain RMSNorm with weight [H] bf16.
void r4dx_inkling2_dspark_mix_rmsnorm_bf16(int64_t tap0, int64_t tap1, int64_t tap2, int64_t tap3,
                                           float a0, float a1, float a2, float a3, int64_t weight,
                                           int64_t out, int T, int H, float eps, int64_t stream);

// In-place per-head optional plain RMSNorm (weight != 0, rounded to bf16) + Neox RoPE (theta, positions pos0..pos0+T-1)
// on x [T, heads, head_dim] bf16 with row stride x_row_stride.
void r4dx_inkling2_dspark_head_norm_rope_bf16(int64_t x, int64_t x_row_stride, int64_t weight, int T, int heads,
                                              int head_dim, int64_t pos0, float rope_theta, float eps, int64_t stream);

// Recurrent Markov gate (rank R <= 512): raw [3 * R] bf16 + optional bias [3 * R] bf16 -> state_out [R] bf16, latent_out [R] bf16.
void r4dx_inkling2_dspark_markov_gate_bf16(int64_t raw, int64_t bias, int64_t state_in, int64_t state_out,
                                           int64_t latent_out, int R, int64_t stream);

// out[i] = softcap * tanh((base[i] + delta[i] + bias[i]) / softcap) -> fp32 [N] (base, delta, bias bf16; delta/bias may be 0).
void r4dx_inkling2_dspark_add_softcap_f32(int64_t base, int64_t delta, int64_t bias, int64_t out, int64_t n,
                                          float softcap, int64_t stream);

// Fused DSpark greedy argmax over base[i] + delta[i] + bias[i] (all bf16, i < n), skipping monotonic tanh softcap and
// avoiding materializing fp32 logits. ws_bytes = 256 * (sizeof(float) + sizeof(int32_t)) = 2048 bytes (per-device scratch).
// Writes winning index to out_idx (int32*) and, if out_val != 0, winning raw fp32 value to out_val (float*).
void r4dx_inkling2_dspark_add_argmax_bf16(int64_t base, int64_t delta, int64_t bias, int64_t ws, int64_t out_idx,
                                          int64_t out_val, int64_t n, int64_t stream);

// Single-launch Markov RNN input prep: fills rnn_in [2*R + 2*H] bf16:
//   [0..R)       zeroed if zero_state != 0 (otherwise untouched)
//   [R..2R)      copied from prev_emb (if prev_emb != 0)
//   [2R..2R+H)   copied from head_h (if head_h != 0)
//   [2R+H..2R+2H) copied from f_rnn (if f_rnn != 0)
void r4dx_inkling2_dspark_markov_prep_bf16(int64_t rnn_in, int64_t prev_emb, int64_t head_h, int64_t f_rnn,
                                           int zero_state, int R, int H, int64_t stream);

// Device-indexed variant for zero-sync Markov loop: reads token id from device int32* prev_tok_dev,
// clamps to [0, vocab_size), and gathers markov_w1[tok * R .. (tok+1)*R] into rnn_in[R..2R).
void r4dx_inkling2_dspark_markov_prep_dev_bf16(int64_t rnn_in, int64_t markov_w1_dev, int64_t prev_tok_dev,
                                               int64_t vocab_size, int64_t head_h, int64_t f_rnn, int zero_state, int R,
                                               int H, int64_t stream);

// Transpose [rows, cols] bf16 -> [cols, rows] bf16.
void r4dx_inkling2_dspark_transpose_bf16(int64_t in, int64_t out, int64_t rows, int64_t cols, int64_t stream);

// Bidirectional block attention for DSpark draft (head_dim == 128, 1 <= T <= 16, GQA <= 8):
// Context KV store is [slots, kv_heads, 128] bf16 (indexed at p % slots for p in [k_begin .. n_injected - 1],
// where k_begin = window > 0 ? max(0, n_injected - window) : 0), plus all T block keys/values [T, kv_heads, 128] bf16.
void r4dx_inkling2_dspark_attn_bf16(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store, int64_t v_store,
                                    int64_t out, int T, int q_heads, int kv_heads, int head_dim, int n_injected,
                                    int window, int slots, float scale, int64_t stream);

// Graph-capturable variants reading pos0 / n_injected from device int64_t* `pos_dev`.
void r4dx_inkling2_dspark_head_norm_rope_posdev_bf16(int64_t x, int64_t x_row_stride, int64_t weight, int T, int heads,
                                                     int head_dim, int64_t pos_dev, float rope_theta, float eps,
                                                     int64_t stream);
void r4dx_inkling2_dspark_attn_posdev_bf16(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store, int64_t v_store,
                                           int64_t out, int T, int q_heads, int kv_heads, int head_dim, int64_t pos_dev,
                                           int window, int slots, float scale, int64_t stream);

// FP8 E4M3FN context KV store variants for DSpark (half VRAM for layer-1 full KV).
void r4dx_inkling2_dspark_kv_write_fp8(int64_t k_in, int64_t v_in, int64_t k_store_fp8, int64_t v_store_fp8, int n,
                                       int kv_heads, int head_dim, int64_t pos0, int slots, int64_t stream);
void r4dx_inkling2_dspark_attn_fp8kv(int64_t q, int64_t k_block, int64_t v_block, int64_t k_store_fp8,
                                     int64_t v_store_fp8, int64_t out, int T, int q_heads, int kv_heads, int head_dim,
                                     int n_injected, int64_t pos_dev, int window, int slots, float scale,
                                     int64_t stream);

// Write n rows of [n, kv_heads, head_dim] bf16 K/V into ring store [slots, kv_heads, head_dim] at positions pos0..pos0+n-1.
void r4dx_inkling2_dspark_kv_write_bf16(int64_t k_in, int64_t v_in, int64_t k_store, int64_t v_store, int n,
                                        int kv_heads, int head_dim, int64_t pos0, int slots, int64_t stream);

// Exact short-conv rollback helpers for speculative verification (VerifyWindow):
// sconv_*_hist_f32 fuses capturing x [T, C] into hist [T, C] fp32 inside the short-conv kernel (hist == 0 disables).
// capture_x copies x [T, C] (bf16 or fp32) into hist [T, C] fp32; rollback sets state_out [3, C] to the last 3 rows
// of [state_bak[0..2], hist[0..n_keep-1]] for 0 <= n_keep <= T.
void r4dx_inkling2_sconv_static_hist_f32(int64_t x, int x_bf16, int64_t weight, int64_t state, int64_t residual,
                                         int64_t out, int64_t hist, int T, int C, int64_t stream);
void r4dx_inkling2_sconv_dynamic_hist_f32(int64_t x, int x_bf16, int64_t dyn, int dyn_bf16, int64_t static_w,
                                          int64_t state, int64_t out, int64_t hist, int T, int C, int heads,
                                          int64_t stream);
void r4dx_inkling2_sconv_capture_x_f32(int64_t x, int x_bf16, int64_t hist, int T, int C, int64_t stream);
void r4dx_inkling2_sconv_rollback_f32(int64_t state_bak, int64_t hist, int64_t state_out, int n_keep, int C,
                                      int64_t stream);
// Batched rollback of all n_convs short-conv states in one launch using device tables conv_off/conv_hist_off (int64_t[n_convs])
// and conv_ch (int32_t[n_convs]); max_C >= max(conv_ch).
void r4dx_inkling2_sconv_rollback_batch_f32(int64_t state_bak, int64_t hist, int64_t state_out, int64_t conv_off,
                                            int64_t conv_hist_off, int64_t conv_ch, int n_convs, int max_C, int n_keep,
                                            int64_t stream);

// Split concatenated [T, total_n] bf16 Q/gate/rel/(optional K/V) rows into contiguous [T, slice_n] outputs.
void r4dx_inkling2_qgrkv_split_bf16(int64_t src, int64_t total_n, int64_t q_out, int64_t q_off, int64_t q_n,
                                    int64_t g_out, int64_t g_off, int64_t g_n, int64_t r_out, int64_t r_off,
                                    int64_t r_n, int64_t k_out, int64_t k_off, int64_t k_n, int64_t v_out,
                                    int64_t v_off, int64_t v_n, int T, int64_t stream);

// Add bias [N] bf16 to x [N] bf16 -> out [N] bf16 (or fp32->bf16): out[i] = bf16(f32(x[i]) + f32(b[i])).
void r4dx_inkling2_add_bf16(int64_t a, int64_t b, int64_t out, int64_t n, int64_t stream);
// out[i] = a[i] + f32(b[i]) (a fp32, b bf16, out fp32), n elements.
void r4dx_inkling2_add_f32_bf16(int64_t a, int64_t b, int64_t out, int64_t n, int64_t stream);

// ---- Inkling-2-Mini Vision Transformer (ViT, hidden=1024, heads=16, hd=64) kernels ---------------------------------
// Prepend class_embedding + cls_position_embedding at row 0 and add 2D bilinear-interpolated position_embedding
// [grid_src, grid_src, D] to patch_out [gh*gw, D] -> out [1 + gh*gw, D] bf16.
void r4dx_inkling2_vit_pos_cls_bf16(int64_t patch_out, int64_t cls_emb, int64_t cls_pos, int64_t pos_emb, int64_t out,
                                    int gh, int gw, int grid_src, int D, int64_t stream);
// Standard LayerNorm over [rows, D] bf16: out = (x - mean) / sqrt(var + eps) * weight + bias.
void r4dx_inkling2_vit_layernorm_bf16(int64_t x, int64_t weight, int64_t bias, int64_t out, int rows, int D, float eps,
                                      int64_t stream);
// Add optional bias [D] bf16 to x [rows, D] bf16 and optionally apply exact GELU (do_gelu != 0).
void r4dx_inkling2_vit_bias_gelu_bf16(int64_t x, int64_t bias, int64_t out, int rows, int D, int do_gelu,
                                      int64_t stream);
// Fused bias + LayerScale gamma + residual add: resid[r, c] += (x[r, c] + bias[c]) * gamma[c].
void r4dx_inkling2_vit_layerscale_add_bf16(int64_t resid, int64_t x, int64_t bias, int64_t gamma, int rows, int D,
                                           int64_t stream);
// Full bidirectional multi-head self-attention for ViT (heads=16, head_dim=64, N tokens):
// q, k, v [N, heads*64] bf16 -> out [N, heads*64] bf16.
void r4dx_inkling2_vit_attn_bf16(int64_t q, int64_t k, int64_t v, int64_t out, int N, int heads, int head_dim,
                                 float scale, int64_t stream);
// Drop CLS row 0 and 2x2 spatial merge [1 + gh*gw, D] -> [(gh/2)*(gw/2), 4*D] bf16 (dy in {0,1}, dx in {0,1}).
void r4dx_inkling2_vit_merge2x2_bf16(int64_t in_with_cls, int64_t out, int gh, int gw, int D, int64_t stream);

// ---- Inkling2 P1-P5 speedup kernels ---------------------------------------------------------------------------------
// Fused multi-row bf16 softcap argmax: finds local (idx, val) per row on bf16 logits (monotone softcap > 0),
// writing int32 out_pairs_or_idx[2*r + 0..1] when write_pair != 0 else out_pairs_or_idx[r]. ws >= rows * 1024 bytes.
void r4dx_inkling2_softcap_argmax_rows_bf16(int64_t logits_bf16, int64_t row_stride, int rows, int n,
                                            float softcap, int64_t ws, int64_t out_pairs_or_idx,
                                            int write_pair, int64_t stream);

// Single-launch in-loop DSpark Markov step: markov_w1[prev_tok] + [state_in, emb] @ W_rnn_2r^T + head_proj + frnn_proj
// -> optional rnn_bias -> Markov gate -> state_out[R], latent_out[R] bf16.
void r4dx_inkling2_dspark_markov_step_bf16(int64_t markov_w1_dev, int64_t prev_tok_dev, int64_t vocab_size,
                                           int64_t state_in, int64_t head_proj_f32, int64_t frnn_proj_f32,
                                           int64_t w_rnn2r, int64_t rnn_bias, int64_t state_out,
                                           int64_t latent_out, int R, int64_t stream);

// Fused 4-output DSpark InjectTaps mix + RMSNorm (runs 4 weighted sums + RMSNorms in 1 launch).
void r4dx_inkling2_dspark_mix4_rmsnorm_bf16(int64_t tap0, int64_t tap1, int64_t tap2, int64_t tap3,
                                            const float* coeffs_16, const int64_t* weights_4,
                                            const int64_t* outs_4, int T, int H, float eps, int64_t stream);

// Fused multi-layer DSpark context KV split + K norm/RoPE + ring-buffer write (bf16 or fp8) in 1 launch.
struct R4dxInkling2DsparkCtxKvArgs {
  int n_layers;         // 1..4
  int T, kv_heads, head_dim;
  int slots[4];
  int kv_fp8[4];
  int64_t pos0;
  float rope_theta, eps;
  int64_t kv_in[4];     // [T, 2 * kv_heads * head_dim] bf16 per layer
  int64_t k_norm[4];    // optional [head_dim] bf16 per layer (0 = none)
  int64_t v_norm[4];    // optional [head_dim] bf16 per layer (0 = none)
  int64_t k_store[4];   // [slots[l], kv_heads, head_dim] bf16 or uint8
  int64_t v_store[4];   // [slots[l], kv_heads, head_dim] bf16 or uint8
};
void r4dx_inkling2_dspark_ctx_kv_write(const R4dxInkling2DsparkCtxKvArgs* a, int64_t stream);

// Strided sigmoid-gate multiply for zero-copy prefill qgrkv projection: out[t, c] = o[t, c] * sigmoid(g[t * g_stride + c]).
void r4dx_inkling2_sigmoid_gate_mul_strided_bf16(int64_t o, int64_t g, int64_t g_row_stride, int64_t out,
                                                 int T, int row_n, int64_t stream);

// Strided short-conv variants reading x directly from concatenated qgrkv projection rows (hist remains contiguous [T, C]).
void r4dx_inkling2_sconv_static_pair_strided_hist_f32(int64_t x_k, int64_t xk_row_stride, int64_t x_v,
                                                      int64_t xv_row_stride, int x_bf16, int64_t w_k, int64_t w_v,
                                                      int64_t state_k, int64_t state_v, int64_t out_k, int64_t out_v,
                                                      int64_t hist_k, int64_t hist_v, int T, int C, int64_t stream);
void r4dx_inkling2_sconv_dynamic_strided_hist_f32(int64_t x, int64_t x_row_stride, int x_bf16, int64_t dyn,
                                                  int dyn_bf16, int64_t static_w, int64_t state, int64_t out,
                                                  int64_t hist, int T, int C, int heads, int64_t stream);

// Message-gate apply with bf16 forget/gain weights [H, R] (halves VRAM storage and read bandwidth).
void r4dx_inkling2_msg_gate_apply_bf16w_f32(int64_t x, int64_t m, int64_t g, int g_bf16, int64_t forget_bf16,
                                            int64_t gain_bf16, int64_t out, int T, int H, int R, int64_t stream);
void r4dx_inkling2_msg_gate_apply3_bf16w_f32(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t g_all,
                                             int64_t forget0, int64_t forget1, int64_t forget2, int64_t gain0,
                                             int64_t gain1, int64_t gain2, int64_t out_all, int T, int H, int R,
                                             int64_t stream);

// Single-launch fused router (dots + sigmoid + bias + top-k + normalize) for T <= 8.
void r4dx_inkling2_router_fused_f32(int64_t x, int64_t gate_w, int64_t bias, int64_t ids, int64_t w, int T, int H,
                                    int E, int top_k, float route_scale, int64_t x_row_stride, int64_t logits_out,
                                    int64_t stream);

// Batched full-layer small dense GEMMs: out_sink = xq @ w_sink^T, out_dk = xk @ w_k^T, out_dv = xv @ w_v^T.
void r4dx_inkling2_dense_sink_kvconv_bf16(int64_t xq, int64_t xk, int64_t xv, int64_t w_sink, int64_t w_k,
                                          int64_t w_v, int64_t out_sink, int64_t out_dk, int64_t out_dv, int M,
                                          int N_sink, int N_kv, int K, int64_t stream);

// GPU MXFP8 quantizer + fragment packer: src_bf16 [N, K] (N % 16 == 0, K % 32 == 0) -> wq [N*K], ws [N*K/32].
void r4dx_inkling2_quantize_pack_mxfp8_bf16(int64_t src_bf16, int64_t wq_u8, int64_t ws_u8, int N, int K,
                                            int64_t stream);

// Pre-quantize paged BF16 KV slice [k_begin, k_end) into dense scaled FP8 scratch buffers for prefill attention.
void r4dx_inkling2_kv_paged_to_fp8_scaled(int64_t kv_bf16, int64_t block_table, int block_size,
                                          int64_t kv_block_stride, int64_t kv_head_stride, int k_begin, int k_end,
                                          int kv_heads, int64_t kv_fp8_out, int64_t kv_scale_out, int64_t stream);

// Stage paged unscaled FP8 KV slice [k_begin, k_end) into dense contiguous [n_kv, kv_heads, 256] FP8 scratch.
void r4dx_inkling2_kv_fp8_paged_to_flat(int64_t kv_fp8, int64_t block_table, int block_size,
                                        int64_t kv_block_stride, int64_t kv_head_stride, int k_begin, int k_end,
                                        int kv_heads, int kv_identity_table, int64_t kv_fp8_out, int64_t stream);

// AttnRes prenorm + RMSNorm -> optional bf16 + optional dynamic FP8 (scale ceiling 1/256).
void r4dx_inkling2_attnres_prenorm_fp8_f32(const int64_t* states, const int64_t* inv_rms, int n_states,
                                           int64_t queries, int nq, int64_t out, int64_t norm_weight, int64_t out_bf16,
                                           int64_t out_fp8, int64_t out_scale, int T, int H, float eps, int64_t stream);

// 3-gate and 1-gate FP32-in RMSNorm -> optional bf16 + dynamic FP8 (scale ceiling 1/256).
void r4dx_inkling2_rmsnorm3_f32in_bf16_fp8(int64_t x_all, int64_t w0, int64_t w1, int64_t w2, int64_t out_bf16_0,
                                           int64_t out_bf16_1, int64_t out_bf16_2, int64_t out_fp8_0, int64_t out_fp8_1,
                                           int64_t out_fp8_2, int64_t out_sc_0, int64_t out_sc_1, int64_t out_sc_2,
                                           int T, int H, float eps, int64_t stream);
void r4dx_inkling2_rmsnorm_f32in_bf16_fp8(int64_t x, int64_t w, int64_t out_bf16, int64_t out_fp8, int64_t out_sc,
                                          int T, int H, float eps, int64_t stream);

// Fast BF16-x-BF16 WMMA MsgGate apply (single BF16 g pass -> BF16 output) & BF16-in RMSNorm -> bf16 + FP8.
void r4dx_inkling2_msg_gate_apply3_bf16w_bf16_fast(int64_t x, int64_t x_gate_stride, int64_t m_all, int64_t g_all,
                                                  int64_t forget0, int64_t forget1, int64_t forget2, int64_t gain0,
                                                  int64_t gain1, int64_t gain2, int64_t out_all_bf16, int T, int H,
                                                  int R, int64_t stream);
void r4dx_inkling2_msg_gate_apply_bf16w_bf16_fast(int64_t x, int64_t m, int64_t g, int64_t forget, int64_t gain,
                                                 int64_t out_bf16, int T, int H, int R, int64_t stream);
void r4dx_inkling2_rmsnorm3_bf16in_bf16_fp8(int64_t x_all_bf16, int64_t w0, int64_t w1, int64_t w2,
                                            int64_t out_bf16_0, int64_t out_bf16_1, int64_t out_bf16_2,
                                            int64_t out_fp8_0, int64_t out_fp8_1, int64_t out_fp8_2, int64_t out_sc_0,
                                            int64_t out_sc_1, int64_t out_sc_2, int T, int H, float eps,
                                            int64_t stream);
void r4dx_inkling2_rmsnorm_bf16in_bf16_fp8(int64_t x_bf16, int64_t w, int64_t out_bf16, int64_t out_fp8,
                                           int64_t out_sc, int T, int H, float eps, int64_t stream);

// Strided sigmoid-gate multiply -> dynamic FP8 (scale ceiling 1/256).
void r4dx_inkling2_sigmoid_gate_mul_strided_fp8(int64_t o, int64_t g, int64_t g_row_stride, int64_t out_fp8,
                                                int64_t out_scale, int T, int row_n, int64_t stream);

// ---- multi-slot continuous batching kernels (up to 16 sequences in one launch) --------------------------------------
struct R4dxInkling2BatchDesc {
  int n_seqs;
  int total_rows;
  int row_off[16];
  int len[16];
  int pos0[16];
  int slot[16];
};

struct R4dxInkling2Ptrs16 {
  int64_t p[16];
};

struct R4dxInkling2DsparkAttnBatchArgs {
  int n_seqs;
  int B;
  int q_heads;
  int kv_heads;
  int head_dim;
  int window;
  int slots;
  int kv_fp8;
  float scale;
  int64_t q;
  int64_t k_block;
  int64_t v_block;
  int64_t out;
  int64_t k_store[16];
  int64_t v_store[16];
  int n_injected[16];
};

struct R4dxInkling2DsparkCtxKvBatchArgs {
  int n_layers;
  int kv_heads;
  int head_dim;
  float rope_theta;
  float eps;
  int slots[4];
  int kv_fp8[4];
  int64_t kv_in[4];
  int64_t k_norm[4];
  int64_t v_norm[4];
  R4dxInkling2BatchDesc desc;
  R4dxInkling2Ptrs16 k_stores[4];
  R4dxInkling2Ptrs16 v_stores[4];
};

void r4dx_inkling2_head_clip_qr_batch(int64_t q_in, int64_t q_in_stride, int64_t q_scale, float q_thresh, int64_t q_out,
                                      int q_d, int64_t r_in, int64_t r_in_stride, int64_t r_scale, float r_thresh,
                                      int64_t r_out, int r_d, const R4dxInkling2BatchDesc* desc, float log_alpha,
                                      float log_floor, int heads, int64_t stream);

void r4dx_inkling2_sconv_kv_paged_bf16_batch(int64_t x_k, int64_t x_v, int64_t w_k, int64_t w_v,
                                             const R4dxInkling2Ptrs16* state_k, const R4dxInkling2Ptrs16* state_v,
                                             const R4dxInkling2Ptrs16* hist_k, const R4dxInkling2Ptrs16* hist_v,
                                             float qk_clip, float eps, const R4dxInkling2Ptrs16* kv_out,
                                             int64_t block_table, int block_size, int64_t kv_block_stride,
                                             int64_t kv_head_stride, const R4dxInkling2BatchDesc* desc, int kv_heads,
                                             int64_t stream);

void r4dx_inkling2_sconv_dyn_kv_paged_batch(int64_t x_k, int64_t x_v, int64_t dyn_k, int64_t dyn_v, int64_t sw_k,
                                            int64_t sw_v, const R4dxInkling2Ptrs16* state_k,
                                            const R4dxInkling2Ptrs16* state_v, const R4dxInkling2Ptrs16* hist_k,
                                            const R4dxInkling2Ptrs16* hist_v, float qk_clip, float eps,
                                            const R4dxInkling2Ptrs16* kv_out, int out_fp8, int64_t block_table,
                                            int block_size, int64_t kv_block_stride, int64_t kv_head_stride,
                                            const R4dxInkling2BatchDesc* desc, int kv_heads, int64_t stream);

int r4dx_inkling2_attn_fused_batch_bf16kv(const R4dxInkling2AttnFusedArgs* a, const R4dxInkling2BatchDesc* desc,
                                          const R4dxInkling2Ptrs16* kv_ptrs, int64_t stream);

void r4dx_inkling2_sconv_static_hist_norm_batch_f32(int64_t x, int x_bf16, int64_t weight,
                                                    const R4dxInkling2Ptrs16* state_ptrs, int64_t residual, int64_t out,
                                                    const R4dxInkling2Ptrs16* hist_ptrs, int64_t inv_out,
                                                    const R4dxInkling2BatchDesc* desc, int C, float eps, int64_t stream);

void r4dx_inkling2_dspark_init_resid_batch_bf16(int64_t anchors_bf16, int64_t mask_embed, int64_t resid_out, int n_seqs,
                                                int B, int H, int64_t stream);

void r4dx_inkling2_dspark_gather_spec_bf16(int64_t head_h, int64_t spec_out, int n_seqs, int B, int max_k, int H,
                                           int64_t stream);

void r4dx_inkling2_dspark_head_norm_rope_batch_bf16(int64_t x, int64_t x_row_stride, int64_t weight, int B, int heads,
                                                    int head_dim, const int64_t* pos0_16, int n_seqs, float rope_theta,
                                                    float eps, int64_t stream);

void r4dx_inkling2_dspark_attn_batch(const R4dxInkling2DsparkAttnBatchArgs* a, int64_t stream);

void r4dx_inkling2_dspark_markov_step_batch_bf16(int64_t markov_w1_dev, int64_t prev_tok_dev, int64_t vocab_size,
                                                 int64_t state_in, int64_t head_proj_f32, int64_t head_proj_stride,
                                                 const R4dxInkling2Ptrs16* frnn_ptrs, int64_t w_rnn2r, int64_t rnn_bias,
                                                 int64_t state_out, int64_t latent_out, int n_seqs, int R,
                                                 int64_t stream);

void r4dx_inkling2_dspark_add_argmax_rows_bf16(int64_t base, int64_t base_row_stride, int64_t delta,
                                               int64_t delta_row_stride, int64_t bias, int64_t ws,
                                               int64_t out_pairs_or_idx, int write_pair, int rows, int n,
                                               int64_t stream);

void r4dx_inkling2_dspark_mix4_rmsnorm_batch_bf16(int64_t tap0, int64_t tap1, int64_t tap2, int64_t tap3,
                                                  const float* coeffs_16, const int64_t* weights_4,
                                                  const int64_t* outs_4, const R4dxInkling2BatchDesc* desc,
                                                  int64_t stream, int H, float eps);

void r4dx_inkling2_dspark_ctx_kv_write_batch(const R4dxInkling2DsparkCtxKvBatchArgs* a, int64_t stream);

void r4dx_inkling2_dspark_scatter_rows_f32(int64_t src, const R4dxInkling2Ptrs16* dst_ptrs, int n_seqs, int cols,
                                           int64_t stream);

void r4dx_inkling2_dspark_scatter_rows_bf16(int64_t src, const R4dxInkling2Ptrs16* dst_ptrs, int n_seqs, int cols,
                                            int64_t stream);

}  // extern "C"
