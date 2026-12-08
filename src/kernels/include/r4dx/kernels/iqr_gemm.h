// IQR (StillDeadcode / Radiance IQR-V4) weights in r4dx (docs/qwen4moe-iqr.md). Same plain C ABI as the other r4dx_*
// kernels: device pointers and the stream as int64_t, shapes in ELEMENTS. Implemented in src/kernels/src/iqr_gemm.hip
// (own hipcc object, r4dx_kernels.hip's flags, -ffp-contract=off). CPU reference: tests/kernels/iqr_ref.hpp.
//
// ---- rot128: the activation side of a `fwht128` weight ----------------------------------------------------------
// An IQR weight row was stored as v = w . H / 128 (the 1/128 in its scale), so <w, x> = <v, x . H>: the GEMM reads the
// rotated activation y[m, 128 b + i] = sum_j H[i][j] x[m, 128 b + j], H the natural-order unnormalised Sylvester
// Hadamard (H[i][j] = (-1)^popcount(i & j)). Computed in f32 by the in-place butterfly over h = 1, 2, 4, ..., 64
// ((a, b) -> (a + b, a - b), the lower index first), then stored as bf16 (RNE) or f32. K % 128 == 0.
//
// ---- iqrmad: the computed-trellis expert weights ----------------------------------------------------------------
// A weight [N, K] (N % 128 == 0, K % 128 == 0, K <= 4096) is three buffers:
//   codes  u32 units [N / 128][K / 128], a unit u32[chunk 16][lane 32][col 4] (8 KiB): the word (c, l, q) holds the
//          4-bit codes of rows 8c .. 8c + 7 (row 8c in bits 28..31) of column 128 kb + 4 l + q of the unit's 128-row run;
//   rs     f32 [N]          the row scale;
//   cf     f32 [K / 128]    the factor of each 128-column block.
// W[n, k] (as stored, i.e. before the transform) = lut[state(n, k)] * rs[n] * cf[k / 128] with
//   state(n, k) = ((word(c - 1) << 32 | word(c)) >> 4 (7 - i)) & 0xFFFF, n = 128 run + 8 c + i, word(-1) = word(15),
//   lut[st]     = bytesum(((st * 0xB5297B) + 0x2545F491) & 0x3F3F3F3F) - 126   (an integer in -126 .. 126).
// The GEMMs take the ROTATED activation (rot128 above) and return C = A_rot @ W^T.
//
// Decode numerics (per pair p, output row n): for each 128-column block b, in lane order and then the fixed
// butterfly order, s_b = sum_k bytesum(k) * a[k] (f32 fma) and X_b = sum_k a[k]; then
//   acc = sum over b in order of cf[b] * (s_b - 126 X_b)   (f32, fmaf), C = bf16_rne(acc * rs[n]).
// Prefill numerics: the activation is bf16 in memory converted to f16 (RTZ, as w8a16), the weight values lut[] are
// exact in f16, a block's WMMA sum (f32) is folded acc = fmaf(sum_b, cf[b], acc) in block order, C = bf16_rne(acc * rs).
#pragma once

#include <cstdint>

extern "C" {

void r4dx_iqr_rot128_bf16(int64_t x_bf16, int64_t y_bf16, int64_t M, int64_t K, int64_t stream);
void r4dx_iqr_rot128_f32(int64_t x_bf16, int64_t y_f32, int64_t M, int64_t K, int64_t stream);
// Both at once: y_bf16 = r4dx_iqr_rot128_bf16's output, y_f32 = r4dx_iqr_rot128_f32's (one launch, same bits).
void r4dx_iqr_rot128_dual(int64_t x_bf16, int64_t y_bf16, int64_t y_f32, int64_t M, int64_t K, int64_t stream);

// Fused silu(gate) * up + rot128 on gu[M, 2 * I] bf16 -> rot_out[M, I] bf16 (and optional unrotated act_out[M, I] bf16
// when act_out != 0, e.g. for bf16 outlier experts). Bit-identical to q4x_moe_silu_mul_bf16 + r4dx_iqr_rot128_bf16.
// Requires I % 128 == 0.
void r4dx_iqr_silu_mul_rot128_bf16(int64_t gu_bf16, int64_t act_out_bf16, int64_t rot_out_bf16, int64_t M, int64_t I,
                                   int64_t stream);
// The same with rot_out f32 (bit-identical to q4x_moe_silu_mul_bf16 + r4dx_iqr_rot128_f32).
void r4dx_iqr_silu_mul_rot128_f32(int64_t gu_bf16, int64_t act_out_bf16, int64_t rot_out_f32, int64_t M, int64_t I,
                                  int64_t stream);

// One dense iqrmad GEMV row block (tests, and an M = 1 dense call): C[1, N] bf16 = a_f32[1, K] @ W^T.
void r4dx_iqrmad_gemv(int64_t a_f32, int64_t codes, int64_t rs, int64_t cf, int64_t c_bf16, int K, int N,
                      int64_t stream);

// Device-indexed grouped MoE decode across n_pairs (grid.z = p): e = ids[p]; a pair with e outside [0, n_experts) or
// a null codes_ptrs[e] returns without writing C (so a second launch can serve those experts in another layout).
//   A_p = a_f32 + (p / a_row_group) * K, C_p = c_bf16 + p * N; codes / rs / cf = the uint64 pointer tables at e.
// Bit-identical to r4dx_iqrmad_gemv(A_p, codes_e, rs_e, cf_e, C_p) per pair.
void r4dx_iqrmad_moe_decode(int64_t a_f32, int64_t codes_ptrs, int64_t rs_ptrs, int64_t cf_ptrs, int64_t ids,
                            int64_t c_bf16, int n_pairs, int a_row_group, int n_experts, int K, int N,
                            int64_t stream);

// Device-indexed grouped MoE prefill over expert-sorted rows A[n_pairs, K] (bf16, ROTATED) -> C[n_pairs, N] bf16,
// driven by device expert_offsets[n_experts + 1] (r4dx_lfm2_moe_sort's); one block per (128-row run, 64 sorted rows),
// so each decoded unit serves up to 4 WMMA row tiles. An expert with a null codes_ptrs[e] is skipped (rows not written).
void r4dx_iqrmad_moe_prefill(int64_t a_bf16, int64_t codes_ptrs, int64_t rs_ptrs, int64_t cf_ptrs,
                             int64_t expert_offsets, int64_t c_bf16, int n_pairs, int n_experts, int K, int N,
                             int64_t stream);

// The same grouped prefill for bf16 experts (row-major [N, K] at w_ptrs[e], A bf16 NOT rotated): bf16 WMMA, f32
// accumulate, bf16 RNE out. Null w_ptrs[e] skipped. K, N multiples of 128. The IQR outlier experts' pass.
void r4dx_iqr_bf16_moe_prefill(int64_t a_bf16, int64_t w_ptrs, int64_t expert_offsets, int64_t c_bf16, int n_pairs,
                               int n_experts, int K, int N, int64_t stream);

// The same grouped prefill for w8a16 experts at group 128 (iq8r; wq / ws in the w8a16 order of docs/w8a16.md 3.2, the
// scale f16 x 2^-12): bf16 WMMA over the exact int8 codes with A as stored (A ROTATED), each 128-K group's sum times
// its scale, bf16 RNE out. Null wq_ptrs[e] skipped. K, N multiples of 128.
void r4dx_iqr_w8_moe_prefill(int64_t a_bf16, int64_t wq_ptrs, int64_t ws_ptrs, int64_t expert_offsets, int64_t c_bf16,
                             int n_pairs, int n_experts, int K, int N, int64_t stream);

// Dense form of the above: one w8a16 weight [N, K] (group 128) times A[M, K] bf16 -> C[M, N] bf16 in one launch (64 rows per
// block). K % 128 == 0, N % 16 == 0. Used for the rotated trunk linears at prefill M (linear.cpp, rot128 + w8a16).
void r4dx_iqr_w8_gemm(int64_t a_bf16, int64_t wq, int64_t ws, int64_t c_bf16, int M, int K, int N, int64_t stream);

}  // extern "C"
