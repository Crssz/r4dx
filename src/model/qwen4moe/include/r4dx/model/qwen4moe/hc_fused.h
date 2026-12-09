// Fused decode (M = 1) kernels of the gated residual's Prep (hc_conn.h): they replace
//     down GEMM -> silu_scaled          and      inject GEMM -> inject gate         by q4x_hc_prep_gemm1_bf16
//     up GEMM -> hc mix                                                              by q4x_hc_prep_up_mix_bf16
// Bit-identical to the chain they replace: each output tile is the same WMMA accumulation over the same K slice as
// r4d_gemm_bf16_nt_m64 (down: SK 4 over 2560, inject: SK 16 over 640, up: SK 4 over 80), the splits are summed in the same
// ascending order from 0.f, and every bf16 rounding point of the unfused kernels (GEMM output, silu input, sigmoid, product,
// mean) is kept. Only the launch structure differs: more blocks for the GEMMs (the down GEMM used 5, the inject GEMM 1) and no
// intermediate tensor round trips.
//
// Shapes: hc == 4, hidden == 2560, lowrank == 320 (the qwen4_moe config); anything else returns hipErrorInvalidValue and the
// caller keeps the unfused chain (q4x_hc_fused_supported).
#pragma once

#include <cstdint>

extern "C" {

// 1 when q4x_hc_prep_gemm1_bf16 / q4x_hc_prep_up_mix_bf16 accept these dimensions.
int q4x_hc_fused_supported(int hc, int hidden, int lowrank);

// n: bf16 [rows, hc * hidden] (the normed residual rows). w_down: bf16 [lowrank, hc * hidden]; mid: bf16 [rows, lowrank] =
// silu(Rb(down(n) * silu_scale)). w_inject (may be null, then inj is not written): bf16 [hc, hc * hidden]; inj: bf16 [rows, hc] =
// 2 * sigmoid(inject(n) / hc).
int q4x_hc_prep_gemm1_bf16(const void* n, const void* w_down, const void* w_inject, void* mid, void* inj, int hc, int hidden,
                           int lowrank, float silu_scale, void* stream);
int q4x_hc_prep_gemm1_rows_bf16(const void* n, const void* w_down, const void* w_inject, void* mid, void* inj, int hc,
                                int hidden, int lowrank, int rows, float silu_scale, void* stream);

// x: bf16 [rows, hidden] = (1/hc) sum_g Rb(Rb(sigmoid(up(mid)[r, g, d])) * n[r, g, d]); w_up: bf16 [hc * hidden, lowrank].
int q4x_hc_prep_up_mix_bf16(const void* mid, const void* w_up, const void* n, void* x, int hc, int hidden, int lowrank,
                            void* stream);
int q4x_hc_prep_up_mix_rows_bf16(const void* mid, const void* w_up, const void* n, void* x, int hc, int hidden,
                                 int lowrank, int rows, void* stream);

// MXFP8 down / up weights (R4DX_Q4_HC_FP8=1): the same two steps with w_down / w_up in the mxfp8 layout (wq + ws, see
// mxfp8_gemm.h); inject stays bf16. NOT bit-exact with the bf16 kernels (fp8 weights, f16 WMMA). rows >= 1 (16 a block row).
// Only hc 4 / hidden 2048 / lowrank 256 (Qwen4-35B-A3B). R4DX_Q4_HC_FP8_SK = 4 | 8 (default) | 16: the down GEMM's k split.
int q4x_hc_fused_mx_supported(int hc, int hidden, int lowrank);
int q4x_hc_prep_gemm1_rows_mxfp8(const void* n, const void* down_wq, const void* down_ws, const void* w_inject, void* mid,
                                 void* inj, int hc, int hidden, int lowrank, int rows, float silu_scale, void* stream);
int q4x_hc_prep_up_mix_rows_mxfp8(const void* mid, const void* up_wq, const void* up_ws, const void* n, void* x, int hc,
                                  int hidden, int lowrank, int rows, void* stream);

// int8 down / up weights (R4DX_Q4_HC_I8=1, docs/qwen4moe-trellis425.md): the mxfp8 tile packing with biased int8 codes
// and an f16 scale per (row, 32-K group). q4x_hc_pack_i8_bf16 packs a bf16 [N, K] (N % 16, K % 32): wq N * K bytes,
// ws N * K / 32 f16. Same shapes as the mxfp8 entry points; not bit-exact with the bf16 kernels.
int q4x_hc_pack_i8_bf16(const void* src, void* wq, void* ws, int N, int K, void* stream);
int q4x_hc_prep_gemm1_rows_i8(const void* n, const void* down_wq, const void* down_ws, const void* w_inject, void* mid,
                              void* inj, int hc, int hidden, int lowrank, int rows, float silu_scale, void* stream);
int q4x_hc_prep_up_mix_rows_i8(const void* mid, const void* up_wq, const void* up_ws, const void* n, void* x, int hc,
                               int hidden, int lowrank, int rows, void* stream);

}  // extern "C"
