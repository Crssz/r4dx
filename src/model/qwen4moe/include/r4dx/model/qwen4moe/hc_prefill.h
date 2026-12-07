// Prefill (large M) path of the gated residual's Prep / Inject (hc_conn.h). Replaces
//     norm -> n [rows, 4*2560]; down GEMM; silu; up GEMM -> up [rows, 4*2560]; mix; inject GEMM; gate
// (7 launches, ~5 passes over a [rows, 4 * hidden] tensor, the GEMMs in 64-row pieces) by
//     q4x_hc_pf_stats      inv[row, g] = rsqrt(mean(h[row, g]^2) + eps)           (reads h once, writes 16 B / row)
//     q4x_hc_pf_gemm1      mid = silu(down(n) / hc), inj = 2 sigmoid(inject(n) / hc)   n = h * inv * (1 + w) formed in
//                          registers while staging the A tile (n is never materialised); one WMMA GEMM over all rows
//     q4x_hc_pf_up_mix     x = mean_g Rb(Rb(sigmoid(up(mid))) * n)               up GEMM with the mix as its epilogue (up is
//                          never written; n is recomputed from h)
// and Inject by a 16-byte-vector version. Every bf16 rounding point of the unfused chain is kept (the elementwise math is the
// same expressions); only the fp32 summation order inside the GEMMs differs (one K sweep instead of SK splits), so results
// agree to fp32 reassociation noise. Shapes: hc == 4, hidden/lowrank 2560/320 or 2048/256 (q4x_hc_pf_supported).
#pragma once

#include <cstdint>

extern "C" {

int q4x_hc_pf_supported(int hc, int hidden, int lowrank);

// fp32 elements of the scratch buffer q4x_hc_pf_gemm1 needs (split-K partials).
int64_t q4x_hc_pf_scratch_floats(int64_t rows, int hidden);

// h: bf16 [rows, hc*hidden]; inv: fp32 [rows, hc].
int q4x_hc_pf_stats(const void* h, void* inv, int64_t rows, float eps, int hidden, void* stream);

// w_norm: bf16 [hc*hidden] (raw, kernel applies 1 + w). w_down bf16 [lowrank, hc*hidden]; w_inject bf16 [hc, hc*hidden] or null.
// mid: bf16 [rows, lowrank]; inj: bf16 [rows, hc] (written only when w_inject != null).
int q4x_hc_pf_gemm1(const void* h, const void* inv, const void* w_norm, const void* w_down, const void* w_inject, void* mid,
                    void* inj, void* scratch, int64_t rows, int hidden, void* stream);

// w_up: bf16 [hc*hidden, lowrank]; x: bf16 [rows, hidden].
int q4x_hc_pf_up_mix(const void* mid, const void* w_up, const void* h, const void* inv, const void* w_norm, void* x,
                     int64_t rows, int hidden, void* stream);

// h_out = h + broadcast(block_out) * inj (h_out may alias h), 8 channels per thread.
int q4x_hc_pf_inject(const void* h, const void* block_out, const void* inj, void* h_out, int64_t rows, int hidden, void* stream);

// Fused Inject + next block's Stats (inv_out[row, g] = rsqrt(mean(h_out[row, g]^2) + eps)). Bit-identical to
// q4x_hc_pf_inject followed by q4x_hc_pf_stats; skips re-reading h_out from VRAM.
int q4x_hc_pf_inject_stats(const void* h, const void* block_out, const void* inj, void* h_out, void* inv_out,
                           int64_t rows, float eps, int hidden, void* stream);

}  // extern "C"
