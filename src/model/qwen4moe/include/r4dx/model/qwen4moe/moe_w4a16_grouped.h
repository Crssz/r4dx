// src/model/qwen4moe/include/r4dx/model/qwen4moe/moe_w4a16_grouped.h
//
// Zero-sync device-routed grouped W4A16 MoE kernels for qwen4_moe (gfx1201).
// Supports M = 1 decode (GroupedW4a16GemmM1) and M = 2..16 verify windows (GroupedW4a16GemmRows using
// GroupedMoePlanRows from moe_trellis_grouped.h).
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace r4dx {
namespace model {
namespace qwen4moe {

// Casts `n` bf16 elements to IEEE fp16 (RNE).
hipError_t GroupedW4a16CastBf16ToF16(const uint16_t* in_bf16, uint16_t* out_f16, int64_t n, void* stream);

// Grouped W4A16 GEMV at M = 1 across `top_k` active experts in a single launch.
// `ids` [top_k] holds active expert IDs on device.
// `all_wq` stores E experts back-to-back (N * K / 2 bytes each); `all_wsz` stores E experts back-to-back
// (N * (K / group) uint32_t's each).
// If `per_slot_a` is false, all top_k slots read row 0 of `a_f16` [1, K] (gate_up).
// If `per_slot_a` is true, slot s reads row s of `a_f16` [top_k, K] (down).
// Output: `out_bf16` [top_k, N] bf16. Supported groups: 32, 64; N % 16 == 0, K % 64 == 0.
hipError_t GroupedW4a16GemmM1(int group, const uint16_t* a_f16, const int32_t* ids, const uint8_t* all_wq,
                              const uint32_t* all_wsz, uint16_t* out_bf16, int K, int N, int top_k,
                              bool per_slot_a, void* stream);

// Grouped W4A16 GEMM for M = 2..16 speculative verify rows using `plan` from GroupedMoePlanRows.
// Launches `max_groups` group slots; blocks with g >= plan[kMoePlanNGroups] exit immediately.
// If `index_by_token` is true, activation row is `a_f16[plan[kMoePlanPairToken + p], K]` (gate_up).
// If `index_by_token` is false, activation row is `a_f16[p, K]` in sorted-pair order (down).
// Output: `out_bf16` [pairs, N] bf16 in sorted-pair order.
hipError_t GroupedW4a16GemmRows(int group, const uint16_t* a_f16, const int32_t* plan, const uint8_t* all_wq,
                                const uint32_t* all_wsz, uint16_t* out_bf16, int K, int N, int max_groups,
                                bool index_by_token, void* stream);

// Fuses silu(gate) * up (bf16 rounding between silu and mul, matching q4x_moe_silu_mul_bf16) and stores
// directly as fp16 for the down W4A16 GEMM, avoiding a separate bf16->f16 cast launch.
hipError_t GroupedW4a16SiluMulToF16(const uint16_t* gu_bf16, uint16_t* out_f16, int64_t pairs, int inter,
                                   void* stream);

// Combines `top_k` expert outputs and the sigmoid-gated shared expert into `out_bf16` [rows, hidden].
// If `pos_of_src` is non-null (`rows > 1` with GroupedMoePlanRows), pair index is `pos_of_src[r * top_k + j]`;
// otherwise (`rows == 1` unsorted slots), pair index is `r * top_k + j`.
hipError_t GroupedW4a16CombineRows(const uint16_t* yp_bf16, const int32_t* pos_of_src, const float* weights,
                                   const uint16_t* shared_y, const uint16_t* shared_gate_logit,
                                   uint16_t* out_bf16, int rows, int top_k, int hidden, void* stream,
                                   int64_t gate_ld = 1);  // gate_ld: row stride of shared_gate_logit (elements)

}  // namespace qwen4moe
}  // namespace model
}  // namespace r4dx
