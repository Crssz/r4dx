// src/model/qwen4moe/include/r4dx/model/qwen4moe/moe_w4a4_decode.h
//
// w4a4 row-batched grouped-MoE decode (kernels/moe_trellis_decode_w4a4.hip): int4 weights x int4
// activations on the gfx12 iu4 K=32 WMMA, the grouped-MoE decode structure of moe_trellis_decode.hip
// (plan-sorted (token, expert) pairs, groups of <= 16 rows, one workgroup per (group, 128-col N
// tile, K split)), bf16 row output. The layout / quantizer / epilogue contract is pinned in the
// kernel source header comment; the loader wiring calls exactly r4d_moe_w4a4_decode.
//
//   wq   [N*K/8] uint32: per (16-col tile t, K=32 block kb) the iu4 fragment map in lane-major v2i
//        order, word = ((t * (K/32) + kb) * 32 + lane) * 2 + reg; stored nibble = q ^ 8 (the
//        two's-complement representation of q - 8; the iu4 WMMA reads nibbles two's-complement
//        signed, measured on gfx1201).
//   wsz  [N*K/128] uint32: (tile t, group g, row-in-tile r), word = f16(scale) | (f16(zoff) << 16),
//        zoff = zp - 8.
//   svh  [E*N] fp32: the w4a4 epilogue's output scale, per expert in container row order
//        (the kernel reads svh_base + expert * N). The stored weights carry the
//        output-side fold (Q' = (1/128) * H_N(diag(1/svh) * W)) and out_scale is 1.0 -- the fold carries
//        1/128.
//   a4   uint32[M/16-tiles][K/32][64]: the r4d_w4a4_quant_act fragment map over the M gathered pair
//        rows (nibble = q & 15, the [-8, 7] symmetric code of the (row, 128-K block) quantizer).
//   sa   float[K/128][M]: the matching scales (s = amax/8, 1.0 for an all-zero block); M is both
//        the row count and the stride (the producer runs with sa_stride = M).
//   plan the GroupedMoePlan* plan (kMoePlan* offsets of moe_trellis_grouped.h).
//   out  [M, N] bf16, row = sorted pair index; the finish is the 128-col group's FWHT-128 then
//        * svh, then the one bf16 rounding (out_scale 1.0).
//   ws   floats >= max_groups * skg * (N / 128) * 16 * 128; tickets u32 >= max_groups * (N / 128),
//        zeroed once;
//        a completed launch leaves the tickets zero again. skg 1 uses neither.
//
// Refusals: M <= 0 -> hipSuccess (no launch); K <= 0, N % 128 != 0, skg outside {1, 2, 4} or
// K % (128 * skg) != 0 -> hipErrorInvalidValue. grid.z is launched with M (an upper bound on the
// group count); blocks past plan[kMoePlanNGroups] return at once.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace r4dx {
namespace model {
namespace qwen4moe {

hipError_t r4d_moe_w4a4_decode(const uint32_t* wq, const uint32_t* wsz, const float* svh, const uint32_t* a4,
                               const float* sa, const int32_t* plan, uint16_t* out, float* ws, unsigned* tickets,
                               int M, int K, int N, int skg, void* stream);

// The decode's activation gather: act[p] = x[plan[kMoePlanPairToken + p]] (bf16 rows, K elements).
// One r4d_w4a4_quant_act launch over the gathered pairs feeds r4d_moe_w4a4_decode's A4/SA, so the
// input transform is the plain row gather the trellis path's suh / FWHT transform is not.
// pairs <= 0 -> hipSuccess.
hipError_t r4d_moe_w4a4_gather(const uint16_t* x, const int32_t* plan, uint16_t* act, int pairs, int K,
                               void* stream);

}  // namespace qwen4moe
}  // namespace model
}  // namespace r4dx