// r4dx::model's own two tiny elementwise device kernels -- neither belongs in src/kernels (that
// component's owner is a different agent) and neither exists in r4d.h, but both are required by
// src/model/linear.cpp and src/model/mlp.cpp respectively:
//
//   - r4dx_model_cast_bf16_to_f16: w4a16's activation operand is f16 (r4d_gemm_w4a16_nt_m64's own
//     doc: "f16 A"), while every r4dx activation buffer is produced/consumed as bf16 -- this is
//     the device-side dtype cast docs/architecture.md's "Own kernels" table would have listed had
//     w4a16 existed when that table was written.
//   - r4dx_model_widen_bf16_to_f32: every r4d GEMM kernel (bf16/w4a16/trellis, see each
//     .hip file's epilogue) writes its C operand as bf16 -- there is no fp32-output GEMM variant.
//     The task's "final norm + lm_head -> fp32 logits on device" therefore needs one widen pass
//     after the lm_head GEMM; this is it.
//   - r4dx_model_wall_stamp / r4dx_model_clock_probe: debug measurement only, for
//     src/model/debug_probe.h (see below).
//
// Same plain-C-ABI convention as r4d.h / src/kernels/include/r4dx/kernels/kernels.h: device
// pointers and the stream travel as int64_t, shapes/strides in ELEMENTS. Implemented in
// src/model/kernels/model_kernels.hip, built by hipcc the same way src/kernels/CMakeLists.txt
// builds r4dx_kernels (see src/model/CMakeLists.txt).
#pragma once

#include <cstdint>

extern "C" {

// out[i] = f16(bf16_to_float(in[i])), i in [0, n). in: bf16 (uint16). out: f16 (uint16).
void r4dx_model_cast_bf16_to_f16(int64_t in, int64_t out, int64_t n, int64_t stream);

// out[i] = bf16_to_float(in[i]), i in [0, n). in: bf16 (uint16). out: fp32.
void r4dx_model_widen_bf16_to_f32(int64_t in, int64_t out, int64_t n, int64_t stream);

// Gemma 4's final logit softcap fused into the widen (docs/gemma4-plan.md 3.5; M1-15):
// out[i] = cap * tanh(bf16_to_float(in[i]) / cap), fp32 math. Replaces r4dx_model_widen_bf16_to_f32 in
// the Gemma FinalLmHead; elementwise, so a TP rank passes its own vocab shard. in: bf16, out: fp32.
void r4dx_model_widen_softcap_bf16_to_f32(int64_t in, int64_t out, int64_t n, float cap,
                                           int64_t stream);

// Muse Glimmer 1.5's final logit scale + softcap fused into the widen (docs/glimmer-plan.md 3.5):
// out[i] = cap * tanh(mult * bf16_to_float(in[i]) / cap), fp32 math. The multiplier is the checkpoint's
// output_multiplier (0.1961...); the monotone argmax path skips this kernel (scale + tanh preserve order).
// in: bf16, out: fp32.
void r4dx_model_widen_mult_softcap_bf16_to_f32(int64_t in, int64_t out, int64_t n, float mult, float cap,
                                                int64_t stream);

// Gemma 4 bf16 KV write (docs/gemma4-plan.md 9.5: the bf16 fallback for the 8 full layers, and the
// `--kv bf16` reference path): the bf16 twin of r4dx_kv_write_paged_fp8_hnd, no descale. k_new, v_new:
// [T, kv_heads, head_dim] bf16. slot_mapping: [T] int32 (>= 0, or exactly -1 to skip the row).
// kv_cache: (num_blocks, kv_heads, block_size, 2*head_dim) bf16 (uint16), K at columns [0, head_dim) and V at
// [head_dim, 2*head_dim) of each slot; strides in ELEMENTS (uint16), exactly the fp8 writer's layout.
void r4dx_model_kv_write_paged_bf16_hnd(int64_t k_new, int64_t v_new, int64_t slot_mapping,
                                         int64_t kv_cache, int T, int kv_heads, int head_dim,
                                         int block_size, int64_t kv_block_stride,
                                         int64_t kv_head_stride, int64_t stream);
// Debug measurement only (src/model/debug_probe.h; docs/trellis-kernel.md 6 "Benches"): the device
// code of clock_probe_device.h, which tool_trellis_gemm_bench runs too. `out` is device uint64.
// r4dx_model_wall_stamp: one thread writes wall_clock64() to out[0] (a GPU timer stamp).
// r4dx_model_clock_probe: one wave writes clock64 / wall_clock64 before and after 8 * iters
// dependent v_add to out[0..3] (and the chain's value to out[4]).
// A w8a16 weight (docs/w8a16.md 3.2 packing, f16 scales biased 2^12) dequantized to row-major bf16 [N, K]:
// out[n][k] = bf16((code - 128) * scale * 2^-12). For the hipBLASLt prefill path (src/model/lt_gemm.h).
void r4dx_model_w8a16_dequant_bf16(int64_t wq, int64_t ws, int64_t out, int64_t N, int64_t K, int group,
                                   int64_t stream);
void r4dx_model_wall_stamp(int64_t out, int64_t stream);
void r4dx_model_clock_probe(int64_t out, int iters, int64_t stream);

}  // extern "C"
