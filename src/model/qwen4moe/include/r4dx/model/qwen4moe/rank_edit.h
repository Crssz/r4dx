// Low-rank residual-writer edit applied to a block's output at runtime (docs/qwen4moe-edit.md).
//
// OpenUncensored's Qwen4-35B-A3B is stock Qwen4 plus, on layers 8-33, W' = W - s B B^T W for every residual writer
// (mixer output projection, shared and routed expert down projections), B [hidden, k] orthonormal, one B per layer.
// Since W' x = (I - s B B^T) W x, the same model is reached from a stock-quantized container by editing each
// sub-block's output y instead of the weights:  y' = y - s B (B^T y). The edit is linear, so it holds for the MoE's
// gated sum of experts as a whole.
//
// q4x_rank_edit_bf16: y [rows, hidden] bf16 in place; B [hidden, k] fp32 row-major (the edit.safetensors layout);
// the projection B^T y and the update run in fp32, y is rounded to bf16 once (RNE). k <= 4, hidden % 256 == 0.
#pragma once

#include <cstdint>

extern "C" {

int q4x_rank_edit_bf16(void* y, int64_t rows, int hidden, const float* basis, int k, float strength, void* stream);

}  // extern "C"
