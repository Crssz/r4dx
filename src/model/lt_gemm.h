// hipBLASLt bf16 GEMM for wide (prefill) linears: y[M, N] = bf16(x[M, K] * w[N, K]^T), fp32 accumulate.
// On for a model that called LtWarmup (qwen4moe), R4DX_LT=1 for every model, R4DX_LT=0 off; and M >= R4DX_LT_MIN_ROWS
// (default 256). A w8a16 weight is dequantized once to a
// cached row-major bf16 copy (VRAM: 2 bytes per weight). Decode / verify (M <= 64) never come here.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace r4dx::model {

struct QuantLinear;

bool LtEnabled(int64_t M);

// At model load, per stage: turns the path on (unless R4DX_LT=0), loads hipBLASLt on the current device, reserves
// w8_bytes for the bf16 weight copies and picks the algorithm of every (N, K) in shapes at each M bucket up to max_rows.
// After it, a prefill step neither allocates nor syncs (safe inside tensor-parallel collectives).
void LtWarmup(hipStream_t stream, const std::vector<std::pair<int64_t, int64_t>>& shapes, size_t w8_bytes, int64_t max_rows,
              int64_t min_rows = 256);

// False when hipBLASLt has no algorithm for the shape (the caller falls back). Plans are cached per (device, M, N, K);
// the algorithm is timed once per (device, power-of-two M bucket >= 256, N, K) (that call syncs the stream).
bool LtGemmBf16(hipStream_t stream, const uint16_t* x, const uint16_t* w, uint16_t* y, int64_t M, int64_t N, int64_t K);

// A w8a16 linear's weight as row-major bf16 (cached by weight pointer, per device); null if unsupported.
const uint16_t* LtBf16FromW8(const QuantLinear& w, hipStream_t stream);

}  // namespace r4dx::model
