// src/model/qwen4moe/kernels/embed_gather.hip -- q4x_embed_gather_repeat_bf16 (contract in
// include/r4dx/model/qwen4moe/hc_kernels.h).
#include <hip/hip_runtime.h>

#include "r4dx/model/qwen4moe/hc_device.h"
#include "r4dx/model/qwen4moe/hc_kernels.h"

namespace dev = r4dx::model::qwen4moe::dev;

namespace {

constexpr uint16_t kBf16QuietNan = 0x7fc0;

// One workgroup per output row: each thread copies a strided set of channels, writing every repeat.
__global__ __launch_bounds__(dev::kBlock) void EmbedGatherRepeatKernel(
    const uint16_t* __restrict__ table, const int32_t* __restrict__ ids, uint16_t* out, int64_t vocab, int hidden,
    int repeat) {
  const int64_t row = blockIdx.x;
  const int64_t id = ids[row];
  const bool ok = id >= 0 && id < vocab;
  const uint16_t* src = table + (ok ? id : 0) * hidden;
  uint16_t* dst = out + row * static_cast<int64_t>(repeat) * hidden;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
    const uint16_t v = ok ? src[d] : kBf16QuietNan;
    for (int g = 0; g < repeat; ++g) dst[static_cast<int64_t>(g) * hidden + d] = v;
  }
}

__global__ __launch_bounds__(dev::kBlock) void FillPosRopeKernel(
    int32_t* __restrict__ dst, int64_t first_pos, int64_t rows) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * dev::kBlock + threadIdx.x;
  if (t < rows) {
    const int32_t p = static_cast<int32_t>(first_pos + t);
    dst[t] = p;
    dst[rows + 3 * t + 0] = p;
    dst[rows + 3 * t + 1] = p;
    dst[rows + 3 * t + 2] = p;
  }
}

__global__ __launch_bounds__(32) void WriteI32Kernel(int32_t* __restrict__ dst, int32_t val) {
  if (threadIdx.x == 0) *dst = val;
}

__global__ __launch_bounds__(dev::kBlock) void TapRingWriteKernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ ring_base,
    const int32_t* __restrict__ pos_dev, int64_t pos_override, int64_t ring_slots, int hidden) {
  const int64_t r = blockIdx.x;
  const int64_t base_pos = pos_dev != nullptr ? static_cast<int64_t>(pos_dev[0]) : pos_override;
  const int64_t slot = (base_pos + r) % ring_slots;
  const uint16_t* sr = src + r * hidden;
  uint16_t* dr = ring_base + slot * hidden;
  if ((hidden % 8 == 0) && (reinterpret_cast<uintptr_t>(sr) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(dr) % 16 == 0)) {
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(sr);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dr);
    const int n4 = hidden >> 3;
    for (int i = threadIdx.x; i < n4; i += dev::kBlock) d4[i] = s4[i];
  } else {
    for (int d = threadIdx.x; d < hidden; d += dev::kBlock) dr[d] = sr[d];
  }
}

__global__ __launch_bounds__(dev::kBlock) void TapRingGatherKernel(
    const uint16_t* __restrict__ tap_dev, uint16_t* __restrict__ feat_out,
    int64_t n_taps, int64_t ring_slots, int hidden, int64_t start_pos) {
  const int64_t r = blockIdx.x;
  const int64_t k = blockIdx.y;
  const int64_t slot = (start_pos + r) % ring_slots;
  const uint16_t* sr = tap_dev + (k * ring_slots + slot) * hidden;
  uint16_t* dr = feat_out + (r * n_taps + k) * hidden;
  if ((hidden % 8 == 0) && (reinterpret_cast<uintptr_t>(sr) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(dr) % 16 == 0)) {
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(sr);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dr);
    const int n4 = hidden >> 3;
    for (int i = threadIdx.x; i < n4; i += dev::kBlock) d4[i] = s4[i];
  } else {
    for (int d = threadIdx.x; d < hidden; d += dev::kBlock) dr[d] = sr[d];
  }
}

}  // namespace

extern "C" int q4x_embed_gather_repeat_bf16(const void* table, const int32_t* ids, void* out, int64_t rows,
                                             int64_t vocab, int hidden, int repeat, void* stream) {
  if (rows <= 0) return 0;
  if (hidden < 1 || repeat < 1 || vocab < 1) return hipErrorInvalidValue;
  hipLaunchKernelGGL(EmbedGatherRepeatKernel, dim3(static_cast<unsigned>(rows)), dim3(dev::kBlock), 0,
                     static_cast<hipStream_t>(stream), static_cast<const uint16_t*>(table), ids,
                     static_cast<uint16_t*>(out), vocab, hidden, repeat);
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_fill_pos_rope_i32(int32_t* dst, int64_t first_pos, int64_t rows, void* stream) {
  if (rows <= 0) return 0;
  const unsigned blocks = static_cast<unsigned>((rows + dev::kBlock - 1) / dev::kBlock);
  hipLaunchKernelGGL(FillPosRopeKernel, dim3(blocks), dim3(dev::kBlock), 0,
                     static_cast<hipStream_t>(stream), dst, first_pos, rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_write_i32(int32_t* dst, int32_t val, void* stream) {
  hipLaunchKernelGGL(WriteI32Kernel, dim3(1), dim3(32), 0, static_cast<hipStream_t>(stream), dst, val);
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_tap_ring_write_bf16(const void* src, void* ring_base, const int32_t* pos_dev,
                                       int64_t pos_override, int64_t rows, int64_t ring_slots,
                                       int hidden, void* stream) {
  if (rows <= 0 || hidden <= 0) return 0;
  hipLaunchKernelGGL(TapRingWriteKernel, dim3(static_cast<unsigned>(rows)), dim3(dev::kBlock), 0,
                     static_cast<hipStream_t>(stream), static_cast<const uint16_t*>(src),
                     static_cast<uint16_t*>(ring_base), pos_dev, pos_override, ring_slots, hidden);
  return static_cast<int>(hipGetLastError());
}

extern "C" int q4x_tap_ring_gather_bf16(const void* tap_dev, void* feat_out, int64_t n_taps,
                                        int64_t ring_slots, int hidden, int64_t start_pos,
                                        int64_t rows, void* stream) {
  if (rows <= 0 || n_taps <= 0 || hidden <= 0) return 0;
  hipLaunchKernelGGL(TapRingGatherKernel,
                     dim3(static_cast<unsigned>(rows), static_cast<unsigned>(n_taps)),
                     dim3(dev::kBlock), 0, static_cast<hipStream_t>(stream),
                     static_cast<const uint16_t*>(tap_dev), static_cast<uint16_t*>(feat_out),
                     n_taps, ring_slots, hidden, start_pos);
  return static_cast<int>(hipGetLastError());
}
