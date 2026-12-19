// r4dx_convert::quant_w4a4 -- the w4a4 (int4 weights x int4 activations, gfx12 iu4 K=32 WMMA)
// quantizer, the output-rotation fold and the packers.
//
// CONTRACT (w4a4, binding on the kernels too):
//   - The kernels compute, per 128-block of output N, with A the plain (unrotated) activation
//     int4-quantized in-kernel/producer and out_scale = 1.0:
//       y = FWHT128_unnorm(A @ Q') * svh
//     (FWHT128 the unnormalised Sylvester Hadamard over each 128-output block). For this to equal
//     W @ x for all x, the stored weight must be the OUTPUT-side fold (FoldW4a4Rotation below):
//       Q' = (1/128) * H_N(diag(1/svh) * W)
//     per 128-row block of N, applied per K column (H_N * H_N = 128 * I, so
//     FWHT128(x @ Q'^T) * svh = W @ x exactly, pre-quantization). There is no input-side (K-side)
//     fold and no suh: a plain activation producer has no runtime input transform, so suh would
//     have no valid role. The quantizer then quantizes Q' (not W) on the asymmetric
//     per-(row, 128) grid, and the same svh used in the fold is emitted as `<base>.w4a4.svh`
//     fp32[N] (1.0[N] when no svh source).
//   - `B.w4a4.wq` -- uint32[N*K/8]. Nibble order = the iu4 K=32 fragment map below. The asymmetric
//     quantizer's code is q in 0..15 and the kernel's epilogue wants the SIGNED value q - 8 in
//     [-8,7]; the iu4 WMMA (a_neg/b_neg = true) reads each nibble as a two's-complement signed
//     4-bit value (measured on gfx1201: n for n < 8, n - 16 for n >= 8 -- NOT n - 8), so the stored
//     nibble is the two's-complement representation of q - 8, i.e. q ^ 8.
//   - `B.w4a4.wsz` -- uint32[N*K/128], group 128, order (row-tile t, group g, row-in-tile r)
//     exactly like PackW4A16Scales. Dword = f16(scale) | (f16(zoff) << 16), zoff = zp - 8
//     (integer -8..7 stored as f16; exact in f16).
//   - Weight quantizer: asymmetric per (row, group of 128), same shape as QuantizeInt4Asymmetric:
//     scale = (max-min)/15; zp = clamp(rint(-min/scale), 0, 15); q = clamp(rint(w/scale) + zp,
//     0, 15). QuantizeW4A4 below is that quantizer at group 128 -- the grid is deliberately the
//     SAME code path (QuantizeInt4Asymmetric with group = kW4A4Group), so the two 4-bit layouts
//     cannot drift apart on rounding.
//   - iu4 K=32 fragment map (verified on gfx1201, do not re-derive): A row r at lane r (k 0..15)
//     and lane r+16 (k 16..31); within a lane, VGPR reg = k[3], nibble n = k[2:0] at bits
//     [4n+3:4n] (LSB-first). B col c identical with c for r. So within one lane half, k = j*8 + n
//     with j the register (k[3]) and n the nibble index (k[2:0]). Container order of the dwords
//     follows the w4a16 packer's outer-to-inner pattern with the k-step replaced by the register:
//     (row-tile t, k-block kb of 32, lane-half lh, row-in-tile r, reg j).
#pragma once

#include <cstdint>
#include <vector>

#include "r4dx/core/dtype.hpp"
#include "r4dx_convert/quant_int4.hpp"
#include "r4dx_convert/threadpool.hpp"

namespace r4dx_convert {

// The w4a4 group: 128 contiguous K per (scale, zoff) pair, per (row, group) asymmetric. Fixed --
// there is no per-tensor w4a4 group and no name rename (unlike w4a16's W4a16WszName).
inline constexpr int kW4A4Group = 128;
// The iu4 WMMA's K per fragment (one 16x16x32 step).
inline constexpr int kW4A4KBlock = 32;

// Asymmetric per (row, 128) on the w4a16 grid at group 128 -- same code path as QuantizeInt4Asymmetric,
// so scale/zp/q land bit-for-bit where the w4a16 quantizer would at the same group. Outputs: `q`
// [N*K] in 0..15 (the stored nibble value), `scale`/`zero` [N*(K/128)] group-major within a row.
inline void QuantizeW4A4(const float* w, int N, int K, int nthreads, std::vector<uint8_t>& q,
                         std::vector<float>& scale, std::vector<uint8_t>& zero) {
  QuantizeInt4Asymmetric(w, N, K, kW4A4Group, nthreads, q, scale, zero);
}

// The w4a4 output-rotation fold (contract above): Q' = (1/128) * H_N(diag(1/svh) * W), per
// 128-row block of N, applied per K column -- H_N the unnormalised Sylvester Hadamard (the
// 7-stage butterfly, natural order) over the rows of the block. `svh` is fp32[N] in row order,
// or nullptr for svh = 1 everywhere. Output `qp` [N*K], fp32, the weight the quantizer takes.
// N % 128 == 0 is required (the kernels require N % 128 anyway). Parallel over K columns; each
// column's fold is independent, so the result is deterministic.
inline void FoldW4a4Rotation(const float* w, int N, int K, const float* svh,
                             std::vector<float>& qp, int nthreads) {
  RequireDivisible(N, kW4A4Group, "N", "FoldW4a4Rotation");
  qp.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
  ParallelFor(0, K, nthreads, [&](int64_t k0, int64_t k1) {
    for (int64_t k = k0; k < k1; ++k) {
      for (int b = 0; b < N; b += kW4A4Group) {
        float v[kW4A4Group];
        for (int j = 0; j < kW4A4Group; ++j) {
          const size_t idx = static_cast<size_t>(b + j) * static_cast<size_t>(K) + static_cast<size_t>(k);
          v[j] = w[idx] / (svh != nullptr ? svh[b + j] : 1.0f);
        }
        for (int h = 1; h < kW4A4Group; h <<= 1)
          for (int i = 0; i < kW4A4Group; i += h << 1)
            for (int j = 0; j < h; ++j) {
              const float a = v[i + j], bb = v[i + j + h];
              v[i + j] = a + bb;
              v[i + j + h] = a - bb;
            }
        const float inv128 = 1.0f / 128.0f;
        for (int j = 0; j < kW4A4Group; ++j) {
          const size_t idx = static_cast<size_t>(b + j) * static_cast<size_t>(K) + static_cast<size_t>(k);
          qp[idx] = v[j] * inv128;
        }
      }
    }
  });
}

// `q` [N,K] in 0..15 (QuantizeW4A4's output) packed into uint32[N*K/8] in the iu4 K=32 fragment
// map, each nibble stored as q ^ 8 (the two's-complement representation of the signed q - 8 the
// WMMA reads back): outer-to-inner (row-tile t, k-block kb of 32, lane-half lh, row-in-tile r,
// reg j); within a dword, nibble n (bits [4n+3:4n], LSB-first) holds k = kb*32 + lh*16 + j*8 + n
// of row t*16 + lh*16 + r -- i.e. reg = k[3], nibble index = k[2:0], exactly the fragment map.
inline std::vector<uint32_t> PackW4A4Nibbles(const std::vector<uint8_t>& q, int N, int K,
                                             int nthreads) {
  RequireDivisible(N, 16, "N", "PackW4A4Nibbles");
  RequireDivisible(K, kW4A4KBlock, "K", "PackW4A4Nibbles");
  const int ntiles = N / 16;
  const int kblocks = K / kW4A4KBlock;
  std::vector<uint32_t> wq(static_cast<size_t>(ntiles) * kblocks * 2 * 16 * 2);

  ParallelFor(0, ntiles, nthreads, [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; ++t) {
      for (int kb = 0; kb < kblocks; ++kb) {
        for (int lh = 0; lh < 2; ++lh) {
          for (int r = 0; r < 16; ++r) {
            // Lane r AND lane r+16 both hold row t*16+r: lh selects the K half (0..15 vs 16..31),
            // not the row.
            const int row = static_cast<int>(t) * 16 + r;
            const size_t dword_idx =
                (((static_cast<size_t>(t) * kblocks + kb) * 2 + lh) * 16 + r) * 2;
            for (int j = 0; j < 2; ++j) {
              uint32_t dword = 0;
              for (int n = 0; n < 8; ++n) {
                const int k = kb * kW4A4KBlock + lh * 16 + j * 8 + n;
                dword |= static_cast<uint32_t>(q[static_cast<size_t>(row) * K + k] ^ 8u) << (4 * n);
              }
              wq[dword_idx + j] = dword;
            }
          }
        }
      }
    }
  });
  return wq;
}

// wsz for w4a4: uint32[N*K/kW4A4Group], (row-tile t, group g, row-in-tile r) order -- the same
// traversal as PackW4A16Scales. Low 16 bits = f16(scale) (EncodeScaleF16Checked: an f16-inf or a
// flush is a loud error, not silent data loss), high 16 bits = f16(zp - 8) -- the zoff the kernel's
// epilogue adds back, an integer in [-8,7] that f16 represents exactly.
inline std::vector<uint32_t> PackW4A4Scales(const std::vector<float>& scale,
                                            const std::vector<uint8_t>& zero, int N, int K) {
  RequireDivisible(N, 16, "N", "PackW4A4Scales");
  RequireDivisible(K, kW4A4Group, "K", "PackW4A4Scales");
  const int ntiles = N / 16;
  const int groups_per_row = K / kW4A4Group;
  std::vector<uint32_t> wsz(static_cast<size_t>(ntiles) * groups_per_row * 16);
  size_t out = 0;
  for (int t = 0; t < ntiles; ++t) {
    for (int g = 0; g < groups_per_row; ++g) {
      for (int r = 0; r < 16; ++r, ++out) {
        const int row = t * 16 + r;
        const size_t gidx = static_cast<size_t>(row) * groups_per_row + g;
        const uint16_t sc16 = EncodeScaleF16Checked(scale[gidx], "w4a4.wsz");
        const uint16_t zo16 =
            r4dx::core::FloatToF16(static_cast<float>(static_cast<int>(zero[gidx]) - 8));
        wsz[out] = static_cast<uint32_t>(sc16) | (static_cast<uint32_t>(zo16) << 16);
      }
    }
  }
  return wsz;
}

}  // namespace r4dx_convert