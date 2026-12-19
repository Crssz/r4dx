#include "qwen4moe_gdn.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "linear.h"
#include "r4d.h"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"
#include "r4dx/kernels/mxfp8_gemm.h"
#include "r4dx/model/qwen4moe/gdn_sigmoid_norm.h"
#include "r4dx/model/qwen4moe/common.h"
#include "r4dx/model/qwen4moe/hc_bf16_gemm.h"

namespace r4dx::model {

namespace {

// libr4d's GDN kernels' own constants, as gdn_layer.cpp uses them.
constexpr float kSoftplusThr = 20.0f;
constexpr int64_t kScanChunk = 64;  // r4d_gdn_dims().chunk
constexpr int kActSilu = 0;         // r4d_gdn_gated_rmsnorm_h128_bf16 / recurrent_update act codes
constexpr int kActSigmoid = 1;

constexpr const char* kCtx = "Qwen4MoeGdn";

[[noreturn]] void Fail(const std::string& msg) { qwen4moe::Fail(kCtx, msg); }

using qwen4moe::Padded;  // Arena::Alloc pads every allocation end to 16

void CheckPtr(const void* p, const char* name) {
  if (p == nullptr) Fail(std::string("missing weight ") + name);
}

// The row slices of a prefill call: one slice when it fits a scan chunk or is a whole number of chunks (the 256-row
// super-chunk of the 27B path), else consecutive 64-row slices, the last one short -- each the call a chunk makes
// (gdn_layer.cpp's seq_slice contract: the bytes equal the consecutive 64-row calls).
int64_t SliceRows(int64_t T) { return (T <= kScanChunk || T % kScanChunk == 0) ? T : kScanChunk; }

// R4DX_Q4_GDN_LEGACY=1: the pre-optimisation prefill path (64-row w4a16 GEMM launches, the old fallback tuning in linear.cpp).
bool GdnFuseOff() {
  static const bool v = [] { const char* e = std::getenv("R4DX_Q4_GDN_FUSE"); return e != nullptr && e[0] == '0'; }();
  return v;
}

bool Legacy() {
  static const bool v = [] { const char* e = std::getenv("R4DX_Q4_GDN_LEGACY"); return e != nullptr && e[0] == '1'; }();
  return v;
}

}  // namespace

namespace {
GdnGeometry GeometryOf(const Qwen4MoeConfig& cfg) {
  GdnGeometry g;
  g.hidden = cfg.hidden_size;
  g.key_heads = cfg.linear_num_key_heads;
  g.value_heads = cfg.linear_num_value_heads;
  g.key_dim = cfg.linear_key_head_dim;
  g.value_dim = cfg.linear_value_head_dim;
  g.conv_kernel = cfg.linear_conv_kernel_dim;
  g.rms_eps = cfg.rms_norm_eps;
  g.sigmoid_gate = cfg.output_gate_type == Qwen4MoeConfig::OutputGate::kSigmoid;
  return g;
}
}  // namespace

Qwen4MoeGdn::Qwen4MoeGdn(const Qwen4MoeConfig& cfg, const Qwen4MoeGdnRefs& w) : Qwen4MoeGdn(GeometryOf(cfg), w) {}

Qwen4MoeGdn::Qwen4MoeGdn(const GdnGeometry& geo, const Qwen4MoeGdnRefs& w)
    : w_(w),
      hidden_(geo.hidden),
      Hg_(geo.key_heads),
      H_(geo.value_heads),
      K_(geo.key_dim),
      V_(geo.value_dim),
      width_(geo.conv_kernel),
      key_dim_(geo.key_heads * geo.key_dim),
      value_dim_(geo.value_heads * geo.value_dim),
      conv_dim_(2 * key_dim_ + value_dim_),
      eps_(static_cast<float>(geo.rms_eps)),
      sigmoid_gate_(geo.sigmoid_gate) {
  if (K_ != 128 || V_ != 128) Fail("libr4d's GDN kernels are written for key / value head dim 128");
  if (width_ != 4) Fail("libr4d's GDN conv kernels are written for a conv kernel of 4");
  if (H_ % Hg_ != 0) Fail("value heads are not a multiple of key heads");
  qwen4moe::CheckLinear(kCtx, w.in_proj_qkv, "in_proj_qkv", conv_dim_, hidden_);
  qwen4moe::CheckLinear(kCtx, w.in_proj_z, "in_proj_z", value_dim_, hidden_);
  qwen4moe::CheckLinear(kCtx, w.out_proj, "out_proj", hidden_, value_dim_);
  CheckPtr(w.in_proj_a, "in_proj_a");
  CheckPtr(w.in_proj_b, "in_proj_b");
  CheckPtr(w.conv1d_weight, "conv1d_weight");
  CheckPtr(w.A_log, "A_log");
  CheckPtr(w.dt_bias, "dt_bias");
  CheckPtr(w.norm_weight, "norm_weight");
  if (hidden_ % 64 != 0) Fail("hidden size must be a multiple of 64 for the bf16 in_proj_a / in_proj_b GEMM");
  if (!GdnFuseOff()) {
    // decode stacks (see the header): MXFP8 row tiles and their scales are row-tile major, so stacking along N is a byte
    // concatenation; the bf16 a / b rows are plain row-major
    const QuantLinear &q = *w.in_proj_qkv, &z = *w.in_proj_z;
    if (q.layout == Layout::kMxfp8 && z.layout == Layout::kMxfp8 && q.K == z.K && q.N % 16 == 0 && z.N % 16 == 0) {
      qkvz_.layout = Layout::kMxfp8;
      qkvz_.N = q.N + z.N;
      qkvz_.K = q.K;
      qkvz_.mx_wq = core::DeviceBuffer<uint8_t>(q.mx_wq.size() + z.mx_wq.size());
      qkvz_.mx_ws = core::DeviceBuffer<uint8_t>(q.mx_ws.size() + z.mx_ws.size());
      R4DX_HIP_CHECK(hipMemcpy(qkvz_.mx_wq.data(), q.mx_wq.data(), q.mx_wq.size(), hipMemcpyDeviceToDevice));
      R4DX_HIP_CHECK(hipMemcpy(qkvz_.mx_wq.data() + q.mx_wq.size(), z.mx_wq.data(), z.mx_wq.size(), hipMemcpyDeviceToDevice));
      R4DX_HIP_CHECK(hipMemcpy(qkvz_.mx_ws.data(), q.mx_ws.data(), q.mx_ws.size(), hipMemcpyDeviceToDevice));
      R4DX_HIP_CHECK(hipMemcpy(qkvz_.mx_ws.data() + q.mx_ws.size(), z.mx_ws.data(), z.mx_ws.size(), hipMemcpyDeviceToDevice));
      // No second copy: the container's in_proj_qkv / in_proj_z become windows onto the stack (their originals are freed);
      // the stack lives as long as this layer, which outlives every use of its weights.
      auto& qm = const_cast<QuantLinear&>(q);
      auto& zm = const_cast<QuantLinear&>(z);
      const size_t qw = q.mx_wq.size(), qs = q.mx_ws.size(), zw = z.mx_wq.size(), zs = z.mx_ws.size();
      qm.mx_wq = core::DeviceBuffer<uint8_t>::View(qkvz_.mx_wq.data(), qw);
      qm.mx_ws = core::DeviceBuffer<uint8_t>::View(qkvz_.mx_ws.data(), qs);
      zm.mx_wq = core::DeviceBuffer<uint8_t>::View(qkvz_.mx_wq.data() + qw, zw);
      zm.mx_ws = core::DeviceBuffer<uint8_t>::View(qkvz_.mx_ws.data() + qs, zs);
    }
    // w8a16: int8 rows [N, K] and f16 group scales [N, K / group] are both row-major, so the stack is the same byte
    // concatenation. Only when both decode tunings split K the same way (then each output row is computed exactly as
    // by its own launch: bit-identical).
    if (q.layout == Layout::kW8a16 && z.layout == Layout::kW8a16 && q.K == z.K && q.w8a16_group == z.w8a16_group) {
      const LinearTuning tq = PickTuning(Layout::kW8a16, q.N, q.K, 1, q.w8a16_group);
      const LinearTuning tz = PickTuning(Layout::kW8a16, z.N, z.K, 1, z.w8a16_group);
      if (std::getenv("R4DX_Q4_GDN_FUSE_LOG") != nullptr) {
        std::fprintf(stderr, "[gdn] w8a16 qkv N=%lld WV %d SK %d MB %d NPW %d NT %d | z N=%lld WV %d SK %d MB %d NPW %d NT %d\n",
                     static_cast<long long>(q.N), tq.WV, tq.SK, tq.MB, tq.NPW, tq.NT, static_cast<long long>(z.N), tz.WV,
                     tz.SK, tz.MB, tz.NPW, tz.NT);
      }
      if (tq.SK == tz.SK) {
        qkvz_.layout = Layout::kW8a16;
        qkvz_.N = q.N + z.N;
        qkvz_.K = q.K;
        qkvz_.w8a16_group = q.w8a16_group;
        qkvz_.w8_wq = core::DeviceBuffer<uint8_t>(q.w8_wq.size() + z.w8_wq.size());
        qkvz_.w8_ws = core::DeviceBuffer<uint16_t>(q.w8_ws.size() + z.w8_ws.size());
        R4DX_HIP_CHECK(hipMemcpy(qkvz_.w8_wq.data(), q.w8_wq.data(), q.w8_wq.size(), hipMemcpyDeviceToDevice));
        R4DX_HIP_CHECK(hipMemcpy(qkvz_.w8_wq.data() + q.w8_wq.size(), z.w8_wq.data(), z.w8_wq.size(), hipMemcpyDeviceToDevice));
        R4DX_HIP_CHECK(hipMemcpy(qkvz_.w8_ws.data(), q.w8_ws.data(), q.w8_ws.size() * 2, hipMemcpyDeviceToDevice));
        R4DX_HIP_CHECK(hipMemcpy(qkvz_.w8_ws.data() + q.w8_ws.size(), z.w8_ws.data(), z.w8_ws.size() * 2, hipMemcpyDeviceToDevice));
        auto& qm = const_cast<QuantLinear&>(q);
        auto& zm = const_cast<QuantLinear&>(z);
        const size_t qw = q.w8_wq.size(), qs = q.w8_ws.size(), zw = z.w8_wq.size(), zs = z.w8_ws.size();
        qm.w8_wq = core::DeviceBuffer<uint8_t>::View(qkvz_.w8_wq.data(), qw);
        qm.w8_ws = core::DeviceBuffer<uint16_t>::View(qkvz_.w8_ws.data(), qs);
        zm.w8_wq = core::DeviceBuffer<uint8_t>::View(qkvz_.w8_wq.data() + qw, zw);
        zm.w8_ws = core::DeviceBuffer<uint16_t>::View(qkvz_.w8_ws.data() + qs, zs);
      }
    }
    const size_t ab = static_cast<size_t>(H_ * hidden_);
    ab_w_ = core::DeviceBuffer<uint16_t>(2 * ab);
    R4DX_HIP_CHECK(hipMemcpy(ab_w_.data(), w.in_proj_a, ab * 2, hipMemcpyDeviceToDevice));
    R4DX_HIP_CHECK(hipMemcpy(ab_w_.data() + ab, w.in_proj_b, ab * 2, hipMemcpyDeviceToDevice));
  }
}

size_t Qwen4MoeGdn::ArenaBytes(int64_t T) const {
  const size_t t = static_cast<size_t>(T);
  const int64_t slice = T;  // the largest any slicing needs (A is sized per slice)
  size_t b = 0;
  b += Padded(t * static_cast<size_t>(conv_dim_) * 2);                 // mixed_qkv
  b += 2 * Padded(t * static_cast<size_t>(H_) * 2);                    // a, b
  b += Padded(static_cast<size_t>(2 * H_) * 2);                        // the decode step's stacked [a | b]
  b += Padded(t * static_cast<size_t>(value_dim_) * 2);                // z
  b += 2 * Padded(t * static_cast<size_t>(Hg_ * K_) * 2);              // q, k
  b += Padded(t * static_cast<size_t>(H_ * V_) * 2);                   // v
  b += Padded(t * static_cast<size_t>(value_dim_) * 2);                // out_core
  b += 2 * Padded(t * static_cast<size_t>(H_) * 4);                    // g, beta (prefill)
  b += Padded(static_cast<size_t>(slice) * static_cast<size_t>(H_) * kScanChunk * 2);  // A
  b += Padded(static_cast<size_t>(H_ * V_ * K_) * 4);                  // ht scratch
  b += Padded(t * static_cast<size_t>(H_ * V_) * 2);                   // o_core
  return b;
}

void Qwen4MoeGdn::Forward(hipStream_t s, core::Arena& arena, GdnStateManager& states, GdnControlCache& control,
                          const uint16_t* x, uint16_t* out, int64_t T, const Qwen4MoeGdnCall& call) const {
  if (T < 1) Fail("T must be >= 1");
  const bool spec = states.MaxDecodeWindow() > 1;  // write-once speculative window (Qwen4MoeGdnCall::verify)
  if (spec ? !states.WriteOnce() : states.WriteOnce()) {
    Fail("the state manager must be the window-1 single-slot one or a write-once window > 1 one");
  }
  if (spec && !call.is_prefill && T > states.MaxDecodeWindow()) Fail("T exceeds the state manager's window");
  if (spec && states.KeyHeads() != Hg_) Fail("the write-once state was sized for another key-head count");
  if (states.NumHeads() != H_ || states.ValueDim() != V_ || states.KeyDim() != K_ || states.ConvDim() != conv_dim_) {
    Fail("the state manager's geometry does not match this layer");
  }
  const int Hi = static_cast<int>(H_), Hgi = static_cast<int>(Hg_), Ki = static_cast<int>(K_),
            Vi = static_cast<int>(V_);
  const float scale = 1.0f / std::sqrt(static_cast<float>(K_));
  const int32_t slot = states.SlotForSeq(0);
  const bool batched = call.num_seqs > 0;
  if (batched) {
    if (call.is_prefill || call.num_seqs != T || call.batch_cu == nullptr || call.batch_cache_idx == nullptr ||
        call.batch_sidx == nullptr || spec || states.WriteOnce() || states.MaxDecodeWindow() != 1) {
      Fail("a batched call is a plain decode: T == num_seqs rows of one token, a window-1 state manager, the three batch arrays set");
    }
  }

  // Prefill: the w4a16 projections launch up to 256 rows per GEMM (one cast + one launch per 256 rows, not per 64).
  ScopedW4a16WideRows wide(call.is_prefill && T > 64 && !Legacy() ? 1024 : 0);
  // ---- projections ------------------------------------------------------------------------------------------------
  // decode: [qkv | z] and [a | b] as one GEMV each, at the split-K the separate launches pick (bit-identical)
  // Task 3: qkv + z share one activation quant when both take the w4a4 decode path (same x, one
  // quant_act + two GEMMs via ApplyLinearW4a4Pair, which falls back to the two separate projections
  // itself when the pair is not a w4a4 decode pair). Either way both projections are done here, so
  // the later separate z projection is skipped.
  const bool fuse_qkvz = T == 1 && !call.is_prefill && qkvz_.N > 0;
  const bool fuse_ab = T == 1 && !call.is_prefill && ab_w_.size() > 0;
  // R4DX_Q4_W4A4_PAIR=0 keeps the two separate in_proj projections (in-session A/B escape hatch).
  static const bool pair_off = [] {
    const char* e = std::getenv("R4DX_Q4_W4A4_PAIR");
    return e != nullptr && e[0] == '0';
  }();
  const bool pair_qkvz = !pair_off && !fuse_qkvz && T >= 1 && T < 128;
  uint16_t* z_pair = pair_qkvz ? arena.Alloc<uint16_t>(static_cast<size_t>(T * value_dim_)) : nullptr;
  uint16_t* mixed_qkv = arena.Alloc<uint16_t>(static_cast<size_t>(T * (conv_dim_ + (fuse_qkvz ? value_dim_ : 0))));
  if (fuse_qkvz && qkvz_.layout == Layout::kW8a16) {
    const LinearTuning tq = PickTuning(Layout::kW8a16, conv_dim_, hidden_, 1, qkvz_.w8a16_group);
    r4dx_gemm_w8a16_nt_m64(reinterpret_cast<int64_t>(x), reinterpret_cast<int64_t>(qkvz_.w8_wq.data()),
                           reinterpret_cast<int64_t>(qkvz_.w8_ws.data()), reinterpret_cast<int64_t>(mixed_qkv), 1,
                           static_cast<int>(hidden_), static_cast<int>(qkvz_.N), qkvz_.w8a16_group, tq.WV, tq.SK, tq.MB,
                           tq.NPW, tq.NT, reinterpret_cast<int64_t>(s));
  } else if (fuse_qkvz) {
    const LinearTuning tq = PickTuning(Layout::kMxfp8, conv_dim_, hidden_, 1), tz = PickTuning(Layout::kMxfp8, value_dim_, hidden_, 1);
    if (tq.SK != tz.SK) Fail("in_proj_qkv / in_proj_z decode tunings split K differently; set R4DX_Q4_GDN_FUSE=0");
    r4dx_gemm_mxfp8_nt(reinterpret_cast<int64_t>(x), reinterpret_cast<int64_t>(qkvz_.mx_wq.data()),
                       reinterpret_cast<int64_t>(qkvz_.mx_ws.data()), reinterpret_cast<int64_t>(mixed_qkv), 1,
                       static_cast<int>(hidden_), static_cast<int>(qkvz_.N), tq.WV, tq.SK, tq.MB, tq.NPW, tq.NT,
                       reinterpret_cast<int64_t>(s));
  } else if (pair_qkvz) {
    ApplyLinearW4a4Pair(s, arena, *w_.in_proj_qkv, *w_.in_proj_z, x, mixed_qkv, z_pair, T);
  } else {
    qwen4moe::ApplyBf16Linear(s, arena, *w_.in_proj_qkv, x, mixed_qkv, T);
  }
  if (call.mark != nullptr) (*call.mark)("gdn.qkv");
  // in_proj_a / in_proj_b: plain bf16 GEMMs, <= 64 rows per launch, the 27B layer's own WV 4 / SK 4 / MB 1 (its
  // non-merged path, gdn_layer.cpp: a feeds conv_prep's `a`, b its `b`).
  uint16_t* a_buf = arena.Alloc<uint16_t>(static_cast<size_t>(T * H_));
  uint16_t* b_buf = arena.Alloc<uint16_t>(static_cast<size_t>(T * H_));
  if (fuse_ab) {  // a and b rows of the one decode row are adjacent in the stacked output
    a_buf = arena.Alloc<uint16_t>(static_cast<size_t>(2 * H_));
    core::r4d::GemmBf16NtM64(x, ab_w_.data(), a_buf, 1, static_cast<int>(hidden_), static_cast<int>(2 * H_), 4, 4, 1, s);
    b_buf = a_buf + H_;
  }
  // Prefill (wide): ONE launch per GEMM over all T rows (the kernel is row-independent: the same bytes as the 64-row loop).
  const int64_t ab_step = (call.is_prefill && T > 64 && !Legacy()) ? std::min<int64_t>(T, 1024) : 64;
  for (int64_t m0 = 0; !fuse_ab && m0 < T; m0 += ab_step) {
    const int m = static_cast<int>(std::min<int64_t>(ab_step, T - m0));
    core::r4d::GemmBf16NtM64(x + m0 * hidden_, w_.in_proj_a, a_buf + m0 * H_, m, static_cast<int>(hidden_),
                             Hi, 4, 4, 1, s);
    core::r4d::GemmBf16NtM64(x + m0 * hidden_, w_.in_proj_b, b_buf + m0 * H_, m, static_cast<int>(hidden_),
                             Hi, 4, 4, 1, s);
  }
  if (call.mark != nullptr) (*call.mark)("gdn.ab");
  uint16_t* z_buf =
      fuse_qkvz ? mixed_qkv + conv_dim_
                : (pair_qkvz ? z_pair : arena.Alloc<uint16_t>(static_cast<size_t>(T * value_dim_)));
  if (!fuse_qkvz && !pair_qkvz) qwen4moe::ApplyBf16Linear(s, arena, *w_.in_proj_z, x, z_buf, T);

  if (call.mark != nullptr) (*call.mark)("gdn.z");
  // ---- the GDN core -----------------------------------------------------------------------------------------------
  const int32_t* cache_idx_dev = batched ? call.batch_cache_idx : control.CacheIdx(slot);
  uint16_t* q_buf = arena.Alloc<uint16_t>(static_cast<size_t>(T * Hg_ * K_));
  uint16_t* k_buf = arena.Alloc<uint16_t>(static_cast<size_t>(T * Hg_ * K_));
  uint16_t* v_buf = arena.Alloc<uint16_t>(static_cast<size_t>(T * H_ * V_));
  uint16_t* out_core = arena.Alloc<uint16_t>(static_cast<size_t>(T * value_dim_));  // gated norm output [T, H * V]

  if (call.is_prefill && !call.prefill_recurrent) {
    float* g_buf = arena.Alloc<float>(static_cast<size_t>(T * H_));
    float* beta_buf = arena.Alloc<float>(static_cast<size_t>(T * H_));
    int64_t slice = call.seq_slice == 0 ? SliceRows(T) : (call.seq_slice < 0 ? T : call.seq_slice);
    if (slice > T) slice = T;
    if (slice != T && slice != kScanChunk) Fail("seq_slice must be 0 (auto), -1 (the whole call) or 64");
    if (call.conv_prep != 1 && call.conv_prep != 2) Fail("conv_prep must be 1 or 2");
    const auto conv_prep = call.conv_prep == 2 ? &core::r4d::GdnConvPrep2 : &core::r4d::GdnConvPrep;
    // Auto slicing of a ragged T (> 64, not a whole number of chunks): the 64-aligned bulk as ONE call, then the short
    // remainder -- the same bytes as the consecutive 64-row calls (the whole-chunks case above relies on the same
    // contract), without a conv / kkt / scan / norm launch round per 64 rows (a prompt's tail chunk is almost never
    // aligned).
    const int64_t bulk = (call.seq_slice == 0 && slice == kScanChunk && T > kScanChunk) ? T - T % kScanChunk : 0;
    uint16_t* A_buf = arena.Alloc<uint16_t>(static_cast<size_t>(std::max(slice, bulk) * H_ * kScanChunk));
    float* h0 = states.RecurrentSlotPtr(slot);
    float* ht_scratch = arena.Alloc<float>(static_cast<size_t>(H_ * V_ * K_));
    uint16_t* o_core = arena.Alloc<uint16_t>(static_cast<size_t>(T * H_ * V_));

    for (int64_t r0 = 0; r0 < T;) {
      const int64_t step = (r0 == 0 && bulk > 0) ? bulk : slice;
      const int ts = static_cast<int>(std::min<int64_t>(step, T - r0));
      const int32_t* cu_dev = control.CuPair(ts);
      const uint8_t* has_init_dev = (call.has_init || r0 > 0) ? control.HasInitTrue() : nullptr;

      // conv_prep2 (default): the same bytes as conv_prep on a wider grid (r4d.h), what a wide 27B Model runs.
      conv_prep(mixed_qkv + r0 * conv_dim_, conv_dim_, w_.conv1d_weight, /*bias=*/nullptr,
                              states.ConvBase(), states.ConvSeqStride(), states.ConvDimStride(),
                              states.ConvTokStride(), cache_idx_dev, /*ci_stride=*/1, has_init_dev,
                              a_buf + r0 * H_, b_buf + r0 * H_, /*ab_stride=*/H_, /*ab_is_bf16=*/1, w_.A_log,
                              w_.dt_bias, q_buf + r0 * Hg_ * K_, k_buf + r0 * Hg_ * K_, v_buf + r0 * H_ * V_,
                              g_buf + r0 * H_, beta_buf + r0 * H_, cu_dev, /*N=*/1, ts, Hi, Hgi, Ki, Vi,
                              static_cast<int>(width_), kSoftplusThr, s);
      if (call.mark != nullptr) (*call.mark)("gdn.conv");
      core::r4d::GdnKktSolve(k_buf + r0 * Hg_ * K_, beta_buf + r0 * H_, g_buf + r0 * H_, A_buf, cu_dev, /*N=*/1, ts,
                             Hi, Hgi, Ki, static_cast<int>(kScanChunk), s);
      if (call.mark != nullptr) (*call.mark)("gdn.kkt");
      // The span-safe scan, not the 27B's: this checkpoint's gate A = e^A_log reaches 158, so a 64-row chunk's gate span reaches the
      // thousands (layer 0 of the real model: 6505), where the shipped scan's midpoint split zeroes the near-diagonal weights
      // (r4d_gdn_chunk_scan_stable_*.hip; tools/reference/qwen4moe/gdn_probe.py reproduces the failure and the fix on the CPU).
      core::r4d::GdnChunkScanStable(q_buf + r0 * Hg_ * K_, k_buf + r0 * Hg_ * K_, v_buf + r0 * H_ * V_, A_buf,
                                    g_buf + r0 * H_, beta_buf + r0 * H_, h0, o_core + r0 * H_ * V_, ht_scratch, cu_dev,
                                    /*N=*/1, Hi, Hgi, Ki, Vi, static_cast<int>(kScanChunk), scale, s);
      if (call.mark != nullptr) (*call.mark)("gdn.scan");
      // commit the scanned state into the slot (stream-ordered after the scan, before any later reader)
      R4DX_HIP_CHECK(hipMemcpyAsync(h0, ht_scratch, static_cast<size_t>(H_ * V_ * K_) * sizeof(float),
                                    hipMemcpyDeviceToDevice, s));
      if (call.mark != nullptr) (*call.mark)("gdn.commit");
      if (sigmoid_gate_) {
        const int rc = q4x_gdn_sigmoid_gated_rmsnorm_h128_bf16(
            o_core + r0 * H_ * V_, z_buf + r0 * value_dim_, w_.norm_weight, out_core + r0 * value_dim_,
            /*rows=*/static_cast<int64_t>(ts) * H_, /*xrow=*/V_, /*zrow=*/V_, /*orow=*/V_, Vi, eps_, s);
        if (rc != 0) {
          Fail(std::string("q4x_gdn_sigmoid_gated_rmsnorm_h128_bf16 failed: ") +
               hipGetErrorString(static_cast<hipError_t>(rc)));
        }
      } else {
        core::r4d::GdnGatedRmsNorm(o_core + r0 * H_ * V_, z_buf + r0 * value_dim_, w_.norm_weight,
                                   out_core + r0 * value_dim_, static_cast<int64_t>(ts) * H_, V_, V_, V_, Vi, eps_,
                                   kActSilu, s);
      }
      if (call.mark != nullptr) (*call.mark)("gdn.norm");
      r0 += ts;
    }
  } else if (batched) {
    // N sequences, one token each (docs/qwen4moe-batch.md): one conv_update and one recurrent_update launch over all of them, a
    // workgroup per sequence. cu = {0, 1, .., N}; every sequence reads and writes its own state slot (cache_idx == sidx).
    core::r4d::GdnConvUpdate(mixed_qkv, conv_dim_, w_.conv1d_weight, /*bias=*/nullptr, states.ConvBase(), states.ConvSeqStride(),
                             states.ConvDimStride(), states.ConvTokStride(), static_cast<int>(states.StateLenMax()),
                             cache_idx_dev, /*ci_stride=*/1, /*num_accepted=*/nullptr, q_buf, k_buf, v_buf, call.batch_cu,
                             /*N=*/static_cast<int>(call.num_seqs), Hi, Hgi, Ki, Vi, static_cast<int>(width_),
                             /*max_query_len=*/static_cast<int>(states.MaxDecodeWindow()), s);
    core::r4d::GdnRecurrentUpdate(q_buf, k_buf, v_buf, a_buf, b_buf, /*ab_stride=*/H_, /*ab_is_bf16=*/1, w_.A_log, w_.dt_bias,
                                  states.RecurrentBase(), states.RecurrentSlotStride(), states.RecurrentHeadStride(), out_core,
                                  call.batch_cu, call.batch_sidx, /*indices_stride=*/states.MaxDecodeWindow(),
                                  /*num_accepted=*/nullptr, z_buf, w_.norm_weight, eps_, sigmoid_gate_ ? kActSigmoid : kActSilu,
                                  /*N=*/static_cast<int>(call.num_seqs), Hi, Hgi, Ki, Vi, scale, kSoftplusThr, s);
  } else if (spec && !call.is_prefill) {
    // The speculative window (gdn_layer.cpp's decode / verify branch, same calls): ONE conv_update over the T rows reading its
    // history at the offset the previous window's acceptance left, then
    //   T == 1, nothing pending : the legacy recurrent kernel in place (a plain decode step, byte for byte);
    //   T == 1, pending         : replay the committed prefix of the last log in the seed load, run the row, store the state;
    //   T  > 1                  : log the rows (no state store), replaying the pending prefix first; the next ping-pong half
    //                             takes the log.
    // The window's rows are consecutive tokens of ONE sequence, so cu = {0, T}.
    const int64_t window = states.MaxDecodeWindow();
    const int32_t* cu_dev = control.CuPair(T);
    const int32_t* sidx_dev = control.SidxBase(slot, window);
    core::r4d::GdnConvUpdate(mixed_qkv, conv_dim_, w_.conv1d_weight, /*bias=*/nullptr, states.ConvBase(),
                             states.ConvSeqStride(), states.ConvDimStride(), states.ConvTokStride(),
                             static_cast<int>(states.StateLenMax()), cache_idx_dev, /*ci_stride=*/1, call.num_accepted,
                             q_buf, k_buf, v_buf, cu_dev, /*N=*/1, Hi, Hgi, Ki, Vi, static_cast<int>(width_),
                             /*max_query_len=*/static_cast<int>(window), s);
    const int act = sigmoid_gate_ ? kActSigmoid : kActSilu;
    if (T == 1 && call.gdn_pending == nullptr) {
      core::r4d::GdnRecurrentUpdate(q_buf, k_buf, v_buf, a_buf, b_buf, /*ab_stride=*/H_, /*ab_is_bf16=*/1, w_.A_log,
                                    w_.dt_bias, states.RecurrentBase(), states.RecurrentSlotStride(),
                                    states.RecurrentHeadStride(), out_core, cu_dev, sidx_dev,
                                    /*indices_stride=*/window, /*num_accepted=*/nullptr, z_buf, w_.norm_weight, eps_, act,
                                    /*N=*/1, Hi, Hgi, Ki, Vi, scale, kSoftplusThr, s);
    } else {
      const bool direct = (T == 1);
      const float* log_in = call.gdn_pending != nullptr ? states.LogIn() : nullptr;
      float* log_out = direct ? nullptr : states.LogOut();
      core::r4d::GdnRecurrentUpdateWo(q_buf, k_buf, v_buf, a_buf, b_buf, /*ab_stride=*/H_, /*ab_is_bf16=*/1, w_.A_log,
                                      w_.dt_bias, states.RecurrentBase(), states.RecurrentSlotStride(),
                                      states.RecurrentHeadStride(), out_core, cu_dev, sidx_dev, z_buf, w_.norm_weight, eps_,
                                      act, log_in, log_out, call.gdn_pending, static_cast<int>(window),
                                      direct ? R4D_GDN_WO_DIRECT : R4D_GDN_WO_LOG, /*N=*/1, Hi, Hgi, Ki, Vi, scale,
                                      kSoftplusThr, s);
      if (!direct) states.FlipParity();
    }
  } else {
    // One token per kernel pair, the decode kernels: a decode step (T == 1), or a prefill that must not take the chunked
    // scan (prefill_recurrent: the same arithmetic as feeding the rows to decode one by one, see Qwen4MoeGdnCall).
    const int32_t* cu_dev = control.CuPair(1);
    const int32_t* sidx_dev = control.SidxBase(slot, states.MaxDecodeWindow());
    for (int64_t r = 0; r < T; ++r) {
      core::r4d::GdnConvUpdate(mixed_qkv + r * conv_dim_, conv_dim_, w_.conv1d_weight, /*bias=*/nullptr,
                               states.ConvBase(), states.ConvSeqStride(), states.ConvDimStride(), states.ConvTokStride(),
                               static_cast<int>(states.StateLenMax()), cache_idx_dev, /*ci_stride=*/1,
                               /*num_accepted=*/nullptr, q_buf, k_buf, v_buf, cu_dev, /*N=*/1, Hi, Hgi, Ki, Vi,
                               static_cast<int>(width_), /*max_query_len=*/static_cast<int>(states.MaxDecodeWindow()), s);
      core::r4d::GdnRecurrentUpdate(q_buf, k_buf, v_buf, a_buf + r * H_, b_buf + r * H_, /*ab_stride=*/H_, /*ab_is_bf16=*/1,
                                    w_.A_log, w_.dt_bias, states.RecurrentBase(), states.RecurrentSlotStride(),
                                    states.RecurrentHeadStride(), out_core + r * value_dim_, cu_dev, sidx_dev,
                                    /*indices_stride=*/states.MaxDecodeWindow(), /*num_accepted=*/nullptr,
                                    z_buf + r * value_dim_, w_.norm_weight, eps_, sigmoid_gate_ ? kActSigmoid : kActSilu,
                                    /*N=*/1, Hi, Hgi, Ki, Vi, scale, kSoftplusThr, s);
    }
  }

  if (call.mark != nullptr) (*call.mark)("gdn.misc");
  // ---- out_proj ---------------------------------------------------------------------------------------------------
  // temporal weight loads: out_proj is the first weight stream after the recurrent update left the new state dirty in
  // the L2 (gdn_layer.cpp, docs/trellis-kernel.md 10.6); ApplyBf16Linear has no such flag, so a trellis out_proj takes
  // ApplyLinear directly.
  if (w_.out_proj->layout == Layout::kTrellis) {
    ApplyLinear(s, arena, *w_.out_proj, out_core, out, T, /*pre=*/nullptr, /*temporal_weight_loads=*/true);
  } else {
    qwen4moe::ApplyBf16Linear(s, arena, *w_.out_proj, out_core, out, T);
  }
  if (call.mark != nullptr) (*call.mark)("gdn.out");
}

}  // namespace r4dx::model
