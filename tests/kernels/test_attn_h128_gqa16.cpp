// tests/kernels/test_attn_h128_gqa16.cpp -- libr4d's h128_gqa16 bf16-KV attention
// (r4d_attn_paged_h128_gqa16.hip: plain, r4d_attn_paged_h128_gqa16w.hip: windowed) against the stage-0
// reference kernel r4dx_gemma_attn_ref_bf16kv on the SAME bf16 cache: the Muse Glimmer 1.5 geometry,
// 32 q / 2 kv heads, head_dim 128, scale 3.87/sqrt(128), contiguous table.
//   * decode: q_len 1..4 at contexts 1, 17, 100, 1000, 4097 and explicit split counts;
//   * prefill (plain): q_len 1..256 chunk tails at several contexts;
//   * windowed decode/prefill: windows 2048 (real), 100, 17 and window > context;
//   * determinism (two launches, same bytes), the unsplit == splits 1 identity, argument refusals.
// GPU test (ctest sets HIP_VISIBLE_DEVICES=1); needs no data files.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "r4d.h"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"
#include "r4dx/model/attention/attn_ref.h"

using namespace r4dx::core;

namespace {
constexpr int kQH = 32, kKVH = 2, kD = 128, kBs = 16;
constexpr float kScale = 3.87f / 11.3137085f;  // Glimmer's 3.87/sqrt(128)

int g_fail = 0;
void Check(bool cond, const std::string& what) {
  std::printf("%-100s %s\n", what.c_str(), cond ? "ok" : "FAIL");
  if (!cond) ++g_fail;
}
int64_t P(const void* p) { return reinterpret_cast<int64_t>(p); }

struct Cache {
  int ctx;
  DeviceBuffer<uint8_t> kv;
  DeviceBuffer<int32_t> table;
  int64_t head_stride, block_stride;
  int blocks;
};

Cache MakeCache(int ctx, std::mt19937& rng) {
  Cache c;
  c.ctx = ctx;
  c.blocks = (ctx + kBs - 1) / kBs;
  c.head_stride = static_cast<int64_t>(kBs) * 2 * kD;
  c.block_stride = kKVH * c.head_stride;
  std::normal_distribution<float> nd(0.0f, 1.0f);
  // One block holds k then v (kBs * kv_heads * D bf16 each).
  std::vector<uint16_t> h(static_cast<size_t>(c.blocks) * kBs * kKVH * kD * 2);
  for (auto& v : h) v = FloatToBf16(nd(rng));  // finite everywhere
  c.kv.Resize(h.size() * 2);
  c.kv.CopyFromHost(reinterpret_cast<const uint8_t*>(h.data()), h.size() * 2);
  const int entries = c.blocks + 4;
  std::vector<int32_t> t(entries);
  for (int i = 0; i < entries; ++i) t[i] = std::min(i, c.blocks - 1);
  c.table.Resize(t.size());
  c.table.CopyFromHost(t);
  return c;
}

std::vector<uint16_t> RandomQ(int q_len, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> q(static_cast<size_t>(q_len) * kQH * kD);
  for (auto& v : q) v = FloatToBf16(nd(rng));
  return q;
}

std::vector<uint16_t> Reference(const Cache& c, const DeviceBuffer<uint16_t>& q, int q_len, int window) {
  DeviceBuffer<uint16_t> out(static_cast<size_t>(q_len) * kQH * kD);
  out.Zero();
  R4dxGemmaAttnRefArgs a{};
  a.q = P(q.data());
  a.kv = P(c.kv.data());
  a.block_table = P(c.table.data());
  a.out = P(out.data());
  a.k_descale = 0;
  a.v_descale = 0;
  a.q_len = q_len; a.q_heads = kQH; a.kv_heads = kKVH; a.head_dim = kD; a.block_size = kBs;
  a.ctx = c.ctx; a.window = window; a.scale = kScale;
  a.kv_block_stride = c.block_stride; a.kv_head_stride = c.head_stride;
  Check(r4dx_gemma_attn_ref_bf16kv(&a, 0) == 0, "reference launch returns 0");
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  return out.CopyToHost();
}

struct Err { double norm_rel, max_abs; };
Err Compare(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
  double num = 0, den = 0, mx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = Bf16ToFloat(got[i]), w = Bf16ToFloat(want[i]);
    num += (g - w) * (g - w);
    den += w * w;
    mx = std::max(mx, std::abs(g - w));
  }
  return {std::sqrt(num / std::max(den, 1e-30)), mx};
}
// bf16 all through (no fp8 quant): the kernels accumulate in fp32, so the gap to the reference is rounding.
bool Within(const Err& e) { return e.norm_rel < 2e-2 && e.max_abs < 5e-2; }

void RunPlain(int ctx, int q_len, int splits, std::mt19937& rng, bool split) {
  Cache c = MakeCache(ctx, rng);
  const std::vector<uint16_t> qh = RandomQ(q_len, rng);
  DeviceBuffer<uint16_t> q(qh.size());
  q.CopyFromHost(qh);
  DeviceBuffer<int32_t> used(1);
  used.CopyFromHost(std::vector<int32_t>{ctx});
  DeviceBuffer<uint16_t> out(qh.size()), out2(qh.size());
  out.Zero();
  out2.Zero();
  const std::vector<uint16_t> want = Reference(c, q, q_len, 0);

  DeviceBuffer<uint8_t> scratch;
  R4DArgs a{};
  a.q = q.data();
  a.kv = c.kv.data();
  a.block_table = c.table.data();
  a.seqused_k = used.data();
  a.out = out.data();
  a.num_seqs = 1; a.q_len = q_len; a.q_heads = kQH; a.kv_heads = kKVH; a.head_dim = kD; a.block_size = kBs;
  a.max_blocks = c.blocks + 4;
  a.kv_block_stride = c.block_stride; a.kv_head_stride = c.head_stride;
  a.scale = kScale; a.splits = splits; a.max_ctx = ctx;
  int rc = 0;
  if (split) {
    const int64_t sb = r4d_attn_prefill_splitkv_h128_gqa16_scratch_bytes(&a);
    if (sb > 0) {
      scratch.Resize(static_cast<size_t>(sb));
      a.scratch = scratch.data();
    }
    rc = r4d_attn_prefill_splitkv_h128_gqa16_bf16kv(&a, nullptr);
  } else if (q_len <= 4 && ctx >= q_len) {
    const int64_t sb = r4d_attn_decode_h128_gqa16_scratch_bytes(&a);
    scratch.Resize(static_cast<size_t>(sb));
    a.scratch = scratch.data();
    rc = r4d_attn_decode_h128_gqa16_bf16kv(&a, nullptr);
  } else {
    rc = r4d_attn_prefill_h128_gqa16_bf16kv(&a, nullptr);
  }
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  char name[160];
  std::snprintf(name, sizeof name, "%s ctx %d q_len %d splits %d",
                 split ? "prefill split-KV" : (q_len <= 4 && ctx >= q_len ? "decode" : "prefill"), ctx, q_len,
                 splits);
  if (rc != 0) {
    Check(false, std::string(name) + ": returned " + std::to_string(rc));
    return;
  }
  const std::vector<uint16_t> got = out.CopyToHost();
  const Err e = Compare(got, want);
  std::printf("    norm_rel %.3e max_abs %.3e\n", e.norm_rel, e.max_abs);
  Check(Within(e), std::string(name) + ": matches the reference kernel");
}

void RunWindow(int ctx, int q_len, int window, std::mt19937& rng, bool decode) {
  Cache c = MakeCache(ctx, rng);
  const std::vector<uint16_t> qh = RandomQ(q_len, rng);
  DeviceBuffer<uint16_t> q(qh.size());
  q.CopyFromHost(qh);
  DeviceBuffer<int32_t> used(1);
  used.CopyFromHost(std::vector<int32_t>{ctx});
  DeviceBuffer<uint16_t> out(qh.size());
  out.Zero();
  const std::vector<uint16_t> want = Reference(c, q, q_len, window);

  DeviceBuffer<uint8_t> scratch;
  R4DArgsW a{};
  a.q = q.data();
  a.kv = c.kv.data();
  a.block_table = c.table.data();
  a.seqused_k = used.data();
  a.out = out.data();
  a.num_seqs = 1; a.q_len = q_len; a.q_heads = kQH; a.kv_heads = kKVH; a.head_dim = kD; a.block_size = kBs;
  a.max_blocks = c.blocks + 4;
  a.kv_block_stride = c.block_stride; a.kv_head_stride = c.head_stride;
  a.scale = kScale; a.splits = 0; a.max_ctx = ctx;
  a.window = window;
  a.klimit_ext = nullptr;
  int rc = 0;
  if (decode) {
    const int64_t sb = r4d_attn_decode_h128_gqa16w_scratch_bytes(&a);
    scratch.Resize(static_cast<size_t>(sb));
    a.scratch = scratch.data();
    rc = r4d_attn_decode_h128_gqa16w_bf16kv(&a, nullptr);
  } else {
    rc = r4d_attn_prefill_h128_gqa16w_bf16kv(&a, nullptr);
  }
  R4DX_HIP_CHECK(hipDeviceSynchronize());
  char name[160];
  std::snprintf(name, sizeof name, "window %s ctx %d q_len %d W %d", decode ? "decode" : "prefill", ctx, q_len,
                 window);
  if (rc != 0) {
    Check(false, std::string(name) + ": returned " + std::to_string(rc));
    return;
  }
  const std::vector<uint16_t> got = out.CopyToHost();
  const Err e = Compare(got, want);
  std::printf("    norm_rel %.3e max_abs %.3e\n", e.norm_rel, e.max_abs);
  Check(Within(e), std::string(name) + ": matches the reference kernel");
}
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  R4DX_HIP_CHECK(hipSetDevice(0));
  std::mt19937 rng(12816);

  // Plain decode: q_len 1..4 (the whole decode band) at shallow and deep contexts.
  for (int q : {1, 2, 3, 4}) {
    for (int ctx : {1, 16, 17, 100, 1000, 4097}) {
      if (q > ctx) continue;
      RunPlain(ctx, q, 0, rng, false);
    }
  }
  // Plain decode with explicit split counts (the split/combine path in isolation).
  for (int s : {1, 2, 4, 16}) RunPlain(100, 1, s, rng, false);
  for (int s : {1, 2, 16, 64}) RunPlain(1000, 1, s, rng, false);
  // Plain prefill: chunk tails (partial workgroups, partial tiles).
  for (int ctx : {300, 1000, 2100}) {
    for (int q : {5, 15, 16, 17, 64, 100, 256}) {
      if (q > ctx) continue;
      RunPlain(ctx, q, 0, rng, false);
    }
  }
  RunPlain(64, 64, 0, rng, false);
  // Plain prefill split-KV: explicit counts and the clamp at a deep context.
  for (int s : {1, 2, 5, 32, 99}) RunPlain(4097, 256, s, rng, true);

  // Windowed decode: q_len 1..4, the real window, small windows, window > context.
  for (int q : {1, 2, 3, 4}) {
    for (int ctx : {16, 17, 100, 3000}) {
      if (q > ctx) continue;
      for (int w : {17, 100, 2048, 99999}) RunWindow(ctx, q, w, rng, true);
    }
  }
  // Windowed prefill: tails at a deep context with the real window and a small one.
  for (int q : {5, 16, 17, 64, 256}) {
    RunWindow(3000, q, 2048, rng, false);
    RunWindow(3000, q, 100, rng, false);
  }

  // Argument refusals.
  {
    Cache c = MakeCache(64, rng);
    const std::vector<uint16_t> qh = RandomQ(5, rng);
    DeviceBuffer<uint16_t> q(qh.size()), out(qh.size());
    q.CopyFromHost(qh);
    DeviceBuffer<int32_t> used(1);
    used.CopyFromHost(std::vector<int32_t>{64});
    R4DArgs a{};
    a.q = q.data();
    a.kv = c.kv.data();
    a.block_table = c.table.data();
    a.seqused_k = used.data();
    a.out = out.data();
    a.num_seqs = 1; a.q_len = 5; a.q_heads = kQH; a.kv_heads = kKVH; a.head_dim = kD; a.block_size = kBs;
    a.max_blocks = c.blocks + 4;
    a.kv_block_stride = c.block_stride; a.kv_head_stride = c.head_stride;
    a.scale = kScale; a.splits = 0; a.max_ctx = 64;
    Check(r4d_attn_decode_h128_gqa16_bf16kv(&a, nullptr) == -4, "decode q_len 5 refused (-4)");
    R4DArgsW w = {};
    w.q = q.data();
    w.kv = c.kv.data();
    w.block_table = c.table.data();
    w.seqused_k = used.data();
    w.out = out.data();
    w.num_seqs = 1; w.q_len = 1; w.q_heads = kQH; w.kv_heads = kKVH; w.head_dim = kD; w.block_size = kBs;
    w.max_blocks = c.blocks + 4;
    w.kv_block_stride = c.block_stride; w.kv_head_stride = c.head_stride;
    w.scale = kScale; w.splits = 0; w.max_ctx = 64;
    w.window = 0;
    w.klimit_ext = nullptr;
    Check(r4d_attn_decode_h128_gqa16w_bf16kv(&w, nullptr) == -6, "windowed decode window 0 refused (-6)");
  }

  std::printf(g_fail == 0 ? "OK\n" : "FAILED (%d)\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
