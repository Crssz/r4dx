#include "linear.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "debug_probe.h"
#include "lt_gemm.h"
#include "fake_quant_w.h"  // R4DX_FAKEQ_W (docs/int8-prefill.md)
#include "kernels/model_kernels.h"
#include "prefill_int8.h"  // R4DX_PREFILL_INT8_FUSEDQ's parser
#include "r4d.h"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"
#include "r4dx/kernels/kernels.h"
#include "r4dx/kernels/mxfp8_gemm.h"
#include "r4dx/kernels/iqr_gemm.h"  // r4dx_iqr_rot128_bf16 (QuantLinear::rot128)

namespace r4dx::model {

namespace {

bool Mxfp8GemmFp8Enabled() {
  static const bool kEnabled = []() {
    auto parse = [](const char* name, int& out) -> bool {
      const char* v = std::getenv(name);
      if (v == nullptr || *v == '\0') return false;
      out = !(std::string(v) == "0" || std::string(v) == "false" || std::string(v) == "off");
      return true;
    };
    int val = 0;
    if (parse("R4DX_INK_GEMM_FP8", val)) return val != 0;
    if (parse("R4DX_INK_FP8_PREFILL", val)) return val != 0;
    return false;
  }();
  return kEnabled;
}

constexpr int64_t kMaxChunkM = 64;

// Rows per M tile of every r4d_gemm_*_nt_m64 kernel. Each output element is summed in an order set
// by SK alone -- the groups of one K slice in order, then the SK slices in a fixed order -- so a row's
// result does not depend on WV/MB/NPW/NT or on the other rows of the launch, but it DOES depend on
// SK: a different split adds the same partial products in a different order and can round
// differently. The measured table picks its SK per M-band, and its M=1 and M=4/M=8 picks differ for
// most shapes, which made every row of a speculative verify window (M = k+1) differ in its last bits
// from the single-row decode (M=1) row for the same context -- and a sampled round then emitted a
// different token whenever a draw landed between two near-tied candidates (docs/mtp.md, "Sampled
// rounds are bit-exact"). A chunk of at most kRowTile rows is a single row tile, so ResolveTuning
// gives all of them the M=1 band's WV/SK/MB/NPW. Only NT (a cache hint on the weight loads, which
// changes no arithmetic) differs for M=2..16 at w4a16: NT=0 there, because the M=1 band's NT=1 was
// the slower choice once the verify window's rows are distinct -- measured on qwen38-27b-v6.r4dx,
// one VerifyWindow at position 60, mean of two runs: 8 rows 32.12 ms with the old per-band table,
// 32.72 ms with the M=1 tuning as is, 32.27 ms with it and NT=0; 4 rows 30.00 / 30.12 / 29.83 ms.
constexpr int64_t kRowTile = 16;

// Hand-derived fallback, legal for every (layout,N,K) shape this model has (used only when
// gemm_tuning_table.inc has no row for the requested shape -- see PickTuning below and linear.h's
// comment). Every quantized GEMM family this model calls needs K divisible by SK*group() (bf16:
// group 16, w4a16: 64) and N divisible by
// 16. This model's only K values are hidden_size=5120, intermediate_size=17408, and
// value_dim=6144 (attn.o's K = num_heads*head_dim = 6144 too) -- all three are multiples of 512
// (5120/512=10, 17408/512=34, 6144/512=12), which clears the tightest of the group requirements
// (SK=4 * group=64 = 256) with room to spare, so SK=4 clears every layout at once. The fallback
// requires K % 256 (SK=4 * 64, the tightest kernel rule; Gemma 4's K=3840 = 15 * 256 is not a
// multiple of 512 -- docs/gemma4-plan.md 3.7). SK stays 4 at every legal K, so every Qwen shape
// (all K % 512 == 0) gets exactly the pick it always did. WV=4/SK=4 keeps the block at 512
// threads (WV*SK*32, under the 1024 cap every kernel enforces) and the LDS reduction buffer at 16
// KiB (under the 64 KiB cap); MB=1
// and NPW=1 are the simplest legal choice for every kernel (MB in 1..4, NPW in {1,4} for w4a16) and NT=1 takes the non-temporal weight-load path
// r4d_gemm_w4a16_nt_m64.hip's own comment recommends for a weight that is read once per step and
// never reused.
//
// quant2 Q3 (docs/quant2.md section 5.1): this is also the tuning of every w4a16 linear at a
// per-tensor group the table has no row for. The kernel's rule at group g is K % (SK * max(g, 64))
// -- a split must start on a 64-K packed block, which a group of 32 does not guarantee -- so SK=4
// needs K % 256 at g32 and g64: the K % 256 check below covers both.
// `w4a16_group` is the EFFECTIVE group (EffectiveW4a16Group); the explicit check only keeps a future
// edit of SK from quietly breaking the per-tensor groups.
//
// Trellis (docs/trellis-kernel.md 4.4) has its own, M-aware rule, since a split 128-column group
// needs every row tile in one block (a prefill chunk under the M <= 16 rule would throw):
//   M <= 16 (only ever asked at M = 1: ResolveTuning maps the whole row tile there): 128-wide
//     blocks (WV 4, NP 1), SK 2, MT 1, U 2, NT 1, and SKG = clamp(128 / (N/128), 1, 4) rounded down
//     to a power of two, halved until (K/16) % (SK*SKG*U) == 0 -- a cross-block split for the
//     narrow shapes, so the grid is not 8 blocks wide (4.3);
//   M > 16: SKG 1, MT = min(4, ceil(M/16)), the same block, NT 0 -- never split.
// Legal for every K and N that are multiples of 128 (the loader's rule) and every part boundary
// that is (Wc = 128 divides it).
// W8A16 (docs/w8a16.md 4.5) has its own branch, because the generic K % 256 rule is wrong for it (a
// split must start on a group of 64 or 128, and the LFM2 K values 1536 / 11776 are not SK=4 * 128 ...
// multiples at every SK): `variant` is the group.
//   SK = the largest of {8, 4, 2, 1} with K % (SK * G) == 0, WV*SK*32 <= 1024 threads and the block's
//        LDS reduction WV*NPW*SK KiB <= 64 (the kernel's cap; the design text names only the first two,
//        but at NPW 4 and WV 4 an SK of 8 would be 128 KiB);
//   WV = 1 when N/16 < 512 (the expert linears: N 3072 / 2048 would otherwise launch 32-48 blocks), else 4;
//   M <= 16: MB 1, NPW 1, NT 1 (only ever asked at M = 1: ResolveTuning maps the row tile there);
//   M > 16: MB = min(4, ceil(M/16)), NPW 4, NT 0.
// Starting points (UNVERIFIED), replaced by measured rows (gemm_tuning_table_w8a16.inc).
LinearTuning W8a16FallbackTuning(int64_t N, int64_t K, int64_t M, int group) {
  if (N <= 0 || N % 16 != 0 || K <= 0 || group <= 0 || K % group != 0) {
    throw std::runtime_error("r4dx::model::PickTuning: w8a16 [" + std::to_string(N) + ", " + std::to_string(K) +
                             "] at group " + std::to_string(group) +
                             " is not legal (N % 16, K % group)");
  }
  LinearTuning t{/*WV=*/(N / 16 < 512) ? 1 : 4, /*SK=*/1, /*MB=*/1, /*NPW=*/1, /*NT=*/1};
  if (M > kRowTile) {
    t.MB = static_cast<int>(std::min<int64_t>(4, (M + 15) / 16));
    t.NPW = 4;
    t.NT = 0;
  }
  for (int sk : {8, 4, 2, 1}) {
    if (K % (static_cast<int64_t>(sk) * group) == 0 && t.WV * sk * 32 <= 1024 && t.WV * t.NPW * sk <= 64) {
      t.SK = sk;
      break;
    }
  }
  return t;
}

// The w8a16 kernel's legality rules for a tuning row (r4dx_gemm_w8a16_nt_m64's own checks, mirrored so a
// regenerated .inc row the kernel would reject is skipped rather than thrown mid-request).
bool W8a16RowFits(int64_t K, int group, const LinearTuning& t) {
  if (t.WV < 1 || t.SK < 1 || t.MB < 1 || t.MB > 4 || (t.NPW != 1 && t.NPW != 4)) return false;
  if (t.WV * t.SK * 32 > 1024 || t.WV * t.NPW * t.SK > 64) return false;
  return group > 0 && K % (static_cast<int64_t>(t.SK) * group) == 0;
}

// MXFP8 (docs/inkling2-plan.md 4.1): W8a16FallbackTuning's rule at the fixed group of 32 (a split starts on a 32-K
// group): SK the largest of {8, 4, 2, 1} with K % (SK * 32) == 0 inside the thread and LDS caps; WV 1 below 512 row
// tiles, else 4; M <= 16: MB 1, NPW 1, NT 1; M > 16: MB min(4, ceil(M / 16)), NPW 4, NT 0. ApplyLinear asks with the
// chunk's M capped at 64 (the cache key holds 8 bits of M); the M > 16 pick is the same for every M up to 256.
// Starting points (UNVERIFIED), replaced by measured rows (gemm_tuning_table_mxfp8.inc).
LinearTuning Mxfp8FallbackTuning(int64_t N, int64_t K, int64_t M) {
  return W8a16FallbackTuning(N, K, M, 32);
}

// r4dx_gemm_mxfp8_nt's legality rules for a tuning row (group 32).
bool Mxfp8RowFits(int64_t K, const LinearTuning& t) { return W8a16RowFits(K, 32, t); }

LinearTuning FallbackTuning(Layout layout, int64_t N, int64_t K, int64_t M, int variant) {
  if (layout == Layout::kW8a16) return W8a16FallbackTuning(N, K, M, variant);
  if (layout == Layout::kMxfp8) return Mxfp8FallbackTuning(N, K, M);
  if (layout == Layout::kW4a4) {
    // w4a4: the kernel's own knobs are (skw, skg) -- SK carries skw, SKG the K split across the
    // grid (no w4a4 tuning table exists yet, so this fallback is the whole policy). skw defaults
    // to the largest of {8, 4, 2} dividing K / 32 and leaving at least U = 4 K=32 blocks per
    // slice (the M = 256 launch's step; the M = 128 launch needs 2, so 4 covers both); skg
    // defaults to 1. WV / MB / NPW / NT are the kernel's own workgroup shape and never read.
    if (K <= 0 || N <= 0 || K % 128 != 0 || N % 128 != 0) {
      throw std::runtime_error("r4dx::model::PickTuning: w4a4 [" + std::to_string(N) + ", " +
                               std::to_string(K) + "] is not whole 128-blocks");
    }
    // Measured default (12,636-tok prefill medians, alternating A/B, same session): SKW 4 over 8
    // is +2.8% (4535 vs 4413 tok/s), SKG 2 x SKW 4 is +3.1% (4510 vs 4372) -- the narrower slice
    // halves the block to 16 waves and 32 KiB LDS (2 resident blocks per CU instead of 1 at
    // SKW 8's 64 KiB), and the K split doubles the grid for narrow linears. So skw is the
    // largest of {4, 2} (never 8) and skg prefers 2, each halved only until the kernel's own
    // check holds ((K / 32) % (skw * skg) == 0 with at least U = 4 K=32 blocks per slice -- U
    // is 4 at M = 256, 2 at M = 128, so 4 covers both launches). Small-K linears keep their old
    // pick exactly: K = 512 (K / 32 = 16, the experts-as-dense down linears) stays (skw 4,
    // skg 1, since 16 / 8 < 4), K = 256 (hc low-rank) stays (2, 1), K = 640 stays (4, 1) --
    // only shapes the old rule gave skw 8 (K / 32 >= 32) change, to (4, 2).
    int skw = 4;
    while (skw > 2 && ((K / 32) % skw != 0 || (K / 32) / skw < 4)) skw >>= 1;
    if (skw == 1 || (K / 32) % skw != 0 || (K / 32) / skw < 4) {
      throw std::runtime_error("r4dx::model::PickTuning: w4a4 K=" + std::to_string(K) +
                               " has no legal skw (K / 32 = " + std::to_string(K / 32) +
                               " divisible by 2 or 4 with at least 4 K=32 blocks per slice)");
    }
    int skg = 2;
    while (skg > 1 && ((K / 32) % (skw * skg) != 0 || (K / 32) / (skw * skg) < 4)) skg >>= 1;
    // R4DX_W4A4_SKW / R4DX_W4A4_SKG (the prefill sweep tool and a user knob): each names one of
    // the kernel's legal sets (skw {2, 4, 8}, skg {1, 2, 4, 8}). An unset, unparsable or
    // out-of-set value is ignored (that knob keeps its default), never a crash; a pair that
    // fails the kernel's own check ((K / 32) % (skw * skg) == 0 with at least U = 4 K=32 blocks
    // per slice) is ignored as a whole (both defaults kept).
    const auto parse_knob = [](const char* name, const int* legal, int n) {
      const char* e = std::getenv(name);
      if (e == nullptr || *e == '\0') return 0;
      char* end = nullptr;
      const long v = std::strtol(e, &end, 10);
      if (end == e || *end != '\0') return 0;
      for (int i = 0; i < n; ++i) {
        if (v == legal[i]) return static_cast<int>(v);
      }
      return 0;
    };
    static const int kSkwLegal[] = {2, 4, 8};
    static const int kSkgLegal[] = {1, 2, 4, 8};
    if (const int env_skw = parse_knob("R4DX_W4A4_SKW", kSkwLegal, 3)) skw = env_skw;
    if (const int env_skg = parse_knob("R4DX_W4A4_SKG", kSkgLegal, 4)) skg = env_skg;
    if ((K / 32) % (skw * skg) != 0 || (K / 32) / (skw * skg) < 4) {
      // The requested pair fails the kernel's check: ignore it as a whole (both defaults kept).
      skw = 4;
      while (skw > 2 && ((K / 32) % skw != 0 || (K / 32) / skw < 4)) skw >>= 1;
      skg = 2;
      while (skg > 1 && ((K / 32) % (skw * skg) != 0 || (K / 32) / (skw * skg) < 4)) skg >>= 1;
    }
    LinearTuning t{/*WV=*/1, /*SK=*/skw, /*MB=*/1, /*NPW=*/1, /*NT=*/1};
    t.SKG = skg;
    return t;
  }
  if (layout == Layout::kTrellis) {
    if (K <= 0 || N <= 0 || K % 128 != 0 || N % 128 != 0) {
      throw std::runtime_error("r4dx::model::PickTuning: trellis [" + std::to_string(N) + ", " +
                               std::to_string(K) + "] is not whole 128-blocks");
    }
    LinearTuning t{/*WV=*/4, /*SK=*/2, /*MB=*/1, /*NPW=*/1, /*NT=*/1};
    t.U = 2;
    if (M > kRowTile) {
      t.SKG = 1;
      t.MB = static_cast<int>(std::min<int64_t>(4, (M + 15) / 16));
      t.NT = 0;
      return t;
    }
    int skg = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(4, 128 / (N / 128))));
    int pow2 = 1;
    while (pow2 * 2 <= skg) pow2 *= 2;
    skg = pow2;
    while (skg > 1 && (K / 16) % (t.SK * skg * t.U) != 0) skg /= 2;
    t.SKG = skg;
    return t;
  }
  const int w4a16_group = variant;
  // SK = 4 wherever K % 256 == 0 (every Qwen and Gemma shape: their picks are unchanged); a K that is
  // only a whole number of 128 / 64-K blocks (qwen4_moe's expert down, K = 640) takes SK = 2 / 1, the
  // largest split the kernels' K % (SK * 64) rule allows. Anything else still throws.
  if (K <= 0 || K % 64 != 0) {
    throw std::runtime_error("r4dx::model::PickTuning: K=" + std::to_string(K) +
                              " is not a multiple of 64 (SK=1 * 64, the fallback's rule) -- this "
                              "model shape was not anticipated");
  }
  if (N % 16 != 0) {
    throw std::runtime_error("r4dx::model::PickTuning: N=" + std::to_string(N) +
                              " is not a multiple of 16");
  }
  const int step = (layout == Layout::kW4a16) ? std::max(w4a16_group, 64) : 64;
  const int sk = K % (4 * step) == 0 ? 4 : K % (2 * step) == 0 ? 2 : 1;
  if (layout == Layout::kW4a16 && K % (sk * step) != 0) {
    throw std::runtime_error("r4dx::model::PickTuning: K=" + std::to_string(K) +
                              " does not split into SK=" + std::to_string(sk) +
                              " whole groups at w4a16 group " + std::to_string(w4a16_group));
  }
  return LinearTuning{/*WV=*/4, /*SK=*/sk, /*MB=*/1, /*NPW=*/1, /*NT=*/1};
}

// r4d_gemm_w4a16_nt_m64_group(): the group the historical entry serves and every row with
// GemmTuningRow::group == 0 was meant for.
int DefaultW4a16Group() {
  static const int kGroup = r4d_gemm_w4a16_nt_m64_group();
  return kGroup;
}

// tools/profile/tune_gemm.py's measured sweep, if it has been generated (src/model/CMakeLists.txt
// treats a missing file as a build error -- see that file's comment -- so an empty table checked
// into the tree, `{}`, is what a fresh checkout without having run the sweep gets; PickTuning below
// falls back to FallbackTuning() row-by-row in that case, not a hard failure).
#include "gemm_tuning_table.inc"

// Tensor parallel (docs/tp.md 2.7): the per-rank TP=2 (N,K) rows, generated by the same
// tools/profile/tune_gemm.py into the same array name, and consulted only on a thread that called
// SetTp2TuningForThisThread(true).
namespace tp2 {
#include "gemm_tuning_table_tp2.inc"
}  // namespace tp2

// Trellis (docs/trellis-kernel.md 5.3, 10.2): tests/kernels/tool_trellis_gemm_bench.exe's joint
// M = 1 / M = 8 pick, one M = 1 row per (N, K, KB) at TP = 1, and its prefill picks at M = 32 and
// M = 64 (--modes ptune, M5), into the same array name. Consulted for kTrellis only, after the TP
// table and the main table (which carry no trellis rows today).
namespace trellis {
#include "gemm_tuning_table_trellis.inc"
}  // namespace trellis

// Trellis at TP = 2 (M5): the same tool's --tp 2 picks for one rank's (N, K) -- M = 1 and the
// M = 32 / 64 prefill rows -- consulted on a thread that called SetTp2TuningForThisThread(true),
// before the TP = 1 trellis rows: a rank shape can equal a TP = 1 shape (the rank's attn.qg is
// gdn.in_proj_z's 6144 x 5120) and must still get its own row.
namespace trellis_tp2 {
#include "gemm_tuning_table_trellis_tp2.inc"
}  // namespace trellis_tp2

// The int8 x int8 prefill GEMM's table (R4DX_PREFILL_INT8, docs/int8-prefill.md "Production path"): one
// (skw, skg) per (N, K, KB), TP = 1 shapes only.
#include "gemm_tuning_table_trellis_i8.inc"
#include "gemm_tuning_table_trellis_i8c.inc"   // R4DX_PREFILL_INT8_SCALES=coarse: the same kernel family's coarse rows
// The same two tables for a tensor-parallel RANK's shard shapes (R4DX_PREFILL_INT8_TP2, docs/int8-prefill.md "Tensor parallel"),
// read by a linear with QuantLinear::trellis_tp_shard only; empty (one N == 0 placeholder) until the bench has run at --tp 2.
#include "gemm_tuning_table_trellis_i8_tp2.inc"
#include "gemm_tuning_table_trellis_i8c_tp2.inc"

// W8A16 (docs/w8a16.md 4.5): tests/kernels/tool_w8a16_gemm_bench.exe --inc-out's rows, keyed by
// GemmTuningRow::group. A one-row placeholder (N == 0, matching nothing) until the bench has run, so
// every w8a16 linear takes W8a16FallbackTuning. Consulted for kW8a16 only, after the TP and main tables.
namespace w8a16 {
#include "gemm_tuning_table_w8a16.inc"
}  // namespace w8a16

// MXFP8 (docs/inkling2-plan.md 4.1): its own rows, consulted for kMxfp8 only, after the TP and main tables.
namespace mxfp8 {
#include "gemm_tuning_table_mxfp8.inc"
}  // namespace mxfp8

thread_local bool t_tp2_tuning = false;

// The trellis kernel's legality rules that depend on the tuning and the chunk
// (docs/trellis-kernel.md 4.3; libr4d's r4d_trellis_check is the authority and throws on everything
// else): whole blocks of Wc = WV*NP*32 columns, whole U-steps of every K slice, and a split
// 128-group (SKG > 1 or Wc < 128) only with every row tile in its block. A table row that fails
// them for the requested chunk is skipped like a w4a16 row at the wrong group. The one rule that
// needs the linear -- no block across a two-part linear's part boundary -- is not known to the
// pick; ApplyLinear's TrellisChunkTuning checks it.
//
// The chunk-independent rules are mirrored too, so a regenerated .inc row outside what the kernel
// instantiates is skipped here rather than thrown at its first launch mid-request: the parameter
// sets, Wc <= 256, WV*SK waves <= 1024 threads, SK*Wc*32 B of LDS <= 64 KiB, and the (KB, NP, U,
// MT) instantiation table -- a copy of libr4d's r4d_tq_max_mt (r4d_gemm_trellis_nt_m64.hip), which
// must be kept in step with it (the kernel's own check still throws if they drift).
int TrellisMaxMt(int kb, int np, int u) {
  if (kb != 3 && kb != 4 && kb != 5) return 0;
  switch (np) {
    case 1: return u == 1 || u == 2 || u == 4 ? 4 : 0;
    case 2: return u == 1 ? 4 : u == 2 ? 3 : u == 4 ? (kb == 4 ? 3 : 2) : 0;
    case 4: return u == 1 ? 2 : u == 2 ? 1 : 0;
    default: return 0;
  }
}

bool TrellisRowFits(int64_t N, int64_t K, int64_t M, int kb, const LinearTuning& t) {
  const auto pow2_upto = [](int v, int hi) { return v >= 1 && v <= hi && (v & (v - 1)) == 0; };
  if (!pow2_upto(t.WV, 4) || !pow2_upto(t.SK, 16) || !pow2_upto(t.SKG, 8)) return false;
  if (t.NT != 0 && t.NT != 1) return false;
  if (t.MB < 1 || t.MB > TrellisMaxMt(kb, t.NPW, t.U)) return false;
  const int64_t wc = static_cast<int64_t>(t.WV) * t.NPW * 32;
  if (wc <= 0 || wc > 256 || N % wc != 0) return false;
  if (static_cast<int64_t>(t.WV) * t.SK * 32 > 1024) return false;
  if (static_cast<int64_t>(t.SK) * wc * 32 > 64 * 1024) return false;
  if ((K / 16) % (static_cast<int64_t>(t.SK) * t.SKG * t.U) != 0) return false;
  const bool split = t.SKG > 1 || wc < 128;
  return !split || (M + 15) / 16 <= t.MB;
}

// The best row of `table` for (layout, N, K, M), or nullptr. The table's w4a16 rows are swept at
// group 64 (tools/profile/tune_gemm.py). A row must be legal for the kernel at the launch's group
// (K % (SK * max(g, 64)) == 0, e.g. SK=16 at K=5120 needs whole groups) and the kernel throws on one
// that is not. Such a row is skipped here, so the launch falls through to the next wider M-band's
// row, then the next table / FallbackTuning, never an illegal launch.
//
// quant2 Q3: for w4a16 the group is part of the key. `w4a16_group` is the EFFECTIVE group of the
// launch (EffectiveW4a16Group); a row's is its GemmTuningRow::group, 0 meaning the build default.
// At the default group every existing row matches and the legality test is the one above, so
// the default path picks what it always picked. At another group only rows measured there match, and the test is the kernel's own
// K % (SK * max(g, 64)).
//
// Trellis (docs/trellis-kernel.md 5.3): `variant` is the linear's rate, matched against
// GemmTuningRow::rate, and a row must fit the chunk (TrellisRowFits). For w4a16 `variant` is the
// effective group, as above; every other layout ignores it.
template <size_t kRows>
const GemmTuningRow* BestRow(const GemmTuningRow (&table)[kRows], Layout layout, int64_t N,
                             int64_t K, int64_t M, int variant) {
  const GemmTuningRow* best = nullptr;
  for (const GemmTuningRow& row : table) {
    if (row.layout != layout || row.N != N || row.K != K) continue;
    if (row.M < M) continue;  // only ever round UP to a wider-or-equal measured M-band
    if (layout == Layout::kW4a16) {
      const int w4a16_group = variant;
      const int row_group = row.group == 0 ? DefaultW4a16Group() : row.group;
      if (row_group != w4a16_group) continue;
      if (K % (row.tuning.SK * std::max(w4a16_group, 64)) != 0) continue;
    }
    if (layout == Layout::kTrellis) {
      if (row.rate != variant) continue;
      if (!TrellisRowFits(N, K, M, row.rate, row.tuning)) continue;
    }
    if (layout == Layout::kW8a16) {
      if (row.group != variant) continue;
      if (!W8a16RowFits(K, variant, row.tuning)) continue;
    }
    if (layout == Layout::kMxfp8 && !Mxfp8RowFits(K, row.tuning)) continue;
    if (best == nullptr || row.M < best->M) best = &row;
  }
  return best;
}

}  // namespace

void SetTp2TuningForThisThread(bool enabled) { t_tp2_tuning = enabled; }

bool Tp2TuningForThisThread() { return t_tp2_tuning; }

void CheckTp2TuningScope(bool expected, const char* what) {
  if (t_tp2_tuning == expected) return;
  throw std::logic_error(std::string(what) + ": this thread's GEMM tuning flag is " + (t_tp2_tuning ? "true (TP rank tunings)" : "false (TP=1 tunings)") +
                         " but the Model is " + (expected ? "a TP rank" : "not a TP rank") +
                         "; run its calls inside a Tp2TuningScope(model's own value) (docs/pp-tp2-hybrid.md 7)");
}

int EffectiveW4a16Group(int w4a16_group) {
  return w4a16_group == 0 ? DefaultW4a16Group() : w4a16_group;
}

// Internal linkage (not declared in linear.h) -- the actual table scan, now called only on a
// PickTuning cache miss (see below). `tp2`: the TP table first (docs/tp.md 2.7), then the main one,
// then (kTrellis only) the TP = 2 trellis rows (on a TP thread) and the TP = 1 trellis rows.
// `variant`: the effective group for kW4a16, the rate for kTrellis, 0 for every other layout.
// R4DX_TUNE_OVERRIDE (an experiment aid, not a feature): "L:N:K=WV,SK,MB,NPW,NT;..." replaces the pick of layout enum
// value L at [N, K] for every chunk of up to kRowTile rows (the decode / verify band). An unparsable entry is ignored.
static const LinearTuning* TuneOverride(Layout layout, int64_t N, int64_t K) {
  struct Entry { int layout; int64_t N, K; LinearTuning t; };
  static const std::vector<Entry> entries = [] {
    std::vector<Entry> v;
    const char* e = std::getenv("R4DX_TUNE_OVERRIDE");
    if (e == nullptr) return v;
    std::string s(e);
    size_t pos = 0;
    while (pos < s.size()) {
      size_t end = s.find(';', pos);
      if (end == std::string::npos) end = s.size();
      Entry x{};
      x.t = LinearTuning{1, 1, 1, 1, 1};
      long long n = 0, k = 0;
      int l = 0, wv = 0, sk = 0, mb = 0, npw = 0, nt = 0;
      if (std::sscanf(s.substr(pos, end - pos).c_str(), "%d:%lld:%lld=%d,%d,%d,%d,%d", &l, &n, &k, &wv, &sk, &mb, &npw, &nt) == 8) {
        x.layout = l;
        x.N = n;
        x.K = k;
        x.t.WV = wv;
        x.t.SK = sk;
        x.t.MB = mb;
        x.t.NPW = npw;
        x.t.NT = nt;
        v.push_back(x);
      }
      pos = end + 1;
    }
    return v;
  }();
  for (const Entry& x : entries) {
    if (x.layout == static_cast<int>(layout) && x.N == N && x.K == K) return &x.t;
  }
  return nullptr;
}

static LinearTuning ResolveTuning(Layout layout, int64_t N, int64_t K, int64_t M, bool tp2,
                                  int variant) {
  if (M <= kRowTile) {
    if (const LinearTuning* o = TuneOverride(layout, N, K)) return *o;
  }
  // Any chunk that fits in one row tile resolves through the M=1 band (kRowTile's comment): a
  // verify window's rows then sum in exactly the order a single-row decode's do. Trellis keeps the
  // M=1 band's NT as well (docs/trellis-kernel.md 10.1: its measured M <= 16 pick is NT 1).
  if (M > 1 && M <= kRowTile) {
    LinearTuning t = ResolveTuning(layout, N, K, 1, tp2, variant);
    if (layout == Layout::kW4a16 || layout == Layout::kW8a16 || layout == Layout::kMxfp8) t.NT = 0;  // docs/w8a16.md 4.4: w4a16's rule
    return t;
  }
  if (tp2) {
    if (const GemmTuningRow* row = BestRow(tp2::kGemmTuningTable, layout, N, K, M, variant)) {
      return row->tuning;
    }
  }
  if (const GemmTuningRow* row = BestRow(kGemmTuningTable, layout, N, K, M, variant)) {
    return row->tuning;
  }
  if (layout == Layout::kTrellis) {
    if (tp2) {
      if (const GemmTuningRow* row =
              BestRow(trellis_tp2::kGemmTuningTable, layout, N, K, M, variant)) {
        return row->tuning;
      }
    }
    if (const GemmTuningRow* row = BestRow(trellis::kGemmTuningTable, layout, N, K, M, variant)) {
      return row->tuning;
    }
  }
  if (layout == Layout::kW8a16) {
    if (const GemmTuningRow* row = BestRow(w8a16::kGemmTuningTable, layout, N, K, M, variant)) {
      return row->tuning;
    }
  }
  if (layout == Layout::kMxfp8) {
    if (const GemmTuningRow* row = BestRow(mxfp8::kGemmTuningTable, layout, N, K, M, variant)) {
      return row->tuning;
    }
  }
  return FallbackTuning(layout, N, K, M, variant);
}

LinearTuning PickTuning(Layout layout, int64_t N, int64_t K, int64_t M, int variant) {
  // Cache the resolved LinearTuning per (layout,N,K,M) (review finding, 2026-09-19): PickTuning is
  // called once per <=64-row sub-chunk of every GEMM -- roughly 6 GEMMs x 64 layers per decode
  // token -- and a linear scan of kGemmTuningTable's ~196 rows on every one of those calls is
  // ~75k row comparisons of pure host work per token on the exact hot path the host-overhead pass
  // (2026-09-19) was trying to minimize. Model is single-sequence / single-worker-thread
  // (model.h's own SCOPE comment; src/server also serializes all requests through one worker
  // thread onto one Model). Under tensor parallelism (docs/tp.md 2.7) each rank's Model runs on its
  // own thread, so the cache is thread_local: every thread builds its own (identical) copy and no
  // locking is needed. N/K fit in 20 bits (this model's widest is intermediate_size=17408 < 2^20),
  // M in 8 bits (<=64), layout in 4 bits (48..51) -- packed key never collides for any shape this
  // model has. Bit 52 is SetTp2TuningForThisThread's flag, so a thread that flips it cannot be
  // served a row resolved under the other setting. Bits 53 and up hold the effective w4a16 group
  // (quant2 Q3; 0 for every other layout, so their keys do not split by it), which is at most 256
  // for any build r4dx configures -- 9 bits, 53..61, clear of the sign bit. A trellis linear's rate
  // (3, 4 or 5, docs/trellis-kernel.md 5.3) takes the same bits: the layout field already keeps the
  // two apart.
  static thread_local std::unordered_map<int64_t, LinearTuning> cache;
  const bool tp2 = t_tp2_tuning;
  // w8a16 (docs/w8a16.md 4.5): its group (64 / 128) in the same variant bits; the layout field (5)
  // keeps it apart from a w4a16 group.
  const int v = layout == Layout::kW4a16 ? EffectiveW4a16Group(variant)
                : (layout == Layout::kTrellis || layout == Layout::kW8a16) ? variant
                                                                            : 0;
  if (v < 0 || v >= 512) {
    throw std::runtime_error("r4dx::model::PickTuning: variant " + std::to_string(v) +
                             " does not fit the tuning cache key");
  }
  const int64_t key = (static_cast<int64_t>(v) << 53) | (static_cast<int64_t>(tp2) << 52) |
                      (static_cast<int64_t>(layout) << 48) | (N << 28) | (K << 8) | M;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const LinearTuning t = ResolveTuning(layout, N, K, M, tp2, v);
  cache.emplace(key, t);
  return t;
}

int EpilogueForLayout(Layout layout) {
  // Every remaining layout takes r4dx_epilogue_none. History: the fused int8_fraga8 (w4a8) and
  // fp8_e4m3_row (mxfp4) epilogues were the only non-none mappings; both layouts are retired, and so
  // are the two epilogue values and their per-row scale plumbing. What is left of kernels.h's
  // r4dx_epilogue is none and f16 (the w4a16 GEMM's f16 activation), and the layers' pre-cast
  // plumbing for it, which no layout selects today.
  //
  // The ROOT CAUSE note that used to sit here still holds for the arena: `r4dx::core::Arena::Alloc`
  // rounds each allocation's END up to 16 bytes (arena.hpp), because every third_party/libr4d kernel
  // this arena feeds reads its operands with unchecked wide (16-byte) vector loads and silently reads
  // the wrong bytes when handed a misaligned pointer.
  //
  // w4a16's r4dx_epilogue_f16 is correct but regressed decode wall-clock (-4.3%: the fused cast
  // collapses a wide elementwise grid onto a single workgroup per row), so w4a16 stays none.
  //
  // R4DX_DISABLE_EPILOGUE=1 forces every layout back to r4dx_epilogue_none -- the A/B toggle
  // tools/validate_fusion.ps1 uses (it also gates the trellis fusion, TrellisFusionEnabled).
  static const bool kDisabled = [] {
    const char* e = std::getenv("R4DX_DISABLE_EPILOGUE");
    return e != nullptr && e[0] == '1';
  }();
  if (kDisabled) return r4dx_epilogue_none;
  switch (layout) {
    case Layout::kBf16:
      return r4dx_epilogue_none;  // never quantizes its activation input -- nothing to fuse.
    case Layout::kW4a16:
      return r4dx_epilogue_none;  // parallelism loss at decode, see comment above.
    case Layout::kTrellis:
      // docs/trellis-kernel.md 5.3: the input transform is per linear (x * suh, then H), which no
      // producer epilogue can name -- ApplyLinear runs it (v1), or a fused producer hands it over
      // through PreQuantizedActivation::transform_id (M5). Every layer's own epilogue plumbing then
      // takes its plain bf16 path.
      return r4dx_epilogue_none;
    case Layout::kW8a16:
      // docs/w8a16.md 3.4: the bf16 -> f16 conversion of A is inside the GEMM, so nothing to fuse.
      return r4dx_epilogue_none;
    case Layout::kMxfp8:
      // the same in-kernel bf16 -> f16 conversion (mxfp8_gemm.h).
      return r4dx_epilogue_none;
    case Layout::kW4a4:
      // the w4a4 GEMM quantizes its activation input itself (r4d_w4a4_quant_act, ApplyLinear runs it),
      // so no producer epilogue format matches -- nothing to fuse.
      return r4dx_epilogue_none;
  }
  return r4dx_epilogue_none;
}

namespace {

// The tuning of one m-row chunk of trellis linear `w`. PickTuning knows (N, K, M, rate) but not the
// part boundary, and the kernel needs every block on one side of it (n_split % Wc == 0) while the
// loader guarantees only whole 128-blocks: a Wc = 256 row on a two-part linear whose boundary is an
// odd multiple of 128 would pass TrellisRowFits and throw at its first launch. Such a chunk takes
// 4.4's fallback instead (Wc = 128, legal at every boundary the loader accepts; one tuning for every
// m <= 16, so row identity holds). Today's table has Wc 32 and 128 rows only, and both boundaries
// (17408, and 8704 on a TP = 2 rank) are multiples of 256, so the shipped rows never take it.
LinearTuning TrellisTuningFor(int64_t N, int64_t K, int kb, int parts, int64_t part_n0, int64_t m) {
  const LinearTuning t = PickTuning(Layout::kTrellis, N, K, m, kb);
  const int64_t wc = static_cast<int64_t>(t.WV) * t.NPW * 32;
  if (parts > 1 && part_n0 % wc != 0) {
    return FallbackTuning(Layout::kTrellis, N, K, m, kb);
  }
  return t;
}

LinearTuning TrellisChunkTuning(const QuantLinear& w, int64_t m) {
  return TrellisTuningFor(w.N, w.K, w.trellis_bits, w.trellis_parts, w.trellis_part_n[0], m);
}

// R4DX_M256_SHAPES (a debug and bisection aid, not a feature): a comma-separated list of "NxK" shapes,
// e.g. "34816x5120,5120x17408". When set, only trellis linears of those shapes take the M = 256 kernel
// (see PlanTrellisM256); every other one keeps the 64-row slicing. Unset (the default): every shape
// whose (class, KB) has an exact M = 256 configuration.
bool M256ShapeAllowed(int64_t N, int64_t K) {
  static const std::vector<std::pair<int64_t, int64_t>> kOnly = [] {
    std::vector<std::pair<int64_t, int64_t>> v;
    const char* e = std::getenv("R4DX_M256_SHAPES");
    if (e == nullptr || e[0] == '\0') return v;
    std::string s(e);
    size_t pos = 0;
    while (pos < s.size()) {
      size_t end = s.find(',', pos);
      if (end == std::string::npos) end = s.size();
      const std::string item = s.substr(pos, end - pos);
      const size_t x = item.find('x');
      if (x != std::string::npos) {
        v.emplace_back(std::atoll(item.substr(0, x).c_str()), std::atoll(item.substr(x + 1).c_str()));
      }
      pos = end + 1;
    }
    if (v.empty()) v.emplace_back(-1, -1);  // set but unparsable: nothing matches
    return v;
  }();
  if (kOnly.empty()) return true;
  for (const auto& nk : kOnly) {
    if (nk.first == N && nk.second == K) return true;
  }
  return false;
}

thread_local bool t_trellis_m256 = false;
thread_local bool t_trellis_i8 = false;  // ScopedTrellisI8: R4DX_PREFILL_INT8's super-chunk scope
thread_local int t_trellis_i8_fusedq = -1;  // ScopedTrellisI8FusedQ: -1 follows R4DX_PREFILL_INT8_FUSEDQ
std::atomic<int64_t> g_i8_from_producer{0}, g_i8_from_own{0}, g_i8_separate{0};   // TrellisI8OperandCounts
thread_local int t_fake_quant_act = 0;  // fake_quant_act.h's mode; 0 off (ScopedFakeQuantAct)
thread_local int t_fake_quant_w = 0;    // fake_quant_w.h's mode; 0 off (ScopedFakeQuantW)

// docs/trellis-kernel.md 4.8's A-range study (milestone M4). With R4DX_TRELLIS_A_STATS=<file>, every
// A the trellis input transform writes is copied back and tallied per linear -- elements, exact
// zeros, f16 subnormals, non-finite values, max |A|, the sum of squares, and a histogram of
// floor(log2 |A|) over [-24, 15] (the f16 range, subnormals included) -- and the tallies are written
// to <file> as JSON when the process exits, one record per linear in the order the linears first ran
// (a forward pass's order: layer by layer, each layer's linears as its code calls them). A
// measurement hook, not a mode: it synchronizes the stream on every trellis linear it sees. Unset --
// every normal run -- the trellis path pays one test of a static pointer.
class TrellisAStats {
 public:
  static constexpr int kLog2Lo = -24, kBins = 40;  // floor(log2 |A|) in [-24, 15]

  // nullptr unless R4DX_TRELLIS_A_STATS names a file.
  static TrellisAStats* Get() {
    static TrellisAStats* const stats = [] {
      const char* p = std::getenv("R4DX_TRELLIS_A_STATS");
      static TrellisAStats instance(p != nullptr ? p : "");
      return (p != nullptr && p[0] != '\0') ? &instance : nullptr;
    }();
    return stats;
  }

  // One chunk of `w`'s A: `parts` buffers of m x K f16, `part_stride` elements apart.
  void Record(const QuantLinear& w, const uint16_t* a, int parts, int64_t m, int64_t K,
              int64_t part_stride, hipStream_t s) {
    std::vector<uint16_t> host(static_cast<size_t>(m * K));
    std::lock_guard<std::mutex> lock(mu_);
    auto it = recs_.find(w.trellis_suh.data());
    if (it == recs_.end()) {
      Rec r;
      r.order = static_cast<int>(recs_.size());
      r.N = w.N;
      r.K = w.K;
      r.parts = w.trellis_parts;
      r.prescale_log2 = w.trellis_prescale_log2;
      it = recs_.emplace(w.trellis_suh.data(), r).first;
    }
    Rec& r = it->second;
    ++r.calls;
    for (int p = 0; p < parts; ++p) {
      R4DX_HIP_CHECK(hipMemcpyAsync(host.data(), a + p * part_stride, host.size() * 2,
                                    hipMemcpyDeviceToHost, s));
      R4DX_HIP_CHECK(hipStreamSynchronize(s));
      for (uint16_t h : host) Tally(r, h);
    }
  }

  ~TrellisAStats() {
    if (path_.empty() || recs_.empty()) return;
    std::vector<const Rec*> order(recs_.size());
    for (const auto& kv : recs_) order[static_cast<size_t>(kv.second.order)] = &kv.second;
    std::FILE* f = std::fopen(path_.c_str(), "wb");
    if (f == nullptr) {
      std::fprintf(stderr, "r4dx: R4DX_TRELLIS_A_STATS: cannot write %s\n", path_.c_str());
      return;
    }
    std::fprintf(f, "{\"hist_log2_lo\": %d, \"linears\": [\n", kLog2Lo);
    for (size_t i = 0; i < order.size(); ++i) {
      const Rec& r = *order[i];
      std::fprintf(f,
                   "  {\"order\": %d, \"N\": %lld, \"K\": %lld, \"parts\": %d, \"prescale_log2\": %d, "
                   "\"calls\": %lld, \"elems\": %lld, \"zeros\": %lld, \"subnormals\": %lld, "
                   "\"nonfinite\": %lld, \"max_abs\": %.9g, \"sum_sq\": %.17g, \"hist\": [",
                   r.order, static_cast<long long>(r.N), static_cast<long long>(r.K), r.parts,
                   r.prescale_log2, static_cast<long long>(r.calls),
                   static_cast<long long>(r.elems), static_cast<long long>(r.zeros),
                   static_cast<long long>(r.subnormals), static_cast<long long>(r.nonfinite),
                   static_cast<double>(core::F16ToFloat(r.max_bits)), r.sum_sq);
      for (int b = 0; b < kBins; ++b) {
        std::fprintf(f, "%s%lld", b == 0 ? "" : ", ", static_cast<long long>(r.hist[b]));
      }
      std::fprintf(f, "]}%s\n", i + 1 < order.size() ? "," : "");
    }
    std::fprintf(f, "]}\n");
    std::fclose(f);
    std::fprintf(stderr, "r4dx: R4DX_TRELLIS_A_STATS: %zu trellis linears written to %s\n",
                 order.size(), path_.c_str());
  }

 private:
  struct Rec {
    int order = 0, parts = 0, prescale_log2 = 0;
    int64_t N = 0, K = 0;
    int64_t calls = 0, elems = 0, zeros = 0, subnormals = 0, nonfinite = 0;
    uint16_t max_bits = 0;  // the largest |A| seen, as f16 bits with the sign cleared
    double sum_sq = 0.0;
    int64_t hist[kBins] = {};
  };

  explicit TrellisAStats(std::string path) : path_(std::move(path)) {}

  static void Tally(Rec& r, uint16_t h) {
    ++r.elems;
    h &= 0x7FFFu;
    if (h == 0) {
      ++r.zeros;
      return;
    }
    const int e = h >> 10;
    if (e == 31) {
      ++r.nonfinite;
      return;
    }
    int lg = e - 15;
    if (e == 0) {  // subnormal: (h & 0x3FF) * 2^-24
      ++r.subnormals;
      lg = -24;
      for (unsigned mant = h >> 1; mant != 0; mant >>= 1) ++lg;
    }
    ++r.hist[lg - kLog2Lo];
    r.max_bits = std::max(r.max_bits, h);
    const double v = core::F16ToFloat(h);
    r.sum_sq += v * v;
  }

  std::string path_;
  std::mutex mu_;
  std::map<const void*, Rec> recs_;
};

}  // namespace

bool TrellisFusionEnabled() {
  static const bool kEnabled = [] {
    const char* d = std::getenv("R4DX_DISABLE_EPILOGUE");
    const char* a = std::getenv("R4DX_TRELLIS_A_STATS");
    return !(d != nullptr && d[0] == '1') && !(a != nullptr && a[0] != '\0');
  }();
  return kEnabled;
}

thread_local int64_t t_w4a16_wide_rows = 0;
ScopedW4a16WideRows::ScopedW4a16WideRows(int64_t rows) : prev_(t_w4a16_wide_rows) { t_w4a16_wide_rows = rows; }
ScopedW4a16WideRows::~ScopedW4a16WideRows() { t_w4a16_wide_rows = prev_; }

ScopedTrellisM256::ScopedTrellisM256(bool on) : prev_(t_trellis_m256) { t_trellis_m256 = on; }
ScopedTrellisM256::~ScopedTrellisM256() { t_trellis_m256 = prev_; }
bool TrellisM256Active() { return t_trellis_m256; }

ScopedTrellisI8::ScopedTrellisI8(bool on) : prev_(t_trellis_i8) { t_trellis_i8 = on; }
ScopedTrellisI8::~ScopedTrellisI8() { t_trellis_i8 = prev_; }
bool TrellisI8Active() { return t_trellis_i8; }

const TrellisI8Row* TrellisI8Rows(size_t* count, bool coarse, bool tp_shard) {
  if (tp_shard) {
    if (coarse) {
      if (count != nullptr) *count = sizeof(kTrellisI8cTp2Table) / sizeof(kTrellisI8cTp2Table[0]);
      return kTrellisI8cTp2Table;
    }
    if (count != nullptr) *count = sizeof(kTrellisI8Tp2Table) / sizeof(kTrellisI8Tp2Table[0]);
    return kTrellisI8Tp2Table;
  }
  if (coarse) {
    if (count != nullptr) *count = sizeof(kTrellisI8cTable) / sizeof(kTrellisI8cTable[0]);
    return kTrellisI8cTable;
  }
  if (count != nullptr) *count = sizeof(kTrellisI8Table) / sizeof(kTrellisI8Table[0]);
  return kTrellisI8Table;
}

ScopedFakeQuantAct::ScopedFakeQuantAct(int mode) : prev_(t_fake_quant_act), live_(true) {
  t_fake_quant_act = mode;
}
void ScopedFakeQuantAct::End() {
  if (!live_) return;
  live_ = false;
  t_fake_quant_act = prev_;
}

ScopedFakeQuantW::ScopedFakeQuantW(int mode) : prev_(t_fake_quant_w), live_(true) { t_fake_quant_w = mode; }
void ScopedFakeQuantW::End() {
  if (!live_) return;
  live_ = false;
  t_fake_quant_w = prev_;
}

void BuildTrellisWScale(QuantLinear& w, int mode, hipStream_t stream) {
  if (mode == kFakeQuantWOff || w.layout != Layout::kTrellis) return;
  const int gsh = FakeQuantWGroupShift(mode);
  if (gsh < 1 || w.N % 32 != 0 || w.K % (16 << gsh) != 0) {
    throw std::runtime_error("r4dx::model::BuildTrellisWScale: trellis weight [" + std::to_string(w.N) + ", " +
                             std::to_string(w.K) + "] does not fit R4DX_FAKEQ_W=" + FakeQuantWName(mode) +
                             " (N a multiple of 32, K of " + std::to_string(16 << gsh) + ")");
  }
  w.trellis_wscale = core::DeviceBuffer<float>(
      core::r4d::TrellisWscaleCount(static_cast<int>(w.K), static_cast<int>(w.N), gsh));
  core::r4d::TrellisWscaleBuild(w.trellis_w.data(), w.trellis_wscale.data(), static_cast<int>(w.K),
                                static_cast<int>(w.N), w.trellis_bits, gsh, stream);
  w.trellis_wscale_gsh = gsh;
}

TrellisM256Plan PlanTrellisM256(int64_t N, int64_t K, int kb, int parts, int64_t part_n0) {
  TrellisM256Plan plan;
  const auto refuse = [&plan](std::string why) {
    plan.ok = false;
    plan.why = std::move(why);
    return plan;
  };
  if (kb != 4 && kb != 5) return refuse("KB is not 4 or 5");
  if (parts < 1 || parts > 2) return refuse("trellis parts is not 1 or 2");
  if (N <= 0 || K <= 0 || N > 0x7FFFFFFF || K > 0x7FFFFFFF) return refuse("shape out of range");
  // Whole 128-blocks (the loader's rule, and the kernel's): refuse here, with a reason, rather than let
  // TrellisTuningFor throw on a shape the plan was only asked about.
  if (N % 128 != 0 || K % 128 != 0) return refuse("N and K must be whole 128-blocks");
  if (parts > 1 && (part_n0 <= 0 || part_n0 >= N || part_n0 % 128 != 0)) {
    return refuse("part boundary is not a whole 128-block inside N");
  }
  if (!M256ShapeAllowed(N, K)) return refuse("shape excluded by R4DX_M256_SHAPES");
  // The row the M = 64 chunks of this linear run today. A 64-row chunk (M > 32) gets the M = 64 band's
  // row; whatever it names (or 4.4's fallback at a part boundary) is what the M = 256 kernel must
  // reproduce, so its (SK, SKG) are read from that very pick, not from a copy of the table.
  const LinearTuning t = TrellisTuningFor(N, K, kb, parts, parts > 1 ? part_n0 : N, kMaxChunkM);
  plan.SK = t.SK;
  plan.SKG = t.SKG;
  const int n_split = static_cast<int>(parts > 1 ? part_n0 : N);
  // K slices resident per workgroup, best first (docs/trellis-m256.md's speed table: SK 2 -> 2; SK 4 -> 4,
  // 2 on mlp.gate_up at KB 4; SK 8 and 16 -> 4). The r4d check then picks the first one instantiated for
  // this (KB, SK, SKG): KB 5 has no configuration that walks more than one group of slices, so its SK 8
  // rows run all 8 slices at once and its SK 16 (no shipped row has one) has none.
  const int pref = t.SK <= 2 ? 2 : (t.SK == 4 && kb == 4 && N == 34816) ? 2 : 4;
  const int order[4] = {pref, 4, 8, 2};
  std::string first_why;
  for (int skw : order) {
    if (skw > t.SK) continue;
    const char* why = core::r4d::GemmTrellisM256Check(static_cast<int>(kTrellisM256Rows),
                                                       static_cast<int>(K), static_cast<int>(N), n_split, kb,
                                                       t.SK, /*NP=*/1, t.SKG, /*U=*/4, skw);
    if (why == nullptr) {
      plan.SKW = skw;
      plan.ok = true;
      return plan;
    }
    if (first_why.empty()) first_why = why;
  }
  return refuse(first_why.empty() ? "no K-slice grouping fits" : first_why);
}

TrellisI8Plan PlanTrellisI8(int64_t N, int64_t K, int kb, int parts, int64_t part_n0, bool coarse, bool tp_shard) {
  TrellisI8Plan plan;
  const auto refuse = [&plan](std::string why) {
    plan.ok = false;
    plan.why = std::move(why);
    return plan;
  };
  if (kb != 4 && kb != 5) return refuse("KB is not 4 or 5");
  if (parts < 1 || parts > 2) return refuse("trellis parts is not 1 or 2");
  if (N <= 0 || K <= 0 || N > 0x7FFFFFFF || K > 0x7FFFFFFF) return refuse("shape out of range");
  if (N % 128 != 0 || K % 128 != 0) return refuse("N and K must be whole 128-blocks");
  if (parts > 1 && (part_n0 <= 0 || part_n0 >= N || part_n0 % 128 != 0)) {
    return refuse("part boundary is not a whole 128-block inside N");
  }
  // The debug filter of the f16 plan applies to the int8 one too: "only these shapes take the M = 256 path".
  if (!M256ShapeAllowed(N, K)) return refuse("shape excluded by R4DX_M256_SHAPES");
  const TrellisI8Row* row = nullptr;
  size_t nrows = 0;
  const TrellisI8Row* rows = TrellisI8Rows(&nrows, coarse, tp_shard);
  for (size_t i = 0; i < nrows; ++i) {
    if (rows[i].N == N && rows[i].K == K && rows[i].rate == kb) {   // (an N == 0 placeholder never matches: N > 0 above)
      row = &rows[i];
      break;
    }
  }
  if (row == nullptr) {
    return refuse(tp_shard ? "no int8 tuning row for this TP rank-shard (N, K, KB) (gemm_tuning_table_trellis_i8" +
                                 std::string(coarse ? "c" : "") + "_tp2.inc: tool_int8_gemm_proto --tp 2 --emit-rows)"
                           : "no int8 tuning row for this (N, K, KB)");
  }
  const int n_split = static_cast<int>(parts > 1 ? part_n0 : N);
  // The table row must be launchable: the kernel's own rules (K / 128 divisible by skw * skg, ...) decide, so a
  // regenerated .inc cannot name a combination that would throw at its first launch mid-request.
  if (const char* why = core::r4d::GemmTrellisNtI8Check(static_cast<int>(kTrellisM256Rows), static_cast<int>(K),
                                                         static_cast<int>(N), n_split, kb, row->skw, row->skg)) {
    return refuse(why);
  }
  plan.skw = row->skw;
  plan.skg = row->skg;
  plan.ok = true;
  return plan;
}

bool BuildTrellisI8Scale(QuantLinear& w, hipStream_t stream, bool coarse) {
  if (w.layout != Layout::kTrellis || !w.trellis_i8_sw.empty() || !w.trellis_i8_swc.empty()) return false;
  const TrellisI8Plan plan =
      PlanTrellisI8(w.N, w.K, w.trellis_bits, w.trellis_parts, w.trellis_part_n[0], coarse, w.trellis_tp_shard);
  if (!plan.ok) return false;
  if (coarse) {
    // one scale per column over the whole K: N floats, the [K / 128][N] table is never allocated
    w.trellis_i8_swc =
        core::DeviceBuffer<float>(core::r4d::TrellisI8WscaleColCount(static_cast<int>(w.K), static_cast<int>(w.N)));
    core::r4d::TrellisI8WscaleColBuild(w.trellis_w.data(), w.trellis_i8_swc.data(), static_cast<int>(w.K),
                                       static_cast<int>(w.N), w.trellis_bits, stream);
    return true;
  }
  w.trellis_i8_sw = core::DeviceBuffer<float>(core::r4d::TrellisI8WscaleCount(static_cast<int>(w.K), static_cast<int>(w.N)));
  core::r4d::TrellisI8WscaleBuild(w.trellis_w.data(), w.trellis_i8_sw.data(), static_cast<int>(w.K),
                                  static_cast<int>(w.N), w.trellis_bits, stream);
  return true;
}

bool TrellisI8Coarse(const QuantLinear& w) { return !w.trellis_i8_swc.empty(); }

bool TrellisI8FusedQEnabled() {
  static const bool kStats = [] {
    const char* a = std::getenv("R4DX_TRELLIS_A_STATS");
    return a != nullptr && a[0] != '\0';
  }();
  static const bool kEnv = ParsePrefillInt8FusedQ(std::getenv("R4DX_PREFILL_INT8_FUSEDQ"));
  if (kStats) return false;
  return t_trellis_i8_fusedq >= 0 ? t_trellis_i8_fusedq != 0 : kEnv;
}

ScopedTrellisI8FusedQ::ScopedTrellisI8FusedQ(int mode) : prev_(t_trellis_i8_fusedq) { t_trellis_i8_fusedq = mode; }
ScopedTrellisI8FusedQ::~ScopedTrellisI8FusedQ() { t_trellis_i8_fusedq = prev_; }

TrellisI8OperandCounts TrellisI8OperandCountsGet() {
  return {g_i8_from_producer.load(), g_i8_from_own.load(), g_i8_separate.load()};
}

// ApplyLinear's own test for its int8 branch (it keeps the plan's notice and the missing-table throw itself).
bool TrellisI8Takes(const QuantLinear& w, int64_t M) {
  if (w.layout != Layout::kTrellis || M != kTrellisM256Rows || !TrellisM256Active() || !TrellisI8Active()) return false;
  const bool coarse = TrellisI8Coarse(w);
  return PlanTrellisI8(w.N, w.K, w.trellis_bits, w.trellis_parts, w.trellis_part_n[0], coarse, w.trellis_tp_shard).ok &&
         !(coarse ? w.trellis_i8_swc : w.trellis_i8_sw).empty();
}

bool TrellisI8FusedQ(const QuantLinear& w, int64_t M) { return TrellisI8FusedQEnabled() && TrellisI8Takes(w, M); }

TrellisI8Operand AllocTrellisI8Operand(core::Arena& arena, int64_t K, int parts, bool coarse) {
  TrellisI8Operand op;
  op.a8 = arena.Alloc<int8_t>(static_cast<size_t>(parts * kTrellisM256Rows * K), /*align_bytes=*/16);
  op.sa = arena.Alloc<float>(static_cast<size_t>(parts * (coarse ? 1 : K / 128) * kTrellisM256Rows), /*align_bytes=*/16);
  return op;
}

bool SharedTrellisInput(hipStream_t stream, core::Arena& arena, const uint16_t* x, int64_t M,
                        const QuantLinear* const* ws, int n, PreQuantizedActivation* pre) {
  if (!TrellisFusionEnabled() || n < 2 || n > 3 || M < 1) return false;
  const int64_t K = ws[0]->K;
  for (int i = 0; i < n; ++i) {
    const QuantLinear& w = *ws[i];
    if (w.layout != Layout::kTrellis || w.K != K || w.trellis_parts != 1 ||
        w.trellis_prescale_log2 != ws[0]->trellis_prescale_log2 ||
        w.trellis_suh.size() != static_cast<size_t>(K)) {
      return false;
    }
  }
  // R4DX_PREFILL_INT8_FUSEDQ: when every linear of the group will take the int8 GEMM (the test ApplyLinear makes),
  // the one transform writes each linear's A8 + SA instead of f16 -- the quantizer of each, fused. A group where some
  // would not (no plan, no table) keeps f16 for all, so a linear never receives an operand it cannot use.
  // R4DX_PREFILL_INT8_SCALES=coarse: the group's one transform writes one scale per row, so every linear of the group must
  // be coarse (a model is uniform; a mixed group would fall back to f16 A for all, which each linear's own call then
  // quantizes by its own table).
  bool all_i8 = true;
  const bool coarse0 = TrellisI8Coarse(*ws[0]);
  for (int i = 0; i < n; ++i) all_i8 = all_i8 && TrellisI8FusedQ(*ws[i], M) && TrellisI8Coarse(*ws[i]) == coarse0;
  if (all_i8) {
    int64_t suh[3] = {}, o8[3] = {}, osa[3] = {};
    for (int i = 0; i < n; ++i) {
      const TrellisI8Operand op = AllocTrellisI8Operand(arena, K, 1, coarse0);
      suh[i] = reinterpret_cast<int64_t>(ws[i]->trellis_suh.data());
      o8[i] = reinterpret_cast<int64_t>(op.a8);
      osa[i] = reinterpret_cast<int64_t>(op.sa);
      PreQuantizedActivation p{r4dx_epilogue_none, nullptr, ws[i]->trellis_suh.data(), 0};
      p.a8 = op.a8;
      p.sa = op.sa;
      pre[i] = p;
    }
    (coarse0 ? r4dx_trellis_input_i8r : r4dx_trellis_input_i8)(reinterpret_cast<int64_t>(x), M, K, n, suh, o8, osa,
                                                                ws[0]->trellis_prescale_log2,
                                                                reinterpret_cast<int64_t>(stream));
    return true;
  }
  int64_t suh[3] = {}, out[3] = {};
  for (int i = 0; i < n; ++i) {
    // 16-byte aligned, as ApplyLinear requires of a trellis `pre` (its GEMM reads A with 8-byte
    // loads it does not check).
    uint16_t* a = arena.Alloc<uint16_t>(static_cast<size_t>(M * K), /*align_bytes=*/16);
    suh[i] = reinterpret_cast<int64_t>(ws[i]->trellis_suh.data());
    out[i] = reinterpret_cast<int64_t>(a);
    pre[i] = PreQuantizedActivation{r4dx_epilogue_none, a, ws[i]->trellis_suh.data(), 0};
  }
  r4dx_trellis_input_bf16(reinterpret_cast<int64_t>(x), M, K, n, suh, out,
                          ws[0]->trellis_prescale_log2, reinterpret_cast<int64_t>(stream));
  return true;
}

// R4DX_FAKEQ_ACT: round a trellis linear's A (a0, and the second part a1 when parts == 2, `rows` rows of K)
// to int8 and back, in place. The parts sit a1 - a0 elements apart in every layout ApplyLinear sees. A is
// this call's own buffer (a fused producer's or the transform's; no other linear reads it), so rewriting
// it is safe.
static void FakeQuantA(hipStream_t stream, const uint16_t* a0, const uint16_t* a1, int64_t rows, int64_t K,
                       int parts, int mode) {
  r4dx_fake_quant_act_f16(reinterpret_cast<int64_t>(a0), rows, K, parts, parts > 1 ? a1 - a0 : 0, mode,
                          reinterpret_cast<int64_t>(stream));
}

// R4DX_FAKEQ_W: a trellis linear under a non-zero mode needs its scale table (Model::Load builds one for every
// trellis linear when the switch is on); one without is a bug of the experiment, never a silent fallback.
static void CheckTrellisWScale(const QuantLinear& w) {
  if (w.trellis_wscale.empty() || w.trellis_wscale_gsh != FakeQuantWGroupShift(t_fake_quant_w)) {
    throw std::runtime_error("r4dx::model::ApplyLinear: R4DX_FAKEQ_W is on but trellis weight [" +
                             std::to_string(w.N) + ", " + std::to_string(w.K) +
                             "] has no scale table for it (BuildTrellisWScale runs in Model::Load)");
  }
}

// The A operand of a 256-row trellis call (the M = 256 kernels' input, f16 and int8 alike): the caller's already
// transformed parts when `trellis_pre`, else this call's own input transform into 16-byte-aligned arena scratch
// (parts x M x K f16), tallied for R4DX_TRELLIS_A_STATS. `*a0` / `*a1` (null for a one-part linear) are the parts.
// `mark_input`: stamp R4DX_PROFILE_LINEARS' input-stage mark right after the transform (the int8 path stamps it
// after its quantizer instead).
static void TrellisA256(hipStream_t s, core::Arena& arena, const QuantLinear& w, const uint16_t* x, int64_t M,
                        const PreQuantizedActivation* pre, bool trellis_pre, bool mark_input, const uint16_t** a0,
                        const uint16_t** a1) {
  const int64_t K = w.K;
  const int parts = w.trellis_parts;
  *a1 = nullptr;
  DebugProbe* const probe = DebugProbe::Linears();
  if (trellis_pre) {
    *a0 = static_cast<const uint16_t*>(pre->data);
    if (parts > 1) *a1 = *a0 + pre->part_stride;
    return;
  }
  const int64_t part_stride = M * K;
  uint16_t* a_scratch =
      arena.Alloc<uint16_t>(static_cast<size_t>(parts * part_stride), /*align_bytes=*/16);
  const int64_t suh[2] = {reinterpret_cast<int64_t>(w.trellis_suh.data()),
                          reinterpret_cast<int64_t>(w.trellis_suh.data() + K)};
  const int64_t out[2] = {reinterpret_cast<int64_t>(a_scratch),
                          reinterpret_cast<int64_t>(a_scratch + part_stride)};
  r4dx_trellis_input_bf16(reinterpret_cast<int64_t>(x), M, K, parts, suh, out, w.trellis_prescale_log2,
                          reinterpret_cast<int64_t>(s));
  if (TrellisAStats* st = TrellisAStats::Get()) {
    st->Record(w, a_scratch, parts, M, K, part_stride, s);
  }
  if (mark_input && probe != nullptr) probe->MarkInput(s);
  *a0 = a_scratch;
  if (parts > 1) *a1 = a_scratch + part_stride;
}

// R4DX_PREFILL_INT8: the once-per-shape notice that a 256-row linear inside an int8 super-chunk runs the f16 kernel.
static void NoteNoInt8Plan(const QuantLinear& w, const TrellisI8Plan& plan) {
  if (plan.why.rfind("shape excluded", 0) == 0) return;   // R4DX_M256_SHAPES: asked for
  static thread_local std::set<std::tuple<int64_t, int64_t, int, int>> warned;
  if (warned.emplace(w.N, w.K, w.trellis_bits, w.trellis_parts).second) {
    std::fprintf(stderr, "r4dx: trellis%s [%lld x %lld] KB%d parts %d has no int8 plan (%s); its 256-row calls run the f16 kernel\n",
                 w.trellis_tp_shard ? " TP shard" : "", static_cast<long long>(w.N), static_cast<long long>(w.K), w.trellis_bits,
                 w.trellis_parts, plan.why.c_str());
  }
}

static void ApplyLinearUnrotated(hipStream_t stream, core::Arena& arena, const QuantLinear& w, const uint16_t* x,
                                 uint16_t* y, int64_t M, const PreQuantizedActivation* pre,
                                 bool temporal_weight_loads);

namespace {
struct PreRotatedEntry {
  const uint16_t* src = nullptr;
  const uint16_t* rot = nullptr;
  int64_t M = 0;
  int64_t K = 0;
};
thread_local const PreRotatedEntry* g_pre_rotated = nullptr;
}  // namespace

PreRotatedActivationScope::PreRotatedActivationScope(const uint16_t* src, const uint16_t* rot, int64_t M, int64_t K) {
  auto* e = new PreRotatedEntry{src, rot, M, K};
  prev_ = g_pre_rotated;
  g_pre_rotated = e;
}

PreRotatedActivationScope::~PreRotatedActivationScope() {
  const PreRotatedEntry* cur = g_pre_rotated;
  g_pre_rotated = static_cast<const PreRotatedEntry*>(prev_);
  delete cur;
}

void ApplyLinear(hipStream_t stream, core::Arena& arena, const QuantLinear& w, const uint16_t* x,
                  uint16_t* y, int64_t M, const PreQuantizedActivation* pre,
                  bool temporal_weight_loads) {
  if (!w.rot128) {
    ApplyLinearUnrotated(stream, arena, w, x, y, M, pre, temporal_weight_loads);
    return;
  }
  // IQR (docs/qwen4moe-iqr.md): rotate the activation (bf16, RNE) per <= 2048-row chunk into arena scratch, then the
  // plain GEMM. A producer's pre-quantized operand is of the unrotated x, so it is never valid here.
  if (pre != nullptr && (pre->epilogue != r4dx_epilogue_none || pre->transform_id != nullptr)) {
    throw std::runtime_error("r4dx::model::ApplyLinear: a rot128 linear cannot take a PreQuantizedActivation");
  }
  if (w.K % 128 != 0) throw std::runtime_error("r4dx::model::ApplyLinear: rot128 linear with K % 128 != 0");
  // Fast path (P3): reuse caller's pre-rotated activation if `x` is a row slice of it.
  if (const PreRotatedEntry* e = g_pre_rotated; e != nullptr && e->src != nullptr && e->rot != nullptr && e->K == w.K &&
                                                x >= e->src && x + M * w.K <= e->src + e->M * e->K &&
                                                (x - e->src) % w.K == 0) {
    const uint16_t* xr = e->rot + (x - e->src);
    if (w.layout == Layout::kW8a16 && w.w8a16_group == 128 && M > 64 && w.N % 16 == 0) {
      r4dx_iqr_w8_gemm(reinterpret_cast<int64_t>(xr), reinterpret_cast<int64_t>(w.w8_wq.data()),
                       reinterpret_cast<int64_t>(w.w8_ws.data()), reinterpret_cast<int64_t>(y), static_cast<int>(M),
                       static_cast<int>(w.K), static_cast<int>(w.N), reinterpret_cast<int64_t>(stream));
    } else {
      ApplyLinearUnrotated(stream, arena, w, xr, y, M, nullptr, temporal_weight_loads);
    }
    return;
  }
  constexpr int64_t kRotChunk = 2048;
  for (int64_t m0 = 0; m0 < M; m0 += kRotChunk) {
    const int64_t m = std::min(kRotChunk, M - m0);
    const size_t mark = arena.Mark();
    uint16_t* xr = arena.Alloc<uint16_t>(static_cast<size_t>(m * w.K), 16);
    r4dx_iqr_rot128_bf16(reinterpret_cast<int64_t>(x + m0 * w.K), reinterpret_cast<int64_t>(xr), m, w.K,
                         reinterpret_cast<int64_t>(stream));
    if (w.layout == Layout::kW8a16 && w.w8a16_group == 128 && m > 64 && w.N % 16 == 0) {
      // prefill: one WMMA launch over all m rows (the generic w8a16 kernel is one launch per 64-row chunk)
      r4dx_iqr_w8_gemm(reinterpret_cast<int64_t>(xr), reinterpret_cast<int64_t>(w.w8_wq.data()),
                       reinterpret_cast<int64_t>(w.w8_ws.data()), reinterpret_cast<int64_t>(y + m0 * w.N),
                       static_cast<int>(m), static_cast<int>(w.K), static_cast<int>(w.N),
                       reinterpret_cast<int64_t>(stream));
    } else {
      ApplyLinearUnrotated(stream, arena, w, xr, y + m0 * w.N, m, nullptr, temporal_weight_loads);
    }
    arena.Rewind(mark);
  }
}

namespace {
bool g_w8_wide_prefill = false;
// Off unless a model opts in (EnableW8WidePrefill) or R4DX_W8_WIDE=1; R4DX_W8_WIDE=0 forces it off.
bool W8WidePrefillArmed() {
  static const int force = [] {
    const char* e = std::getenv("R4DX_W8_WIDE");
    if (e == nullptr) return 0;
    return std::string(e) == "1" ? 1 : -1;
  }();
  if (force != 0) return force > 0;
  return g_w8_wide_prefill;
}
// Opt-in W4A8 path (R4DX_W4A8=1, R4DX_W4A8_MIN_M=<int>, default 8): runs w4a16 weights through
// r4d_w4a8_quant_act_bf16 + r4d_gemm_w4a8_nt_m64_g (iu8 WMMA).
bool W4a8Enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("R4DX_W4A8");
    return e != nullptr && std::string(e) == "1";
  }();
  return enabled;
}
int W4a8MinM() {
  static const int min_m = [] {
    const char* e = std::getenv("R4DX_W4A8_MIN_M");
    if (e == nullptr || *e == '\0') return 8;
    const int v = std::atoi(e);
    return v < 1 ? 1 : v;
  }();
  return min_m;
}
}  // namespace

void EnableW8WidePrefill() { g_w8_wide_prefill = true; }
bool W8WidePrefillEnabled() { return W8WidePrefillArmed(); }

bool W4a8UseFor(const QuantLinear& w, int64_t M) {
  if (w.layout != Layout::kW4a16 || !W4a8Enabled()) return false;
  if (M < W4a8MinM() || M > 1024) return false;
  return r4d_gemm_w4a8_nt_m64_has_group(EffectiveW4a16Group(w.w4a16_group)) != 0;
}

namespace {
// R9700-tuned W4A8 m64 geometries (tool_w4a8_gemm_bench --group 64/128 --shapes glimmer).
LinearTuning PickW4a8Tuning(int64_t N, int64_t K, int64_t M, int group,
                            const LinearTuning& fallback) {
  if (group != 64 && group != 128) return fallback;
  const int64_t kdiv = std::max(group, 64);
  const auto fits = [&](const LinearTuning& t) {
    return (K % (static_cast<int64_t>(t.SK) * kdiv) == 0) &&
           (N % (static_cast<int64_t>(16) * t.WV * t.NPW) == 0);
  };
  LinearTuning best = fallback;
  bool found = false;
  if (group == 128) {
    // TP=1 glimmer shapes (measured with tool_w4a8_gemm_bench --group 128 --shapes glimmer).
    if (K == 6656 && N == 4096) {
      best = M <= 16 ? LinearTuning{1, 4, 1, 1, 0}
           : M <= 32 ? LinearTuning{1, 2, 1, 1, 1}
                     : LinearTuning{1, 1, 2, 1, 1};
      found = true;
    } else if (K == 6656 && N == 256) {
      best = M <= 32 ? LinearTuning{1, 4, 1, 1, 1}
           : M <= 64 ? LinearTuning{2, 4, 1, 1, 1}
                     : LinearTuning{4, 4, 2, 1, 1};
      found = true;
    } else if (K == 4096 && N == 6656) {
      best = M <= 16 ? LinearTuning{1, 8, 1, 1, 1}
           : M <= 32 ? LinearTuning{1, 8, 2, 1, 1}
                     : LinearTuning{1, 1, 2, 1, 1};
      found = true;
    } else if (K == 6656 && N == 39936) {
      best = M <= 16 ? LinearTuning{8, 2, 1, 4, 1}
           : M <= 32 ? LinearTuning{1, 4, 2, 1, 1}
                     : LinearTuning{2, 4, 4, 2, 1};
      found = true;
    } else if (K == 19968 && N == 6656) {
      best = M <= 16 ? LinearTuning{4, 2, 1, 1, 1}
           : M <= 32 ? LinearTuning{1, 1, 1, 1, 1}
           : M <= 64 ? LinearTuning{1, 1, 1, 2, 0}
                     : LinearTuning{1, 1, 2, 1, 0};
      found = true;
    // TP=2 glimmer shapes (measured with tool_w4a8_gemm_bench --group 128 --shapes glimmer_tp2).
    } else if (K == 6656 && N == 2048) {
      best = M <= 16 ? LinearTuning{2, 4, 1, 1, 0}
           : M <= 32 ? LinearTuning{2, 4, 1, 1, 1}
                     : LinearTuning{1, 4, 2, 1, 1};
      found = true;
    } else if (K == 6656 && N == 128) {
      best = M <= 32 ? LinearTuning{2, 4, 1, 1, 1}
           : M <= 64 ? LinearTuning{1, 4, 1, 1, 1}
                     : LinearTuning{4, 4, 1, 1, 1};
      found = true;
    } else if (K == 2048 && N == 6656) {
      best = M <= 16 ? LinearTuning{1, 4, 1, 1, 0}
           : M <= 32 ? LinearTuning{1, 2, 1, 1, 1}
                     : LinearTuning{4, 1, 2, 1, 1};
      found = true;
    } else if (K == 6656 && N == 19968) {
      best = M <= 16 ? LinearTuning{2, 4, 1, 1, 1}
           : M <= 32 ? LinearTuning{1, 4, 2, 1, 1}
                     : LinearTuning{2, 4, 4, 2, 1};
      found = true;
    } else if (K == 9984 && N == 6656) {
      best = M <= 16 ? LinearTuning{1, 2, 1, 1, 1}
           : M <= 32 ? LinearTuning{2, 1, 1, 1, 1}
                     : LinearTuning{2, 1, 2, 1, 0};
      found = true;
    }
    return (found && fits(best)) ? best : fallback;
  }
  if (K == 6656 && N == 4096) {
    best = M <= 16 ? LinearTuning{1, 8, 1, 2, 1} : LinearTuning{1, 2, 1, 1, 1};
    found = true;
  } else if (K == 6656 && (N == 256 || N == 1024)) {
    if (M <= 32) {
      best = LinearTuning{1, 8, 1, 1, 1};
      found = true;
    }
  } else if (K == 4096 && N == 6656) {
    best = M <= 16 ? LinearTuning{1, 8, 1, 1, 1} : LinearTuning{1, 8, 2, 1, 1};
    found = true;
  } else if (K == 6656 && (N == 39936 || N == 19968)) {
    best = M <= 16 ? LinearTuning{1, 8, 1, 2, 1} : LinearTuning{1, 8, 2, 1, 1};
    found = true;
  } else if (K == 19968 && N == 6656) {
    best = M <= 16 ? LinearTuning{4, 2, 1, 1, 1} : LinearTuning{1, 2, 2, 1, 1};
    found = true;
  }
  return (found && fits(best)) ? best : fallback;
}

bool PickW4a8M256(int64_t N, int64_t K, int M, int group, int* rg_out, int* skw_out) {
  if (M < 64 || N % 32 != 0) return false;
  if (group == 128 && M >= 128) {
    // TP=1 glimmer shapes (measured with tool_w4a8_gemm_bench --group 128 --shapes glimmer).
    if (K == 19968 && N == 6656) {
      *rg_out = 2;
      *skw_out = 2;
      return true;
    }
    if (K == 6656 && (N == 256 || N == 128)) return false;
    if (K == 6656 && N == 39936) {
      *rg_out = 4;
      *skw_out = 1;
      return true;
    }
    if ((K == 6656 && N == 4096) || (K == 4096 && N == 6656)) {
      *rg_out = 2;
      *skw_out = 1;
      return true;
    }
    // TP=2 glimmer shapes (measured with tool_w4a8_gemm_bench --group 128 --shapes glimmer_tp2).
    if (K == 6656 && N == 2048) {
      *rg_out = 1;
      *skw_out = 4;
      return true;
    }
    if (K == 2048 && N == 6656) {
      *rg_out = M >= 192 ? 2 : 1;
      *skw_out = 1;
      return true;
    }
    if (K == 6656 && N == 19968) {
      *rg_out = M >= 192 ? 4 : 2;
      *skw_out = 1;
      return true;
    }
    if (K == 9984 && N == 6656) {
      *rg_out = M >= 192 ? 2 : 1;
      *skw_out = 1;
      return true;
    }
  }
  int rg = M >= 192 ? 4 : (M >= 96 ? 2 : 1);
  int skw = (K % (2 * std::max(group, 64)) == 0) ? 2 : 1;
  if (group == 64 && M >= 128) {
    if (K == 6656 && N == 39936) {
      rg = 4;
      skw = 2;
    } else if (K == 19968 && N == 6656) {
      rg = 2;
      skw = 2;
    } else if (K == 6656 && N == 4096) {
      rg = 4;
      skw = 4;
    } else if (K == 4096 && N == 6656) {
      rg = 2;
      skw = 4;
    }
  }
  while (skw > 1 && K % (skw * std::max(group, 64)) != 0) skw /= 2;
  *rg_out = rg;
  *skw_out = skw;
  return true;
}
}  // namespace

void ApplyLinearW4a4Pair(hipStream_t stream, core::Arena& arena, const QuantLinear& w0,
                         const QuantLinear& w1, const uint16_t* x, uint16_t* y0, uint16_t* y1,
                         int64_t M) {
  const hipStream_t s = stream;
  const bool fused = M >= 1 && M < 128 && w0.layout == Layout::kW4a4 && w1.layout == Layout::kW4a4 &&
                     w0.K == w1.K && w0.K % 128 == 0 && !w0.w4a4_wq.empty() &&
                     !w0.w4a4_wsz.empty() && !w1.w4a4_wq.empty() && !w1.w4a4_wsz.empty();
  if (!fused) {
    ApplyLinear(s, arena, w0, x, y0, M);
    ApplyLinear(s, arena, w1, x, y1, M);
    return;
  }
  const int64_t K = w0.K;
  const int mi = static_cast<int>(M), ki = static_cast<int>(K);
  const int rb = (mi + 15) / 16;   // row tiles: A4 pads rows to 16 (fragments are per tile)
  const size_t mark = arena.Mark();
  uint32_t* da4 =
      arena.Alloc<uint32_t>(static_cast<size_t>(rb) * 16 * static_cast<size_t>(ki) / 8,
                            /*align_bytes=*/16);
  float* dsa = arena.Alloc<float>(static_cast<size_t>(ki / 128) * static_cast<size_t>(mi),
                                  /*align_bytes=*/16);
  core::r4d::W4a4QuantAct(x, da4, dsa, mi, ki, mi, s);
  const QuantLinear* ws[2] = {&w0, &w1};
  uint16_t* ys[2] = {y0, y1};
  // One zeroed tickets buffer for both GEMMs (one memset launch, not two): the two launches' tiles
  // are disjoint (ticket offsets t0), and each launch leaves its own tickets zero again.
  const int n0 = static_cast<int>(ws[0]->N), n1 = static_cast<int>(ws[1]->N);
  const size_t t0 = core::r4d::GemmW4a4DecodeTicketsBytes(mi, n0) / sizeof(unsigned);
  const size_t t1 = core::r4d::GemmW4a4DecodeTicketsBytes(mi, n1) / sizeof(unsigned);
  unsigned* dtickets_all = arena.Alloc<unsigned>(t0 + t1, /*align_bytes=*/16);
  R4DX_HIP_CHECK(hipMemsetAsync(dtickets_all, 0, (t0 + t1) * sizeof(unsigned), s));
  for (int p = 0; p < 2; ++p) {
    const QuantLinear& w = *ws[p];
    const int ni = static_cast<int>(w.N);
    const float* svh;
    if (!w.w4a4_svh.empty()) {
      svh = w.w4a4_svh.data();
    } else {
      // Fallback for a QuantLinear built by hand (no container load): svh = 1.
      std::vector<float> svh_host(static_cast<size_t>(ni), 1.0f);
      float* dst = arena.Alloc<float>(static_cast<size_t>(ni), /*align_bytes=*/16);
      R4DX_HIP_CHECK(hipMemcpyAsync(dst, svh_host.data(), static_cast<size_t>(ni) * sizeof(float),
                                    hipMemcpyHostToDevice, s));
      svh = dst;
    }
    float* dws = arena.Alloc<float>(
        core::r4d::GemmW4a4DecodeWsBytes(mi, ki, ni) / sizeof(float),
        /*align_bytes=*/16);
    unsigned* dtickets = dtickets_all + (p == 0 ? 0 : t0);
    core::r4d::GemmW4a4Decode(w.w4a4_wq.data(), w.w4a4_wsz.data(), svh, da4, dsa, ys[p], dws,
                              dtickets, mi, ki, ni, mi, s);
  }
  arena.Rewind(mark);
}

static void ApplyLinearUnrotated(hipStream_t stream, core::Arena& arena, const QuantLinear& w, const uint16_t* x,
                                 uint16_t* y, int64_t M, const PreQuantizedActivation* pre,
                                 bool temporal_weight_loads) {
  if (w.N <= 0 || w.K <= 0) throw std::runtime_error("r4dx::model::ApplyLinear: empty weight");
  const int64_t N = w.N, K = w.K;
  const hipStream_t s = stream;

  // R2/P2 (docs/r9700.md): a caller may have already produced this call's quantized activation as
  // a fused producer epilogue (rmsnorm/residual_rmsnorm/silu_mul, kernels.h's r4dx_epilogue) --
  // when the format matches this weight's layout, skip the per-chunk quant/cast launch below
  // entirely and read straight from the caller's buffer instead of arena scratch.
  const bool have_pre = (pre != nullptr) && (pre->epilogue != r4dx_epilogue_none);
  if (have_pre && pre->epilogue != EpilogueForLayout(w.layout)) {
    throw std::runtime_error(
        "r4dx::model::ApplyLinear: PreQuantizedActivation.epilogue does not match w.layout "
        "(caller bug -- see EpilogueForLayout)");
  }
  // Trellis (docs/trellis-kernel.md 5.3): an A already input-transformed for THIS linear -- the
  // transform is per linear (its own suh), so the id must be this weight's, not merely a trellis
  // one's.
  const bool trellis_pre = (pre != nullptr) && (pre->transform_id != nullptr);
  const bool pre_i8 = trellis_pre && pre->a8 != nullptr;   // R4DX_PREFILL_INT8_FUSEDQ: a producer's int8 operand
  const bool w4a8_pre = (pre != nullptr) && (pre->w4a8_group > 0) && (pre->a8 != nullptr) &&
                        (pre->sa != nullptr);
  if (w4a8_pre) {
    if (w.layout != Layout::kW4a16 || pre->w4a8_group != EffectiveW4a16Group(w.w4a16_group) ||
        M < 1 || M > 1024) {
      throw std::runtime_error(
          "r4dx::model::ApplyLinear: PreQuantizedActivation.w4a8_group does not match w.layout/group/M");
    }
  }
  if (trellis_pre && (w.layout != Layout::kTrellis || pre->transform_id != w.trellis_suh.data())) {
    throw std::runtime_error(
        "r4dx::model::ApplyLinear: PreQuantizedActivation.transform_id is not this linear's "
        "trellis input transform (caller bug -- a trellis A is only valid for the linear whose suh "
        "made it)");
  }
  // A wide w8a16 call (prefill): hipBLASLt over a cached bf16 copy of the weight (lt_gemm.h). The 64-row kernel below
  // re-reads the whole weight once per 64 rows, ~28 TFLOP/s at M = 1024.
  if (w.layout == Layout::kW8a16 && LtEnabled(M)) {
    if (const uint16_t* wb = LtBf16FromW8(w, s); wb != nullptr && LtGemmBf16(s, x, wb, y, M, N, K)) return;
  }
  if (w.layout == Layout::kBf16 && N >= 64 && !have_pre && LtEnabled(M) && LtGemmBf16(s, x, w.bf16_w.data(), y, M, N, K)) return;
  if (w.layout == Layout::kMxfp8) {
    // docs/inkling2-plan.md 4.1: one r4dx_gemm_mxfp8_nt launch per <= 4096-row chunk, A read as bf16 straight from x
    // (converted to f16 in registers), no scratch, no tickets. EpilogueForLayout is none, so `pre` never reaches here.
    // The tuning is asked at min(m, 64) rows (the cache key's M field; every M > 16 resolves to one pick).
    if (w.mx_wq.size() != static_cast<size_t>(N * K) || w.mx_ws.size() != static_cast<size_t>(N * K / 32)) {
      throw std::runtime_error("r4dx::model::ApplyLinear: mxfp8 weight [" + std::to_string(N) + ", " +
                               std::to_string(K) + "] is not a loaded one (wq N*K, ws N*K/32 bytes)");
    }
    constexpr int64_t kMxfp8ChunkM = 4096;
    const bool use_fp8 = Mxfp8GemmFp8Enabled() && (K % 32) == 0;
    for (int64_t m0 = 0; m0 < M; m0 += kMxfp8ChunkM) {
      const int m = static_cast<int>(std::min(kMxfp8ChunkM, M - m0));
      const LinearTuning t =
          (use_fp8 && m >= 64 && N >= 64 && (N % 64) == 0 && (K % 32) == 0)
              ? LinearTuning{/*WV=*/((N % 128) == 0 ? 2 : 1), /*SK=*/1, /*MB=*/4, /*NPW=*/4, /*NT=*/0}
              : PickTuning(Layout::kMxfp8, N, K, std::min<int64_t>(m, kMaxChunkM));
      if (use_fp8 && m >= 16) {
        const size_t mark = arena.Mark();
        uint8_t* a_fp8 = arena.Alloc<uint8_t>(static_cast<size_t>(m) * static_cast<size_t>(K), 16);
        float* a_sc = arena.Alloc<float>(static_cast<size_t>(m), 16);
        const int64_t fp8_p = reinterpret_cast<int64_t>(a_fp8);
        const int64_t sc_p = reinterpret_cast<int64_t>(a_sc);
        r4dx_quantize_rows_bf16_to_fp8(reinterpret_cast<int64_t>(x + m0 * K), fp8_p, sc_p, m,
                                       static_cast<int>(K), reinterpret_cast<int64_t>(s));
        r4dx_gemm_mxfp8_fp8_nt(fp8_p, sc_p, reinterpret_cast<int64_t>(w.mx_wq.data()),
                               reinterpret_cast<int64_t>(w.mx_ws.data()), reinterpret_cast<int64_t>(y + m0 * N), m,
                               static_cast<int>(K), static_cast<int>(N), t.WV, t.SK, t.MB, t.NPW, t.NT,
                               reinterpret_cast<int64_t>(s));
        arena.Rewind(mark);
      } else {
        r4dx_gemm_mxfp8_nt(reinterpret_cast<int64_t>(x + m0 * K), reinterpret_cast<int64_t>(w.mx_wq.data()),
                           reinterpret_cast<int64_t>(w.mx_ws.data()), reinterpret_cast<int64_t>(y + m0 * N), m,
                           static_cast<int>(K), static_cast<int>(N), t.WV, t.SK, t.MB, t.NPW, t.NT,
                           reinterpret_cast<int64_t>(s));
      }
    }
    return;
  }
  if (w.layout == Layout::kTrellis) {
    if (w.trellis_parts < 1 || w.trellis_parts > 2 || w.trellis_tickets == nullptr ||
        w.trellis_suh.size() != static_cast<size_t>(w.trellis_parts * K) ||
        w.trellis_svh.size() != static_cast<size_t>(N) ||
        (w.trellis_parts == 2 ? w.trellis_part_n[0] + w.trellis_part_n[1] : w.trellis_part_n[0]) !=
            N) {
      throw std::runtime_error("r4dx::model::ApplyLinear: trellis weight [" + std::to_string(N) +
                               ", " + std::to_string(K) + "] is not a loaded one (parts, suh, svh "
                               "or tickets inconsistent -- see QuantLinear's trellis fields)");
    }
    if (pre_i8) {
      // R4DX_PREFILL_INT8_FUSEDQ: the producer wrote the int8 operand and no f16 A exists, so this call must take
      // the int8 GEMM (the producer asked TrellisI8FusedQ, the very test below); anything else is a caller bug.
      if (pre->sa == nullptr || !TrellisI8Takes(w, M)) {
        throw std::runtime_error("r4dx::model::ApplyLinear: PreQuantizedActivation carries an int8 operand (a8) but this "
                                 "call does not take the int8 GEMM for trellis weight [" +
                                 std::to_string(N) + ", " + std::to_string(K) + "], M " + std::to_string(M) +
                                 " (caller bug -- the producer must decide with TrellisI8FusedQ)");
      }
      if (reinterpret_cast<uintptr_t>(pre->a8) % 16 != 0 || reinterpret_cast<uintptr_t>(pre->sa) % 16 != 0) {
        throw std::runtime_error("r4dx::model::ApplyLinear: trellis int8 PreQuantizedActivation needs 16-byte aligned "
                                 "a8 and sa");
      }
    } else {
      if (trellis_pre && (pre->data == nullptr ||
                          (w.trellis_parts > 1 && pre->part_stride < M * K))) {
        throw std::runtime_error("r4dx::model::ApplyLinear: trellis PreQuantizedActivation needs "
                                 "data and, for two parts, part_stride >= M * K");
      }
      // The GEMM reads A with 8-byte loads and checks no alignment itself (a misaligned operand is
      // read wrong, silently -- EpilogueForLayout's ROOT CAUSE note), so every part must start where an
      // arena allocation would: data 16-byte aligned, and part_stride whole 16 bytes (8 elements).
      // The chunk offset m0 * K keeps it (K is whole 128-blocks).
      if (trellis_pre && (reinterpret_cast<uintptr_t>(pre->data) % 16 != 0 ||
                          (w.trellis_parts > 1 && pre->part_stride % 8 != 0))) {
        throw std::runtime_error("r4dx::model::ApplyLinear: trellis PreQuantizedActivation needs "
                                 "16-byte aligned data and, for two parts, a part_stride that is a "
                                 "multiple of 8 elements");
      }
    }
  }

  // R4DX_PREFILL_INT8 (docs/int8-prefill.md "Production path"): a 256-row call inside a super-chunk the Model
  // opened ScopedTrellisI8 for, of a linear with an int8 plan and its scale table, quantizes its transformed A
  // (r4d_trellis_i8_quant_act, one launch per part) and runs libr4d's int8 x int8 GEMM -- a quantized model of
  // the f16 linear, NOT its bits (the f16 kernel's 64 == 256 identity does not hold for these rows). Anything
  // else -- a plan the linear lacks, any other M, any other caller -- falls through to the f16 paths below.
  if (w.layout == Layout::kTrellis && M == kTrellisM256Rows && TrellisM256Active() && TrellisI8Active()) {
    // R4DX_PREFILL_INT8_SCALES=coarse: the linear carries the one-per-column table instead of the per-128 one, and its A is
    // quantized per row (see TrellisI8Coarse)
    const bool coarse = TrellisI8Coarse(w);
    const TrellisI8Plan plan8 =
        PlanTrellisI8(N, K, w.trellis_bits, w.trellis_parts, w.trellis_part_n[0], coarse, w.trellis_tp_shard);
    if (!plan8.ok) NoteNoInt8Plan(w, plan8);
    if (plan8.ok) {
      if ((coarse ? w.trellis_i8_swc : w.trellis_i8_sw).empty()) {
        throw std::runtime_error("r4dx::model::ApplyLinear: R4DX_PREFILL_INT8 is on but trellis weight [" +
                                 std::to_string(N) + ", " + std::to_string(K) +
                                 "] has no int8 scale table (BuildTrellisI8Scale runs in Model::Load)");
      }
      const int parts = w.trellis_parts;
      DebugProbe* const probe = DebugProbe::Linears();
      // The quantized A: per part A8 (256 K bytes) and SA ((K / 128) x 256 fp32), one after the other (a few MB at
      // most: 2 x 256 x 5120 B and 2 x 40 x 1 KiB). Three sources, one set of bytes:
      //   * a fused producer's (R4DX_PREFILL_INT8_FUSEDQ: pre->a8 / pre->sa, written by the producer's own launch);
      //   * this call's own input transform, fused with the quantizer (r4dx_trellis_input_i8) when the switch is on
      //     and there is no caller transform;
      //   * today's chain: the f16 A (the caller's or TrellisA256's transform), then r4d_trellis_i8_quant_act.
      const int64_t a8_part = M * K;
      const int64_t sa_part = (coarse ? 1 : K / 128) * M;   // coarse: SA is [256] per part
      const int8_t* a8;
      const float* sa;
      if (pre_i8) {
        a8 = static_cast<const int8_t*>(pre->a8);
        sa = static_cast<const float*>(pre->sa);
        g_i8_from_producer.fetch_add(1, std::memory_order_relaxed);
      } else if (!trellis_pre && TrellisI8FusedQEnabled()) {
        g_i8_from_own.fetch_add(1, std::memory_order_relaxed);
        const TrellisI8Operand op = AllocTrellisI8Operand(arena, K, parts, coarse);
        const int64_t suh[2] = {reinterpret_cast<int64_t>(w.trellis_suh.data()),
                                reinterpret_cast<int64_t>(w.trellis_suh.data() + K)};
        const int64_t o8[2] = {reinterpret_cast<int64_t>(op.a8), reinterpret_cast<int64_t>(op.a8 + a8_part)};
        const int64_t osa[2] = {reinterpret_cast<int64_t>(op.sa), reinterpret_cast<int64_t>(op.sa + sa_part)};
        (coarse ? r4dx_trellis_input_i8r : r4dx_trellis_input_i8)(reinterpret_cast<int64_t>(x), M, K, parts, suh, o8, osa,
                                                                  w.trellis_prescale_log2, reinterpret_cast<int64_t>(s));
        a8 = op.a8;
        sa = op.sa;
      } else {
        g_i8_separate.fetch_add(1, std::memory_order_relaxed);
        const uint16_t* a0;
        const uint16_t* a1;
        TrellisA256(s, arena, w, x, M, pre, trellis_pre, /*mark_input=*/false, &a0, &a1);
        const TrellisI8Operand op = AllocTrellisI8Operand(arena, K, parts, coarse);
        if (coarse) {
          core::r4d::TrellisI8QuantActRow(a0, op.a8, op.sa, parts, parts > 1 ? a1 - a0 : 0, static_cast<int>(K), s);
        } else {
          core::r4d::TrellisI8QuantAct(a0, op.a8, op.sa, parts, parts > 1 ? a1 - a0 : 0, static_cast<int>(K), s);
        }
        a8 = op.a8;
        sa = op.sa;
      }
      if (probe != nullptr) probe->MarkInput(s);
      float* ws = arena.Alloc<float>(
          core::r4d::GemmTrellisNtI8WsBytes(static_cast<int>(M), static_cast<int>(N), plan8.skg) / sizeof(float),
          /*align_bytes=*/16);
      const float out_scale = static_cast<float>(std::ldexp(1.0, -w.trellis_prescale_log2) / std::sqrt(128.0));
      const int n_split = static_cast<int>(parts > 1 ? w.trellis_part_n[0] : N);
      // The tickets are this linear's own, the f16 kernels' protocol (and its concurrency invariant: one stream).
      (coarse ? core::r4d::GemmTrellisNtI8c : core::r4d::GemmTrellisNtI8)(
          a8, sa, parts > 1 ? a8 + a8_part : nullptr, parts > 1 ? sa + sa_part : nullptr, n_split, w.trellis_w.data(),
          coarse ? w.trellis_i8_swc.data() : w.trellis_i8_sw.data(), w.trellis_svh.data(), y, ws, w.trellis_tickets,
          static_cast<int>(M), static_cast<int>(K), static_cast<int>(N), w.trellis_bits, plan8.skw, plan8.skg, out_scale, s);
      return;
    }
  }

  // docs/trellis-m256.md: a 256-row call made inside a Model's 256-row prefill super-chunk
  // (ScopedTrellisM256, R4DX_PREFILL_CHUNK=256) whose (class, KB) has an exact M = 256 configuration
  // runs ONE launch of the M = 256 kernel instead of four 64-row ones. Every element gets the bits the
  // shipped M = 64 row gives its 64-row slice (the plan's (SK, SKG) are that row's), the input
  // transform is per row, so the call's bytes equal the four-slice loop below. A linear without such a
  // configuration (or any M other than 256, or a call outside the scope) keeps the slicing.
  if (w.layout == Layout::kTrellis && M == kTrellisM256Rows && TrellisM256Active()) {
    const TrellisM256Plan plan =
        PlanTrellisM256(N, K, w.trellis_bits, w.trellis_parts, w.trellis_part_n[0]);
    if (!plan.ok && plan.why.rfind("shape excluded", 0) != 0) {
      // Explicit, not silent (docs/gemma4-plan.md 3.7, M1-29): a shape with no M = 256 configuration takes
      // the four-launch 64-row path below -- correct, slower. Say so once per shape and rate.
      static thread_local std::set<std::tuple<int64_t, int64_t, int, int>> warned;
      if (warned.emplace(N, K, w.trellis_bits, w.trellis_parts).second) {
        std::fprintf(stderr,
                     "r4dx: trellis [%lld x %lld] KB%d parts %d has no M = 256 plan (%s); 256-row calls "
                     "slice into four 64-row launches\n",
                     static_cast<long long>(N), static_cast<long long>(K), w.trellis_bits,
                     w.trellis_parts, plan.why.c_str());
      }
    }
    if (plan.ok) {
      const int parts = w.trellis_parts;
      const uint16_t* a0;
      const uint16_t* a1;
      TrellisA256(s, arena, w, x, M, pre, trellis_pre, /*mark_input=*/true, &a0, &a1);
      // ws is always used (a 32-column block is a split 128-group); every slot is written before it is
      // read. The tickets are this linear's own, as for the 64-row kernel (same protocol, same reset).
      float* ws = arena.Alloc<float>(
          core::r4d::GemmTrellisM256WsBytes(static_cast<int>(M), static_cast<int>(N), plan.SKG) /
              sizeof(float),
          /*align_bytes=*/16);
      // R4DX_FAKEQ_ACT (fake_quant_act.h): the operand the GEMM reads, int8-rounded in place.
      if (t_fake_quant_act != 0) FakeQuantA(s, a0, a1, M, K, parts, t_fake_quant_act);
      const float out_scale = static_cast<float>(std::ldexp(1.0, -w.trellis_prescale_log2) /
                                                 std::sqrt(128.0));
      const int n_split = static_cast<int>(parts > 1 ? w.trellis_part_n[0] : N);
      if (t_fake_quant_w != 0) {
        // R4DX_FAKEQ_W (fake_quant_w.h): the same launch, the decoded weights rounded to int8.
        CheckTrellisWScale(w);
        core::r4d::GemmTrellisNtM256Wq(a0, a1, n_split, w.trellis_w.data(), w.trellis_svh.data(), y, ws,
                                       w.trellis_tickets, static_cast<int>(M), static_cast<int>(K),
                                       static_cast<int>(N), w.trellis_bits, plan.SK, /*NP=*/1, plan.SKG,
                                       /*U=*/4, out_scale, plan.SKW, w.trellis_wscale.data(),
                                       w.trellis_wscale_gsh, s);
        return;
      }
      core::r4d::GemmTrellisNtM256(a0, a1, n_split, w.trellis_w.data(), w.trellis_svh.data(), y, ws,
                                   w.trellis_tickets, static_cast<int>(M), static_cast<int>(K),
                                   static_cast<int>(N), w.trellis_bits, plan.SK, /*NP=*/1, plan.SKG,
                                   /*U=*/4, out_scale, plan.SKW, s);
      return;
    }
  }

  // w4a4: the int4 x int4 prefill linear. The stored weights carry the output-side fold
  // (Q' = (1/128) * H_N(diag(1/svh) * W) -- quant_w4a4.hpp), the container carries the svh
  // as .w4a4.svh, and the epilogue runs with that svh and out_scale = 1.0 (the fold carries
  // 1/128). A hand-built QuantLinear without w4a4_svh falls back to a device 1.0f[N] buffer
  // -- only that case, every loaded linear carries the vector. The kernel takes M = 128 or 256 rows, so
  // a call runs one launch per <= 256-row chunk, padded to 128 rows when narrower: the producer
  // quantizes the chunk's m rows (SA's row stride is the padded launch's M; the padded rows' SA is
  // never read meaningfully -- their C rows go to arena scratch and are discarded). The tickets are
  // this call's own, zeroed once (the kernel's last block per 128-group resets them, the trellis
  // protocol, one stream).
  if (w.layout == Layout::kW4a4) {
    if (w.w4a4_wq.empty() || w.w4a4_wsz.empty()) {
      throw std::runtime_error("r4dx::model::ApplyLinear: w4a4 weight [" + std::to_string(N) + ", " +
                               std::to_string(K) + "] is not a loaded one (w4a4_wq / w4a4_wsz)");
    }
    if (K % 128 != 0 || N % 128 != 0) {
      throw std::runtime_error("r4dx::model::ApplyLinear: w4a4 [" + std::to_string(N) + ", " +
                               std::to_string(K) + "] is not whole 128-blocks");
    }
    const float* svh;
    if (!w.w4a4_svh.empty()) {
      svh = w.w4a4_svh.data();
    } else {
      // Fallback for a QuantLinear built by hand (no container load): svh = 1.
      std::vector<float> svh_host(static_cast<size_t>(N), 1.0f);
      float* dst = arena.Alloc<float>(static_cast<size_t>(N), /*align_bytes=*/16);
      R4DX_HIP_CHECK(hipMemcpyAsync(dst, svh_host.data(), static_cast<size_t>(N) * sizeof(float),
                                    hipMemcpyHostToDevice, s));
      svh = dst;
    }
    unsigned* tickets = arena.Alloc<unsigned>(static_cast<size_t>(N / 128), /*align_bytes=*/16);
    R4DX_HIP_CHECK(hipMemsetAsync(tickets, 0, static_cast<size_t>(N / 128) * sizeof(unsigned), s));
    for (int64_t m0 = 0; m0 < M; m0 += 256) {
      const int64_t m = std::min<int64_t>(256, M - m0);
      const int ml = m <= 128 ? 128 : 256;   // the kernel's M (padded)
      const size_t mark = arena.Mark();
    if (m < 128) {
      // Small-M rows (decode and spec-verify windows are m <= ~17): the bf16 input is quantized
      // ONCE per chunk (r4d_w4a4_quant_act over the m rows -- no per-(tile, split) redundant
      // re-quantization), then the dense decode GEMM reads the A4/SA fragments directly: one
      // workgroup per (128-col tile, K split, 16-row block), no 128-row padded prefill launch.
      // The K splits (picked inside from the shape) meet in ws through the call's own zeroed
      // tickets, the same protocol as the m256 path's ws/tickets below. m >= 128 keeps the
      // padded m256 path below byte for byte.
      const int mi = static_cast<int>(m), ki = static_cast<int>(K), ni = static_cast<int>(N);
      const int rb = (mi + 15) / 16;   // row tiles: A4 pads rows to 16 (fragments are per tile)
      uint32_t* da4 =
          arena.Alloc<uint32_t>(static_cast<size_t>(rb) * 16 * static_cast<size_t>(ki) / 8,
                                /*align_bytes=*/16);
      float* dsa = arena.Alloc<float>(static_cast<size_t>(ki / 128) * static_cast<size_t>(mi),
                                      /*align_bytes=*/16);
      core::r4d::W4a4QuantAct(x + m0 * K, da4, dsa, mi, ki, mi, s);
      float* dws = arena.Alloc<float>(
          core::r4d::GemmW4a4DecodeWsBytes(mi, ki, ni) / sizeof(float),
          /*align_bytes=*/16);
      unsigned* dtickets = arena.Alloc<unsigned>(
          core::r4d::GemmW4a4DecodeTicketsBytes(mi, ni) / sizeof(unsigned),
          /*align_bytes=*/16);
      R4DX_HIP_CHECK(hipMemsetAsync(dtickets, 0,
                                    core::r4d::GemmW4a4DecodeTicketsBytes(mi, ni), s));
      core::r4d::GemmW4a4Decode(w.w4a4_wq.data(), w.w4a4_wsz.data(), svh, da4, dsa, y + m0 * N,
                                dws, dtickets, mi, ki, ni, mi, s);
      arena.Rewind(mark);
      continue;
    }
      const LinearTuning t = PickTuning(Layout::kW4a4, N, K, std::min<int64_t>(m, kMaxChunkM), 0);
      uint32_t* a4 = arena.Alloc<uint32_t>(static_cast<size_t>(ml) * static_cast<size_t>(K) / 8,
                                           /*align_bytes=*/16);
      float* sa = arena.Alloc<float>(static_cast<size_t>(K / 128) * ml, /*align_bytes=*/16);
      core::r4d::W4a4QuantAct(x + m0 * K, a4, sa, static_cast<int>(m), static_cast<int>(K), ml, s);
      float* ws = arena.Alloc<float>(
          core::r4d::GemmW4a4NtM256WsBytes(ml, static_cast<int>(N), t.SKG) / sizeof(float),
          /*align_bytes=*/16);
      uint16_t* c = m == ml ? y + m0 * N : arena.Alloc<uint16_t>(static_cast<size_t>(ml) * N, 16);
      core::r4d::GemmW4a4NtM256(a4, sa, nullptr, nullptr, static_cast<int>(N), w.w4a4_wq.data(),
                                w.w4a4_wsz.data(), svh, c, ws, tickets, ml, static_cast<int>(K),
                                static_cast<int>(N), t.SK, t.SKG, 1.0f, s);
      if (c != y + m0 * N) {
        R4DX_HIP_CHECK(hipMemcpyAsync(y + m0 * N, c, static_cast<size_t>(m) * N * sizeof(uint16_t),
                                      hipMemcpyDeviceToDevice, s));
      }
      arena.Rewind(mark);
    }
    return;
  }

  if (w4a8_pre) {
    const int g = pre->w4a8_group;
    const int mi = static_cast<int>(M);
    int rg = 1, skw = 1;
    if (PickW4a8M256(N, K, mi, g, &rg, &skw)) {
      core::r4d::GemmW4a8NtM256G(g, pre->a8, pre->sa, w.wq.data(), w.w4a16_wsz.data(), y, mi,
                                  static_cast<int>(K), static_cast<int>(N), rg, skw, s);
    } else {
      const LinearTuning base = PickTuning(w.layout, N, K, std::min<int64_t>(mi, kMaxChunkM), g);
      const LinearTuning t = PickW4a8Tuning(N, K, mi, g, base);
      core::r4d::GemmW4a8NtM64G(g, pre->a8, pre->sa, w.wq.data(), w.w4a16_wsz.data(), y, mi,
                                 static_cast<int>(K), static_cast<int>(N), t.WV, t.SK, t.MB, t.NPW,
                                 t.NT, s);
    }
    return;
  }

  // Per-chunk activation-quant scratch, sized for the largest chunk (<=64 rows) and reused across
  // every chunk this call makes -- one arena bump, not one per chunk. Skipped entirely when a
  // pre-quantized buffer for this layout was provided (nothing to compute).
  uint16_t* f16_scratch = nullptr;   // w4a16; trellis: its parts, kMaxChunkM * K apart
  uint8_t* w4a8_a8_scratch = nullptr;
  float* w4a8_sa_scratch = nullptr;
  float* trellis_ws = nullptr;       // trellis: split-group partials
  const int w4_group_eff = w.layout == Layout::kW4a16 ? EffectiveW4a16Group(w.w4a16_group) : 0;
  const bool use_w4a8 = w.layout == Layout::kW4a16 && !have_pre && W4a8Enabled() &&
                        r4d_gemm_w4a8_nt_m64_has_group(w4_group_eff) != 0;
  const int w4a8_min_m = use_w4a8 ? W4a8MinM() : 0;
  // ScopedW4a16WideRows: a w4a16 linear takes w4_step rows per launch (64 unless the scope is open).
  // R4DX_W4A8=1 allows up to 256-row prefill chunks.
  const int64_t w4_step =
      (w.layout == Layout::kW4a16 && t_w4a16_wide_rows > kMaxChunkM)
          ? t_w4a16_wide_rows
          : ((use_w4a8 && M > kMaxChunkM) ? int64_t{256} : kMaxChunkM);
  if (!have_pre) {
    switch (w.layout) {
      case Layout::kBf16:
      case Layout::kW8a16:  // docs/w8a16.md 6.1: no arena scratch (A is converted in registers)
      case Layout::kMxfp8:  // returned above
        break;
      case Layout::kW4a16: {
        const bool need_w4a8_buf = use_w4a8 && M >= w4a8_min_m;
        const bool need_f16_buf = !use_w4a8 || M < w4a8_min_m ||
                                  ((M % w4_step) > 0 && (M % w4_step) < w4a8_min_m);
        if (need_w4a8_buf) {
          const int64_t m_chunk_max = std::min<int64_t>(M, w4_step);
          const int64_t m_pad_max = ((m_chunk_max + 15) / 16) * 16;
          w4a8_a8_scratch =
              arena.Alloc<uint8_t>(static_cast<size_t>(m_pad_max * K), /*align_bytes=*/16);
          w4a8_sa_scratch = arena.Alloc<float>(
              static_cast<size_t>((K / w4_group_eff) * m_pad_max * 2), /*align_bytes=*/16);
        }
        if (need_f16_buf) {
          f16_scratch = arena.Alloc<uint16_t>(static_cast<size_t>(std::min<int64_t>(M, w4_step) * K));
        }
        break;
      }
      case Layout::kTrellis: {
        if (!trellis_pre) {
          f16_scratch = arena.Alloc<uint16_t>(
              static_cast<size_t>(w.trellis_parts * kMaxChunkM * K), /*align_bytes=*/16);
        }
        // docs/trellis-kernel.md 4.5: a 128-column group summed by more than one block (SKG > 1,
        // or a block narrower than 128 columns -- the Wc = 32 rows of out_proj/o, k/v and down,
        // even at SKG 1) meets in `ws`; every slot is written before it is read, so it is never
        // cleared.
        size_t ws_bytes = 0;
        for (int64_t m0 = 0; m0 < M; m0 += kMaxChunkM) {
          const int m = static_cast<int>(std::min(kMaxChunkM, M - m0));
          const LinearTuning t = TrellisChunkTuning(w, m);
          if (t.SKG > 1 || t.WV * t.NPW * 32 < 128) {
            ws_bytes = std::max(ws_bytes, core::r4d::GemmTrellisWsBytes(m, static_cast<int>(N),
                                                                         t.SKG));
          }
        }
        if (ws_bytes > 0) {
          trellis_ws = arena.Alloc<float>(ws_bytes / sizeof(float), /*align_bytes=*/16);
        }
        break;
      }
    }
  }

  // Wide w8a16 prefill (unrotated, group 128, arch-opted-in via EnableW8WidePrefill): one WMMA launch over
  // all M rows instead of one launch per 64-row chunk (docs/w8a16.md 6.1; the rotated path's branch in
  // ApplyLinear). Numerics: the same u-order accumulation, per-group scale and single final rounding as
  // r4dx_gemm_w8a16_nt_m64 -- expect ~1e-7 norm diff, the accepted LT-path class. pre == nullptr only (a
  // fused producer's operand is for the chunked path).
  if (w.layout == Layout::kW8a16 && W8WidePrefillArmed() && pre == nullptr && M > 64 && K % 128 == 0 &&
      N % 16 == 0 && w.w8a16_group == 128 && !w.w8_wq.empty() && !w.w8_ws.empty()) {
    DebugProbe* const probe = DebugProbe::Linears();
    if (probe != nullptr) probe->MarkInput(s);
    r4dx_iqr_w8_gemm(reinterpret_cast<int64_t>(x), reinterpret_cast<int64_t>(w.w8_wq.data()),
                     reinterpret_cast<int64_t>(w.w8_ws.data()), reinterpret_cast<int64_t>(y),
                     static_cast<int>(M), static_cast<int>(K), static_cast<int>(N),
                     reinterpret_cast<int64_t>(s));
    return;
  }

  for (int64_t m0 = 0; m0 < M; m0 += w4_step) {
    const int m = static_cast<int>(std::min(w4_step, M - m0));
    const uint16_t* xc = x + m0 * K;
    uint16_t* yc = y + m0 * N;
    // Picked per sub-chunk (not once for the whole call): a decode call (M=1) and a prefill call
    // (M up to 64, chunked here into <=64-row slices) want different WV/SK/MB/NPW even for the
    // same (layout,N,K) -- PickTuning's table is keyed by the exact per-launch row count `m`, not
    // the caller's total `M` (see linear.h's PickTuning comment on M-band rounding). A trellis
    // chunk's pick is also checked against the linear's part boundary (TrellisChunkTuning).
    LinearTuning t = w.layout == Layout::kTrellis
                         ? TrellisChunkTuning(w, m)
                         : PickTuning(w.layout, N, K, std::min<int64_t>(m, kMaxChunkM),
                                      w.layout == Layout::kW8a16 ? w.w8a16_group : w.w4a16_group);
    // linear.h: the caller asked for normal weight loads (a cache hint; the same bits).
    if (temporal_weight_loads && w.layout == Layout::kTrellis) t.NT = 0;
    // ScopedW4a16WideRows (qwen4_moe GDN prefill only): two row tiles per block and normal weight loads -- 20-30% under the
    // fallback's MB 1 / NT 1 at N 10240 / 6144 / 2560 (tool_q4moe_gemm_sweep). MB and NT change no arithmetic.
    // At a wide launch (m >= 128, N >= 2048) three row tiles x four column tiles per wave (WV 2): ~10% over MB 2 / NPW 1 on these shapes.
    if (w4_step > kMaxChunkM && m > kRowTile && t.MB == 1 && t.NPW == 1) {
      t.NT = 0;
      if (m >= 128 && N >= 2048 && t.WV * 4 * t.SK <= 64) { t.MB = 3; t.NPW = 4; t.WV = 2; } else { t.MB = 2; }
    }
    // R4DX_PROFILE_LINEARS (debug_probe.h): the stamp between the input stage and the GEMM, inside
    // an open "gemm:" span only; one static pointer test otherwise.
    DebugProbe* const probe = DebugProbe::Linears();

    switch (w.layout) {
      case Layout::kBf16:
        core::r4d::GemmBf16NtM64(xc, w.bf16_w.data(), yc, m, static_cast<int>(K),
                                  static_cast<int>(N), t.WV, t.SK, t.MB, s);
        break;
      case Layout::kW4a16: {
        if (use_w4a8 && m >= w4a8_min_m) {
          const int g = w4_group_eff;
          core::r4d::W4a8QuantActBf16(g, xc, w4a8_a8_scratch, w4a8_sa_scratch, m,
                                      static_cast<int>(K), s);
          if (probe != nullptr) probe->MarkInput(s);
          int rg = 1, skw = 1;
          if (PickW4a8M256(N, K, m, g, &rg, &skw)) {
            core::r4d::GemmW4a8NtM256G(g, w4a8_a8_scratch, w4a8_sa_scratch, w.wq.data(),
                                        w.w4a16_wsz.data(), yc, m, static_cast<int>(K),
                                        static_cast<int>(N), rg, skw, s);
          } else {
            const LinearTuning tw = PickW4a8Tuning(N, K, m, g, t);
            core::r4d::GemmW4a8NtM64G(g, w4a8_a8_scratch, w4a8_sa_scratch, w.wq.data(),
                                       w.w4a16_wsz.data(), yc, m, static_cast<int>(K),
                                       static_cast<int>(N), tw.WV, tw.SK, tw.MB, tw.NPW, tw.NT, s);
          }
          break;
        }
        const uint16_t* a;
        if (have_pre) {
          a = reinterpret_cast<const uint16_t*>(pre->data) + m0 * K;
        } else {
          r4dx_model_cast_bf16_to_f16(reinterpret_cast<int64_t>(xc),
                                       reinterpret_cast<int64_t>(f16_scratch),
                                       static_cast<int64_t>(m) * K, reinterpret_cast<int64_t>(s));
          a = f16_scratch;
          if (probe != nullptr) probe->MarkInput(s);
        }
        // quant2 Q3 (docs/quant2.md section 5.1): a linear at the build's default group -- every
        // linear of a container without __metadata__.quant.w4a16.groups -- keeps the historical
        // entry, so the default path launches exactly the kernel it always did. Only a linear the
        // container packed at another group goes through the per-group entry.
        const int g = EffectiveW4a16Group(w.w4a16_group);
        if (g == DefaultW4a16Group()) {
          core::r4d::GemmW4a16NtM64(a, w.wq.data(), w.w4a16_wsz.data(), yc, m,
                                     static_cast<int>(K), static_cast<int>(N), t.WV, t.SK, t.MB,
                                     t.NPW, t.NT, s);
        } else {
          core::r4d::GemmW4a16NtM64G(g, a, w.wq.data(), w.w4a16_wsz.data(), yc, m,
                                      static_cast<int>(K), static_cast<int>(N), t.WV, t.SK, t.MB,
                                      t.NPW, t.NT, s);
        }
        break;
      }
      case Layout::kTrellis: {
        // docs/trellis-kernel.md 5.3 (v1): the input transform -- one launch for every part, A =
        // f16(H(x * suh_p) * 2^s / sqrt(128)) -- then one GEMM whose epilogue applies the output
        // side (FWHT, svh, 2^-s / sqrt(128), one bf16 rounding). Part 1 (mlp.gate_up's up) reads
        // its own A from output column part_n[0] on.
        const int parts = w.trellis_parts;
        const uint16_t* a0;
        const uint16_t* a1 = nullptr;
        if (trellis_pre) {
          const uint16_t* base = static_cast<const uint16_t*>(pre->data);
          a0 = base + m0 * K;
          if (parts > 1) a1 = base + pre->part_stride + m0 * K;
        } else {
          const int64_t part_stride = kMaxChunkM * K;
          const int64_t suh[2] = {reinterpret_cast<int64_t>(w.trellis_suh.data()),
                                  reinterpret_cast<int64_t>(w.trellis_suh.data() + K)};
          const int64_t out[2] = {reinterpret_cast<int64_t>(f16_scratch),
                                  reinterpret_cast<int64_t>(f16_scratch + part_stride)};
          r4dx_trellis_input_bf16(reinterpret_cast<int64_t>(xc), m, K, parts, suh, out,
                                  w.trellis_prescale_log2, reinterpret_cast<int64_t>(s));
          if (TrellisAStats* st = TrellisAStats::Get()) {
            st->Record(w, f16_scratch, parts, m, K, part_stride, s);
          }
          if (probe != nullptr) probe->MarkInput(s);
          a0 = f16_scratch;
          if (parts > 1) a1 = f16_scratch + part_stride;
        }
        // R4DX_FAKEQ_ACT (fake_quant_act.h): this chunk's operand, int8-rounded in place (per row, so the
        // chunking does not matter).
        if (t_fake_quant_act != 0) FakeQuantA(s, a0, a1, m, K, parts, t_fake_quant_act);
        const float out_scale = static_cast<float>(std::ldexp(1.0, -w.trellis_prescale_log2) /
                                                   std::sqrt(128.0));
        const int n_split = static_cast<int>(parts > 1 ? w.trellis_part_n[0] : N);
        // CONCURRENCY INVARIANT: w.trellis_tickets are this linear's own (trellis_ws is the
        // caller's arena scratch), and the split-group path's last-block-finishes protocol counts arrivals on them assuming no two
        // launches of THIS linear overlap. That holds because every launch of a Container's
        // linears is ordered on its Model's one stream (each TP / emulated rank loads its own
        // Container; the MTP head and lm_head are never trellis). Running a trellis linear on a
        // side stream, or sharing one Container between concurrently-running Models, would
        // miscount the tickets and corrupt the output silently -- key the tickets per stream
        // first (container.cpp AssignTrellisTickets).
        if (t_fake_quant_w != 0) {
          // R4DX_FAKEQ_W (fake_quant_w.h): the same launch, the decoded weights rounded to int8 (this is
          // also the kernel a one-token Prefill call and a decode step run: M = 1).
          CheckTrellisWScale(w);
          core::r4d::GemmTrellisNtM64Wq(a0, a1, n_split, w.trellis_w.data(), w.trellis_svh.data(), yc,
                                        trellis_ws, w.trellis_tickets, m, static_cast<int>(K),
                                        static_cast<int>(N), w.trellis_bits, t.WV, t.SK, t.MB, t.NPW,
                                        t.SKG, t.U, t.NT, out_scale, w.trellis_wscale.data(),
                                        w.trellis_wscale_gsh, s);
          break;
        }
        core::r4d::GemmTrellisNtM64(a0, a1, n_split, w.trellis_w.data(), w.trellis_svh.data(), yc,
                                    trellis_ws, w.trellis_tickets, m, static_cast<int>(K),
                                    static_cast<int>(N), w.trellis_bits, t.WV, t.SK, t.MB, t.NPW,
                                    t.SKG, t.U, t.NT, out_scale, s);
        break;
      }
      case Layout::kW8a16: {
        // docs/w8a16.md 4.4 / 6.1: one launch per <= 64-row chunk, A read as bf16 straight from x (the
        // kernel converts it to f16 in registers), no scratch, no tickets; the debug probe's MarkInput has
        // no input stage to mark. EpilogueForLayout is none, so `pre` never reaches here.
        if (w.w8_wq.empty() || w.w8_ws.empty() || w.w8a16_group <= 0) {
          throw std::runtime_error("r4dx::model::ApplyLinear: w8a16 weight [" + std::to_string(N) + ", " +
                                   std::to_string(K) + "] is not a loaded one (wq / ws / group)");
        }
        r4dx_gemm_w8a16_nt_m64(reinterpret_cast<int64_t>(xc), reinterpret_cast<int64_t>(w.w8_wq.data()),
                               reinterpret_cast<int64_t>(w.w8_ws.data()), reinterpret_cast<int64_t>(yc), m,
                               static_cast<int>(K), static_cast<int>(N), w.w8a16_group, t.WV, t.SK, t.MB, t.NPW,
                               t.NT, reinterpret_cast<int64_t>(s));
        break;
      }
      case Layout::kMxfp8:
        throw std::logic_error("r4dx::model::ApplyLinear: an mxfp8 linear reached the 64-row loop");
    }
  }
}

}  // namespace r4dx::model
