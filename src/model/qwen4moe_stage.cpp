#include "lt_gemm.h"
#include "qwen4moe_stage.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gdn_state.h"
#include "gdn_write_once.h"
#include "kernels/model_kernels.h"
#include "linear.h"
#include "r4dx/core/arena.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/pinned_buffer.hpp"
#include "r4dx/core/stream.hpp"
#include "r4dx/kernels/inkling2_kernels.h"
#include "r4dx/kernels/iqr_gemm.h"
#include "r4dx/kernels/lfm2_kernels.h"
#include "r4dx/kernels/w8a16_gemm.h"
#include "r4dx/kernels/kernels.h"
#include "r4dx/kernels/mxfp8_gemm.h"
#include "r4dx/kernels/tp_kernels.h"
#include "r4dx/model/attention/paged_kv_cache.hpp"
#include "r4dx/model/qwen4moe/common.h"
#include "r4dx/model/qwen4moe/fuse_flags.h"
#include "r4dx/model/qwen4moe/hc_bf16_gemm.h"
#include "r4dx/model/qwen4moe/hc_conn.h"
#include "r4dx/model/qwen4moe/hc_fused.h"
#include "r4dx/model/qwen4moe/hc_kernels.h"
#include "r4dx/model/qwen4moe/moe_block.h"
#include "r4dx/model/qwen4moe/moe_kernels.h"
#include "r4dx/model/qwen4moe/moe_trellis_grouped.h"
#include "r4dx/model/qwen4moe/moe_w4a16_grouped.h"
#include "r4dx/model/qwen4moe/moe_w4a4_decode.h"
#include "r4dx/model/qwen4moe/ple_layer.h"
#include "r4dx/model/qwen4moe/qsa.h"
#include "r4dx/model/qwen4moe/rank_edit.h"
#include "tp/tp_vocab.h"

namespace r4dx::model {

namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

constexpr const char* kCtx = "Qwen4MoeStage";

[[noreturn]] void Fail(const std::string& msg) { qwen4moe::Fail(kCtx, msg); }

using qwen4moe::Padded;

// The grouped decode MoE kernels (moe_trellis_decode.hip) are instantiated for (hidden, inter, shared_inter) in
// {(2560, 640, 640), (2048, 512, 512)}, <= 16 experts per token (s_ids[16], one lane each), <= 1024 experts (the route
// kernel's LDS row), trellis bits 3 or 4 for both projections. Anything else takes the host-routed MoE.
bool GroupedDecodeSupported(const Qwen4MoeConfig& cfg, const Qwen4MoeMoeTrellisPointers& p) {
  const auto bits_ok = [](int b) { return b == 3 || b == 4; };
  const bool geom_ok =
      (cfg.hidden_size == 2560 && cfg.moe_intermediate_size == 640 && cfg.shared_expert_intermediate_size == 640) ||
      (cfg.hidden_size == 2048 && cfg.moe_intermediate_size == 512 && cfg.shared_expert_intermediate_size == 512);
  return p.gate_up_w != nullptr && p.gate_up_suh != nullptr && p.gate_up_svh != nullptr && p.down_w != nullptr &&
         p.down_suh != nullptr && p.down_svh != nullptr && bits_ok(p.gate_up_bits) && bits_ok(p.down_bits) &&
         geom_ok && cfg.num_experts_per_tok >= 1 && cfg.num_experts_per_tok <= 16 && cfg.num_experts <= 1024;
}

// Trellis experts of the hidden-2048 geometry (Qwen4-35B-A3B; docs/qwen4moe-trellis425.md): the M-row kernels serve every row
// count, TP1 (expert width 512) and a TP2 rank (256), trellis bits 3 / 4 / 5 per class. R4DX_Q4_TQ_ROWS=0 falls back to the M = 1
// grouped decode (bits 3 / 4, TP1 only) plus the host-routed MoE for more rows.
constexpr int kTqSkgPairs = 128;  // pairs up to which the gate_up / down GEMMs split K over 4 groups (decode, verify, small batches)
bool TrellisRowsSupported(const Qwen4MoeConfig& cfg, const Qwen4MoeMoeTrellisPointers& p) {
  if (const char* e = std::getenv("R4DX_Q4_TQ_ROWS"); e != nullptr && std::strcmp(e, "0") == 0) return false;
  const auto bits_ok = [](int b) { return b == 3 || b == 4 || b == 5; };
  return p.gate_up_w != nullptr && p.gate_up_suh != nullptr && p.gate_up_svh != nullptr && p.down_w != nullptr &&
         p.down_suh != nullptr && p.down_svh != nullptr && bits_ok(p.gate_up_bits) && bits_ok(p.down_bits) &&
         cfg.hidden_size == 2048 && (cfg.moe_intermediate_size == 512 || cfg.moe_intermediate_size == 256) &&
         cfg.num_experts_per_tok >= 1 && cfg.num_experts_per_tok <= 16 && cfg.num_experts <= 1024;
}

// w4a4 experts: r4d_moe_w4a4_decode serves every row count with groups of <= 16
// rows (its tile rows), K and N whole 128-blocks, skg in {1, 2, 4}. The plan always groups by 16.
bool W4a4RowsSupported(const Qwen4MoeConfig& cfg, const Qwen4MoeMoeW4a4Pointers& p) {
  return p.gate_up_wq != nullptr && p.gate_up_wsz != nullptr && p.down_wq != nullptr &&
         p.down_wsz != nullptr && (cfg.hidden_size % 128) == 0 &&
         (cfg.moe_intermediate_size % 128) == 0 && cfg.num_experts_per_tok >= 1 &&
         cfg.num_experts_per_tok <= 16 && cfg.num_experts <= 1024;
}

bool GroupedW4a16Supported(const Qwen4MoeConfig& cfg, const Qwen4MoeMoeW4a16Pointers& p) {
  if (const char* e = std::getenv("R4DX_Q4_W4A16_GROUPED"); e != nullptr && std::strcmp(e, "0") == 0) return false;
  const auto group_ok = [](int g) { return g == 32 || g == 64; };
  return p.gate_up_wq != nullptr && p.gate_up_wsz != nullptr && p.down_wq != nullptr && p.down_wsz != nullptr &&
         group_ok(p.gate_up_group) && group_ok(p.down_group) && (cfg.hidden_size % 64) == 0 &&
         (cfg.moe_intermediate_size % 64) == 0 && cfg.num_experts_per_tok >= 1 && cfg.num_experts_per_tok <= 16 &&
         cfg.num_experts >= 1 && cfg.num_experts <= 1024;
}

// MXFP8 experts (docs/qwen4moe-fp8.md): the grouped MXFP8 MoE kernels (mxfp8_gemm.h) need K % 32, N % 16 and <= 256
// experts; the expert sort (r4dx_inkling2_moe_sort) caps a chunk at 65536 pairs, above kMoePlanMaxPairs.
bool GroupedMxfp8Supported(const Qwen4MoeConfig& cfg, const Qwen4MoeMoeMxfp8Pointers& p) {
  return p.gate_up_wq != nullptr && p.gate_up_ws != nullptr && p.down_wq != nullptr && p.down_ws != nullptr &&
         (cfg.hidden_size % 32) == 0 && (cfg.moe_intermediate_size % 32) == 0 && cfg.num_experts_per_tok >= 1 &&
         cfg.num_experts_per_tok <= 16 && cfg.num_experts >= 1 && cfg.num_experts <= 256;
}

bool GroupedW8a16Supported(const Qwen4MoeConfig& cfg, const Qwen4MoeMoeW8a16Pointers& p) {
  const auto group_ok = [](int g) { return g == 64 || g == 128; };
  return p.gate_up_wq != nullptr && p.gate_up_ws != nullptr && p.down_wq != nullptr && p.down_ws != nullptr &&
         group_ok(p.gate_up_group) && group_ok(p.down_group) && (cfg.hidden_size % p.gate_up_group) == 0 &&
         (cfg.moe_intermediate_size % p.down_group) == 0 && ((2 * cfg.moe_intermediate_size) % 16) == 0 &&
         (cfg.hidden_size % 16) == 0 && cfg.num_experts_per_tok >= 1 && cfg.num_experts_per_tok <= 16 &&
         cfg.num_experts >= 1 && cfg.num_experts <= 256;
}

// R4DX_Q4_PROF_SKIP=<comma list of hc,gdn,qsa,moe,experts,ar,head; IQR prefill: iqr_rot,iqr_main,iqr_bf16>: PROFILING ONLY (the output is garbage). The named blocks
// are not run, so the decode step's drop in wall time is their cost on the real (TP2) pipeline. Off when unset.
bool ProfSkip(const char* key) {
  static const std::string list = [] {
    const char* e = std::getenv("R4DX_Q4_PROF_SKIP");
    return e != nullptr ? "," + std::string(e) + "," : std::string();
  }();
  return !list.empty() && list.find("," + std::string(key) + ",") != std::string::npos;
}

// Default (R4DX_Q4_DEC_ROTSHARE=0 turns it off): decode / verify (not prefill) also rotate each block's input once
// (PreRotatedActivationScope), and the MLP block's one launch also writes the f32 rotation the iqrmad expert GEMV reads.
// Bit-identical (TP1 and TP2).
bool DecRotShare() {
  static const bool on = [] {
    const char* e = std::getenv("R4DX_Q4_DEC_ROTSHARE");
    return e == nullptr || std::string(e) != "0";
  }();
  return on;
}

int g_graph_printed = 0;  // R4DX_Q4_GRAPH_STATS: graphs whose kernel names were printed

// Records `record()` into a HIP graph on `s` and instantiates it into *exec. False (nothing recorded, stream usable)
// when capture cannot begin / end / instantiate. If `record` throws, the capture is ended and the partial graph
// destroyed before the exception propagates, so the stream is never left in capture mode.
template <class Record>
bool CaptureDecodeGraph(hipStream_t s, hipGraphExec_t* exec, Record&& record) {
  if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) != hipSuccess) return false;
  struct Guard {
    hipStream_t stream;
    bool capturing = true;
    hipGraph_t graph = nullptr;
    ~Guard() {
      if (capturing) static_cast<void>(hipStreamEndCapture(stream, &graph));
      if (graph != nullptr) static_cast<void>(hipGraphDestroy(graph));
    }
  } guard{s};
  record();
  guard.capturing = false;
  if (hipStreamEndCapture(s, &guard.graph) != hipSuccess) return false;
  static const bool stats = [] {
    const char* e = std::getenv("R4DX_Q4_GRAPH_STATS");
    return e != nullptr && e[0] == '1';
  }();
  if (stats) {  // R4DX_Q4_GRAPH_STATS=1: node census of every captured decode / verify graph (kernels vs everything else)
    size_t n = 0;
    if (hipGraphGetNodes(guard.graph, nullptr, &n) == hipSuccess && n > 0) {
      std::vector<hipGraphNode_t> nodes(n);
      size_t kern = 0, copy = 0, other = 0;
      if (hipGraphGetNodes(guard.graph, nodes.data(), &n) == hipSuccess) {
        for (size_t i = 0; i < n; ++i) {
          hipGraphNodeType t{};
          static_cast<void>(hipGraphNodeGetType(nodes[i], &t));
          if (t == hipGraphNodeTypeKernel) {
            ++kern;
            if (g_graph_printed < 2) {  // the kernel sequence of the first two graphs
              hipKernelNodeParams kp{};
              const char* name = nullptr;
              if (hipGraphKernelNodeGetParams(nodes[i], &kp) == hipSuccess) name = hipKernelNameRefByPtr(kp.func, nullptr);
              std::fprintf(stderr, "  [graph %d] %zu: %s grid %u,%u,%u block %u\n", g_graph_printed, i, name ? name : "?",
                           kp.gridDim.x, kp.gridDim.y, kp.gridDim.z, kp.blockDim.x);
            }
          }
          else if (t == hipGraphNodeTypeMemcpy || t == hipGraphNodeTypeMemset) ++copy;
          else ++other;
        }
      }
      std::fprintf(stderr, "[r4dx::model::Qwen4MoeStage] graph captured: %zu nodes (%zu kernels, %zu copies, %zu other)\n",
                   n, kern, copy, other);
      ++g_graph_printed;
    }
  }
  return hipGraphInstantiate(exec, guard.graph, nullptr, nullptr, 0) == hipSuccess;
}

// A non-owning bf16 linear over a container tensor (ApplyLinear reads .data() / .size() only).
QuantLinear BorrowedBf16Linear(const uint16_t* w, int64_t N, int64_t K, const char* what) {
  if (w == nullptr) Fail(std::string("missing weight ") + what);
  QuantLinear q;
  q.layout = Layout::kBf16;
  q.N = N;
  q.K = K;
  q.bf16_w = core::DeviceBuffer<uint16_t>::View(const_cast<uint16_t*>(w), static_cast<size_t>(N * K));
  return q;
}

}  // namespace

Qwen4MoeDeviceScope::Qwen4MoeDeviceScope(int device) {
  R4DX_HIP_CHECK(hipGetDevice(&previous_));
  if (previous_ != device) {
    R4DX_HIP_CHECK(hipSetDevice(device));
    changed_ = true;
  }
}

Qwen4MoeDeviceScope::~Qwen4MoeDeviceScope() {
  if (changed_) static_cast<void>(hipSetDevice(previous_));
}

// ---- one layer's runtime objects ------------------------------------------------------------------------------------
namespace {

struct LayerRt {
  int64_t index = 0;
  bool qsa = false;
  // runtime residual-writer edit (Qwen4MoeStageOptions::edit): B [hidden, edit_k] fp32 per block, empty = not edited
  int edit_k = 0;
  core::DeviceBuffer<float> edit_mixer, edit_moe;
  float edit_mixer_s = 0.0f, edit_moe_s = 0.0f;
  std::deque<QuantLinear> views;  // borrowed bf16 linears (stable addresses: HyperConn etc. keep pointers)
  std::unique_ptr<qwen4moe::HyperConn> hc_attn, hc_mlp;

  // GDN
  std::unique_ptr<GdnStateManager> gdn_states;
  std::unique_ptr<Qwen4MoeGdn> gdn;

  // QSA
  std::unique_ptr<qwen4moe::QsaLayerCore> qsa_core;
  std::unique_ptr<attention::PagedKvCache> kv;
  qwen4moe::QsaWeights qsa_w;
  const QuantLinear *qg = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *idx_qk = nullptr;

  // MoE
  qwen4moe::MoeWeights moe_w;
  const Qwen4MoeMoeRefs* moe_refs = nullptr;  // points into Impl::layer_refs
  bool grouped = false;                       // decode MoE takes the grouped trellis path (GroupedDecodeSupported)
  bool grouped_w4a16 = false;                 // decode & verify MoE takes the grouped w4a16 path (GroupedW4a16Supported)
  bool grouped_mx = false;  // with grouped_w4a16: the experts are MXFP8 (GroupedMxfp8Supported, docs/qwen4moe-fp8.md)
  bool grouped_w8 = false;  // with grouped_w4a16: plain W8A16 experts (GroupedW8a16Supported)
  bool grouped_iqr = false;  // with grouped_w4a16: IQR experts (iqrmad / rotated w8a16 + bf16 outliers), docs/qwen4moe-iqr.md
  bool grouped_tq = false;   // with grouped_w4a16: trellis experts through the M-row kernels (TrellisRowsSupported)
  bool grouped_w4a4 = false;  // with grouped_w4a16: w4a4 experts through r4d_moe_w4a4_decode (W4a4RowsSupported)
  // The router, shared gate_proj, shared up_proj and shared_gate weights stacked along N ([E | si | si | 16] rows, the last
  // block zero-padded): one GEMM over the same x for multi-row chunks (OPT-IN, R4DX_Q4_MOE_CAT=1: the wider GEMM picks other split-K / tiles, so it is NOT bit-exact; 32k KL 9e-3 vs the baseline, gate 1e-3). Empty (N == 0) = off.
  QuantLinear moe_cat;
  // PLE
  std::unique_ptr<qwen4moe::PleLayer> ple;
  core::DeviceBuffer<uint16_t> ple_ckpt;
  core::DeviceBuffer<uint16_t> ple_spec_pre;
  core::DeviceBuffer<uint16_t> ple_spec_gvn;

  // Batched decode (Qwen4MoeStageOptions::batch_slots): the state of the batch slots next to the single sequence's above.
  std::unique_ptr<GdnStateManager> gdn_batch;                         // GDN: batch_slots sequences, window 1 (physical slot s + 1)
  std::vector<std::unique_ptr<attention::PagedKvCache>> kv_slots;     // QSA: one fp8 paged cache per slot (batch_ctx tokens)
  std::vector<std::unique_ptr<qwen4moe::QsaSeqState>> qsa_slots;      // QSA: raw / block index keys + rope table per slot
  core::DeviceBuffer<uint16_t> ple_slots;                             // PLE: [batch_slots][StateElems] conv states

  // Steady-state decode & speculative verify HIP Graphs
  struct VerifyGraphSlot {
    hipGraphExec_t exec = nullptr;
    uint32_t fuse_mask = 0;
    const uint16_t* tap_dest_dev = nullptr;
  };
  static constexpr int kMaxVerifyGraphT = 8;
  hipGraphExec_t decode_graph_exec = nullptr;
  hipGraphExec_t moe_graph_exec = nullptr;
  uint32_t graph_fuse_mask = 0;  // qwen4moe::FuseMask() the two graphs were captured under
  const uint16_t* graph_tap_dest_dev = nullptr;
  VerifyGraphSlot verify_decode_exec[kMaxVerifyGraphT + 1][2] = {};
  VerifyGraphSlot verify_moe_exec[kMaxVerifyGraphT + 1][2] = {};

  ~LayerRt() {
    if (decode_graph_exec) (void)hipGraphExecDestroy(decode_graph_exec);
    if (moe_graph_exec) (void)hipGraphExecDestroy(moe_graph_exec);
    for (int t = 0; t <= kMaxVerifyGraphT; ++t) {
      for (int p = 0; p < 2; ++p) {
        if (verify_decode_exec[t][p].exec) (void)hipGraphExecDestroy(verify_decode_exec[t][p].exec);
        if (verify_moe_exec[t][p].exec) (void)hipGraphExecDestroy(verify_moe_exec[t][p].exec);
      }
    }
  }
};

}  // namespace

struct Qwen4MoeStage::Impl {
  Qwen4MoeStageOptions opt;
  Qwen4MoeConfig cfg;
  int device = 0;
  int64_t first = 0, end = 0;
  int64_t hidden = 0, wide = 0, hc = 0, vocab = 0;
  // --tp 2: this rank's endpoint and its slice of the vocabulary (vocab_local == vocab, vocab_offset == 0 at TP=1)
  core::TpComm* comm = nullptr;
  int64_t vocab_local = 0, vocab_offset = 0;
  core::DeviceBuffer<int32_t> argmax_pair_dev;  // [2]: {local index, value bits} of the local argmax (TP)
  std::vector<float> gather_shard_host;
  tp::SubmitBounder submit;  // inert unless TP with tp_submit_layers > 0
  int64_t submit_layers = 0;

  core::Stream stream;
  // A hipBLASLt kernel (lt_gemm.h) on a queue makes every later decode dispatch on that queue slower (~4% decode; cause
  // unknown, not scratch). So prefill-sized steps (LtEnabled(rows)) run on a second stream: UseStreamFor swaps the two at a
  // step's first call, with one event join, and everything else keeps reading `stream` at call time.
  core::Stream stream_other;
  bool on_lt_stream = false;
  hipEvent_t swap_ev = nullptr;
  void UseStreamFor(int64_t rows) {
    const bool want = LtEnabled(rows);
    if (want == on_lt_stream) return;
    if (swap_ev == nullptr) R4DX_HIP_CHECK(hipEventCreateWithFlags(&swap_ev, hipEventDisableTiming));
    R4DX_HIP_CHECK(hipEventRecord(swap_ev, stream.get()));
    std::swap(stream, stream_other);
    R4DX_HIP_CHECK(hipStreamWaitEvent(stream.get(), swap_ev, 0));
    on_lt_stream = want;
  }
  core::Arena arena;          // per-block scratch (reset between blocks)
  core::Arena expert_arena;   // ApplyLinear scratch of ONE expert GEMM (reset before each, see RunMoe)

  core::DeviceBuffer<uint16_t> h;        // residual [max_rows, hc * hidden]
  core::DeviceBuffer<uint16_t> x;        // block input [max_rows, hidden]
  core::DeviceBuffer<uint16_t> blk;      // block output [max_rows, hidden]
  core::DeviceBuffer<uint16_t> inj;      // injection weights [max_rows, hc]
  core::DeviceBuffer<uint16_t> hc_norm_buf;  // fused InjectAndNorm output [<=64, hc * hidden]
  core::DeviceBuffer<float> hc_pf_inv;       // fused prefill InjectAndStats inv [max_rows, hc]
  core::DeviceBuffer<uint16_t> emb_in;   // embedding rows [max_rows, hidden]
  core::DeviceBuffer<int32_t> iota;      // 0 .. max_rows - 1
  core::DeviceBuffer<uint16_t> ple_emb;  // n-gram rows [max_rows, ple_embed_dim]
  core::DeviceBuffer<int32_t> positions; // [max_rows]
  core::PinnedBuffer<int32_t> positions_host;

  GdnControlCache control;
  std::unique_ptr<qwen4moe::MoeBlockBase> moe;
  std::vector<Qwen4MoeLayerRefs> layer_refs;
  std::vector<std::unique_ptr<LayerRt>> layers;
  bool has_ple = false, has_qsa = false;
  int64_t decode_steps_seen = 0;
  int64_t mtp_draft_steps_seen = 0;
  int verify_seen_count[LayerRt::kMaxVerifyGraphT + 1][2] = {};
  hipGraphExec_t mtp_tail_graph_exec = nullptr;
  uint32_t mtp_tail_fuse_mask = 0;
  core::DeviceBuffer<uint16_t> mtp_logits_bf16;
  core::DeviceBuffer<int32_t> argmax_tok_dev;  // [spec_window] TP device argmax output
  // head
  std::optional<Qwen4MoeHeadRefs> head_refs;
  std::unique_ptr<qwen4moe::HyperConn> hc_final;
  std::deque<QuantLinear> head_views;          // the final mixer's borrowed bf16 linears
  core::DeviceBuffer<float> logits_dev;        // [vocab] fp32, the last head call's row
  core::DeviceBuffer<int32_t> argmax_dev;      // [1]
  core::PinnedBuffer<int32_t> greedy_host;     // [1]
  core::DeviceBuffer<int32_t> summary_ids_dev;   // [K]
  core::DeviceBuffer<float> summary_vals_dev;    // [K]
  core::DeviceBuffer<float> summary_lse_dev;     // [1]
  core::DeviceBuffer<uint8_t> topk_ws;           // r4dx_topk_lse_workspace_bytes()
  core::DeviceBuffer<uint16_t> logits_all;       // capture mode: [max_rows, vocab] bf16

  // Batched decode: the slot table size / tokens per slot, the bytes of state held, and the per-step metadata (device int32 +
  // pinned host twin): positions [16], rope rows [16][3], GDN cu_seqlens [17], cache_idx [16], sidx [16].
  int batch_slots = 0;
  int64_t batch_ctx = 0;
  int64_t batch_bytes = 0;
  static constexpr int kBmPos = 0, kBmRope = 16, kBmCu = 64, kBmCidx = 96, kBmSidx = 112, kBmInts = 128;
  core::DeviceBuffer<int32_t> bmeta;
  core::PinnedBuffer<int32_t> bmeta_host;
  void UploadBatchMeta(const Qwen4MoeBatchRows& b);
  void RunQsaBatch(LayerRt& L, const Qwen4MoeChunk& c);
  // The per-row head buffers (logits_rows & co) exist for a speculative window or for batched decode; their capacity in rows.
  bool rows_head = false;
  int64_t head_rows_cap = 1;
  std::vector<int32_t> ArgmaxRows(int64_t rows);
  // per row r: inv_t[r] > 0 ? inv_t[r] : 1 when inv_t != null, else `uniform`
  std::vector<kernels::RowSummary> SummaryRows(int64_t rows, const float* inv_t, float uniform);

  // Speculative verify window (spec_window > 1)
  int64_t spec_window = 1;
  GdnPendingBook book;
  bool num_accepted_valid = false;
  int64_t last_committed = 1;
  core::DeviceBuffer<int32_t> num_accepted_dev;
  core::PinnedBuffer<int32_t> num_accepted_host;
  core::DeviceBuffer<float> logits_rows;          // [spec_window, vocab_local]
  core::DeviceBuffer<int32_t> argmax_rows_dev;    // [spec_window * (comm ? 2 : 1)]
  core::PinnedBuffer<int32_t> argmax_rows_host;   // [spec_window * (comm ? 2 : 1)]
  core::DeviceBuffer<int32_t> summary_rows_ids_dev;   // [spec_window * R4DX_TOPK_LSE_K]
  core::DeviceBuffer<float> summary_rows_vals_dev;    // [spec_window * R4DX_TOPK_LSE_K]
  core::DeviceBuffer<float> summary_rows_lse_dev;     // [spec_window]
  core::PinnedBuffer<int32_t> summary_rows_ids_host;
  core::PinnedBuffer<float> summary_rows_vals_host;
  core::PinnedBuffer<float> summary_rows_lse_host;

  // Optional MTP head (HasMtp())
  std::optional<Qwen4MoeMtpRefs> mtp_refs;
  std::unique_ptr<LayerRt> mtp_layer;
  std::unique_ptr<qwen4moe::HyperConn> mtp_hc_final;
  std::deque<QuantLinear> mtp_head_views;
  QuantLinear mtp_fc_emb;
  QuantLinear mtp_fc_hid;
  core::DeviceBuffer<uint16_t> mtp_seed;
  core::DeviceBuffer<uint16_t> mtp_seed_ckpt;
  core::DeviceBuffer<uint16_t> mtp_h;
  core::DeviceBuffer<uint16_t> mtp_emb_in;
  core::PinnedBuffer<uint16_t> mtp_emb_host;
  core::DeviceBuffer<int32_t> mtp_pos_dev;
  core::PinnedBuffer<int32_t> mtp_pos_host;
  // MtpDraft's own staging (one row), so a draft never overwrites rows MtpPrimeKv's copies may still be reading
  core::PinnedBuffer<uint16_t> mtp_draft_emb_host;
  core::PinnedBuffer<int32_t> mtp_draft_pos_host;
  // Recorded after MtpPrimeKv's uploads: the next MtpPrimeKv waits for it before rewriting mtp_emb_host / mtp_pos_host
  hipEvent_t mtp_staging_ev = nullptr;
  bool mtp_staging_pending = false;
  // Grouped Trellis decode MoE buffers (M=1, zero CPU-GPU sync)
  core::DeviceBuffer<uint16_t> dmoe_logits;
  core::DeviceBuffer<int32_t> dmoe_ids;
  core::DeviceBuffer<float> dmoe_weights;
  core::DeviceBuffer<int32_t> dmoe_ids_sorted;
  core::DeviceBuffer<float> dmoe_weights_sorted;
  core::DeviceBuffer<uint16_t> dmoe_a0_gu;
  core::DeviceBuffer<uint16_t> dmoe_a1_gu;
  core::DeviceBuffer<uint16_t> dmoe_gu;
  core::DeviceBuffer<float> dmoe_ws_gu;
  core::DeviceBuffer<uint16_t> dmoe_a0_down;
  core::DeviceBuffer<uint16_t> dmoe_yp;
  core::DeviceBuffer<float> dmoe_ws_down;
  core::DeviceBuffer<uint16_t> dmoe_shared_g;
  core::DeviceBuffer<uint16_t> dmoe_shared_u;
  core::DeviceBuffer<uint16_t> dmoe_shared_h;
  core::DeviceBuffer<uint16_t> dmoe_shared_y;
  core::DeviceBuffer<uint16_t> dmoe_shared_gate_logit;
  // Split-group tickets of the grouped GEMVs: the kernels index them at expert * 10 (gate_up) / expert * 20 (down), so
  // they are dedicated [experts * 10] / [experts * 20] arrays (not a slice of the Container's interleaved tickets).
  core::DeviceBuffer<uint32_t> dmoe_tickets_gu, dmoe_tickets_down;

  // Grouped W4A16 MoE buffers, zero CPU-GPU sync: decode & verify (M = 1..16, GroupedMoePlanRows) and prefill chunks
  // (M up to w4moe_prefill_rows, GroupedMoePlanLarge). R4DX_Q4_PREFILL_HOST_MOE=1 sends prefill back to the host-routed MoE.
  int64_t w4moe_max_rows = 0;
  int64_t w4moe_prefill_rows = 0;
  core::DeviceBuffer<int32_t> w4moe_counts;  // GroupedMoePlanLarge scratch [experts]
  core::DeviceBuffer<uint16_t> w4moe_logits;
  core::DeviceBuffer<int32_t> w4moe_ids;
  core::DeviceBuffer<float> w4moe_weights;
  core::DeviceBuffer<int32_t> w4moe_plan;
  core::DeviceBuffer<uint16_t> w4moe_x_f16;
  core::DeviceBuffer<uint16_t> w4moe_gu;
  core::DeviceBuffer<uint16_t> w4moe_h_f16;
  core::DeviceBuffer<uint16_t> w4moe_yp;
  core::DeviceBuffer<uint16_t> w4moe_shared_g;
  core::DeviceBuffer<uint16_t> w4moe_shared_u;
  core::DeviceBuffer<uint16_t> w4moe_shared_h;
  core::DeviceBuffer<uint16_t> w4moe_shared_y;
  core::DeviceBuffer<uint16_t> w4moe_shared_gate_logit;
  int64_t cat_n = 0;                            // widest LayerRt::moe_cat (0 = none built)
  bool moe_cat_rows = false;                     // R4DX_Q4_MOE_CAT=1: multi-row chunks take moe_cat too (not bit-exact)
  core::DeviceBuffer<uint16_t> w4moe_cat_out;   // [rows, cat_n]: the concatenated GEMM's output
  // MXFP8 experts (docs/qwen4moe-fp8.md): the expert sort + gathered rows of the grouped prefill GEMM.
  core::DeviceBuffer<int32_t> mx_counts, mx_offsets, mx_sorted, mx_pos;
  core::DeviceBuffer<uint16_t> mx_xs;
  core::DeviceBuffer<uint16_t> iqr_rot;      // IQR: rotated bf16 rows, kPairs * max(hidden, moe_inter)
  core::DeviceBuffer<uint16_t> iqr_act_rot;  // IQR prefill: rotated silu(gate)*up rows, kPairs * moe_inter (keeps iqr_rot intact for dual complement)
  core::DeviceBuffer<float> iqr_rot_f32;     // IQR decode: rotated f32 rows, 128 * max(hidden, moe_inter)
  core::DeviceBuffer<uint16_t> iqr_xrot;     // IQR prefill: the block's rotated rows (kRows * hidden), gathered after
  bool iqr_xrot_valid = false;               // true while iqr_xrot holds rot128(x[0..T)) for the current block
  bool iqr_xrot_f32_valid = false;           // DecRotShare: iqr_rot_f32 holds the f32 rot128(x[0..T)) for this block
  void RunMoeExpertsMxfp8(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl, int64_t gate_ld, uint16_t* blkr);
  void RunMoeExpertsW8a16(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl, int64_t gate_ld, uint16_t* blkr);
  void RunMoeExpertsIqr(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl, int64_t gate_ld, uint16_t* blkr);
  // trellis experts (hidden 2048), every row count through the M-row kernels (docs/qwen4moe-trellis425.md)
  core::DeviceBuffer<uint16_t> tq_a0, tq_a1, tq_a0d;  // fp16 transformed inputs: kPairs * hidden (x2), kPairs * moe_inter
  core::DeviceBuffer<uint32_t> tq_a4_gu, tq_a4_down;  // w4a4 grouped A4: the quant_act fragment maps over kPairs rows
  core::DeviceBuffer<float> tq_sa_gu, tq_sa_down;     // w4a4 grouped SA: [K/128][kPairs] scales of the same launches
  core::DeviceBuffer<float> tq_ws;                   // split-group sums (skg 4): kTqSkgPairs * 4 * 16 * max(2 * inter, hidden)
  core::DeviceBuffer<uint32_t> tq_tickets;           // kTqSkgPairs * max(2 * inter, hidden) / 128, zeroed once
  void RunMoeExpertsTrellis(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl, int64_t gate_ld,
                            uint16_t* blkr);
  void RunMoeExpertsW4a4(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl, int64_t gate_ld,
                         uint16_t* blkr);

  void RunMoeGroupedDecode(LayerRt& L);
  void RunMoeGroupedW4a16(LayerRt& L, int64_t rows, int64_t row0 = 0);
  void RunMlpDecode(LayerRt& L);  // MLP-side Prep -> grouped MoE -> Inject for one decode token
  void RunMlpSmall(LayerRt& L, int64_t T, bool pre_normed, const uint16_t* next_norm_w, float next_norm_eps);
  // DecRotShare (decode / verify): rot128 x[0..T) once into iqr_xrot (dual: also f32 into iqr_rot_f32 and set
  // iqr_xrot_f32_valid) and declare it in `scope`. No-op when off or the buffers do not fit.
  void DecodeRotShare(std::optional<PreRotatedActivationScope>& scope, int64_t T, bool dual) {
    if (!DecRotShare() || iqr_xrot.empty() || static_cast<size_t>(T * hidden) > iqr_xrot.size()) return;
    const hipStream_t s = stream.get();
    dual = dual && T <= 128 && !iqr_rot_f32.empty();
    if (dual) {
      r4dx_iqr_rot128_dual(reinterpret_cast<int64_t>(x.data()), reinterpret_cast<int64_t>(iqr_xrot.data()),
                           reinterpret_cast<int64_t>(iqr_rot_f32.data()), T, hidden, reinterpret_cast<int64_t>(s));
    } else {
      r4dx_iqr_rot128_bf16(reinterpret_cast<int64_t>(x.data()), reinterpret_cast<int64_t>(iqr_xrot.data()), T, hidden,
                           reinterpret_cast<int64_t>(s));
    }
    scope.emplace(x.data(), iqr_xrot.data(), T, hidden);
    iqr_xrot_f32_valid = dual;
  }
  // The decode step's [router | shared gate | shared up] as ONE bf16 GEMV over L.moe_cat's first E + 2 si rows. A bf16
  // GEMV's output row depends on its split-K SK only (the per-split WMMA chain and the split sum order), so this is
  // bit-identical to the three separate launches when all three pick the same SK (checked here; true for every fallback
  // tuning at K = hidden). R4DX_Q4_DEC_CAT=0 restores the separate launches.
  bool DecodeCat(const LayerRt& L, int64_t E, int64_t si) const {
    static const bool off = [] {
      const char* e = std::getenv("R4DX_Q4_DEC_CAT");
      return e != nullptr && e[0] == '0';
    }();
    if (off || L.moe_cat.N < E + 2 * si || w4moe_cat_out.size() < static_cast<size_t>(E + 2 * si)) return false;
    const int64_t H = L.moe_cat.K;
    const LinearTuning tr = PickTuning(Layout::kBf16, E, H, 1), tg = PickTuning(Layout::kBf16, si, H, 1);
    return tr.SK == tg.SK && L.moe_w.shared_gate_proj->layout == Layout::kBf16 &&
           L.moe_w.shared_up_proj->layout == Layout::kBf16 && L.moe_w.router->layout == Layout::kBf16 &&
           (H % 256) == 0 && (E % 16) == 0 && (si % 16) == 0;
  }
  bool UseHcInjNorm(int64_t T) const {
    return !capture && T >= 1 && T <= 64 && (qwen4moe::FuseMask() & qwen4moe::kFuseHcInjNorm) != 0;
  }

  Qwen4MoeCaptureFn capture;
  double last_run_ms = 0, last_head_ms = 0, last_ple_wait_ms = 0;
  int64_t last_first_pos = 0;  // first position of the chunk RunLayers ran last (the head's capture rows start there)
  // R4DX_Q4_PROFILE (SetProfile): a hipEvent pair around RunLayers and one around the argmax head on the stage's stream
  hipEvent_t ev_begin = nullptr, ev_end = nullptr, hev_begin = nullptr, hev_end = nullptr;
  bool profile_recorded = false, head_profile_recorded = false;
  // R4DX_Q4_PROFILE: GPU idle between steps. ev_pre at LoadEmbedding; tail[] = the last two head ends (a ring).
  hipEvent_t ev_pre = nullptr, tail[2] = {nullptr, nullptr};
  int tail_next = 0, tails_recorded = 0;
  bool pre_recorded = false;
  void RecordTail() {
    if (tail[0] == nullptr) return;
    R4DX_HIP_CHECK(hipEventRecord(tail[tail_next], stream.get()));
    tail_next ^= 1;
    ++tails_recorded;
  }

  // R4DX_Q4_PREFILL_PROFILE=1: a hipEvent at every phase boundary of a prefill chunk; after the chunk's closing
  // synchronize the gap before each mark is added to that mark's phase. Summed over the chunks and printed to stderr (one
  // line per stage) by Reset() and the destructor. Each event costs a few us of GPU time: use it for the breakdown, not tok/s.
  bool pf_on = false;
  bool pf_sync = false;  // R4DX_Q4_PREFILL_PROFILE=2: synchronize before every mark (exact per-phase attribution, slower)
  bool dp_on = false;    // R4DX_Q4_DECODE_PROFILE=1: same per-phase marks on decode / verify steps
  bool dp_sync = false;  // R4DX_Q4_DECODE_PROFILE=2: synchronize before every mark on decode / verify
  bool mark_sync = false;
  bool pf_active = false;  // the current chunk is being profiled
  std::vector<hipEvent_t> pf_pool;
  std::vector<std::pair<const char*, hipEvent_t>> pf_marks;
  std::vector<std::pair<std::string, double>> pf_ms;  // phase -> ms, first-seen order
  int64_t pf_rows = 0, pf_chunks = 0;
  double pf_wall_ms = 0;
  std::vector<std::pair<std::string, double>> dp_ms;  // decode/verify phase -> ms, first-seen order
  int64_t dp_rows = 0, dp_chunks = 0;
  double dp_wall_ms = 0;
  std::function<void(const char*)> pf_mark_fn;

  // Ends the phase `phase` on the stream (the first mark of a chunk only opens it).
  void PfMark(const char* phase) {
    if (!pf_active) return;
    const size_t i = pf_marks.size();
    if (i == pf_pool.size()) {
      hipEvent_t e = nullptr;
      R4DX_HIP_CHECK(hipEventCreate(&e));
      pf_pool.push_back(e);
    }
    if (mark_sync) R4DX_HIP_CHECK(hipStreamSynchronize(stream.get()));
    R4DX_HIP_CHECK(hipEventRecord(pf_pool[i], stream.get()));
    pf_marks.emplace_back(phase, pf_pool[i]);
  }
  void PfCollect(int64_t rows, double wall_ms) {
    for (size_t i = 1; i < pf_marks.size(); ++i) {
      float ms = 0;
      R4DX_HIP_CHECK(hipEventElapsedTime(&ms, pf_marks[i - 1].second, pf_marks[i].second));
      const char* name = pf_marks[i].first;
      auto it = std::find_if(pf_ms.begin(), pf_ms.end(), [&](const auto& p) { return p.first == name; });
      if (it == pf_ms.end()) {
        pf_ms.emplace_back(name, ms);
      } else {
        it->second += ms;
      }
    }
    pf_marks.clear();
    pf_rows += rows;
    ++pf_chunks;
    pf_wall_ms += wall_ms;
  }
  void DpCollect(int64_t rows, double wall_ms) {
    for (size_t i = 1; i < pf_marks.size(); ++i) {
      float ms = 0;
      R4DX_HIP_CHECK(hipEventElapsedTime(&ms, pf_marks[i - 1].second, pf_marks[i].second));
      const char* name = pf_marks[i].first;
      auto it = std::find_if(dp_ms.begin(), dp_ms.end(), [&](const auto& p) { return p.first == name; });
      if (it == dp_ms.end()) {
        dp_ms.emplace_back(name, ms);
      } else {
        it->second += ms;
      }
    }
    pf_marks.clear();
    dp_rows += rows;
    ++dp_chunks;
    dp_wall_ms += wall_ms;
  }
  void PfReport() noexcept {
    if (pf_chunks == 0) return;
    double gpu = 0;
    for (const auto& p : pf_ms) gpu += p.second;
    std::string line;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "rows %lld, chunks %lld, wall %.1f ms, gpu %.1f ms |", static_cast<long long>(pf_rows),
                  static_cast<long long>(pf_chunks), pf_wall_ms, gpu);
    line += buf;
    auto sorted = pf_ms;
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    for (const auto& p : sorted) {
      std::snprintf(buf, sizeof(buf), " %s %.1f (%.1f%%)", p.first.c_str(), p.second, gpu > 0 ? 100.0 * p.second / gpu : 0.0);
      line += buf;
    }
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeStage] prefill profile, layers [%lld, %lld) device %d: %s\n",
                 static_cast<long long>(first), static_cast<long long>(end), device, line.c_str());
    pf_ms.clear();
    pf_rows = pf_chunks = 0;
    pf_wall_ms = 0;
  }
  void DpReport() noexcept {
    if (dp_chunks == 0) return;
    double gpu = 0;
    for (const auto& p : dp_ms) gpu += p.second;
    std::string line;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "rows %lld, steps %lld, wall %.1f ms, gpu %.1f ms |", static_cast<long long>(dp_rows),
                  static_cast<long long>(dp_chunks), dp_wall_ms, gpu);
    line += buf;
    auto sorted = dp_ms;
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    for (const auto& p : sorted) {
      std::snprintf(buf, sizeof(buf), " %s %.3f (%.1f%%)", p.first.c_str(), p.second, gpu > 0 ? 100.0 * p.second / gpu : 0.0);
      line += buf;
    }
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeStage] decode/verify profile, layers [%lld, %lld) device %d: %s\n",
                 static_cast<long long>(first), static_cast<long long>(end), device, line.c_str());
    dp_ms.clear();
    dp_rows = dp_chunks = 0;
    dp_wall_ms = 0;
  }

  ~Impl() {
    if (mtp_tail_graph_exec) static_cast<void>(hipGraphExecDestroy(mtp_tail_graph_exec));
    for (hipEvent_t e : {ev_begin, ev_end, hev_begin, hev_end, ov_done[0], ov_done[1], ov_ar[0], ov_ar[1], ev_pre, tail[0], tail[1], mtp_staging_ev, swap_ev}) {
      if (e != nullptr) static_cast<void>(hipEventDestroy(e));
    }
    for (hipEvent_t e : pf_pool) static_cast<void>(hipEventDestroy(e));
  }

  void Cap(int64_t layer, const char* suffix, const void* dev, Qwen4MoeCapture::Dtype dt, int64_t rows, int64_t cols,
           int64_t first_pos, bool on_host = false) {
    if (!capture) return;
    Qwen4MoeCapture c;
    c.name = layer >= 0 ? "layer" + std::to_string(layer) + "." + suffix : std::string(suffix);
    c.dev = dev;
    c.dtype = dt;
    c.rows = rows;
    c.cols = cols;
    c.first_pos = first_pos;
    c.stream = stream.get();
    c.on_host = on_host;
    capture(c);
  }
  void CapBf16(int64_t layer, const char* suffix, const void* dev, int64_t rows, int64_t cols, int64_t first_pos) {
    Cap(layer, suffix, dev, Qwen4MoeCapture::Dtype::kBf16, rows, cols, first_pos);
  }

  void CollapseWindow() {
    if (spec_window <= 1) return;
    if (book.Pending()) {
      for (auto& lp : layers) {
        if (lp->gdn_states) lp->gdn_states->Materialize(0, book.Count(), stream);
      }
    }
    book.Clear();
    if (num_accepted_valid && last_committed > 1) {
      for (auto& lp : layers) {
        if (lp->gdn_states) lp->gdn_states->ShiftConv(0, last_committed, stream);
      }
    }
    num_accepted_valid = false;
    last_committed = 1;
  }
  void ResetSpec() {
    num_accepted_valid = false;
    last_committed = 1;
    book.Clear();
  }
  void WriteNumAccepted(int32_t n, bool plain_step = false) {
    qwen4moe::Check(kCtx, q4x_write_i32(num_accepted_dev.data(), plain_step ? 1 : n, stream.get()), "write num accepted");
  }

  // ---- DFlash2 drafter taps (SetTapDest / SetTapDestDev) ----
  std::vector<int64_t> tap_layers, tap_slots;
  Qwen4MoeTapMode tap_mode = Qwen4MoeTapMode::kMix;
  int64_t tap_ring = 0;
  uint16_t* tap_dest = nullptr;      // pinned host [n_slots][tap_ring][hidden]; null = host capturing off
  uint16_t* tap_dest_dev = nullptr;  // device [n_slots][tap_ring][hidden]; non-null = on-device ring (zero D2H)
  std::unique_ptr<qwen4moe::HyperConn> tap_mix;
  std::deque<QuantLinear> tap_views;
  core::DeviceBuffer<uint16_t> tap_out;  // [max_rows, hidden]: the reduced rows of the tap being captured
  core::DeviceBuffer<uint16_t> tap_inj;  // [max_rows, hc]: scratch of kAttn's Prep
  int TapIndex(int64_t layer) const {
    for (size_t i = 0; i < tap_layers.size(); ++i) {
      if (tap_layers[i] == layer) return static_cast<int>(i);
    }
    return -1;
  }
  // Reduces the residual entering layer `L` (m.h, `c.rows` rows) to [rows, hidden] and copies the rows >= c.tap_row_lo to the host
  // ring (async). Everything is enqueued on the stage stream, before the layer's own work, so m.h is not yet modified.
  void Tap(LayerRt& L, int tap, const Qwen4MoeChunk& c) {
    const hipStream_t s = stream.get();
    const int64_t T = c.rows;
    const int64_t lo = std::max<int64_t>(std::max<int64_t>(c.tap_row_lo, 0), T - tap_ring);
    const int64_t n = T - lo;
    if (n <= 0) return;
    const uint16_t* src = h.data() + lo * wide;
    uint16_t* out = tap_out.data();
    arena.Reset();
    switch (tap_mode) {
      case Qwen4MoeTapMode::kMix:
        tap_mix->Mix(s, arena, src, n, out);
        break;
      case Qwen4MoeTapMode::kMean:
      case Qwen4MoeTapMode::kSum:
      case Qwen4MoeTapMode::kS0:
        qwen4moe::Check(kCtx,
                        q4x_hc_reduce_bf16(src, out, n, static_cast<int>(hc), static_cast<int>(hidden),
                                           tap_mode == Qwen4MoeTapMode::kMean ? 0 : tap_mode == Qwen4MoeTapMode::kSum ? 1 : 2, s),
                        "dflash tap reduce");
        break;
      case Qwen4MoeTapMode::kAttn:
        L.hc_attn->Prep(s, arena, src, n, out, tap_inj.data());
        break;
    }
    arena.Reset();
    const int64_t p0 = c.first_pos + lo;
    if (tap_dest_dev != nullptr) {
      uint16_t* base = tap_dest_dev + static_cast<int64_t>(tap_slots[static_cast<size_t>(tap)]) * tap_ring * hidden;
      qwen4moe::Check(kCtx,
                      q4x_tap_ring_write_bf16(out, base, nullptr, p0, n, tap_ring, static_cast<int>(hidden), s),
                      "dflash tap ring write");
      return;
    }
    const int64_t slot0 = p0 % tap_ring;
    const int64_t n1 = std::min<int64_t>(n, tap_ring - slot0);
    uint16_t* base = tap_dest + static_cast<int64_t>(tap_slots[static_cast<size_t>(tap)]) * tap_ring * hidden;
    R4DX_HIP_CHECK(hipMemcpyAsync(base + slot0 * hidden, out, static_cast<size_t>(n1 * hidden) * 2, hipMemcpyDeviceToHost, s));
    if (n > n1) {
      R4DX_HIP_CHECK(hipMemcpyAsync(base, out + n1 * hidden, static_cast<size_t>((n - n1) * hidden) * 2, hipMemcpyDeviceToHost, s));
    }
  }

  void RunGdn(LayerRt& L, const Qwen4MoeChunk& c);
  // `row0`: the rows [row0, row0 + T) of x / blk (RunQsa's pieces of a long chunk); 0 for the MTP layer.
  void RunQsaOn(LayerRt& L, int64_t first_pos, int64_t T, const int32_t* pos_dev, const int32_t* rope_dev, bool run_o_proj,
                int64_t row0 = 0, uint16_t* out_base = nullptr, const qwen4moe::QsaLayerCore* sel_from = nullptr);
  // The chunk's rope rows on the device, int32 [rows][3] right after its positions (RunLayers uploads both in one copy).
  const int32_t* rope_dev = nullptr;
  // Fills host [n] positions + [n][3] rope rows at dst (rope3: host axis-major [3][n] or null = base + t on every axis).
  static void FillPosRope(int32_t* dst, int64_t base, int64_t n, const int32_t* rope3) {
    for (int64_t t = 0; t < n; ++t) {
      dst[t] = static_cast<int32_t>(base + t);
      for (int a = 0; a < 3; ++a) dst[n + 3 * t + a] = rope3 ? rope3[a * n + t] : static_cast<int32_t>(base + t);
    }
  }
  void RunQsa(LayerRt& L, const Qwen4MoeChunk& c);
  void RunMoe(LayerRt& L, const Qwen4MoeChunk& c);
  // --tp 2 prefill with the all-reduce overlapped (RunLayersOverlap): the chunk's rows run as two halves, block by block,
  // and each half's all-reduce goes to ar_stream while the other half computes.
  bool OverlapEligible(const Qwen4MoeChunk& c, bool norm_fused) const;
  void RunLayersOverlap(const Qwen4MoeChunk& c, bool bounded, int64_t unit_layers);
  void RunGdnRows(LayerRt& L, const Qwen4MoeChunk& c, int64_t row0, int64_t n);
  void RunMoeRows(LayerRt& L, int64_t row0, int64_t n);
  std::unique_ptr<core::Stream> ar_stream;  // created on first use, on the stage's device
  hipEvent_t ov_done[2] = {nullptr, nullptr}, ov_ar[2] = {nullptr, nullptr};
  void RunMtpFuse(const uint16_t* h_in, const uint16_t* emb_dev, uint16_t* out_wide, int64_t rows);
  int32_t ArgmaxFromLogitsBf16(const uint16_t* logits_bf16, bool record_head_event);
  void ComputeHeadRowsLogits(int64_t rows);

  // --tp 2: sums blk [rows, hidden] over the ranks in place (bf16 RNE of the two fp32-added partials).
  void AllReduceBlock(int64_t rows) {
    if (comm != nullptr && !ProfSkip("ar")) comm->AllReduceSumBf16Rows(blk.data(), rows, hidden, stream.get());
  }

  // ---- hybrid prefill (docs/qwen4moe-hybrid.md) ----
  std::vector<Qwen4MoeLayerRefs> comp_refs;           // their weights (LayerRt::moe_refs points in here)
  std::vector<std::unique_ptr<LayerRt>> comp_layers;  // the other rank's shards of layers [comp_first, comp_end)
  int64_t comp_first = 0, comp_end = 0;
  core::DeviceBuffer<uint16_t> blk_peer;  // [max_rows, hidden]: this rank's partial while the complement's runs
  bool dual_active = false;               // inside a dual chunk
  // The complement pass reuses what the own pass computed from replicated weights and identical inputs (bit-identical):
  // the QSA selection (RunQsa runs the shards piece by piece) and the MoE routing (top-k ids / weights, shared-gate logit,
  // the IQR expert sort). R4DX_Q4_HYBRID_REUSE=0 recomputes both (A/B).
  const bool reuse_off = [] { const char* e = std::getenv("R4DX_Q4_HYBRID_REUSE"); return e != nullptr && e[0] == '0'; }();
  const bool qsa_dual_off = reuse_off;
  bool qsa_dual_done = false;  // RunQsa already ran the complement's shard into blk_peer
  bool moe_reuse_route = false;  // RunMoeGroupedW4a16: the routing of the own pass is still in the w4moe_* / mx_* buffers
  LayerRt& Comp(int64_t layer) {
    if (layer < comp_first || layer >= comp_end) Fail("layer " + std::to_string(layer) + " has no complement shard");
    return *comp_layers[static_cast<size_t>(layer - comp_first)];
  }
  // A split section's partial is in blk: in a dual chunk, run the complement's shard of the same section and add the two
  // partials (r4dx_tp_add_bf16: the all-reduce's own add, bf16(f32(a) + f32(b)), so the sum matches --tp 2 bit for bit);
  // otherwise the all-reduce.
  void ReduceSplit(LayerRt& L, const Qwen4MoeChunk& c, int64_t rows, bool mixer);
  // The runtime residual-writer edit (Qwen4MoeStageOptions::edit) on blk rows [row0, row0 + rows): the block's FULL output
  // (after the all-reduce / dual add), before its inject. No-op on an unedited layer.
  void ApplyEdit(const LayerRt& L, bool mixer, int64_t rows, int64_t row0 = 0) {
    const core::DeviceBuffer<float>& b = mixer ? L.edit_mixer : L.edit_moe;
    if (b.empty() || rows <= 0) return;
    qwen4moe::Check(kCtx, q4x_rank_edit_bf16(blk.data() + row0 * hidden, rows, static_cast<int>(hidden), b.data(), L.edit_k,
                                       mixer ? L.edit_mixer_s : L.edit_moe_s, stream.get()),
                    "rank edit");
  }
  LayerRt& StateLayer(int64_t layer, bool complement) {
    if (complement) return Comp(layer);
    if (layer < first || layer >= end) Fail("layer " + std::to_string(layer) + " is outside this stage");
    return *layers[static_cast<size_t>(layer - first)];
  }
  // --tp 2: gathers the full fp32 logits row from the ranks' vocab slices (collective).
  std::vector<float> GatherVocabRow() {
    gather_shard_host.resize(static_cast<size_t>(vocab_local));
    logits_dev.CopyToHost(gather_shard_host.data(), gather_shard_host.size());
    std::vector<float> full(static_cast<size_t>(vocab));
    comm->HostAllGather(gather_shard_host.data(), gather_shard_host.size() * sizeof(float), full.data());
    return full;
  }
};

// The stage's core::Stream is created by Impl's default constructor, so Impl itself must be constructed with the stage's
// device current (a stream belongs to the device that was current when it was created; kernels launched on it for another
// device's memory fault inside amdhip64 when more than one device is visible).
std::unique_ptr<Qwen4MoeStage::Impl> MakeStageImpl(int device) {
  Qwen4MoeDeviceScope dev(device);
  return std::make_unique<Qwen4MoeStage::Impl>();
}

// ---- construction ---------------------------------------------------------------------------------------------------

Qwen4MoeStage::Qwen4MoeStage(const Qwen4MoeStageOptions& options, std::vector<Qwen4MoeLayerRefs> layers,
                             std::optional<Qwen4MoeHeadRefs> head, std::optional<Qwen4MoeMtpRefs> mtp)
    : impl_(MakeStageImpl(options.device)) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(options.device);
  m.opt = options;
  m.cfg = options.config;
  m.device = options.device;
  const Qwen4MoeConfig& cfg = m.cfg;
  if (layers.empty()) Fail("no layers");
  // A chunk above QsaLayerCore::kMaxChunk rows runs the QSA layers in kMaxChunk-row pieces (RunQsa); the cap is the
  // grouped MoE plan's (kMoePlanMaxPairs at top-8).
  if (options.max_rows < 1 || options.max_rows > kStageMaxRows) {
    Fail("max_rows must be in [1, " + std::to_string(kStageMaxRows) + "]");
  }
  if (options.max_ctx < 1) Fail("max_ctx must be >= 1");
  if (options.spec_window < 1 || options.spec_window > std::min<int64_t>(options.max_rows, 64)) {
    Fail("spec_window must be in [1, min(max_rows, 64)]");
  }
  m.spec_window = options.spec_window;
  if (options.batch_slots != 0) {
    if (options.batch_slots < 1 || options.batch_slots > 16) Fail("batch_slots must be in [1, 16]");
    if (options.spec_window != 1 || mtp.has_value()) Fail("batched decode cannot be combined with a speculative window or an MTP layer");
    if (options.batch_ctx < 16 || options.batch_ctx % 16 != 0 || options.batch_ctx > options.max_ctx) {
      Fail("batch_ctx must be a multiple of 16 in [16, max_ctx], got " + std::to_string(options.batch_ctx));
    }
    if (options.max_rows < options.batch_slots) Fail("max_rows must be >= batch_slots");
    m.batch_slots = options.batch_slots;
    m.batch_ctx = options.batch_ctx;
  }
  m.rows_head = m.spec_window > 1 || m.batch_slots > 0;
  m.head_rows_cap = std::max<int64_t>(m.spec_window, m.batch_slots);
  m.first = layers.front().index;
  m.end = m.first + static_cast<int64_t>(layers.size());
  for (size_t i = 0; i < layers.size(); ++i) {
    if (layers[i].index != m.first + static_cast<int64_t>(i)) Fail("layers are not consecutive");
    if (layers[i].qsa != cfg.IsQsaLayer(layers[i].index)) {
      Fail("layer " + std::to_string(layers[i].index) + " is a " + (layers[i].qsa ? "QSA" : "GDN") +
           " layer in the weights but a " + (cfg.IsQsaLayer(layers[i].index) ? "QSA" : "GDN") +
           " layer in the config");
    }
  }
  m.hidden = cfg.hidden_size;
  m.hc = cfg.hc_count;
  m.wide = m.hc * m.hidden;
  m.vocab = cfg.vocab_size;
  m.comm = options.tp_comm;
  m.vocab_local = cfg.VocabShardSize();
  m.vocab_offset = cfg.VocabShardBegin();
  if (cfg.tp_world > 1) {
    if (m.comm == nullptr || m.comm->World() != cfg.tp_world || m.comm->Rank() != cfg.tp_rank) {
      Fail("a tensor-parallel stage (config.tp_world > 1) needs a TpComm endpoint of the same world and rank");
    }
    if (options.tp_submit_layers < 0 || options.tp_submit_layers > 64 ||
        options.tp_max_inflight_units < 0 || options.tp_max_inflight_units > 64) {
      Fail("tp_submit_layers and tp_max_inflight_units must be in [0, 64]");
    }
    if (options.tp_submit_layers > 0) {
      m.submit = tp::SubmitBounder(options.tp_max_inflight_units);
      m.submit_layers = options.tp_submit_layers;
    }
  } else if (m.comm != nullptr) {
    Fail("tp_comm is set but config.tp_world is 1");
  }
  const int64_t R = options.max_rows;
  const int64_t ple_dim = cfg.ple_embed_dim;
  const char* const cat_env = std::getenv("R4DX_Q4_MOE_CAT");
  const char* const dec_cat_env = std::getenv("R4DX_Q4_DEC_CAT");
  const bool cat_rows = cat_env != nullptr && std::string(cat_env) == "1";
  m.moe_cat_rows = cat_rows;

  m.layer_refs = std::move(layers);
  m.head_refs = std::move(head);
  m.mtp_refs = std::move(mtp);

  // ---- per-layer objects (the borrowed views first) -------------------------------------------------------------
  const qwen4moe::HyperConnConfig hcc{static_cast<int>(cfg.hc_count), static_cast<int>(m.hidden),
                                      static_cast<int>(cfg.hc_lowrank), static_cast<float>(cfg.rms_norm_eps)};
  // R4DX_Q4_HC_FP8=1 (docs/qwen4moe-radiance.md, after Radiance's RADIANCE_HC_QUANT_E4M3): load-time MXFP8 copies of every
  // layer's HC down / up, read by the decode / verify rows only (prefill keeps bf16). Not bit-exact; opt-in.
  const bool hc_fp8 = [] {
    const char* e = std::getenv("R4DX_Q4_HC_FP8");
    return e != nullptr && e[0] == '1' && e[1] == 0 &&
           q4x_hc_fused_mx_supported(4, 2048, 256) != 0;
  }() && cfg.hc_count == 4 && m.hidden == 2048 && cfg.hc_lowrank == 256;
  // R4DX_Q4_HC_I8 (default on; =0 = bf16 HC on every path; docs/qwen4moe-trellis425.md): load-time int8 copies
  // (q4x_hc_pack_i8_bf16, f16 scale per 32 weights) of the same two for the decode / verify rows, same reader; takes precedence
  // over R4DX_Q4_HC_FP8. Not bit-exact: +7% one-card decode, passes the fp32-anchored gate (MXFP8 HC does not).
  // hipBLASLt for the wide w8a16 / bf16 prefill linears (lt_gemm.h; R4DX_LT=0 off): load the library now, not in the first prefill
  {
    std::vector<std::pair<int64_t, int64_t>> shapes;
    size_t w8_bytes = 0;
    const auto add = [&](const QuantLinear* q) {
      if (q == nullptr || (q->layout != Layout::kW8a16 && q->layout != Layout::kBf16) || q->N < 64) return;
      if (std::find(shapes.begin(), shapes.end(), std::make_pair(q->N, q->K)) == shapes.end()) shapes.emplace_back(q->N, q->K);
      if (q->layout == Layout::kW8a16) w8_bytes += ((static_cast<size_t>(q->N * q->K) * 2 + 255) & ~size_t{255});
    };
    for (const auto& r : m.layer_refs) {
      if (r.qsa) {
        for (const QuantLinear* q : {r.attn.qg, r.attn.k, r.attn.v, r.attn.o}) add(q);
      } else {
        for (const QuantLinear* q : {r.gdn.in_proj_qkv, r.gdn.in_proj_z, r.gdn.out_proj}) add(q);
      }
      for (const QuantLinear* q : {r.moe.shared_gate_proj, r.moe.shared_up_proj, r.moe.shared_down_proj}) add(q);
    }
    // bf16 linears built from raw pointers (router [experts, hidden], PLE key / value, indexer): shapes only
    shapes.emplace_back(cfg.num_experts, m.hidden);
    LtWarmup(m.stream.get(), shapes, w8_bytes, m.opt.max_rows);
  }
  const bool hc_i8 = [] {
    const char* e = std::getenv("R4DX_Q4_HC_I8");
    return !(e != nullptr && e[0] == '0');
  }() && q4x_hc_fused_mx_supported(4, 2048, 256) != 0 && cfg.hc_count == 4 && m.hidden == 2048 && cfg.hc_lowrank == 256;
  size_t hc_fp8_bytes = 0;
  const auto make_hc = [&](LayerRt& L, const Qwen4MoeHcRefs& r, const char* what) {
    qwen4moe::HyperConnWeights w;
    w.norm = r.norm;
    L.views.push_back(BorrowedBf16Linear(r.down, cfg.hc_lowrank, m.wide, what));
    w.down = &L.views.back();
    L.views.push_back(BorrowedBf16Linear(r.up, m.wide, cfg.hc_lowrank, what));
    w.up = &L.views.back();
    if (r.inject != nullptr) {
      L.views.push_back(BorrowedBf16Linear(r.inject, cfg.hc_count, m.wide, what));
      w.inject = &L.views.back();
    }
    if (hc_i8) {  // R4DX_Q4_HC_I8=1: owned int8 copies of down / up for the decode / verify path
      const auto pack = [&](const uint16_t* src, int64_t N, int64_t K) {
        QuantLinear q;
        q.layout = Layout::kW8a16;
        q.N = N;
        q.K = K;
        q.w8a16_group = 32;
        q.w8_wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(N * K));
        q.w8_ws = core::DeviceBuffer<uint16_t>(static_cast<size_t>(N * K / 32));
        qwen4moe::Check(kCtx, q4x_hc_pack_i8_bf16(src, q.w8_wq.data(), q.w8_ws.data(), static_cast<int>(N), static_cast<int>(K), nullptr),
                        "hc int8 pack");
        R4DX_HIP_CHECK(hipStreamSynchronize(nullptr));
        L.views.push_back(std::move(q));
        return &L.views.back();
      };
      w.down_mx = pack(r.down, cfg.hc_lowrank, m.wide);
      w.up_mx = pack(r.up, m.wide, cfg.hc_lowrank);
      hc_fp8_bytes += static_cast<size_t>(2 * cfg.hc_lowrank * m.wide) * 34 / 32;
    } else if (hc_fp8) {  // R4DX_Q4_HC_FP8=1: owned MXFP8 copies of down / up for the decode / verify path
      const auto quant = [&](const uint16_t* src, int64_t N, int64_t K) {
        QuantLinear q;
        q.layout = Layout::kMxfp8;
        q.N = N;
        q.K = K;
        q.mx_wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(N * K));
        q.mx_ws = core::DeviceBuffer<uint8_t>(static_cast<size_t>(N * K / 32));
        r4dx_inkling2_quantize_pack_mxfp8_bf16(reinterpret_cast<int64_t>(src), reinterpret_cast<int64_t>(q.mx_wq.data()),
                                               reinterpret_cast<int64_t>(q.mx_ws.data()), static_cast<int>(N),
                                               static_cast<int>(K), 0);
        R4DX_HIP_CHECK(hipStreamSynchronize(nullptr));  // the stage's streams may not sync with the null stream
        L.views.push_back(std::move(q));
        return &L.views.back();
      };
      w.down_mx = quant(r.down, cfg.hc_lowrank, m.wide);
      w.up_mx = quant(r.up, m.wide, cfg.hc_lowrank);
      hc_fp8_bytes += static_cast<size_t>(2 * cfg.hc_lowrank * m.wide) * 33 / 32;
    }
    return std::make_unique<qwen4moe::HyperConn>(hcc, w);
  };

  qwen4moe::MoeConfig moec;
  moec.hidden = static_cast<int>(m.hidden);
  moec.experts = static_cast<int>(cfg.num_experts);
  moec.top_k = static_cast<int>(cfg.num_experts_per_tok);
  moec.inter = static_cast<int>(cfg.moe_intermediate_size);
  moec.shared_inter = static_cast<int>(cfg.shared_expert_intermediate_size);
  moec.norm_topk = cfg.norm_topk_prob;
  m.moe = std::make_unique<qwen4moe::MoeBlockBase>(moec, R);

  size_t block_arena = 0;  // the largest single block's arena demand at max_rows
  const auto bump = [&](size_t b) { block_arena = std::max(block_arena, b); };
  bump(m.moe->ArenaBytes(R));

  qwen4moe::QsaDims qd;
  qd.heads_q = static_cast<int>(cfg.num_attention_heads);
  qd.heads_kv = static_cast<int>(cfg.num_key_value_heads);
  qd.head_dim = static_cast<int>(cfg.head_dim);
  qd.rotary_dim = static_cast<int>(cfg.RotaryDim());
  qd.rope_theta = cfg.rope_theta;
  qd.rms_eps = static_cast<float>(cfg.rms_norm_eps);
  qd.index_heads = static_cast<int>(cfg.indexer_n_heads);
  qd.index_dim = static_cast<int>(cfg.indexer_head_dim);
  qd.compress_ratio = static_cast<int>(cfg.indexer_compress_ratio);
  qd.budget = static_cast<int>(cfg.indexer_budget);
  qd.max_ctx = static_cast<int>(options.max_ctx);
  if (cfg.indexer_kv_heads != 1) Fail("the indexer has exactly one key head");
  if (cfg.mrope_interleaved && cfg.mrope_section.size() == 3) {  // image rows (3-axis rope); text ropes the same either way
    qd.mrope_sec_h = static_cast<int>(cfg.mrope_section[1]);
    qd.mrope_sec_w = static_cast<int>(cfg.mrope_section[2]);
  }

  const int64_t q_width = cfg.num_attention_heads * cfg.head_dim;
  const int64_t kv_width = cfg.num_key_value_heads * cfg.head_dim;
  const int64_t idx_width = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;

  auto build_layer = [&](const Qwen4MoeLayerRefs& r, bool is_mtp, bool is_comp = false) -> std::unique_ptr<LayerRt> {
    auto L = std::make_unique<LayerRt>();
    L->index = r.index;
    L->qsa = r.qsa;
    if (options.edit && !is_mtp && !is_comp) {  // a complement layer's output is edited through its own layer (ReduceSplit)
      const auto it = options.edit->layers.find(r.index);
      if (it != options.edit->layers.end()) {
        const Qwen4MoeEditLayer& e = it->second;
        if (options.edit->hidden != cfg.hidden_size) Fail("edit hidden size does not match the model");
        L->edit_k = e.k;
        if (e.has_mixer) {
          L->edit_mixer = core::DeviceBuffer<float>(e.mixer.basis.size());
          L->edit_mixer.CopyFromHost(e.mixer.basis);
          L->edit_mixer_s = e.mixer.strength;
        }
        if (e.has_moe) {
          L->edit_moe = core::DeviceBuffer<float>(e.moe.basis.size());
          L->edit_moe.CopyFromHost(e.moe.basis);
          L->edit_moe_s = e.moe.strength;
        }
      }
    }
    L->hc_attn = make_hc(*L, r.hc_attn, is_mtp ? "mtp.hc.attn" : "hc.attn");
    L->hc_mlp = make_hc(*L, r.hc_mlp, is_mtp ? "mtp.hc.mlp" : "hc.mlp");
    bump(L->hc_attn->ArenaBytes(R));

    if (!r.qsa) {
      L->gdn = std::make_unique<Qwen4MoeGdn>(cfg, r.gdn);
      L->gdn_states = std::make_unique<GdnStateManager>(
          /*max_seqs=*/1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim,
          L->gdn->ConvDim(), cfg.linear_conv_kernel_dim, /*max_decode_window=*/m.spec_window,
          /*write_once=*/m.spec_window > 1);
      L->gdn_states->ZeroAll(m.stream);
      if (options.prompt_checkpoint) L->gdn_states->AllocateCheckpoint();
      bump(L->gdn->ArenaBytes(R));
      if (m.batch_slots > 0 && !is_mtp) {
        L->gdn_batch = std::make_unique<GdnStateManager>(
            /*max_seqs=*/m.batch_slots, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim,
            L->gdn->ConvDim(), cfg.linear_conv_kernel_dim, /*max_decode_window=*/1, /*write_once=*/false);
        L->gdn_batch->ZeroAll(m.stream);
        m.batch_bytes += static_cast<int64_t>(L->gdn_batch->RecurrentElems() * sizeof(float) + L->gdn_batch->ConvElems() * sizeof(uint16_t));
      }
    } else {
      const Qwen4MoeQsaRefs& a = r.attn;
      for (const QuantLinear* q : {a.qg, a.k, a.v, a.o}) {
        if (q == nullptr) Fail("layer " + std::to_string(r.index) + ": missing attention linear");
      }
      if (a.qg->N != 2 * q_width || a.qg->K != m.hidden || a.k->N != kv_width || a.v->N != kv_width ||
          a.o->N != m.hidden || a.o->K != q_width) {
        Fail("layer " + std::to_string(r.index) + ": attention linear shapes do not match the config");
      }
      L->qg = a.qg;
      L->k = a.k;
      L->v = a.v;
      L->o = a.o;
      L->views.push_back(BorrowedBf16Linear(a.indexer_qk, idx_width, m.hidden, "attn.indexer.qk"));
      L->idx_qk = &L->views.back();
      if (a.q_norm == nullptr || a.k_norm == nullptr || a.indexer_q_norm == nullptr ||
          a.indexer_k_norm == nullptr || a.k_descale == nullptr || a.v_descale == nullptr) {
        Fail("layer " + std::to_string(r.index) + ": missing attention norm / descale");
      }
      L->qsa_w.q_norm = a.q_norm;
      L->qsa_w.k_norm = a.k_norm;
      L->qsa_w.idx_q_norm = a.indexer_q_norm;
      L->qsa_w.idx_k_norm = a.indexer_k_norm;
      L->qsa_w.k_descale = a.k_descale;
      L->qsa_w.v_descale = a.v_descale;
      L->qsa_core = std::make_unique<qwen4moe::QsaLayerCore>(qd);
      L->qsa_core->mark_fn = [&m](const char* p) { m.PfMark(p); };
      L->kv = std::make_unique<attention::PagedKvCache>(qd.heads_kv, qd.head_dim, /*block_size=*/16,
                                                        static_cast<int>(options.max_ctx));
      const int64_t Rq = std::min<int64_t>(R, qwen4moe::QsaLayerCore::kMaxChunk);  // RunQsa's piece
      const size_t proj = Padded(static_cast<size_t>(Rq * (2 * q_width + 2 * kv_width + idx_width)) * 2);
      bump(proj + L->qsa_core->ArenaBytes(static_cast<int>(Rq)));
      m.has_qsa = true;
      if (m.batch_slots > 0 && !is_mtp) {
        qwen4moe::QsaDims sd = qd;
        sd.max_ctx = static_cast<int>(m.batch_ctx);
        for (int sl = 0; sl < m.batch_slots; ++sl) {
          L->kv_slots.push_back(std::make_unique<attention::PagedKvCache>(qd.heads_kv, qd.head_dim, /*block_size=*/16,
                                                                          static_cast<int>(m.batch_ctx)));
          L->qsa_slots.push_back(std::make_unique<qwen4moe::QsaSeqState>(sd, static_cast<int>(m.batch_ctx)));
          m.batch_bytes += static_cast<int64_t>(L->kv_slots.back()->MaxBlocks()) * L->kv_slots.back()->KvBlockStride() +
                           static_cast<int64_t>(L->qsa_slots.back()->Bytes());
        }
      }
    }

    // MoE
    const Qwen4MoeMoeRefs& e = r.moe;
    if (static_cast<int64_t>(e.expert_gate_up.size()) != cfg.num_experts ||
        static_cast<int64_t>(e.expert_down.size()) != cfg.num_experts) {
      Fail("layer " + std::to_string(r.index) + ": expert count does not match the config");
    }
    for (const QuantLinear* q : e.expert_gate_up) {
      if (q == nullptr) Fail("layer " + std::to_string(r.index) + ": missing expert gate_up");
    }
    for (const QuantLinear* q : e.expert_down) {
      if (q == nullptr) Fail("layer " + std::to_string(r.index) + ": missing expert down");
    }
    L->views.push_back(BorrowedBf16Linear(e.router, cfg.num_experts, m.hidden, "moe.router"));
    L->moe_w.router = &L->views.back();
    L->views.push_back(BorrowedBf16Linear(e.shared_gate, 1, m.hidden, "moe.shared_gate"));
    L->moe_w.shared_gate = &L->views.back();
    if (e.shared_gate_proj == nullptr || e.shared_up_proj == nullptr || e.shared_down_proj == nullptr) {
      Fail("layer " + std::to_string(r.index) + ": missing shared expert linear");
    }
    L->moe_w.shared_gate_proj = e.shared_gate_proj;
    L->moe_w.shared_up_proj = e.shared_up_proj;
    L->moe_w.shared_down_proj = e.shared_down_proj;
    L->moe_refs = &e;
    L->grouped_tq = TrellisRowsSupported(cfg, e.trellis_ptrs);
    L->grouped = !L->grouped_tq && GroupedDecodeSupported(cfg, e.trellis_ptrs);
    L->grouped_w4a16 = L->grouped_tq || (!L->grouped && GroupedW4a16Supported(cfg, e.w4a16_ptrs));
    if (!L->grouped && !L->grouped_w4a16 && W4a4RowsSupported(cfg, e.w4a4_ptrs)) {
      L->grouped_w4a16 = true;  // the same router / shared expert / chunking path, w4a4 expert GEMMs
      L->grouped_w4a4 = true;
    }
    if (!L->grouped && !L->grouped_w4a16 && GroupedMxfp8Supported(cfg, e.mxfp8_ptrs)) {
      L->grouped_w4a16 = true;  // the same router / shared expert / chunking path, MXFP8 expert GEMMs
      L->grouped_mx = true;
    }
    if (!L->grouped && !L->grouped_w4a16 && GroupedW8a16Supported(cfg, e.w8a16_ptrs)) {
      L->grouped_w4a16 = true;  // the same router / shared expert / chunking path, W8A16 expert GEMMs
      L->grouped_w8 = true;
    }
    if (!L->grouped && !L->grouped_w4a16 && e.iqr_ptrs.kind != 0) {
      L->grouped_w4a16 = true;  // the same router / shared expert / chunking path, IQR expert GEMMs
      L->grouped_iqr = true;
    }
    // built by default for the decode step (DecodeCat), and used for multi-row chunks only under R4DX_Q4_MOE_CAT=1
    if (L->grouped_w4a16 && !(dec_cat_env != nullptr && std::string(dec_cat_env) == "0" && !cat_rows)) {
      const QuantLinear *gp = e.shared_gate_proj, *up = e.shared_up_proj;
      const QuantLinear &rt = *L->moe_w.router, &sg = *L->moe_w.shared_gate;
      const int64_t E = rt.N, si = gp->N;
      const bool ok = gp->layout == Layout::kBf16 && up->layout == Layout::kBf16 && gp->N == up->N && gp->K == m.hidden &&
                      up->K == m.hidden && rt.K == m.hidden && sg.K == m.hidden && sg.N == 1 && E % 16 == 0 &&
                      si % 16 == 0 && gp->bf16_w.data() != nullptr && up->bf16_w.data() != nullptr;
      if (ok) {
        const int64_t H = m.hidden, Nt = E + 2 * si + 16;
        QuantLinear& c = L->moe_cat;
        c.layout = Layout::kBf16;
        c.N = Nt;
        c.K = H;
        c.bf16_w = core::DeviceBuffer<uint16_t>(static_cast<size_t>(Nt * H));
        uint16_t* d = c.bf16_w.data();
        const auto cp = [&](int64_t row0, const uint16_t* src, int64_t rows) {
          R4DX_HIP_CHECK(hipMemcpy(d + row0 * H, src, static_cast<size_t>(rows * H) * 2, hipMemcpyDeviceToDevice));
        };
        cp(0, rt.bf16_w.data(), E);
        cp(E, gp->bf16_w.data(), si);
        cp(E + si, up->bf16_w.data(), si);
        cp(E + 2 * si, sg.bf16_w.data(), 1);
        R4DX_HIP_CHECK(hipMemset(d + (E + 2 * si + 1) * H, 0, static_cast<size_t>(15 * H) * 2));
        m.cat_n = std::max<int64_t>(m.cat_n, Nt);
      }
    }

    // PLE
    if (is_comp) {
      return L;  // a complement shard: the replicated PLE block runs once, on this rank's own layer
    }
    if (is_mtp) {
      if (r.ple.has_value()) Fail("mtp layer must not carry PLE weights");
    } else {
      if (r.ple.has_value() != cfg.IsPleLayer(r.index)) {
        Fail("layer " + std::to_string(r.index) + (r.ple ? " carries PLE weights but the config has no PLE here"
                                                         : " is a PLE layer in the config but has no PLE weights"));
      }
    }
    if (r.ple) {
      const Qwen4MoePleRefs& p = *r.ple;
      L->views.push_back(BorrowedBf16Linear(p.key_proj, m.wide, ple_dim, "ple.key_proj"));
      const QuantLinear* key = &L->views.back();
      L->views.push_back(BorrowedBf16Linear(p.value_proj, m.hidden, ple_dim, "ple.value_proj"));
      const QuantLinear* value = &L->views.back();
      qwen4moe::PleConfig pc;
      pc.hc = static_cast<int>(cfg.hc_count);
      pc.hidden = static_cast<int>(m.hidden);
      pc.embed_dim = static_cast<int>(ple_dim);
      pc.conv_kernel = static_cast<int>(cfg.ple_conv_kernel_size);
      pc.conv_dilation = static_cast<int>(cfg.ngram_size);
      pc.eps = static_cast<float>(cfg.rms_norm_eps);
      qwen4moe::PleWeights pw;
      pw.key_proj = key;
      pw.value_proj = value;
      pw.norm_key = p.norm_key;
      pw.norm_query = p.norm_query;
      pw.norm_conv = p.norm_conv;
      pw.conv1d = p.conv1d;
      L->ple = std::make_unique<qwen4moe::PleLayer>(pc, pw);
      if (options.prompt_checkpoint) L->ple_ckpt = core::DeviceBuffer<uint16_t>(L->ple->StateElems());
      if (m.spec_window > 1) {
        L->ple_spec_pre = core::DeviceBuffer<uint16_t>(L->ple->StateElems());
        L->ple_spec_gvn = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.spec_window * m.wide));
      }
      bump(L->ple->ArenaBytes(R));
      m.has_ple = true;
      if (m.batch_slots > 0) {
        L->ple_slots = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.batch_slots) * L->ple->StateElems());
        L->ple_slots.Zero();
        m.batch_bytes += static_cast<int64_t>(L->ple_slots.bytes());
      }
    }
    return L;
  };

  for (const Qwen4MoeLayerRefs& r : m.layer_refs) m.layers.push_back(build_layer(r, /*is_mtp=*/false));
  if (!options.complement.empty()) {
    // hybrid prefill (docs/qwen4moe-hybrid.md): the other rank's shards of a contiguous sub-range of this stage
    if (cfg.tp_world != 2 || m.batch_slots != 0) {
      Fail("a complement (hybrid prefill) needs tp_world 2 and no batch slots");
    }
    m.comp_refs = options.complement;
    m.comp_first = m.comp_refs.front().index;
    m.comp_end = m.comp_first + static_cast<int64_t>(m.comp_refs.size());
    if (m.comp_first < m.first || m.comp_end > m.end) Fail("the complement's layers are outside this stage");
    for (size_t i = 0; i < m.comp_refs.size(); ++i) {
      if (m.comp_refs[i].index != m.comp_first + static_cast<int64_t>(i)) Fail("the complement's layers are not consecutive");
      if (m.comp_refs[i].qsa != cfg.IsQsaLayer(m.comp_refs[i].index)) Fail("a complement layer's kind does not match the config");
      m.comp_layers.push_back(build_layer(m.comp_refs[i], /*is_mtp=*/false, /*is_comp=*/true));
    }
    m.blk_peer = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hidden));
  }
  if (hc_fp8 && !hc_i8) {
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeStage] R4DX_Q4_HC_FP8=1: HC down/up of %zu layers quantized to MXFP8 for "
                         "decode / verify (%.0f MiB on the device; prefill reads bf16)\n",
                 m.layers.size(), static_cast<double>(hc_fp8_bytes) / (1 << 20));
  }

  if (m.spec_window > 1) {
    m.num_accepted_dev = core::DeviceBuffer<int32_t>(1);
    m.num_accepted_host = core::PinnedBuffer<int32_t>(2);
    m.num_accepted_host[0] = 1;
    m.num_accepted_host[1] = 1;
  }

  // ---- head ---------------------------------------------------------------------------------------------------------
  if (m.head_refs) {
    if (m.head_refs->lm_head == nullptr) Fail("the head has no lm_head");
    if (m.head_refs->lm_head->N != m.vocab_local || m.head_refs->lm_head->K != m.hidden) {
      Fail("lm_head is [" + std::to_string(m.head_refs->lm_head->N) + ", " + std::to_string(m.head_refs->lm_head->K) +
           "], expected [" + std::to_string(m.vocab_local) + ", " + std::to_string(m.hidden) + "]");
    }
    qwen4moe::HyperConnWeights w;
    w.norm = m.head_refs->hc_final.norm;
    if (m.head_refs->hc_final.inject != nullptr) Fail("the final mixer has no inject weight");
    m.head_views.push_back(BorrowedBf16Linear(m.head_refs->hc_final.down, cfg.hc_lowrank, m.wide, "hc_final.down"));
    w.down = &m.head_views.back();
    m.head_views.push_back(BorrowedBf16Linear(m.head_refs->hc_final.up, m.wide, cfg.hc_lowrank, "hc_final.up"));
    w.up = &m.head_views.back();
    m.hc_final = std::make_unique<qwen4moe::HyperConn>(hcc, w);
    m.logits_dev = core::DeviceBuffer<float>(static_cast<size_t>(m.vocab_local));
    if (m.comm != nullptr) m.argmax_pair_dev = core::DeviceBuffer<int32_t>(2);
    m.argmax_dev = core::DeviceBuffer<int32_t>(1);
    m.greedy_host = core::PinnedBuffer<int32_t>(1);
    if (m.comm != nullptr) m.argmax_tok_dev = core::DeviceBuffer<int32_t>(static_cast<size_t>(std::max<int64_t>(1, m.head_rows_cap)));
    m.summary_ids_dev = core::DeviceBuffer<int32_t>(R4DX_TOPK_LSE_K);
    m.summary_vals_dev = core::DeviceBuffer<float>(R4DX_TOPK_LSE_K);
    m.summary_lse_dev = core::DeviceBuffer<float>(1);
    m.topk_ws = core::DeviceBuffer<uint8_t>(static_cast<size_t>(r4dx_topk_lse_workspace_bytes()));
    if (m.rows_head) {  // a speculative window or batched decode: a head row per window / slot row
      const int64_t hr = m.head_rows_cap;
      m.logits_rows = core::DeviceBuffer<float>(static_cast<size_t>(hr * m.vocab_local));
      const size_t n_arg = static_cast<size_t>(hr * (m.comm != nullptr ? 2 : 1));
      m.argmax_rows_dev = core::DeviceBuffer<int32_t>(n_arg);
      m.argmax_rows_host = core::PinnedBuffer<int32_t>(n_arg);
      m.summary_rows_ids_dev = core::DeviceBuffer<int32_t>(static_cast<size_t>(hr * R4DX_TOPK_LSE_K));
      m.summary_rows_vals_dev = core::DeviceBuffer<float>(static_cast<size_t>(hr * R4DX_TOPK_LSE_K));
      m.summary_rows_lse_dev = core::DeviceBuffer<float>(static_cast<size_t>(hr));
      m.summary_rows_ids_host = core::PinnedBuffer<int32_t>(static_cast<size_t>(hr * R4DX_TOPK_LSE_K));
      m.summary_rows_vals_host = core::PinnedBuffer<float>(static_cast<size_t>(hr * R4DX_TOPK_LSE_K));
      m.summary_rows_lse_host = core::PinnedBuffer<float>(static_cast<size_t>(hr));
      bump(Padded(static_cast<size_t>(hr * m.vocab_local) * 2));
    }
    bump(m.hc_final->ArenaBytes(R));
    bump(Padded(static_cast<size_t>(m.vocab_local) * 2));
  }

  // ---- MTP head -----------------------------------------------------------------------------------------------------
  if (m.mtp_refs) {
    if (!m.head_refs) Fail("MTP requires the head stage");
    if (!m.mtp_refs->layer.qsa || m.mtp_refs->layer.ple.has_value()) Fail("MTP layer must be QSA without PLE");
    if (m.mtp_refs->pre_fc_norm_embedding == nullptr || m.mtp_refs->pre_fc_norm_hidden == nullptr) {
      Fail("MTP is missing pre_fc norm weight");
    }
    if (m.mtp_refs->hc_final.inject != nullptr) Fail("mtp.hc_final has no inject weight");
    m.mtp_layer = build_layer(m.mtp_refs->layer, /*is_mtp=*/true);
    qwen4moe::HyperConnWeights mw;
    mw.norm = m.mtp_refs->hc_final.norm;
    m.mtp_head_views.push_back(BorrowedBf16Linear(m.mtp_refs->hc_final.down, cfg.hc_lowrank, m.wide, "mtp.hc_final.down"));
    mw.down = &m.mtp_head_views.back();
    m.mtp_head_views.push_back(BorrowedBf16Linear(m.mtp_refs->hc_final.up, m.wide, cfg.hc_lowrank, "mtp.hc_final.up"));
    mw.up = &m.mtp_head_views.back();
    m.mtp_hc_final = std::make_unique<qwen4moe::HyperConn>(hcc, mw);
    m.mtp_fc_emb = BorrowedBf16Linear(m.mtp_refs->fc_embedding, m.hidden, m.hidden, "mtp.fc_embedding");
    m.mtp_fc_hid = BorrowedBf16Linear(m.mtp_refs->fc_hidden, m.hidden, m.hidden, "mtp.fc_hidden");
    m.mtp_seed = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.wide));
    if (options.prompt_checkpoint) m.mtp_seed_ckpt = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.wide));
    m.mtp_h = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.wide));
    m.mtp_emb_in = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hidden));
    m.mtp_emb_host = core::PinnedBuffer<uint16_t>(static_cast<size_t>(R * m.hidden));
    m.mtp_pos_dev = core::DeviceBuffer<int32_t>(static_cast<size_t>(4 * R));  // [n] positions + [n][3] rope rows
    m.mtp_pos_host = core::PinnedBuffer<int32_t>(static_cast<size_t>(4 * R));
    m.mtp_draft_emb_host = core::PinnedBuffer<uint16_t>(static_cast<size_t>(m.hidden));
    m.mtp_draft_pos_host = core::PinnedBuffer<int32_t>(4);
    R4DX_HIP_CHECK(hipEventCreateWithFlags(&m.mtp_staging_ev, hipEventDisableTiming));
    m.mtp_logits_bf16 = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.vocab_local));
    bump(2 * Padded(static_cast<size_t>(R * m.hidden) * 2) + 2 * Padded(static_cast<size_t>(R * m.wide) * 2));
    bump(m.mtp_hc_final->ArenaBytes(R));
  }

  // ---- DFlash2 taps ------------------------------------------------------------------------------------------------
  if (!options.tap_layers.empty()) {
    if (options.tap_slots.size() != options.tap_layers.size() || options.tap_ring < 1) Fail("tap_layers / tap_slots / tap_ring are inconsistent");
    for (int64_t l : options.tap_layers) {
      if (l < m.first || l >= m.end) Fail("tap layer " + std::to_string(l) + " is outside this stage's layers");
    }
    m.tap_layers = options.tap_layers;
    m.tap_slots = options.tap_slots;
    m.tap_mode = options.tap_mode;
    m.tap_ring = options.tap_ring;
    if (m.tap_mode == Qwen4MoeTapMode::kMix) {
      if (!options.tap_hc_final) Fail("the mix tap mode needs text.hc_final (tap_hc_final)");
      const Qwen4MoeHcRefs& r = *options.tap_hc_final;
      if (r.inject != nullptr) Fail("the final mixer has no inject weight");
      qwen4moe::HyperConnWeights w;
      w.norm = r.norm;
      m.tap_views.push_back(BorrowedBf16Linear(r.down, cfg.hc_lowrank, m.wide, "tap hc_final.down"));
      w.down = &m.tap_views.back();
      m.tap_views.push_back(BorrowedBf16Linear(r.up, m.wide, cfg.hc_lowrank, "tap hc_final.up"));
      w.up = &m.tap_views.back();
      m.tap_mix = std::make_unique<qwen4moe::HyperConn>(hcc, w);
    }
    m.tap_out = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hidden));
    m.tap_inj = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hc));
  }

  // ---- stage-wide buffers -----------------------------------------------------------------------------------------
  m.h = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.wide));
  m.x = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hidden));
  m.blk = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hidden));
  m.inj = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hc));
  m.hc_norm_buf = core::DeviceBuffer<uint16_t>(static_cast<size_t>(std::min<int64_t>(R, 64) * m.wide));
  m.hc_pf_inv = core::DeviceBuffer<float>(static_cast<size_t>(R * m.hc));
  m.emb_in = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * m.hidden));
  m.iota = core::DeviceBuffer<int32_t>(static_cast<size_t>(R));
  {
    std::vector<int32_t> it(static_cast<size_t>(R));
    for (int64_t i = 0; i < R; ++i) it[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    m.iota.CopyFromHost(it);
  }
  if (m.has_ple) m.ple_emb = core::DeviceBuffer<uint16_t>(static_cast<size_t>(R * ple_dim));
  if (m.has_qsa) {
    m.positions = core::DeviceBuffer<int32_t>(static_cast<size_t>(4 * R));  // [T] positions + [T][3] rope rows
    m.positions_host = core::PinnedBuffer<int32_t>(static_cast<size_t>(4 * R));
  }
  if (m.batch_slots > 0) {
    m.bmeta = core::DeviceBuffer<int32_t>(static_cast<size_t>(Impl::kBmInts));
    m.bmeta_host = core::PinnedBuffer<int32_t>(static_cast<size_t>(Impl::kBmInts));
    m.bmeta.Zero();
  }
  // Grouped decode MoE buffers (M=1, zero CPU-GPU sync); only when some layer takes the grouped path
  const bool any_grouped =
      std::any_of(m.layers.begin(), m.layers.end(), [](const auto& lp) { return lp->grouped; }) ||
      (m.mtp_layer && m.mtp_layer->grouped);
  if (any_grouped) {
    const size_t kTopK = static_cast<size_t>(cfg.num_experts_per_tok);
    const size_t kInter = static_cast<size_t>(cfg.moe_intermediate_size);
    const size_t kSharedInter = static_cast<size_t>(cfg.shared_expert_intermediate_size);
    const bool q4_moe = (m.hidden == 2048);
    const size_t ws_gu_per = q4_moe ? static_cast<size_t>(qwen4moe::kGroupedQ4MoeGuWsPerSlot) : size_t{5120};
    const size_t ws_dn_per = q4_moe ? static_cast<size_t>(qwen4moe::kGroupedQ4MoeDownWsPerSlot) : size_t{5120};
    const size_t tk_gu_per = q4_moe ? static_cast<size_t>(qwen4moe::kGroupedQ4MoeGuTickets) : size_t{10};
    const size_t tk_dn_per = q4_moe ? static_cast<size_t>(qwen4moe::kGroupedQ4MoeDownTickets) : size_t{20};
    m.dmoe_logits = core::DeviceBuffer<uint16_t>(static_cast<size_t>(cfg.num_experts));
    m.dmoe_ids = core::DeviceBuffer<int32_t>(kTopK);
    m.dmoe_weights = core::DeviceBuffer<float>(kTopK);
    m.dmoe_ids_sorted = core::DeviceBuffer<int32_t>(kTopK);
    m.dmoe_weights_sorted = core::DeviceBuffer<float>(kTopK);
    m.dmoe_a0_gu = core::DeviceBuffer<uint16_t>(kTopK * static_cast<size_t>(m.hidden));
    m.dmoe_a1_gu = core::DeviceBuffer<uint16_t>(kTopK * static_cast<size_t>(m.hidden));
    m.dmoe_gu = core::DeviceBuffer<uint16_t>(kTopK * 2 * kInter);
    m.dmoe_ws_gu = core::DeviceBuffer<float>(kTopK * ws_gu_per);
    m.dmoe_a0_down = core::DeviceBuffer<uint16_t>(kTopK * kInter);
    m.dmoe_yp = core::DeviceBuffer<uint16_t>(kTopK * static_cast<size_t>(m.hidden));
    m.dmoe_ws_down = core::DeviceBuffer<float>(kTopK * ws_dn_per);
    m.dmoe_shared_g = core::DeviceBuffer<uint16_t>(kSharedInter);
    m.dmoe_shared_u = core::DeviceBuffer<uint16_t>(kSharedInter);
    m.dmoe_shared_h = core::DeviceBuffer<uint16_t>(kSharedInter);
    m.dmoe_shared_y = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.hidden));
    m.dmoe_shared_gate_logit = core::DeviceBuffer<uint16_t>(1);
    m.dmoe_tickets_gu = core::DeviceBuffer<uint32_t>(static_cast<size_t>(cfg.num_experts) * tk_gu_per);
    m.dmoe_tickets_down = core::DeviceBuffer<uint32_t>(static_cast<size_t>(cfg.num_experts) * tk_dn_per);
    m.dmoe_tickets_gu.Zero();
    m.dmoe_tickets_down.Zero();
  }
  // Grouped W4A16 MoE buffers (M = 1..16, zero CPU-GPU sync)
  const bool any_grouped_w4 =
      std::any_of(m.layers.begin(), m.layers.end(), [](const auto& lp) { return lp->grouped_w4a16; }) ||
      (m.mtp_layer && m.mtp_layer->grouped_w4a16);
  if (any_grouped_w4) {
    const size_t kTopK = static_cast<size_t>(cfg.num_experts_per_tok);
    const size_t kInter = static_cast<size_t>(cfg.moe_intermediate_size);
    const size_t kSharedInter = static_cast<size_t>(cfg.shared_expert_intermediate_size);
    const int64_t r_max = std::min<int64_t>(
        std::min<int64_t>(std::max<int64_t>(m.spec_window, 1), qwen4moe::kMoeRowsMax),
        qwen4moe::kMoePlanDecodePairs / std::max<int64_t>(1, cfg.num_experts_per_tok));
    m.w4moe_max_rows = r_max;
    const char* host_moe = std::getenv("R4DX_Q4_PREFILL_HOST_MOE");
    const bool prefill_grouped = host_moe == nullptr || *host_moe == '\0' || std::string(host_moe) == "0";
    m.w4moe_prefill_rows =
        prefill_grouped ? std::min<int64_t>(m.opt.max_rows,
                                            qwen4moe::kMoePlanMaxPairs / std::max<int64_t>(1, cfg.num_experts_per_tok))
                        : 0;
    const size_t kRows = static_cast<size_t>(std::max(r_max, m.w4moe_prefill_rows));
    const size_t kPairs = kRows * kTopK;
    m.w4moe_logits = core::DeviceBuffer<uint16_t>(kRows * static_cast<size_t>(cfg.num_experts));
    m.w4moe_ids = core::DeviceBuffer<int32_t>(kPairs);
    m.w4moe_weights = core::DeviceBuffer<float>(kPairs);
    const bool any_tq = std::any_of(m.layers.begin(), m.layers.end(), [](const auto& lp) { return lp->grouped_tq; }) ||
                        (m.mtp_layer && m.mtp_layer->grouped_tq);
    const bool any_w4a4 = std::any_of(m.layers.begin(), m.layers.end(), [](const auto& lp) { return lp->grouped_w4a4; }) ||
                          (m.mtp_layer && m.mtp_layer->grouped_w4a4);
    if (kRows > 1 || any_tq || any_w4a4)
      m.w4moe_plan = core::DeviceBuffer<int32_t>(static_cast<size_t>(qwen4moe::kMoePlanInts));
    if (any_tq || any_w4a4) {
      const size_t H = static_cast<size_t>(m.hidden), I = static_cast<size_t>(cfg.moe_intermediate_size);
      const size_t nmax = std::max(2 * I, H);
      m.tq_a0 = core::DeviceBuffer<uint16_t>(kPairs * H);
      m.tq_a1 = core::DeviceBuffer<uint16_t>(kPairs * H);
      m.tq_a0d = core::DeviceBuffer<uint16_t>(kPairs * I);
      if (any_w4a4) {
        // One quant_act launch per expert GEMM covers all kPairs rows: A4 is the fragment map
        // (row tiles of 16, 64 words per (tile, K=32 block)), SA the [K/128][kPairs] scales.
        const size_t tiles = (kPairs + 15) / 16;
        m.tq_a4_gu = core::DeviceBuffer<uint32_t>(tiles * (H / 32) * 64);
        m.tq_sa_gu = core::DeviceBuffer<float>((H / 128) * kPairs);
        m.tq_a4_down = core::DeviceBuffer<uint32_t>(tiles * (I / 32) * 64);
        m.tq_sa_down = core::DeviceBuffer<float>((I / 128) * kPairs);
      }
      m.tq_ws = core::DeviceBuffer<float>(static_cast<size_t>(kTqSkgPairs) * 4 * 16 * nmax);
      m.tq_tickets = core::DeviceBuffer<uint32_t>(static_cast<size_t>(kTqSkgPairs) * nmax / 128);
      m.tq_tickets.Zero();
    }
    if (m.w4moe_prefill_rows > r_max) m.w4moe_counts = core::DeviceBuffer<int32_t>(static_cast<size_t>(cfg.num_experts));
    m.w4moe_x_f16 = core::DeviceBuffer<uint16_t>(kRows * static_cast<size_t>(m.hidden));
    m.w4moe_gu = core::DeviceBuffer<uint16_t>(kPairs * 2 * kInter);
    m.w4moe_h_f16 = core::DeviceBuffer<uint16_t>(kPairs * kInter);
    m.w4moe_yp = core::DeviceBuffer<uint16_t>(kPairs * static_cast<size_t>(m.hidden));
    m.w4moe_shared_g = core::DeviceBuffer<uint16_t>(kRows * kSharedInter);
    m.w4moe_shared_u = core::DeviceBuffer<uint16_t>(kRows * kSharedInter);
    m.w4moe_shared_h = core::DeviceBuffer<uint16_t>(kRows * kSharedInter);
    m.w4moe_shared_y = core::DeviceBuffer<uint16_t>(kRows * static_cast<size_t>(m.hidden));
    m.w4moe_shared_gate_logit = core::DeviceBuffer<uint16_t>(kRows);
    if (m.cat_n > 0) m.w4moe_cat_out = core::DeviceBuffer<uint16_t>(kRows * static_cast<size_t>(m.cat_n));
    const bool any_mx =
        std::any_of(m.layers.begin(), m.layers.end(),
                    [](const auto& lp) { return lp->grouped_mx || lp->grouped_w8 || lp->grouped_iqr; }) ||
        (m.mtp_layer && (m.mtp_layer->grouped_mx || m.mtp_layer->grouped_w8 || m.mtp_layer->grouped_iqr));
    if (any_mx) {
      m.mx_counts = core::DeviceBuffer<int32_t>(static_cast<size_t>(cfg.num_experts));
      m.mx_offsets = core::DeviceBuffer<int32_t>(static_cast<size_t>(cfg.num_experts) + 1);
      m.mx_sorted = core::DeviceBuffer<int32_t>(kPairs);
      m.mx_pos = core::DeviceBuffer<int32_t>(kPairs);
      m.mx_xs = core::DeviceBuffer<uint16_t>(kPairs * static_cast<size_t>(m.hidden));
    }
    const bool any_iqr = std::any_of(m.layers.begin(), m.layers.end(), [](const auto& lp) { return lp->grouped_iqr; });
    if (any_iqr) {
      const size_t wmax = static_cast<size_t>(std::max<int64_t>(m.hidden, cfg.moe_intermediate_size));
      m.iqr_rot = core::DeviceBuffer<uint16_t>(kPairs * wmax);
      m.iqr_act_rot = core::DeviceBuffer<uint16_t>(kPairs * static_cast<size_t>(cfg.moe_intermediate_size));
      m.iqr_rot_f32 = core::DeviceBuffer<float>(128 * wmax);
      m.iqr_xrot = core::DeviceBuffer<uint16_t>(kRows * static_cast<size_t>(m.hidden));
    }
  }
  if (const char* e = std::getenv("R4DX_Q4_PREFILL_PROFILE"); e != nullptr && *e != '\0' && std::string(e) != "0") {
    m.pf_on = true;
    m.pf_sync = std::string(e) == "2";
  }
  if (const char* e = std::getenv("R4DX_Q4_DECODE_PROFILE"); e != nullptr && *e != '\0' && std::string(e) != "0") {
    m.dp_on = true;
    m.dp_sync = std::string(e) == "2";
  }
  if (m.pf_on || m.dp_on) {
    Impl* mp = &m;
    m.pf_mark_fn = [mp](const char* phase) { mp->PfMark(phase); };
  }
  // Prewarm GDN control cache across all chunk sizes and decode windows so it never calls hipMalloc during stream capture or TP collectives
  m.control.Prewarm(m.opt.max_rows, 0, 1);
  if (m.spec_window > 1) m.control.Prewarm(m.spec_window, 0, m.spec_window);

  // The arena: the largest block's demand, plus room for the ApplyLinear scratch of its (up to 64-row) chunks that the
  // sizes above leave out (trellis: the transformed A and the split-group partials; a handful of GEMMs per block).
  constexpr size_t kLinearScratch = size_t{256} << 20;
  m.arena.Reserve(block_arena + kLinearScratch);
  m.expert_arena.Reserve(size_t{96} << 20);
  R4DX_HIP_CHECK(hipStreamSynchronize(nullptr));  // the null-stream memsets / uploads above
  m.stream.Synchronize();
}

Qwen4MoeStage::~Qwen4MoeStage() {
  if (!impl_) return;
  Qwen4MoeDeviceScope dev(impl_->device);
  static_cast<void>(hipStreamSynchronize(impl_->stream.get()));
  impl_->PfReport();
  impl_->DpReport();
  impl_.reset();  // frees on the stage's device
}

int Qwen4MoeStage::Device() const { return impl_->device; }
hipStream_t Qwen4MoeStage::Stream() const { return impl_->stream.get(); }
int64_t Qwen4MoeStage::FirstLayer() const { return impl_->first; }
int64_t Qwen4MoeStage::EndLayer() const { return impl_->end; }
bool Qwen4MoeStage::HasHead() const { return impl_->head_refs.has_value(); }
bool Qwen4MoeStage::HasPle() const { return impl_->has_ple; }
int64_t Qwen4MoeStage::SpecWindow() const { return impl_->spec_window; }
bool Qwen4MoeStage::HasMtp() const { return impl_->mtp_layer != nullptr; }
void Qwen4MoeStage::SetTapDest(uint16_t* base) {
  if (base != nullptr && impl_->tap_layers.empty()) Fail("SetTapDest: this stage has no tapped layer");
  impl_->tap_dest = base;
}
void Qwen4MoeStage::SetTapDestDev(uint16_t* base_dev) {
  if (base_dev != nullptr && impl_->tap_layers.empty()) Fail("SetTapDestDev: this stage has no tapped layer");
  impl_->tap_dest_dev = base_dev;
}
bool Qwen4MoeStage::HasTaps() const { return !impl_->tap_layers.empty(); }
double Qwen4MoeStage::LastRunMs() const { return impl_->last_run_ms; }
double Qwen4MoeStage::LastHeadMs() const { return impl_->last_head_ms; }
double Qwen4MoeStage::LastPleWaitMs() const { return impl_->last_ple_wait_ms; }

void Qwen4MoeStage::SetProfile(bool on) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  m.profile_recorded = m.head_profile_recorded = m.pre_recorded = false;
  m.tails_recorded = 0;
  for (hipEvent_t* e : {&m.ev_begin, &m.ev_end, &m.hev_begin, &m.hev_end, &m.ev_pre, &m.tail[0], &m.tail[1]}) {
    if (on && *e == nullptr) R4DX_HIP_CHECK(hipEventCreate(e));
    if (!on && *e != nullptr) {
      static_cast<void>(hipEventDestroy(*e));
      *e = nullptr;
    }
  }
}

namespace {
double EventMs(hipEvent_t begin, hipEvent_t end) {
  float ms = 0.0f;
  if (hipEventSynchronize(end) != hipSuccess || hipEventElapsedTime(&ms, begin, end) != hipSuccess) return 0.0;
  return static_cast<double>(ms);
}
}  // namespace

double Qwen4MoeStage::LastGpuMs() {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  return m.profile_recorded ? EventMs(m.ev_begin, m.ev_end) : 0.0;
}

double Qwen4MoeStage::LastHeadGpuMs() {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  return m.head_profile_recorded ? EventMs(m.hev_begin, m.hev_end) : 0.0;
}

bool Qwen4MoeStage::LastStepGapsMs(double* idle_ms, double* pre_ms) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.pre_recorded || !m.profile_recorded || m.tails_recorded < 2) return false;
  // tail[tail_next] is the previous step's head end (the current one is tail[tail_next ^ 1])
  *idle_ms = EventMs(m.tail[m.tail_next], m.ev_pre);
  *pre_ms = EventMs(m.ev_pre, m.ev_begin);
  return true;
}

void Qwen4MoeStage::SetCapture(Qwen4MoeCaptureFn fn) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  m.capture = std::move(fn);
  if (m.capture && m.head_refs && m.logits_all.size() == 0 && m.comm == nullptr) {
    m.logits_all = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.opt.max_rows * m.vocab));
  }
}

// ---- chunk input ----------------------------------------------------------------------------------------------------

void Qwen4MoeStage::LoadEmbedding(const uint16_t* host_rows, int64_t rows) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (rows < 1 || rows > m.opt.max_rows) Fail("LoadEmbedding: rows out of range");
  m.UseStreamFor(rows);
  if (m.ev_pre != nullptr) {
    R4DX_HIP_CHECK(hipEventRecord(m.ev_pre, m.stream.get()));
    m.pre_recorded = true;
  }
  const uint16_t* src_dev = nullptr;
  if (rows <= 64) {
    void* dp = nullptr;
    if (hipHostGetDevicePointer(&dp, const_cast<uint16_t*>(host_rows), 0) == hipSuccess && dp != nullptr) {
      src_dev = reinterpret_cast<const uint16_t*>(dp);
    } else {
      static_cast<void>(hipGetLastError());
    }
  }
  if (src_dev == nullptr) {
    R4DX_HIP_CHECK(hipMemcpyAsync(m.emb_in.data(), host_rows, static_cast<size_t>(rows * m.hidden) * 2,
                                  hipMemcpyHostToDevice, m.stream.get()));
    src_dev = m.emb_in.data();
  }
  // table = the staged rows themselves, ids = 0 .. rows - 1: the gather degenerates to the repeat
  qwen4moe::EmbedRepeat(m.stream.get(), src_dev, rows, m.iota.data(), rows, static_cast<int>(m.hidden),
                        static_cast<int>(m.hc), m.h.data());
}

void Qwen4MoeStage::LoadResidual(const uint16_t* host_rows, int64_t rows) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (rows < 1 || rows > m.opt.max_rows) Fail("LoadResidual: rows out of range");
  m.UseStreamFor(rows);
  R4DX_HIP_CHECK(hipMemcpyAsync(m.h.data(), host_rows, static_cast<size_t>(rows * m.wide) * 2,
                                hipMemcpyHostToDevice, m.stream.get()));
}

void Qwen4MoeStage::StoreResidual(uint16_t* host_rows, int64_t rows) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (rows < 1 || rows > m.opt.max_rows) Fail("StoreResidual: rows out of range");
  R4DX_HIP_CHECK(hipMemcpyAsync(host_rows, m.h.data(), static_cast<size_t>(rows * m.wide) * 2,
                                hipMemcpyDeviceToHost, m.stream.get()));
  m.stream.Synchronize();
}
// ---- the layers -----------------------------------------------------------------------------------------------------

void Qwen4MoeStage::Impl::RunGdn(LayerRt& L, const Qwen4MoeChunk& c) {
  if (ProfSkip("gdn")) return;
  Qwen4MoeGdnCall call;
  if (c.batch != nullptr) {
    // batched decode: one multi-sequence launch over the rows, each reading / writing its slot's state in the batch manager
    call.is_prefill = false;
    call.num_seqs = c.rows;
    call.batch_cu = bmeta.data() + kBmCu;
    call.batch_cache_idx = bmeta.data() + kBmCidx;
    call.batch_sidx = bmeta.data() + kBmSidx;
    if (pf_active) call.mark = &pf_mark_fn;
    L.gdn->Forward(stream.get(), arena, *L.gdn_batch, control, x.data(), blk.data(), c.rows, call);
    return;
  }
  call.is_prefill = c.is_prefill;
  call.has_init = c.first_pos > 0;
  call.prefill_recurrent = c.gdn_prefill_recurrent;
  if (spec_window > 1 && !c.is_prefill) {
    call.verify = c.verify;
    call.num_accepted = num_accepted_valid ? num_accepted_dev.data() : nullptr;
    call.gdn_pending = book.Pending() ? num_accepted_dev.data() : nullptr;
  }
  if (pf_active) call.mark = &pf_mark_fn;
  L.gdn->Forward(stream.get(), arena, *L.gdn_states, control, x.data(), blk.data(), c.rows, call);
}

// qwen4_moe prefill: w4a16 linears launch up to 1024 rows per GEMM (ScopedW4a16WideRows); R4DX_Q4_GDN_LEGACY=1 keeps 64.
static int64_t WideRowsFor(int64_t T) {
  static const bool legacy = [] { const char* e = std::getenv("R4DX_Q4_GDN_LEGACY"); return e != nullptr && e[0] == '1'; }();
  return (T > 64 && !legacy) ? 1024 : 0;
}

void Qwen4MoeStage::Impl::RunQsaOn(LayerRt& L, int64_t first_pos, int64_t T, const int32_t* pos_dev,
                                   const int32_t* rope_dev, bool run_o_proj, int64_t row0, uint16_t* out_base,
                                   const qwen4moe::QsaLayerCore* sel_from) {
  const hipStream_t s = stream.get();
  ScopedW4a16WideRows wide_rows(WideRowsFor(T));
  const uint16_t* x_in = x.data() + row0 * hidden;
  uint16_t* blk_out = (out_base != nullptr ? out_base : blk.data()) + row0 * hidden;
  const int64_t q_width = cfg.num_attention_heads * cfg.head_dim;
  const int64_t kv_width = cfg.num_key_value_heads * cfg.head_dim;
  const int64_t idx_width = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
  uint16_t* qg = arena.Alloc<uint16_t>(static_cast<size_t>(T * 2 * q_width));
  uint16_t* k = arena.Alloc<uint16_t>(static_cast<size_t>(T * kv_width));
  uint16_t* v = arena.Alloc<uint16_t>(static_cast<size_t>(T * kv_width));
  uint16_t* idxqk = arena.Alloc<uint16_t>(static_cast<size_t>(T * idx_width));
  qwen4moe::ApplyBf16Linear(s, arena, *L.qg, x_in, qg, T);
  qwen4moe::ApplyBf16Linear(s, arena, *L.k, x_in, k, T);
  qwen4moe::ApplyBf16Linear(s, arena, *L.v, x_in, v, T);
  qwen4moe::ApplyBf16Linear(s, arena, *L.idx_qk, x_in, idxqk, T);
  PfMark("qsa.proj");
  qwen4moe::QsaInputs in;
  in.qg = qg;
  in.k = k;
  in.v = v;
  in.idxqk = idxqk;
  uint16_t* attn = L.qsa_core->Forward(s, arena, in, L.qsa_w, *L.kv, static_cast<int>(first_pos),
                                       static_cast<int>(T), pos_dev, rope_dev, nullptr, nullptr, sel_from);
  if (run_o_proj) {
    CapBf16(L.index, "attn_pre_o", attn, T, q_width, first_pos);
    if (capture) {
      // the selection of the chunk's rows: ascending token ids (stride = SelectStride()) and counts, valid for the rows whose
      // query saw more complete blocks than the budget keeps (the others attend densely to [0, p])
      Cap(L.index, "sel_tokens", L.qsa_core->SelectedTokens(), Qwen4MoeCapture::Dtype::kI32, T, L.qsa_core->SelectStride(),
          first_pos);
      Cap(L.index, "sel_count", L.qsa_core->SelectedCounts(), Qwen4MoeCapture::Dtype::kI32, T, 1, first_pos);
    }
    qwen4moe::ApplyBf16Linear(s, arena, *L.o, attn, blk_out, T);
  }
  PfMark("qsa.o");
}

void Qwen4MoeStage::Impl::RunQsa(LayerRt& L, const Qwen4MoeChunk& c) {
  if (ProfSkip("qsa")) return;
  if (c.batch != nullptr) {
    RunQsaBatch(L, c);
    return;
  }
  // Pieces of at most kMaxChunk rows, in order: piece i writes its KV / block keys before piece i + 1 attends, so this is the
  // same causal computation as consecutive chunks of that size (every QSA op is per row given the cache).
  constexpr int64_t kPiece = qwen4moe::QsaLayerCore::kMaxChunk;
  // A dual chunk (docs/qwen4moe-hybrid.md) runs the complement's shard right after each own piece, attending over the own
  // selection (QsaLayerCore::Forward sel_from) into blk_peer; ReduceSplit then only adds.
  LayerRt* const C = (dual_active && !qsa_dual_off) ? &Comp(L.index) : nullptr;
  for (int64_t r0 = 0; r0 < c.rows; r0 += kPiece) {
    if (r0 > 0) arena.Reset();
    const int64_t n = std::min<int64_t>(kPiece, c.rows - r0);
    RunQsaOn(L, c.first_pos + r0, n, positions.data() + r0, rope_dev + 3 * r0, /*run_o_proj=*/true, r0);
    if (C != nullptr) {
      arena.Reset();
      RunQsaOn(*C, c.first_pos + r0, n, positions.data() + r0, rope_dev + 3 * r0, /*run_o_proj=*/true, r0, blk_peer.data(),
               L.qsa_core.get());
    }
  }
  qsa_dual_done = C != nullptr;
}

// Fills the step metadata (positions, 3-axis rope rows, the GDN launch arrays) and uploads it in one async copy. The previous step ended
// synchronized, so nothing still reads either buffer.
void Qwen4MoeStage::Impl::UploadBatchMeta(const Qwen4MoeBatchRows& b) {
  if (b.rows < 1 || b.rows > batch_slots || b.slots == nullptr || b.pos == nullptr) Fail("a batch step needs 1..batch_slots rows with slots and positions");
  int32_t* h = bmeta_host.data();
  GdnStateManager* gm = nullptr;
  for (const auto& lp : layers) {
    if (lp->gdn_batch) {
      gm = lp->gdn_batch.get();
      break;
    }
  }
  uint32_t seen = 0;
  for (int r = 0; r < b.rows; ++r) {
    const int sl = b.slots[r];
    if (sl < 0 || sl >= batch_slots || (seen & (1u << sl))) Fail("batch step: slot out of range or repeated");
    seen |= 1u << sl;
    const int64_t pos = b.pos[r];
    if (pos < 0 || pos >= batch_ctx) Fail("batch step: position outside the slot");
    const int64_t rp = pos + (b.rope_delta != nullptr ? b.rope_delta[r] : 0);
    h[kBmPos + r] = static_cast<int32_t>(pos);
    for (int a = 0; a < 3; ++a) h[kBmRope + 3 * r + a] = static_cast<int32_t>(rp);
    const int32_t phys = gm != nullptr ? gm->SlotForSeq(sl) : sl + 1;
    h[kBmCu + r] = r;
    h[kBmCidx + r] = phys;
    h[kBmSidx + r] = phys;
  }
  h[kBmCu + b.rows] = b.rows;
  R4DX_HIP_CHECK(hipMemcpyAsync(bmeta.data(), h, static_cast<size_t>(kBmInts) * sizeof(int32_t), hipMemcpyHostToDevice, stream.get()));
}

// One QSA layer of a batched step. The four projections run over all rows; the attention itself is one T == 1 launch chain per row on
// that row's slot (its own fp8 KV cache and key state), the chain a lone decode step runs; the output projection runs over all rows.
void Qwen4MoeStage::Impl::RunQsaBatch(LayerRt& L, const Qwen4MoeChunk& c) {
  const hipStream_t s = stream.get();
  const Qwen4MoeBatchRows& b = *c.batch;
  const int64_t B = c.rows;
  const int64_t q_width = cfg.num_attention_heads * cfg.head_dim;
  const int64_t kv_width = cfg.num_key_value_heads * cfg.head_dim;
  const int64_t idx_width = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
  uint16_t* qg = arena.Alloc<uint16_t>(static_cast<size_t>(B * 2 * q_width));
  uint16_t* k = arena.Alloc<uint16_t>(static_cast<size_t>(B * kv_width));
  uint16_t* v = arena.Alloc<uint16_t>(static_cast<size_t>(B * kv_width));
  uint16_t* idxqk = arena.Alloc<uint16_t>(static_cast<size_t>(B * idx_width));
  uint16_t* attn = arena.Alloc<uint16_t>(static_cast<size_t>(B * q_width));
  qwen4moe::ApplyBf16Linear(s, arena, *L.qg, x.data(), qg, B);
  qwen4moe::ApplyBf16Linear(s, arena, *L.k, x.data(), k, B);
  qwen4moe::ApplyBf16Linear(s, arena, *L.v, x.data(), v, B);
  qwen4moe::ApplyBf16Linear(s, arena, *L.idx_qk, x.data(), idxqk, B);
  PfMark("qsa.proj");
  for (int r = 0; r < B; ++r) {
    qwen4moe::QsaInputs in;
    in.qg = qg + r * 2 * q_width;
    in.k = k + r * kv_width;
    in.v = v + r * kv_width;
    in.idxqk = idxqk + r * idx_width;
    const size_t sl = static_cast<size_t>(b.slots[r]);
    L.qsa_core->Forward(s, arena, in, L.qsa_w, *L.kv_slots[sl], static_cast<int>(b.pos[r]), 1, bmeta.data() + kBmPos + r,
                        bmeta.data() + kBmRope + 3 * r, L.qsa_slots[sl].get(), attn + r * q_width);
  }
  qwen4moe::ApplyBf16Linear(s, arena, *L.o, attn, blk.data(), B);
  PfMark("qsa.o");
}

void Qwen4MoeStage::Impl::RunMtpFuse(const uint16_t* h_in, const uint16_t* emb_dev, uint16_t* out_wide, int64_t rows) {
  const hipStream_t s = stream.get();
  const float eps = static_cast<float>(cfg.rms_norm_eps);
  uint16_t* e_norm = arena.Alloc<uint16_t>(static_cast<size_t>(rows * hidden));
  uint16_t* h_norm = arena.Alloc<uint16_t>(static_cast<size_t>(rows * wide));
  uint16_t* e_proj = arena.Alloc<uint16_t>(static_cast<size_t>(rows * hidden));
  uint16_t* h_proj = arena.Alloc<uint16_t>(static_cast<size_t>(rows * wide));
  qwen4moe::Check(kCtx, q4x_grouped_rmsnorm_bf16(emb_dev, mtp_refs->pre_fc_norm_embedding, e_norm, rows, 1,
                                                 static_cast<int>(hidden), eps, s),
                  "mtp pre_fc_norm_embedding");
  qwen4moe::Check(kCtx, q4x_grouped_rmsnorm_bf16(h_in, mtp_refs->pre_fc_norm_hidden, h_norm, rows, static_cast<int>(hc),
                                                 static_cast<int>(hidden), eps, s),
                  "mtp pre_fc_norm_hidden");
  qwen4moe::ApplyBf16Linear(s, arena, mtp_fc_emb, e_norm, e_proj, rows);
  qwen4moe::ApplyBf16Linear(s, arena, mtp_fc_hid, h_norm, h_proj, rows * hc);
  qwen4moe::Check(kCtx, q4x_mtp_fuse_add_bf16(h_proj, e_proj, out_wide, rows, static_cast<int>(hc),
                                              static_cast<int>(hidden), s),
                  "mtp fuse add");
}

int32_t Qwen4MoeStage::Impl::ArgmaxFromLogitsBf16(const uint16_t* logits_bf16, bool record_head_event) {
  const hipStream_t s = stream.get();
  if (comm != nullptr) {
    r4dx_model_widen_bf16_to_f32(reinterpret_cast<int64_t>(logits_bf16), reinterpret_cast<int64_t>(logits_dev.data()),
                                 vocab_local, reinterpret_cast<int64_t>(s));
    r4dx_argmax_val_f32(reinterpret_cast<int64_t>(logits_dev.data()),
                        reinterpret_cast<int64_t>(argmax_pair_dev.data()),
                        reinterpret_cast<int64_t>(argmax_pair_dev.data() + 1), vocab_local,
                        reinterpret_cast<int64_t>(s));
    if (qwen4moe::FuseEnvOn("R4DX_Q4_TP_DEV_ARGMAX") &&
        comm->AllReduceArgmaxPair(argmax_pair_dev.data(), static_cast<int32_t>(vocab_offset), argmax_dev.data(), s)) {
      R4DX_HIP_CHECK(hipMemcpyAsync(greedy_host.data(), argmax_dev.data(), sizeof(int32_t), hipMemcpyDeviceToHost, s));
      if (record_head_event && hev_end != nullptr) {
        R4DX_HIP_CHECK(hipEventRecord(hev_end, s));
        RecordTail();
        head_profile_recorded = true;
      }
      stream.Synchronize();
      return greedy_host[0];
    }
    if (record_head_event && hev_end != nullptr) {
      R4DX_HIP_CHECK(hipEventRecord(hev_end, s));
        RecordTail();
      head_profile_recorded = true;
    }
    stream.Synchronize();
    tp::ArgmaxPair mine{};
    static_assert(sizeof(tp::ArgmaxPair) == 2 * sizeof(int32_t), "{idx, value} pair is two 32-bit words");
    R4DX_HIP_CHECK(hipMemcpy(&mine, argmax_pair_dev.data(), sizeof(mine), hipMemcpyDeviceToHost));
    mine.idx += static_cast<int32_t>(vocab_offset);
    std::vector<tp::ArgmaxPair> all(static_cast<size_t>(comm->World()));
    comm->HostAllGather(&mine, sizeof(mine), all.data());
    return tp::MergeArgmax(all.data(), comm->World());
  }
  r4dx_argmax_bf16(reinterpret_cast<int64_t>(logits_bf16), reinterpret_cast<int64_t>(argmax_dev.data()), vocab,
                   reinterpret_cast<int64_t>(s));
  R4DX_HIP_CHECK(hipMemcpyAsync(greedy_host.data(), argmax_dev.data(), sizeof(int32_t), hipMemcpyDeviceToHost, s));
  if (record_head_event && hev_end != nullptr) {
    R4DX_HIP_CHECK(hipEventRecord(hev_end, s));
        RecordTail();
    head_profile_recorded = true;
  }
  stream.Synchronize();
  return greedy_host[0];
}

void Qwen4MoeStage::Impl::RunMoeGroupedDecode(LayerRt& L) {
  const hipStream_t s = stream.get();
  const Qwen4MoeMoeRefs& e = *L.moe_refs;
  const int top_k = static_cast<int>(cfg.num_experts_per_tok);
  const int hidden_dim = static_cast<int>(cfg.hidden_size);
  const int shared_inter = static_cast<int>(cfg.shared_expert_intermediate_size);
  const bool q4_moe = (hidden_dim == 2048);

  // 1. Router GEMM
  qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.router, x.data(), dmoe_logits.data(), 1);

  // 2. Route kernel
  qwen4moe::Check(kCtx, q4x_moe_route_bf16(dmoe_logits.data(), dmoe_ids.data(), dmoe_weights.data(), nullptr, 1,
                                           static_cast<int>(cfg.num_experts), top_k, cfg.norm_topk_prob ? 1 : 0, s),
                  "grouped route");

  // 3. Shared expert GEMMs (asynchronous)
  qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_gate_proj, x.data(), dmoe_shared_g.data(), 1);
  qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_up_proj, x.data(), dmoe_shared_u.data(), 1);
  qwen4moe::Check(kCtx,
                  q4x_moe_silu_mul_bf16(dmoe_shared_g.data(), dmoe_shared_u.data(), dmoe_shared_h.data(), 1,
                                        shared_inter, shared_inter, shared_inter, s),
                  "grouped shared silu_mul");
  qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_down_proj, dmoe_shared_h.data(), dmoe_shared_y.data(), 1);
  qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_gate, x.data(), dmoe_shared_gate_logit.data(), 1);

  // 4. Sort selected expert IDs on device
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedMoeDecodeSort(dmoe_ids.data(), dmoe_weights.data(), dmoe_ids_sorted.data(),
                                                 dmoe_weights_sorted.data(), top_k, s),
                  "grouped sort");

  // 5-8. Grouped trellis input transform, gate_up GEMV, fused silu+transform, down GEMV
  if (q4_moe) {
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedTrellisInputGateUpQ4Moe(x.data(), dmoe_ids_sorted.data(), e.trellis_ptrs.gate_up_suh,
                                                             dmoe_a0_gu.data(), dmoe_a1_gu.data(), top_k, s),
                    "grouped gate_up input transform");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedTrellisGemvGateUpQ4Moe(e.trellis_ptrs.gate_up_bits, dmoe_a0_gu.data(),
                                                            dmoe_a1_gu.data(), dmoe_ids_sorted.data(),
                                                            e.trellis_ptrs.gate_up_w, e.trellis_ptrs.gate_up_svh,
                                                            dmoe_gu.data(), dmoe_ws_gu.data(), dmoe_tickets_gu.data(),
                                                            top_k, s),
                    "grouped gate_up GEMV");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedSiluMulTrellisInputDownQ4Moe(dmoe_gu.data(), dmoe_ids_sorted.data(),
                                                                  e.trellis_ptrs.down_suh, dmoe_a0_down.data(), top_k,
                                                                  s),
                    "grouped silu_mul / down input transform");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedTrellisGemvDownQ4Moe(e.trellis_ptrs.down_bits, dmoe_a0_down.data(),
                                                          dmoe_ids_sorted.data(), e.trellis_ptrs.down_w,
                                                          e.trellis_ptrs.down_svh, dmoe_yp.data(), dmoe_ws_down.data(),
                                                          dmoe_tickets_down.data(), top_k, s),
                    "grouped down GEMV");
  } else {
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedTrellisInputGateUp(x.data(), dmoe_ids_sorted.data(), e.trellis_ptrs.gate_up_suh,
                                                        dmoe_a0_gu.data(), dmoe_a1_gu.data(), top_k, s),
                    "grouped gate_up input transform");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedTrellisGemvGateUp(e.trellis_ptrs.gate_up_bits, dmoe_a0_gu.data(),
                                                       dmoe_a1_gu.data(), dmoe_ids_sorted.data(),
                                                       e.trellis_ptrs.gate_up_w, e.trellis_ptrs.gate_up_svh,
                                                       dmoe_gu.data(), dmoe_ws_gu.data(), dmoe_tickets_gu.data(),
                                                       top_k, s),
                    "grouped gate_up GEMV");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedSiluMulTrellisInputDown(dmoe_gu.data(), dmoe_ids_sorted.data(),
                                                             e.trellis_ptrs.down_suh, dmoe_a0_down.data(), top_k, s),
                    "grouped silu_mul / down input transform");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedTrellisGemvDown(e.trellis_ptrs.down_bits, dmoe_a0_down.data(),
                                                     dmoe_ids_sorted.data(), e.trellis_ptrs.down_w,
                                                     e.trellis_ptrs.down_svh, dmoe_yp.data(), dmoe_ws_down.data(),
                                                     dmoe_tickets_down.data(), top_k, s),
                    "grouped down GEMV");
  }

  // 9. Combine
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedMoeDecodeCombine(dmoe_yp.data(), dmoe_weights_sorted.data(), dmoe_shared_y.data(),
                                                    dmoe_shared_gate_logit.data(), blk.data(), top_k, hidden_dim, s),
                  "grouped combine");
}

void Qwen4MoeStage::Impl::RunMoeGroupedW4a16(LayerRt& L, int64_t rows, int64_t row0) {
  if (ProfSkip("moe")) return;
  const hipStream_t s = stream.get();
  // rows [row0, row0 + rows) of x / blk: a chunk larger than the scratch (w4moe_prefill_rows) runs in pieces
  const uint16_t* const xr = x.data() + row0 * cfg.hidden_size;
  uint16_t* const blkr = blk.data() + row0 * cfg.hidden_size;
  const Qwen4MoeMoeRefs& e = *L.moe_refs;
  const Qwen4MoeMoeW4a16Pointers& w4 = e.w4a16_ptrs;
  const int top_k = static_cast<int>(cfg.num_experts_per_tok);
  const int hidden_dim = static_cast<int>(cfg.hidden_size);
  const int inter = static_cast<int>(cfg.moe_intermediate_size);
  const int shared_inter = static_cast<int>(cfg.shared_expert_intermediate_size);
  const int num_experts = static_cast<int>(cfg.num_experts);
  ScopedW4a16WideRows wide_rows(WideRowsFor(rows));
  const int r = static_cast<int>(rows);
  const int pairs = r * top_k;

  // rows > 1 with the stacked weights: ONE GEMM gives [router logits | shared gate | shared up | shared_gate logit] per row
  const bool cat = moe_cat_rows && rows > 1 && L.moe_cat.N > 0 && w4moe_cat_out.size() >= static_cast<size_t>(rows * L.moe_cat.N);
  const bool dcat = rows == 1 && DecodeCat(L, num_experts, shared_inter);
  const uint16_t* logits = w4moe_logits.data();
  int64_t logits_ld = num_experts;
  const uint16_t *sg = w4moe_shared_g.data(), *su = w4moe_shared_u.data(), *sgl = w4moe_shared_gate_logit.data();
  int64_t sg_ld = shared_inter, gate_ld = 1;
  if (cat) {
    const int64_t Nt = L.moe_cat.N;
    qwen4moe::ApplyBf16Linear(s, arena, L.moe_cat, xr, w4moe_cat_out.data(), rows);
    PfMark("moe.router");
    logits = w4moe_cat_out.data();
    logits_ld = Nt;
    sg = logits + num_experts;
    su = sg + shared_inter;
    sgl = su + shared_inter;
    sg_ld = Nt;
    gate_ld = Nt;
  } else if (dcat) {
    // one GEMV over [router | shared gate | shared up] (bit-identical: see DecodeCat); shared_gate keeps its own launch
    const int64_t Nd = num_experts + 2 * shared_inter;
    const LinearTuning t = PickTuning(Layout::kBf16, num_experts, hidden_dim, 1);
    core::r4d::GemmBf16NtM64(xr, L.moe_cat.bf16_w.data(), w4moe_cat_out.data(), 1, hidden_dim, static_cast<int>(Nd), t.WV,
                             t.SK, t.MB, s);
    logits = w4moe_cat_out.data();
    logits_ld = Nd;
    sg = logits + num_experts;
    su = sg + shared_inter;
    sg_ld = Nd;
  }
  // a dual chunk's complement pass (ReduceSplit): the router and shared_gate are replicated weights over the same x, so the
  // own pass's top-k and shared-gate logit are this pass's too
  const bool reuse = moe_reuse_route && !cat && !dcat && row0 == 0;
  if (!cat && !dcat && !reuse) qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.router, xr, w4moe_logits.data(), rows);
  if (!reuse) {
    qwen4moe::Check(kCtx,
                    q4x_moe_route_bf16_ld(logits, logits_ld, w4moe_ids.data(), w4moe_weights.data(), nullptr, rows,
                                          num_experts, top_k, cfg.norm_topk_prob ? 1 : 0, s),
                    "grouped w4a16 route");
  }
  if (!cat) PfMark("moe.router");

  if (!cat && !dcat) {
    qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_gate_proj, xr, w4moe_shared_g.data(), rows);
    qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_up_proj, xr, w4moe_shared_u.data(), rows);
  }
  qwen4moe::Check(kCtx,
                  q4x_moe_silu_mul_bf16(sg, su, w4moe_shared_h.data(), rows, shared_inter, sg_ld, sg_ld, s),
                  "grouped w4a16 shared silu_mul");
  qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_down_proj, w4moe_shared_h.data(), w4moe_shared_y.data(), rows);
  if (!cat && !reuse) qwen4moe::ApplyBf16Linear(s, arena, *L.moe_w.shared_gate, xr, w4moe_shared_gate_logit.data(), rows);
  PfMark("moe.shared");

  if (L.grouped_mx) {
    RunMoeExpertsMxfp8(L, xr, r, sgl, gate_ld, blkr);
    return;
  }
  if (L.grouped_w8) {
    RunMoeExpertsW8a16(L, xr, r, sgl, gate_ld, blkr);
    return;
  }
  if (L.grouped_iqr) {
    RunMoeExpertsIqr(L, xr, r, sgl, gate_ld, blkr);
    return;
  }
  if (L.grouped_w4a4) {
    RunMoeExpertsW4a4(L, xr, r, sgl, gate_ld, blkr);
    return;
  }
  if (L.grouped_tq) {
    RunMoeExpertsTrellis(L, xr, r, sgl, gate_ld, blkr);
    return;
  }
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedW4a16CastBf16ToF16(xr, w4moe_x_f16.data(), rows * hidden_dim, s),
                  "grouped w4a16 cast input");

  if (rows == 1) {
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedW4a16GemmM1(w4.gate_up_group, w4moe_x_f16.data(), w4moe_ids.data(),
                                                 w4.gate_up_wq, w4.gate_up_wsz, w4moe_gu.data(), hidden_dim, 2 * inter,
                                                 top_k, /*per_slot_a=*/false, s),
                    "grouped w4a16 gate_up M1");
    PfMark("moe.gate_up");
    qwen4moe::Check(kCtx, qwen4moe::GroupedW4a16SiluMulToF16(w4moe_gu.data(), w4moe_h_f16.data(), pairs, inter, s),
                    "grouped w4a16 silu_mul");
    PfMark("moe.silu");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedW4a16GemmM1(w4.down_group, w4moe_h_f16.data(), w4moe_ids.data(), w4.down_wq,
                                                 w4.down_wsz, w4moe_yp.data(), inter, hidden_dim, top_k,
                                                 /*per_slot_a=*/true, s),
                    "grouped w4a16 down M1");
    PfMark("moe.down");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedW4a16CombineRows(w4moe_yp.data(), nullptr, w4moe_weights.data(),
                                                     w4moe_shared_y.data(), w4moe_shared_gate_logit.data(),
                                                     blkr, 1, top_k, hidden_dim, s),
                    "grouped w4a16 combine M1");
    PfMark("moe.combine");
  } else {
    // A verify window sorts in one workgroup; a prefill chunk takes the multi-block plan, which splits an expert with
    // more than 16 pairs into consecutive groups (each re-reads that expert's weights).
    const bool small = r <= qwen4moe::kMoeRowsMax && pairs <= qwen4moe::kMoePlanDecodePairs;
    if (small) {
      qwen4moe::Check(kCtx, qwen4moe::GroupedMoePlanRows(w4moe_ids.data(), w4moe_plan.data(), r, top_k, s),
                      "grouped w4a16 plan rows");
    } else {
      qwen4moe::Check(kCtx,
                      qwen4moe::GroupedMoePlanLarge(w4moe_ids.data(), w4moe_plan.data(), w4moe_counts.data(), r, top_k,
                                                    num_experts, s),
                      "grouped w4a16 plan large");
    }
    const int max_groups = small ? std::min(num_experts, pairs) : std::min(pairs, pairs / 16 + num_experts);
    PfMark("moe.plan");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedW4a16GemmRows(w4.gate_up_group, w4moe_x_f16.data(), w4moe_plan.data(),
                                                   w4.gate_up_wq, w4.gate_up_wsz, w4moe_gu.data(), hidden_dim,
                                                   2 * inter, max_groups, /*index_by_token=*/true, s),
                    "grouped w4a16 gate_up rows");
    PfMark("moe.gate_up");
    qwen4moe::Check(kCtx, qwen4moe::GroupedW4a16SiluMulToF16(w4moe_gu.data(), w4moe_h_f16.data(), pairs, inter, s),
                    "grouped w4a16 silu_mul");
    PfMark("moe.silu");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedW4a16GemmRows(w4.down_group, w4moe_h_f16.data(), w4moe_plan.data(), w4.down_wq,
                                                   w4.down_wsz, w4moe_yp.data(), inter, hidden_dim, max_groups,
                                                   /*index_by_token=*/false, s),
                    "grouped w4a16 down rows");
    PfMark("moe.down");
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedW4a16CombineRows(w4moe_yp.data(), w4moe_plan.data() + qwen4moe::kMoePlanPosOfSrc,
                                                     w4moe_weights.data(), w4moe_shared_y.data(), sgl, blkr, r, top_k,
                                                     hidden_dim, s, gate_ld),
                    "grouped w4a16 combine rows");
    PfMark("moe.combine");
  }
}

// docs/qwen4moe-fp8.md: the routed experts of an MXFP8 layer, after RunMoeGroupedW4a16's router / shared expert. Up to
// kMxDecodePairs pairs (decode, verify windows) run the device-indexed GEMV per pair (no sort, graph-capturable); a
// prefill chunk sorts the pairs by expert and runs the grouped prefill GEMM, which reads each expert's weights once per
// row tile. Both write the expert outputs in bf16, combined by the w4a16 path's GroupedW4a16CombineRows.
void Qwen4MoeStage::Impl::RunMoeExpertsMxfp8(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl,
                                             int64_t gate_ld, uint16_t* blkr) {
  if (ProfSkip("experts")) return;
  const hipStream_t s = stream.get();
  const auto P = [](const void* p) { return reinterpret_cast<int64_t>(p); };
  const int64_t st = reinterpret_cast<int64_t>(s);
  const Qwen4MoeMoeMxfp8Pointers& mx = L.moe_refs->mxfp8_ptrs;
  const int top_k = static_cast<int>(cfg.num_experts_per_tok);
  const int H = static_cast<int>(cfg.hidden_size);
  const int I = static_cast<int>(cfg.moe_intermediate_size);
  const int E = static_cast<int>(cfg.num_experts);
  const int pairs = r * top_k;
  constexpr int kMxDecodePairs = 128;
  uint16_t* const gu = w4moe_gu.data();
  uint16_t* const act = w4moe_h_f16.data();  // bf16 here (the w4a16 path keeps f16 in it)
  uint16_t* const yp = w4moe_yp.data();
  const int32_t* pos = nullptr;
  if (pairs <= kMxDecodePairs) {
    LinearTuning tg = PickTuning(Layout::kMxfp8, 2 * I, H, 1), td = PickTuning(Layout::kMxfp8, H, I, 1);
    // down: one 32-K group per split sums like SK 1 (see the prefill branch below), which skips the LDS reduction
    if (static_cast<int64_t>(td.SK) * 32 == I) {
      td.SK = 1;
      td.WV = 2;
    }
    r4dx_gemm_mxfp8_moe_decode(P(xr), P(mx.gate_up_wq), P(mx.gate_up_ws), P(w4moe_ids.data()), P(gu), pairs, top_k,
                               E, H, 2 * I, tg.WV, tg.SK, tg.NPW, tg.NT, st);
    PfMark("moe.gate_up");
    qwen4moe::Check(kCtx, q4x_moe_silu_mul_bf16(gu, gu + I, act, pairs, I, 2 * I, 2 * I, s), "mxfp8 moe silu_mul");
    PfMark("moe.silu");
    r4dx_gemm_mxfp8_moe_decode(P(act), P(mx.down_wq), P(mx.down_ws), P(w4moe_ids.data()), P(yp), pairs, 1, E, I, H,
                               td.WV, td.SK, td.NPW, td.NT, st);    PfMark("moe.down");
  } else {
    r4dx_inkling2_moe_sort(P(w4moe_ids.data()), r, top_k, E, P(mx_counts.data()), P(mx_offsets.data()),
                           P(mx_sorted.data()), P(mx_pos.data()), st);
    r4dx_inkling2_moe_gather_bf16(P(xr), P(mx_sorted.data()), P(mx_xs.data()), pairs, top_k, H, H,
                                  P(mx_offsets.data() + E), st);
    PfMark("moe.plan");
    const int64_t m_tune = std::min<int64_t>(r, 64);
    LinearTuning tg = PickTuning(Layout::kMxfp8, 2 * I, H, m_tune), td = PickTuning(Layout::kMxfp8, H, I, m_tune);
    // tool_mxfp8_moe_prefill_bench at the TP2 rank shapes (gate_up [512, 2048], down [2048, 256], 256 experts):
    // MB 3 at a full chunk (2 for short segments) and non-temporal weight loads, which do not change a row's bits
    // (mxfp8_gemm.h). Down: when every split is one 32-K group (K == SK * 32), the split sum
    // ((0 + g0*s0) + g1*s1) + ... is SK = 1's fma chain over the groups in the same order (each g*s is exact: the scale
    // is a power of two), so SK = 1 gives the same bits and skips the LDS reduction (3.8x on down).
    const int avg = pairs / std::max(1, E);
    const int mb = avg >= 24 ? 3 : 2;
    tg.NT = 1;
    td.NT = 1;
    if (static_cast<int64_t>(td.SK) * 32 == I) {
      td.SK = 1;
      td.WV = 2;
    }
    r4dx_gemm_mxfp8_moe_prefill_mb(P(mx_xs.data()), P(mx.gate_up_wq), P(mx.gate_up_ws), P(mx_offsets.data()), P(gu),
                                   pairs, E, H, 2 * I, tg.WV, tg.SK, mb, tg.NPW, tg.NT, st);
    PfMark("moe.gate_up");
    qwen4moe::Check(kCtx, q4x_moe_silu_mul_bf16(gu, gu + I, act, pairs, I, 2 * I, 2 * I, s), "mxfp8 moe silu_mul");
    PfMark("moe.silu");
    r4dx_gemm_mxfp8_moe_prefill_mb(P(act), P(mx.down_wq), P(mx.down_ws), P(mx_offsets.data()), P(yp), pairs, E, I, H,
                                   td.WV, td.SK, mb, td.NPW, td.NT, st);
    PfMark("moe.down");
    pos = mx_pos.data();
  }
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedW4a16CombineRows(yp, pos, w4moe_weights.data(), w4moe_shared_y.data(), sgl, blkr, r,
                                                   top_k, H, s, gate_ld),
                  "mxfp8 moe combine");
  PfMark("moe.combine");
}

// Plain W8A16 routed experts: per-pair device-indexed GEMV up to kW8DecodePairs pairs, else expert sort + grouped prefill GEMM.
void Qwen4MoeStage::Impl::RunMoeExpertsW8a16(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl,
                                             int64_t gate_ld, uint16_t* blkr) {
  if (ProfSkip("experts")) return;
  const hipStream_t s = stream.get();
  const auto P = [](const void* p) { return reinterpret_cast<int64_t>(p); };
  const int64_t st = reinterpret_cast<int64_t>(s);
  const Qwen4MoeMoeW8a16Pointers& w8 = L.moe_refs->w8a16_ptrs;
  const int top_k = static_cast<int>(cfg.num_experts_per_tok);
  const int H = static_cast<int>(cfg.hidden_size);
  const int I = static_cast<int>(cfg.moe_intermediate_size);
  const int E = static_cast<int>(cfg.num_experts);
  const int pairs = r * top_k;
  constexpr int kW8DecodePairs = 128;
  uint16_t* const gu = w4moe_gu.data();
  uint16_t* const act = w4moe_h_f16.data();
  uint16_t* const yp = w4moe_yp.data();
  const auto w8_tune = [](int N, int K, int m, int group) {
    LinearTuning t = PickTuning(Layout::kW8a16, N, K, m, /*variant=*/group);
    while (t.SK > 1 && (K % (t.SK * group) != 0 || t.WV * t.SK * 32 > 1024)) --t.SK;
    while (t.WV > 1 && (t.WV * t.NPW * t.SK > 64 || t.WV * t.SK * 32 > 1024)) --t.WV;
    return t;
  };
  const int32_t* pos = nullptr;
  if (pairs <= kW8DecodePairs) {
    const LinearTuning tg = w8_tune(2 * I, H, 1, w8.gate_up_group);
    const LinearTuning td = w8_tune(H, I, 1, w8.down_group);
    r4dx_gemm_w8a16_moe_decode(P(xr), P(w8.gate_up_wq), P(w8.gate_up_ws), P(w4moe_ids.data()), P(gu), pairs, top_k,
                               E, H, 2 * I, w8.gate_up_group, tg.WV, tg.SK, tg.NPW, tg.NT, st);
    PfMark("moe.gate_up");
    qwen4moe::Check(kCtx, q4x_moe_silu_mul_bf16(gu, gu + I, act, pairs, I, 2 * I, 2 * I, s), "w8a16 moe silu_mul");
    PfMark("moe.silu");
    r4dx_gemm_w8a16_moe_decode(P(act), P(w8.down_wq), P(w8.down_ws), P(w4moe_ids.data()), P(yp), pairs, 1, E, I, H,
                               w8.down_group, td.WV, td.SK, td.NPW, td.NT, st);
    PfMark("moe.down");
  } else {
    r4dx_inkling2_moe_sort(P(w4moe_ids.data()), r, top_k, E, P(mx_counts.data()), P(mx_offsets.data()),
                           P(mx_sorted.data()), P(mx_pos.data()), st);
    r4dx_inkling2_moe_gather_bf16(P(xr), P(mx_sorted.data()), P(mx_xs.data()), pairs, top_k, H, H,
                                  P(mx_offsets.data() + E), st);
    PfMark("moe.plan");
    const int m_tune = static_cast<int>(std::min<int64_t>(r, 64));
    if (w8.gate_up_group == 128 && (H % 128) == 0 && ((2 * I) % 128) == 0) {
      r4dx_iqr_w8_moe_prefill(P(mx_xs.data()), P(w8.gate_up_wq), P(w8.gate_up_ws), P(mx_offsets.data()), P(gu),
                              pairs, E, H, 2 * I, st);
    } else {
      const LinearTuning tg = w8_tune(2 * I, H, m_tune, w8.gate_up_group);
      r4dx_gemm_w8a16_moe_prefill(P(mx_xs.data()), P(w8.gate_up_wq), P(w8.gate_up_ws), P(mx_offsets.data()), P(gu),
                                  pairs, E, H, 2 * I, w8.gate_up_group, tg.WV, tg.SK, tg.NPW, tg.NT, st);
    }
    PfMark("moe.gate_up");
    qwen4moe::Check(kCtx, q4x_moe_silu_mul_bf16(gu, gu + I, act, pairs, I, 2 * I, 2 * I, s), "w8a16 moe silu_mul");
    PfMark("moe.silu");
    if (w8.down_group == 128 && (I % 128) == 0 && (H % 128) == 0) {
      r4dx_iqr_w8_moe_prefill(P(act), P(w8.down_wq), P(w8.down_ws), P(mx_offsets.data()), P(yp), pairs, E, I, H, st);
    } else {
      const LinearTuning td = w8_tune(H, I, m_tune, w8.down_group);
      r4dx_gemm_w8a16_moe_prefill(P(act), P(w8.down_wq), P(w8.down_ws), P(mx_offsets.data()), P(yp), pairs, E, I, H,
                                  w8.down_group, td.WV, td.SK, td.NPW, td.NT, st);
    }
    PfMark("moe.down");
    pos = mx_pos.data();
  }
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedW4a16CombineRows(yp, pos, w4moe_weights.data(), w4moe_shared_y.data(), sgl, blkr, r,
                                                   top_k, H, s, gate_ld),
                  "w8a16 moe combine");
  PfMark("moe.combine");
}

// docs/qwen4moe-iqr.md: the routed experts of an IQR layer, after RunMoeGroupedW4a16's router / shared expert; the
// MXFP8 path's shape (per-pair GEMV up to kIqrDecodePairs pairs, sort + grouped GEMM above). Each GEMM is two launches
// over disjoint pairs: the main form (iqrmad on the f32 / bf16 rotated activation, or w8a16 on the bf16 rotated one)
// skips the bf16 outliers (pointer 0), and the bf16 pass on the unrotated activation skips everything else.
void Qwen4MoeStage::Impl::RunMoeExpertsIqr(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl, int64_t gate_ld,
                                           uint16_t* blkr) {
  if (ProfSkip("experts")) return;
  const hipStream_t s = stream.get();
  const auto P = [](const void* p) { return reinterpret_cast<int64_t>(p); };
  const int64_t st = reinterpret_cast<int64_t>(s);
  const Qwen4MoeMoeIqrPointers& q = L.moe_refs->iqr_ptrs;
  const bool mad = q.kind == 1;
  const int top_k = static_cast<int>(cfg.num_experts_per_tok);
  const int H = static_cast<int>(cfg.hidden_size);
  const int I = static_cast<int>(cfg.moe_intermediate_size);
  const int E = static_cast<int>(cfg.num_experts);
  const int pairs = r * top_k;
  constexpr int kIqrDecodePairs = 128;
  uint16_t* const gu = w4moe_gu.data();
  uint16_t* const act = w4moe_h_f16.data();  // bf16 here (the w4a16 path keeps f16 in it)
  uint16_t* const yp = w4moe_yp.data();
  const auto w8_tune = [](int N, int K, int m) {
    LinearTuning t = PickTuning(Layout::kW8a16, N, K, m, /*variant = group*/ 128);
    while (t.SK > 1 && (K % (t.SK * 128) != 0 || t.WV * t.SK * 32 > 1024)) --t.SK;
    while (t.WV > 1 && t.WV * t.NPW * t.SK > 64) --t.WV;
    return t;
  };
  const auto bf_tune = [](int N, int K, int m) {
    LinearTuning t = PickTuning(Layout::kBf16, N, K, m);
    while (t.SK > 1 && (K % (t.SK * 16) != 0 || t.WV * t.SK > 32)) --t.SK;
    return t;
  };
  const int32_t* pos = nullptr;
  if (pairs <= kIqrDecodePairs) {
    const int32_t* ids = w4moe_ids.data();
    // gate_up: rows r of xr, a_row_group top_k
    if (mad) {
      if (!iqr_xrot_f32_valid || xr != x.data()) r4dx_iqr_rot128_f32(P(xr), P(iqr_rot_f32.data()), r, H, st);
      iqr_xrot_f32_valid = false;  // the down pass below overwrites iqr_rot_f32
      r4dx_iqrmad_moe_decode(P(iqr_rot_f32.data()), P(q.gate_up_a), P(q.gate_up_b), P(q.gate_up_c), P(ids), P(gu), pairs,
                             top_k, E, H, 2 * I, st);
    } else {
      r4dx_iqr_rot128_bf16(P(xr), P(iqr_rot.data()), r, H, st);
      const LinearTuning t = w8_tune(2 * I, H, 1);
      r4dx_gemm_w8a16_moe_decode(P(iqr_rot.data()), P(q.gate_up_a), P(q.gate_up_b), P(ids), P(gu), pairs, top_k, E, H,
                                 2 * I, 128, t.WV, t.SK, t.NPW, t.NT, st);
    }
    if (q.gate_up_has_bf16) {
      const LinearTuning t = bf_tune(2 * I, H, 1);
      r4dx_lfm2_gemm_bf16_moe_decode(P(xr), P(q.gate_up_bf16), P(ids), P(gu), pairs, top_k, E, H, 2 * I, t.WV, t.SK, st);
    }
    PfMark("moe.gate_up");
    // R4DX_Q4_DEC_SILUROT (default on; =0 = two launches): silu_mul + the down pass's rot128 in one kernel (bit-identical)
    static const bool silurot = [] {
      const char* e = std::getenv("R4DX_Q4_DEC_SILUROT");
      return e == nullptr || e[0] != '0';
    }();
    const bool fused = mad && silurot;
    if (fused) {
      r4dx_iqr_silu_mul_rot128_f32(P(gu), q.down_has_bf16 ? P(act) : 0, P(iqr_rot_f32.data()), pairs, I, st);
    } else {
      qwen4moe::Check(kCtx, q4x_moe_silu_mul_bf16(gu, gu + I, act, pairs, I, 2 * I, 2 * I, s), "iqr moe silu_mul");
    }
    PfMark("moe.silu");
    if (mad) {
      if (!fused) r4dx_iqr_rot128_f32(P(act), P(iqr_rot_f32.data()), pairs, I, st);
      r4dx_iqrmad_moe_decode(P(iqr_rot_f32.data()), P(q.down_a), P(q.down_b), P(q.down_c), P(ids), P(yp), pairs, 1, E, I, H,
                             st);
    } else {
      r4dx_iqr_rot128_bf16(P(act), P(iqr_rot.data()), pairs, I, st);
      const LinearTuning t = w8_tune(H, I, 1);
      r4dx_gemm_w8a16_moe_decode(P(iqr_rot.data()), P(q.down_a), P(q.down_b), P(ids), P(yp), pairs, 1, E, I, H, 128, t.WV,
                                 t.SK, t.NPW, t.NT, st);
    }
    if (q.down_has_bf16) {
      const LinearTuning t = bf_tune(H, I, 1);
      r4dx_lfm2_gemm_bf16_moe_decode(P(act), P(q.down_bf16), P(ids), P(yp), pairs, 1, E, I, H, t.WV, t.SK, st);
    }
    PfMark("moe.down");
  } else {
    if (!moe_reuse_route) {  // a dual complement pass: sort + rotated/unrotated gathers from own pass are still intact
      r4dx_inkling2_moe_sort(P(w4moe_ids.data()), r, top_k, E, P(mx_counts.data()), P(mx_offsets.data()),
                             P(mx_sorted.data()), P(mx_pos.data()), st);
      // rotate the r rows once, then gather them (8x fewer rotations than the top_k-gathered pairs); the bf16 outlier
      // experts read the UNROTATED gather. If `xr` is `x.data()` and already rotated into `iqr_xrot` by the caller's
      // PreRotatedActivationScope, skip the redundant rot128.
      if (!iqr_xrot_valid || xr != x.data()) {
        r4dx_iqr_rot128_bf16(P(xr), P(iqr_xrot.data()), r, H, st);
      }
      r4dx_inkling2_moe_gather_bf16(P(iqr_xrot.data()), P(mx_sorted.data()), P(iqr_rot.data()), pairs, top_k, H, H,
                                    P(mx_offsets.data() + E), st);
      if (q.gate_up_has_bf16) {
        r4dx_inkling2_moe_gather_bf16(P(xr), P(mx_sorted.data()), P(mx_xs.data()), pairs, top_k, H, H,
                                      P(mx_offsets.data() + E), st);
      }
    }
    PfMark("moe.plan");
    const int64_t off = P(mx_offsets.data());
    if (ProfSkip("iqr_main")) {
    } else if (mad) {
      r4dx_iqrmad_moe_prefill(P(iqr_rot.data()), P(q.gate_up_a), P(q.gate_up_b), P(q.gate_up_c), off, P(gu), pairs, E, H,
                              2 * I, st);
    } else {
      r4dx_iqr_w8_moe_prefill(P(iqr_rot.data()), P(q.gate_up_a), P(q.gate_up_b), off, P(gu), pairs, E, H, 2 * I, st);
    }
    if (q.gate_up_has_bf16 && !ProfSkip("iqr_bf16")) {
      r4dx_iqr_bf16_moe_prefill(P(mx_xs.data()), P(q.gate_up_bf16), off, P(gu), pairs, E, H, 2 * I, st);
    }
    PfMark("moe.gate_up");
    if (!ProfSkip("iqr_rot")) {
      r4dx_iqr_silu_mul_rot128_bf16(P(gu), q.down_has_bf16 ? P(act) : 0, P(iqr_act_rot.data()), pairs, I, st);
    } else {
      qwen4moe::Check(kCtx, q4x_moe_silu_mul_bf16(gu, gu + I, act, pairs, I, 2 * I, 2 * I, s), "iqr moe silu_mul");
    }
    PfMark("moe.silu");
    if (ProfSkip("iqr_main")) {
    } else if (mad) {
      r4dx_iqrmad_moe_prefill(P(iqr_act_rot.data()), P(q.down_a), P(q.down_b), P(q.down_c), off, P(yp), pairs, E, I, H, st);
    } else {
      r4dx_iqr_w8_moe_prefill(P(iqr_act_rot.data()), P(q.down_a), P(q.down_b), off, P(yp), pairs, E, I, H, st);
    }
    if (q.down_has_bf16 && !ProfSkip("iqr_bf16")) {
      r4dx_iqr_bf16_moe_prefill(P(act), P(q.down_bf16), off, P(yp), pairs, E, I, H, st);
    }
    PfMark("moe.down");
    pos = mx_pos.data();
  }
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedW4a16CombineRows(yp, pos, w4moe_weights.data(), w4moe_shared_y.data(), sgl, blkr, r,
                                                   top_k, H, s, gate_ld),
                  "iqr moe combine");
  PfMark("moe.combine");
}

// docs/qwen4moe-trellis425.md: the routed experts of a trellis layer (hidden 2048), after RunMoeGroupedW4a16's router / shared
// expert. Every row count takes the M-row path: plan (one workgroup up to kMoePlanDecodePairs pairs, else the multi-block plan),
// input transform per sorted pair, gate_up GEMM with each expert's pairs in the WMMA tile's rows, silu*up + down transform, down
// GEMM, router-order combine. Up to kTqSkgPairs pairs the GEMMs split K over 4 groups (more blocks for a decode step).
void Qwen4MoeStage::Impl::RunMoeExpertsTrellis(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl, int64_t gate_ld,
                                               uint16_t* blkr) {
  if (ProfSkip("experts")) return;
  const hipStream_t s = stream.get();
  const Qwen4MoeMoeTrellisPointers& tp = L.moe_refs->trellis_ptrs;
  const int top_k = static_cast<int>(cfg.num_experts_per_tok);
  const int H = static_cast<int>(cfg.hidden_size);
  const int I = static_cast<int>(cfg.moe_intermediate_size);
  const int E = static_cast<int>(cfg.num_experts);
  const int pairs = r * top_k;
  const bool small = r <= qwen4moe::kMoeRowsMax && pairs <= qwen4moe::kMoePlanDecodePairs;
  const int skg = pairs <= kTqSkgPairs ? 4 : 1;
  const int group_rows = (!small && skg == 1) ? 64 : 16;
  if (small) {
    qwen4moe::Check(kCtx, qwen4moe::GroupedMoePlanRows(w4moe_ids.data(), w4moe_plan.data(), r, top_k, s), "trellis plan rows");
  } else {
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedMoePlanLargeGrouped(w4moe_ids.data(), w4moe_plan.data(), w4moe_counts.data(), r, top_k,
                                                           E, group_rows, s),
                    "trellis plan large");
  }
  const int max_groups = small ? std::min(E, pairs) : std::min(pairs, pairs / group_rows + E);
  PfMark("moe.plan");
  const int32_t* plan = w4moe_plan.data();
  uint16_t* const gu = w4moe_gu.data();
  uint16_t* const yp = w4moe_yp.data();
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedTrellisInputGateUpQ4MoeRows(xr, plan, tp.gate_up_suh, tq_a0.data(), tq_a1.data(), pairs, s),
                  "trellis gate_up input transform");
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedTrellisGemmQ4MoeRows(I, tp.gate_up_bits, /*gate_up=*/true, tq_a0.data(), tq_a1.data(), plan,
                                                        tp.gate_up_w, tp.gate_up_svh, gu, tq_ws.data(), tq_tickets.data(),
                                                        max_groups, skg, s, group_rows),
                  "trellis gate_up GEMM");
  PfMark("moe.gate_up");
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedSiluMulTrellisInputDownQ4MoeRows(I, gu, plan, tp.down_suh, tq_a0d.data(), pairs, s),
                  "trellis silu_mul / down input transform");
  PfMark("moe.silu");
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedTrellisGemmQ4MoeRows(I, tp.down_bits, /*gate_up=*/false, tq_a0d.data(), nullptr, plan, tp.down_w,
                                                        tp.down_svh, yp, tq_ws.data(), tq_tickets.data(), max_groups, skg, s,
                                                        group_rows),
                  "trellis down GEMM");
  PfMark("moe.down");
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedW4a16CombineRows(yp, plan + qwen4moe::kMoePlanPosOfSrc, w4moe_weights.data(),
                                                   w4moe_shared_y.data(), sgl, blkr, r, top_k, H, s, gate_ld),
                  "trellis moe combine");
  PfMark("moe.combine");
}

// w4a4: the routed experts of a w4a4 layer, after RunMoeGroupedW4a16's router / shared
// expert. The input transform is the plain row gather (r4d_moe_w4a4_gather) into the bf16 pair rows,
// then ONE r4d_w4a4_quant_act launch per expert GEMM over those rows (the kernels read A4/SA, never
// bf16 -- no per-(tile, split) activation re-quantization); silu_mul's plain bf16 output feeds the
// down quantizer -- no input rotation. The plan always groups
// by 16 (the kernel's tile rows). tq_a0 / tq_a0d are the bf16 pair rows (the quantizers' inputs);
// tq_a4_gu / tq_sa_gu and tq_a4_down / tq_sa_down the once-quantized expert inputs; tq_ws /
// tq_tickets are the trellis path's buffers (a model is one layout, and the ws / ticket bounds are
// the same: max_groups * skg * N * 16 floats, max_groups * N / 128 tickets).
void Qwen4MoeStage::Impl::RunMoeExpertsW4a4(LayerRt& L, const uint16_t* xr, int r, const uint16_t* sgl,
                                            int64_t gate_ld, uint16_t* blkr) {
  if (ProfSkip("experts")) return;
  const hipStream_t s = stream.get();
  const Qwen4MoeMoeW4a4Pointers& tp = L.moe_refs->w4a4_ptrs;
  const int top_k = static_cast<int>(cfg.num_experts_per_tok);
  const int H = static_cast<int>(cfg.hidden_size);
  const int I = static_cast<int>(cfg.moe_intermediate_size);
  const int E = static_cast<int>(cfg.num_experts);
  const int pairs = r * top_k;
  const bool small = r <= qwen4moe::kMoeRowsMax && pairs <= qwen4moe::kMoePlanDecodePairs;
  const int group_rows = 16;
  if (small) {
    qwen4moe::Check(kCtx, qwen4moe::GroupedMoePlanRows(w4moe_ids.data(), w4moe_plan.data(), r, top_k, s),
                    "w4a4 plan rows");
  } else {
    qwen4moe::Check(kCtx,
                    qwen4moe::GroupedMoePlanLargeGrouped(w4moe_ids.data(), w4moe_plan.data(), w4moe_counts.data(), r,
                                                         top_k, E, group_rows, s),
                    "w4a4 plan large");
  }
  const int max_groups = small ? std::min(E, pairs) : std::min(pairs, pairs / group_rows + E);
  // Per-GEMM skg: gate_up keeps the trellis rule (4 up to kTqSkgPairs pairs, else 1); the down GEMM
  // drops to 1 once its grid is already wide ((N/128) tiles x groups >= 128 workgroups at full K),
  // skipping the ws / ticket finish for a K/128-per-split job. The kernel refuses
  // K % (128 * skg) != 0; under TP the down GEMM's K is the rank-local intermediate size (256 at
  // TP2), so each GEMM's skg must divide its own K.
  int skg_gu = pairs <= kTqSkgPairs ? 4 : 1;
  while (skg_gu > 1 && (H % (128 * skg_gu)) != 0) skg_gu >>= 1;
  int skg_down = (H / 128) * max_groups >= 128 ? 1 : (pairs <= kTqSkgPairs ? 4 : 1);
  while (skg_down > 1 && (I % (128 * skg_down)) != 0) skg_down >>= 1;
  PfMark("moe.plan");
  const int32_t* plan = w4moe_plan.data();
  uint16_t* const gu = w4moe_gu.data();
  uint16_t* const yp = w4moe_yp.data();
  qwen4moe::Check(kCtx, qwen4moe::r4d_moe_w4a4_gather(xr, plan, tq_a0.data(), pairs, H, s), "w4a4 gather");
  core::r4d::W4a4QuantAct(tq_a0.data(), tq_a4_gu.data(), tq_sa_gu.data(), pairs, H, pairs, s);
  PfMark("moe.quant_gu");
  qwen4moe::Check(kCtx,
                  qwen4moe::r4d_moe_w4a4_decode(tp.gate_up_wq, tp.gate_up_wsz, tp.gate_up_svh,
                                                tq_a4_gu.data(), tq_sa_gu.data(), plan, gu, tq_ws.data(),
                                                tq_tickets.data(), pairs, H, 2 * I, skg_gu, s),
                  "w4a4 gate_up GEMM");
  PfMark("moe.gate_up");
  qwen4moe::Check(kCtx, q4x_moe_silu_mul_bf16(gu, gu + I, tq_a0d.data(), pairs, I, 2 * I, 2 * I, s),
                  "w4a4 silu_mul");
  PfMark("moe.silu");
  core::r4d::W4a4QuantAct(tq_a0d.data(), tq_a4_down.data(), tq_sa_down.data(), pairs, I, pairs, s);
  PfMark("moe.quant_down");
  qwen4moe::Check(kCtx,
                  qwen4moe::r4d_moe_w4a4_decode(tp.down_wq, tp.down_wsz, tp.down_svh, tq_a4_down.data(),
                                                tq_sa_down.data(), plan, yp, tq_ws.data(), tq_tickets.data(),
                                                pairs, I, H, skg_down, s),
                  "w4a4 down GEMM");
  PfMark("moe.down");
  qwen4moe::Check(kCtx,
                  qwen4moe::GroupedW4a16CombineRows(yp, plan + qwen4moe::kMoePlanPosOfSrc, w4moe_weights.data(),
                                                   w4moe_shared_y.data(), sgl, blkr, r, top_k, H, s, gate_ld),
                  "w4a4 moe combine");
  PfMark("moe.combine");
}

void Qwen4MoeStage::Impl::RunMlpSmall(LayerRt& L, int64_t T, bool pre_normed, const uint16_t* next_norm_w,
                                      float next_norm_eps) {
  const hipStream_t s = stream.get();
  if (pre_normed) {
    L.hc_mlp->PrepFromNormed(s, arena, hc_norm_buf.data(), T, x.data(), inj.data());
  } else {
    L.hc_mlp->Prep(s, arena, h.data(), T, x.data(), inj.data());
  }
  PfMark("hc");
  arena.Reset();
  {
    std::optional<PreRotatedActivationScope> rot_scope;
    DecodeRotShare(rot_scope, T, /*dual=*/true);
    if (T == 1 && L.grouped && !capture) {
      RunMoeGroupedDecode(L);
    } else {
      RunMoeGroupedW4a16(L, T);
    }
    iqr_xrot_f32_valid = false;
  }
  AllReduceBlock(T);
  PfMark("allreduce");
  ApplyEdit(L, /*mixer=*/false, T);
  arena.Reset();
  if (next_norm_w != nullptr) {
    qwen4moe::Check(kCtx,
                    q4x_hc_inject_and_norm_bf16(h.data(), blk.data(), inj.data(), next_norm_w, h.data(),
                                                hc_norm_buf.data(), T, static_cast<int>(hc), static_cast<int>(hidden),
                                                next_norm_eps, s),
                    "hc inject and norm (mlp)");
    PfMark("hc.norm");
  } else {
    L.hc_mlp->Inject(s, h.data(), blk.data(), inj.data(), T, h.data());
    PfMark("hc");
  }
}

void Qwen4MoeStage::Impl::RunMlpDecode(LayerRt& L) {
  RunMlpSmall(L, 1, /*pre_normed=*/false, nullptr, 0.0f);
}

void Qwen4MoeStage::Impl::RunMoe(LayerRt& L, const Qwen4MoeChunk& c) {
  const hipStream_t s = stream.get();
  const Qwen4MoeMoeRefs& e = *L.moe_refs;
  if (c.rows == 1 && L.grouped && !capture) {
    RunMoeGroupedDecode(L);
    return;
  }
  if (L.grouped_w4a16 && !capture && c.rows >= 1 && c.rows <= std::max(w4moe_max_rows, w4moe_prefill_rows)) {
    RunMoeGroupedW4a16(L, c.rows);
    return;
  }
  if (L.grouped_w4a16 && !capture && w4moe_prefill_rows > 0) {
    // a chunk over the plan's pair cap: pieces of w4moe_prefill_rows rows (the scratch is reused in stream order)
    for (int64_t r0 = 0; r0 < c.rows; r0 += w4moe_prefill_rows) {
      if (r0 > 0) arena.Reset();
      RunMoeGroupedW4a16(L, std::min<int64_t>(w4moe_prefill_rows, c.rows - r0), r0);
    }
    return;
  }
  // One expert GEMM's ApplyLinear scratch comes from its own small arena, reset before each call: the experts' calls
  // (up to 2 per expert, hundreds per prefill chunk) would otherwise pile their scratch up in the block arena. Stream
  // order makes the reuse safe (every GEMM of the layer runs on `stream`, one after another).
  const qwen4moe::ExpertLinearFn fn = [&](int expert, qwen4moe::ExpertLinear which, const uint16_t* xin, int64_t rows,
                                          uint16_t* y, core::Arena& /*block_arena*/) {
    expert_arena.Reset();
    const QuantLinear* w = which == qwen4moe::ExpertLinear::kGateUp ? e.expert_gate_up[static_cast<size_t>(expert)]
                                                                     : e.expert_down[static_cast<size_t>(expert)];
    qwen4moe::ApplyBf16Linear(s, expert_arena, *w, xin, y, rows);
  };
  moe->Forward(s, arena, L.moe_w, x.data(), blk.data(), c.rows, fn, pf_active ? &pf_mark_fn : nullptr);
  if (capture) {
    Cap(L.index, "topk_ids", moe->last_ids(), Qwen4MoeCapture::Dtype::kI32, c.rows, cfg.num_experts_per_tok,
        c.first_pos, /*on_host=*/true);
  }
}

void Qwen4MoeStage::Impl::ReduceSplit(LayerRt& L, const Qwen4MoeChunk& c, int64_t rows, bool mixer) {
  if (!dual_active) {
    AllReduceBlock(rows);
    return;
  }
  const hipStream_t s = stream.get();
  LayerRt& C = Comp(L.index);
  if (mixer && C.qsa && qsa_dual_done) {
    qsa_dual_done = false;  // both shards' outputs are there (blk, blk_peer)
  } else {
    R4DX_HIP_CHECK(hipMemcpyAsync(blk_peer.data(), blk.data(), static_cast<size_t>(rows * hidden) * 2, hipMemcpyDeviceToDevice, s));
    arena.Reset();
    if (mixer) {
      if (C.qsa) RunQsa(C, c);
      else RunGdn(C, c);
    } else {
      // the own pass routed the whole chunk in one call (no row pieces), so its routing is still in the scratch
      moe_reuse_route = !reuse_off && !moe_cat_rows && L.grouped_w4a16 && C.grouped_w4a16 &&
                        c.rows <= std::max(w4moe_max_rows, w4moe_prefill_rows);
      struct Off {
        bool& f;
        ~Off() { f = false; }
      } off{moe_reuse_route};
      RunMoe(C, c);
    }
  }
  r4dx_tp_add_bf16(reinterpret_cast<int64_t>(blk.data()), reinterpret_cast<int64_t>(blk_peer.data()), rows * hidden,
                   reinterpret_cast<int64_t>(s));
  PfMark(mixer ? "dual.mixer" : "dual.moe");
}

// ---- --tp 2 prefill: all-reduce overlapped with compute (docs/qwen4moe-radiance.md) --------------------------------------
// Every block (mixer, MoE) of a layer runs on the chunk's two row halves in turn; a half's block output is all-reduced on
// ar_stream while the stage stream computes the other half, and that half's inject waits for its own all-reduce only.
// Bit-identical to the one-pass loop: each half is exactly what a chunk of that many rows computes (no op mixes rows
// except the in-order GDN scan and the causal QSA cache, which see the halves in order on the stage stream), and the
// prefill logits do not depend on the chunk size (512 / 1024 / 2048 hash the same). R4DX_Q4_AR_OVERLAP=0 turns it off.
bool Qwen4MoeStage::Impl::OverlapEligible(const Qwen4MoeChunk& c, bool norm_fused) const {
  static const bool off = [] {
    const char* e = std::getenv("R4DX_Q4_AR_OVERLAP");
    return e != nullptr && e[0] == '0';
  }();
  if (off || comm == nullptr || !c.is_prefill || capture || c.only_layer >= 0 || c.verify || norm_fused || c.dual) return false;
  if (c.rows < 1024 || w4moe_prefill_rows <= 0) return false;
  for (const auto& lp : layers) {
    if (lp->grouped || !lp->grouped_w4a16) return false;
  }
  return true;
}

void Qwen4MoeStage::Impl::RunGdnRows(LayerRt& L, const Qwen4MoeChunk& c, int64_t row0, int64_t n) {
  if (ProfSkip("gdn")) return;
  Qwen4MoeGdnCall call;
  call.is_prefill = true;
  call.has_init = c.first_pos + row0 > 0;
  call.prefill_recurrent = c.gdn_prefill_recurrent;
  if (pf_active) call.mark = &pf_mark_fn;
  L.gdn->Forward(stream.get(), arena, *L.gdn_states, control, x.data() + row0 * hidden, blk.data() + row0 * hidden, n,
                 call);
}

void Qwen4MoeStage::Impl::RunMoeRows(LayerRt& L, int64_t row0, int64_t n) {
  const int64_t piece = n <= std::max(w4moe_max_rows, w4moe_prefill_rows) ? n : w4moe_prefill_rows;
  for (int64_t r = 0; r < n; r += piece) {
    if (r > 0) arena.Reset();
    RunMoeGroupedW4a16(L, std::min<int64_t>(piece, n - r), row0 + r);
  }
}

void Qwen4MoeStage::Impl::RunLayersOverlap(const Qwen4MoeChunk& c, bool bounded, int64_t unit_layers) {
  const hipStream_t s = stream.get();
  if (!ar_stream) {
    ar_stream = std::make_unique<core::Stream>();
    for (int i = 0; i < 2; ++i) {
      R4DX_HIP_CHECK(hipEventCreateWithFlags(&ov_done[i], hipEventDisableTiming));
      R4DX_HIP_CHECK(hipEventCreateWithFlags(&ov_ar[i], hipEventDisableTiming));
    }
  }
  const hipStream_t as = ar_stream->get();
  const int64_t T = c.rows;
  const int64_t n0 = ((T / 2 + 63) / 64) * 64;
  const int64_t r0s[2] = {0, n0}, ns[2] = {n0, T - n0};
  const qwen4moe::HyperConn* pending[2] = {nullptr, nullptr};  // the block whose inject waits on that half's all-reduce
  const LayerRt* pending_layer[2] = {nullptr, nullptr};          // its layer and section, for the runtime edit
  bool pending_mixer[2] = {false, false};
  auto finish = [&](int hh) {
    if (pending[hh] == nullptr) return;
    R4DX_HIP_CHECK(hipStreamWaitEvent(s, ov_ar[hh], 0));
    const int64_t r0 = r0s[hh];
    ApplyEdit(*pending_layer[hh], pending_mixer[hh], ns[hh], r0);
    pending[hh]->Inject(s, h.data() + r0 * wide, blk.data() + r0 * hidden, inj.data() + r0 * hc, ns[hh],
                        h.data() + r0 * wide);
    PfMark("hc");
    pending[hh] = nullptr;
  };
  auto all_reduce = [&](int hh, const qwen4moe::HyperConn* block, const LayerRt& L, bool mixer) {
    pending_layer[hh] = &L;
    pending_mixer[hh] = mixer;
    R4DX_HIP_CHECK(hipEventRecord(ov_done[hh], s));
    R4DX_HIP_CHECK(hipStreamWaitEvent(as, ov_done[hh], 0));
    if (!ProfSkip("ar")) comm->AllReduceSumBf16Rows(blk.data() + r0s[hh] * hidden, ns[hh], hidden, as);
    R4DX_HIP_CHECK(hipEventRecord(ov_ar[hh], as));
    pending[hh] = block;
  };
  for (size_t li = 0; li < layers.size(); ++li) {
    LayerRt& L = *layers[li];
    if (bounded && L.index > first && (L.index - first) % unit_layers == 0) {
      submit.EndUnit(s);
      PfMark("submit");
    }
    const int tap = (tap_dest != nullptr || tap_dest_dev != nullptr) ? TapIndex(L.index) : -1;
    if (tap >= 0 || L.ple) {  // both read every row of the residual: finish both halves first
      finish(0);
      finish(1);
      arena.Reset();
    }
    if (tap >= 0) Tap(L, tap, c);
    if (L.ple) {
      if (!c.ple_rows) Fail("layer " + std::to_string(L.index) + " is a PLE layer but the chunk carries no n-gram rows");
      const auto tw = Clock::now();
      const uint16_t* rows_host = c.ple_rows();
      last_ple_wait_ms += MsSince(tw);
      if (rows_host == nullptr) Fail("the n-gram rows callback returned null");
      R4DX_HIP_CHECK(hipMemcpyAsync(ple_emb.data(), rows_host, static_cast<size_t>(T * cfg.ple_embed_dim) * 2,
                                    hipMemcpyHostToDevice, s));
      L.ple->Forward(s, arena, h.data(), ple_emb.data(), T);
      arena.Reset();
      PfMark("ple");
    }
    // mixer
    for (int hh = 0; hh < 2; ++hh) {
      const int64_t r0 = r0s[hh], n = ns[hh];
      finish(hh);
      arena.Reset();
      L.hc_attn->Prep(s, arena, h.data() + r0 * wide, n, x.data() + r0 * hidden, inj.data() + r0 * hc);
      arena.Reset();
      PfMark("hc");
      if (L.qsa) {
        if (!ProfSkip("qsa")) {
          constexpr int64_t kPiece = qwen4moe::QsaLayerCore::kMaxChunk;
          for (int64_t p = 0; p < n; p += kPiece) {
            if (p > 0) arena.Reset();
            RunQsaOn(L, c.first_pos + r0 + p, std::min<int64_t>(kPiece, n - p), positions.data() + r0 + p,
                     rope_dev + 3 * (r0 + p), /*run_o_proj=*/true, r0 + p);
          }
        }
        PfMark("qsa");
      } else {
        RunGdnRows(L, c, r0, n);
        PfMark("gdn");
      }
      arena.Reset();
      all_reduce(hh, L.hc_attn.get(), L, /*mixer=*/true);
    }
    // MoE
    for (int hh = 0; hh < 2; ++hh) {
      const int64_t r0 = r0s[hh], n = ns[hh];
      finish(hh);
      arena.Reset();
      L.hc_mlp->Prep(s, arena, h.data() + r0 * wide, n, x.data() + r0 * hidden, inj.data() + r0 * hc);
      arena.Reset();
      PfMark("hc");
      RunMoeRows(L, r0, n);
      arena.Reset();
      all_reduce(hh, L.hc_mlp.get(), L, /*mixer=*/false);
    }
  }
  finish(0);
  finish(1);
  arena.Reset();
}

void Qwen4MoeStage::RunLayers(const Qwen4MoeChunk& c) {  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  const auto t0 = Clock::now();
  m.last_ple_wait_ms = 0;
  m.last_first_pos = c.first_pos;
  if (c.rows < 1 || c.rows > m.opt.max_rows) Fail("RunLayers: rows out of range");
  m.UseStreamFor(c.rows);
  if (c.first_pos < 0 || c.first_pos + c.rows > m.opt.max_ctx) {
    Fail("RunLayers: positions [" + std::to_string(c.first_pos) + ", " + std::to_string(c.first_pos + c.rows) +
         ") exceed max_ctx " + std::to_string(m.opt.max_ctx));
  }
  const hipStream_t s = m.stream.get();
  const int64_t T = c.rows;
  if (c.is_prefill && m.spec_window > 1) m.CollapseWindow();
  if (c.dual && (m.comp_layers.empty() || !c.is_prefill || c.verify || c.only_layer >= 0 || c.batch != nullptr || m.capture)) {
    Fail("RunLayers: a dual chunk is a prefill chunk of a stage with a complement (no capture, no layer isolation)");
  }
  struct DualScope {
    bool& flag;
    ~DualScope() { flag = false; }
  } dual_scope{m.dual_active};
  m.dual_active = c.dual;
  if (c.batch != nullptr) {
    if (m.batch_slots == 0 || c.is_prefill || c.verify || c.only_layer >= 0 || m.capture || c.batch->rows != T || c.first_pos != 0) {
      Fail("RunLayers: a batched step needs a stage with batch slots, a decode chunk of batch->rows rows at first_pos 0, no capture");
    }
  }
  // a batched step never takes the decode graphs: the QSA launch parameters depend on every row's position
  const bool is_decode = (T == 1 && !c.is_prefill && !c.verify && !m.capture && c.batch == nullptr);
  if (is_decode) ++m.decode_steps_seen;
  if (m.ev_begin != nullptr) {
    R4DX_HIP_CHECK(hipEventRecord(m.ev_begin, s));
    m.profile_recorded = false;
  }
  m.arena.Reset();
  const bool bounded = m.comm != nullptr && c.is_prefill && m.submit.Active() && !c.dual;
  int64_t unit_layers = bounded ? tp::UnitLayersForContext(m.submit_layers, c.first_pos + T) : 0;
  if (bounded && T > 64) unit_layers = std::max<int64_t>(1, unit_layers * 64 / T);
  if (bounded) m.submit.Reset();
  const bool is_pf = m.pf_on && c.is_prefill && !m.capture && c.only_layer < 0;
  const bool is_dp = m.dp_on && !c.is_prefill && !m.capture && c.only_layer < 0;
  m.pf_active = is_pf || is_dp;
  m.mark_sync = is_dp ? m.dp_sync : m.pf_sync;
  m.PfMark("start");
  qwen4moe::HcMarkHook() = m.pf_active ? std::function<void(const char*)>([&m](const char* p) { m.PfMark(p); }) : nullptr;
  if (c.batch != nullptr) {
    m.UploadBatchMeta(*c.batch);
  } else if (m.has_qsa) {
    m.rope_dev = m.positions.data() + T;
    if (c.rope_pos3 == nullptr && T <= 64) {
      qwen4moe::Check(kCtx, q4x_fill_pos_rope_i32(m.positions.data(), c.first_pos, T, s), "fill pos rope");
    } else {
      Impl::FillPosRope(m.positions_host.data(), c.first_pos, T, c.rope_pos3);
      R4DX_HIP_CHECK(hipMemcpyAsync(m.positions.data(), m.positions_host.data(), static_cast<size_t>(4 * T) * 4,
                                    hipMemcpyHostToDevice, s));
    }
  }

  const bool inline_tap_dev = (m.tap_dest_dev != nullptr && m.tap_mode == Qwen4MoeTapMode::kAttn &&
                               !c.is_prefill && c.batch == nullptr && c.tap_row_lo == 0 && c.only_layer < 0 &&
                               m.has_qsa && T <= m.tap_ring);
  const uint16_t* const active_tap_dev = inline_tap_dev ? m.tap_dest_dev : nullptr;
  const uint32_t fuse_mask = qwen4moe::FuseMask() | (inline_tap_dev ? (1u << 30) : 0u);
  bool synced_for_inval = false;
  auto destroy_exec = [&](hipGraphExec_t& e) {
    if (e != nullptr) {
      if (!synced_for_inval) {
        R4DX_HIP_CHECK(hipStreamSynchronize(s));
        synced_for_inval = true;
      }
      static_cast<void>(hipGraphExecDestroy(e));
      e = nullptr;
    }
  };
  for (auto& lp : m.layers) {
    LayerRt& L = *lp;
    if (L.graph_fuse_mask != fuse_mask || L.graph_tap_dest_dev != active_tap_dev) {
      destroy_exec(L.decode_graph_exec);
      destroy_exec(L.moe_graph_exec);
      for (int vt = 0; vt <= LayerRt::kMaxVerifyGraphT; ++vt) {
        for (int vp = 0; vp < 2; ++vp) {
          if (L.verify_decode_exec[vt][vp].fuse_mask != fuse_mask ||
              L.verify_decode_exec[vt][vp].tap_dest_dev != active_tap_dev) {
            destroy_exec(L.verify_decode_exec[vt][vp].exec);
          }
          if (L.verify_moe_exec[vt][vp].fuse_mask != fuse_mask) destroy_exec(L.verify_moe_exec[vt][vp].exec);
        }
      }
      L.graph_fuse_mask = fuse_mask;
      L.graph_tap_dest_dev = active_tap_dev;
    }
  }

  int gdn_parity = 0;
  for (const auto& lp : m.layers) {
    if (lp->gdn_states && lp->gdn_states->WriteOnce()) {
      gdn_parity = lp->gdn_states->Parity();
      break;
    }
  }
  const bool graph_on = qwen4moe::FuseEnvOn("R4DX_Q4_GRAPH");
  const bool graph_comm_ok = (m.comm == nullptr || m.comm->IsGraphCapturable());
  const bool norm_fused = m.UseHcInjNorm(T) && c.only_layer < 0;
  const bool try_decode_graph = graph_on && is_decode && !m.pf_active && !m.capture && graph_comm_ok &&
                                c.only_layer < 0 && !m.book.Pending() &&
                                (m.spec_window == 1 || m.num_accepted_valid);
  const bool try_verify_graph = graph_on && c.verify && !m.pf_active && !m.capture && graph_comm_ok &&
                                c.only_layer < 0 && T >= 2 && T <= LayerRt::kMaxVerifyGraphT && m.book.Pending() &&
                                m.num_accepted_valid;
  const bool can_capture_decode = try_decode_graph && m.decode_steps_seen > 1;
  const bool can_capture_verify = try_verify_graph && m.verify_seen_count[T][gdn_parity] >= 1;

  const bool overlap = m.OverlapEligible(c, norm_fused);
  if (overlap) m.RunLayersOverlap(c, bounded, unit_layers);
  // a dual chunk runs only the complement's range; its first layer preps from h (the norm the previous layer would have fused
  // into its inject ran on the other GPU)
  const size_t li_lo = c.dual ? static_cast<size_t>(m.comp_first - m.first) : 0;
  const size_t li_hi = c.dual ? static_cast<size_t>(m.comp_end - m.first) : m.layers.size();
  for (size_t li = li_lo; !overlap && li < li_hi; ++li) {
    LayerRt& L = *m.layers[li];
    if (c.only_layer >= 0 && L.index != c.only_layer) continue;
    if (bounded && L.index > m.first && (L.index - m.first) % unit_layers == 0) {
      m.submit.EndUnit(s);
      m.PfMark("submit");
    }
    m.CapBf16(L.index, "residual_in", m.h.data(), T, m.wide, c.first_pos);
    if ((!inline_tap_dev || L.ple) && (m.tap_dest != nullptr || m.tap_dest_dev != nullptr) && c.only_layer < 0 &&
        c.batch == nullptr) {
      if (const int tap = m.TapIndex(L.index); tap >= 0) m.Tap(L, tap, c);
    }

    if (L.ple) {
      if (!c.ple_rows) Fail("layer " + std::to_string(L.index) + " is a PLE layer but the chunk carries no n-gram rows");
      const auto tw = Clock::now();
      const uint16_t* rows_host = c.ple_rows();
      m.last_ple_wait_ms += MsSince(tw);
      if (rows_host == nullptr) Fail("the n-gram rows callback returned null");
      bool copied_ple = false;
      if (T <= 64) {
        void* dp = nullptr;
        if (hipHostGetDevicePointer(&dp, const_cast<uint16_t*>(rows_host), 0) == hipSuccess && dp != nullptr) {
          r4dx_copy_bf16(reinterpret_cast<int64_t>(dp), reinterpret_cast<int64_t>(m.ple_emb.data()),
                         T * m.cfg.ple_embed_dim, reinterpret_cast<int64_t>(s));
          copied_ple = true;
        } else {
          static_cast<void>(hipGetLastError());
        }
      }
      if (!copied_ple) {
        R4DX_HIP_CHECK(hipMemcpyAsync(m.ple_emb.data(), rows_host,
                                      static_cast<size_t>(T * m.cfg.ple_embed_dim) * 2, hipMemcpyHostToDevice, s));
      }
      if (c.batch != nullptr) {
        // the n-gram rows are row-independent; the dilated conv steps each row on its own slot's conv state
        std::vector<uint16_t*> states(static_cast<size_t>(T));
        for (int64_t r = 0; r < T; ++r) {
          states[static_cast<size_t>(r)] = L.ple_slots.data() + static_cast<size_t>(c.batch->slots[r]) * L.ple->StateElems();
        }
        L.ple->ForwardRows(s, m.arena, m.h.data(), m.ple_emb.data(), T, states);
      } else if (c.verify) {
        if (m.spec_window <= 1) Fail("verify chunk requires spec_window > 1");
        L.ple->SaveState(s, L.ple_spec_pre.data());
        L.ple->Forward(s, m.arena, m.h.data(), m.ple_emb.data(), T, L.ple_spec_gvn.data());
      } else {
        L.ple->Forward(s, m.arena, m.h.data(), m.ple_emb.data(), T);
      }
      m.arena.Reset();
      m.PfMark("ple");
      m.CapBf16(L.index, "residual_ple", m.h.data(), T, m.wide, c.first_pos);
    }

    // Steady-state decode & verify fast path for GDN layers (multi-layer super-graph when !L.ple, post-PLE graph when L.ple).
    const bool layer_grouped_m1 = L.grouped || L.grouped_w4a16;
    const bool graph_mode = (try_decode_graph || try_verify_graph) && layer_grouped_m1;
    const bool can_cap_here = try_verify_graph ? can_capture_verify : can_capture_decode;
    if (graph_mode && !L.qsa) {
      size_t run_end = li + 1;
      if (!L.ple) {
        while (run_end < m.layers.size()) {
          const LayerRt& nl = *m.layers[run_end];
          // a tapped layer starts its own run: the residual entering it is read before the graph launches
          if (nl.qsa || nl.ple || !(nl.grouped || nl.grouped_w4a16) || m.TapIndex(nl.index) >= 0) break;  // independent of tap_dest: the run (hence each cached graph) must not change when capturing toggles
          ++run_end;
        }
      }
      LayerRt::VerifyGraphSlot* vslot = try_verify_graph ? &L.verify_decode_exec[T][gdn_parity] : nullptr;
      hipGraphExec_t& gexec = try_verify_graph ? vslot->exec : L.decode_graph_exec;
      bool just_captured = false;
      auto record_gdn_run = [&] {
        for (size_t idx = li; idx < run_end; ++idx) {
          LayerRt& GL = *m.layers[idx];
          const bool gl_normed = (norm_fused && idx > 0 && !GL.ple);
          const uint16_t* next_norm_w =
              (norm_fused && idx + 1 < m.layers.size() && !m.layers[idx + 1]->ple)
                  ? m.layers[idx + 1]->hc_attn->NormWeight()
                  : nullptr;
          const float next_norm_eps = next_norm_w != nullptr ? m.layers[idx + 1]->hc_attn->Eps() : 0.0f;
          m.arena.Reset();
          if (gl_normed) {
            GL.hc_attn->PrepFromNormed(s, m.arena, m.hc_norm_buf.data(), T, m.x.data(), m.inj.data());
          } else {
            GL.hc_attn->Prep(s, m.arena, m.h.data(), T, m.x.data(), m.inj.data());
          }
          if (inline_tap_dev && !GL.ple) {
            if (const int tap = m.TapIndex(GL.index); tap >= 0) {
              uint16_t* base = m.tap_dest_dev + static_cast<int64_t>(m.tap_slots[static_cast<size_t>(tap)]) * m.tap_ring * m.hidden;
              qwen4moe::Check(kCtx,
                              q4x_tap_ring_write_bf16(m.x.data(), base, m.positions.data(), 0, T, m.tap_ring,
                                                      static_cast<int>(m.hidden), s),
                              "dflash inline tap write");
            }
          }
          m.arena.Reset();
          {
            std::optional<PreRotatedActivationScope> rot_scope;
            m.DecodeRotShare(rot_scope, T, /*dual=*/false);
            m.RunGdn(GL, c);
          }
          m.AllReduceBlock(T);
          m.ApplyEdit(GL, /*mixer=*/true, T);
          m.arena.Reset();
          if (norm_fused) {
            qwen4moe::Check(kCtx,
                            q4x_hc_inject_and_norm_bf16(m.h.data(), m.blk.data(), m.inj.data(),
                                                        GL.hc_mlp->NormWeight(), m.h.data(), m.hc_norm_buf.data(), T,
                                                        static_cast<int>(m.hc), static_cast<int>(m.hidden),
                                                        GL.hc_mlp->Eps(), s),
                            "hc inject and norm (gdn)");
            m.arena.Reset();
          } else {
            GL.hc_attn->Inject(s, m.h.data(), m.blk.data(), m.inj.data(), T, m.h.data());
          }
          m.RunMlpSmall(GL, T, norm_fused, next_norm_w, next_norm_eps);
        }
        m.arena.Reset();
      };
      if (gexec == nullptr && can_cap_here) {
        if (CaptureDecodeGraph(s, &gexec, record_gdn_run)) {
          just_captured = true;
          if (vslot != nullptr) {
            vslot->fuse_mask = fuse_mask;
            vslot->tap_dest_dev = active_tap_dev;
          }
        }
      }
      if (gexec != nullptr) {
        R4DX_HIP_CHECK(hipGraphLaunch(gexec, s));
        if (!just_captured) {
          if (try_verify_graph) {
            for (size_t idx = li; idx < run_end; ++idx) {
              LayerRt& GL = *m.layers[idx];
              if (GL.gdn_states && GL.gdn_states->WriteOnce()) GL.gdn_states->FlipParity();
            }
          }
          if (m.comm != nullptr) {
            m.comm->NoteGraphReplay(static_cast<size_t>(T * m.hidden) * 2, static_cast<int64_t>(2 * (run_end - li)));
          }
        }
        li = run_end - 1;
        continue;
      }
    }

    // ---- mixer block ----
    const bool pf_stats_fused = !norm_fused && c.is_prefill && L.hc_attn->CanPrefillStatsFused(T) &&
                                L.hc_mlp->CanPrefillStatsFused(T);
    const bool have_pf_inv = pf_stats_fused && li > li_lo && !L.ple;
    m.arena.Reset();
    if (norm_fused && li > li_lo && !L.ple) {
      L.hc_attn->PrepFromNormed(s, m.arena, m.hc_norm_buf.data(), T, m.x.data(), m.inj.data());
    } else if (have_pf_inv) {
      L.hc_attn->PrepWithInv(s, m.arena, m.h.data(), m.hc_pf_inv.data(), T, m.x.data(), m.inj.data());
    } else {
      L.hc_attn->Prep(s, m.arena, m.h.data(), T, m.x.data(), m.inj.data());
    }
    if (inline_tap_dev && !L.ple) {
      if (const int tap = m.TapIndex(L.index); tap >= 0) {
        uint16_t* base = m.tap_dest_dev + static_cast<int64_t>(m.tap_slots[static_cast<size_t>(tap)]) * m.tap_ring * m.hidden;
        qwen4moe::Check(kCtx,
                        q4x_tap_ring_write_bf16(m.x.data(), base, m.positions.data(), 0, T, m.tap_ring,
                                                static_cast<int>(m.hidden), s),
                        "dflash inline tap write");
      }
    }
    m.arena.Reset();
    m.PfMark("hc");
    m.CapBf16(L.index, "attn_mix", m.x.data(), T, m.hidden, c.first_pos);
    m.CapBf16(L.index, "attn_inject", m.inj.data(), T, m.hc, c.first_pos);
    {
      std::optional<PreRotatedActivationScope> rot_scope;
      if ((c.is_prefill || DecRotShare()) && !m.iqr_xrot.empty() &&
          static_cast<size_t>(T * m.hidden) <= m.iqr_xrot.size()) {
        r4dx_iqr_rot128_bf16(reinterpret_cast<int64_t>(m.x.data()), reinterpret_cast<int64_t>(m.iqr_xrot.data()), T,
                             m.hidden, reinterpret_cast<int64_t>(s));
        rot_scope.emplace(m.x.data(), m.iqr_xrot.data(), T, m.hidden);
      }
      if (L.qsa) {
        m.RunQsa(L, c);
        m.PfMark("qsa");
      } else {
        m.RunGdn(L, c);
        m.PfMark("gdn");
      }
      m.ReduceSplit(L, c, T, /*mixer=*/true);
      m.PfMark("allreduce");
    }
    m.arena.Reset();
    m.ApplyEdit(L, /*mixer=*/true, T);
    m.CapBf16(L.index, "attn_out", m.blk.data(), T, m.hidden, c.first_pos);
    if (norm_fused) {
      qwen4moe::Check(kCtx,
                      q4x_hc_inject_and_norm_bf16(m.h.data(), m.blk.data(), m.inj.data(), L.hc_mlp->NormWeight(),
                                                  m.h.data(), m.hc_norm_buf.data(), T, static_cast<int>(m.hc),
                                                  static_cast<int>(m.hidden), L.hc_mlp->Eps(), s),
                      "hc inject and norm (attn)");
      m.PfMark("hc.norm");
    } else if (pf_stats_fused) {
      L.hc_attn->InjectAndStats(s, m.h.data(), m.blk.data(), m.inj.data(), T, L.hc_mlp->Eps(), m.h.data(),
                                m.hc_pf_inv.data());
      m.PfMark("hc");
    } else {
      L.hc_attn->Inject(s, m.h.data(), m.blk.data(), m.inj.data(), T, m.h.data());
      m.PfMark("hc");
    }
    m.CapBf16(L.index, "residual_attn", m.h.data(), T, m.wide, c.first_pos);

    // ---- MoE block ----
    const uint16_t* next_norm_w =
        (norm_fused && li + 1 < m.layers.size() && !m.layers[li + 1]->ple) ? m.layers[li + 1]->hc_attn->NormWeight()
                                                                           : nullptr;
    const float next_norm_eps = next_norm_w != nullptr ? m.layers[li + 1]->hc_attn->Eps() : 0.0f;
    const bool next_pf_stats =
        pf_stats_fused && li + 1 < li_hi && !m.layers[li + 1]->ple && m.layers[li + 1]->hc_attn->CanPrefillStatsFused(T);
    if (graph_mode) {
      LayerRt::VerifyGraphSlot* mvslot = try_verify_graph ? &L.verify_moe_exec[T][gdn_parity] : nullptr;
      hipGraphExec_t& mexec = try_verify_graph ? mvslot->exec : L.moe_graph_exec;
      bool just_captured = false;
      auto record_moe = [&] {
        m.arena.Reset();
        m.RunMlpSmall(L, T, norm_fused, next_norm_w, next_norm_eps);
        m.arena.Reset();
      };
      if (mexec == nullptr && can_cap_here) {
        if (CaptureDecodeGraph(s, &mexec, record_moe)) {
          just_captured = true;
          if (mvslot != nullptr) mvslot->fuse_mask = fuse_mask;
        }
      }
      if (mexec != nullptr) {
        R4DX_HIP_CHECK(hipGraphLaunch(mexec, s));
        if (!just_captured && m.comm != nullptr) {
          m.comm->NoteGraphReplay(static_cast<size_t>(T * m.hidden) * 2, 1);
        }
      } else {
        m.RunMlpSmall(L, T, norm_fused, next_norm_w, next_norm_eps);
      }
    } else {
      if (norm_fused) {
        L.hc_mlp->PrepFromNormed(s, m.arena, m.hc_norm_buf.data(), T, m.x.data(), m.inj.data());
      } else if (pf_stats_fused) {
        L.hc_mlp->PrepWithInv(s, m.arena, m.h.data(), m.hc_pf_inv.data(), T, m.x.data(), m.inj.data());
      } else {
        L.hc_mlp->Prep(s, m.arena, m.h.data(), T, m.x.data(), m.inj.data());
      }
      m.arena.Reset();
      m.PfMark("hc");
      m.CapBf16(L.index, "mlp_mix", m.x.data(), T, m.hidden, c.first_pos);
      m.CapBf16(L.index, "mlp_inject", m.inj.data(), T, m.hc, c.first_pos);
      {
        std::optional<PreRotatedActivationScope> rot_scope;
        if ((c.is_prefill || DecRotShare()) && !m.iqr_xrot.empty() &&
            static_cast<size_t>(T * m.hidden) <= m.iqr_xrot.size()) {
          const bool dual = !c.is_prefill && T <= 128 && !m.iqr_rot_f32.empty();
          if (dual) {
            r4dx_iqr_rot128_dual(reinterpret_cast<int64_t>(m.x.data()), reinterpret_cast<int64_t>(m.iqr_xrot.data()),
                                 reinterpret_cast<int64_t>(m.iqr_rot_f32.data()), T, m.hidden,
                                 reinterpret_cast<int64_t>(s));
          } else {
            r4dx_iqr_rot128_bf16(reinterpret_cast<int64_t>(m.x.data()), reinterpret_cast<int64_t>(m.iqr_xrot.data()), T,
                                 m.hidden, reinterpret_cast<int64_t>(s));
          }
          rot_scope.emplace(m.x.data(), m.iqr_xrot.data(), T, m.hidden);
          m.iqr_xrot_valid = true;
          m.iqr_xrot_f32_valid = dual;
        }
        m.RunMoe(L, c);
        m.ReduceSplit(L, c, T, /*mixer=*/false);
        m.iqr_xrot_valid = false;
        m.iqr_xrot_f32_valid = false;
        m.PfMark("allreduce");
      }
      m.arena.Reset();
      m.ApplyEdit(L, /*mixer=*/false, T);
      m.CapBf16(L.index, "moe_out", m.blk.data(), T, m.hidden, c.first_pos);
      if (next_norm_w != nullptr) {
        qwen4moe::Check(kCtx,
                        q4x_hc_inject_and_norm_bf16(m.h.data(), m.blk.data(), m.inj.data(), next_norm_w, m.h.data(),
                                                    m.hc_norm_buf.data(), T, static_cast<int>(m.hc),
                                                    static_cast<int>(m.hidden), next_norm_eps, s),
                        "hc inject and norm (mlp)");
        m.PfMark("hc.norm");
      } else if (next_pf_stats) {
        L.hc_mlp->InjectAndStats(s, m.h.data(), m.blk.data(), m.inj.data(), T, m.layers[li + 1]->hc_attn->Eps(),
                                 m.h.data(), m.hc_pf_inv.data());
        m.PfMark("hc");
      } else {
        L.hc_mlp->Inject(s, m.h.data(), m.blk.data(), m.inj.data(), T, m.h.data());
        m.PfMark("hc");
      }
    }
    m.CapBf16(L.index, "residual_out", m.h.data(), T, m.wide, c.first_pos);
  }
  qwen4moe::HcMarkHook() = nullptr;
  if (try_verify_graph) ++m.verify_seen_count[T][gdn_parity];
  if (m.spec_window > 1 && !c.is_prefill && c.only_layer < 0) {
    if (c.verify) {
      m.book.OnVerifyLaunched(T);
    } else {
      m.WriteNumAccepted(1, /*plain_step=*/true);
      m.num_accepted_valid = true;
      m.last_committed = 1;
      m.book.OnPlainDecode();
    }
  }
  if (m.ev_end != nullptr) {
    R4DX_HIP_CHECK(hipEventRecord(m.ev_end, s));
    m.profile_recorded = true;
  }
  if ((!is_decode && !(c.verify && !m.capture)) || m.pf_active) m.stream.Synchronize();
  m.last_run_ms = MsSince(t0);
  if (m.pf_active) {
    if (is_dp) {
      m.DpCollect(T, m.last_run_ms);
    } else {
      m.PfCollect(T, m.last_run_ms);
    }
    m.pf_active = false;
  }
}

// ---- head -----------------------------------------------------------------------------------------------------------

Qwen4MoeHeadResult Qwen4MoeStage::Head(int64_t rows, const Qwen4MoeHeadRequest& req) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.head_refs) Fail("Head: this stage has no head");
  if (rows < 1 || rows > m.opt.max_rows) Fail("Head: rows out of range");
  const auto t0 = Clock::now();
  const hipStream_t s = m.stream.get();
  const QuantLinear& lm = *m.head_refs->lm_head;
  m.arena.Reset();

  if (m.capture) {
    // every row of the chunk (tests): the mixer, then the lm_head over all of them
    m.hc_final->Mix(s, m.arena, m.h.data(), rows, m.x.data());
    m.arena.Reset();
    m.Cap(-1, "mixer_out", m.x.data(), Qwen4MoeCapture::Dtype::kBf16, rows, m.hidden, m.last_first_pos);
    if (m.comm == nullptr) {
      qwen4moe::ApplyBf16Linear(s, m.arena, lm, m.x.data(), m.logits_all.data(), rows);
      m.arena.Reset();
      m.Cap(-1, "logits", m.logits_all.data(), Qwen4MoeCapture::Dtype::kBf16, rows, m.vocab, m.last_first_pos);
    }
  }

  // the last row only: the mixer and the lm_head are row-independent
  if (m.hev_begin != nullptr) {
    R4DX_HIP_CHECK(hipEventRecord(m.hev_begin, s));
    m.head_profile_recorded = false;
  }
  const uint16_t* h_last = m.h.data() + (rows - 1) * m.wide;
  m.hc_final->Mix(s, m.arena, h_last, 1, m.x.data());
  uint16_t* logits_bf16 = m.arena.Alloc<uint16_t>(static_cast<size_t>(m.vocab_local));
  if (!ProfSkip("head")) qwen4moe::ApplyBf16Linear(s, m.arena, lm, m.x.data(), logits_bf16, 1);

  Qwen4MoeHeadResult out;
  switch (req.kind) {
    case Qwen4MoeHeadRequest::Kind::kLogits: {
      r4dx_model_widen_bf16_to_f32(reinterpret_cast<int64_t>(logits_bf16), reinterpret_cast<int64_t>(m.logits_dev.data()),
                                   m.vocab_local, reinterpret_cast<int64_t>(s));
      m.stream.Synchronize();
      if (m.comm != nullptr) {
        out.logits = m.GatherVocabRow();
        break;
      }
      out.logits.resize(static_cast<size_t>(m.vocab));
      m.logits_dev.CopyToHost(out.logits.data(), static_cast<size_t>(m.vocab));
      break;
    }
    case Qwen4MoeHeadRequest::Kind::kArgmax: {
      out.token = m.ArgmaxFromLogitsBf16(logits_bf16, /*record_head_event=*/true);
      break;
    }
    case Qwen4MoeHeadRequest::Kind::kSummary: {
      if (!(req.inv_temperature > 0.0f)) Fail("Head: kSummary needs inv_temperature > 0");
      r4dx_model_widen_bf16_to_f32(reinterpret_cast<int64_t>(logits_bf16), reinterpret_cast<int64_t>(m.logits_dev.data()),
                                   m.vocab_local, reinterpret_cast<int64_t>(s));
      r4dx_topk_lse_f32_ws(reinterpret_cast<int64_t>(m.logits_dev.data()), reinterpret_cast<int64_t>(m.summary_ids_dev.data()),
                           reinterpret_cast<int64_t>(m.summary_vals_dev.data()),
                           reinterpret_cast<int64_t>(m.summary_lse_dev.data()), 1, m.vocab_local, req.inv_temperature,
                           reinterpret_cast<int64_t>(s), reinterpret_cast<int64_t>(m.topk_ws.data()));
      m.stream.Synchronize();
      std::vector<int32_t> ids(R4DX_TOPK_LSE_K);
      std::vector<float> vals(R4DX_TOPK_LSE_K);
      float lse = 0.0f;
      m.summary_ids_dev.CopyToHost(ids.data(), ids.size());
      m.summary_vals_dev.CopyToHost(vals.data(), vals.size());
      m.summary_lse_dev.CopyToHost(&lse, 1);
      kernels::RowSummary& sm = out.summary;
      sm.k = R4DX_TOPK_LSE_K;
      sm.vocab = m.vocab_local;
      sm.inv_temperature = req.inv_temperature;
      sm.lse = lse;
      for (int j = 0; j < R4DX_TOPK_LSE_K; ++j) {
        sm.ids[j] = ids[static_cast<size_t>(j)] + static_cast<int32_t>(m.vocab_offset);
        sm.vals[j] = vals[static_cast<size_t>(j)];
      }
      if (m.comm != nullptr) {
        static_assert(std::is_trivially_copyable_v<kernels::RowSummary>, "row summaries cross the host exchange as raw bytes");
        std::vector<kernels::RowSummary> all(static_cast<size_t>(m.comm->World()));
        m.comm->HostAllGather(&sm, sizeof(kernels::RowSummary), all.data());
        sm = tp::MergeRowSummaries(all.data(), m.comm->World(), m.vocab);
      }
      break;
    }
  }
  m.arena.Reset();
  m.last_head_ms = MsSince(t0);
  return out;
}

std::vector<float> Qwen4MoeStage::LastLogitsRow() {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.head_refs) Fail("LastLogitsRow: this stage has no head");
  if (m.comm != nullptr) return m.GatherVocabRow();
  std::vector<float> row(static_cast<size_t>(m.vocab));
  m.logits_dev.CopyToHost(row.data(), row.size());
  return row;
}

void Qwen4MoeStage::Impl::ComputeHeadRowsLogits(int64_t rows) {
  const hipStream_t s = stream.get();
  arena.Reset();
  hc_final->Mix(s, arena, h.data(), rows, x.data());
  uint16_t* logits_bf16 = arena.Alloc<uint16_t>(static_cast<size_t>(rows * vocab_local));
  if (!ProfSkip("head")) qwen4moe::ApplyBf16Linear(s, arena, *head_refs->lm_head, x.data(), logits_bf16, rows);
  r4dx_model_widen_bf16_to_f32(reinterpret_cast<int64_t>(logits_bf16), reinterpret_cast<int64_t>(logits_rows.data()),
                               rows * vocab_local, reinterpret_cast<int64_t>(s));
}

void Qwen4MoeStage::CommitVerified(int64_t n, int64_t verify_first_pos) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (m.spec_window <= 1) Fail("CommitVerified: the stage was built without a speculative window");
  if (n < 1 || n > m.book.LastVerifyT()) {
    Fail("CommitVerified: n = " + std::to_string(n) + " is outside [1, " + std::to_string(m.book.LastVerifyT()) +
         "] (the rows of the last verify call)");
  }
  m.WriteNumAccepted(static_cast<int32_t>(n));
  m.num_accepted_valid = true;
  m.last_committed = n;
  static_cast<void>(m.book.OnCommit(n));
  const int64_t committed_pos = verify_first_pos + n;
  for (auto& lp : m.layers) {
    LayerRt& L = *lp;
    if (L.qsa_core) L.qsa_core->TruncateTo(static_cast<int>(committed_pos));
    if (L.ple) L.ple->CommitSpec(m.stream.get(), L.ple_spec_pre.data(), L.ple_spec_gvn.data(), static_cast<int>(n));
  }
}

// The argmax of each of the `rows` logits rows ComputeHeadRowsLogits just produced (TP: merged over the ranks' vocabulary slices).
std::vector<int32_t> Qwen4MoeStage::Impl::ArgmaxRows(int64_t rows) {
  Impl& m = *this;
  const hipStream_t s = m.stream.get();
  if (m.comm != nullptr) {
    r4dx_argmax_rows_f32(reinterpret_cast<int64_t>(m.logits_rows.data()), m.vocab_local,
                         reinterpret_cast<int64_t>(m.argmax_rows_dev.data()),
                         reinterpret_cast<int64_t>(m.argmax_rows_dev.data() + 1), /*out_stride=*/2, rows, m.vocab_local,
                         reinterpret_cast<int64_t>(s));
    if (qwen4moe::FuseEnvOn("R4DX_Q4_TP_DEV_ARGMAX") &&
        m.comm->AllReduceArgmaxRows(m.argmax_rows_dev.data(), static_cast<int32_t>(m.vocab_offset),
                                    static_cast<int>(rows), m.argmax_tok_dev.data(), s)) {
      R4DX_HIP_CHECK(hipMemcpyAsync(m.argmax_rows_host.data(), m.argmax_tok_dev.data(),
                                    static_cast<size_t>(rows) * sizeof(int32_t), hipMemcpyDeviceToHost, s));
      m.stream.Synchronize();
      m.arena.Reset();
      return std::vector<int32_t>(m.argmax_rows_host.data(), m.argmax_rows_host.data() + rows);
    }
    R4DX_HIP_CHECK(hipMemcpyAsync(m.argmax_rows_host.data(), m.argmax_rows_dev.data(),
                                  static_cast<size_t>(rows) * sizeof(tp::ArgmaxPair), hipMemcpyDeviceToHost, s));
    m.stream.Synchronize();
    std::vector<tp::ArgmaxPair> mine(static_cast<size_t>(rows));
    std::memcpy(mine.data(), m.argmax_rows_host.data(), static_cast<size_t>(rows) * sizeof(tp::ArgmaxPair));
    for (tp::ArgmaxPair& p : mine) p.idx += static_cast<int32_t>(m.vocab_offset);
    const int world = m.comm->World();
    std::vector<tp::ArgmaxPair> all(static_cast<size_t>(world) * static_cast<size_t>(rows));
    m.comm->HostAllGather(mine.data(), mine.size() * sizeof(tp::ArgmaxPair), all.data());
    std::vector<int32_t> merged(static_cast<size_t>(rows));
    tp::MergeArgmaxRows(all.data(), world, static_cast<int>(rows), merged.data());
    m.arena.Reset();
    return merged;
  }
  r4dx_argmax_rows_f32(reinterpret_cast<int64_t>(m.logits_rows.data()), m.vocab,
                       reinterpret_cast<int64_t>(m.argmax_rows_dev.data()), /*out_val=*/0, /*out_stride=*/1, rows,
                       m.vocab, reinterpret_cast<int64_t>(s));
  R4DX_HIP_CHECK(hipMemcpyAsync(m.argmax_rows_host.data(), m.argmax_rows_dev.data(),
                                static_cast<size_t>(rows) * sizeof(int32_t), hipMemcpyDeviceToHost, s));
  m.stream.Synchronize();
  m.arena.Reset();
  return std::vector<int32_t>(m.argmax_rows_host.data(), m.argmax_rows_host.data() + rows);
}

std::vector<int32_t> Qwen4MoeStage::HeadRows(int64_t rows) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.head_refs) Fail("HeadRows: this stage has no head");
  if (!m.rows_head || rows < 1 || rows > m.head_rows_cap) {
    Fail("HeadRows: rows out of range / no speculative window");
  }
  const auto t0 = Clock::now();
  m.ComputeHeadRowsLogits(rows);
  std::vector<int32_t> out = m.ArgmaxRows(rows);
  m.last_head_ms = MsSince(t0);
  return out;
}

// The top-K summary of each of the `rows` logits rows ComputeHeadRowsLogits just produced, one inv_temperature for all rows
// (`inv_t` == null) or one per row (a row with inv_t <= 0 gets a throwaway summary at 1, so the TP exchange stays rectangular).
std::vector<kernels::RowSummary> Qwen4MoeStage::Impl::SummaryRows(int64_t rows, const float* inv_t, float uniform) {
  Impl& m = *this;
  const hipStream_t s = m.stream.get();
  const auto inv_of = [&](int64_t r) { return inv_t != nullptr ? (inv_t[r] > 0.0f ? inv_t[r] : 1.0f) : uniform; };
  if (inv_t == nullptr && rows <= 8) {
    r4dx_topk_lse_f32_ws(reinterpret_cast<int64_t>(m.logits_rows.data()),
                         reinterpret_cast<int64_t>(m.summary_rows_ids_dev.data()),
                         reinterpret_cast<int64_t>(m.summary_rows_vals_dev.data()),
                         reinterpret_cast<int64_t>(m.summary_rows_lse_dev.data()), static_cast<int>(rows),
                         m.vocab_local, uniform, reinterpret_cast<int64_t>(s), reinterpret_cast<int64_t>(m.topk_ws.data()));
  } else {
    for (int64_t r = 0; r < rows; ++r) {
      r4dx_topk_lse_f32_ws(reinterpret_cast<int64_t>(m.logits_rows.data() + r * m.vocab_local),
                           reinterpret_cast<int64_t>(m.summary_rows_ids_dev.data() + r * R4DX_TOPK_LSE_K),
                           reinterpret_cast<int64_t>(m.summary_rows_vals_dev.data() + r * R4DX_TOPK_LSE_K),
                           reinterpret_cast<int64_t>(m.summary_rows_lse_dev.data() + r), 1, m.vocab_local,
                           inv_of(r), reinterpret_cast<int64_t>(s), reinterpret_cast<int64_t>(m.topk_ws.data()));
    }
  }
  R4DX_HIP_CHECK(hipMemcpyAsync(m.summary_rows_ids_host.data(), m.summary_rows_ids_dev.data(),
                                static_cast<size_t>(rows) * R4DX_TOPK_LSE_K * sizeof(int32_t), hipMemcpyDeviceToHost, s));
  R4DX_HIP_CHECK(hipMemcpyAsync(m.summary_rows_vals_host.data(), m.summary_rows_vals_dev.data(),
                                static_cast<size_t>(rows) * R4DX_TOPK_LSE_K * sizeof(float), hipMemcpyDeviceToHost, s));
  R4DX_HIP_CHECK(hipMemcpyAsync(m.summary_rows_lse_host.data(), m.summary_rows_lse_dev.data(),
                                static_cast<size_t>(rows) * sizeof(float), hipMemcpyDeviceToHost, s));
  m.stream.Synchronize();
  const int32_t* ids = m.summary_rows_ids_host.data();
  const float* vals = m.summary_rows_vals_host.data();
  const float* lse = m.summary_rows_lse_host.data();
  std::vector<kernels::RowSummary> out(static_cast<size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) {
    kernels::RowSummary& sm = out[static_cast<size_t>(r)];
    sm.k = R4DX_TOPK_LSE_K;
    sm.vocab = m.vocab_local;
    sm.inv_temperature = inv_of(r);
    sm.lse = lse[static_cast<size_t>(r)];
    for (int j = 0; j < R4DX_TOPK_LSE_K; ++j) {
      const size_t idx = static_cast<size_t>(r * R4DX_TOPK_LSE_K + j);
      sm.ids[j] = ids[idx] + static_cast<int32_t>(m.vocab_offset);
      sm.vals[j] = vals[idx];
    }
  }
  if (m.comm != nullptr) {
    static_assert(std::is_trivially_copyable_v<kernels::RowSummary>, "row summaries cross the host exchange as raw bytes");
    const int world = m.comm->World();
    std::vector<kernels::RowSummary> all(static_cast<size_t>(world) * static_cast<size_t>(rows));
    m.comm->HostAllGather(out.data(), out.size() * sizeof(kernels::RowSummary), all.data());
    std::vector<kernels::RowSummary> pair(static_cast<size_t>(world));
    for (int64_t r = 0; r < rows; ++r) {
      for (int w = 0; w < world; ++w) {
        pair[static_cast<size_t>(w)] = all[static_cast<size_t>(w) * static_cast<size_t>(rows) + static_cast<size_t>(r)];
      }
      out[static_cast<size_t>(r)] = tp::MergeRowSummaries(pair.data(), world, m.vocab);
    }
  }
  m.arena.Reset();
  return out;
}

std::vector<kernels::RowSummary> Qwen4MoeStage::HeadRowsSummary(int64_t rows, float inv_temperature) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.head_refs) Fail("HeadRowsSummary: this stage has no head");
  if (!m.rows_head || rows < 1 || rows > m.head_rows_cap) {
    Fail("HeadRowsSummary: rows out of range / no speculative window");
  }
  if (!(inv_temperature > 0.0f)) Fail("HeadRowsSummary: inv_temperature must be > 0");
  const auto t0 = Clock::now();
  m.ComputeHeadRowsLogits(rows);
  std::vector<kernels::RowSummary> out = m.SummaryRows(rows, nullptr, inv_temperature);
  m.last_head_ms = MsSince(t0);
  return out;
}

Qwen4MoeBatchHead Qwen4MoeStage::HeadBatch(int64_t rows, const std::vector<float>& inv_t) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.head_refs) Fail("HeadBatch: this stage has no head");
  if (m.batch_slots == 0 || rows < 1 || rows > m.batch_slots || static_cast<int64_t>(inv_t.size()) != rows) {
    Fail("HeadBatch: rows out of range / no batch slots / inv_t is not one entry per row");
  }
  const auto t0 = Clock::now();
  m.ComputeHeadRowsLogits(rows);
  Qwen4MoeBatchHead out;
  out.tokens = m.ArgmaxRows(rows);
  if (std::any_of(inv_t.begin(), inv_t.end(), [](float v) { return v > 0.0f; })) {
    out.summaries = m.SummaryRows(rows, inv_t.data(), 1.0f);
  }
  m.last_head_ms = MsSince(t0);
  return out;
}

int Qwen4MoeStage::BatchSlots() const { return impl_->batch_slots; }
int64_t Qwen4MoeStage::BatchCtx() const { return impl_->batch_ctx; }
int64_t Qwen4MoeStage::BatchBytes() const { return impl_->batch_bytes; }

void Qwen4MoeStage::BatchImport(int slot, int64_t pos) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (m.batch_slots == 0) Fail("BatchImport: the stage was built without batch slots");
  if (slot < 0 || slot >= m.batch_slots) Fail("BatchImport: slot out of range");
  if (pos < 1 || pos >= m.batch_ctx) Fail("BatchImport: a " + std::to_string(pos) + "-token sequence does not fit a " + std::to_string(m.batch_ctx) + "-token slot");
  const hipStream_t s = m.stream.get();
  for (auto& lp : m.layers) {
    LayerRt& L = *lp;
    if (L.gdn_states) {
      GdnStateManager& src = *L.gdn_states;
      GdnStateManager& dst = *L.gdn_batch;
      if (src.RecurrentSlotStride() != dst.RecurrentSlotStride() || src.ConvSeqStride() != dst.ConvSeqStride()) {
        Fail("BatchImport: the batch and the single-sequence GDN state have different layouts");
      }
      R4DX_HIP_CHECK(hipMemcpyAsync(dst.RecurrentSlotPtr(dst.SlotForSeq(slot)), src.RecurrentSlotPtr(src.SlotForSeq(0)),
                                    static_cast<size_t>(src.RecurrentSlotStride()) * sizeof(float), hipMemcpyDeviceToDevice, s));
      R4DX_HIP_CHECK(hipMemcpyAsync(dst.ConvLinePtr(slot), src.ConvLinePtr(0),
                                    static_cast<size_t>(src.ConvSeqStride()) * sizeof(uint16_t), hipMemcpyDeviceToDevice, s));
    }
    if (L.qsa_core) {
      const size_t sl = static_cast<size_t>(slot);
      L.qsa_core->ExportState(*L.qsa_slots[sl], static_cast<int>(pos), s);
      // the paged cache is block-major (block, kv_heads, 16, 2 * head_dim) with the identity table: the first ceil(pos / 16) blocks hold the prefix
      const int64_t blocks = (pos + 15) / 16;
      R4DX_HIP_CHECK(hipMemcpyAsync(L.kv_slots[sl]->Data(), L.kv->Data(), static_cast<size_t>(blocks * L.kv->KvBlockStride()),
                                    hipMemcpyDeviceToDevice, s));
    }
    if (L.ple) L.ple->SaveState(s, L.ple_slots.data() + static_cast<size_t>(slot) * L.ple->StateElems());
  }
  m.stream.Synchronize();
}
int64_t Qwen4MoeStage::ComplementFirst() const { return impl_->comp_first; }
int64_t Qwen4MoeStage::ComplementEnd() const { return impl_->comp_end; }

namespace {
// The pieces of one layer's sequence state over [0, pos), in blob order (docs/qwen4moe-hybrid.md): the rank-split state of
// `S` (this rank's own layer or the complement's shard), then the replicated state (QSA index keys of `S`, PLE conv state of
// the own layer `O`).
struct StatePiece {
  void* dev = nullptr;
  size_t bytes = 0;
};
std::vector<StatePiece> SplitStatePieces(LayerRt& S, int64_t pos) {
  std::vector<StatePiece> v;
  if (S.gdn_states) {
    GdnStateManager& g = *S.gdn_states;
    v.push_back({g.RecurrentSlotPtr(g.SlotForSeq(0)), static_cast<size_t>(g.RecurrentSlotStride()) * sizeof(float)});
    v.push_back({g.ConvLinePtr(0), static_cast<size_t>(g.ConvSeqStride()) * sizeof(uint16_t)});
  }
  if (S.kv) {
    const int64_t blocks = (pos + 15) / 16;  // block-major paged cache with the identity table (BatchImport)
    v.push_back({S.kv->Data(), static_cast<size_t>(blocks * S.kv->KvBlockStride())});
  }
  return v;
}
}  // namespace

size_t Qwen4MoeStage::LayerStateBytes(int64_t layer, int64_t pos) const {
  Impl& m = *impl_;
  LayerRt& O = m.StateLayer(layer, false);
  size_t n = 0;
  for (const StatePiece& p : SplitStatePieces(O, pos)) n += p.bytes;
  if (O.qsa_core) n += O.qsa_core->HostStateBytes(static_cast<int>(pos));
  if (O.ple) n += O.ple->StateBytes();
  return n;
}

void Qwen4MoeStage::ExportLayerState(int64_t layer, bool complement, int64_t pos, uint8_t* host) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (pos < 0 || pos > m.opt.max_ctx) Fail("ExportLayerState: pos out of range");
  LayerRt& S = m.StateLayer(layer, complement);
  LayerRt& O = m.StateLayer(layer, false);
  const hipStream_t s = m.stream.get();
  size_t off = 0;
  for (const StatePiece& p : SplitStatePieces(S, pos)) {
    R4DX_HIP_CHECK(hipMemcpyAsync(host + off, p.dev, p.bytes, hipMemcpyDeviceToHost, s));
    off += p.bytes;
  }
  if (O.qsa_core) {  // the replicated index keys: the own core's (a complement pass reuses the own selection, its keys go stale)
    O.qsa_core->CopyStateToHost(host + off, static_cast<int>(pos), s);
    off += O.qsa_core->HostStateBytes(static_cast<int>(pos));
  }
  if (O.ple) R4DX_HIP_CHECK(hipMemcpyAsync(host + off, O.ple->StateData(), O.ple->StateBytes(), hipMemcpyDeviceToHost, s));
  m.stream.Synchronize();
}

void Qwen4MoeStage::ImportLayerState(int64_t layer, bool complement, int64_t pos, const uint8_t* host) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (pos < 0 || pos > m.opt.max_ctx) Fail("ImportLayerState: pos out of range");
  LayerRt& D = m.StateLayer(layer, complement);
  LayerRt& O = m.StateLayer(layer, false);
  const hipStream_t s = m.stream.get();
  size_t off = 0;
  for (const StatePiece& p : SplitStatePieces(D, pos)) {
    R4DX_HIP_CHECK(hipMemcpyAsync(p.dev, host + off, p.bytes, hipMemcpyHostToDevice, s));
    off += p.bytes;
  }
  if (D.qsa_core) {
    D.qsa_core->CopyStateFromHost(host + off, static_cast<int>(pos), s);
    off += D.qsa_core->HostStateBytes(static_cast<int>(pos));
  }
  if (!complement && O.ple) R4DX_HIP_CHECK(hipMemcpyAsync(O.ple->StateData(), host + off, O.ple->StateBytes(), hipMemcpyHostToDevice, s));
  m.stream.Synchronize();
}

std::vector<float> Qwen4MoeStage::LastHeadRowsLogitsRow(int64_t row) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.head_refs) Fail("LastHeadRowsLogitsRow: this stage has no head");
  if (!m.rows_head || row < 0 || row >= m.head_rows_cap || m.logits_rows.size() == 0) {
    Fail("LastHeadRowsLogitsRow: row out of range / no speculative window");
  }
  if (m.comm != nullptr) {
    m.gather_shard_host.resize(static_cast<size_t>(m.vocab_local));
    R4DX_HIP_CHECK(hipMemcpy(m.gather_shard_host.data(), m.logits_rows.data() + row * m.vocab_local,
                             static_cast<size_t>(m.vocab_local) * sizeof(float), hipMemcpyDeviceToHost));
    std::vector<float> full(static_cast<size_t>(m.vocab));
    m.comm->HostAllGather(m.gather_shard_host.data(), m.gather_shard_host.size() * sizeof(float), full.data());
    return full;
  }
  std::vector<float> out(static_cast<size_t>(m.vocab));
  R4DX_HIP_CHECK(hipMemcpy(out.data(), m.logits_rows.data() + row * m.vocab,
                           static_cast<size_t>(m.vocab) * sizeof(float), hipMemcpyDeviceToHost));
  return out;
}

void Qwen4MoeStage::SaveMtpSeed(int64_t row) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.mtp_layer) Fail("SaveMtpSeed: no MTP head");
  if (row < 0 || row >= m.opt.max_rows) Fail("SaveMtpSeed: row out of range");
  R4DX_HIP_CHECK(hipMemcpyAsync(m.mtp_seed.data(), m.h.data() + row * m.wide, m.mtp_seed.bytes(),
                                hipMemcpyDeviceToDevice, m.stream.get()));
}

void Qwen4MoeStage::MtpTruncate(int64_t pos) {
  Impl& m = *impl_;
  if (!m.mtp_layer) Fail("MtpTruncate: no MTP head");
  m.mtp_layer->qsa_core->TruncateTo(static_cast<int>(pos));
}

void Qwen4MoeStage::MtpPrimeKv(int64_t base_pos, int64_t h_row_offset, int64_t n, const uint16_t* emb_host,
                               bool from_seed, int64_t staging_offset, const int32_t* rope3_host) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.mtp_layer) Fail("MtpPrimeKv: no MTP head");
  if (n <= 0) return;
  if (staging_offset < 0 || staging_offset + n > m.opt.max_rows) Fail("MtpPrimeKv: staging offset out of range");
  if (base_pos < 0 || base_pos + n > m.opt.max_ctx) Fail("MtpPrimeKv: position exceeds max_ctx");
  if (!from_seed && (h_row_offset < 0 || h_row_offset + n > m.opt.max_rows)) {
    Fail("MtpPrimeKv: h_row_offset out of range");
  }
  const hipStream_t s = m.stream.get();
  if (m.mtp_staging_pending) {  // the previous call's uploads may still be reading the staging rows
    R4DX_HIP_CHECK(hipEventSynchronize(m.mtp_staging_ev));
    m.mtp_staging_pending = false;
  }
  std::copy_n(emb_host, static_cast<size_t>(n * m.hidden), m.mtp_emb_host.data() + staging_offset * m.hidden);
  R4DX_HIP_CHECK(hipMemcpyAsync(m.mtp_emb_in.data(), m.mtp_emb_host.data() + staging_offset * m.hidden,
                                static_cast<size_t>(n * m.hidden) * 2, hipMemcpyHostToDevice, s));
  int32_t* pos_host = m.mtp_pos_host.data() + 4 * staging_offset;  // [n] positions + [n][3] rope rows
  Impl::FillPosRope(pos_host, base_pos, n, rope3_host);
  R4DX_HIP_CHECK(hipMemcpyAsync(m.mtp_pos_dev.data(), pos_host, static_cast<size_t>(4 * n) * sizeof(int32_t),
                                hipMemcpyHostToDevice, s));
  R4DX_HIP_CHECK(hipEventRecord(m.mtp_staging_ev, s));
  m.mtp_staging_pending = true;
  m.arena.Reset();
  const uint16_t* h_in = from_seed ? m.mtp_seed.data() : (m.h.data() + h_row_offset * m.wide);
  m.RunMtpFuse(h_in, m.mtp_emb_in.data(), m.mtp_h.data(), n);
  m.arena.Reset();
  m.mtp_layer->hc_attn->Prep(s, m.arena, m.mtp_h.data(), n, m.x.data(), m.inj.data());
  m.arena.Reset();
  constexpr int64_t kPiece = qwen4moe::QsaLayerCore::kMaxChunk;
  for (int64_t r0 = 0; r0 < n; r0 += kPiece) {
    if (r0 > 0) m.arena.Reset();
    const int64_t piece = std::min<int64_t>(kPiece, n - r0);
    m.RunQsaOn(*m.mtp_layer, base_pos + r0, piece, m.mtp_pos_dev.data() + r0, m.mtp_pos_dev.data() + n + 3 * r0,
               /*run_o_proj=*/false, r0);
  }
  m.arena.Reset();
}

std::vector<int32_t> Qwen4MoeStage::MtpDraft(int64_t base_pos, int64_t k, int32_t seed_token,
                                             const uint16_t* embed_table_host, int64_t vocab, int64_t rope_delta) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.mtp_layer) Fail("MtpDraft: no MTP head");
  if (k <= 0) return {};
  if (base_pos < 0 || base_pos + k > m.opt.max_ctx) Fail("MtpDraft: draft positions exceed max_ctx");
  if (vocab != m.vocab) Fail("MtpDraft: vocab mismatch");
  const hipStream_t s = m.stream.get();
  m.mtp_layer->qsa_core->TruncateTo(static_cast<int>(base_pos));

  std::vector<int32_t> drafts;
  drafts.reserve(static_cast<size_t>(k));
  int32_t cur_tok = seed_token;
  for (int64_t step = 0; step < k; ++step) {
    if (cur_tok < 0 || cur_tok >= vocab) Fail("MtpDraft: token out of vocabulary");
    // (the previous step's uploads finished: its argmax synchronized the stream)
    std::copy_n(embed_table_host + static_cast<int64_t>(cur_tok) * m.hidden, m.hidden, m.mtp_draft_emb_host.data());
    R4DX_HIP_CHECK(hipMemcpyAsync(m.mtp_emb_in.data(), m.mtp_draft_emb_host.data(), static_cast<size_t>(m.hidden) * 2,
                                  hipMemcpyHostToDevice, s));
    m.mtp_draft_pos_host[0] = static_cast<int32_t>(base_pos + step);
    for (int a = 1; a <= 3; ++a) m.mtp_draft_pos_host[a] = static_cast<int32_t>(base_pos + step + rope_delta);
    R4DX_HIP_CHECK(hipMemcpyAsync(m.mtp_pos_dev.data(), m.mtp_draft_pos_host.data(), 4 * sizeof(int32_t),
                                  hipMemcpyHostToDevice, s));

    m.arena.Reset();
    m.RunMtpFuse(step == 0 ? m.mtp_seed.data() : m.mtp_h.data(), m.mtp_emb_in.data(), m.mtp_h.data(), 1);
    m.arena.Reset();

    m.mtp_layer->hc_attn->Prep(s, m.arena, m.mtp_h.data(), 1, m.x.data(), m.inj.data());
    m.arena.Reset();
    m.RunQsaOn(*m.mtp_layer, base_pos + step, 1, m.mtp_pos_dev.data(), m.mtp_pos_dev.data() + 1, /*run_o_proj=*/true);

    ++m.mtp_draft_steps_seen;
    const uint32_t fuse_mask = qwen4moe::FuseMask();
    if (m.mtp_tail_graph_exec != nullptr && m.mtp_tail_fuse_mask != fuse_mask) {
      R4DX_HIP_CHECK(hipStreamSynchronize(s));
      static_cast<void>(hipGraphExecDestroy(m.mtp_tail_graph_exec));
      m.mtp_tail_graph_exec = nullptr;
    }
    m.mtp_tail_fuse_mask = fuse_mask;
    const bool mtp_norm_fused = m.UseHcInjNorm(1);
    const bool mtp_grouped = m.mtp_layer->grouped || m.mtp_layer->grouped_w4a16;
    auto run_mtp_tail = [&] {
      m.AllReduceBlock(1);
      m.arena.Reset();
      if (mtp_norm_fused) {
        qwen4moe::Check(kCtx,
                        q4x_hc_inject_and_norm_bf16(m.mtp_h.data(), m.blk.data(), m.inj.data(),
                                                    m.mtp_layer->hc_mlp->NormWeight(), m.mtp_h.data(),
                                                    m.hc_norm_buf.data(), 1, static_cast<int>(m.hc),
                                                    static_cast<int>(m.hidden), m.mtp_layer->hc_mlp->Eps(), s),
                        "mtp hc inject and norm (attn)");
        m.arena.Reset();
        m.mtp_layer->hc_mlp->PrepFromNormed(s, m.arena, m.hc_norm_buf.data(), 1, m.x.data(), m.inj.data());
      } else {
        m.mtp_layer->hc_attn->Inject(s, m.mtp_h.data(), m.blk.data(), m.inj.data(), 1, m.mtp_h.data());
        m.mtp_layer->hc_mlp->Prep(s, m.arena, m.mtp_h.data(), 1, m.x.data(), m.inj.data());
      }
      m.arena.Reset();
      if (m.mtp_layer->grouped_w4a16) {
        m.RunMoeGroupedW4a16(*m.mtp_layer, 1);
      } else if (m.mtp_layer->grouped) {
        m.RunMoeGroupedDecode(*m.mtp_layer);
      } else {
        Qwen4MoeChunk mc;
        mc.rows = 1;
        mc.first_pos = base_pos + step;
        mc.is_prefill = false;
        m.RunMoe(*m.mtp_layer, mc);
      }
      m.AllReduceBlock(1);
      m.arena.Reset();
      if (mtp_norm_fused) {
        qwen4moe::Check(kCtx,
                        q4x_hc_inject_and_norm_bf16(m.mtp_h.data(), m.blk.data(), m.inj.data(),
                                                    m.mtp_hc_final->NormWeight(), m.mtp_h.data(),
                                                    m.hc_norm_buf.data(), 1, static_cast<int>(m.hc),
                                                    static_cast<int>(m.hidden), m.mtp_hc_final->Eps(), s),
                        "mtp hc inject and norm (mlp)");
        m.arena.Reset();
        m.mtp_hc_final->PrepFromNormed(s, m.arena, m.hc_norm_buf.data(), 1, m.x.data(), nullptr);
      } else {
        m.mtp_layer->hc_mlp->Inject(s, m.mtp_h.data(), m.blk.data(), m.inj.data(), 1, m.mtp_h.data());
        m.mtp_hc_final->Mix(s, m.arena, m.mtp_h.data(), 1, m.x.data());
      }
      qwen4moe::ApplyBf16Linear(s, m.arena, *m.head_refs->lm_head, m.x.data(), m.mtp_logits_bf16.data(), 1);
    };
    const bool mtp_graph_elig = qwen4moe::FuseEnvOn("R4DX_Q4_GRAPH") && !m.pf_on && !m.dp_on && !m.capture &&
                                mtp_grouped && (m.comm == nullptr || m.comm->IsGraphCapturable());
    bool launched_mtp_graph = false;
    bool just_captured_mtp = false;
    if (mtp_graph_elig && m.mtp_draft_steps_seen > 1) {
      if (m.mtp_tail_graph_exec == nullptr && CaptureDecodeGraph(s, &m.mtp_tail_graph_exec, run_mtp_tail)) {
        just_captured_mtp = true;
      }
      if (m.mtp_tail_graph_exec != nullptr) {
        R4DX_HIP_CHECK(hipGraphLaunch(m.mtp_tail_graph_exec, s));
        launched_mtp_graph = true;
        if (!just_captured_mtp && m.comm != nullptr) {
          m.comm->NoteGraphReplay(static_cast<size_t>(m.hidden) * 2, 2);
        }
      }
    }
    if (!launched_mtp_graph) run_mtp_tail();
    const int32_t next_tok = m.ArgmaxFromLogitsBf16(m.mtp_logits_bf16.data(), /*record_head_event=*/false);
    m.arena.Reset();
    drafts.push_back(next_tok);
    cur_tok = next_tok;
  }
  return drafts;
}

void Qwen4MoeStage::SyncStream() {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  m.stream.Synchronize();
}

tp::SubmitBounder::Stats Qwen4MoeStage::SubmitStats() const { return impl_->submit.GetStats(); }

// ---- state ----------------------------------------------------------------------------------------------------------

void Qwen4MoeStage::Reset() {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  m.PfReport();
  m.DpReport();
  const hipStream_t s = m.stream.get();
  for (auto& lp : m.layers) {
    LayerRt& L = *lp;
    if (L.gdn_states) L.gdn_states->ZeroAll(m.stream);
    if (L.ple) L.ple->Reset(s);
    if (L.qsa_core) L.qsa_core->Reset();
  }
  if (m.mtp_layer && m.mtp_layer->qsa_core) m.mtp_layer->qsa_core->Reset();
  // a grouped GEMV that did not complete (device fault) can leave its split-group tickets non-zero
  m.dmoe_tickets_gu.ZeroAsync(m.stream);
  m.dmoe_tickets_down.ZeroAsync(m.stream);
  m.stream.Synchronize();
  m.arena.Reset();
  m.expert_arena.Reset();
  m.ResetSpec();
  m.submit.Reset();
}

void Qwen4MoeStage::SaveCheckpoint() {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.opt.prompt_checkpoint) Fail("SaveCheckpoint: the stage was built without prompt_checkpoint");
  for (auto& lp : m.layers) {
    LayerRt& L = *lp;
    if (L.gdn_states) L.gdn_states->SaveCheckpoint(0, m.stream);
    if (L.ple) L.ple->SaveState(m.stream.get(), L.ple_ckpt.data());
  }
  if (m.mtp_layer) {
    R4DX_HIP_CHECK(hipMemcpyAsync(m.mtp_seed_ckpt.data(), m.mtp_seed.data(), m.mtp_seed.bytes(),
                                  hipMemcpyDeviceToDevice, m.stream.get()));
  }
  m.stream.Synchronize();
}

void Qwen4MoeStage::RestoreCheckpoint(int64_t pos) {
  Impl& m = *impl_;
  Qwen4MoeDeviceScope dev(m.device);
  if (!m.opt.prompt_checkpoint) Fail("RestoreCheckpoint: the stage was built without prompt_checkpoint");
  for (auto& lp : m.layers) {
    LayerRt& L = *lp;
    if (L.gdn_states) L.gdn_states->RestoreCheckpoint(0, m.stream);
    if (L.ple) L.ple->LoadState(m.stream.get(), L.ple_ckpt.data());
    if (L.qsa_core) L.qsa_core->TruncateTo(static_cast<int>(pos));
  }
  if (m.mtp_layer) {
    R4DX_HIP_CHECK(hipMemcpyAsync(m.mtp_seed.data(), m.mtp_seed_ckpt.data(), m.mtp_seed.bytes(),
                                  hipMemcpyDeviceToDevice, m.stream.get()));
    if (m.mtp_layer->qsa_core) m.mtp_layer->qsa_core->TruncateTo(pos > 0 ? static_cast<int>(pos - 1) : 0);
  }
  m.stream.Synchronize();
  m.arena.Reset();
  m.expert_arena.Reset();
  m.ResetSpec();
  m.submit.Reset();
}

}  // namespace r4dx::model
