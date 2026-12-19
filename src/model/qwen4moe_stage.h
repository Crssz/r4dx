// r4dx::model::Qwen4MoeStage -- the compute engine of one qwen4_moe pipeline stage (docs/qwen4moe-plan.md 4.11 item 4):
// the layers [first, end) resident on ONE device with their own stream, arena, per-layer state and scratch, plus (the
// last stage) the final gated-residual mixer and the lm_head.
//
//   embedding rows -> repeat x4 -> [PLE] -> (hyper-connection, GDN | QSA, inject) -> (hyper-connection, MoE, inject)
//   per layer ... -> final mixer -> lm_head
//
// Qwen4MoeModel (qwen4moe_model.h) owns the containers, builds the borrowed weight references below and orchestrates the
// stages in sequence. This file deliberately includes NO weight-owning header (qwen4moe_weights.h): that header and the
// kernel headers (moe_block.h, ple_layer.h, qsa.h) define the structs qwen4moe::MoeWeights / PleWeights / QsaWeights
// twice (owning vs borrowed), so no translation unit can see both; the stage (kernel side) and the model (container side)
// meet at these plain pointer structs instead.
//
// Every public method makes the stage's device the calling thread's device for its duration (and restores the previous
// one). Single sequence; one chunk of <= 256 rows at a time; every method returns with the stage's stream idle.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "qwen4moe_config.h"
#include "qwen4moe_edit.h"
#include "qwen4moe_gdn.h"
#include "quant_linear.h"
#include "r4dx/core/tp_comm.hpp"
#include "r4dx/kernels/summary_sampler.hpp"
#include "tp/tp_submit.h"

namespace r4dx::model {

// Makes `device` the calling thread's HIP device; restores the previous one on exit.
class Qwen4MoeDeviceScope {
 public:
  explicit Qwen4MoeDeviceScope(int device);
  ~Qwen4MoeDeviceScope();
  Qwen4MoeDeviceScope(const Qwen4MoeDeviceScope&) = delete;
  Qwen4MoeDeviceScope& operator=(const Qwen4MoeDeviceScope&) = delete;

 private:
  int previous_ = -1;
  bool changed_ = false;
};

// ---- borrowed weights (device pointers into the container; the container outlives the stage) ---------------------
struct Qwen4MoeHcRefs {
  const uint16_t* norm = nullptr;    // bf16 [4 * hidden], raw checkpoint weight
  const uint16_t* down = nullptr;    // bf16 [lowrank, 4 * hidden]
  const uint16_t* up = nullptr;      // bf16 [4 * hidden, lowrank]
  const uint16_t* inject = nullptr;  // bf16 [4, 4 * hidden]; null for the final mixer
};

struct Qwen4MoeQsaRefs {
  const QuantLinear* qg = nullptr;
  const QuantLinear* k = nullptr;
  const QuantLinear* v = nullptr;
  const QuantLinear* o = nullptr;
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;
  const uint16_t* indexer_qk = nullptr;  // bf16 [(index_heads + 1) * index_dim, hidden]
  const uint16_t* indexer_q_norm = nullptr;
  const uint16_t* indexer_k_norm = nullptr;
  const float* k_descale = nullptr;  // fp32 [kv_heads]
  const float* v_descale = nullptr;
};

struct Qwen4MoeMoeTrellisPointers {
  const uint32_t* gate_up_w = nullptr;
  const float* gate_up_suh = nullptr;
  const float* gate_up_svh = nullptr;
  int gate_up_bits = 0;
  const uint32_t* down_w = nullptr;
  const float* down_suh = nullptr;
  const float* down_svh = nullptr;
  int down_bits = 0;
};

struct Qwen4MoeMoeW4a16Pointers {
  const uint8_t* gate_up_wq = nullptr;
  const uint32_t* gate_up_wsz = nullptr;
  int gate_up_group = 0;
  const uint8_t* down_wq = nullptr;
  const uint32_t* down_wsz = nullptr;
  int down_group = 0;
};

// w4a4: the expert class's contiguous buffers (r4d_moe_w4a4_decode's wq / wsz / svh;
// svh is [E*N] fp32, the epilogue's svh per expert in container row order).
struct Qwen4MoeMoeW4a4Pointers {
  const uint32_t* gate_up_wq = nullptr;
  const uint32_t* gate_up_wsz = nullptr;
  const float* gate_up_svh = nullptr;
  const uint32_t* down_wq = nullptr;
  const uint32_t* down_wsz = nullptr;
  const float* down_svh = nullptr;
};

// docs/qwen4moe-fp8.md: the [E] device pointer tables of an MXFP8 expert class (mxfp8_gemm.h's grouped MoE kernels).
struct Qwen4MoeMoeMxfp8Pointers {
  const uint64_t* gate_up_wq = nullptr;
  const uint64_t* gate_up_ws = nullptr;
  const uint64_t* down_wq = nullptr;
  const uint64_t* down_ws = nullptr;
};

// Device pointer tables of a plain W8A16 expert class (w8a16_gemm.h's grouped MoE kernels).
struct Qwen4MoeMoeW8a16Pointers {
  const uint64_t* gate_up_wq = nullptr;
  const uint64_t* gate_up_ws = nullptr;
  int gate_up_group = 0;
  const uint64_t* down_wq = nullptr;
  const uint64_t* down_ws = nullptr;
  int down_group = 0;
};

// docs/qwen4moe-iqr.md: the [E] device pointer tables of an IQR layer's routed experts (ExpertClassStorage::iqr_*);
// kind 1 = iqrmad (codes / rs / cf), 2 = rotated w8a16 (wq / ws). bf16 tables hold the outlier experts (0 elsewhere).
struct Qwen4MoeMoeIqrPointers {
  int kind = 0;
  const uint64_t *gate_up_a = nullptr, *gate_up_b = nullptr, *gate_up_c = nullptr;  // mad: codes, rs, cf; w8: wq, ws
  const uint64_t *down_a = nullptr, *down_b = nullptr, *down_c = nullptr;
  const uint64_t *gate_up_bf16 = nullptr, *down_bf16 = nullptr;
  bool gate_up_has_bf16 = false, down_has_bf16 = false;
};

struct Qwen4MoeMoeRefs {
  const uint16_t* router = nullptr;                   // bf16 [experts, hidden]
  const QuantLinear* shared_gate_proj = nullptr;      // [shared_inter, hidden]
  const QuantLinear* shared_up_proj = nullptr;
  const QuantLinear* shared_down_proj = nullptr;      // [hidden, shared_inter]
  const uint16_t* shared_gate = nullptr;              // bf16 [1, hidden]
  std::vector<const QuantLinear*> expert_gate_up;     // [experts]: [2 * inter, hidden]
  std::vector<const QuantLinear*> expert_down;        // [experts]: [hidden, inter]
  Qwen4MoeMoeTrellisPointers trellis_ptrs;
  Qwen4MoeMoeW4a4Pointers w4a4_ptrs;
  Qwen4MoeMoeW4a16Pointers w4a16_ptrs;
  Qwen4MoeMoeMxfp8Pointers mxfp8_ptrs;
  Qwen4MoeMoeW8a16Pointers w8a16_ptrs;
  Qwen4MoeMoeIqrPointers iqr_ptrs;
};

struct Qwen4MoePleRefs {
  const uint16_t* key_proj = nullptr;    // bf16 [4 * hidden, hidden]
  const uint16_t* value_proj = nullptr;  // bf16 [hidden, hidden]
  const uint16_t* norm_key = nullptr;    // bf16 [4 * hidden]
  const uint16_t* norm_query = nullptr;
  const uint16_t* norm_conv = nullptr;
  const uint16_t* conv1d = nullptr;      // bf16 [4 * hidden, 4]
};

struct Qwen4MoeLayerRefs {
  int64_t index = 0;  // global layer index
  bool qsa = false;
  Qwen4MoeHcRefs hc_attn, hc_mlp;
  Qwen4MoeGdnRefs gdn;    // !qsa
  Qwen4MoeQsaRefs attn;   // qsa
  Qwen4MoeMoeRefs moe;
  std::optional<Qwen4MoePleRefs> ple;
};

struct Qwen4MoeHeadRefs {
  Qwen4MoeHcRefs hc_final;                // inject null
  const QuantLinear* lm_head = nullptr;   // [vocab, hidden]
};

struct Qwen4MoeMtpRefs {
  const uint16_t* pre_fc_norm_embedding = nullptr;  // [hidden]
  const uint16_t* pre_fc_norm_hidden = nullptr;     // [hc * hidden]
  const uint16_t* fc_embedding = nullptr;           // [hidden, hidden]
  const uint16_t* fc_hidden = nullptr;              // [hidden, hidden]
  Qwen4MoeLayerRefs layer;                          // mtp.layers.0 (index = -1, qsa = true, ple = nullopt)
  Qwen4MoeHcRefs hc_final;                          // inject null
};

// The largest prefill chunk a stage takes. The grouped MoE runs a chunk over its plan's pair cap (kMoePlanMaxPairs = 8192,
// 1024 rows at top-8) in 1024-row pieces, QSA in 256-row pieces.
inline constexpr int64_t kStageMaxRows = 4096;

// DFlash2 drafter taps: how the 4 hyper-connection streams entering a tapped layer collapse to the ONE hidden-wide vector the
// drafter's fc reads per tap. The reference implementation that trained the RadixArk Qwen4-35B-A3B drafter is private, so the
// right mode is chosen empirically (acceptance rate); R4DX_Q4_DFLASH_TAP selects it (qwen4moe_model.cpp).
enum class Qwen4MoeTapMode { kMix = 0, kMean, kSum, kS0, kAttn };

struct Qwen4MoeStageOptions {
  int device = 0;
  Qwen4MoeConfig config;
  int64_t max_ctx = 0;       // KV / QSA capacity in tokens
  int64_t max_rows = 256;    // rows per chunk (<= kStageMaxRows; QSA layers run it in 256-row pieces)
  bool prompt_checkpoint = false;
  int64_t spec_window = 1;   // > 1 enables GDN write-once + PLE conv spec + HeadRows
  // --tp 2: non-null on every rank when config.tp_world > 1 (world / rank must match).
  core::TpComm* tp_comm = nullptr;
  // Bounded prefill submission under TP: 0 = unbounded (see tp/tp_submit.h).
  int tp_submit_layers = 0;
  int tp_max_inflight_units = 0;
  // ---- DFlash2 drafter taps (see SetTapDest). tap_layers[i] is a global layer index in this stage's range (the residual
  // ENTERING it is tapped); tap_slots[i] its slot in the drafter's feature row. tap_hc_final: text.hc_final of the container (kMix).
  std::vector<int64_t> tap_layers;
  std::vector<int64_t> tap_slots;
  Qwen4MoeTapMode tap_mode = Qwen4MoeTapMode::kMix;
  std::optional<Qwen4MoeHcRefs> tap_hc_final;
  int64_t tap_ring = 0;  // rows of the host ring a slot owns
  // ---- batched decode (docs/qwen4moe-batch.md). batch_slots > 0 gives every layer of this stage the state of N more sequences next to
  // the single-sequence one: a GDN state manager of N sequences, N paged fp8 KV caches + N QSA key states per QSA layer (each batch_ctx
  // tokens), N PLE conv states per PLE layer. Needs spec_window == 1 and no MTP layer; batch_ctx a multiple of 16 and <= max_ctx.
  int batch_slots = 0;
  int64_t batch_ctx = 0;
  // ---- hybrid prefill (docs/qwen4moe-hybrid.md): the OTHER rank's shards of a contiguous range of this stage's layers, in order.
  // A Qwen4MoeChunk with `dual` set then runs only that range, each layer's split sections (mixer, MoE) once per shard with the two
  // partials summed locally (the all-reduce's add) instead of through tp_comm. Needs tp_world == 2, spec_window == 1, no batch slots.
  std::vector<Qwen4MoeLayerRefs> complement;
  // ---- runtime residual-writer edit (docs/qwen4moe-edit.md, qwen4moe_edit.h): applied to the mixer / MoE block outputs of the
  // layers it lists, after the all-reduce and before the hyper-connection inject. Null = none.
  std::shared_ptr<const Qwen4MoeEdit> edit;
};

// Test hook: a named intermediate of the forward pass, handed to the callback with a DEVICE pointer that is valid on
// `stream` (the callback copies it out and synchronizes the stream itself). Names follow the tiny goldens
// (tools/reference/qwen4moe/tiny_golden.py): `layer{i}.residual_in | residual_ple | attn_mix | attn_inject | attn_out |
// residual_attn | mlp_mix | mlp_inject | moe_out | residual_out | attn_pre_o (QSA layers) | topk_ids`, `mixer_out`,
// `logits`. The chunk's rows are sequence positions [first_pos, first_pos + rows).
struct Qwen4MoeCapture {
  enum class Dtype { kBf16, kI32, kF32 };
  std::string name;
  const void* dev = nullptr;
  Dtype dtype = Dtype::kBf16;
  int64_t rows = 0, cols = 0;
  int64_t first_pos = 0;
  hipStream_t stream = nullptr;
  bool on_host = false;  // `dev` points into HOST memory (topk_ids)
};
using Qwen4MoeCaptureFn = std::function<void(const Qwen4MoeCapture&)>;

// One batched decode step (Qwen4MoeChunk::batch): row r is the NEXT token of the sequence in batch slot slots[r], at position pos[r]
// (the slot's current length). Every row sits in its own slot, so the rows do not see each other.
struct Qwen4MoeBatchRows {
  int rows = 0;                          // 1..batch_slots
  const int* slots = nullptr;            // [rows] distinct slots
  const int64_t* pos = nullptr;          // [rows] position of row r's token
  const int64_t* rope_delta = nullptr;   // [rows] rope position = pos + delta on all three axes (a conversation with images); null = 0
};

struct Qwen4MoeChunk {
  // A batched decode step: rows == batch->rows, first_pos 0, !is_prefill, !verify; the stage's layers run all rows at once where an op is
  // row-independent and per slot where it is not (GDN: one multi-sequence launch; QSA: one T == 1 chain per row on the slot's state; PLE: the
  // conv per row on the slot's conv state). ple_rows then holds [rows, ple_embed_dim], row r the n-gram row of row r's token.
  const Qwen4MoeBatchRows* batch = nullptr;
  int64_t rows = 0;       // 1..max_rows
  int64_t first_pos = 0;  // sequence position of row 0
  bool is_prefill = true; // false: a decode step (rows == 1) -- the GDN recurrent kernels, not the chunked scan
  // false + verify: a speculative verify window (rows 1..spec_window), committed afterwards by CommitVerified.
  bool verify = false;
  // GDN layers of a prefill chunk take the recurrent decode kernels token by token instead of the chunked scan
  // (Qwen4MoeGdnCall::prefill_recurrent): slow, the reference path the chunked scan is tested against. Ignored for a decode step.
  bool gdn_prefill_recurrent = false;
  // DFlash2 taps: rows [0, tap_row_lo) of this chunk are not captured (the drafter only attends to the last sliding_window positions).
  int64_t tap_row_lo = 0;
  // The n-gram rows [rows, ple_embed_dim] bf16 of this chunk, in HOST memory (pinned), once they are ready; called when the
  // stage reaches a PLE layer (once per PLE layer; it may block on the n-gram reader and must be idempotent). Required by
  // a stage that holds a PLE layer.
  std::function<const uint16_t*()> ple_rows;
  // 3-axis rope positions of the rows (host int32 axis-major [3][rows]: t row, h row, w row), set once the conversation has
  // an image (HF get_rope_index: image tokens on the grid, later text at index + delta). Null = first_pos + t on every axis.
  // Only the QSA layers read it; KV slots, GDN and the block counts keep using first_pos + t.
  const int32_t* rope_pos3 = nullptr;
  // Test hook (layer-isolated runs): >= 0 runs ONLY the layer with this global index over the loaded residual, leaving the
  // other layers' state untouched. -1 = every layer of the stage.
  int64_t only_layer = -1;
  // Hybrid prefill (Qwen4MoeStageOptions::complement): run only the complement's layer range, both shards, no tp_comm.
  bool dual = false;
};

struct Qwen4MoeHeadRequest {
  enum class Kind { kLogits, kArgmax, kSummary };
  Kind kind = Kind::kLogits;
  float inv_temperature = 0.0f;  // kSummary
};
// The head of a batched step (Qwen4MoeStage::HeadBatch): tokens[r] = the greedy token of row r (every row), summaries[r] = row r's
// top-K summary at inv_t[r] (only the rows with inv_t[r] > 0; empty when no row asked).
struct Qwen4MoeBatchHead {
  std::vector<int32_t> tokens;
  std::vector<kernels::RowSummary> summaries;
};
struct Qwen4MoeHeadResult {
  std::vector<float> logits;  // kLogits: the last row's fp32 logits [vocab]
  int32_t token = -1;         // kArgmax
  kernels::RowSummary summary;  // kSummary
};

class Qwen4MoeStage {
 public:
  // `layers` are the stage's layers in order (global indices first, first + 1, ...); `head` makes it the last stage.
  // Allocates everything on options.device (stream, arena, residual / scratch buffers, per-layer state), zeroes the
  // state and synchronizes. Throws on a missing / mis-shaped weight.
  Qwen4MoeStage(const Qwen4MoeStageOptions& options, std::vector<Qwen4MoeLayerRefs> layers,
                std::optional<Qwen4MoeHeadRefs> head, std::optional<Qwen4MoeMtpRefs> mtp = std::nullopt);
  ~Qwen4MoeStage();
  Qwen4MoeStage(const Qwen4MoeStage&) = delete;
  Qwen4MoeStage& operator=(const Qwen4MoeStage&) = delete;

  int Device() const;
  hipStream_t Stream() const;
  int64_t FirstLayer() const;
  int64_t EndLayer() const;
  bool HasHead() const;
  bool HasPle() const;  // a PLE layer lives here
  int64_t SpecWindow() const;
  bool HasMtp() const;

  // ---- chunk input: exactly one of the two per chunk, before RunLayers ----------------------------------------------
  // The first stage: the gathered embedding rows [rows, hidden] (host, pinned preferred) -> device, repeated hc times
  // into the residual [rows, hc * hidden].
  void LoadEmbedding(const uint16_t* host_rows, int64_t rows);
  // Any later stage: the previous stage's residual [rows, hc * hidden] (host, pinned) -> device (async; the host buffer
  // must stay valid until the stage's stream has been synchronized: a prefill RunLayers does, a decode step's Head does).
  void LoadResidual(const uint16_t* host_rows, int64_t rows);

  // Runs the stage's layers over the loaded residual (arena reset between blocks). A prefill chunk synchronizes the stream
  // before returning; a decode step (rows == 1, !is_prefill) only ENQUEUES (graphs for the steady-state GDN layers) -- the
  // caller's next synchronizing call (StoreResidual, Head) orders everything after it.
  void RunLayers(const Qwen4MoeChunk& chunk);

  // The residual [rows, hc * hidden] -> host (pinned preferred); synchronizes.
  void StoreResidual(uint16_t* host_rows, int64_t rows);
  // ---- the head (last stage): final mixer + lm_head on the LAST row of the chunk just run ----------------------------
  Qwen4MoeHeadResult Head(int64_t rows, const Qwen4MoeHeadRequest& request);
  // The fp32 logits row of the last kLogits / kSummary head call (the sampler's row-granular fallback), D2H.
  std::vector<float> LastLogitsRow();
  // Speculative verify window (spec_window > 1, last stage):
  void CommitVerified(int64_t n, int64_t verify_first_pos);
  std::vector<int32_t> HeadRows(int64_t rows);
  std::vector<kernels::RowSummary> HeadRowsSummary(int64_t rows, float inv_temperature);
  std::vector<float> LastHeadRowsLogitsRow(int64_t row);

  // ---- batched decode (options.batch_slots > 0; docs/qwen4moe-batch.md) ------------------------------------------------
  int BatchSlots() const;
  int64_t BatchCtx() const;
  // Device bytes the batch state of this stage holds (GDN + KV + QSA keys + PLE conv, all slots).
  int64_t BatchBytes() const;
  // Copies the single-sequence state of the sequence at `pos` tokens (a prefill's end) into batch slot `slot`: the GDN recurrent + conv state,
  // the QSA fp8 KV prefix and key state, the PLE conv state. Synchronous.
  void BatchImport(int slot, int64_t pos);
  // The head of a batched step over the residual just run (rows == chunk.batch->rows): the final mixer and lm_head on every row;
  // inv_t[r] > 0 asks for row r's top-K summary. Under TP a collective: every rank passes the same rows and inv_t.
  Qwen4MoeBatchHead HeadBatch(int64_t rows, const std::vector<float>& inv_t);

  // ---- MTP self-speculation head (HasMtp(), last stage) -------------------------------------------------------------
  void SaveMtpSeed(int64_t row);
  void MtpTruncate(int64_t pos);
  // rope3_host: host int32 axis-major [3][n], the rows' 3-axis rope positions (a conversation with images), or null =
  // base_pos + t on every axis. MtpDraft's drafts rope at (their position + rope_delta) on every axis.
  void MtpPrimeKv(int64_t base_pos, int64_t h_row_offset, int64_t n, const uint16_t* emb_host, bool from_seed,
                  int64_t staging_offset = 0, const int32_t* rope3_host = nullptr);
  std::vector<int32_t> MtpDraft(int64_t base_pos, int64_t k, int32_t seed_token, const uint16_t* embed_table_host,
                                int64_t vocab, int64_t rope_delta = 0);
  void SyncStream();

  // DFlash2 taps: `base` is a pinned host array [n_slots][tap_ring][hidden] bf16; every RunLayers writes the reduced tap row of
  // position p (rows >= Qwen4MoeChunk::tap_row_lo) of slot s to base[(s * tap_ring + p % tap_ring) * hidden] (async D2H on the
  // stage's stream: valid once the stream is synchronized). nullptr switches capturing off.
  void SetTapDest(uint16_t* base);
  // On-device DFlash2 tap ring [n_slots][tap_ring][hidden] bf16 on this stage's GPU (single-device fast path: avoids D2H/H2D
  // round-trips and captures kAttn taps directly inside the GDN verify/decode graph). nullptr disables device tapping.
  void SetTapDestDev(uint16_t* base_dev);
  bool HasTaps() const;

  // ---- sequence state -----------------------------------------------------------------------------------------------
  void Reset();  // GDN state, PLE conv state, QSA bookkeeping; synchronous

  // ---- hybrid prefill state hand-off (docs/qwen4moe-hybrid.md) ------------------------------------------------------------
  // The complement's layer range [ComplementFirst(), ComplementEnd()) (empty without one).
  int64_t ComplementFirst() const;
  int64_t ComplementEnd() const;
  // The sequence state of layer `layer` over positions [0, pos) as one host blob: the rank-split part (GDN recurrent + conv
  // state, the QSA fp8 KV blocks) of the complement's shard (`complement`) or of this rank's own, then the replicated part (QSA
  // index keys / rope table, PLE conv state). The shard's layout is the rank's own, so a blob exported from the complement on
  // one GPU imports into the other rank's own layer on the other GPU byte for byte. Import into the complement skips the PLE
  // conv state (the complement runs no PLE). Both synchronize the stream.
  size_t LayerStateBytes(int64_t layer, int64_t pos) const;
  void ExportLayerState(int64_t layer, bool complement, int64_t pos, uint8_t* host);
  void ImportLayerState(int64_t layer, bool complement, int64_t pos, const uint8_t* host);
  // Copies the live GDN + PLE state into the spare copy (needs options.prompt_checkpoint). Synchronous.
  void SaveCheckpoint();
  // Copies it back and rewinds the QSA layers to `pos` positions. Synchronous.
  void RestoreCheckpoint(int64_t pos);

  // Test hook (see Qwen4MoeCapture). Setting it also makes Head() compute the mixer and the lm_head over EVERY row of the
  // chunk so `mixer_out` / `logits` carry all rows; requires vocab * max_rows * 2 bytes of extra device memory.
  void SetCapture(Qwen4MoeCaptureFn fn);

  // Wall milliseconds of the stage's last RunLayers / Head call (host clock). A prefill RunLayers includes its
  // synchronization (the chunk's full time); a decode step's RunLayers only enqueues, so its figure is the host time to
  // issue the layers (+ the PLE rows wait). Head always synchronizes.
  double LastRunMs() const;
  double LastHeadMs() const;
  // Last RunLayers' wall time spent inside the PLE rows callback (waiting for the n-gram reader), in milliseconds.
  double LastPleWaitMs() const;
  // R4DX_Q4_PROFILE: records a hipEvent pair around every RunLayers (and around the argmax head) on the stage's stream.
  // LastGpuMs() is the stream time between them (kernels AND the idle gaps a launch-bound host leaves) of the last
  // RunLayers; it waits for the end event, so call it after the host has waited for the stream anyway. 0 when profiling is off.
  void SetProfile(bool on);
  double LastGpuMs();
  double LastHeadGpuMs();  // the same for the argmax head (greedy decode steps only), 0 otherwise
  // R4DX_Q4_PROFILE, a stage that both loads the embedding and runs the head: the GPU time from the previous step's head end
  // to this step's LoadEmbedding (idle) and from LoadEmbedding to RunLayers' first event (pre). False until two steps ran.
  bool LastStepGapsMs(double* idle_ms, double* pre_ms);
  tp::SubmitBounder::Stats SubmitStats() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace r4dx::model
