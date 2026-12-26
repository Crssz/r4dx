// r4dx::cli::CliArgs / ParseArgs -- argument parsing for r4dx-cli, split into its own header (out
// of main.cpp) purely so tests/cli/test_args.cpp can exercise it without linking a HIP-dependent
// executable. Header-only: this is a couple dozen lines of string parsing, not worth a .cpp.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4dx/models_root.h"

namespace r4dx::cli {

// Real ceiling for --mtp: Model::VerifyWindow (src/model/model.cpp) requires `candidates.size()
// <= mtp_draft_k_+1`, and every candidate batch goes through the same <=max_chunk_(64)-row chunk
// path RunChunk uses -- so mtp_draft_k_+1 <= 64, i.e. mtp <= 63. Duplicated in
// src/server/server_args.h (kept in sync manually -- these two headers are already a deliberate,
// documented duplication of every other --mtp* flag's parsing/validation, not a new pattern).
inline constexpr int64_t kMaxMtpDraftK = 63;
// Under --tp 2 the ceiling is 7 (docs/tp.md Appendix B N80): a verify window is never split into
// the device-0 submission units a prefill chunk is (src/model/tp/tp_submit.h's kMaxUnsplitDraftK,
// which TpModel::Load enforces too), so it must stay decode-sized -- at most 8 rows, DFlash2's
// block. Same duplication as kMaxMtpDraftK (src/server/server_args.h).
inline constexpr int64_t kMaxMtpDraftKTp = 7;

struct CliArgs {
  std::string model_path;
  std::string layout = "bf16";
  // --layout given on the command line (a qwen4_moe trellis container otherwise defaults to trellis, docs/qwen4moe.md).
  bool layout_given = false;
  // The Huihui abliterated checkpoint dir: its tokenizer.json / tokenizer_config.json /
  // chat_template.jinja / generation_config.json (the four files r4dx reads) are byte-identical to the
  // base Qwen3.8-27B's, so this default serves every Qwen3.8-27B-family container. The base checkpoint
  // (C:\AI\models\Qwen3.8-27B) was retired with the base containers (docs/huihui.md).
  std::string tokenizer_dir = r4dx::ModelsPath("Huihui-Qwen3.8-27B-abliterated");
  // True iff --tokenizer-dir was given. When it was not, main.cpp resolves the default from the dialect
  // (docs/gemma4-plan.md 5.3, task M1-14): Gemma's assembled tokenizer dir, or the Qwen one above.
  bool tokenizer_dir_given = false;
  // --dialect {auto|qwen35|gemma4|lfm2|qwen4_moe}: same meaning as r4dx-server's (src/server/dialect.h).
  std::string dialect = "auto";
  std::string prompt;
  // --prompt-file <path>: the one-shot prompt read verbatim (UTF-8) from a file instead of the command
  // line, whose 32767-character Windows limit caps --prompt near 8k tokens (tools/prefill's long
  // prompts). Mutually exclusive with --prompt and --chat; ParseArgs loads it into `prompt`.
  std::string prompt_file;
  bool chat = false;
  std::string system_prompt;
  bool thinking = false;
  int64_t max_tokens = 128;
  float temperature = 1.0f;
  int top_k = 0;
  float top_p = 1.0f;
  float min_p = 0.0f;
  uint64_t seed = 0;
  // docs/r9700.md R13 (2026-09-20, measured): the checkpoint's own config.json declares
  // max_position_embeddings=262144 with rope_type "default" (no scaling trick needed) -- 262144
  // positions are natively in-distribution for this model. The old 131072 default was a
  // self-imposed cap at half the model's real capability, inherited from an early design decision
  // and never revisited. Real hardware measurement (this same pass) shows the full 262144-token
  // paged KV cache + GDN state costs 8.34 GiB (w4a16) against a 31.86 GiB
  // card that already holds ~15.5 GiB of weights (embedding mirror included) -- total 23.9-24.1
  // GiB used, ~7.75 GiB (24%) still free at `--mtp 0`, ~6.83 GiB (21%) free at `--mtp 3`. Real
  // end-to-end generation at 262144 tokens of actual prefilled context (haiku prompt + a needle
  // retrieval fact, both padded with real corpus text) produced coherent, correct output --
  // confirmed on real hardware, not capacity arithmetic. See docs/r9700.md's R13/Q17 entries and
  // docs/perf.md's "Long-context validation" section for the full measurement.
  int64_t max_ctx = 262144;
  // Gemma context plumbing (docs/gemma4-plan.md 9.1, task M1-14), as in r4dx-server: a Gemma container
  // defaults to its checkpoint's max_position_embeddings (131072) unless --max-ctx is given;
  // --extended-ctx opts in to up to 262144. Qwen keeps max_ctx above, untouched.
  bool max_ctx_given = false;
  bool extended_ctx = false;
  bool stats = false;
  // tools/profile pass (2026-09-19): profiles exactly ONE decode step (Model::DecodeStepProfiled,
  // hipEvent-timed per op-family) right after the prompt's prefill, prints a table to stderr, then
  // continues generation as normal -- see main.cpp's RunTurn and docs/perf.md's profile table.
  bool profile = false;
  // Milestone 3 profiling pass (docs/r9700.md R5/Q2): which GENERATED decode step (1-indexed) to
  // profile when --profile is set. Default 32 -- Q2's own finding was that profiling the FIRST
  // generated token overstates the step by a near-constant +5.4 +/- 0.5 ms of first-token/warmup
  // effects vs the steady-state throughput-table step; main.cpp's RunTurn now runs
  // (profile_token - 1) plain DecodeStepGreedy warmup steps before calling DecodeStepProfiled on
  // step `profile_token`, so this flag lets a caller pick a different steady-state token if needed
  // (e.g. --profile-token 1 reproduces the OLD, first-token behavior for comparison).
  int64_t profile_token = 32;
  // Milestone 3 profiling pass (docs/r9700.md R5/Q7): profile PREFILL instead of decode --
  // Model::PrefillProfiled runs the whole prompt (chunked at max_chunk, today 64) with per-kernel
  // hipEvent spans, prints the per-op-family table (same "gemm:" GEMM-share split as --profile) to
  // stderr, and returns without generating anything, same "standalone diagnostic" contract as
  // --profile. Combine with a long --prompt (docs/r9700.md Q7 asks for ~1024 tokens) to get a
  // meaningful multi-chunk picture; mutually exclusive with --profile (checked below).
  bool profile_prefill = false;
  // MTP self-speculative decode (docs/mtp.md): draft this many tokens per step via the container's
  // mtp.* head, verify them against the real model in one batched call. Defaults to 0 (disabled --
  // r4dx::model::Model::DecodeStepGreedy/DecodeStep, byte-for-byte unchanged from pre-MTP
  // behavior): most containers on disk (including every one Milestone 1/the perf pass produced)
  // have no mtp.* weights, so a nonzero default would break --model pointed at any of them; the
  // task's own "K default 3" is the recommended value to pass explicitly once a --model container
  // was converted with --mtp on, not this flag's own default. Runs at any --temperature as of
  // Milestone 6 stage S3 -- see main.cpp's RunTurn (temperature<=0 picks DecodeStepMtpGreedy,
  // >0 picks DecodeStepMtpSampled, docs/sampling.md section 9/12). Ceiling: 63 (kMaxMtpDraftK
  // below) -- Model's
  // VerifyWindow batches `mtp+1` candidates through the same <=64-row chunk path RunChunk uses
  // (model.h's max_chunk_), so mtp+1 <= 64. VRAM cost is linear in K: the GDN window bank's
  // rolling depth is `conv_width-2+(1+mtp)`, so widening K costs real, undocumented-until-now
  // per-K device memory (measured ~2.3 GiB extra at K=16 against the real 64-layer container,
  // review finding 2026-09-20) on top of whatever K=0's own fixed state already reserves.
  int64_t mtp = 0;
  // MTP head layout (docs/mtp.md "MTP head layout"): "layout" (default, measured faster in 23/24
  // K x layout configurations with no acceptance-rate cost -- see docs/mtp.md's table) loads the
  // MTP head's four quantized linears (mtp.attn.qg/o, mtp.mlp.gate_up/down) in the same --layout
  // as the body; "bf16" instead forces them from the container's bf16 tensors regardless of
  // --layout (~0.5 GB extra VRAM, the exact-arithmetic form). No effect when --mtp is 0 or the
  // container has no mtp.* weights.
  std::string mtp_head_layout = "layout";
  // Reduced-vocab draft head (docs/r9700.md R9, model.h's ModelOptions::mtp_draft_reduced_vocab):
  // "reduced" uses the container's OPTIONAL mtp.draft_head.* tensors (a smaller lm_head over a
  // subset of the real vocabulary) to speed up drafting -- verification always stays full-vocab
  // regardless, so this cannot change generated output, only speed/acceptance at wide K.
  // "full" (default, flipped 2026-09-20 per Milestone 5 B2 item 8) forces the exact pre-R9
  // full-vocab draft head: M4's own K-sweep measured "reduced" SLOWER at its own best K than "full"
  // at ITS own best K (53.35 vs 65.02 tok/s, different K values each -- docs/mtp.md's K-sweep
  // table), and a later matched-K=3 re-measurement (review finding, 2026-09-20 -- the K-sweep
  // comparison above was NOT apples-to-apples) confirms the same conclusion at FIXED K: real
  // hardware, <R4DX_MODELS_ROOT>/r4dx/qwen38-27b-v3-draftvocab.r4dx, w4a16, docs/perf.md's standard
  // prompt/flags, `--mtp 3`, two runs each -- full head 68.20/68.64 tok/s (46.3% acceptance, 2.31
  // tok/round) vs reduced head 53.59/54.17 tok/s (20.9% acceptance, 1.63 tok/round), generated text
  // byte-identical either way (confirms the flip changes only speed, never correctness). "reduced"
  // is therefore not safe to default to until a larger/more diverse vocab-coverage calibration
  // corpus is measured (docs/mtp.md "Known gaps"). No effect when --mtp is 0, the container has no
  // mtp.* weights, or (silently) no draft_head.* tensors -- "reduced" degrades to the full-vocab
  // behavior automatically in that last case.
  std::string mtp_draft_head = "full";
  // Device-resident embedding gather (docs/mtp.md "device-resident draft loop", model.h's
  // ModelOptions::embed_device_resident): mirrors text.embed_tokens into VRAM (~2.37-2.54 GiB
  // depending on vocab/hidden) so decode/draft gathers on-device instead of a host memcpy+H2D per
  // step. Default true (matches ModelOptions' own default). This flag is the escape hatch
  // ModelOptions::embed_device_resident's own doc comment already promised but that no CLI/server
  // flag actually implemented until this fix (review finding, 2026-09-20) -- set to "off" to force
  // the host-gather path instead, e.g. to reclaim that VRAM for KV cache on a constrained run.
  std::string embed_device_resident = "on";
  // DFlash2 self-speculative decode (docs/dflash2.md, stage S3 -- model.h's
  // ModelOptions::dflash_container/dflash_draft_k): the block-diffusion self-speculation family,
  // mutually exclusive with --mtp (checked below -- Model::Load re-checks it too, so a caller
  // constructing ModelOptions directly cannot bypass either). Empty (default) disables DFlash2
  // entirely, byte-identical to before this flag existed. --dflash-k mirrors --mtp's own dual role
  // (both a Load()-time sizing knob via ModelOptions::dflash_draft_k and the per-round cap passed to
  // every Model::DecodeStepDflashGreedy call, exactly like args.mtp is passed to every
  // DecodeStepMtpGreedy call) -- see main.cpp's RunTurn.
  std::string dflash;
  // Ceiling 7: DFlash2's block is 8 wide with the anchor at position 0 (docs/dflash2.md), so the
  // walk can produce at most block_size-1 = 7 tokens regardless of what a caller asks for --
  // Model::Load also re-validates this against the ACTUAL container's own block_size (which every
  // shipped DFlash2 container sets to 8, but Model::Load never assumes that from this constant
  // alone).
  int64_t dflash_k = 7;
  // Selector-walk early-stop probability gate (docs/dflash2.md section 4.3): <=0 (default) disables
  // it, so the walk always runs to `dflash_k` (or fewer if `dflash_n_min` discards it).
  float dflash_p_min = 0.0f;
  // Selector-walk minimum-accepted-length discard gate (docs/dflash2.md section 4.3): <=0 (default)
  // disables it -- the whole draft is discarded (not just truncated) when the walk produced fewer
  // than this many tokens.
  int64_t dflash_n_min = 0;
  // Vision tower (docs/vision.md "Load policy", model.h's ModelOptions::vision). "auto" (default)
  // loads the container's ~0.90 GiB of vision.* weights iff it has them, so a text-only container
  // is byte-identical and byte-for-byte as cheap as it was before this milestone; "on" additionally
  // fails the load when the container has none; "off" never loads them.
  std::string vision = "auto";
  // Per-image pixel cap (docs/vision.md "Large images"). An image whose h*w exceeds this is
  // DOWNSIZED through the same `smart_resize` rule the reference processor uses -- not rejected --
  // so a large attachment still answers, just at a coarser patch grid. 0 means "the checkpoint's
  // own preprocessor_config.json ceiling" (16777216 pixels, i.e. effectively uncapped).
  //
  // The default is 1048576 (1024x1024, a 64x64 patch grid, 1024 merged tokens). That is a measured
  // choice, not a round number: at 1024x1024 an encode costs 151 ms and 95 MiB of scratch, while
  // 1536x1536 costs 400 ms / 188 MiB and 2048x2048 costs 862 ms / 319 MiB -- the tower's attention
  // is quadratic in the patch count, so the cost per additional pixel roughly doubles across that
  // range while the marginal detail does not. Raise it explicitly for an OCR-type workload; the
  // scratch grows linearly and 2048x2048 still fits next to the loaded 27B model with ~29.5 GiB
  // free (docs/vision.md has the table).
  int64_t image_max_pixels = 1048576;
  // --image <path> (repeatable): attach one or more images to the NEXT user turn -- the one-shot
  // --prompt itself, or (in --chat) whichever line is typed first. Every later --chat turn instead
  // attaches images via one or more leading "/image <path>" input lines (main.cpp) -- a REPL
  // command is the natural per-turn equivalent of this flag once the conversation is already
  // running interactively.
  std::vector<std::string> image_paths;
  // --dump-token-ids <path> (docs/validation.md "Rung 4 tooling"): after every turn, write the
  // token ids ACTUALLY fed into the model's KV/GDN state so far -- the rendered prompt plus every
  // committed generated token -- as a tokens.json in the Rung 4 shared format:
  //   {"tokenizer": "<--tokenizer-dir>", "segments": [{"name": "cli", "token_ids": [...]}]}
  // That file is exactly what tests/model/tool_teacher_forced_logprobs consumes, which is the point:
  // the r4dx log-prob dump has to score the SAME ids the CLI generated, and re-tokenizing the
  // printed text cannot reproduce them (the chat template's special tokens, and any token the
  // stream decoder's skip_special_tokens=true dropped, would be lost). The file is rewritten in
  // full after each turn, so in --chat it always holds the whole conversation so far. Empty
  // (default) writes nothing.
  std::string dump_token_ids;
  // --layers N: load only the first N decoder layers (r4dx::model::ModelOptions::layer_limit).
  // -1 (default) loads the container's own config.json `num_hidden_layers`, i.e. every layer --
  // byte-identical to before this flag existed for every real container. It exists for the 4-layer
  // TEST containers (<R4DX_MODELS_ROOT>/r4dx/qwen38-27b-l4-*.r4dx, converted with `r4dx-convert --layers 4`),
  // whose config.json still declares the full 64, so loading them without this flag fails looking
  // for `text.layers.4.*`. tests/model's own tests have always set ModelOptions::layer_limit
  // directly (see tests/model/test_forward_smoke.cpp); this is the same knob from the CLI, needed
  // to drive a 4-layer container end to end -- e.g. the Rung 4 self-consistency check in
  // docs/validation.md, which generates greedily through r4dx-cli and then scores what it generated.
  int64_t layers = -1;
  // ---- tensor parallel (docs/tp.md 9.1) ----------------------------------------------------------
  // --tp N: 1 (default) is today's single-device engine, byte for byte, and allows no other --tp-*
  // flag; 2 is tensor parallel across two ranks (r4dx::model::TpModel).
  int tp = 1;
  // --tp-mode real|emulate|noop: real (the default) = one rank per GPU, both cards (HIP_VISIBLE_DEVICES
  // unset: rank 0 = device 1, rank 1 = device 0); emulate = both ranks on ONE device (the byte-exact
  // reference for real runs, and the numerics check vs TP=1); noop = one rank's shard with a no-op
  // all-reduce (timing only).
  std::string tp_mode = "real";
  // --tp-devices a[,b]: process-visible HIP ordinals, rank r -> entry r; empty = auto (docs/tp.md
  // 9.2: emulate/noop use the last visible ordinal).
  std::vector<int> tp_devices;
  int tp_rank = 0;              // --tp-rank r: noop only, which shard to load
  int tp_ar_timeout_ms = 500;   // --tp-ar-timeout-ms N: all-reduce spin timeout, [10, 1500]
  int tp_ar_nb = 4;             // --tp-ar-nb N: blocks per channel-0 all-reduce, [1, 64]
  int tp_ar_nb_large = 4;       // --tp-ar-nb-large N: blocks per channel-1 all-reduce, [1, 64]
  // Bounded GPU submission (docs/tp.md Appendix B N57, N64, r4dx::model::TpOptions): --tp-submit-layers
  // N forces a submission after every N layers of a prefill chunk (0 = off; at most 16, 8 and 4
  // layers past 16k, 64k and 128k of context), --tp-max-inflight K keeps
  // at most K such units queued ahead of the GPU (0 = no cap); both [0, 64]. -1 = not given: keep
  // r4dx::model::TpOptions' own default (this header stays HIP-free, so it does not include it).
  int tp_submit_layers = -1;
  int tp_max_inflight = -1;
  // Set when any --tp-* flag other than --tp itself was given (they are refused at --tp 1).
  bool tp_options_given = false;
  // ---- pipeline-parallel prefill (docs/pp-prefill.md Phase 2) ---------------------------------------
  // --pp N: -1 (not given) follows R4DX_PP (unset = off); 1 forces it off; 2 runs prompt prefill as a two-stage pipeline
  // (layers [0, k) on the desktop card, the rest on the decode card; both cards must be visible -- HIP_VISIBLE_DEVICES
  // unset), decode unchanged (r4dx::model::PpModel). With --tp 2 it is the HYBRID serving mode (docs/pp-tp2-hybrid.md): TP=2 decode
  // with the PP-2 prefill stages next to the ranks (--tp-mode real; --hybrid off turns it back into plain --tp 2). The knobs
  // below need --pp 2; -1 / 0 keep PpOptions' own defaults.
  int pp = -1;
  // ---- hybrid mode (--tp 2 --pp 2; they need both) ----------------------------------------------------------------
  // --hybrid {on|off}: -1 (not given) follows R4DX_HYBRID (unset = on); 0 = the kill switch. --hybrid-ctx N|auto: the stage-KV
  // capacity S (0 = auto, from the measured free VRAM). --hybrid-reserve-gib X: VRAM kept free on the desktop card after the stage
  // load (< 0 = the built-in 3.0). --pp-min-rows defaults to 1024 here (512 for --pp 2 alone).
  int hybrid = -1;
  int64_t hybrid_ctx = 0;
  double hybrid_reserve_gib = -1.0;
  bool hybrid_options_given = false;
  // --pp-devices B,A: process-visible HIP ordinals of stage B (the decode card) and stage A; empty = auto (R4DX_PP_DEVICES,
  // else B = the last visible ordinal = physical device 1 with HIP_VISIBLE_DEVICES unset, A = the one before it).
  std::vector<int> pp_devices;
  int pp_split = 0;             // --pp-split N|auto: stage A's layer count k (auto = 29, 30 with --dflash)
  int pp_min_rows = -1;         // --pp-min-rows N: prefill calls shorter than this run on the decode card alone (default 512)
  bool pp_verify = false;       // --pp-verify: digest both stages' live state after every hand-off (slow; also R4DX_PP_VERIFY=1)
  int pp_submit_layers = -1;    // --pp-submit-layers N: stage A's bounded GPU submission, [0, 64] (default 32)
  int pp_max_inflight = -1;     // --pp-max-inflight K, [0, 64] (default 1)
  bool pp_options_given = false;
  // ---- attention kernel mode controls --------------------------------------------------------------
  // Empty = unset (falls back to R4DX_ATTN_FP8 / R4DX_ATTN_FUSED_COMBINE, or libr4d defaults).
  std::string attn_fp8;
  std::string attn_fused_combine;
};

// Thrown for a malformed/incomplete argument list (missing required flag, unrecognized flag, a
// value that fails to parse, or --prompt combined with --chat) -- ParseArgs never calls
// std::exit() itself, so it is safely unit-testable (see tests/cli/test_args.cpp) as well as
// callable from main() (which catches this and exits(2) with usage text).
struct CliUsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline std::string CliUsageText(const char* argv0) {
  return std::string("usage: ") + argv0 +
         " --model <container.r4dx> [--layout {auto|bf16|w4a16|trellis|w8a16|mxfp8|nvfp4}] "
         "(--prompt \"...\" | --prompt-file <path> | --chat) [--tokenizer-dir <dir>] [--dialect {auto|qwen35|gemma4|lfm2|qwen4_moe|nanbeige|inkling2|hy_v3|glimmer|nemochonk}] [--system \"...\"] "
         "[--think {on|off}] [--max-tokens N] [--temperature F] [--top-k N] [--top-p F] "
         "[--min-p F] [--seed N] [--max-ctx N] [--extended-ctx] [--stats] [--profile] [--profile-token N] "
         "[--profile-prefill] [--mtp N] [--mtp-head-layout {bf16|layout}] "
         "[--mtp-draft-head {reduced|full}] [--embed-device-resident {on|off}] "
         "[--dflash <draft.r4dx>] [--dflash-k N] [--dflash-p-min F] [--dflash-n-min N] "
         "[--vision {auto|on|off}] [--image-max-pixels N] [--image <path> ...] "
         "[--dump-token-ids <tokens.json>] [--layers N] "
         "[--tp {1|2}] [--tp-mode {real|emulate|noop}] [--tp-devices a[,b]] [--tp-rank r] "
         "[--tp-ar-timeout-ms N] [--tp-ar-nb N] [--tp-ar-nb-large N] [--tp-submit-layers N] "
         "[--tp-max-inflight K] [--pp {1|2}] [--pp-devices B,A] [--pp-split N|auto] [--pp-min-rows N] [--pp-verify] "
         "[--pp-submit-layers N] [--pp-max-inflight K] [--hybrid {on|off}] [--hybrid-ctx N|auto] [--hybrid-reserve-gib X] "
         "[--attn-fp8 {off|prefill|all}] [--attn-fused-combine {off|prefill|all}]";
}

// --pp-devices: "auto" (or "") -> empty (auto placement); "B,A" -> exactly two different ordinals (stage B = decode card,
// stage A). src/model/pp_sync.h's pp::ParseDevicePair is the same rule, which this HIP-free header does not include.
inline std::vector<int> ParsePpDevices(const std::string& value) {
  std::vector<int> out;
  if (value.empty() || value == "auto") return out;
  size_t start = 0;
  while (start <= value.size()) {
    const size_t comma = value.find(',', start);
    const std::string item = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    int d = 0;
    try {
      size_t used = 0;
      d = std::stoi(item, &used);
      if (used != item.size()) throw std::invalid_argument(item);
    } catch (const std::exception&) {
      throw CliUsageError("--pp-devices expects 'auto' or 'B,A' (two HIP ordinals: stage B = decode card, stage A), got '" +
                          value + "'");
    }
    if (d < 0) throw CliUsageError("--pp-devices ordinals must be >= 0, got '" + value + "'");
    out.push_back(d);
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (out.size() != 2) throw CliUsageError("--pp-devices takes exactly two ordinals (stage B, stage A), got '" + value + "'");
  if (out[0] == out[1]) throw CliUsageError("--pp-devices needs two different ordinals, got '" + value + "'");
  return out;
}

// "auto" (or "") -> empty (docs/tp.md 9.2 auto); "a" or "a,b" -> the ordinals.
inline std::vector<int> ParseTpDevices(const std::string& value) {
  std::vector<int> out;
  if (value.empty() || value == "auto") return out;
  size_t start = 0;
  while (start <= value.size()) {
    const size_t comma = value.find(',', start);
    const std::string item = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    int d = 0;
    try {
      size_t used = 0;
      d = std::stoi(item, &used);
      if (used != item.size()) throw std::invalid_argument(item);
    } catch (const std::exception&) {
      throw CliUsageError("--tp-devices expects 'auto' or 'a[,b]' (HIP ordinals), got '" + value + "'");
    }
    if (d < 0) throw CliUsageError("--tp-devices ordinals must be >= 0, got '" + value + "'");
    out.push_back(d);
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (out.size() > 2) throw CliUsageError("--tp-devices takes at most two ordinals (rank 0, rank 1)");
  return out;
}

inline std::string NextCliArg(int argc, char** argv, int& i, const char* flag) {
  if (i + 1 >= argc) throw CliUsageError(std::string(flag) + " requires a value");
  return argv[++i];
}

// std::stoll/stof/stoull throw std::invalid_argument (not a number) / std::out_of_range (doesn't
// fit the target type) -- neither is a CliUsageError, so an unparseable value (e.g. "--max-tokens
// abc") would otherwise fall straight through ParseArgs uncaught, past main()'s CliUsageError
// handler, to the generic top-level catch: exit code 1 with a raw "invalid stoll argument" message
// and no usage text, contradicting this header's own doc comment above (CliUsageError is supposed
// to cover exactly this case). These wrappers convert both into CliUsageError so every malformed
// flag value goes through the same usage-text path.
template <typename T, typename ParseFn>
T ParseNumber(const std::string& flag, const std::string& value, ParseFn parse) {
  try {
    return parse(value);
  } catch (const std::invalid_argument&) {
    throw CliUsageError(flag + " expects a number, got '" + value + "'");
  } catch (const std::out_of_range&) {
    throw CliUsageError(flag + " value out of range: '" + value + "'");
  }
}

inline int64_t ParseI64(const std::string& flag, const std::string& value) {
  return ParseNumber<int64_t>(flag, value, [](const std::string& v) { return std::stoll(v); });
}
inline int ParseInt(const std::string& flag, const std::string& value) {
  return ParseNumber<int>(flag, value, [](const std::string& v) { return std::stoi(v); });
}
inline float ParseFloat(const std::string& flag, const std::string& value) {
  return ParseNumber<float>(flag, value, [](const std::string& v) { return std::stof(v); });
}
inline uint64_t ParseU64(const std::string& flag, const std::string& value) {
  return ParseNumber<uint64_t>(
      flag, value, [](const std::string& v) { return static_cast<uint64_t>(std::stoull(v)); });
}

inline CliArgs ParseArgs(int argc, char** argv) {
  CliArgs a;
  bool tp_rank_given = false;
  bool tp_submit_given = false, tp_inflight_given = false;
  bool pp_split_given = false, pp_min_rows_given = false, pp_submit_given = false, pp_inflight_given = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model") a.model_path = NextCliArg(argc, argv, i, "--model");
    else if (arg == "--layout") { a.layout = NextCliArg(argc, argv, i, "--layout"); a.layout_given = true; }
    else if (arg == "--tokenizer-dir") { a.tokenizer_dir = NextCliArg(argc, argv, i, "--tokenizer-dir"); a.tokenizer_dir_given = true; }
    else if (arg == "--dialect") a.dialect = NextCliArg(argc, argv, i, "--dialect");
    else if (arg == "--extended-ctx") a.extended_ctx = true;
    else if (arg == "--prompt") a.prompt = NextCliArg(argc, argv, i, "--prompt");
    else if (arg == "--prompt-file") a.prompt_file = NextCliArg(argc, argv, i, "--prompt-file");
    else if (arg == "--chat") a.chat = true;
    else if (arg == "--system") a.system_prompt = NextCliArg(argc, argv, i, "--system");
    else if (arg == "--think") a.thinking = NextCliArg(argc, argv, i, "--think") == "on";
    else if (arg == "--max-tokens") a.max_tokens = ParseI64("--max-tokens", NextCliArg(argc, argv, i, "--max-tokens"));
    else if (arg == "--temperature") a.temperature = ParseFloat("--temperature", NextCliArg(argc, argv, i, "--temperature"));
    else if (arg == "--top-k") a.top_k = ParseInt("--top-k", NextCliArg(argc, argv, i, "--top-k"));
    else if (arg == "--top-p") a.top_p = ParseFloat("--top-p", NextCliArg(argc, argv, i, "--top-p"));
    else if (arg == "--min-p") a.min_p = ParseFloat("--min-p", NextCliArg(argc, argv, i, "--min-p"));
    else if (arg == "--seed") a.seed = ParseU64("--seed", NextCliArg(argc, argv, i, "--seed"));
    else if (arg == "--max-ctx") { a.max_ctx = ParseI64("--max-ctx", NextCliArg(argc, argv, i, "--max-ctx")); a.max_ctx_given = true; }
    else if (arg == "--stats") a.stats = true;
    else if (arg == "--profile") a.profile = true;
    else if (arg == "--profile-token") a.profile_token = ParseI64("--profile-token", NextCliArg(argc, argv, i, "--profile-token"));
    else if (arg == "--profile-prefill") a.profile_prefill = true;
    else if (arg == "--mtp") a.mtp = ParseI64("--mtp", NextCliArg(argc, argv, i, "--mtp"));
    else if (arg == "--mtp-head-layout") a.mtp_head_layout = NextCliArg(argc, argv, i, "--mtp-head-layout");
    else if (arg == "--mtp-draft-head") a.mtp_draft_head = NextCliArg(argc, argv, i, "--mtp-draft-head");
    else if (arg == "--embed-device-resident") a.embed_device_resident = NextCliArg(argc, argv, i, "--embed-device-resident");
    else if (arg == "--dflash") a.dflash = NextCliArg(argc, argv, i, "--dflash");
    else if (arg == "--dflash-k") a.dflash_k = ParseI64("--dflash-k", NextCliArg(argc, argv, i, "--dflash-k"));
    else if (arg == "--dflash-p-min") a.dflash_p_min = ParseFloat("--dflash-p-min", NextCliArg(argc, argv, i, "--dflash-p-min"));
    else if (arg == "--dflash-n-min") a.dflash_n_min = ParseI64("--dflash-n-min", NextCliArg(argc, argv, i, "--dflash-n-min"));
    else if (arg == "--vision") a.vision = NextCliArg(argc, argv, i, "--vision");
    else if (arg == "--image-max-pixels") a.image_max_pixels = ParseI64("--image-max-pixels", NextCliArg(argc, argv, i, "--image-max-pixels"));
    else if (arg == "--image") a.image_paths.push_back(NextCliArg(argc, argv, i, "--image"));
    else if (arg == "--dump-token-ids") a.dump_token_ids = NextCliArg(argc, argv, i, "--dump-token-ids");
    else if (arg == "--layers") a.layers = ParseI64("--layers", NextCliArg(argc, argv, i, "--layers"));
    else if (arg == "--tp") a.tp = ParseInt("--tp", NextCliArg(argc, argv, i, "--tp"));
    else if (arg == "--tp-mode") { a.tp_mode = NextCliArg(argc, argv, i, "--tp-mode"); a.tp_options_given = true; }
    else if (arg == "--tp-devices") { a.tp_devices = ParseTpDevices(NextCliArg(argc, argv, i, "--tp-devices")); a.tp_options_given = true; }
    else if (arg == "--tp-rank") { a.tp_rank = ParseInt("--tp-rank", NextCliArg(argc, argv, i, "--tp-rank")); a.tp_options_given = true; tp_rank_given = true; }
    else if (arg == "--tp-ar-timeout-ms") { a.tp_ar_timeout_ms = ParseInt("--tp-ar-timeout-ms", NextCliArg(argc, argv, i, "--tp-ar-timeout-ms")); a.tp_options_given = true; }
    else if (arg == "--tp-ar-nb") { a.tp_ar_nb = ParseInt("--tp-ar-nb", NextCliArg(argc, argv, i, "--tp-ar-nb")); a.tp_options_given = true; }
    else if (arg == "--tp-ar-nb-large") { a.tp_ar_nb_large = ParseInt("--tp-ar-nb-large", NextCliArg(argc, argv, i, "--tp-ar-nb-large")); a.tp_options_given = true; }
    else if (arg == "--tp-submit-layers") { a.tp_submit_layers = ParseInt("--tp-submit-layers", NextCliArg(argc, argv, i, "--tp-submit-layers")); a.tp_options_given = true; tp_submit_given = true; }
    else if (arg == "--tp-max-inflight") { a.tp_max_inflight = ParseInt("--tp-max-inflight", NextCliArg(argc, argv, i, "--tp-max-inflight")); a.tp_options_given = true; tp_inflight_given = true; }
    else if (arg == "--pp") a.pp = ParseInt("--pp", NextCliArg(argc, argv, i, "--pp"));
    else if (arg == "--pp-devices") { a.pp_devices = ParsePpDevices(NextCliArg(argc, argv, i, "--pp-devices")); a.pp_options_given = true; }
    else if (arg == "--pp-split") {
      const std::string v = NextCliArg(argc, argv, i, "--pp-split");
      a.pp_split = v == "auto" ? 0 : ParseInt("--pp-split", v);
      a.pp_options_given = true;
      pp_split_given = v != "auto";
    }
    else if (arg == "--pp-min-rows") { a.pp_min_rows = ParseInt("--pp-min-rows", NextCliArg(argc, argv, i, "--pp-min-rows")); a.pp_options_given = true; pp_min_rows_given = true; }
    else if (arg == "--pp-verify") { a.pp_verify = true; a.pp_options_given = true; }
    else if (arg == "--pp-submit-layers") { a.pp_submit_layers = ParseInt("--pp-submit-layers", NextCliArg(argc, argv, i, "--pp-submit-layers")); a.pp_options_given = true; pp_submit_given = true; }
    else if (arg == "--pp-max-inflight") { a.pp_max_inflight = ParseInt("--pp-max-inflight", NextCliArg(argc, argv, i, "--pp-max-inflight")); a.pp_options_given = true; pp_inflight_given = true; }
    else if (arg == "--hybrid") {
      const std::string v = NextCliArg(argc, argv, i, "--hybrid");
      if (v != "on" && v != "off") throw CliUsageError("--hybrid expects on or off, got '" + v + "'");
      a.hybrid = v == "on" ? 1 : 0;
      a.hybrid_options_given = true;
    }
    else if (arg == "--hybrid-ctx") {
      const std::string v = NextCliArg(argc, argv, i, "--hybrid-ctx");
      a.hybrid_ctx = v == "auto" ? 0 : ParseI64("--hybrid-ctx", v);
      if (v != "auto" && a.hybrid_ctx < 1) throw CliUsageError("--hybrid-ctx must be 'auto' or >= 1 tokens");
      a.hybrid_options_given = true;
    }
    else if (arg == "--hybrid-reserve-gib") {
      a.hybrid_reserve_gib = ParseFloat("--hybrid-reserve-gib", NextCliArg(argc, argv, i, "--hybrid-reserve-gib"));
      if (!(a.hybrid_reserve_gib >= 0.0) || a.hybrid_reserve_gib > 24.0) throw CliUsageError("--hybrid-reserve-gib must be in [0, 24]");
      a.hybrid_options_given = true;
    }
    else if (arg == "--attn-fp8") a.attn_fp8 = NextCliArg(argc, argv, i, "--attn-fp8");
    else if (arg == "--attn-fused-combine") a.attn_fused_combine = NextCliArg(argc, argv, i, "--attn-fused-combine");
    else if (arg == "--help" || arg == "-h") throw CliUsageError("help requested");
    else throw CliUsageError("unrecognized argument: " + arg);
  }
  if (a.model_path.empty()) throw CliUsageError("--model is required");
  if (!a.prompt_file.empty()) {
    if (!a.prompt.empty()) throw CliUsageError("--prompt and --prompt-file are mutually exclusive");
    std::ifstream pf(a.prompt_file, std::ios::binary);
    if (!pf) throw CliUsageError("cannot read --prompt-file " + a.prompt_file);
    std::ostringstream ss;
    ss << pf.rdbuf();
    a.prompt = ss.str();
    if (a.prompt.empty()) throw CliUsageError("--prompt-file " + a.prompt_file + " is empty");
  }
  if (a.prompt.empty() && !a.chat) throw CliUsageError("one of --prompt or --chat is required");
  if (!a.prompt.empty() && a.chat) throw CliUsageError("--prompt and --chat are mutually exclusive");
  // Reject nonsensical numeric values outright rather than passing them to the model, where they
  // would surface (if at all) as a confusing HIP/kernel-level failure far from the actual mistake.
  if (a.max_tokens < 0) throw CliUsageError("--max-tokens must be >= 0");
  if (a.top_p < 0.0f || a.top_p > 1.0f) throw CliUsageError("--top-p must be in [0, 1]");
  if (a.min_p < 0.0f || a.min_p > 1.0f) throw CliUsageError("--min-p must be in [0, 1]");
  if (a.max_ctx <= 0) throw CliUsageError("--max-ctx must be > 0");
  if (a.dialect != "auto" && a.dialect != "qwen35" && a.dialect != "gemma4" && a.dialect != "lfm2" &&
      a.dialect != "qwen4_moe" && a.dialect != "nanbeige" &&
      a.dialect != "inkling2" && a.dialect != "hy_v3" && a.dialect != "glimmer" && a.dialect != "nemochonk") {
    throw CliUsageError(
        "--dialect must be 'auto', 'qwen35', 'gemma4', 'lfm2', 'qwen4_moe', 'nanbeige', 'inkling2', 'hy_v3', 'glimmer' or 'nemochonk'");
  }
  // --layout: auto/five current layouts/nvfp4 alias; the retired mxfp4 / w4a8 names reach LayoutFromName for its own message.
  if (a.layout != "auto" && a.layout != "bf16" && a.layout != "w4a16" && a.layout != "w4a4" && a.layout != "trellis" && a.layout != "w8a16" &&
      a.layout != "mxfp8" && a.layout != "nvfp4" && a.layout != "mxfp4" && a.layout != "w4a8") {
    throw CliUsageError(
        "--layout must be 'auto', 'w4a16', 'bf16', 'trellis', 'w8a16', 'mxfp8' or 'nvfp4' (mxfp8/nvfp4: inkling2_loop only)");
  }
  if (a.layers == 0 || a.layers < -1) throw CliUsageError("--layers must be -1 (every layer) or > 0");
  if (!a.attn_fp8.empty() && a.attn_fp8 != "off" && a.attn_fp8 != "prefill" && a.attn_fp8 != "all") {
    throw CliUsageError("--attn-fp8 must be 'off', 'prefill', or 'all', got '" + a.attn_fp8 + "'");
  }
  if (!a.attn_fused_combine.empty() && a.attn_fused_combine != "off" &&
      a.attn_fused_combine != "prefill" && a.attn_fused_combine != "all") {
    throw CliUsageError("--attn-fused-combine must be 'off', 'prefill', or 'all', got '" + a.attn_fused_combine + "'");
  }
  if (a.top_k < 0) throw CliUsageError("--top-k must be >= 0");
  if (a.mtp < 0 || a.mtp > kMaxMtpDraftK) {
    throw CliUsageError("--mtp must be in [0, " + std::to_string(kMaxMtpDraftK) +
                         "] (Model::VerifyWindow batches mtp+1 candidates through a <=64-row "
                         "chunk)");
  }
  if (a.mtp_head_layout != "bf16" && a.mtp_head_layout != "layout") {
    throw CliUsageError("--mtp-head-layout must be 'bf16' or 'layout'");
  }
  if (a.mtp_draft_head != "reduced" && a.mtp_draft_head != "full") {
    throw CliUsageError("--mtp-draft-head must be 'reduced' or 'full'");
  }
  if (a.profile_token < 1) throw CliUsageError("--profile-token must be >= 1");
  if (a.embed_device_resident != "on" && a.embed_device_resident != "off") {
    throw CliUsageError("--embed-device-resident must be 'on' or 'off'");
  }
  if (a.vision != "auto" && a.vision != "on" && a.vision != "off") {
    throw CliUsageError("--vision must be 'auto', 'on' or 'off'");
  }
  // 1024 pixels is 2x2 patches, i.e. exactly one merged token -- the smallest image that produces
  // anything at all. Anything below that is a typo, not a policy.
  if (a.image_max_pixels != 0 && a.image_max_pixels < 1024) {
    throw CliUsageError("--image-max-pixels must be 0 (the checkpoint's own ceiling) or >= 1024");
  }
  if (a.profile && a.profile_prefill) {
    throw CliUsageError("--profile and --profile-prefill are mutually exclusive");
  }
  if (!a.dflash.empty() && a.mtp > 0) {
    throw CliUsageError("--dflash and --mtp are mutually exclusive (docs/dflash2.md: DFlash2 and "
                         "MTP are separate self-speculation families, not combinable)");
  }
  if (!a.dflash.empty() && (a.dflash_k < 1 || a.dflash_k > 15)) {
    throw CliUsageError("--dflash-k must be in [1, 15] (the drafter's block is 8 (Qwen3.8-27B) or 16 (Ornith, Gemma 4) wide: "
                         "anchor + up to block_size-1 drafted tokens; the model refuses a k above its drafter's block - 1)");
  }
  if (!a.dflash.empty() && a.tp == 2 && a.dflash_k > 7 && a.dialect != "nemochonk" &&
      a.dialect != "glimmer" && a.dialect != "auto") {
    throw CliUsageError("--tp 2 --dflash-k must be in [1, 7] (a tensor-parallel verify window is at most 8 rows, docs/tp.md N80)");
  }
  // Review finding (2026-09-21): DecodeStepProfiled/PrefillProfiled do not call
  // CaptureDflashLayerInput/DflashDraft::InjectFeatures, but both still advance Model::pos_ --
  // with --dflash attached this desyncs pos_ from DflashDraft::InjectedCount(), and the very next
  // real decode step throws "start_pos != InjectedCount()". Cheaper to reject the combination at
  // parse time (matches --profile's existing "standalone diagnostic" framing) than to thread
  // capture+inject into both profiled loops for a diagnostic that already doesn't measure the
  // --mtp path's own drafter cost either.
  if (!a.dflash.empty() && (a.profile || a.profile_prefill)) {
    throw CliUsageError("--profile/--profile-prefill and --dflash are mutually exclusive "
                         "(the profiled step/chunk loops do not feed the DFlash2 drafter, which "
                         "would desync Model::pos_ from the drafter's own injected-row count)");
  }
  // ---- tensor parallel (docs/tp.md 9.1) --------------------------------------------------------
  if (a.tp != 1 && a.tp != 2) throw CliUsageError("--tp must be 1 or 2");
  if (a.tp == 1 && a.tp_options_given) {
    throw CliUsageError("--tp-mode/--tp-devices/--tp-rank/--tp-ar-*/--tp-submit-layers/--tp-max-inflight need --tp 2");
  }
  if (a.tp == 2) {
    if (a.tp_mode != "real" && a.tp_mode != "emulate" && a.tp_mode != "noop") {
      throw CliUsageError("--tp-mode must be 'real', 'emulate' or 'noop'");
    }
    if (tp_rank_given && a.tp_mode != "noop") throw CliUsageError("--tp-rank needs --tp-mode noop");
    if (a.tp_rank < 0 || a.tp_rank > 1) throw CliUsageError("--tp-rank must be 0 or 1");
    if (a.tp_ar_timeout_ms < 10 || a.tp_ar_timeout_ms > 1500) {
      throw CliUsageError("--tp-ar-timeout-ms must be in [10, 1500] (the Windows TDR limit is 2 s)");
    }
    if (a.tp_ar_nb < 1 || a.tp_ar_nb > 64 || a.tp_ar_nb_large < 1 || a.tp_ar_nb_large > 64) {
      throw CliUsageError("--tp-ar-nb and --tp-ar-nb-large must be in [1, 64]");
    }
    // -1 is the "not given" marker, so a GIVEN value is checked against [0, 64] including its sign.
    if ((tp_submit_given && (a.tp_submit_layers < 0 || a.tp_submit_layers > 64)) ||
        (tp_inflight_given && (a.tp_max_inflight < 0 || a.tp_max_inflight > 64))) {
      throw CliUsageError("--tp-submit-layers and --tp-max-inflight must be in [0, 64]");
    }
    if (a.mtp > kMaxMtpDraftKTp) {
      throw CliUsageError("--mtp must be in [0, " + std::to_string(kMaxMtpDraftKTp) +
                           "] with --tp 2 (a verify window is not split into device-0 submission units, "
                           "so it stays at most 8 rows; docs/tp.md Appendix B N80)");
    }
    // Permanent in v1 (docs/tp.md 1.2): profiling under tensor parallelism. (--mtp, --dflash,
    // --vision on and --image run under --tp 2 as of docs/tp.md P5.)
    if (a.profile || a.profile_prefill) {
      throw CliUsageError("--profile/--profile-prefill are not supported with --tp 2 (docs/tp.md 1.2)");
    }
  }
  // ---- pipeline-parallel prefill (docs/pp-prefill.md Phase 2) -----------------------------------
  if (a.pp != -1 && a.pp != 1 && a.pp != 2) throw CliUsageError("--pp must be 1 or 2");
  if (a.pp != 2 && a.pp_options_given) {
    throw CliUsageError("--pp-devices/--pp-split/--pp-min-rows/--pp-verify/--pp-submit-layers/--pp-max-inflight need --pp 2");
  }
  if (a.hybrid_options_given && !(a.pp == 2 && a.tp == 2)) {
    throw CliUsageError("--hybrid/--hybrid-ctx/--hybrid-reserve-gib need --tp 2 --pp 2 (the hybrid serving mode, docs/pp-tp2-hybrid.md)");
  }
  if (a.pp == 2) {
    // --tp 2 --pp 2 is the hybrid serving mode: the stages sit next to the two TP ranks, one per GPU.
    if (a.tp == 2 && a.hybrid != 0 && a.tp_mode != "real") {
      throw CliUsageError("--tp 2 --pp 2 (the hybrid serving mode) needs --tp-mode real; add --hybrid off to run --tp-mode " + a.tp_mode + " without it");
    }
    // The decode stage is TP rank 0's card and the front stage rank 1's, so an explicit --pp-devices B,A must name the --tp-devices pair
    // (TpModel::Load re-checks the defaults and R4DX_PP_DEVICES).
    if (a.tp == 2 && a.hybrid != 0 && a.pp_devices.size() == 2 && a.tp_devices.size() == 2 && a.pp_devices != a.tp_devices) {
      throw CliUsageError("--tp 2 --pp 2: --pp-devices must equal --tp-devices (stage B = TP rank 0's card, stage A = rank 1's)");
    }
    if (pp_split_given && a.pp_split < 1) throw CliUsageError("--pp-split must be 'auto' or >= 1");
    if (pp_min_rows_given && a.pp_min_rows < 1) throw CliUsageError("--pp-min-rows must be >= 1");
    if ((pp_submit_given && (a.pp_submit_layers < 0 || a.pp_submit_layers > 64)) ||
        (pp_inflight_given && (a.pp_max_inflight < 0 || a.pp_max_inflight > 64))) {
      throw CliUsageError("--pp-submit-layers and --pp-max-inflight must be in [0, 64]");
    }
  }
  return a;
}

}  // namespace r4dx::cli

