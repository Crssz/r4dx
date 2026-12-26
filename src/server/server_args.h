// r4dx::server::ServerArgs / ParseArgs -- argument parsing for r4dx-server, split into its own
// header (out of main.cpp) purely so tests/server/test_server_args.cpp can exercise it without
// linking a HIP-dependent executable, mirroring src/cli/cli_args.h's own rationale exactly.
// Header-only: a couple dozen lines of string parsing, not worth a .cpp.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "dialect.h"  // QwenDefaultTokenizerDir

namespace r4dx::server {

// See src/cli/cli_args.h's kMaxMtpDraftK for the derivation (Model::VerifyWindow requires
// mtp+1 candidates to fit in a <=64-row chunk) -- duplicated here rather than shared because
// these two headers are already a deliberate, documented duplication of every other --mtp* flag.
inline constexpr int64_t kMaxMtpDraftK = 63;
// ... and 7 under --tp 2: src/cli/cli_args.h's kMaxMtpDraftKTp (docs/tp.md Appendix B N80).
inline constexpr int64_t kMaxMtpDraftKTp = 7;
// r4dx::model::batch::kMaxSlots (src/model/batch_plan.h): the most batch slots one server can hold.
inline constexpr int kMaxBatchSlots = 16;

struct ServerArgs {
  std::string model_path;
  std::string layout = "bf16";
  // --layout given on the command line (a qwen4_moe trellis container otherwise defaults to trellis, docs/qwen4moe.md).
  bool layout_given = false;
  // Same default as src/cli/cli_args.h: the Huihui abliterated checkpoint dir, whose four tokenizer /
  // chat-template files are byte-identical to the base Qwen3.8-27B's.
  std::string tokenizer_dir = QwenDefaultTokenizerDir();  // dialect.h
  // True iff --tokenizer-dir was given. When it was not, main.cpp hands Engine an EMPTY tokenizer_dir
  // and the engine resolves the default from the dialect (docs/gemma4-plan.md 5.3): Gemma's assembled
  // tokenizer dir, or the Qwen default above (unchanged).
  bool tokenizer_dir_given = false;
  // --dialect {auto|qwen35|gemma4|lfm2|qwen4_moe} (docs/gemma4-plan.md 5.3, task M1-14): the per-family text surface
  // (reasoning markers, tool-call syntax, EOS list, BOS on raw prompts). auto reads the tokenizer
  // dir (tokenizer_config.json / vocab), then cross-checks the loaded model's architecture.
  std::string dialect = "auto";
  std::string host = "127.0.0.1";
  int port = 8080;
  // docs/r9700.md R13 (2026-09-20, measured): raised from 131072 -- the checkpoint's own
  // config.json declares max_position_embeddings=262144 (rope_type "default", no scaling needed),
  // and real hardware measurement shows the full 262144-token KV+GDN allocation still leaves
  // 21-24% of the card's VRAM free (see src/cli/cli_args.h's matching comment and docs/r9700.md's
  // R13/Q17 entries for the full measurement).
  int64_t max_ctx = 262144;
  // True iff --max-ctx was given. A Gemma container's default is the checkpoint's own
  // max_position_embeddings (131072, docs/gemma4-plan.md 9.1) via GemmaConfig::ResolveMaxCtx -- the 262144
  // above stays the Qwen default, untouched.
  bool max_ctx_given = false;
  // --extended-ctx: the opt-in for a Gemma context above the checkpoint's 131072 (up to 262144): with no
  // --max-ctx it selects 262144, with one it allows a value above 131072. No effect on Qwen.
  bool extended_ctx = false;
  // -1 (default): load every layer Config().num_hidden_layers declares (the real 64-layer
  // container). >=0: load only the first N layers -- required for a smaller test container that
  // physically carries fewer layers than its (verbatim-copied) config.json declares, e.g.
  // <R4DX_MODELS_ROOT>\r4dx\qwen38-27b-l4-bf16.r4dx (root default E:\models) (mirrors r4dx-convert's own --layers N and
  // r4dx::model::ModelOptions::layer_limit; see tools/server/smoke.ps1).
  int64_t layers = -1;
  int64_t max_tokens_default = 128;
  int max_queue = 16;
  bool think = false;

  // Sampling defaults applied whenever a request omits the corresponding field.
  float default_temperature = 1.0f;
  float default_top_p = 1.0f;
  int default_top_k = 0;
  float default_min_p = 0.0f;
  float default_repetition_penalty = 1.0f;
  // True iff the matching --default-* flag was given. A dialect with its own generation_config defaults (LFM2:
  // temperature 0.1, top_k 50, repetition_penalty 1.05) fills in only the fields the operator left alone; the
  // Qwen/Gemma dialects have none, so for them these are never read and the values above apply as before.
  bool default_temperature_given = false;
  bool default_top_p_given = false;
  bool default_top_k_given = false;
  bool default_min_p_given = false;
  bool default_repetition_penalty_given = false;

  std::string log_level = "info";  // one of debug|info|warn|error
  // --request-log <path> (docs/server.md "Request log"): empty (default) = off, no file is touched.
  // Otherwise the JSON Lines file every completed request is appended to. Only the path is parsed
  // here (this header stays filesystem-free); main.cpp opens it and exits non-zero when it cannot.
  std::string request_log;
  // --request-log-tokens (docs/server.md "Request log" > "Token capture"): also write each request's
  // prompt and generated token ids and its per-round speculative acceptance into the request log, for
  // offline speculation simulation. Off by default; needs --request-log (checked below). The file then
  // holds the user's prompts in token form: keep it local.
  bool request_log_tokens = false;

  // MTP self-speculative decode (docs/mtp.md), same semantics/default as src/cli/cli_args.h's
  // --mtp: 0 (disabled) unless the loaded --model container was converted with --mtp on. Used by
  // every request once the server is started with --mtp N>0 against an MTP container
  // (Engine::RunRequest's use_mtp = model_->MtpEnabled(), no longer gated on the request's own
  // temperature as of Milestone 6 stage S3, docs/sampling.md section 12/docs/server.md): a
  // request's OWN sampling.temperature<=0 picks Model::DecodeStepMtpGreedy (byte-identical to
  // pre-S3), temperature>0 picks Model::DecodeStepMtpSampled (sample-and-match rejection
  // sampling against the request's own distribution).
  int64_t mtp = 0;
  // MTP head layout (docs/mtp.md "MTP head layout"), same flag/semantics/default as
  // src/cli/cli_args.h's --mtp-head-layout: "layout" (default, measured faster in 23/24 K x layout
  // configurations with no acceptance-rate cost) loads the MTP head's four quantized linears
  // (mtp.attn.qg/o, mtp.mlp.gate_up/down) in the same layout as --layout; "bf16" forces the
  // exact-arithmetic head instead (~0.5 GB extra VRAM). No effect when --mtp is 0 or the container
  // has no mtp.* weights. Was previously CLI-only (docs/status.md Known-gaps: "no server-side
  // flag") -- every server Model used the measured-default layout-matched head unconditionally;
  // added here purely as a passthrough so a server operator can force bf16 too, without changing
  // the measured default.
  std::string mtp_head_layout = "layout";
  // Reduced-vocab draft head (docs/r9700.md R9), same flag/semantics/default as
  // src/cli/cli_args.h's --mtp-draft-head: "reduced" uses the container's OPTIONAL
  // mtp.draft_head.* tensors to speed up drafting when present, "full" (default, flipped
  // 2026-09-20 per Milestone 5 B2 item 8; see src/cli/cli_args.h's own comment for the full
  // measurement -- matched K=3 real-hardware re-measurement: full head 68.20/68.64 tok/s (46.3%
  // acceptance) vs reduced head 53.59/54.17 tok/s (20.9% acceptance), byte-identical output)
  // forces the exact pre-R9 full-vocab draft head.
  // Verification always stays full-vocab regardless of this flag (see model.h's
  // ModelOptions::mtp_draft_reduced_vocab / MtpHead::Draft's own doc comments), so it can only
  // affect drafting speed/acceptance, never generated output. No effect when --mtp is 0, the
  // container has no mtp.* weights, or (silently, "reduced" only) no draft_head.* tensors.
  std::string mtp_draft_head = "full";
  // Device-resident embedding gather (src/model/model.h's ModelOptions::embed_device_resident) --
  // same escape hatch and default as src/cli/cli_args.h's --embed-device-resident (review finding,
  // 2026-09-20: ModelOptions' own doc comment promised this flag before either binary actually had
  // it). "off" forces the host-gather path instead of mirroring text.embed_tokens into VRAM.
  std::string embed_device_resident = "on";
  // Prompt checkpoint (docs/server.md "Prefix cache"; r4dx::model::ModelOptions::prompt_checkpoint):
  // "on" (default) saves the GDN state at the end of every prompt, so a follow-up whose replayed
  // reply does not re-tokenize to the generated tokens still reuses the prompt before it instead of
  // re-prefilling the whole conversation. "off" reclaims its VRAM (~150 MiB on the 27B).
  std::string prompt_checkpoint = "on";
  // DFlash2 self-speculative decode (docs/dflash2.md, stage S3), same flag/semantics/default as
  // src/cli/cli_args.h's --dflash/--dflash-k/--dflash-p-min/--dflash-n-min: empty (default)
  // disables it; mutually exclusive with --mtp > 0 (checked below -- Model::Load re-checks it too).
  std::string dflash;
  int64_t dflash_k = 7;
  float dflash_p_min = 0.0f;
  int64_t dflash_n_min = 0;
  // Vision tower (docs/vision.md "Load policy") -- same three values, same default and the same
  // meaning as src/cli/cli_args.h's --vision: "auto" loads the container's vision.* weights iff it
  // has them, "on" fails the load when it does not, "off" never loads them.
  std::string vision = "auto";
  // Per-image pixel cap (docs/vision.md "Large images") -- same default and meaning as
  // src/cli/cli_args.h's --image-max-pixels: an image above this is DOWNSIZED via the reference's
  // own smart_resize rule rather than rejected. 0 means the checkpoint's own 16777216 ceiling.
  int64_t image_max_pixels = 1048576;
  // Gemma 4 (docs/gemma4-plan.md M2): soft tokens per image, 70 | 140 | 280. Ignored for Qwen.
  int64_t image_soft_tokens = 280;

  // ---- tensor parallel (docs/tp.md 9.1) -----------------------------------------------------------
  // The same flags, defaults, ranges and usage errors as src/cli/cli_args.h's --tp* (the two headers
  // are the documented duplication above; tests/server/test_server_args.cpp's TestTpFlags mirrors
  // tests/cli/test_args.cpp's). --tp 1 (default) is today's single-device server and allows no other
  // --tp-* flag; --tp 2 runs r4dx::model::TpModel (real mode: both GPUs, HIP_VISIBLE_DEVICES unset --
  // rank 0 = device 1, rank 1 = device 0).
  int tp = 1;
  std::string tp_mode = "real";  // real|emulate|noop
  std::vector<int> tp_devices;   // --tp-devices a[,b]; empty = auto (docs/tp.md 9.2)
  int tp_rank = 0;               // --tp-rank r: noop only
  int tp_ar_timeout_ms = 500;    // [10, 1500]
  int tp_ar_nb = 4;              // [1, 64]
  int tp_ar_nb_large = 4;        // [1, 64]
  // --tp-submit-layers N / --tp-max-inflight K (docs/tp.md Appendix B N57, N64), both [0, 64];
  // -1 = not given: keep r4dx::model::TpOptions' own default (this header stays HIP-free).
  int tp_submit_layers = -1;
  int tp_max_inflight = -1;
  bool tp_options_given = false;  // any --tp-* flag other than --tp itself (refused at --tp 1)

  // ---- pipeline-parallel prefill (docs/pp-prefill.md Phase 2): src/cli/cli_args.h's --pp* ---------------------
  // --pp 2 (or R4DX_PP=1 when --pp is not given: -1) runs prompt prefill as a two-stage pipeline across both GPUs
  // (both cards visible: HIP_VISIBLE_DEVICES unset), decode unchanged on the headless card. 1 forces it off. With --tp 2 it is the
  // HYBRID serving mode (docs/pp-tp2-hybrid.md; --tp-mode real; --hybrid off turns it back into plain --tp 2).
  int pp = -1;
  // ---- hybrid mode (--tp 2 --pp 2): src/cli/cli_args.h's --hybrid* (--pp-min-rows defaults to 1024 there)
  int hybrid = -1;                  // --hybrid {on|off}; -1 follows R4DX_HYBRID (unset = on)
  int64_t hybrid_ctx = 0;           // --hybrid-ctx N|auto (0 = auto)
  double hybrid_reserve_gib = -1.0;  // --hybrid-reserve-gib X (< 0 = built-in)
  bool hybrid_options_given = false;
  std::vector<int> pp_devices;  // --pp-devices B,A (HIP ordinals: stage B = decode card, stage A); empty = auto
  int pp_split = 0;           // auto: 29, 30 with --dflash
  int pp_min_rows = -1;       // default 1024
  bool pp_verify = false;
  int pp_submit_layers = -1;  // default 32
  int pp_max_inflight = -1;   // default 1
  bool pp_options_given = false;

  // ---- batched decode (docs/batch-decode.md) -------------------------------------------------------------------
  // --batch N: serve up to N requests at once, one decode forward pass per token for all of them (continuous batching with
  // serialized prefill). 0 (default) is the one-request-at-a-time server, byte for byte. N in [2, 16] needs a plain Model (no
  // --mtp, no --dflash), turns the prompt checkpoint and cross-request prefix reuse off (every request prefills on its own and
  // owns a slot), and works with --tp 2 and the hybrid --tp 2 --pp 2 (decode of the slots runs as TP=2 after the pipelined
  // prefill). --batch-ctx N: tokens one slot holds (a multiple of 16; default 32768): a longer prompt is refused with a 400;
  // the slots cost N x batch-ctx x 32 KiB of VRAM at --tp 1, half of that per rank at --tp 2.
  int batch = 0;
  int64_t batch_ctx = 32768;
  bool batch_ctx_given = false;
  // ---- attention kernel mode controls --------------------------------------------------------------
  // Empty = unset (falls back to R4DX_ATTN_FP8 / R4DX_ATTN_FUSED_COMBINE, or libr4d defaults).
  std::string attn_fp8;
  std::string attn_fused_combine;
};

// Thrown for a malformed/incomplete argument list -- ParseArgs never calls std::exit() itself, so
// it is safely unit-testable (tests/server/test_server_args.cpp) as well as callable from main()
// (which catches this and exits(2) with usage text).
struct ServerUsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline std::string ServerUsageText(const char* argv0) {
  return std::string("usage: ") + argv0 +
         " --model <container.r4dx> [--layout {auto|bf16|w4a16|trellis|w8a16|mxfp8|nvfp4}] "
         "[--tokenizer-dir <dir>] [--dialect {auto|qwen35|gemma4|lfm2|qwen4_moe|nanbeige|inkling2|hy_v3|glimmer|nemochonk}] [--host <addr>] [--port N] "
         "[--max-ctx N] [--extended-ctx] "
         "[--max-tokens-default N] [--max-queue N] [--think {on|off}] [--layers N] "
         "[--default-temperature F] [--default-top-p F] [--default-top-k N] "
         "[--default-min-p F] [--default-repetition-penalty F] [--log-level {debug|info|warn|error}] [--mtp N] "
         "[--mtp-head-layout {bf16|layout}] [--mtp-draft-head {reduced|full}] "
         "[--embed-device-resident {on|off}] [--prompt-checkpoint {on|off}] "
         "[--dflash <draft.r4dx>] [--dflash-k N] "
         "[--dflash-p-min F] [--dflash-n-min N] [--vision {auto|on|off}] "
         "[--image-max-pixels N] [--image-soft-tokens {70|140|280}] [--request-log <path>] "
         "[--request-log-tokens] [--tp {1|2}] [--tp-mode {real|emulate|noop}] [--tp-devices a[,b]] [--tp-rank r] "
         "[--tp-ar-timeout-ms N] [--tp-ar-nb N] [--tp-ar-nb-large N] [--tp-submit-layers N] "
         "[--tp-max-inflight K] [--pp {1|2}] [--pp-devices B,A] [--pp-split N|auto] [--pp-min-rows N] [--pp-verify] "
         "[--pp-submit-layers N] [--pp-max-inflight K] [--hybrid {on|off}] [--hybrid-ctx N|auto] [--hybrid-reserve-gib X] "
         "[--batch N] [--batch-ctx N] [--attn-fp8 {off|prefill|all}] [--attn-fused-combine {off|prefill|all}]";
}

inline std::string NextServerArg(int argc, char** argv, int& i, const char* flag) {
  if (i + 1 >= argc) throw ServerUsageError(std::string(flag) + " requires a value");
  return argv[++i];
}

// src/cli/cli_args.h's ParseTpDevices, throwing ServerUsageError: "auto" (or "") -> empty
// (docs/tp.md 9.2 auto); "a" or "a,b" -> the ordinals.
inline std::vector<int> ParseServerTpDevices(const std::string& value) {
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
      throw ServerUsageError("--tp-devices expects 'auto' or 'a[,b]' (HIP ordinals), got '" + value + "'");
    }
    if (d < 0) throw ServerUsageError("--tp-devices ordinals must be >= 0, got '" + value + "'");
    out.push_back(d);
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (out.size() > 2) throw ServerUsageError("--tp-devices takes at most two ordinals (rank 0, rank 1)");
  return out;
}

// src/cli/cli_args.h's ParsePpDevices, throwing ServerUsageError: "auto" (or "") -> empty; "B,A" -> two different ordinals.
inline std::vector<int> ParseServerPpDevices(const std::string& value) {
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
      throw ServerUsageError("--pp-devices expects 'auto' or 'B,A' (two HIP ordinals: stage B = decode card, stage A), got '" +
                             value + "'");
    }
    if (d < 0) throw ServerUsageError("--pp-devices ordinals must be >= 0, got '" + value + "'");
    out.push_back(d);
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (out.size() != 2) throw ServerUsageError("--pp-devices takes exactly two ordinals (stage B, stage A), got '" + value + "'");
  if (out[0] == out[1]) throw ServerUsageError("--pp-devices needs two different ordinals, got '" + value + "'");
  return out;
}

// Same rationale as src/cli/cli_args.h's ParseNumber: std::stoll/stof throw std::invalid_argument/
// std::out_of_range, not ServerUsageError, so an unparseable value must be converted here rather
// than escaping uncaught past main()'s ServerUsageError handler.
template <typename T, typename ParseFn>
T ParseServerNumber(const std::string& flag, const std::string& value, ParseFn parse) {
  try {
    return parse(value);
  } catch (const std::invalid_argument&) {
    throw ServerUsageError(flag + " expects a number, got '" + value + "'");
  } catch (const std::out_of_range&) {
    throw ServerUsageError(flag + " value out of range: '" + value + "'");
  }
}

inline int64_t ServerParseI64(const std::string& flag, const std::string& value) {
  return ParseServerNumber<int64_t>(flag, value, [](const std::string& v) { return std::stoll(v); });
}
inline int ServerParseInt(const std::string& flag, const std::string& value) {
  return ParseServerNumber<int>(flag, value, [](const std::string& v) { return std::stoi(v); });
}
inline float ServerParseFloat(const std::string& flag, const std::string& value) {
  return ParseServerNumber<float>(flag, value, [](const std::string& v) { return std::stof(v); });
}

inline ServerArgs ParseServerArgs(int argc, char** argv) {
  ServerArgs a;
  bool tp_rank_given = false;
  bool tp_submit_given = false, tp_inflight_given = false;
  bool pp_split_given = false, pp_min_rows_given = false, pp_submit_given = false, pp_inflight_given = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model") a.model_path = NextServerArg(argc, argv, i, "--model");
    else if (arg == "--layout") { a.layout = NextServerArg(argc, argv, i, "--layout"); a.layout_given = true; }
    else if (arg == "--tokenizer-dir") { a.tokenizer_dir = NextServerArg(argc, argv, i, "--tokenizer-dir"); a.tokenizer_dir_given = true; }
    else if (arg == "--dialect") a.dialect = NextServerArg(argc, argv, i, "--dialect");
    else if (arg == "--extended-ctx") a.extended_ctx = true;
    else if (arg == "--host") a.host = NextServerArg(argc, argv, i, "--host");
    else if (arg == "--port") a.port = ServerParseInt("--port", NextServerArg(argc, argv, i, "--port"));
    else if (arg == "--max-ctx") { a.max_ctx = ServerParseI64("--max-ctx", NextServerArg(argc, argv, i, "--max-ctx")); a.max_ctx_given = true; }
    else if (arg == "--max-tokens-default") a.max_tokens_default = ServerParseI64("--max-tokens-default", NextServerArg(argc, argv, i, "--max-tokens-default"));
    else if (arg == "--max-queue") a.max_queue = ServerParseInt("--max-queue", NextServerArg(argc, argv, i, "--max-queue"));
    else if (arg == "--layers") a.layers = ServerParseI64("--layers", NextServerArg(argc, argv, i, "--layers"));
    else if (arg == "--think") a.think = NextServerArg(argc, argv, i, "--think") == "on";
    else if (arg == "--default-temperature") { a.default_temperature = ServerParseFloat("--default-temperature", NextServerArg(argc, argv, i, "--default-temperature")); a.default_temperature_given = true; }
    else if (arg == "--default-top-p") { a.default_top_p = ServerParseFloat("--default-top-p", NextServerArg(argc, argv, i, "--default-top-p")); a.default_top_p_given = true; }
    else if (arg == "--default-top-k") { a.default_top_k = ServerParseInt("--default-top-k", NextServerArg(argc, argv, i, "--default-top-k")); a.default_top_k_given = true; }
    else if (arg == "--default-min-p") { a.default_min_p = ServerParseFloat("--default-min-p", NextServerArg(argc, argv, i, "--default-min-p")); a.default_min_p_given = true; }
    else if (arg == "--default-repetition-penalty") { a.default_repetition_penalty = ServerParseFloat("--default-repetition-penalty", NextServerArg(argc, argv, i, "--default-repetition-penalty")); a.default_repetition_penalty_given = true; }
    else if (arg == "--log-level") a.log_level = NextServerArg(argc, argv, i, "--log-level");
    else if (arg == "--request-log") {
      a.request_log = NextServerArg(argc, argv, i, "--request-log");
      // Given but empty is a mistake, not "off": off is omitting the flag.
      if (a.request_log.empty()) throw ServerUsageError("--request-log requires a non-empty path (omit the flag to keep the log off)");
    }
    else if (arg == "--request-log-tokens") a.request_log_tokens = true;
    else if (arg == "--mtp") a.mtp = ServerParseI64("--mtp", NextServerArg(argc, argv, i, "--mtp"));
    else if (arg == "--mtp-head-layout") a.mtp_head_layout = NextServerArg(argc, argv, i, "--mtp-head-layout");
    else if (arg == "--mtp-draft-head") a.mtp_draft_head = NextServerArg(argc, argv, i, "--mtp-draft-head");
    else if (arg == "--embed-device-resident") a.embed_device_resident = NextServerArg(argc, argv, i, "--embed-device-resident");
    else if (arg == "--prompt-checkpoint") a.prompt_checkpoint = NextServerArg(argc, argv, i, "--prompt-checkpoint");
    else if (arg == "--dflash") a.dflash = NextServerArg(argc, argv, i, "--dflash");
    else if (arg == "--dflash-k") a.dflash_k = ServerParseI64("--dflash-k", NextServerArg(argc, argv, i, "--dflash-k"));
    else if (arg == "--dflash-p-min") a.dflash_p_min = ServerParseFloat("--dflash-p-min", NextServerArg(argc, argv, i, "--dflash-p-min"));
    else if (arg == "--dflash-n-min") a.dflash_n_min = ServerParseI64("--dflash-n-min", NextServerArg(argc, argv, i, "--dflash-n-min"));
    else if (arg == "--vision") a.vision = NextServerArg(argc, argv, i, "--vision");
    else if (arg == "--image-max-pixels") a.image_max_pixels = ServerParseI64("--image-max-pixels", NextServerArg(argc, argv, i, "--image-max-pixels"));
    else if (arg == "--image-soft-tokens") a.image_soft_tokens = ServerParseI64("--image-soft-tokens", NextServerArg(argc, argv, i, "--image-soft-tokens"));
    else if (arg == "--tp") a.tp = ServerParseInt("--tp", NextServerArg(argc, argv, i, "--tp"));
    else if (arg == "--tp-mode") { a.tp_mode = NextServerArg(argc, argv, i, "--tp-mode"); a.tp_options_given = true; }
    else if (arg == "--tp-devices") { a.tp_devices = ParseServerTpDevices(NextServerArg(argc, argv, i, "--tp-devices")); a.tp_options_given = true; }
    else if (arg == "--tp-rank") { a.tp_rank = ServerParseInt("--tp-rank", NextServerArg(argc, argv, i, "--tp-rank")); a.tp_options_given = true; tp_rank_given = true; }
    else if (arg == "--tp-ar-timeout-ms") { a.tp_ar_timeout_ms = ServerParseInt("--tp-ar-timeout-ms", NextServerArg(argc, argv, i, "--tp-ar-timeout-ms")); a.tp_options_given = true; }
    else if (arg == "--tp-ar-nb") { a.tp_ar_nb = ServerParseInt("--tp-ar-nb", NextServerArg(argc, argv, i, "--tp-ar-nb")); a.tp_options_given = true; }
    else if (arg == "--tp-ar-nb-large") { a.tp_ar_nb_large = ServerParseInt("--tp-ar-nb-large", NextServerArg(argc, argv, i, "--tp-ar-nb-large")); a.tp_options_given = true; }
    else if (arg == "--tp-submit-layers") { a.tp_submit_layers = ServerParseInt("--tp-submit-layers", NextServerArg(argc, argv, i, "--tp-submit-layers")); a.tp_options_given = true; tp_submit_given = true; }
    else if (arg == "--tp-max-inflight") { a.tp_max_inflight = ServerParseInt("--tp-max-inflight", NextServerArg(argc, argv, i, "--tp-max-inflight")); a.tp_options_given = true; tp_inflight_given = true; }
    else if (arg == "--pp") a.pp = ServerParseInt("--pp", NextServerArg(argc, argv, i, "--pp"));
    else if (arg == "--pp-devices") { a.pp_devices = ParseServerPpDevices(NextServerArg(argc, argv, i, "--pp-devices")); a.pp_options_given = true; }
    else if (arg == "--pp-split") {
      const std::string v = NextServerArg(argc, argv, i, "--pp-split");
      a.pp_split = v == "auto" ? 0 : ServerParseInt("--pp-split", v);
      a.pp_options_given = true;
      pp_split_given = v != "auto";
    }
    else if (arg == "--pp-min-rows") { a.pp_min_rows = ServerParseInt("--pp-min-rows", NextServerArg(argc, argv, i, "--pp-min-rows")); a.pp_options_given = true; pp_min_rows_given = true; }
    else if (arg == "--pp-verify") { a.pp_verify = true; a.pp_options_given = true; }
    else if (arg == "--pp-submit-layers") { a.pp_submit_layers = ServerParseInt("--pp-submit-layers", NextServerArg(argc, argv, i, "--pp-submit-layers")); a.pp_options_given = true; pp_submit_given = true; }
    else if (arg == "--pp-max-inflight") { a.pp_max_inflight = ServerParseInt("--pp-max-inflight", NextServerArg(argc, argv, i, "--pp-max-inflight")); a.pp_options_given = true; pp_inflight_given = true; }
    else if (arg == "--hybrid") {
      const std::string v = NextServerArg(argc, argv, i, "--hybrid");
      if (v != "on" && v != "off") throw ServerUsageError("--hybrid expects on or off, got '" + v + "'");
      a.hybrid = v == "on" ? 1 : 0;
      a.hybrid_options_given = true;
    }
    else if (arg == "--hybrid-ctx") {
      const std::string v = NextServerArg(argc, argv, i, "--hybrid-ctx");
      a.hybrid_ctx = v == "auto" ? 0 : ServerParseI64("--hybrid-ctx", v);
      if (v != "auto" && a.hybrid_ctx < 1) throw ServerUsageError("--hybrid-ctx must be 'auto' or >= 1 tokens");
      a.hybrid_options_given = true;
    }
    else if (arg == "--hybrid-reserve-gib") {
      a.hybrid_reserve_gib = static_cast<double>(ServerParseFloat("--hybrid-reserve-gib", NextServerArg(argc, argv, i, "--hybrid-reserve-gib")));
      if (!(a.hybrid_reserve_gib >= 0.0) || a.hybrid_reserve_gib > 24.0) throw ServerUsageError("--hybrid-reserve-gib must be in [0, 24]");
      a.hybrid_options_given = true;
    }
    else if (arg == "--batch") a.batch = ServerParseInt("--batch", NextServerArg(argc, argv, i, "--batch"));
    else if (arg == "--batch-ctx") { a.batch_ctx = ServerParseI64("--batch-ctx", NextServerArg(argc, argv, i, "--batch-ctx")); a.batch_ctx_given = true; }
    else if (arg == "--attn-fp8") a.attn_fp8 = NextServerArg(argc, argv, i, "--attn-fp8");
    else if (arg == "--attn-fused-combine") a.attn_fused_combine = NextServerArg(argc, argv, i, "--attn-fused-combine");
    else if (arg == "--help" || arg == "-h") throw ServerUsageError("help requested");
    else throw ServerUsageError("unrecognized argument: " + arg);
  }
  if (a.model_path.empty()) throw ServerUsageError("--model is required");
  if (a.port <= 0 || a.port > 65535) throw ServerUsageError("--port must be in 1..65535");
  if (a.max_ctx <= 0) throw ServerUsageError("--max-ctx must be > 0");
  if (a.dialect != "auto" && a.dialect != "qwen35" && a.dialect != "gemma4" && a.dialect != "lfm2" &&
      a.dialect != "qwen4_moe" && a.dialect != "nanbeige" &&
      a.dialect != "inkling2" && a.dialect != "hy_v3" && a.dialect != "glimmer" && a.dialect != "nemochonk") {
    throw ServerUsageError(
        "--dialect must be 'auto', 'qwen35', 'gemma4', 'lfm2', 'qwen4_moe', 'nanbeige', 'inkling2', 'hy_v3', 'glimmer' or 'nemochonk'");
  }
  // --layout: auto/five current layouts/nvfp4 alias; the retired mxfp4 / w4a8 names reach LayoutFromName for its own message.
  if (a.layout != "auto" && a.layout != "bf16" && a.layout != "w4a16" && a.layout != "w4a4" && a.layout != "trellis" && a.layout != "w8a16" &&
      a.layout != "mxfp8" && a.layout != "nvfp4" && a.layout != "mxfp4" && a.layout != "w4a8") {
    throw ServerUsageError(
        "--layout must be 'auto', 'w4a16', 'bf16', 'trellis', 'w8a16', 'mxfp8' or 'nvfp4' (mxfp8/nvfp4: inkling2_loop only)");
  }
  if (a.request_log_tokens && a.request_log.empty()) {
    throw ServerUsageError("--request-log-tokens needs --request-log <path> (it adds fields to that file)");
  }
  if (a.max_tokens_default < 0) throw ServerUsageError("--max-tokens-default must be >= 0");
  if (a.max_queue <= 0) throw ServerUsageError("--max-queue must be > 0");
  if (a.layers < -1) throw ServerUsageError("--layers must be >= 0 (or omitted for the full model)");
  if (!a.attn_fp8.empty() && a.attn_fp8 != "off" && a.attn_fp8 != "prefill" && a.attn_fp8 != "all") {
    throw ServerUsageError("--attn-fp8 must be 'off', 'prefill', or 'all', got '" + a.attn_fp8 + "'");
  }
  if (!a.attn_fused_combine.empty() && a.attn_fused_combine != "off" &&
      a.attn_fused_combine != "prefill" && a.attn_fused_combine != "all") {
    throw ServerUsageError("--attn-fused-combine must be 'off', 'prefill', or 'all', got '" + a.attn_fused_combine + "'");
  }
  if (a.default_top_p < 0.0f || a.default_top_p > 1.0f) throw ServerUsageError("--default-top-p must be in [0, 1]");
  if (a.default_min_p < 0.0f || a.default_min_p > 1.0f) throw ServerUsageError("--default-min-p must be in [0, 1]");
  if (a.default_top_k < 0) throw ServerUsageError("--default-top-k must be >= 0");
  if (!(a.default_repetition_penalty > 0.0f)) throw ServerUsageError("--default-repetition-penalty must be > 0");
  if (a.log_level != "debug" && a.log_level != "info" && a.log_level != "warn" && a.log_level != "error") {
    throw ServerUsageError("--log-level must be one of debug|info|warn|error");
  }
  if (a.mtp < 0 || a.mtp > kMaxMtpDraftK) {
    throw ServerUsageError("--mtp must be in [0, " + std::to_string(kMaxMtpDraftK) +
                            "] (Model::VerifyWindow batches mtp+1 candidates through a <=64-row "
                            "chunk)");
  }
  if (a.mtp_head_layout != "bf16" && a.mtp_head_layout != "layout") {
    throw ServerUsageError("--mtp-head-layout must be 'bf16' or 'layout'");
  }
  if (a.mtp_draft_head != "reduced" && a.mtp_draft_head != "full") {
    throw ServerUsageError("--mtp-draft-head must be 'reduced' or 'full'");
  }
  if (a.embed_device_resident != "on" && a.embed_device_resident != "off") {
    throw ServerUsageError("--embed-device-resident must be 'on' or 'off'");
  }
  if (a.prompt_checkpoint != "on" && a.prompt_checkpoint != "off") {
    throw ServerUsageError("--prompt-checkpoint must be 'on' or 'off'");
  }
  if (a.vision != "auto" && a.vision != "on" && a.vision != "off") {
    throw ServerUsageError("--vision must be 'auto', 'on' or 'off'");
  }
  if (a.image_soft_tokens != 70 && a.image_soft_tokens != 140 && a.image_soft_tokens != 280) {
    throw ServerUsageError("--image-soft-tokens must be 70, 140 or 280 (Gemma 4: an image is one 288-row chunk)");
  }
  if (a.image_max_pixels != 0 && a.image_max_pixels < 1024) {
    throw ServerUsageError("--image-max-pixels must be 0 (the checkpoint's own ceiling) or >= 1024");
  }
  if (!a.dflash.empty() && a.mtp > 0) {
    throw ServerUsageError("--dflash and --mtp are mutually exclusive (docs/dflash2.md: DFlash2 "
                            "and MTP are separate self-speculation families, not combinable)");
  }
  if (!a.dflash.empty() && (a.dflash_k < 1 || a.dflash_k > 15)) {
    throw ServerUsageError("--dflash-k must be in [1, 15] (the drafter's block is 8 (Qwen3.8-27B) or 16 (Ornith, Gemma 4) wide: "
                            "anchor + up to block_size-1 drafted tokens; the model refuses a k above its drafter's block - 1)");
  }
  if (!a.dflash.empty() && a.tp == 2 && a.dflash_k > 7 && a.dialect != "nemochonk" &&
      a.dialect != "glimmer" && a.dialect != "auto") {
    throw ServerUsageError("--tp 2 --dflash-k must be in [1, 7] (a tensor-parallel verify window is at most 8 rows, docs/tp.md N80)");
  }
  // ---- batched decode (docs/batch-decode.md) --------------------------------------------------------------------
  // 0 = off, else 2..16 (one slot is the one-at-a-time server, which --batch 0 already is); the same bound as
  // r4dx::model::batch::kMaxSlots (src/model/batch_plan.h, HIP-free but not on this header's include path).
  if (a.batch != 0 && (a.batch < 2 || a.batch > kMaxBatchSlots)) {
    throw ServerUsageError("--batch must be 0 (off) or in [2, " + std::to_string(kMaxBatchSlots) + "]");
  }
  if (a.batch == 0 && a.batch_ctx_given) throw ServerUsageError("--batch-ctx needs --batch N");
  if (a.batch_ctx < 16 || a.batch_ctx % 16 != 0 || a.batch_ctx > (int64_t{1} << 24)) {
    throw ServerUsageError("--batch-ctx must be a multiple of 16 (the KV block) in [16, 16777216]");
  }
  if (a.batch > 0) {
    if (a.mtp > 0) throw ServerUsageError("--batch and --mtp cannot be combined (a batched step decodes one plain token per sequence)");
    if (a.max_queue < a.batch) {
      throw ServerUsageError("--max-queue must be >= --batch (" + std::to_string(a.batch) + "): the queue feeds the slots");
    }
  }
  // Under TP a step is never split into device-0 submission units (tp_submit.h's kMaxUnsplitDraftK, docs/tp.md Appendix B N80: at most 8
  // rows), and a batched step has one row per slot.
  if (a.batch > 8 && a.tp == 2) {
    throw ServerUsageError("--batch must be at most 8 with --tp 2 (a decode step is not split into device-0 submission units, so it stays at "
                           "most 8 rows; docs/tp.md Appendix B N80)");
  }
  // ---- tensor parallel (docs/tp.md 9.1): src/cli/cli_args.h's rules, minus --profile* (the server
  // has no profiling flags) ------------------------------------------------------------------------
  if (a.tp != 1 && a.tp != 2) throw ServerUsageError("--tp must be 1 or 2");
  if (a.tp == 1 && a.tp_options_given) {
    throw ServerUsageError("--tp-mode/--tp-devices/--tp-rank/--tp-ar-*/--tp-submit-layers/--tp-max-inflight need --tp 2");
  }
  if (a.tp == 2) {
    if (a.tp_mode != "real" && a.tp_mode != "emulate" && a.tp_mode != "noop") {
      throw ServerUsageError("--tp-mode must be 'real', 'emulate' or 'noop'");
    }
    if (tp_rank_given && a.tp_mode != "noop") throw ServerUsageError("--tp-rank needs --tp-mode noop");
    if (a.tp_rank < 0 || a.tp_rank > 1) throw ServerUsageError("--tp-rank must be 0 or 1");
    if (a.tp_ar_timeout_ms < 10 || a.tp_ar_timeout_ms > 1500) {
      throw ServerUsageError("--tp-ar-timeout-ms must be in [10, 1500] (the Windows TDR limit is 2 s)");
    }
    if (a.tp_ar_nb < 1 || a.tp_ar_nb > 64 || a.tp_ar_nb_large < 1 || a.tp_ar_nb_large > 64) {
      throw ServerUsageError("--tp-ar-nb and --tp-ar-nb-large must be in [1, 64]");
    }
    // -1 is the "not given" marker, so a GIVEN value is checked against [0, 64] including its sign.
    if ((tp_submit_given && (a.tp_submit_layers < 0 || a.tp_submit_layers > 64)) ||
        (tp_inflight_given && (a.tp_max_inflight < 0 || a.tp_max_inflight > 64))) {
      throw ServerUsageError("--tp-submit-layers and --tp-max-inflight must be in [0, 64]");
    }
    if (a.mtp > kMaxMtpDraftKTp) {
      throw ServerUsageError("--mtp must be in [0, " + std::to_string(kMaxMtpDraftKTp) +
                              "] with --tp 2 (a verify window is not split into device-0 submission units, "
                              "so it stays at most 8 rows; docs/tp.md Appendix B N80)");
    }
  }
  // ---- pipeline-parallel prefill (docs/pp-prefill.md Phase 2) -------------------------------------
  if (a.pp != -1 && a.pp != 1 && a.pp != 2) throw ServerUsageError("--pp must be 1 or 2");
  if (a.pp != 2 && a.pp_options_given) {
    throw ServerUsageError("--pp-devices/--pp-split/--pp-min-rows/--pp-verify/--pp-submit-layers/--pp-max-inflight need --pp 2");
  }
  if (a.hybrid_options_given && !(a.pp == 2 && a.tp == 2)) {
    throw ServerUsageError("--hybrid/--hybrid-ctx/--hybrid-reserve-gib need --tp 2 --pp 2 (the hybrid serving mode, docs/pp-tp2-hybrid.md)");
  }
  if (a.pp == 2) {
    // --tp 2 --pp 2 is the hybrid serving mode: the stages sit next to the two TP ranks, one per GPU.
    if (a.tp == 2 && a.hybrid != 0 && a.tp_mode != "real") {
      throw ServerUsageError("--tp 2 --pp 2 (the hybrid serving mode) needs --tp-mode real; add --hybrid off to run --tp-mode " + a.tp_mode + " without it");
    }
    // The decode stage is TP rank 0's card and the front stage rank 1's: an explicit --pp-devices B,A must name the --tp-devices pair.
    if (a.tp == 2 && a.hybrid != 0 && a.pp_devices.size() == 2 && a.tp_devices.size() == 2 && a.pp_devices != a.tp_devices) {
      throw ServerUsageError("--tp 2 --pp 2: --pp-devices must equal --tp-devices (stage B = TP rank 0's card, stage A = rank 1's)");
    }
    if (pp_split_given && a.pp_split < 1) throw ServerUsageError("--pp-split must be 'auto' or >= 1");
    if (pp_min_rows_given && a.pp_min_rows < 1) throw ServerUsageError("--pp-min-rows must be >= 1");
    if ((pp_submit_given && (a.pp_submit_layers < 0 || a.pp_submit_layers > 64)) ||
        (pp_inflight_given && (a.pp_max_inflight < 0 || a.pp_max_inflight > 64))) {
      throw ServerUsageError("--pp-submit-layers and --pp-max-inflight must be in [0, 64]");
    }
  }
  return a;
}

}  // namespace r4dx::server
