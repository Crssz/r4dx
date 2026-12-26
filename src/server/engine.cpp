#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>

#include "arch.h"  // r4dx::model::Arch / ReadContainerMetadata / DetectArch (dialect selection)
#include "audio_frames.h"  // src/audio: ExpandAudioPlaceholders (docs/gemma4-audio.md)
#include "image_prompt.h"  // src/vision: ExpandImagePlaceholders (docs/vision.md)
#include "mtp_adaptive.hpp"
#include "mtp_round.hpp"
#include "r4dx/kernels/rep_penalty.hpp"
#include "r4dx/kernels/sampler.hpp"
#include "inkling2_stream_parser.h"  // structured_parts dialects (Inkling-2): the typed-part stream parser + request normalisation
#include "glimmer_stream_parser.h"   // structured_parts dialects (Glimmer): the recipient-channel stream parser + request normalisation
#include "reasoning_splitter.h"
#include "tool_call_parser.h"
#include "tool_stream_gate.h"
#include "batch_port.h"  // BatchPort: the TextModel a request sees under --batch
#include "tp_model.h"  // r4dx::model::TpModel: GetState / StatsLine (tp_model_, engine.h)
#include "vision_tower.h"  // src/vision: VisionEncodeStats

namespace r4dx::server {

namespace {

using Clock = std::chrono::steady_clock;
double Seconds(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

void LogLine(const std::string& log_level, const char* level, const std::string& msg) {
  // Simple ordinal gate: debug < info < warn < error. Every request's required one-line summary
  // is logged at "info" so it always shows unless log_level=="error"/"warn" asks for quiet.
  auto rank = [](const std::string& l) -> int {
    if (l == "debug") return 0;
    if (l == "info") return 1;
    if (l == "warn") return 2;
    return 3;  // "error"
  };
  auto msg_rank = [](const char* l) -> int {
    if (std::string(l) == "debug") return 0;
    if (std::string(l) == "info") return 1;
    if (std::string(l) == "warn") return 2;
    return 3;
  };
  if (msg_rank(level) < rank(log_level)) return;
  std::fprintf(stderr, "[r4dx-server][%s] %s\n", level, msg.c_str());
}

// Finds the earliest position at or after `search_from` in `text` where any of `stops` occurs.
// Returns npos if none match. Used to trim a --stop string's own text out of the emitted output
// (OpenAI/vLLM semantics: the stop string terminates generation but is not itself echoed back).
size_t FindEarliestStop(const std::string& text, const std::vector<std::string>& stops,
                        size_t search_from) {
  size_t best = std::string::npos;
  for (const auto& s : stops) {
    if (s.empty()) continue;
    const size_t pos = text.find(s, search_from);
    if (pos != std::string::npos && (best == std::string::npos || pos < best)) best = pos;
  }
  return best;
}

// --request-log: owns one request's log record and writes it when RunRequest leaves -- by any
// return or by the catch -- so every request that reaches the worker gets exactly one line whatever
// path it took. Inert (record() is null, the destructor does nothing) when the log is off. The write
// runs after the request's sink has been finished, so it cannot delay the client's response.
class RequestLogScope {
 public:
  explicit RequestLogScope(RequestLog* log) : log_(log) {}
  ~RequestLogScope() {
    if (log_ != nullptr) log_->Write(std::move(rec_));  // noexcept
  }
  RequestLogScope(const RequestLogScope&) = delete;
  RequestLogScope& operator=(const RequestLogScope&) = delete;
  RequestLogRecord* record() { return log_ != nullptr ? &rec_ : nullptr; }

 private:
  RequestLog* log_;
  RequestLogRecord rec_;
};

}  // namespace

// Decodes `tok` into text, applies --stop trimming (identical semantics/lookback window to
// src/cli/main.cpp's own inline copy of this logic -- see docs/server.md's "--stop trimming
// across token boundaries"), and hands whatever survives to `forward` (so every accepted token --
// plain-decode or MTP-round -- reaches the client as soon as it is committed, per this stage's task
// point 2). Returns true iff a --stop string matched (the caller should stop generating and report
// finish_reason="stop").
bool Engine::EmitToken(PendingRequest& req, r4dx::Tokenizer::StreamDecoder& decoder,
                       std::string& accumulated, int32_t tok,
                       const std::function<void(const std::string&)>& forward,
                       size_t* stop_match_pos, size_t min_stop_search_from) {
  const std::string piece = decoder.push(tok);
  if (piece.empty()) return false;
  const size_t already_emitted = accumulated.size();
  accumulated += piece;
  const size_t lookback = already_emitted > 0 ? std::min<size_t>(already_emitted, 63) : 0;
  size_t search_from = already_emitted - lookback;
  if (search_from < min_stop_search_from) search_from = min_stop_search_from;
  const size_t match = search_from > accumulated.size()
                            ? std::string::npos
                            : FindEarliestStop(accumulated, req.stop, search_from);
  if (match != std::string::npos) {
    const size_t emit_len = match > already_emitted ? match - already_emitted : 0;
    const std::string trimmed = piece.substr(0, emit_len);
    if (!trimmed.empty()) forward(trimmed);
    if (stop_match_pos) *stop_match_pos = match;
    return true;
  }
  forward(piece);
  return false;
}

Engine::Engine(EngineOptions opts) : opts_(std::move(opts)), queue_(static_cast<size_t>(opts_.max_queue)) {}

Engine::~Engine() { Shutdown(); }

void Engine::LoadAndStart() {
  r4dx::Tokenizer::Options tok_options;
  // Same acknowledged gap as src/cli/main.cpp: Qwen3.8-27B's tokenizer.json declares an NFC
  // normalizer this tokenizer doesn't implement (tokenizer.h's KNOWN GAP comment) -- without this
  // flag, from_directory() refuses to load this exact checkpoint's tokenizer.json at all.
  tok_options.allow_unimplemented_normalizer = true;

  // Dialect (docs/gemma4-plan.md 5.3, task M1-14), resolved once, BEFORE the tokenizer/template load
  // because it decides their options and the default directory: an explicit --dialect wins; auto looks
  // at the tokenizer directory when one was given, else at the container's architecture.
  // The container header's arch spelling when it carries `model_arch` (LFM2 containers do, as Gemma's do): the
  // dialect is cross-checked against the NAME, so server code needs no r4dx::model::Arch value for LFM2.
  // A container without the key (every Qwen one) goes through DetectArch* exactly as before.
  const nlohmann::json container_meta = r4dx::model::ReadContainerMetadata(opts_.model_opts.container_path);
  std::string container_arch_name;  // "" = header unreadable (a test's fake model path)
  if (container_meta.is_object()) {
    if (container_meta.contains("model_arch") && container_meta.at("model_arch").is_string()) {
      container_arch_name = container_meta.at("model_arch").get<std::string>();
    } else {
      container_arch_name = r4dx::model::ArchName(r4dx::model::DetectArchFromMetadata(container_meta));
    }
  }
  const bool container_is_lfm2 = ArchNameIsLfm2(container_arch_name);
  const bool container_is_llama = container_arch_name == "llama";
  // LFM2's / Llama's /v1/models meta.n_ctx_train comes from its own config.json, not the Qwen constant (262144).
  if ((container_is_lfm2 || container_is_llama) && container_meta.is_object() && container_meta.contains("model_config")) {
    const nlohmann::json& mc = container_meta.at("model_config");
    const nlohmann::json& tc = (mc.is_object() && mc.contains("text_config")) ? mc.at("text_config") : mc;
    if (tc.is_object() && tc.contains("max_position_embeddings") && tc.at("max_position_embeddings").is_number_integer()) {
      native_ctx_ = tc.at("max_position_embeddings").get<int64_t>();
    }
  }
  // DetectArch throws for an unknown `model_arch` (as before); an unreadable header (a test's fake model path) is kQwen35.
  const r4dx::model::Arch container_arch = r4dx::model::DetectArch(opts_.model_opts.container_path);
  const std::string raw_container_arch_name = r4dx::model::ContainerModelArchName(opts_.model_opts.container_path);
  const DialectKind kind = ResolveDialectKindForArch(opts_.dialect, opts_.tokenizer_dir, raw_container_arch_name);
  dialect_ = &DialectFor(kind);
  // Batched decode (docs/batch-decode.md) is Qwen3.5-only: refuse an LFM2 container before the multi-GB load (the
  // generic BatchSlots() check after the load below would catch it too, later).
  if ((container_is_lfm2 || container_is_llama) && opts_.model_opts.batch_slots > 0) {
    throw std::invalid_argument("--batch " + std::to_string(opts_.model_opts.batch_slots) + ": " +
                                (container_is_lfm2 ? "LFM2" : "Llama") +
                                " does not support batched decode (drop --batch; docs/batch-decode.md)");
  }
  // The dialect's own generation_config sampling defaults (LFM2 only; Qwen/Gemma carry none): they replace
  // a --default-* value only where the operator did not pass that flag. A request's own fields still win
  // over both (ParseSampling seeds from this struct, then reads the body).
  {
    const ModelDialect::SamplingDefaults& sd = dialect_->sampling;
    const EngineOptions::SamplingGiven& given = opts_.sampling_given;
    SamplingParams& s = opts_.sampling_defaults;
    if (sd.temperature && !given.temperature) s.temperature = *sd.temperature;
    if (sd.top_p && !given.top_p) s.top_p = *sd.top_p;
    if (sd.top_k && !given.top_k) s.top_k = *sd.top_k;
    if (sd.min_p && !given.min_p) s.min_p = *sd.min_p;
    if (sd.repetition_penalty && !given.repetition_penalty) s.repetition_penalty = *sd.repetition_penalty;
  }
  // Fail fast, before a multi-GB model load, when the container's header already says the dialect is
  // wrong. A container that cannot be read (a test's fake model path) says nothing here; the check
  // against the loaded model's own Config().arch below covers it.
  if (container_meta.is_object()) {
    const std::string err = CheckDialectAgainstArch(*dialect_, container_arch_name);
    if (!err.empty()) throw std::runtime_error(err);
  }
  // qwen4_moe (docs/qwen4moe.md): the flags it cannot serve are refused here, with the precise message, before
  // the tokenizer and the model load (which would throw its own, later and less precisely).
  if (container_arch == r4dx::model::Arch::kQwen4Moe) {
    const std::string err = CheckQwen4MoeFlags(MakeQwen4MoeFlags(
        opts_.tp.world, opts_.model_opts.pp, opts_.model_opts.mtp_draft_k, !opts_.model_opts.dflash_container.empty(),
        opts_.model_opts.vision == r4dx::model::ModelOptions::VisionMode::kOn, /*images=*/false, opts_.model_opts.batch_slots));
    if (!err.empty()) throw std::invalid_argument(err);
  }
  tokenizer_dir_ = ResolveTokenizerDir(*dialect_, opts_.tokenizer_dir);
  {
    const std::string err = CheckDefaultTokenizerDir(*dialect_, tokenizer_dir_, !opts_.tokenizer_dir.empty());
    if (!err.empty()) throw std::runtime_error(err);
  }
  // Both stay at their defaults for Qwen (empty keep-list, polyfills on): byte-identical loading.
  tok_options.keep_special_on_decode = dialect_->keep_special_on_decode;
  r4dx::ChatTemplateOptions tmpl_options;
  tmpl_options.apply_polyfills = dialect_->chat_template_polyfills;
  tok_ = std::make_unique<r4dx::Tokenizer>(r4dx::Tokenizer::from_directory(tokenizer_dir_, tok_options));
  tmpl_ = std::make_unique<r4dx::ChatTemplate>(r4dx::ChatTemplate::from_directory(tokenizer_dir_, tmpl_options));
  std::fprintf(stderr, "[r4dx-server] dialect: %s (tokenizer dir %s)\n", dialect_->name, tokenizer_dir_.c_str());

  // docs/tp.md 2.8: --tp 1 is a LocalTextModel (Model::Load, exactly the pre-TP call); --tp 2 a
  // TpModel.
  model_ = opts_.model_loader ? opts_.model_loader(opts_.model_opts, opts_.tp)
                              : r4dx::model::LoadTextModel(opts_.model_opts, opts_.tp, opts_.pp);
  model_id_ = model_->ModelId();
#ifndef R4DX_TEST_SKIP_MODEL_ARCH_CHECK  // set only by tests/server's test_engine_inkling2 while Arch has no Inkling-2 enumerator
  {
    const std::string err =
        CheckDialectAgainstArch(*dialect_, r4dx::model::ArchName(model_->Config().arch));
    if (!err.empty()) throw std::runtime_error(err);
  }
#endif
  tp_model_ = dynamic_cast<r4dx::model::TpDiagnostics*>(model_.get());
  if (tp_model_ != nullptr) {
    // One line per rank (docs/tp.md 9.1's --stats VRAM lines): which HIP device each rank landed on
    // is the first thing to check when a --tp 2 server misbehaves.
    for (const r4dx::model::VramReport& v : model_->Vram()) {
      std::fprintf(stderr,
                   "[r4dx-server] tp rank %d (HIP device %d): VRAM used %.2f GiB, free %.2f GiB of %.2f GiB; "
                   "this process's buffers %.2f GiB\n",
                   v.rank, v.device, v.used_gib, v.free_gib, v.total_gib, v.buffers_gib);
    }
  }

  // The preprocessing config every image attachment will be decoded with (docs/vision.md "Large
  // images"). Built once here, not per request: `--image-max-pixels` is a server-lifetime policy,
  // and building it at load time is also what makes a bad value fail at startup rather than on the
  // first request with an image.
  image_preproc_ = r4dx::vision::MakeImageProcessorConfig(opts_.image_max_pixels);
  if (model_->Config().arch == r4dx::model::Arch::kGemma4) {
    // Gemma 4 (docs/gemma4-plan.md M2): Gemma4UnifiedImageProcessor, sized by a soft-token budget instead of a
    // pixel cap. 70 / 140 / 280 only: an image is one prefill chunk of <= 288 rows.
    if (opts_.image_soft_tokens != 70 && opts_.image_soft_tokens != 140 && opts_.image_soft_tokens != 280) {
      throw std::runtime_error("--image-soft-tokens must be 70, 140 or 280 (560 / 1120 are processor budgets but "
                               "an image block is limited to 288 soft tokens: one prefill chunk, sliding ring = "
                               "window + 288)");
    }
    image_preproc_.gemma = true;
    image_preproc_.gemma_soft_tokens = opts_.image_soft_tokens;
  } else if (model_->Config().arch == r4dx::model::Arch::kGlimmer) {
    image_preproc_.glimmer = true;
  } else if (model_->ImageTokenId() == 200054) {
    image_preproc_.inkling2 = true;
  }
  if (model_->HasVision()) {
    if (image_preproc_.gemma) {
      std::fprintf(stderr,
                   "[r4dx-server] vision embedder ready (Gemma 4, %d soft tokens per image at most; an image is "
                   "resized to the largest 48-multiple size inside that budget)\n",
                   opts_.image_soft_tokens);
    } else if (image_preproc_.glimmer) {
      std::fprintf(stderr,
                   "[r4dx-server] vision tower ready (Muse Glimmer 1.5 50-layer ViT, 14px patch, 2x2 merge, "
                   "max_tokens=%d)\n",
                   image_preproc_.glimmer_max_tokens);
    } else if (image_preproc_.inkling2) {
      std::fprintf(stderr,
                   "[r4dx-server] vision tower ready (Inkling-2-Mini 23-layer ViT, 20px patch, 2x2 merge, "
                   "image_max_pixels=%lld)\n",
                   static_cast<long long>(image_preproc_.max_pixels));
    } else {
      std::fprintf(stderr,
                   "[r4dx-server] vision tower ready (image_max_pixels=%lld, an image above that is "
                   "downsized by smart_resize, not rejected)\n",
                   static_cast<long long>(image_preproc_.max_pixels));
    }
  }

  // Batched serving (docs/batch-decode.md 7): N request threads share one executor thread that owns the model.
  if (opts_.model_opts.batch_slots > 0) {
    const int slots = opts_.model_opts.batch_slots;
    if (model_->BatchSlots() != slots) {
      throw std::runtime_error("--batch " + std::to_string(slots) +
                               ": this model cannot decode in batches (its loader gave no batch slots; Gemma 4 and LFM2 do not support --batch)");
    }
    BatchExecutor::Options bo;
    bo.slots = slots;
    bo.gather = opts_.batch_gather;
    BatchExecutor::DflashFn dflash_fn;
    const bool batch_dflash = model_->BatchDflashEnabled();
    if (batch_dflash) {
      dflash_fn = [this](const std::vector<r4dx::model::BatchDflashRow>& rows) {
        return model_->DecodeBatchDflash(rows);
      };
    }
    batch_exec_ = std::make_unique<BatchExecutor>(
        bo,
        [this](const std::vector<r4dx::model::BatchDecodeRow>& rows) { return model_->DecodeBatch(rows); },
        std::move(dflash_fn));
    std::fprintf(stderr,
                 "[r4dx-server] batched decode: %d slots x %lld tokens (a prompt longer than that is refused), serialized prefill%s\n",
                 slots, static_cast<long long>(model_->BatchSlotCtx()),
                 batch_dflash ? " (+ DSpark speculative decode)" : "");
    for (int s = 0; s < slots; ++s) batch_workers_.emplace_back(&Engine::BatchWorkerLoop, this, s);
    return;
  }
  worker_ = std::thread(&Engine::WorkerLoop, this);
}

bool Engine::Submit(std::shared_ptr<PendingRequest> req) {
  // Before the push: the worker may pop (and read) it the instant it is queued.
  if (opts_.request_log) req->enqueued_at = Clock::now();
  return queue_.TryPush(std::move(req));
}

void Engine::Shutdown() {
  const bool already_stopping = stop_.exchange(true);
  const auto join_all = [this] {
    if (worker_.joinable()) worker_.join();
    for (std::thread& t : batch_workers_) {
      if (t.joinable()) t.join();
    }
    // The request threads are gone, so nothing waits on the executor any more; stop it before model_ (declared before it) goes away.
    if (batch_exec_) batch_exec_->Stop();
  };
  if (already_stopping) {
    join_all();
    return;
  }
  queue_.Close();
  join_all();
}

void Engine::WorkerLoop() {
  while (true) {
    std::optional<std::shared_ptr<PendingRequest>> item = queue_.Pop();
    if (!item) break;  // queue closed and drained -- Shutdown() was called
    RunRequest(**item);
  }
}

void Engine::BatchWorkerLoop(int slot) {
  while (true) {
    std::optional<std::shared_ptr<PendingRequest>> item = queue_.Pop();
    if (!item) break;  // queue closed and drained -- Shutdown() was called
    // One port per request: it owns the request's slot for as long as the request runs and gives it back (and the primary lock, if the
    // request failed holding it) when it ends, however it ends.
    BatchPort port(*model_, *batch_exec_, batch_primary_mu_, slot);
    RunRequest(**item, &port);
  }
}

void Engine::RunRequest(PendingRequest& req, r4dx::model::TextModel* port) {
  // --request-log (docs/server.md "Request log"): `rec` is null unless the flag was given, and every
  // use below is guarded on it. Token counts and timings only -- nothing the caller wrote.
  // Batched serving (docs/batch-decode.md 7): `model` is this request's port, `prefix` a PrefixState of its own that never matches (every request
  // prefills from scratch and owns a slot), and the TP group's state is not read from this thread (the executor thread owns it) -- the paths
  // below that did use `tp_diag`.
  r4dx::model::TextModel* const model = port != nullptr ? port : model_.get();
  PrefixState batch_prefix;
  batch_prefix.Invalidate();  // an empty PrefixState matches ANY prompt (it describes a model at position 0): this one must always say "reset"
  PrefixState& prefix = port != nullptr ? batch_prefix : prefix_;
  r4dx::model::TpDiagnostics* const tp_diag = port != nullptr ? nullptr : tp_model_;
  // The context a request may use: --max-ctx, or in batch mode also what one slot holds (--batch-ctx).
  const int64_t ctx_limit = port != nullptr ? std::min(MaxCtx(), model->BatchSlotCtx()) : MaxCtx();
  RequestLogScope log_scope(opts_.request_log.get());
  RequestLogRecord* const rec = log_scope.record();
  if (rec != nullptr) {
    rec->endpoint = req.kind == RequestKind::kChat ? "chat/completions" : "completions";
    rec->request_id = req.request_id;
    rec->stream = req.stream;
    rec->max_tokens = req.max_tokens;
    rec->temperature = static_cast<double>(req.sampling.temperature);
    rec->tools_count = static_cast<int64_t>(req.tools.size());
    rec->image_count = 0;
    if (req.enqueued_at != Clock::time_point{}) rec->queue_wait_ms = Seconds(req.enqueued_at, Clock::now()) * 1000.0;
    rec->http_status = 500;  // until a success or a reported failure says otherwise
  }
  // A failure this request reports through the sink: a streamed response's headers (200) are already
  // out by now, so only a non-streamed one carries the error as its HTTP status.
  auto note_error = [&](int status) {
    if (rec == nullptr) return;
    rec->error_status = status;
    rec->http_status = req.stream ? 200 : status;
  };
  // Points into *rec once a prompt is tokenized under --request-log-tokens (set below), else null.
  RequestLogTokens* toks = nullptr;
  try {
    // The (possibly image-EXPANDED) prompt token sequence -- see the vision block below for why
    // this is int32 rather than r4dx::TokenId from the start (ExpandImagePlaceholders and every
    // downstream Model call want int32_t). `image_spans`/`image_keys` are filled only when this
    // request's messages actually carried an image content part; both stay empty for every
    // text-only request, which is what keeps that path byte-identical to before this stage.
    std::vector<int32_t> full_tokens_i32;
    std::vector<r4dx::model::ImageSpan> image_spans;  // offsets relative to new_tokens_i32
    std::vector<r4dx::server::ImageKey> image_keys;   // this request's own fingerprints
    // Keeps EncodeImages' rows alive until PrefillMultimodal runs: device rows at --tp 1, host rows
    // under TP (r4dx::model::ImageRows, docs/tp.md 2.8/8.3). Moving an ImageRows keeps its data()
    // pointer (both members move their storage), so the spans below stay valid as this grows.
    std::vector<r4dx::model::ImageRows> image_embeds_owned;
    int64_t image_encode_count = 0;
    double image_encode_ms_total = 0.0;
    // Every image span this request's (possibly expanded) prompt carries, offset relative to the
    // WHOLE conversation (`full_tokens_i32`) -- filled by the vision block below, consumed once
    // the prefix-reuse decision (further down) reveals which of them are actually NEW.
    std::vector<r4dx::vision::ImagePlaceholderSpan> pending_image_spans;
    std::vector<const ImagePart*> pending_image_ptrs;  // parallel to pending_image_spans
    // Audio (docs/gemma4-audio.md): the same, for `input_audio` parts. Offsets are relative to `full_tokens_i32`.
    std::vector<r4dx::audio::AudioPlaceholderSpan> pending_audio_spans;
    std::vector<const AudioPart*> pending_audio_ptrs;  // parallel to pending_audio_spans
    std::vector<r4dx::model::AudioRowSpan> audio_row_spans;  // offsets relative to new_tokens_i32
    std::vector<std::vector<uint16_t>> audio_rows_owned;     // host bf16 rows the spans point at
    // --prompt-checkpoint: how many of the prompt's LAST tokens the checkpoint leaves out (see where
    // the chat branch below sets it).
    int64_t ckpt_back = 0;
    // Resolved `enable_thinking` (docs/server.md's "reasoning_content" section, task item 5):
    // false for /v1/completions unconditionally (task item 5g -- no chat template, nothing to
    // split) and the same ResolveEnableThinking formula http_server.cpp already used to decide the
    // sink's own splitting behavior, so the two independently-made calls can never drift apart.
    const bool enable_thinking = req.kind == RequestKind::kChat
                                      ? ResolveThinking(req.thinking)
                                      : false;
    if (rec != nullptr) rec->thinking = enable_thinking;
    const ModelDialect& dialect = *dialect_;
    // Inkling-2: the generation is a stream of typed parts that Inkling2StreamParser splits (reasoning / answer / tool calls), in
    // place of ReasoningSplitter + ToolStreamGate; the sink then receives typed events (ResponseSink::OnReasoningDelta).
    const bool structured = dialect.structured_parts && req.kind == RequestKind::kChat;
    // The chat template's output, kept past the chat branch: the dialect decides from its tail where
    // generated text starts relative to reasoning, and what the checkpoint must stay clear of.
    std::string rendered;
    if (req.kind == RequestKind::kChat) {
      // Vision (docs/vision.md, docs/server.md "Images"): every image content part across the
      // WHOLE conversation, in the order the client's `messages` array carries them -- a client
      // resends the full history on every turn (the normal OpenAI chat client pattern), so an
      // earlier turn's image is decoded again here too, even though its rows will turn out not to
      // need re-encoding below (only the pixel-decode/preprocess already happened once, at PARSE
      // time in openai_types.cpp -- this loop only re-derives grids/hashes from that, no image
      // bytes are re-decoded). `image_ptrs` keeps each image's own ImagePart (pixel_values,
      // content_hash) alongside `placeholders_in` (grid only) at the SAME index, since
      // ExpandImagePlaceholders preserves input order 1:1 into its returned spans.
      std::vector<r4dx::vision::ImagePlaceholderSpan> placeholders_in;
      std::vector<const ImagePart*> image_ptrs;
      // Videos (docs/qwen4moe-vision.md): every frame pair is an image-shaped span, in order, under the video placeholder id;
      // video_ptrs keeps the videos for the per-pair timestamp expansion after the template.
      std::vector<const VideoPart*> video_ptrs;
      for (const auto& m : req.messages) {
        for (const auto& part : m.content_parts) {
          if (part.is_video) {
            video_ptrs.push_back(&part.video);
            for (const ImagePart& pair : part.video.pairs) {
              r4dx::vision::ImagePlaceholderSpan sp;
              sp.grid = pair.grid;
              placeholders_in.push_back(sp);
              image_ptrs.push_back(&pair);
            }
            continue;
          }
          if (!part.is_image) continue;
          r4dx::vision::ImagePlaceholderSpan sp;
          sp.grid = part.image.grid;
          placeholders_in.push_back(sp);
          image_ptrs.push_back(&part.image);
        }
      }
      if (!video_ptrs.empty() && model->VideoTokenId() < 0) {
        note_error(400);
        req.sink->OnError(400, "this model/container takes no video input (a video_url part was sent)");
        return;
      }
      if (rec != nullptr) rec->image_count = static_cast<int64_t>(placeholders_in.size());
      if (!placeholders_in.empty() && !model->HasVision()) {
        note_error(400);
        req.sink->OnError(400, "this model/container has no vision tower (loaded without "
                                "vision.* tensors, or started with --vision off)");
        return;
      }
      // Audio (docs/gemma4-audio.md): every `input_audio` part, in order. Only a Gemma 4 container converted with
      // `--audio on` can take them; mixing them with images waits for the Gemma vision splice (M2), which
      // owns the one multimodal prefill call.
      std::vector<const AudioPart*> audio_ptrs;
      for (const auto& m : req.messages) {
        for (const auto& part : m.content_parts) {
          if (part.is_audio) audio_ptrs.push_back(&part.audio);
        }
      }
      if (!audio_ptrs.empty() && !model->HasAudio()) {
        note_error(400);
        req.sink->OnError(400, "this model/container has no audio embedder (audio input needs a Gemma 4 "
                                "container converted with `--audio on`)");
        return;
      }
      if (!audio_ptrs.empty() && !placeholders_in.empty()) {
        note_error(400);
        req.sink->OnError(400, "image and audio content parts in the same request are not supported yet");
        return;
      }

      // Gemma 4's template silently DROPS a tool-role message that has no assistant `tool_calls` message
      // before it (docs/gemma4-plan.md 5.3), which would answer a different conversation than the one
      // sent: refuse it as a 400 instead. The Qwen template has no such rule and is not checked.
      if (dialect.kind == DialectKind::kGemma4) {
        bool seen_tool_calls = false;
        for (const auto& m : req.messages) {
          if (m.role == "assistant" && !m.tool_calls.empty()) seen_tool_calls = true;
          if ((m.role == "tool" || m.role == "function") && !seen_tool_calls) {
            note_error(400);
            req.sink->OnError(400, "a tool message must follow an assistant message carrying tool_calls "
                                    "(this model's chat template would drop it)");
            return;
          }
        }
      }

      r4dx::ChatJson messages = r4dx::ChatJson::array();
      for (const auto& m : req.messages) {
        r4dx::ChatJson entry = r4dx::ChatJson::object();
        // Map the legacy "function" role onto "tool" before rendering: chat_template.jinja
        // (C:\AI\models\Qwen3.8-27B\chat_template.jinja) has no "function" branch at all -- only
        // system/user/assistant/tool -- so a "function"-role message previously fell through to
        // the template's own `{% else %}{{ raise_exception('Unexpected message role.') }}`,
        // contradicting openai_types.cpp's own comment claiming the template treats "tool"/
        // "function" identically (review finding, 2026-09-20). The template's "tool" branch reads
        // only `content` (never `tool_call_id`), so this remap is exact -- `m.name` (the legacy
        // shape's own way of identifying which function answered) carries no template effect
        // either way, matching the pre-existing "tool" role's own behavior.
        entry["role"] = (m.role == "function") ? "tool" : m.role;
        // Vision: a message with at least one image content part renders as a real content ARRAY
        // ({"type":"image"}/{"type":"text",...} entries, order preserved) so the chat template's
        // own image handling (vision_start/image_pad/vision_end, docs/vision.md) fires -- every
        // other message (content_parts empty, the overwhelming common case) renders exactly as
        // before this stage, a plain string or JSON null.
        if (!m.content_parts.empty()) {
          r4dx::ChatJson content = r4dx::ChatJson::array();
          for (const auto& part : m.content_parts) {
            content.push_back(part.is_image   ? r4dx::ChatJson{{"type", "image"}}
                              : part.is_video ? r4dx::ChatJson{{"type", "video"}}
                              : part.is_audio ? r4dx::ChatJson{{"type", r4dx::audio::kAudioTemplatePartType}}
                                              : r4dx::ChatJson{{"type", "text"}, {"text", part.text}});
          }
          entry["content"] = content;
        } else {
          entry["content"] = m.content ? r4dx::ChatJson(*m.content) : r4dx::ChatJson(nullptr);
        }
        if (!m.tool_calls.empty()) {
          // Rebuild the OpenAI-wire tool_calls array into the shape chat_template.jinja's own
          // "render an earlier turn's tool call back into the prompt" branch expects: `arguments`
          // must be a real JSON object here (the template does `tool_call.arguments|items`), NOT
          // the JSON-encoded STRING the wire format itself carries -- ParseToolCallsField
          // (openai_types.cpp) already validated `arguments_json` decodes to an object, so this
          // parse cannot fail (task point 4: multi-turn tool round trip composes with the
          // existing chat template, no separate tool_call_id-aware rendering needed since this
          // checkpoint's own template never looks at tool_call_id -- see chat_template.jinja's
          // `elif message.role == "tool"` branch, which only reads `content`).
          r4dx::ChatJson tool_calls = r4dx::ChatJson::array();
          for (const auto& tc : m.tool_calls) {
            r4dx::ChatJson call = r4dx::ChatJson::object();
            call["id"] = tc.id;
            call["type"] = "function";
            call["function"] = {{"name", tc.name}, {"arguments", r4dx::ChatJson::parse(tc.arguments_json)}};
            tool_calls.push_back(call);
          }
          entry["tool_calls"] = tool_calls;
        }
        if (m.tool_call_id) entry["tool_call_id"] = *m.tool_call_id;
        if (m.name) entry["name"] = *m.name;
        // Multi-turn reasoning_content replay (task item 5e): passed through verbatim -- the chat
        // template's own `elif message.role == "assistant"` branch already reads
        // `message.reasoning_content` and decides whether to keep it based on
        // `chat_template_kwargs.preserve_thinking` (see openai_types.h's ChatMessage::
        // reasoning_content doc comment), so no extra gating is needed here.
        if (m.reasoning_content) entry["reasoning_content"] = *m.reasoning_content;
        messages.push_back(entry);
      }
      r4dx::ChatJson extra_context = req.chat_template_kwargs;
      // `chat_template_kwargs.enable_thinking`, when the caller sent one, is left exactly as it
      // arrived (an opaque passthrough the template reads with Jinja truthiness -- unchanged, and
      // the highest-precedence source ResolveEnableThinking already read). Only when the caller
      // sent none does the RESOLVED value go in: that is `--think` for every request that names no
      // thinking control at all (byte-identical to before this stage) and the request's own answer
      // for one that used `reasoning`/`thinking`/`enable_thinking`/`reasoning_effort` instead.
      if (!extra_context.contains("enable_thinking")) {
        extra_context["enable_thinking"] = enable_thinking;
      }
      // A requested effort, already mapped onto the three levels this template accepts
      // (ThinkingControls::template_effort). An explicit `chat_template_kwargs.reasoning_effort`
      // still wins, same passthrough rule as above; absent both, the template applies its own
      // default ("xhigh").
      if (dialect.structured_parts) {
        // Inkling-2: the template takes a level name or a number (not Qwen's three levels), enable_thinking=false means effort
        // "none", and the template has no generation prompt (so the checkpoint suffix is empty, see CheckpointSuffix).
        //
        // Glimmer: the template raises on a JSON-string tool_calls[].function.arguments (canonicalized here, key order
        // kept) and takes reasoning_effort low|medium|high|xhigh. A client "high" arrives as template_effort "xhigh"
        // (TemplateEffortFor's Qwen mapping); an explicit chat_template_kwargs.reasoning_effort still wins, so all four
        // levels are reachable exactly.
        try {
          if (dialect.kind == DialectKind::kGlimmer) {
            CanonicalizeGlimmerMessages(messages);
            if (req.thinking.template_effort && !extra_context.contains("reasoning_effort")) {
              extra_context["reasoning_effort"] = *req.thinking.template_effort;
            }
          } else {
            CanonicalizeInkling2Messages(messages);
            const std::optional<r4dx::ChatJson> effort = ResolveInkling2ReasoningEffort(
                extra_context, std::optional<bool>(enable_thinking), req.thinking.request_effort);
            if (effort) extra_context["reasoning_effort"] = *effort;
          }
        } catch (const std::invalid_argument& e) {
          note_error(400);
          req.sink->OnError(400, e.what());
          return;
        }
      } else if (dialect.kind == DialectKind::kQwen4Moe) {
        // Qwen4-35B-A3B accepts ('xhigh', 'high', 'low', 'off') and raises a conflict error when
        // enable_thinking=false accompanies a non-'off' reasoning_effort.
        if (!enable_thinking) {
          if (extra_context.contains("reasoning_effort") && extra_context["reasoning_effort"] != "off") {
            extra_context.erase("reasoning_effort");
          }
        } else if (req.thinking.template_effort && !extra_context.contains("reasoning_effort")) {
          const std::string& e = *req.thinking.template_effort;
          extra_context["reasoning_effort"] = (e == "medium") ? std::string("high") : e;
        }
      } else if (dialect.has_reasoning_effort) {
        if (req.thinking.template_effort && !extra_context.contains("reasoning_effort")) {
          extra_context["reasoning_effort"] = *req.thinking.template_effort;
        }
      } else {
        // Gemma 4's template has no effort levels: `reasoning_effort` (a request field or a
        // chat_template_kwargs entry) is ignored rather than passed to a template that never reads it.
        extra_context.erase("reasoning_effort");
      }
      try {
        rendered = tmpl_->render(messages, /*add_generation_prompt=*/true, req.tools, extra_context);
        if (dialect.kind == DialectKind::kGlimmer && !enable_thinking) {
          rendered += " to=user<|message|>";
        }
      } catch (const std::exception& e) {
        // Any ChatTemplate::render() failure here is a caller-shape problem, not an engine bug:
        // the template itself already parsed successfully at load time (ChatTemplate::from_
        // directory), so a render-time failure can only come from one of chat_template.jinja's own
        // `raise_exception(...)` validation calls over THIS request's messages/tools/extra_context
        // (e.g. "No user query found in messages." when a conversation is only role:"tool"/
        // "function" turns with no user turn anywhere, or "Unexpected message role."). Report it
        // as a 400 rather than falling through to the generic catch below, which would invalidate
        // the prefix-reuse cache and return an uninformative 500 for what is really a bad request
        // (review finding, 2026-09-20).
        note_error(400);
        req.sink->OnError(400, std::string("messages could not be rendered by this checkpoint's "
                                            "chat template: ") + e.what());
        return;
      }
      // parse_special=true: required so the template's own <|im_start|>/<|im_end|> control
      // sequences become their token ids -- see tokenizer.h's encode() CAUTION note (message
      // bodies are spliced in verbatim, same caveat this server inherits from the chat template
      // and does not sandbox, exactly like src/cli/main.cpp).
      const std::vector<r4dx::TokenId> raw_tokens = tok_->encode(rendered, /*parse_special=*/true);
      full_tokens_i32.assign(raw_tokens.begin(), raw_tokens.end());
      // With thinking on the generation prompt ends "<think>\n". A later turn that replays this
      // reply WITHOUT its reasoning -- most OpenAI clients drop reasoning_content -- renders
      // "<think>\n" + "" + "\n</think>\n\n...", and "\n\n" is ONE token: the replay diverges AT this
      // prompt's last token, so a checkpoint at the prompt's end would never be its prefix. One
      // token earlier it is (docs/server.md "Prefix cache", prompt checkpoint).
      //
      // Dialect-driven (task M1-14): ModelDialect::CheckpointSuffix names the text the checkpoint must
      // stay clear of. Qwen: "<think>\n" when thinking is on, held back as exactly ONE token (the
      // "\n", as before). Gemma: with thinking off the prompt ends with the empty pre-closed span
      // "<|channel>thought\n<channel|>", which the template does NOT re-render for the replayed turn --
      // the whole suffix (4 tokens) is held back, counted by encoding it.
      {
        const std::string suffix = dialect.CheckpointSuffix(enable_thinking, rendered);
        if (!suffix.empty()) {
          ckpt_back = dialect.kind != DialectKind::kGemma4
                          ? 1
                          : static_cast<int64_t>(tok_->encode(suffix, /*parse_special=*/true).size());
        }
      }

      // Vision: expand every `<|image_pad|>` placeholder the template just emitted (one per image
      // content part, docs/vision.md) into that image's real merged-token-count run, and record
      // where each run landed -- `full_tokens_i32` becomes the EXPANDED sequence from here on, and
      // `image_keys`/`pending_image_spans` feed the prefix-reuse decision just below. Untouched
      // (an empty vector, a no-op) for every text-only request, exactly the pre-vision behavior.
      if (!video_ptrs.empty()) {
        // Qwen4VLProcessor.replace_video_token: the template's ONE <|video_pad|> per video becomes, per frame pair,
        // "<t seconds>" <|vision_start|> <|video_pad|> <|vision_end|> (the outer vision_start / vision_end stay). One pad per
        // pair here; ExpandImagePlaceholders below widens each to the pair's merged token count.
        const int32_t vid = static_cast<int32_t>(model->VideoTokenId());
        const auto special = [&](const char* s) {
          const auto v = tok_->encode(s, /*parse_special=*/true);
          if (v.size() != 1) throw std::runtime_error(std::string("tokenizer has no single token for ") + s);
          return static_cast<int32_t>(v[0]);
        };
        const int32_t vs = special("<|vision_start|>"), ve = special("<|vision_end|>");
        std::vector<int32_t> out;
        out.reserve(full_tokens_i32.size());
        size_t next_video = 0;
        for (const int32_t id : full_tokens_i32) {
          if (id != vid) {
            out.push_back(id);
            continue;
          }
          if (next_video >= video_ptrs.size()) {
            note_error(400);
            req.sink->OnError(400, "the rendered prompt has more video placeholders than videos were sent");
            return;
          }
          const VideoPart& v = *video_ptrs[next_video++];
          for (size_t p = 0; p < v.pairs.size(); ++p) {
            for (const auto t : tok_->encode(v.stamps[p], /*parse_special=*/false)) out.push_back(static_cast<int32_t>(t));
            out.push_back(vs);
            out.push_back(vid);
            out.push_back(ve);
          }
        }
        if (next_video != video_ptrs.size()) {
          note_error(400);
          req.sink->OnError(400, "the rendered prompt has fewer video placeholders than videos were sent");
          return;
        }
        full_tokens_i32 = std::move(out);
      }
      if (!placeholders_in.empty()) {
        const int32_t image_token_id = static_cast<int32_t>(model->ImageTokenId());
        const int merge_size = static_cast<int>(model->VisionMergeSize());
        r4dx::vision::ExpandedImagePrompt expanded;
        try {
          // Gemma 4 (ImageBoiTokenId() >= 0): one `<|image|>` per image becomes boi + N soft tokens + eoi;
          // merge_size is 1 there (grids are in merged cells). Qwen: -1 / -1, unchanged.
          expanded = r4dx::vision::ExpandImagePlaceholders(full_tokens_i32, image_token_id, placeholders_in,
                                                            merge_size,
                                                            static_cast<int32_t>(model->ImageBoiTokenId()),
                                                            static_cast<int32_t>(model->ImageEoiTokenId()),
                                                            static_cast<int32_t>(model->VideoTokenId()));
        } catch (const std::exception& e) {
          note_error(400);
          req.sink->OnError(400,
                             std::string("image content parts do not match the rendered prompt's "
                                         "own placeholders: ") + e.what());
          return;
        }
        full_tokens_i32 = std::move(expanded.tokens);
        pending_image_spans = expanded.spans;
        pending_image_ptrs = image_ptrs;
        image_keys.reserve(expanded.spans.size());
        for (size_t i = 0; i < expanded.spans.size(); ++i) {
          r4dx::server::ImageKey key;
          key.content_hash = image_ptrs[i]->content_hash;
          key.grid_t = expanded.spans[i].grid.t;
          key.grid_h = expanded.spans[i].grid.h;
          key.grid_w = expanded.spans[i].grid.w;
          key.token_offset = expanded.spans[i].offset;
          image_keys.push_back(key);
        }
      }
      // Audio: the template emitted one `<|audio|>` per clip; each becomes <|audio> + n x <|audio|> + <audio|>
      // (n = the clip's token count). The prefix-reuse key reuses ImageKey with grid_t = -1 marking audio and
      // grid_h = the token count, so a different clip of the same length never reuses a cached prefix.
      if (!audio_ptrs.empty()) {
        std::vector<int64_t> counts;
        for (const AudioPart* a : audio_ptrs) counts.push_back(a->tokens);
        r4dx::audio::ExpandedAudioPrompt expanded;
        try {
          expanded = r4dx::audio::ExpandAudioPlaceholders(full_tokens_i32, counts);
        } catch (const std::exception& e) {
          note_error(400);
          req.sink->OnError(400, std::string("audio content parts do not match the rendered prompt's own "
                                              "placeholders: ") + e.what());
          return;
        }
        full_tokens_i32 = std::move(expanded.tokens);
        pending_audio_spans = expanded.spans;
        pending_audio_ptrs = audio_ptrs;
        for (size_t i = 0; i < expanded.spans.size(); ++i) {
          r4dx::server::ImageKey key;
          key.content_hash = audio_ptrs[i]->content_hash;
          key.grid_t = -1;
          key.grid_h = expanded.spans[i].tokens;
          key.grid_w = 0;
          key.token_offset = expanded.spans[i].offset;
          image_keys.push_back(key);
        }
      }
    } else {
      // Raw prompt: never trust literal special-token surface forms in caller-supplied text.
      const std::vector<r4dx::TokenId> raw_tokens = tok_->encode(req.raw_prompt, /*parse_special=*/false);
      // Gemma 4 trains with a leading <bos> (docs/gemma4-semantics.md; the chat template emits it as
      // text, a raw prompt has no template): prepend it once. Qwen: nothing is added.
      if (dialect.bos_on_raw_prompt && tok_->bos_id() != r4dx::kNoToken) {
        full_tokens_i32.push_back(static_cast<int32_t>(tok_->bos_id()));
      }
      full_tokens_i32.insert(full_tokens_i32.end(), raw_tokens.begin(), raw_tokens.end());
    }

    if (rec != nullptr) rec->prompt_tokens = static_cast<int64_t>(full_tokens_i32.size());
    if (full_tokens_i32.empty()) {
      note_error(400);
      req.sink->OnError(400, "prompt rendered to zero tokens");
      return;
    }
    // Batch mode: a prompt that fills a whole slot leaves no position for the first decoded token (BatchImport refuses it), so the limit is
    // one token lower there.
    if (static_cast<int64_t>(full_tokens_i32.size()) > ctx_limit - (port != nullptr ? 1 : 0)) {
      note_error(400);
      req.sink->OnError(400, "prompt (" + std::to_string(full_tokens_i32.size()) +
                                  " tokens, including any spliced image tokens) exceeds " +
                                  (port != nullptr && ctx_limit < MaxCtx()
                                       ? "the batch context --batch-ctx (" + std::to_string(ctx_limit) + ")"
                                       : "--max-ctx (" + std::to_string(MaxCtx()) + ")"));
      return;
    }
    // --request-log-tokens: from here on the request has a prompt the model will see. One host copy of
    // it; the decode loops below only push ints into `toks` (null, so nothing at all, without the flag).
    if (rec != nullptr && opts_.request_log_tokens) {
      toks = &rec->tokens.emplace();
      toks->prompt_ids = full_tokens_i32;
      toks->top_p = static_cast<double>(req.sampling.top_p);
      toks->top_k = req.sampling.top_k;
      toks->min_p = static_cast<double>(req.sampling.min_p);
      if (req.sampling.has_seed) toks->seed = req.sampling.seed;
    }

    // DFlash2 self-speculative decode (docs/dflash2.md, docs/sampling.md section 9/10, Milestone 6
    // stage S3): runs at ANY temperature now -- mutually exclusive with MTP below (--dflash/--mtp
    // are rejected together at the arg-parse layer, so at most one of use_mtp/use_dflash is ever
    // true). model->DflashEnabled() is private to r4dx::model::Model in the CLI's own header, so
    // this uses the same "was the drafter loaded" signal DecodeStepDflashGreedy/Sampled themselves
    // throw on -- opts_.model_opts.dflash_draft_k > 0 is set if and only if Model::Load was given a
    // non-empty dflash_container (cli_args.h/server_args.h's own mutual-exclusion + range checks
    // already guarantee this pairing holds).
    //
    // Computed HERE, before this request's prefill, because it also drives the drafter-injection
    // toggle immediately below -- the decode loop further down just reads it again.
    const bool use_dflash = !opts_.model_opts.dflash_container.empty() && (port == nullptr || model->DflashEnabled());
    // Per-request drafter-injection toggle (model.h's SetDflashInjectionEnabled). Every request that
    // has a drafter loaded now uses it -- greedy via DecodeStepDflashGreedy, sampled via
    // DecodeStepDflashSampled (docs/sampling.md section 9.2's lossless sample-and-match) -- so
    // injection is simply always enabled whenever a drafter is configured; this call and the ring
    // gap tolerance mechanism it feeds (model.cpp's DflashDraft cold-ring handling) are otherwise
    // unchanged from before this stage. Set before Prefill so the whole request -- prefill chunks
    // and plain decode steps alike -- runs with the right policy, and set on BOTH the prefix-reuse
    // and the Reset()+reprefill path (this line precedes both). Under TP it is a host-only store on
    // the facade, legal while the group awaits recovery (docs/tp.md 2.4): it must not throw here,
    // before the Reset() below that recovers the group after a failed request (8.4).
    if (!opts_.model_opts.dflash_container.empty()) {
      model->SetDflashInjectionEnabled(use_dflash);
    }
    // Repetition penalty (docs/lfm2-plan.md 5.4) runs on the host over a full-logits step (below); the
    // speculative paths verify draft rows on the device and have no such hook. 1.0 (the default and what every
    // Qwen/Gemma request carries) never gets here.
    if (req.sampling.repetition_penalty != 1.0f && (use_dflash || model->MtpEnabled())) {
      note_error(400);
      req.sink->OnError(400, "repetition_penalty != 1 is not supported together with speculative decode "
                              "(--mtp / --dflash)");
      return;
    }
    // ... nor under --batch: a batched step returns one token per slot, never the full logits row the penalty needs
    // (BatchPort::DecodeStep refuses), so say so up front instead of failing mid-request.
    if (req.sampling.repetition_penalty != 1.0f && port != nullptr) {
      note_error(400);
      req.sink->OnError(400, "repetition_penalty != 1 is not supported in batched serving (--batch)");
      return;
    }

    // Prefix reuse (task point 2): continue from the existing KV/GDN state if `full_tokens_i32`
    // extends what's already fed; otherwise Model::Reset() (re-zero GDN/KV/MTP state in place,
    // milliseconds -- NOT a full Model::Load(), see model.h's Reset() doc comment and this
    // stage's own measurement below) and re-prefill from scratch. Image-aware (docs/vision.md
    // "Prefix reuse across a turn that contained an image"): `image_keys` is this request's own
    // per-image fingerprint list, so two requests carrying two DIFFERENT pictures at the same
    // (identical, since every placeholder is the same token id) position never reuse each other's
    // KV state -- PrefixState::Plan refuses and this falls to the Reset()+reprefill branch below.
    //
    // Prompt checkpoint (docs/server.md "Prefix cache", --prompt-checkpoint): when the new prompt
    // does not re-tokenize to the whole committed sequence -- the replayed reply differs from what
    // was generated, e.g. the chat template trimmed its leading space -- but does extend the
    // previous PROMPT, the model returns to the state it saved right after prefilling that prompt
    // and only the rest is fed.
    std::vector<int32_t> new_tokens_i32;
    double reset_ms = -1.0;    // -1 == no reset happened this request (prefix extended)
    double restore_ms = -1.0;  // -1 == no checkpoint restore this request
    int64_t skip = 0;        // tokens of full_tokens_i32 NOT re-fed this request (the fed prefix)
    bool tp_recovered = false;  // this request's Reset() recovered a TP group (docs/tp.md 2.5)
    // After a failed request prefix_ refuses every prompt until the next Commit() (prefix_state.h's
    // needs_reset_, docs/tp.md 8.4), so this request takes the Reset() branch: under TP that
    // Reset() is what recovers a group an earlier error left in kNeedsRecovery.
    std::optional<PrefixState::Reuse> reuse = prefix.Plan(full_tokens_i32, image_keys);
    if (reuse) {
      if (reuse->from_checkpoint) {
        const auto r0 = Clock::now();
        model->RestoreCheckpoint();
        restore_ms = Seconds(r0, Clock::now()) * 1000.0;
      }
      skip = static_cast<int64_t>(full_tokens_i32.size() - reuse->tail.size());
      new_tokens_i32 = std::move(reuse->tail);
    } else {
      tp_recovered = tp_diag != nullptr &&
                     tp_diag->GroupHealth() == r4dx::model::TpDiagnostics::Health::kNeedsRecovery;
      const auto r0 = Clock::now();
      model->Reset();
      const auto r1 = Clock::now();
      reset_ms = Seconds(r0, r1) * 1000.0;
      prefix.Clear();
      new_tokens_i32.assign(full_tokens_i32.begin(), full_tokens_i32.end());
      skip = 0;
    }
    if (rec != nullptr) {
      // cached_tokens = the prompt's leading tokens the model state already held (`skip`);
      // prompt_n = the rest, what Prefill is fed -- timings.prompt_n, below.
      rec->cached_tokens = skip;
      rec->prompt_n = static_cast<int64_t>(new_tokens_i32.size());
      rec->full_reset = reset_ms >= 0.0;
      rec->checkpoint_restore = restore_ms >= 0.0;
      if (reset_ms >= 0.0) rec->reset_ms = reset_ms;
      if (restore_ms >= 0.0) rec->restore_ms = restore_ms;
      rec->speculative = use_dflash ? "dflash" : (model->MtpEnabled() ? "mtp" : "none");
      if (toks != nullptr) {
        if (use_dflash) toks->draft_k = opts_.model_opts.dflash_draft_k;
        else if (model->MtpEnabled()) toks->draft_k = opts_.model_opts.mtp_draft_k;
      }
    }

    // Vision: only a span AT OR PAST the already-fed prefix boundary needs its rows spliced THIS
    // request -- an older image's rows are already resident in the model's real KV/GDN state from
    // the turn that first fed them, so re-encoding it here would be pure waste (the deliverable's
    // own "does NOT re-encode the image" requirement) as well as wrong (there is no position in
    // `new_tokens_i32` for it to land on). EncodeImages runs once per NEW image (simplicity over
    // batching -- a request rarely carries more than a couple), timed together for `timings.
    // image_n`/`image_ms`.
    image_embeds_owned.reserve(pending_image_spans.size());
    for (size_t i = 0; i < pending_image_spans.size(); ++i) {
      const auto& sp = pending_image_spans[i];
      if (sp.offset < skip) continue;  // already fed on an earlier turn -- no re-encode
      const ImagePart& img = *pending_image_ptrs[i];
      r4dx::model::ImageRows embeds;
      r4dx::vision::VisionEncodeStats stats;
      const auto e0 = Clock::now();
      model->EncodeImages(img.pixel_values.data(), sp.grid.PatchCount(), {sp.grid}, &embeds, &stats);
      const auto e1 = Clock::now();
      image_encode_count += 1;
      image_encode_ms_total += Seconds(e0, e1) * 1000.0;
      r4dx::model::ImageSpan ms;
      ms.offset = sp.offset - skip;
      ms.tokens = sp.tokens;
      ms.grid = sp.grid;
      ms.embeds = embeds.data();
      // docs/tp.md 8.3: false at --tp 1 (device rows, the pre-TP D2D splice); true under TP, where
      // rank 0's encode came back as host rows that every rank splices with an H2D copy.
      ms.embeds_on_host = embeds.on_host();
      image_spans.push_back(ms);
      image_embeds_owned.push_back(std::move(embeds));
    }

    // Audio: embed (CPU RMSNorm + Linear, ~0.3 s for a 30 s clip) every clip that starts in the tail this request
    // feeds; a clip inside the reused prefix already sits in the KV cache.
    audio_rows_owned.reserve(pending_audio_spans.size());
    for (size_t i = 0; i < pending_audio_spans.size(); ++i) {
      const auto& sp = pending_audio_spans[i];
      if (sp.offset < skip) continue;
      audio_rows_owned.push_back(model->EncodeAudio(pending_audio_ptrs[i]->frames.data(), sp.tokens));
      r4dx::model::AudioRowSpan as;
      as.offset = sp.offset - skip;
      as.tokens = sp.tokens;
      as.rows = audio_rows_owned.back().data();
      audio_row_spans.push_back(as);
    }

    int64_t max_tokens = req.max_tokens;
    const int64_t ctx_budget = ctx_limit - static_cast<int64_t>(full_tokens_i32.size());
    if (max_tokens > ctx_budget) max_tokens = std::max<int64_t>(0, ctx_budget);

    // Where generated text starts relative to reasoning (task M1-14): the dialect decides from the
    // resolved thinking flag and the rendered prompt's tail. Qwen: in reasoning when thinking is on
    // (the prompt ends "<think>\n"), else answer -- exactly the old `enable_thinking` rule. Gemma: the
    // model opens its own span unless the prompt already did (thinking on after a tool response).
    // /v1/completions renders nothing and never splits.
    const ReasoningSplitter::StartState reasoning_start =
        req.kind == RequestKind::kChat ? dialect.ReasoningStart(enable_thinking, rendered)
                                       : ReasoningSplitter::StartState::kAnswer;
    req.sink->OnStart(static_cast<int64_t>(full_tokens_i32.size()),
                      req.kind == RequestKind::kChat && !structured && dialect.ReasoningOpenInPrompt(enable_thinking, rendered));

    // --prompt-checkpoint: the state after the first `ckpt_len` tokens of this prompt is saved for
    // the next request's Plan() -- after a prefill, before any decode step moves the GDN state into a
    // speculative window slot (model.h's SaveCheckpoint). That is the prompt's end, or `ckpt_back`
    // tokens before it, which splits this prefill in two around the save. The split needs this
    // request to feed more than those tokens itself (see below for a tail that short) and every
    // image span in the first half (the held-back token is the "\n" of "<think>\n", never one).
    //
    // A tail no longer than ckpt_back cannot be split -- a regenerate of a thinking prompt: the restore
    // put the model back at the checkpoint, one token before the prompt's end, and only that token is
    // left. Saving at the end would replace a checkpoint that already sits where it should with one
    // at the very boundary ckpt_back exists to avoid, so the one the model holds is kept: a restore
    // does not consume it, and on any reuse path it is still a prefix of this prompt.
    const bool checkpointed = opts_.model_opts.prompt_checkpoint;
    const bool tail_too_short = static_cast<int64_t>(new_tokens_i32.size()) <= ckpt_back;
    const bool keep_checkpoint = checkpointed && tail_too_short && prefix.has_checkpoint();
    int64_t back = checkpointed && !tail_too_short ? ckpt_back : 0;
    const auto head_n = [&] { return new_tokens_i32.size() - static_cast<size_t>(back); };
    for (const auto& s : image_spans) {
      if (static_cast<size_t>(s.offset + s.tokens) > head_n()) back = 0;
    }
    for (const auto& s : audio_row_spans) {
      if (static_cast<size_t>(s.offset + s.tokens) > head_n()) back = 0;
    }
    const size_t ckpt_len =
        keep_checkpoint ? prefix.checkpoint().size() : full_tokens_i32.size() - static_cast<size_t>(back);
    double prefill_seconds = 0.0;
    double ckpt_ms = -1.0;
    // PrefillMultimodal with an EMPTY span list is byte-identical to Prefill() (that method's own
    // doc comment: the exact pre-vision code path, no extra upload, no extra kernel, the single-row
    // rope entry point) -- so this call-site unification carries no text-only-behavior regression
    // risk. A text-only second half after an image goes through Prefill, as any text-only tail does.
    auto prefill = [&](const std::vector<int32_t>& ids, const std::vector<r4dx::model::ImageSpan>& spans,
                       const std::vector<r4dx::model::AudioRowSpan>& aspans) {
      const auto a = Clock::now();
      std::vector<float> out = !aspans.empty() ? model->PrefillAudio(ids, aspans)
                               : spans.empty() ? model->Prefill(ids)
                                               : model->PrefillMultimodal(ids, spans);
      prefill_seconds += Seconds(a, Clock::now());
      return out;
    };
    auto save = [&] {
      const auto a = Clock::now();
      model->SaveCheckpoint();
      ckpt_ms = Seconds(a, Clock::now()) * 1000.0;
    };
    std::vector<float> logits;
    if (back > 0) {
      const auto split = new_tokens_i32.begin() + static_cast<ptrdiff_t>(head_n());
      prefill(std::vector<int32_t>(new_tokens_i32.begin(), split), image_spans, audio_row_spans);
      save();
      logits = prefill(std::vector<int32_t>(split, new_tokens_i32.end()), {}, {});
    } else {
      logits = prefill(new_tokens_i32, image_spans, audio_row_spans);
      if (checkpointed && !keep_checkpoint) save();
    }

    r4dx::kernels::SampleParams sp;
    sp.temperature = req.sampling.temperature;
    sp.top_k = req.sampling.top_k;
    sp.top_p = req.sampling.top_p;
    sp.min_p = req.sampling.min_p;
    sp.repetition_penalty = req.sampling.repetition_penalty;
    const uint64_t seed_used =
        req.sampling.has_seed ? req.sampling.seed : std::random_device{}();
    std::mt19937_64 rng = r4dx::kernels::MakeRng(seed_used);
    // One seeded rng per request (stage S3): the request's own seed when given, otherwise today's
    // behavior (a fresh std::random_device seed each time, above) -- unchanged either way. Every
    // sampling path below (plain, MTP, DFlash2) draws from this SAME generator, exactly one draw per
    // emitted token (docs/sampling.md design point A), which is what keeps a seeded sampled request
    // reproducible run to run at a fixed speculation setting (docs/sampling.md section 11).
    const bool greedy = req.sampling.temperature <= 0.0f;

    auto decoder = tok_->make_stream_decoder(/*skip_special_tokens=*/true);
    // Gemma 4: generation_config.json's [1, 106, 50] (<eos>, <turn|>, <|tool_response>); Qwen: the
    // tokenizer's own list, as before.
    const std::vector<int32_t>& eos_ids = dialect.eos_ids.empty() ? tok_->eos_ids() : dialect.eos_ids;
    auto is_eos = [&](int32_t id) {
      for (int32_t e : eos_ids) {
        if (e == id) return true;
      }
      return false;
    };

    // generated_tokens: tokens actually shown to the client (usage.completion_tokens).
    // committed_tokens: tokens actually fed into model_'s real KV/GDN state this turn -- see
    // prefix_state.h's file comment for why these two can differ (MTP round stopping mid-vector).
    std::vector<int32_t> generated_tokens;
    std::vector<int32_t> committed_tokens;
    std::string accumulated;
    std::string finish_reason = "length";
    // Set by EmitToken (via its stop_match_pos out-param) the moment a --stop string matches;
    // std::string::npos means no stop matched. `accumulated` itself keeps growing past this point
    // (EmitToken only trims what it STREAMS, see its own comment) -- the tool_mode block below
    // must re-trim at this boundary before re-deriving its response from `accumulated`, or it
    // echoes the stop text (and anything decoded in the same token after it) back to the client
    // (review finding, 2026-09-20).
    size_t stop_match_pos = std::string::npos;

    // Reasoning-span bookkeeping (task item 5, "reasoning_content"): tracks, in `accumulated`'s
    // own character-offset space, whether/where the "</think>" close tag has appeared -- purely so
    // (a) the stop-string search inside EmitToken can be confined to the ANSWER part only
    // (`stop_search_floor`, see EmitToken's own doc comment for why) and (b)
    // usage.completion_tokens_details.reasoning_tokens can be computed in TOKEN space (the
    // sink-level ReasoningSplitter, response_sink.h, only ever sees decoded TEXT, so it cannot
    // count tokens itself). `stop_search_floor` starts at `npos` (skip stop matching entirely) for
    // a thinking-enabled request and 0 (no restriction) otherwise, byte-for-byte preserving
    // today's behavior when thinking is off.
    //
    // Dialect-aware (task M1-14): a ReasoningLocator over the dialect's syntax replaces the literal
    // "</think>" / `+ 8` arithmetic. For Qwen it is the same computation (start in reasoning when
    // thinking is on, the close tag's end position, answer-from-byte-0 when thinking is off). For
    // Gemma the start may be undecided (kPending: the generated text is still a proper prefix of
    // "<|channel>thought\n"), which counts as "reasoning may be open" until the first bytes decide it.
    ReasoningLocator locator(dialect.reasoning, reasoning_start);
    bool reasoning_open = locator.reasoning_open();
    int64_t reasoning_tokens = 0;
    // Inkling-2 / Glimmer (structured): the typed-part parser fed by `forward` below. `reasoning_start` is kAnswer for both
    // dialects, so the locator above is inert (no reasoning-gated stop search, think_end 0); usage.reasoning_tokens is counted
    // from the parser's thinking state instead. Tool calls are collected and delivered once, before OnDone, exactly like the
    // other dialects'. Both parsers emit the engine's one structured event shape (GlimmerStreamParser::Event is that alias).
    Inkling2StreamParser inkling_parser;
    GlimmerStreamParser glimmer_parser;
    const bool structured_glimmer = dialect.kind == DialectKind::kGlimmer;
    if (structured_glimmer && !enable_thinking) {
      (void)glimmer_parser.Push(" to=user<|message|>");
    }
    auto StructuredPush = [&](std::string_view piece) {
      return structured_glimmer ? glimmer_parser.Push(piece) : inkling_parser.Push(piece);
    };
    auto StructuredFinish = [&] { return structured_glimmer ? glimmer_parser.Finish() : inkling_parser.Finish(); };
    auto StructuredInThinking = [&] {
      return structured_glimmer ? glimmer_parser.in_thinking() : inkling_parser.in_thinking();
    };
    std::vector<ToolCallOut> structured_calls;
    bool structured_prev_thinking = false;
    size_t structured_counted = 0;
    auto DispatchStructured = [&](const std::vector<Inkling2StreamParser::Event>& events) {
      for (const auto& ev : events) {
        switch (ev.kind) {
          case Inkling2StreamParser::Event::Kind::kReasoning:
            req.sink->OnReasoningDelta(ev.text);
            break;
          case Inkling2StreamParser::Event::Kind::kContent:
            req.sink->OnToken(ev.text);
            break;
          case Inkling2StreamParser::Event::Kind::kToolCall:
            structured_calls.push_back(ToolCallOut{GenerateRequestId("call_"), ev.call.name, ev.call.arguments_json});
            break;
        }
      }
    };
    size_t stop_search_floor = reasoning_open ? std::string::npos : 0;
    // The offset in `accumulated` of the first byte AFTER "</think>" -- the same position
    // `stop_search_floor` ends up holding, tracked separately because the two answer very different
    // questions (one bounds the stop-string search, the other tells the tool-call stream gate below
    // where the ANSWER text it may gate actually starts) and nothing should silently couple them.
    // `0` from the start when thinking is off: the whole generation is answer text then.
    size_t think_end = reasoning_open ? std::string::npos : 0;
    auto NoteReasoningProgress = [&]() {
      if (structured) {
        // A token is a reasoning token when it opened, sat inside, or closed a thinking part (called after every generated token).
        const bool now = StructuredInThinking();
        if (structured_counted < generated_tokens.size()) {
          if (structured_prev_thinking || now) ++reasoning_tokens;
          structured_counted = generated_tokens.size();
        }
        structured_prev_thinking = now;
        return;
      }
      if (!reasoning_open) return;
      locator.Update(accumulated);
      if (locator.reasoning_open()) return;
      reasoning_open = false;
      // 0 = no reasoning span at all (Gemma answered directly): nothing to count.
      reasoning_tokens = locator.reasoning_end() == 0 ? 0 : static_cast<int64_t>(generated_tokens.size());
      stop_search_floor = locator.reasoning_end();  // Qwen: the end of "</think>", as before
      think_end = locator.reasoning_end();
    };

    // Tool calls (docs/server.md's "Tool calls" streaming decision): a request that offers tool
    // definitions gets its generation parsed for "<tool_call>" spans once, at the end, out of the
    // fully-accumulated text (the `tool_mode` block far below) -- that part is unchanged. What the
    // CLIENT sees while that generation is still running now depends on whether it asked to stream:
    //
    //   * no `tools` at all            -- straight per-token streaming, completely unaffected.
    //   * `tools` + "stream": false    -- nothing is delivered live (there is no live anything on a
    //                                     non-streaming request); the whole response is re-derived
    //                                     from `accumulated` afterwards, byte-for-byte as before.
    //   * `tools` + "stream": true     -- LIVE per-token content deltas, gated by ToolStreamGate
    //                                     (tool_stream_gate.h) so the stream shuts off the instant a
    //                                     real "<tool_call>" opener appears and no client ever sees
    //                                     even a partial "<tool_" prefix of one. Previously this
    //                                     case buffered the whole generation too, which made every
    //                                     turn of a client that always sends `tools` (Unsloth
    //                                     Studio does) arrive in one lump after the fact.
    const bool tool_mode = req.kind == RequestKind::kChat && !req.tools.empty() && !structured;
    const bool live_tool_stream = tool_mode && req.stream;

    // Raw-offset bookkeeping for `live_tool_stream`. The sink is fed RAW generated bytes exactly as
    // a no-tools request would feed it -- thinking span, "</think>" tag and all -- because
    // BufferingSink/StreamingSink run their own ReasoningSplitter over that same byte stream
    // (response_sink.h) and must see it intact to split reasoning_content from content. Only the
    // ANSWER half runs through the gate, and since the gate can only ever hold back a SUFFIX of the
    // stream, "how much raw text is safe to forward" collapses to a single monotonically advancing
    // watermark over `accumulated`.
    size_t forwarded = 0;    // bytes of `accumulated` already handed to req.sink->OnToken
    size_t streamable = 0;   // bytes of `accumulated` eligible to be streamed at all (stop-trimmed)
    // Offset of the first byte the gate is fed -- i.e. where the string the end-of-generation
    // ParseToolCalls call will see begins inside `accumulated`. With thinking off that is simply 0
    // (no tag, no blank-line skip, the whole generation is answer text and the sinks append it
    // verbatim); with thinking on it is only known once the tag AND the first byte that survives
    // ReasoningSplitter's leading-blank-line skip have both arrived.
    size_t answer_begin = reasoning_open ? std::string::npos : 0;
    size_t gate_fed = 0;     // answer bytes already pushed into `gate`
    ToolStreamGate gate(dialect.tool_open);  // Qwen: "<tool_call>", the gate's own default
    auto FlushGated = [&](bool finishing) {
      // Keep `think_end` current before using it: a single decoded piece can carry the close tag
      // AND answer text (even an entire "<tool_call>" opener) at once, so waiting for the call
      // site's own NoteReasoningProgress() below would forward answer bytes the gate never saw.
      // Idempotent -- it returns immediately once the tag has been found.
      NoteReasoningProgress();
      size_t safe = streamable;  // still inside the thinking span: no answer text exists yet
      if (think_end != std::string::npos) {
        if (answer_begin == std::string::npos) {
          // Skip the blank lines right after the tag exactly as ReasoningSplitter does, so the gate
          // is fed the same `rest` string the end-of-generation split produces. The skip is only
          // final once a non-newline byte shows up; until then every byte so far is one the sink's
          // own splitter will drop, so forwarding it raw is free. (ReasoningLocator::AnswerBegin: the
          // same skip, and none when the answer began without a close tag.)
          answer_begin = locator.AnswerBegin(accumulated, streamable);
        }
        if (answer_begin != std::string::npos) {
          if (streamable > answer_begin + gate_fed) {
            gate.Push(accumulated.substr(answer_begin + gate_fed,
                                          streamable - (answer_begin + gate_fed)));
            gate_fed = streamable - answer_begin;
          }
          if (finishing) gate.Finish();
          safe = answer_begin + gate.streamed_bytes();
        }
      }
      if (safe > forwarded) {
        req.sink->OnToken(accumulated.substr(forwarded, safe - forwarded));
        forwarded = safe;
      }
    };
    // The one per-request router every EmitToken call below hands its surviving text to.
    auto forward = [&](const std::string& text) {
      if (structured) {
        DispatchStructured(StructuredPush(text));
        return;
      }
      if (!tool_mode) {
        req.sink->OnToken(text);
        return;
      }
      if (!live_tool_stream) return;  // non-streaming + tools: buffered whole, delivered at the end
      streamable += text.size();
      // Mirror the `tool_parse_source` re-trim the tool_mode block does, so nothing at or past a
      // matched --stop string is streamed once the match is known -- in practice this is the
      // decoder's own `flush()` tail, the only text forwarded after EmitToken has written
      // `stop_match_pos`. It cannot un-send a --stop string that only completed ACROSS a token
      // boundary (EmitToken's 63-byte lookback can match at a position the client already has):
      // that is the same inherent streaming limitation a request with no `tools` has, and the
      // `min()` guard where `still_owed` is computed below keeps it from turning into duplicated
      // content. The non-streaming path re-derives everything from `accumulated` and is exact.
      if (stop_match_pos != std::string::npos && streamable > stop_match_pos) {
        streamable = stop_match_pos;
      }
      FlushGated(/*finishing=*/false);
    };

    // MTP (docs/mtp.md, docs/sampling.md section 9/10, stage S3): any request on a Model actually
    // Load()'d with mtp_draft_k>0 takes the speculative path now, greedy or sampled -- everything
    // else (MTP disabled at startup, or DFlash2 active instead) is plain decode, byte-for-byte the
    // pre-existing loop below for a greedy request. Mirrors src/cli/main.cpp's RunTurn `args.mtp > 0`
    // gate exactly.
    const bool use_mtp = model->MtpEnabled();
    int64_t mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
    // `use_dflash` is computed above, before the prefill, because it also gates this request's
    // drafter injection (see its own comment there).
    int64_t dflash_rounds = 0, dflash_drafted = 0, dflash_accepted = 0;

    const auto d0 = Clock::now();
    if (use_dflash) {
      const int64_t draft_k = opts_.model_opts.dflash_draft_k;
      int32_t next = greedy
                          ? r4dx::kernels::Argmax(logits.data(), static_cast<int64_t>(logits.size()))
                          : r4dx::kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()),
                                                   sp, rng);
      bool stopped = false;
      if (is_eos(next)) {
        finish_reason = "stop";
        stopped = true;
      } else {
        generated_tokens.push_back(next);
        if (EmitToken(req, decoder, accumulated, next, forward, &stop_match_pos, stop_search_floor)) {
          finish_reason = "stop";
          stopped = true;
        }
        NoteReasoningProgress();
      }
      while (!stopped && static_cast<int64_t>(generated_tokens.size()) < max_tokens) {
        if (req.sink->IsCancelled()) {
          finish_reason = "cancelled";
          break;
        }
        int64_t walk_len = 0;
        // Greedy: DecodeStepDflashGreedy, byte-identical to before this stage. Sampled: sample-and-
        // match rejection sampling (DecodeStepDflashSampled, docs/sampling.md section 9.2) -- for a
        // fixed seed this emits the same sequence as the plain sampled branch below.
        const std::vector<int32_t> round =
            greedy ? model->DecodeStepDflashGreedy(next, draft_k, opts_.dflash_p_min,
                                                     opts_.dflash_n_min, &walk_len)
                   : model->DecodeStepDflashSampled(next, draft_k, opts_.dflash_p_min,
                                                      opts_.dflash_n_min, sp, rng, &walk_len);
        ++dflash_rounds;
        dflash_drafted += walk_len;
        dflash_accepted += static_cast<int64_t>(round.size()) - 1;  // last token is never a draft
        if (toks != nullptr) {
          toks->round_drafted.push_back(static_cast<int32_t>(walk_len));
          toks->round_accepted.push_back(static_cast<int32_t>(round.size()) - 1);
        }
        // Same "compute the commit decision up front, atomically" contract as the MTP branch below
        // -- ProcessMtpRound is speculation-family-agnostic (mtp_round.hpp's own file comment).
        const r4dx::model::MtpRoundResult outcome = r4dx::model::ProcessMtpRound(
            round, is_eos, max_tokens - static_cast<int64_t>(generated_tokens.size()));
        committed_tokens.push_back(next);
        committed_tokens.insert(committed_tokens.end(), outcome.committed.begin(),
                                 outcome.committed.end());
        for (int32_t tok : outcome.displayed) {
          generated_tokens.push_back(tok);
          next = tok;
          if (EmitToken(req, decoder, accumulated, tok, forward, &stop_match_pos, stop_search_floor)) {
            finish_reason = "stop";
            stopped = true;
            NoteReasoningProgress();
            break;
          }
          NoteReasoningProgress();
        }
        if (!stopped) {
          if (outcome.hit_eos) {
            finish_reason = "stop";
            stopped = true;
          } else if (outcome.hit_max_tokens) {
            stopped = true;
          }
        }
      }
    } else if (use_mtp) {
      const int64_t draft_k_max = opts_.model_opts.mtp_draft_k;
      r4dx::model::MtpAdaptiveController adaptive(draft_k_max);
      int32_t next = greedy
                          ? r4dx::kernels::Argmax(logits.data(), static_cast<int64_t>(logits.size()))
                          : r4dx::kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()),
                                                   sp, rng);
      bool stopped = false;
      if (is_eos(next)) {
        finish_reason = "stop";
        stopped = true;
      } else {
        generated_tokens.push_back(next);
        if (EmitToken(req, decoder, accumulated, next, forward, &stop_match_pos, stop_search_floor)) {
          finish_reason = "stop";
          stopped = true;
        }
        NoteReasoningProgress();
      }
      while (!stopped && static_cast<int64_t>(generated_tokens.size()) < max_tokens) {
        if (req.sink->IsCancelled()) {
          finish_reason = "cancelled";
          break;
        }
        const int64_t remaining = max_tokens - static_cast<int64_t>(generated_tokens.size());
        const int64_t k_step = std::min(adaptive.NextK(), remaining - 1);
        // Greedy: DecodeStepMtpGreedy, byte-identical to before this stage. Sampled: sample-and-match
        // rejection sampling (DecodeStepMtpSampled, docs/sampling.md section 9).
        const std::vector<int32_t> round = greedy ? model->DecodeStepMtpGreedy(next, k_step)
                                                   : model->DecodeStepMtpSampled(next, k_step, sp, rng);
        const int64_t accepted = static_cast<int64_t>(round.size()) - 1;  // last token is never a draft
        adaptive.RecordRound(k_step, accepted);
        ++mtp_rounds;
        mtp_drafted += k_step;
        mtp_accepted += accepted;
        if (toks != nullptr) {
          toks->round_drafted.push_back(static_cast<int32_t>(k_step));
          toks->round_accepted.push_back(static_cast<int32_t>(accepted));
        }
        // `next` (this call's own token_id argument) is now committed -- see prefix_state.h/
        // model.h's Reset() comment. ProcessMtpRound (src/model/mtp_round.hpp) computes the rest
        // of `round` that is ALSO unconditionally committed by the atomic call above, independent
        // of how far the display/EmitToken loop below gets (max-tokens, an EOS candidate that
        // isn't round's own last element, or a --stop string match mid-round all end that loop
        // early) -- see that header's file comment for why this must be computed up front rather
        // than incrementally inside a loop that can `break` (docs/mtp.md's "mid-round" gap).
        const r4dx::model::MtpRoundResult outcome = r4dx::model::ProcessMtpRound(
            round, is_eos, max_tokens - static_cast<int64_t>(generated_tokens.size()));
        committed_tokens.push_back(next);
        committed_tokens.insert(committed_tokens.end(), outcome.committed.begin(),
                                 outcome.committed.end());
        for (int32_t tok : outcome.displayed) {
          generated_tokens.push_back(tok);
          next = tok;
          if (EmitToken(req, decoder, accumulated, tok, forward, &stop_match_pos, stop_search_floor)) {
            finish_reason = "stop";
            stopped = true;
            NoteReasoningProgress();
            break;
          }
          NoteReasoningProgress();
        }
        if (!stopped) {
          if (outcome.hit_eos) {
            finish_reason = "stop";
            stopped = true;
          } else if (outcome.hit_max_tokens) {
            stopped = true;
          }
        }
      }
    } else if (sp.repetition_penalty != 1.0f) {
      // HF repetition penalty (docs/lfm2-plan.md 5.4): every distinct token of the prompt AND of this
      // generation has its logit scaled (negative: x p, else: / p) BEFORE temperature/top-k/top-p, and
      // greedy decoding is penalized too (HF applies the processor in every mode). The device
      // fast paths (argmax / row summary) never see the raw row, so this branch takes the full-logits step
      // (TextModel::DecodeStep: one [vocab] row per token; ~0.5 MB for LFM2) and penalizes on the host
      // with the same rule r4dx_apply_repetition_penalty_f32 implements. One draw per sampled token, none
      // when greedy -- as the loops below. Only reached with a penalty != 1, so Qwen/Gemma are untouched.
      const int64_t vocab = static_cast<int64_t>(logits.size());
      r4dx::kernels::SeenTokens seen(vocab);
      seen.AddAll(full_tokens_i32);
      seen.Apply(logits.data(), vocab, sp.repetition_penalty);
      int32_t next = r4dx::kernels::Sample(logits.data(), vocab, sp, rng);
      for (int64_t step = 0; step < max_tokens; ++step) {
        if (req.sink->IsCancelled()) {
          finish_reason = "cancelled";
          break;
        }
        const int32_t tok = next;
        if (is_eos(tok)) {
          finish_reason = "stop";
          break;
        }
        generated_tokens.push_back(tok);
        seen.Add(tok);
        const bool stop_hit = EmitToken(req, decoder, accumulated, tok, forward, &stop_match_pos, stop_search_floor);
        NoteReasoningProgress();
        // Feed `tok` regardless of stop_hit (committed_tokens must match the KV/GDN state).
        logits = model->DecodeStep(tok);
        committed_tokens.push_back(tok);
        seen.Apply(logits.data(), static_cast<int64_t>(logits.size()), sp.repetition_penalty);
        next = r4dx::kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()), sp, rng);
        if (stop_hit) {
          finish_reason = "stop";
          break;
        }
      }
    } else if (greedy) {
      // Plain greedy decode (temperature<=0). The first token is the host argmax of Prefill's full
      // row (Sample() at temperature<=0 is exactly Argmax, and draws nothing); every later one comes
      // from DecodeStepGreedy (docs/tp.md P5), which runs the same forward as DecodeStep and takes
      // the argmax on the device -- the same token, since the device argmax and the host Argmax share
      // the lowest-index tie-break -- instead of returning the whole [vocab] row. Under TP that
      // saves the per-token full-row gather (~1 MB through the host exchange); at --tp 1 it saves the
      // ~1 MB D2H and the host scan. The same forward calls, in the same order, as the DecodeStep
      // loop this replaced (docs/tp.md Appendix B N75 has the A/B that shows identical tokens).
      int32_t next = r4dx::kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()), sp, rng);
      for (int64_t step = 0; step < max_tokens; ++step) {
        if (req.sink->IsCancelled()) {
          finish_reason = "cancelled";
          break;
        }
        const int32_t tok = next;
        if (is_eos(tok)) {
          finish_reason = "stop";
          break;
        }
        generated_tokens.push_back(tok);
        // decode-t1 item 5 (docs/perf.md): the token's decode / stop-string scan / forward to the client
        // runs while the step that feeds it executes on the device (TextModel::DecodeStepGreedyOverlap;
        // before the step where that cannot overlap -- TP, Gemma, R4DX_DECODE_LEGACY=host). The
        // callback's own failure is held until `tok` is in committed_tokens, because the step has run
        // either way.
        bool stop_hit = false;
        std::exception_ptr emit_error;
        // Feed `tok` into the model regardless of stop_hit, so committed_tokens below accurately
        // reflects what the KV/GDN state actually holds (see prefix_state.h's file comment) -- the
        // token is real generated content, only its stop-marker tail text is withheld from the
        // client.
        next = model->DecodeStepGreedyOverlap(tok, [&] {
          try {
            stop_hit = EmitToken(req, decoder, accumulated, tok, forward, &stop_match_pos, stop_search_floor);
            NoteReasoningProgress();
          } catch (...) {
            emit_error = std::current_exception();
          }
        });
        committed_tokens.push_back(tok);
        if (emit_error) std::rethrow_exception(emit_error);
        if (stop_hit) {
          finish_reason = "stop";
          break;
        }
      }
    } else {
      // Plain sampled decode (docs/sampling.md section 8, stage S3): the device-row-summary fast
      // path (Model::DecodeStepSampled) instead of a full-vocab logits D2H every step -- this
      // milestone's whole point (docs/sampling.md's measured cost table). The FIRST token is sampled
      // from Prefill's already-returned full logits (unavoidable -- that vector is what Prefill
      // gives us, one draw); every subsequent token comes from DecodeStepSampled, also exactly one
      // draw each -- so a seeded request consumes exactly one draw per emitted token throughout,
      // same as the plain greedy loop above consumes none.
      int32_t next = r4dx::kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()), sp, rng);
      for (int64_t step = 0; step < max_tokens; ++step) {
        if (req.sink->IsCancelled()) {
          finish_reason = "cancelled";
          break;
        }
        const int32_t tok = next;
        if (is_eos(tok)) {
          finish_reason = "stop";
          break;
        }
        generated_tokens.push_back(tok);
        const bool stop_hit = EmitToken(req, decoder, accumulated, tok, forward, &stop_match_pos, stop_search_floor);
        NoteReasoningProgress();
        // Same "feed regardless of stop_hit" reasoning as the greedy branch above.
        next = model->DecodeStepSampled(tok, sp, rng);
        committed_tokens.push_back(tok);
        if (stop_hit) {
          finish_reason = "stop";
          break;
        }
      }
    }
    const std::string tail_text = decoder.flush();
    accumulated += tail_text;  // BEFORE forwarding it: the live-tool-stream router reads its
                                // watermark out of `accumulated` itself. Harmless when empty;
                                // needed below so tool-call parsing sees the full text even in the
                                // rare case generation stopped mid-codepoint.
    if (!tail_text.empty()) forward(tail_text);
    NoteReasoningProgress();  // covers the rare case where the close tag only completes via `flush`
    // Release whatever the gate is still holding back (a proper prefix of "<tool_call>" that
    // generation ended before completing -- see ToolStreamGate::Finish), so `gate.streamed_bytes()`
    // below is final before the remainder is computed against it.
    if (live_tool_stream) FlushGated(/*finishing=*/true);
    const auto d1 = Clock::now();
    const double decode_seconds = Seconds(d0, d1);
    // The client's disconnect flag, read BEFORE OnDone: a StreamingSink is Cancel()ed again by the
    // HTTP layer once a finished stream is released, which is not a disconnect.
    const bool client_gone = rec != nullptr && req.sink->IsCancelled();

    prefix.Commit(full_tokens_i32, committed_tokens, image_keys,
                   checkpointed ? std::optional<size_t>(ckpt_len) : std::nullopt);

    if (structured) {
      // End of generation (EOS, max_tokens, --stop, cancel): flush the parser's held bytes; a part cut off here keeps what was
      // streamed (reasoning / text), a cut-off tool call degrades to content (had_malformed). Then the tool calls, whole, once.
      DispatchStructured(StructuredFinish());
      std::vector<std::string> known_names;
      for (const auto& t : req.tools) {
        if (t.is_object() && t.contains("function") && t.at("function").is_object() &&
            t.at("function").contains("name") && t.at("function").at("name").is_string()) {
          known_names.push_back(t.at("function").at("name").get<std::string>());
        }
      }
      // The same "drop calls to undefined tools" rule the other dialects apply (DropUnknownToolCalls), noted as content.
      std::vector<ToolCallOut> kept;
      std::string dropped_note;
      for (auto& c : structured_calls) {
        const bool known = known_names.empty() ||
                           std::find(known_names.begin(), known_names.end(), c.name) != known_names.end();
        if (known) {
          kept.push_back(std::move(c));
        } else {
          dropped_note += "[dropped call to undefined tool '" + c.name + "': " + c.arguments_json + "]";
        }
      }
      if (!dropped_note.empty()) req.sink->OnToken(dropped_note);
      if (!kept.empty()) {
        req.sink->OnToolCalls(kept);
        if (finish_reason != "cancelled") finish_reason = "tool_calls";
      }
    }

    if (tool_mode) {
      // Parse this checkpoint's real tool-call surface syntax (src/server/tool_call_parser.h,
      // docs/server.md's "Tool calls") out of the fully-accumulated generation, then deliver
      // whatever content has not already gone out live followed by one complete tool_calls batch.
      // Robustness (task item 7): ParseToolCalls never throws --
      // malformed JSON in a parameter value degrades that value to a string, and a malformed
      // <tool_call> span degrades to literal content -- so this always produces a sane response,
      // never a crashed worker thread or a desynced stream, no matter how the model misbehaves.
      // Re-trim at the same boundary EmitToken used to decide what to STREAM (review finding,
      // 2026-09-20): `accumulated` itself always carries the full decoded text including a
      // matched --stop string (and anything decoded in the same token after it) -- parsing the
      // untrimmed string here would echo that stop text back via `parsed.content`, breaking
      // OpenAI's "the stop string terminates generation but is never itself returned" semantics
      // for any request combining `tools` and `stop`.
      std::string tool_parse_source =
          stop_match_pos != std::string::npos && stop_match_pos < accumulated.size()
              ? accumulated.substr(0, stop_match_pos)
              : accumulated;

      // reasoning_content in tool-call mode (task item 5d): strip the thinking span out of the
      // accumulated generation BEFORE tool-call parsing even runs, using the same ReasoningSplitter
      // class the sinks use for the per-piece streaming split -- fed the whole string in one Push()
      // call rather than piece by piece (ReasoningSplitter's own file comment on why one state
      // machine serves both). Two things come out of this: `rest` (the ANSWER text, which is
      // exactly what the live gate above was fed, byte for byte -- both skip the tag and the blank
      // lines right after it at the same offsets) and, for a NON-streaming request only, the
      // trimmed reasoning span. A live-streaming request has already delivered its reasoning as
      // per-piece `reasoning_content` deltas through the sink's own splitter (which saw the raw
      // "</think>" bytes the router forwarded), so calling the one-shot OnReasoningContent here too
      // would duplicate it.
      if (reasoning_start != ReasoningSplitter::StartState::kAnswer) {
        ReasoningSplitter splitter(dialect.reasoning, reasoning_start);
        std::string reasoning_raw;
        std::string rest;
        auto collect = [&](const std::vector<ReasoningSplitter::Event>& events) {
          for (const auto& ev : events) (ev.is_reasoning ? reasoning_raw : rest) += ev.text;
        };
        collect(splitter.Push(tool_parse_source));
        collect(splitter.Finish());
        if (!live_tool_stream) req.sink->OnReasoningContent(TrimReasoningWhitespace(reasoning_raw));
        tool_parse_source = std::move(rest);
      }

      r4dx::server::ToolCallParseResult parsed = r4dx::server::ParseToolCalls(tool_parse_source, dialect);
      std::vector<std::string> known_names;
      for (const auto& t : req.tools) {
        if (t.is_object() && t.contains("function") && t.at("function").is_object() &&
            t.at("function").contains("name") && t.at("function").at("name").is_string()) {
          known_names.push_back(t.at("function").at("name").get<std::string>());
        }
      }
      r4dx::server::DropUnknownToolCalls(parsed, known_names);

      // What is left to say. Non-streaming: all of it, exactly as before. Live stream: only the
      // tail the gate held back -- a malformed span the parser degraded to literal content, prose
      // that followed a call, a DropUnknownToolCalls note -- so that the concatenation of every
      // content delta the client received equals `parsed.content` byte for byte, which is precisely
      // what the non-streaming `message.content` would have been (tool_stream_gate.h's
      // ToolStreamRemainder, the same function tests/server/test_tool_stream_gate.cpp asserts that
      // invariant with).
      const std::string still_owed =
          live_tool_stream
              ? ToolStreamRemainder(
                    tool_parse_source.substr(0, std::min(gate.streamed_bytes(),
                                                          tool_parse_source.size())),
                    parsed.content)
              : parsed.content;
      if (!still_owed.empty()) req.sink->OnToken(still_owed);
      if (!parsed.tool_calls.empty()) {
        std::vector<ToolCallOut> tool_calls_out;
        tool_calls_out.reserve(parsed.tool_calls.size());
        for (auto& c : parsed.tool_calls) {
          tool_calls_out.push_back(ToolCallOut{GenerateRequestId("call_"), c.name, c.arguments_json});
        }
        req.sink->OnToolCalls(tool_calls_out);
        // A client mid-stream disconnect ("cancelled") is reported as-is regardless of whether a
        // well-formed call happens to have already been fully buffered -- the generation as a
        // whole did not complete normally, so claiming finish_reason "tool_calls" here would be
        // misleading (and for a non-streaming BufferingSink, "cancelled" never actually occurs --
        // see response_sink.h's IsCancelled() doc comment -- so this guard only ever matters for
        // the streaming path).
        if (finish_reason != "cancelled") finish_reason = "tool_calls";
      }
    }

    // Never-closed reasoning span (task item 5a): if thinking was on but generation ended (EOS,
    // --stop, cancellation, or max_tokens) before "</think>" ever appeared, every generated token
    // was reasoning -- matches the sinks' own Finish()-flush contract (ReasoningSplitter's own doc
    // comment), which puts all of it in reasoning_content and leaves content empty.
    if (enable_thinking && locator.state() == ReasoningLocator::State::kReasoning) reasoning_tokens = static_cast<int64_t>(generated_tokens.size());

    // `timings` (task point 1, llama.cpp-compatible field names): `prompt_n` is the tokens
    // actually fed to THIS request's Prefill (`new_tokens_i32`, excludes whatever prefix reuse
    // skipped) -- deliberately NOT `full_tokens_i32.size()` (the whole conversation-so-far, which is
    // `usage.prompt_tokens`). `draft_n`/`draft_n_accepted` are set only when a speculative path
    // actually ran at least one round this request (`*_rounds > 0`), mirroring the stderr log
    // line's own "only mention mtp:/dflash: when rounds happened" gate just below.
    TimingStats timings;
    timings.prompt_n = static_cast<int64_t>(new_tokens_i32.size());
    timings.prompt_ms = prefill_seconds * 1000.0;
    timings.predicted_n = static_cast<int64_t>(generated_tokens.size());
    timings.predicted_ms = decode_seconds * 1000.0;
    if (use_mtp && mtp_rounds > 0) {
      timings.draft_n = mtp_drafted;
      timings.draft_n_accepted = mtp_accepted;
    } else if (use_dflash && dflash_rounds > 0) {
      timings.draft_n = dflash_drafted;
      timings.draft_n_accepted = dflash_accepted;
    }
    // `image_n`/`image_ms` (docs/vision.md, docs/server.md's "Images"): only THIS request's own
    // real EncodeImages calls -- an image whose rows were reused from an earlier turn's prefix
    // costs nothing here and is not counted, so this measures actual per-request GPU cost.
    if (image_encode_count > 0) {
      timings.image_n = image_encode_count;
      timings.image_ms = image_encode_ms_total;
    }

    if (rec != nullptr) {
      rec->http_status = 200;
      rec->finish_reason = finish_reason;
      rec->cancelled = client_gone || finish_reason == "cancelled";
      rec->completion_tokens = static_cast<int64_t>(generated_tokens.size());
      if (enable_thinking) rec->reasoning_tokens = reasoning_tokens;
      rec->prompt_ms = timings.prompt_ms;
      rec->predicted_ms = timings.predicted_ms;
      rec->draft_n = timings.draft_n;
      rec->draft_n_accepted = timings.draft_n_accepted;
      rec->image_n = timings.image_n;
      rec->image_ms = timings.image_ms;
      if (toks != nullptr) toks->generated_ids = generated_tokens;
    }

    req.sink->OnDone(finish_reason, static_cast<int64_t>(generated_tokens.size()), timings,
                     reasoning_tokens);

    const double prefill_tps = prefill_seconds > 0 ? new_tokens_i32.size() / prefill_seconds : 0.0;
    const double decode_tps =
        decode_seconds > 0 ? static_cast<double>(generated_tokens.size()) / decode_seconds : 0.0;
    char buf[560];
    int n = std::snprintf(
        buf, sizeof(buf),
        "request %s: prompt=%lld new=%lld generated=%lld finish=%s prefill=%.2f tok/s "
        "decode=%.2f tok/s",
        req.request_id.c_str(), static_cast<long long>(full_tokens_i32.size()),
        static_cast<long long>(new_tokens_i32.size()),
        static_cast<long long>(generated_tokens.size()), finish_reason.c_str(), prefill_tps,
        decode_tps);
    // Stage S3 (docs/server.md): speculation now runs at any temperature, so the log line reports
    // the settings that decide which decode path this request actually took -- temperature (greedy
    // vs sampled), whether it streamed, and whether thinking was on. `tools` is the number of tool
    // definitions the request OFFERED (not the number the model called, which `finish=tool_calls`
    // already implies): together with `stream` it is exactly what decides whether this request took
    // the live-gated tool stream, so a "why did my client see nothing until the end" report can be
    // diagnosed from the log alone.
    if (n > 0 && n < static_cast<int>(sizeof(buf))) {
      n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n),
                         " temperature=%.3g stream=%s thinking=%s tools=%d",
                         static_cast<double>(req.sampling.temperature), req.stream ? "yes" : "no",
                         enable_thinking ? "yes" : "no", static_cast<int>(req.tools.size()));
    }
    if (reset_ms >= 0.0 && n > 0 && n < static_cast<int>(sizeof(buf))) {
      n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), " reset=%.2fms", reset_ms);
    }
    // --prompt-checkpoint: `restore=` -- this request continued from the previous prompt's
    // checkpoint (its reply did not re-tokenize); `ckpt=` -- what saving this prompt's state cost.
    if (restore_ms >= 0.0 && n > 0 && n < static_cast<int>(sizeof(buf))) {
      n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), " restore=%.2fms", restore_ms);
    }
    if (ckpt_ms >= 0.0 && n > 0 && n < static_cast<int>(sizeof(buf))) {
      n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), " ckpt=%.2fms", ckpt_ms);
    }
    // docs/tp.md P5: which engine served the request. Absent at --tp 1, so that line is unchanged.
    // `tp_recovery=yes`: this request's reset= also recovered the group after an earlier failure
    // (docs/tp.md 2.5; tools/server/smoke.ps1 -TpFault reads it).
    if (tp_model_ != nullptr && n > 0 && n < static_cast<int>(sizeof(buf))) {
      const auto mode = tp_model_->GroupOptions().mode;  // immutable after load: safe to read from a request thread
      n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), " tp=%d%s%s", model->TpWorld(),
                         mode == r4dx::model::TpOptions::Mode::kEmulate ? " tp_mode=emulate"
                         : mode == r4dx::model::TpOptions::Mode::kNoop  ? " tp_mode=noop"
                                                                         : "",
                         tp_recovered ? " tp_recovery=yes" : "");
    }
    if (use_mtp && mtp_rounds > 0 && n > 0 && n < static_cast<int>(sizeof(buf))) {
      const double accept_rate =
          mtp_drafted > 0 ? 100.0 * static_cast<double>(mtp_accepted) / static_cast<double>(mtp_drafted)
                          : 0.0;
      std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n),
                    " mtp: draft_k=%lld rounds=%lld drafted=%lld accepted=%lld (%.1f%% accept, "
                    "%.2f tok/round)",
                    static_cast<long long>(opts_.model_opts.mtp_draft_k),
                    static_cast<long long>(mtp_rounds), static_cast<long long>(mtp_drafted),
                    static_cast<long long>(mtp_accepted), accept_rate,
                    static_cast<double>(generated_tokens.size()) / static_cast<double>(mtp_rounds));
    }
    if (use_dflash && dflash_rounds > 0 && n > 0 && n < static_cast<int>(sizeof(buf))) {
      const double accept_rate = dflash_drafted > 0
          ? 100.0 * static_cast<double>(dflash_accepted) / static_cast<double>(dflash_drafted)
          : 0.0;
      std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n),
                    " dflash: k=%lld rounds=%lld drafted=%lld accepted=%lld (%.1f%% accept, "
                    "%.2f tok/round)",
                    static_cast<long long>(opts_.model_opts.dflash_draft_k),
                    static_cast<long long>(dflash_rounds), static_cast<long long>(dflash_drafted),
                    static_cast<long long>(dflash_accepted), accept_rate,
                    static_cast<double>(generated_tokens.size()) / static_cast<double>(dflash_rounds));
    }
    LogLine(opts_.log_level, "info", buf);
    // Hybrid mode (--tp 2 --pp 2, docs/pp-tp2-hybrid.md): the pipelined prefill's cumulative counters after this request -- r4dx-cli --stats'
    // `hybrid:` line, one extra line, only when the hybrid is engaged (tools/server/smoke.ps1 -Pp 2 parses it). It carries the request id
    // as a SUFFIX without a colon, so it is never mistaken for the `request <id>:` line above. Caught like the debug line below.
    if (tp_diag != nullptr) {  // (the stats lines run commands on the rank threads: not from a batch request thread)
      try {
        const std::string hybrid_line = tp_diag->HybridStatsLine();
        if (!hybrid_line.empty()) LogLine(opts_.log_level, "info", "[stats] " + hybrid_line + " [request " + req.request_id + "]");
      } catch (const std::exception& e) {
        LogLine(opts_.log_level, "info", "request " + req.request_id + ": hybrid stats unavailable: " + e.what());
      }
    }
    // r4dx-cli --stats' `tp:` line (docs/tp.md 9.1, Appendix B N59), per request at debug level only:
    // it is one short host command on each rank thread. Caught here: the sink is already done, so a
    // failure must not reach the catch below (which would report the finished request a second time).
    if (tp_diag != nullptr && opts_.log_level == "debug") {
      try {
        LogLine(opts_.log_level, "debug", "request " + req.request_id + ": " + tp_diag->GroupStatsLine());
      } catch (const std::exception& e) {
        LogLine(opts_.log_level, "debug", "request " + req.request_id + ": tp stats unavailable: " + e.what());
      }
    }
  } catch (const std::exception& e) {
    // Invalidate the prefix-reuse fast path (review finding, 2026-09-19; unchanged by this stage):
    // if Model::Prefill/DecodeStep*/Reset threw partway through, the model may have already
    // consumed some tokens that prefix_ (only Commit()'d on the success path above) does not
    // record. Leaving it stale would let the NEXT request's Extend() take the "matches, feed only
    // the tail" branch against a model whose real state has silently diverged from what prefix_
    // claims -- Invalidate() forces the next request down the full-reset path instead.
    //
    // Under TP (docs/tp.md 2.4, 8.4) any failure also leaves the group in kNeedsRecovery, where
    // every device call throws until Reset(): the next request's Extend() refuses (Invalidate()
    // holds until a Commit()), so it resets -- which recovers the group -- and runs normally.
    // kFatal (recovery itself failed) answers 500 until the process is restarted.
    prefix.Invalidate();
    std::string what = e.what();
    std::string tp_note;
    if (tp_model_ != nullptr) {
      // The group's state belongs to the thread that owns the model: a batch request asks it (and treats an unreachable executor as healthy).
      r4dx::model::TpDiagnostics::Health state = r4dx::model::TpDiagnostics::Health::kReady;
      try {
        state = port != nullptr ? batch_exec_->Run([this] { return tp_model_->GroupHealth(); }) : tp_model_->GroupHealth();
      } catch (...) {
      }
      tp_note = state == r4dx::model::TpDiagnostics::Health::kNeedsRecovery
                    ? " (tp: group needs recovery; the next request resets it)"
                : state == r4dx::model::TpDiagnostics::Health::kFatal ? " (tp: fatal, restart the server)"
                                                                       : "";
      // kFatal never clears: /health turns 503 from here on (TpFatal(), engine.h).
      if (state == r4dx::model::TpDiagnostics::Health::kFatal) tp_fatal_.store(true, std::memory_order_release);
    }
    LogLine(opts_.log_level, "error", "request " + req.request_id + ": " + what + tp_note);
    note_error(500);
    if (rec != nullptr) rec->finish_reason.reset();  // a failure that struck mid-way has no verdict
    req.sink->OnError(500, what);
  }
}

}  // namespace r4dx::server
