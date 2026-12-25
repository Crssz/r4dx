#include "response_sink.h"

#include "openai_types.h"
#include "reasoning_splitter.h"
#include "sse.h"

namespace r4dx::server {

// ---- BufferingSink --------------------------------------------------------------------------

void BufferingSink::OnStart(int64_t prompt_tokens_in) {
  std::lock_guard<std::mutex> lock(mu_);
  prompt_tokens = prompt_tokens_in;
}

void BufferingSink::OnStart(int64_t prompt_tokens_in, bool reasoning_open_in_prompt) {
  OnStart(prompt_tokens_in);
  if (dialect_ != nullptr && (dialect_->kind == DialectKind::kGemma4 ||
                              dialect_->kind == DialectKind::kNemoChonk)) {
    std::lock_guard<std::mutex> lock(mu_);
    splitter_ = ReasoningSplitter(dialect_->reasoning,
                                  reasoning_open_in_prompt ? ReasoningSplitter::StartState::kInReasoning
                                                           : ReasoningSplitter::StartState::kExpectOpener);
  }
}

void BufferingSink::OnToken(const std::string& piece) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!split_active_ || reasoning_delivered_) {
    // Byte-identical to before this field existed (task item 5c) -- and also the NON-streaming
    // tool-call path once OnReasoningContent has already delivered the (pre-split) reasoning span,
    // since `piece`/`text` at that point is `parsed.content`, which cannot contain the tag any more.
    text += piece;
    return;
  }
  for (const auto& ev : splitter_.Push(piece)) {
    if (ev.is_reasoning) {
      reasoning_raw_ += ev.text;
    } else {
      text += ev.text;
    }
  }
}

void BufferingSink::OnDone(const std::string& finish_reason_in, int64_t completion_tokens_in,
                            const TimingStats& timings_in, int64_t reasoning_tokens_in) {
  std::lock_guard<std::mutex> lock(mu_);
  if (split_active_ && !reasoning_delivered_) {
    for (const auto& ev : splitter_.Finish()) {
      if (ev.is_reasoning) {
        reasoning_raw_ += ev.text;
      } else {
        text += ev.text;
      }
    }
    // `emit_reasoning_` false (reasoning.exclude / include_reasoning: false): the split above
    // still ran, so `text` is the answer alone -- only the reasoning TEXT is withheld.
    if (emit_reasoning_) reasoning_text = TrimReasoningWhitespace(reasoning_raw_);
  }
  if (structured_ && emit_reasoning_) reasoning_text = TrimReasoningWhitespace(reasoning_raw_);
  finish_reason = finish_reason_in;
  completion_tokens = completion_tokens_in;
  reasoning_tokens = reasoning_tokens_in;
  timings = timings_in;
  done_ = true;
  cv_.notify_all();
}

void BufferingSink::OnError(int http_status, const std::string& message) {
  std::lock_guard<std::mutex> lock(mu_);
  errored = true;
  error_status = http_status;
  error_message = message;
  done_ = true;
  cv_.notify_all();
}

void BufferingSink::Wait() {
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait(lock, [&] { return done_; });
}

void BufferingSink::OnToolCalls(const std::vector<ToolCallOut>& calls) {
  std::lock_guard<std::mutex> lock(mu_);
  tool_calls = calls;
}

void BufferingSink::OnReasoningContent(const std::string& text_in) {
  std::lock_guard<std::mutex> lock(mu_);
  // already trimmed by the caller (engine.cpp's tool_mode block)
  if (emit_reasoning_) reasoning_text = text_in;
  reasoning_delivered_ = true;
}

void BufferingSink::OnReasoningDelta(const std::string& text_in) {
  std::lock_guard<std::mutex> lock(mu_);
  reasoning_raw_ += text_in;  // trimmed (and withheld when !emit_reasoning_) once OnDone runs
}

// ---- StreamingSink ---------------------------------------------------------------------------

StreamingSink::StreamingSink(Kind kind, std::string id, std::string model_id, int64_t created_unix,
                             bool include_usage, bool enable_thinking, bool emit_reasoning,
                             const ModelDialect* dialect)
    : kind_(kind), id_(std::move(id)), model_id_(std::move(model_id)), created_unix_(created_unix),
      include_usage_(include_usage), enable_thinking_(enable_thinking && kind == Kind::kChat),
      emit_reasoning_(emit_reasoning), dialect_(dialect),
      split_active_(kind == Kind::kChat && !(dialect != nullptr && dialect->structured_parts) &&
                    (enable_thinking || (dialect != nullptr && (dialect->kind == DialectKind::kGemma4 ||
                                                                dialect->kind == DialectKind::kNemoChonk)))),
      queue_(/*max_size=*/256) {
  if (kind == Kind::kChat && dialect_ != nullptr && (dialect_->kind == DialectKind::kGemma4 ||
                                                     dialect_->kind == DialectKind::kNemoChonk)) {
    splitter_ = ReasoningSplitter(dialect_->reasoning, ReasoningSplitter::StartState::kExpectOpener);
  }
}

void StreamingSink::OnStart(int64_t prompt_tokens, bool reasoning_open_in_prompt) {
  if (kind_ == Kind::kChat && dialect_ != nullptr && (dialect_->kind == DialectKind::kGemma4 ||
                                                      dialect_->kind == DialectKind::kNemoChonk)) {
    splitter_ = ReasoningSplitter(dialect_->reasoning,
                                  reasoning_open_in_prompt ? ReasoningSplitter::StartState::kInReasoning
                                                           : ReasoningSplitter::StartState::kExpectOpener);
  }
  OnStart(prompt_tokens);
}

void StreamingSink::OnStart(int64_t prompt_tokens) {
  prompt_tokens_ = prompt_tokens;
  if (kind_ != Kind::kChat) return;  // /v1/completions has no role-preamble chunk
  // OpenAI's first chat-completion chunk carries only {"role": "assistant"} with an empty delta
  // otherwise -- lets clients render the message bubble before any text arrives.
  nlohmann::json delta = {{"role", "assistant"}};
  queue_.Push(FormatSseEvent(
      BuildChatCompletionChunk(id_, model_id_, created_unix_, delta, std::nullopt, include_usage_)));
}

void StreamingSink::PushSplitDelta(bool is_reasoning, const std::string& text) {
  if (text.empty()) return;
  // `emit_reasoning_` false (reasoning.exclude / include_reasoning: false): the splitter still ran,
  // so the client's `content` deltas are the answer alone -- only the reasoning deltas are dropped.
  if (is_reasoning && !emit_reasoning_) return;
  nlohmann::json delta =
      is_reasoning ? nlohmann::json{{"reasoning_content", text}} : nlohmann::json{{"content", text}};
  queue_.Push(FormatSseEvent(
      BuildChatCompletionChunk(id_, model_id_, created_unix_, delta, std::nullopt, include_usage_)));
}

void StreamingSink::OnToken(const std::string& piece) {
  if (piece.empty()) return;
  if (kind_ != Kind::kChat) {
    queue_.Push(FormatSseEvent(
        BuildCompletionChunk(id_, model_id_, created_unix_, piece, std::nullopt, include_usage_)));
    return;
  }
  if (!split_active_ || reasoning_delivered_) {
    // Byte-identical to before this field existed (task item 5c) -- and also the NON-streaming
    // tool-call path once OnReasoningContent already delivered the (pre-split) reasoning span,
    // since `piece` at that point is `parsed.content`, which cannot contain the tag any more.
    nlohmann::json delta = {{"content", piece}};
    queue_.Push(FormatSseEvent(
        BuildChatCompletionChunk(id_, model_id_, created_unix_, delta, std::nullopt, include_usage_)));
    return;
  }
  for (const auto& ev : splitter_.Push(piece)) PushSplitDelta(ev.is_reasoning, ev.text);
}

void StreamingSink::OnToolCalls(const std::vector<ToolCallOut>& calls) {
  if (calls.empty() || kind_ != Kind::kChat) return;  // /v1/completions has no tool_calls concept
  // The single "emit tool calls whole" delta -- see ResponseSink::OnToolCalls's own doc comment
  // and docs/server.md's "Tool calls" streaming section for why this is one complete chunk
  // (index-tagged, so a client that DOES expect real per-delta streaming still assembles it
  // correctly, it just receives the whole thing in one delta instead of many) rather than
  // OpenAI's own byte-by-byte argument streaming.
  nlohmann::json delta = {{"tool_calls", BuildToolCallsJson(calls)}};
  queue_.Push(FormatSseEvent(
      BuildChatCompletionChunk(id_, model_id_, created_unix_, delta, std::nullopt, include_usage_)));
}

void StreamingSink::OnReasoningContent(const std::string& text) {
  if (kind_ != Kind::kChat) return;
  reasoning_delivered_ = true;
  PushSplitDelta(/*is_reasoning=*/true, text);
}

void StreamingSink::OnReasoningDelta(const std::string& text) {
  if (kind_ != Kind::kChat) return;
  PushSplitDelta(/*is_reasoning=*/true, text);  // empty text and !emit_reasoning_ are dropped there
}

void StreamingSink::OnDone(const std::string& finish_reason, int64_t completion_tokens,
                           const TimingStats& timings_in, int64_t reasoning_tokens) {
  if (split_active_ && !reasoning_delivered_) {
    // Flush whatever the splitter is still holding back -- the never-closed reasoning tail, or
    // (silently, correctly) nothing at all if generation ended inside the answer's leading blank
    // lines. Must happen before the finish_reason chunk: task item 5b's "nothing may be lost".
    for (const auto& ev : splitter_.Finish()) PushSplitDelta(ev.is_reasoning, ev.text);
  }
  if (kind_ == Kind::kChat) {
    queue_.Push(FormatSseEvent(BuildChatCompletionChunk(id_, model_id_, created_unix_,
                                                        nlohmann::json::object(), finish_reason,
                                                        include_usage_, timings_in)));
  } else {
    queue_.Push(FormatSseEvent(BuildCompletionChunk(id_, model_id_, created_unix_, "", finish_reason,
                                                    include_usage_, timings_in)));
  }
  // stream_options.include_usage (task point 2): one extra chunk after the finish_reason chunk,
  // before [DONE] -- empty `choices`, the real `usage` (prompt_tokens_ from OnStart +
  // completion_tokens handed to us here) and the same `timings` object.
  if (include_usage_) {
    UsageStats usage{prompt_tokens_, completion_tokens};
    if (enable_thinking_) usage.reasoning_tokens = reasoning_tokens;
    if (kind_ == Kind::kChat) {
      queue_.Push(FormatSseEvent(BuildChatCompletionUsageChunk(id_, model_id_, created_unix_, usage,
                                                                timings_in)));
    } else {
      queue_.Push(FormatSseEvent(BuildCompletionUsageChunk(id_, model_id_, created_unix_, usage,
                                                            timings_in)));
    }
  }
  queue_.Push(FormatSseDone());
  queue_.Close();
}

void StreamingSink::OnError(int /*http_status*/, const std::string& message) {
  // The HTTP status line/headers are already committed once a chunked stream starts, so a
  // mid-stream error can only be surfaced in-band -- emit it as an SSE "error" field on an
  // otherwise-normal chunk shape rather than silently dropping the connection.
  nlohmann::json payload = {{"error", {{"message", message}, {"type", "server_error"}}}};
  queue_.Push(FormatSseEvent(payload));
  queue_.Push(FormatSseDone());
  queue_.Close();
}

bool StreamingSink::Next(std::string& out) {
  std::optional<std::string> item = queue_.Pop();
  if (!item) return false;
  out = std::move(*item);
  return true;
}

void StreamingSink::Cancel() {
  cancelled_.store(true, std::memory_order_relaxed);
  queue_.Close();
}

}  // namespace r4dx::server
