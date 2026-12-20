// Muse Glimmer 1.5 (arch muse_glimmer) server dialect: the recipient-channel output stream parser and the request-side
// normalisation (docs/glimmer-plan.md section 5). Pure CPU, no HIP: unit-tested alone (tests/server/test_glimmer_dialect.cpp).
//
// The model's generation is a sequence of recipient CHANNELS over special tokens (chat_template.jinja renders history
// the same way):
//
//   <|start|>assistant to=self<|message|>        reasoning text  <|eom|>
//   <|start|>assistant to=commentary<|message|>  visible intermediate text  <|eom|>
//   <|start|>assistant to=user<|message|>        answer text  <|eot|>
//   <|start|>assistant to=TOOL<|message|>        one ATEM block (below)  <|eom|>
//
// (the first channel has no <|start|> prefix: the generation prompt itself ends with `<|start|>assistant`, so the
// stream opens with `to=self<|message|>` or, rarely, `to=user<|message|>`).
//
// A tool channel carries one block of the checkpoint's tool-call surface syntax (chat_template.jinja `render_atem`,
// response_template.tool_calls): an invoke element per call with per-parameter elements, e.g.
//
//   calls-open invoke-open name=... parameter name=... value parameter-close ... invoke-close calls-close
//
// (spelled with the checkpoint's own element names). Arguments are re-serialised to the compact JSON string OpenAI's
// `function.arguments` carries: a value that parses as JSON is kept, anything else becomes a JSON string (the same
// convention tool_call_parser.h documents for the Qwen wire format).
//
// Malformed or truncated parts degrade to content, as the other dialects' parsers do: a tool-call part whose body has
// no well-formed invoke (or never ends) is emitted as its raw source text (markers included) and had_malformed() is
// set; text outside any channel (a model that skips the header) is content; a part cut off by the end of generation
// keeps what was streamed (reasoning/text) or degrades (tool call).
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "inkling2_stream_parser.h"  // the engine's structured-part event shape (see below)
#include "nlohmann/json.hpp"
#include "tool_call_parser.h"

namespace r4dx::server {

// The special-token texts the parser needs to see in the decoded stream (ModelDialect::keep_special_on_decode).
const std::vector<std::string>& GlimmerKeepSpecial();

class GlimmerStreamParser {
 public:
  // The engine consumes Inkling-2 and Glimmer part streams through one event shape (engine.cpp DispatchStructured):
  // reasoning text, answer text, and whole parsed tool calls.
  using Event = Inkling2StreamParser::Event;

  GlimmerStreamParser() = default;

  // Feeds the next piece of decoded text; returns zero or more events (concatenating all kReasoning texts and all
  // kContent texts over the whole stream gives the reasoning and the answer). At most the bytes of a partial marker
  // are ever held back, only while they are a proper prefix of one.
  std::vector<Event> Push(std::string_view piece);

  // Call once after the last Push (EOS, length, stop string): flushes held bytes and degrades an unfinished tool part.
  std::vector<Event> Finish();

  // True once at least one tool call was parsed (the server's finish_reason becomes "tool_calls").
  bool tool_call_seen() const { return tool_calls_ > 0; }
  size_t tool_call_count() const { return tool_calls_; }
  // True iff some part (a tool call with no well-formed invoke, or truncated) degraded to content.
  bool had_malformed() const { return malformed_; }
  // True while inside a `to=self` part (the engine counts usage.reasoning_tokens from it, token by token).
  bool in_thinking() const { return state_ == State::kThinking; }

 private:
  enum class State { kBetween, kThinking, kText, kTool };
  void Drain(bool final, std::vector<Event>& out);
  void EmitText(State kind, std::string text, std::vector<Event>& out);
  void Degrade(std::string raw, std::vector<Event>& out);
  void FinishTool(std::vector<Event>& out);

  State state_ = State::kBetween;
  std::string buf_;        // unconsumed input (may end in a partial marker or header)
  std::string channel_;    // the current channel name (self/commentary/user/tool name)
  std::string tool_body_;  // the tool channel's raw body since its header (for degradation)
  std::string raw_open_;   // source text of the tool channel so far (header), for degradation
  bool seen_header_ = false;
  size_t tool_calls_ = 0;
  bool malformed_ = false;
};

// Whole-text form (non-streaming responses; the flat ParseToolCalls entry point): runs the parser over `text` and
// concatenates. `content` excludes the thinking text (no engine pre-strip exists on the paths that call this;
// documented in ParseGlimmerToolCalls).
struct GlimmerParsed {
  std::string reasoning;
  std::string content;
  std::vector<ParsedToolCall> tool_calls;
  bool had_malformed = false;
};
GlimmerParsed ParseGlimmerGeneration(std::string_view text);

// The template raises on a JSON-string `tool_calls[].function.arguments`; parse every such string into a mapping (key
// order kept). "" / blank become {}. Throws std::invalid_argument naming the message index when a string is not a JSON
// object.
void CanonicalizeGlimmerMessages(nlohmann::ordered_json& messages);

}  // namespace r4dx::server
