#include "glimmer_stream_parser.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace r4dx::server {

namespace {

// Channel framing (all plain text in the decoded stream).
constexpr std::string_view kStart = "<|start|>";
constexpr std::string_view kMsg = "<|message|>";
constexpr std::string_view kEom = "<|eom|>";
constexpr std::string_view kEot = "<|eot|>";
constexpr std::string_view kAssistantTo = "assistant to=";
constexpr std::string_view kBareTo = "to=";

// Tool-call surface syntax. Each element name is built from two adjacent literals so that no
// single source line carries a whole framing tag on its own (the file's own subject matter is
// that framing, and split literals keep every occurrence greppable as one token).
constexpr std::string_view kCallsOpen = "<atem:" "function_calls>";
constexpr std::string_view kCallsClose = "</" "atem:function_calls>";
constexpr std::string_view kInvokeOpen = "<atem:" "invoke";
constexpr std::string_view kInvokeClose = "</" "atem:invoke>";
constexpr std::string_view kParamOpen = "<atem:" "parameter";
constexpr std::string_view kParamClose = "</" "atem:parameter>";
constexpr std::string_view kNameAttr = "name=\"";
constexpr std::string_view kFraming[] = {kStart, kMsg, kEom, kEot};
constexpr size_t kMaxHold = 16;  // every framing token above is at most 11 bytes
constexpr size_t kMaxHeader = 1024;

bool IsBlank(const std::string& s) {
  return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c) != 0; });
}

// The template's esc_attr entities (chat_template.jinja esc_attr macro).
std::string DecodeEntities(std::string s) {
  const std::pair<std::string_view, std::string_view> kEnts[] = {
      {"&amp;", "&"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&lt;", "<"}, {"&gt;", ">"}};
  for (const auto& [ent, ch] : kEnts) {
    size_t p = 0;
    while ((p = s.find(ent, p)) != std::string::npos) s.replace(p, ent.size(), ch);
  }
  return s;
}

// A value that parses as JSON is kept as JSON; anything else becomes a JSON string (the same
// convention tool_call_parser.h documents for the Qwen wire format: the template renders mappings
// and sequences as JSON already and scalars raw).
std::string JsonOfValue(const std::string& v) {
  const nlohmann::json j = nlohmann::json::parse(v.begin(), v.end(), nullptr, /*allow_exceptions=*/false);
  if (!j.is_discarded()) return v;
  return nlohmann::json(v).dump();
}

// Start of the trailing bytes of `s` that are a proper prefix of some framing token (so they may
// still become one); s.size() when there are none.
size_t HoldStart(const std::string& s) {
  const size_t n = s.size();
  const size_t lo = n > kMaxHold + 1 ? n - (kMaxHold + 1) : 0;
  for (size_t p = lo; p < n; ++p) {
    if (s[p] != '<') continue;
    const std::string_view tail(s.data() + p, n - p);
    for (const std::string_view m : kFraming) {
      if (tail.size() < m.size() && m.substr(0, tail.size()) == tail) return p;
    }
  }
  return n;
}

void Append(std::vector<GlimmerStreamParser::Event>& out, GlimmerStreamParser::Event::Kind kind, std::string text) {
  if (text.empty()) return;
  using Kind = GlimmerStreamParser::Event::Kind;
  if (!out.empty() && out.back().kind == kind && kind != Kind::kToolCall) {
    out.back().text += text;
    return;
  }
  GlimmerStreamParser::Event e;
  e.kind = kind;
  e.text = std::move(text);
  out.push_back(std::move(e));
}

}  // namespace

const std::vector<std::string>& GlimmerKeepSpecial() {
  static const std::vector<std::string> v = {std::string(kStart), std::string(kMsg), std::string(kEom)};
  return v;
}

void GlimmerStreamParser::EmitText(State kind, std::string text, std::vector<Event>& out) {
  if (text.empty()) return;
  switch (kind) {
    case State::kThinking:
      Append(out, Event::Kind::kReasoning, std::move(text));
      break;
    case State::kText:
    case State::kBetween:
      Append(out, Event::Kind::kContent, std::move(text));
      break;
    case State::kTool:
      tool_body_ += text;
      break;
  }
}

void GlimmerStreamParser::Degrade(std::string raw, std::vector<Event>& out) {
  malformed_ = true;
  Append(out, Event::Kind::kContent, std::move(raw));
}

// Parses `name="..."` starting the search at `from`; returns false when absent or unterminated.
bool ParseNameAttr(const std::string& s, size_t from, std::string* name, size_t* after) {
  const size_t p = s.find(kNameAttr, from);
  if (p == std::string::npos) return false;
  const size_t v0 = p + kNameAttr.size();
  const size_t v1 = s.find('"', v0);
  if (v1 == std::string::npos) return false;
  *name = DecodeEntities(s.substr(v0, v1 - v0));
  *after = v1 + 1;
  return true;
}

void GlimmerStreamParser::FinishTool(std::vector<Event>& out) {
  const std::string raw = raw_open_ + tool_body_;
  // One or more calls blocks (whitespace between and around them); anything else degrades.
  size_t pos = 0;
  const auto skip_ws = [&] {
    while (pos < tool_body_.size() && std::isspace(static_cast<unsigned char>(tool_body_[pos]))) ++pos;
  };
  std::vector<ParsedToolCall> calls;
  bool ok = false;
  skip_ws();
  while (pos < tool_body_.size()) {
    if (tool_body_.compare(pos, kCallsOpen.size(), kCallsOpen) != 0) break;
    pos += kCallsOpen.size();
    ok = true;  // at least the block opened
    for (;;) {
      skip_ws();
      if (pos >= tool_body_.size()) break;
      if (tool_body_.compare(pos, kCallsClose.size(), kCallsClose) == 0) {
        pos += kCallsClose.size();
        break;
      }
      if (tool_body_.compare(pos, kInvokeOpen.size(), kInvokeOpen) != 0) {
        ok = false;
        break;
      }
      // One invoke element: attributes, then parameter elements, then the invoke close.
      std::string invoke_name;
      size_t after = pos;
      if (!ParseNameAttr(tool_body_, pos, &invoke_name, &after) || invoke_name.empty()) {
        ok = false;
        break;
      }
      const size_t gt = tool_body_.find('>', after);
      if (gt == std::string::npos) {
        ok = false;
        break;
      }
      pos = gt + 1;
      nlohmann::ordered_json args = nlohmann::ordered_json::object();
      bool invoke_ok = true;
      for (;;) {
        skip_ws();
        if (pos >= tool_body_.size()) {
          invoke_ok = false;
          break;
        }
        if (tool_body_.compare(pos, kInvokeClose.size(), kInvokeClose) == 0) {
          pos += kInvokeClose.size();
          break;
        }
        if (tool_body_.compare(pos, kParamOpen.size(), kParamOpen) != 0) {
          invoke_ok = false;
          break;
        }
        std::string pname;
        size_t pafter = pos;
        if (!ParseNameAttr(tool_body_, pos, &pname, &pafter) || pname.empty()) {
          invoke_ok = false;
          break;
        }
        const size_t pgt = tool_body_.find('>', pafter);
        if (pgt == std::string::npos) {
          invoke_ok = false;
          break;
        }
        const size_t close = tool_body_.find(kParamClose, pgt + 1);
        if (close == std::string::npos) {
          invoke_ok = false;
          break;
        }
        args[pname] = nlohmann::ordered_json::parse(
            JsonOfValue(tool_body_.substr(pgt + 1, close - (pgt + 1))));
        pos = close + kParamClose.size();
      }
      if (!invoke_ok) {
        ok = false;
        break;
      }
      ParsedToolCall c;
      c.name = !invoke_name.empty() ? invoke_name : channel_;
      c.arguments_json = args.dump();
      calls.push_back(std::move(c));
    }
    if (!ok) break;
    skip_ws();
  }
  skip_ws();
  if (!ok || pos != tool_body_.size() || calls.empty()) {
    Degrade(raw, out);
    return;
  }
  for (auto& c : calls) {
    Event e;
    e.kind = Event::Kind::kToolCall;
    e.call = std::move(c);
    out.push_back(std::move(e));
    ++tool_calls_;
  }
}

void GlimmerStreamParser::Drain(bool final, std::vector<Event>& out) {
  for (;;) {
    if (state_ == State::kBetween) {
      // A channel header at the buffer start: the full `<|start|>assistant to=NAME<|message|>`
      // form, or the bare `to=NAME<|message|>` form exactly once, at the very start of the stream
      // (the generation prompt already ended with `<|start|>assistant`).
      std::string name;
      size_t hlen = 0;
      bool header = false;
      if (buf_.compare(0, kStart.size(), kStart) == 0) {
        const size_t to = kStart.size() + kAssistantTo.size();
        if (buf_.size() < to) {
          if (!final) return;  // may still become the header
        } else if (buf_.compare(kStart.size(), kAssistantTo.size(), kAssistantTo) != 0) {
          EmitText(State::kBetween, std::string(kStart), out);  // stray token: content
          buf_.erase(0, kStart.size());
          continue;
        } else {
          const size_t m = buf_.find(kMsg, to);
          if (m == std::string::npos) {
            if (buf_.size() - to > kMaxHeader || final) {
              EmitText(State::kBetween, std::string(kStart), out);
              buf_.erase(0, kStart.size());
              continue;
            }
            return;  // may still become the header
          }
          name = DecodeEntities(buf_.substr(to, m - to));
          hlen = m + kMsg.size();
          header = true;
        }
      } else if (!seen_header_) {
        // The generation prompt ends with `<|start|>assistant`, so the model opens with a bare
        // `to=NAME<|message|>` -- usually with a leading space (a tokenizer artifact). Leading
        // whitespace is consumed with the header; prose never starts with `to=..<|message|>`.
        size_t p = 0;
        while (p < buf_.size() && (buf_[p] == ' ' || buf_[p] == '\t' || buf_[p] == '\n' || buf_[p] == '\r')) ++p;
        if (p < buf_.size() && buf_.compare(p, kBareTo.size(), kBareTo) != 0) p = buf_.size();  // not a header
        if (p >= buf_.size()) {
          if (final) {
            seen_header_ = true;  // give up waiting: the stream has no channels
          } else if (buf_.find(kStart) == std::string::npos && buf_.size() > kMaxHeader) {
            // Prose, not a late header: emit it (the whitespace included), keep holding the tail.
            const size_t h = HoldStart(buf_);
            EmitText(State::kBetween, buf_.substr(0, h), out);
            buf_.erase(0, h);
            continue;
          } else {
            return;  // may still become the header
          }
        } else {
          const size_t m = buf_.find(kMsg, p + kBareTo.size());
          if (m == std::string::npos) {
            if (buf_.size() - p > kMaxHeader || final) {
              seen_header_ = true;  // give up waiting: the stream has no channels
            } else {
              return;  // may still become the header
            }
          } else {
            name = DecodeEntities(buf_.substr(p + kBareTo.size(), m - (p + kBareTo.size())));
            hlen = m + kMsg.size();
            header = true;
          }
        }
      }
      if (header) {
        if (name.find('<') != std::string::npos || name.empty() || name.size() > 256) {
          EmitText(State::kBetween, buf_.substr(0, hlen), out);  // not a channel: content
        } else {
          channel_ = name;
          seen_header_ = true;
          if (name == "self") {
            state_ = State::kThinking;
          } else if (name == "user" || name == "commentary") {
            state_ = State::kText;
          } else {
            state_ = State::kTool;
            tool_body_.clear();
            raw_open_ = buf_.substr(0, hlen);
          }
        }
        buf_.erase(0, hlen);
        continue;
      }
      // No header at the buffer start: prose (or a truncated stream start). Emit everything up to
      // the next `<|start|>`, holding back a possibly-partial framing token (or everything, when
      // the stream may still open with the bare `to=` form).
      const size_t ns = buf_.find(kStart);
      if (!seen_header_ && !final) {
        if (buf_.size() <= kMaxHeader) return;  // the bare form may still arrive
        if (ns == std::string::npos) {
          EmitText(State::kBetween, buf_.substr(0, buf_.size() - kMaxHold), out);
          buf_.erase(0, buf_.size() - kMaxHold);
          return;
        }
      }
      if (ns == std::string::npos) {
        if (final) {
          EmitText(State::kBetween, buf_, out);
          buf_.clear();
        } else {
          const size_t h = HoldStart(buf_);
          EmitText(State::kBetween, buf_.substr(0, h), out);
          buf_.erase(0, h);
        }
        return;
      }
      EmitText(State::kBetween, buf_.substr(0, ns), out);
      buf_.erase(0, ns);
      continue;
    }
    // Inside a part: it ends at `<|eom|` (or `<|eot|`, which the decoder normally drops as an EOS id before the
    // parser ever sees it); a `<|start|>` ends it implicitly (the next header).
    size_t pe = buf_.find(kEom);
    size_t pe_len = kEom.size();
    const size_t pt = buf_.find(kEot);
    if (pt != std::string::npos && (pe == std::string::npos || pt < pe)) {
      pe = pt;
      pe_len = kEot.size();
    }
    const size_t ps = buf_.find(kStart);
    if (ps != std::string::npos && (pe == std::string::npos || ps < pe)) {
      EmitText(state_, buf_.substr(0, ps), out);
      buf_.erase(0, ps);
      state_ = State::kBetween;
      continue;
    }
    if (pe != std::string::npos) {
      EmitText(state_, buf_.substr(0, pe), out);
      buf_.erase(0, pe + pe_len);
      if (state_ == State::kTool) FinishTool(out);
      state_ = State::kBetween;
      continue;
    }
    if (final) {
      // Cut off by the end of generation: reasoning/text keeps what streamed; a tool part with
      // no ender tries the parse (usually degrading).
      EmitText(state_, buf_, out);
      buf_.clear();
      if (state_ == State::kTool) FinishTool(out);
      state_ = State::kBetween;
      return;
    }
    const size_t h = HoldStart(buf_);
    EmitText(state_, buf_.substr(0, h), out);
    buf_.erase(0, h);
    return;
  }
}

std::vector<GlimmerStreamParser::Event> GlimmerStreamParser::Push(std::string_view piece) {
  std::vector<Event> out;
  buf_.append(piece.data(), piece.size());
  Drain(/*final=*/false, out);
  return out;
}

std::vector<GlimmerStreamParser::Event> GlimmerStreamParser::Finish() {
  std::vector<Event> out;
  Drain(/*final=*/true, out);
  return out;
}

ToolCallParseResult ParseGlimmerToolCalls(const std::string& text, const ModelDialect&) {
  const GlimmerParsed p = ParseGlimmerGeneration(text);
  ToolCallParseResult r;
  r.content = p.content;
  r.tool_calls = p.tool_calls;
  r.had_malformed_call = p.had_malformed;
  return r;
}

GlimmerParsed ParseGlimmerGeneration(std::string_view text) {
  GlimmerStreamParser p;
  GlimmerParsed r;
  for (const GlimmerStreamParser::Event& e : p.Push(text)) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) {
      r.reasoning += e.text;
    } else if (e.kind == GlimmerStreamParser::Event::Kind::kContent) {
      r.content += e.text;
    } else {
      r.tool_calls.push_back(e.call);
    }
  }
  for (const GlimmerStreamParser::Event& e : p.Finish()) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) {
      r.reasoning += e.text;
    } else if (e.kind == GlimmerStreamParser::Event::Kind::kContent) {
      r.content += e.text;
    } else {
      r.tool_calls.push_back(e.call);
    }
  }
  r.had_malformed = p.had_malformed();
  return r;
}

void CanonicalizeGlimmerMessages(nlohmann::ordered_json& messages) {
  if (!messages.is_array()) return;
  for (size_t i = 0; i < messages.size(); ++i) {
    auto& m = messages[i];
    if (!m.is_object() || !m.contains("tool_calls") || !m["tool_calls"].is_array()) continue;
    auto& calls = m["tool_calls"];
    for (size_t k = 0; k < calls.size(); ++k) {
      if (!calls[k].is_object() || !calls[k].contains("function") || !calls[k]["function"].is_object()) continue;
      auto& fn = calls[k]["function"];
      auto a = fn.find("arguments");
      if (a == fn.end() || !a->is_string()) continue;
      const std::string s = a->get<std::string>();
      if (IsBlank(s)) {
        *a = nlohmann::ordered_json::object();
        continue;
      }
      nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(s, nullptr, /*allow_exceptions=*/false);
      if (!parsed.is_object()) {
        throw std::invalid_argument("messages[" + std::to_string(i) + "].tool_calls[" + std::to_string(k) +
                                    "].function.arguments is not a JSON object");
      }
      *a = std::move(parsed);
    }
  }
}

}  // namespace r4dx::server
