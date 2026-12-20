// tests/server/test_glimmer_dialect.cpp -- CPU-only. docs/glimmer-plan.md section 5.
//
// The Glimmer server dialect: the table (markers, EOS, sampling, effort, structured_parts), detection
// (vocab tokens, arch string), the arch cross-check, and the recipient-channel stream parser: single-turn
// think->answer, commentary, tool-call turns (whole and split across pieces), malformed spans, Finish,
// whole-text parsing, message canonicalization and the flat ParseToolCalls entry point.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "dialect.h"
#include "glimmer_stream_parser.h"
#include "tool_call_parser.h"

namespace fs = std::filesystem;
using r4dx::server::DialectKind;
using r4dx::server::GlimmerParsed;
using r4dx::server::GlimmerStreamParser;
using r4dx::server::ModelDialect;

namespace {

int g_failures = 0;

void Check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  } else {
    std::printf("PASS: %s\n", what.c_str());
  }
}

// The checkpoint's element names, built from split literals (the file's own subject matter keeps
// every framing token greppable as one token).
const char* kCallsOpen = "<atem:" "function_calls>";
const char* kCallsClose = "</" "atem:function_calls>";
const char* kInvokeOpen = "<atem:" "invoke name=\"get_weather\">";
const char* kInvokeClose = "</" "atem:invoke>";
const char* kParamCity = "<atem:" "parameter name=\"city\">Boston</" "atem:parameter>";
const char* kParamUnit = "<atem:" "parameter name=\"units\">{\"v\": 1}</" "atem:parameter>";

std::string ThinkAnswer() {
  return std::string("to=self<|message|>Let me check.<|eom|>") +
         "<|start|>assistant to=user<|message|>Sunny.<|eot|>";
}

std::string ToolTurn() {
  return std::string("to=self<|message|>Calling now.<|eom|>") +
         "<|start|>assistant to=get_weather<|message|>" + kCallsOpen + kInvokeOpen + kParamCity +
         kParamUnit + kInvokeClose + kCallsClose + "<|eom|>";
}

void TestTable() {
  const ModelDialect& d = r4dx::server::GlimmerDialect();
  Check(d.kind == DialectKind::kGlimmer && std::string(d.name) == "glimmer", "kind/name");
  Check(d.reasoning.open == "to=self<|message|>" && d.reasoning.close == "<|eom|>", "reasoning markers");
  Check(d.tool_open == std::string(kCallsOpen), "tool open marker");
  Check(d.eos_ids == std::vector<int32_t>({200001, 200008}), "eos ids");
  Check(d.sampling.temperature == 1.0f && d.sampling.top_p == 0.95f && d.sampling.top_k == 64, "sampling defaults");
  Check(d.has_reasoning_effort && d.structured_parts, "effort + structured");
  Check(!d.keep_special_on_decode.empty(), "keep list non-empty");
  Check(r4dx::server::DialectFor(DialectKind::kGlimmer).name == std::string("glimmer"), "DialectFor");
  Check(r4dx::server::ParseDialectName("glimmer", nullptr), "ParseDialectName glimmer");
  DialectKind k = DialectKind::kQwen35;
  Check(r4dx::server::ParseDialectName("glimmer", &k) && k == DialectKind::kGlimmer, "ParseDialectName out-param");
  Check(!r4dx::server::ParseDialectName("glimmer1.5", &k), "ParseDialectName rejects glimmer1.5");
}

void TestDetect() {
  using r4dx::server::DetectDialect;
  const std::string cfg = R"({"tokenizer_class": "TokenizersBackend"})";
  Check(DetectDialect(cfg, false, false, false, true) == DialectKind::kGlimmer, "vocab tokens detect glimmer");
  Check(DetectDialect(cfg, false, false, false, false) == DialectKind::kQwen35, "no tokens is Qwen");
  Check(DetectDialect(cfg, true, false, false, true) == DialectKind::kGemma4, "Gemma wins over glimmer");
  Check(r4dx::server::ArchNameIsGlimmer("muse_glimmer"), "ArchNameIsGlimmer");
  Check(!r4dx::server::ArchNameIsGlimmer("llama"), "llama is not glimmer");
  Check(r4dx::server::ResolveDialectKindForArch(std::nullopt, "", "muse_glimmer") == DialectKind::kGlimmer,
        "no-tokenizer arch resolves glimmer");
  Check(r4dx::server::CheckDialectAgainstArch(r4dx::server::GlimmerDialect(), "muse_glimmer").empty(),
        "glimmer matches muse_glimmer");
  Check(!r4dx::server::CheckDialectAgainstArch(r4dx::server::GlimmerDialect(), "llama").empty(),
        "glimmer refused on llama");
  Check(!r4dx::server::CheckDialectAgainstArch(r4dx::server::Qwen35Dialect(), "muse_glimmer").empty(),
        "qwen35 refused on muse_glimmer");
  // A tokenizer directory carrying the channel markers resolves to glimmer.
  const fs::path dir = fs::temp_directory_path() / "r4dx_test_glimmer_dialect_tok";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  std::ofstream(dir / "tokenizer_config.json") << cfg;
  std::ofstream(dir / "tokenizer.json") << R"({"vocab": {"<|start|>": 1}})";
  Check(r4dx::server::ResolveDialectKindForArch(std::nullopt, dir.u8string(), "") == DialectKind::kGlimmer,
        "tokenizer dir resolves glimmer");
  fs::remove_all(dir, ec);
}

void TestStreamThinkAnswer() {
  GlimmerStreamParser p;
  // Split across pieces mid-marker and mid-header.
  const std::string t = ThinkAnswer();
  std::string reasoning, content;
  for (size_t i = 0; i < t.size(); i += 7) {
    for (const auto& e : p.Push(t.substr(i, 7))) {
      if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) reasoning += e.text;
      if (e.kind == GlimmerStreamParser::Event::Kind::kContent) content += e.text;
    }
  }
  for (const auto& e : p.Finish()) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) reasoning += e.text;
    if (e.kind == GlimmerStreamParser::Event::Kind::kContent) content += e.text;
  }
  Check(reasoning == "Let me check.", "thinking text parsed");
  Check(content == "Sunny.", "answer text parsed without channel framing");
  Check(!p.tool_call_seen() && !p.had_malformed(), "no calls, no malformed");
}

void TestStreamCommentary() {
  const std::string t = std::string("to=self<|message|>Hmm.<|eom|>") +
                        "<|start|>assistant to=commentary<|message|>Working on it.<|eom|>" +
                        "<|start|>assistant to=user<|message|>Done.<|eot|>";
  const GlimmerParsed r = r4dx::server::ParseGlimmerGeneration(t);
  Check(r.reasoning == "Hmm.", "commentary turn: reasoning kept");
  Check(r.content == "Working on it.Done.", "commentary turn: commentary + answer as content");
  Check(r.tool_calls.empty() && !r.had_malformed, "commentary turn: clean");
}

void TestStreamTool() {
  GlimmerStreamParser p;
  const std::string t = ToolTurn();
  std::string reasoning, content;
  std::vector<r4dx::server::ParsedToolCall> calls;
  // Feed byte by byte: every split point must still parse.
  for (size_t i = 0; i < t.size(); ++i) {
    for (const auto& e : p.Push(t.substr(i, 1))) {
      if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) reasoning += e.text;
      if (e.kind == GlimmerStreamParser::Event::Kind::kContent) content += e.text;
      if (e.kind == GlimmerStreamParser::Event::Kind::kToolCall) calls.push_back(e.call);
    }
  }
  for (const auto& e : p.Finish()) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) reasoning += e.text;
    if (e.kind == GlimmerStreamParser::Event::Kind::kContent) content += e.text;
    if (e.kind == GlimmerStreamParser::Event::Kind::kToolCall) calls.push_back(e.call);
  }
  Check(reasoning == "Calling now.", "tool turn: reasoning parsed");
  Check(content.empty(), "tool turn: no content leaked");
  Check(calls.size() == 1 && calls[0].name == "get_weather", "tool turn: one call, header name");
  Check(calls[0].arguments_json == "{\"city\":\"Boston\",\"units\":{\"v\":1}}", "tool turn: argument values");
  Check(p.tool_call_seen() && p.tool_call_count() == 1 && !p.had_malformed(), "tool turn: flags");
}

void TestStreamMalformed() {
  // An invoke with no parameter close degrades to content.
  const std::string t = std::string("to=self<|message|>Try.<|eom|>") +
                        "<|start|>assistant to=x<|message|>" + std::string(kCallsOpen) +
                        std::string("<atem:" "invoke name=\"x\">") + "<|eom|>";
  const GlimmerParsed r = r4dx::server::ParseGlimmerGeneration(t);
  Check(r.tool_calls.empty() && r.had_malformed, "malformed tool part degrades");
  Check(r.reasoning == "Try.", "malformed turn: reasoning kept");
  Check(r.content.find("invoke") != std::string::npos, "malformed turn: raw kept as content");
  // Truncated mid-answer keeps what streamed.
  GlimmerStreamParser p;
  std::string content;
  for (const auto& e : p.Push("to=self<|message|>Part.<|eom|><|start|>assistant to=user<|message|>Half")) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kContent) content += e.text;
  }
  for (const auto& e : p.Finish()) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kContent) content += e.text;
  }
  Check(content == "Half", "truncated answer keeps streamed text");
  // The live stream opens with a bare `to=self<|message|>` carrying a leading space (the generation
  // prompt ends with `<|start|>assistant`): thinking still lands in reasoning, not content.
  GlimmerStreamParser q;
  std::string rq, cq;
  for (const auto& e : q.Push(" to=self<|message|>Hmm.<|eom|><|start|>assistant to=user<|message|>Hi")) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) rq += e.text;
    if (e.kind == GlimmerStreamParser::Event::Kind::kContent) cq += e.text;
  }
  for (const auto& e : q.Finish()) {
    if (e.kind == GlimmerStreamParser::Event::Kind::kReasoning) rq += e.text;
    if (e.kind == GlimmerStreamParser::Event::Kind::kContent) cq += e.text;
  }
  Check(rq == "Hmm.", "leading-space bare header: reasoning kept");
  Check(cq == "Hi", "leading-space bare header: content kept");
}

void TestCanonicalize() {
  nlohmann::ordered_json messages = nlohmann::ordered_json::array(
      {{{"role", "assistant"},
        {"tool_calls",
         {{{"id", "1"},
           {"function", {{"name", "f"}, {"arguments", "{\"a\": 1}"}}},
           {"type", "function"}}}}}});
  r4dx::server::CanonicalizeGlimmerMessages(messages);
  Check(messages[0]["tool_calls"][0]["function"]["arguments"] == nlohmann::ordered_json({{"a", 1}}),
        "string arguments canonicalized");
  messages[0]["tool_calls"][0]["function"]["arguments"] = "";
  r4dx::server::CanonicalizeGlimmerMessages(messages);
  Check(messages[0]["tool_calls"][0]["function"]["arguments"].empty(), "blank arguments become {}");
  messages[0]["tool_calls"][0]["function"]["arguments"] = "[1, 2";
  bool threw = false;
  try {
    r4dx::server::CanonicalizeGlimmerMessages(messages);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "non-object arguments throw");
}

void TestFlatParse() {
  const auto r = r4dx::server::ParseToolCalls(ToolTurn(), r4dx::server::GlimmerDialect());
  Check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "get_weather", "flat parse: one call");
  Check(r.content.empty() && !r.had_malformed_call, "flat parse: clean");
  const auto r2 = r4dx::server::ParseToolCalls(ThinkAnswer(), r4dx::server::GlimmerDialect());
  Check(r2.tool_calls.empty() && r2.content == "Sunny.", "flat parse: answer only, thinking excluded");
}

}  // namespace

int main() {
  TestTable();
  TestDetect();
  TestStreamThinkAnswer();
  TestStreamCommentary();
  TestStreamTool();
  TestStreamMalformed();
  TestCanonicalize();
  TestFlatParse();
  std::printf("\n%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
