// tests/server/test_dialect.cpp -- ModelDialect table, selection, arch cross-check and the
// prompt-state helpers the engine wiring (M1-14) will call.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include "dialect.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

using namespace r4dx::server;
using Start = ReasoningSplitter::StartState;

void TestTables() {
  const auto& q = Qwen35Dialect();
  CHECK(q.kind == DialectKind::kQwen35);
  CHECK(q.reasoning.close == "</think>" && q.reasoning.open.empty());
  CHECK(q.tool_open == "<tool_call>" && q.tool_close == "</tool_call>");
  CHECK(q.chat_template_polyfills && !q.bos_on_raw_prompt && q.has_reasoning_effort);
  CHECK(q.keep_special_on_decode.empty() && q.eos_ids.empty());

  const auto& g = Gemma4Dialect();
  CHECK(g.kind == DialectKind::kGemma4);
  CHECK(g.reasoning.open == "<|channel>thought\n" && g.reasoning.close == "<channel|>");
  CHECK(g.tool_open == "<|tool_call>" && g.tool_close == "<tool_call|>");
  CHECK(g.tool_open.size() - 1 == 11);
  CHECK(!g.chat_template_polyfills && g.bos_on_raw_prompt && !g.has_reasoning_effort);
  CHECK(g.keep_special_on_decode.size() == 5);
  CHECK((g.eos_ids == std::vector<int32_t>{1, 106, 50}));
  CHECK(&DialectFor(DialectKind::kGemma4) == &g && &DialectFor(DialectKind::kQwen35) == &q);
}

void TestParseName() {
  DialectKind k;
  CHECK(ParseDialectName("qwen35", &k) && k == DialectKind::kQwen35);
  CHECK(ParseDialectName("gemma4", &k) && k == DialectKind::kGemma4);
  CHECK(!ParseDialectName("auto", &k));
  CHECK(!ParseDialectName("Gemma4", &k));
  CHECK(!ParseDialectName("", &k));
}

void TestDetect() {
  CHECK(DetectDialect("{\"tokenizer_class\":\"GemmaTokenizer\"}", false) == DialectKind::kGemma4);
  CHECK(DetectDialect("{\"tokenizer_class\":\"Qwen2Tokenizer\"}", false) == DialectKind::kQwen35);
  CHECK(DetectDialect("{\"tokenizer_class\":\"Qwen2Tokenizer\"}", true) == DialectKind::kGemma4);
  CHECK(DetectDialect("not json", false) == DialectKind::kQwen35);
  CHECK(DetectDialect("not json", true) == DialectKind::kGemma4);
  CHECK(DetectDialect("", false) == DialectKind::kQwen35);
  CHECK(DetectDialect("[1,2]", false) == DialectKind::kQwen35);
  CHECK(DetectDialect("{\"tokenizer_class\":5}", false) == DialectKind::kQwen35);
}

void TestArchCheck() {
  CHECK(CheckDialectAgainstArch(Gemma4Dialect(), "gemma4_unified").empty());
  CHECK(CheckDialectAgainstArch(Gemma4Dialect(), "").empty());
  CHECK(!CheckDialectAgainstArch(Gemma4Dialect(), "qwen3_5").empty());
  CHECK(CheckDialectAgainstArch(Qwen35Dialect(), "qwen3_5").empty());
  CHECK(!CheckDialectAgainstArch(Qwen35Dialect(), "gemma4_unified").empty());
}

void TestPromptState() {
  const auto& q = Qwen35Dialect();
  const std::string qthink = "<|im_start|>assistant\n<think>\n";
  CHECK(q.ReasoningStart(true, qthink) == Start::kInReasoning);
  CHECK(q.ReasoningOpenInPrompt(true, qthink));
  CHECK(q.ReasoningStart(false, "<|im_start|>assistant\n<think>\n\n</think>\n\n") == Start::kAnswer);
  CHECK(!q.ReasoningOpenInPrompt(false, "x"));
  CHECK(q.CheckpointSuffix(true, qthink) == "<think>\n");
  CHECK(q.CheckpointSuffix(false, "<think>\n\n</think>\n\n").empty());

  const auto& g = Gemma4Dialect();
  const std::string on = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n";
  const std::string off = on + "<|channel>thought\n<channel|>";
  const std::string after_tool = "<bos>...<tool_response|><|channel>thought\n";
  CHECK(g.ReasoningStart(true, on) == Start::kExpectOpener);
  CHECK(!g.ReasoningOpenInPrompt(true, on));
  CHECK(g.ReasoningStart(true, after_tool) == Start::kInReasoning);
  CHECK(g.ReasoningOpenInPrompt(true, after_tool));
  CHECK(g.ReasoningStart(false, off) == Start::kExpectOpener);
  CHECK(!g.ReasoningOpenInPrompt(false, off));
  CHECK(g.CheckpointSuffix(false, off) == "<|channel>thought\n<channel|>");
  CHECK(g.CheckpointSuffix(true, on).empty());
  CHECK(g.CheckpointSuffix(true, after_tool).empty());
}

// ResolveDialectKind / ResolveTokenizerDir (task M1-14), over throwaway tokenizer directories.
void TestResolve() {
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "r4dx_test_dialect_resolve";
  fs::remove_all(root);
  auto make_dir = [&](const std::string& name, const std::string& config, const std::string& tokenizer_json) {
    const fs::path d = root / name;
    fs::create_directories(d);
    if (!config.empty()) std::ofstream(d / "tokenizer_config.json") << config;
    if (!tokenizer_json.empty()) std::ofstream(d / "tokenizer.json") << tokenizer_json;
    return d.string();
  };
  const std::string gemma_cfg = make_dir("gemma_cfg", "{\"tokenizer_class\":\"GemmaTokenizer\"}", "");
  const std::string gemma_vocab = make_dir("gemma_vocab", "{\"tokenizer_class\":\"TokenizersBackend\"}",
                                           "{\"added_tokens\":[{\"id\":105,\"content\":\"<|turn>\"}]}");
  const std::string qwen = make_dir("qwen", "{\"tokenizer_class\":\"Qwen2Tokenizer\"}",
                                    "{\"added_tokens\":[{\"id\":1,\"content\":\"<|im_start|>\"}]}");
  const std::string empty_dir = make_dir("empty", "", "");

  // an explicit request always wins, whatever the directory says
  CHECK(ResolveDialectKind(DialectKind::kQwen35, gemma_cfg, true) == DialectKind::kQwen35);
  CHECK(ResolveDialectKind(DialectKind::kGemma4, qwen, false) == DialectKind::kGemma4);
  // auto with a directory: tokenizer_config.json, then the vocab
  CHECK(ResolveDialectKind(std::nullopt, gemma_cfg, false) == DialectKind::kGemma4);
  CHECK(ResolveDialectKind(std::nullopt, gemma_vocab, false) == DialectKind::kGemma4);
  CHECK(ResolveDialectKind(std::nullopt, qwen, true) == DialectKind::kQwen35);  // the dir outranks the arch
  CHECK(ResolveDialectKind(std::nullopt, empty_dir, false) == DialectKind::kQwen35);
  // auto without a directory: the container's architecture
  CHECK(ResolveDialectKind(std::nullopt, "", true) == DialectKind::kGemma4);
  CHECK(ResolveDialectKind(std::nullopt, "", false) == DialectKind::kQwen35);

  CHECK(ResolveTokenizerDir(Qwen35Dialect(), "") == QwenDefaultTokenizerDir());
  CHECK(ResolveTokenizerDir(Gemma4Dialect(), "") == Gemma4Dialect().default_tokenizer_dir);
  CHECK(!Gemma4Dialect().default_tokenizer_dir.empty());
  CHECK(ResolveTokenizerDir(Gemma4Dialect(), "X:\\tok") == "X:\\tok");
  fs::remove_all(root);
}

// ---- LFM2.5 (docs/lfm2-plan.md 5.3, L2-3) ------------------------------------------------------------
void TestLfm2Table() {
  const auto& l = Lfm2Dialect();
  CHECK(l.kind == DialectKind::kLfm2 && std::string(l.name) == "lfm2");
  CHECK(&DialectFor(DialectKind::kLfm2) == &l);
  CHECK(l.reasoning.open.empty() && l.reasoning.close == "</think>");
  CHECK(l.prompt_reasoning_open == "<think>" && l.prompt_reasoning_closed.empty());
  CHECK(l.tool_open == "<|tool_call_start|>" && l.tool_close == "<|tool_call_end|>");
  CHECK(l.tool_open.size() == 19 && l.tool_open.size() - 1 == 18);  // gate holdback 18
  CHECK(!l.chat_template_polyfills && l.bos_on_raw_prompt && !l.has_reasoning_effort && l.forces_thinking);
  CHECK(l.keep_special_on_decode.empty());  // both tool markers and <think> are NON-special added tokens
  CHECK((l.eos_ids == std::vector<int32_t>{124900}));
  CHECK(!l.default_tokenizer_dir.empty());
  // generation_config.json defaults, LFM2 only
  CHECK(l.sampling.temperature && *l.sampling.temperature == 0.1f);
  CHECK(l.sampling.top_k && *l.sampling.top_k == 50);
  CHECK(l.sampling.repetition_penalty && *l.sampling.repetition_penalty == 1.05f);
  CHECK(!l.sampling.top_p && !l.sampling.min_p);
  // Qwen and Gemma carry no defaults and never force thinking: their requests are unchanged.
  for (const ModelDialect* d : {&Qwen35Dialect(), &Gemma4Dialect()}) {
    CHECK(!d->forces_thinking);
    CHECK(!d->sampling.temperature && !d->sampling.top_k && !d->sampling.top_p && !d->sampling.min_p &&
          !d->sampling.repetition_penalty);
  }
  DialectKind k;
  CHECK(ParseDialectName("lfm2", &k) && k == DialectKind::kLfm2);
  CHECK(!ParseDialectName("LFM2", &k));
}

void TestLfm2PromptState() {
  const auto& l = Lfm2Dialect();
  // The template ends the generation prompt with an open "<think>" (no newline). The model always thinks.
  const std::string prompt = "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>";
  CHECK(l.ReasoningStart(true, prompt) == Start::kInReasoning);
  CHECK(l.ReasoningOpenInPrompt(true, prompt));
  CHECK(l.CheckpointSuffix(true, prompt) == "<think>");
  // After a tool turn the prompt still ends with the same opener.
  CHECK(l.CheckpointSuffix(true, "...<|im_start|>tool\nr<|im_end|>\n<|im_start|>assistant\n<think>") == "<think>");
  CHECK(l.CheckpointSuffix(true, "no opener at the end").empty());
}

void TestLfm2Detect() {
  const std::string lfm_cfg = "{\"bos_token\":\"<|startoftext|>\",\"tokenizer_class\":\"TokenizersBackend\"}";
  CHECK(DetectDialect(lfm_cfg, false, true) == DialectKind::kLfm2);
  CHECK(DetectDialect(lfm_cfg, false, false) == DialectKind::kQwen35);  // bos alone is not enough
  CHECK(DetectDialect("{\"bos_token\":null}", false, true) == DialectKind::kQwen35);
  CHECK(DetectDialect("{\"bos_token\":\"<bos>\"}", false, true) == DialectKind::kQwen35);
  CHECK(DetectDialect("{\"tokenizer_class\":\"GemmaTokenizer\",\"bos_token\":\"<|startoftext|>\"}", false, true) ==
        DialectKind::kGemma4);  // Gemma outranks
  CHECK(DetectDialect(lfm_cfg, true, true) == DialectKind::kGemma4);
  CHECK(DetectDialect("not json", false, true) == DialectKind::kQwen35);
  // The two-argument form every existing caller uses is unchanged.
  CHECK(DetectDialect(lfm_cfg, false) == DialectKind::kQwen35);

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "r4dx_test_dialect_lfm2";
  fs::remove_all(root);
  fs::create_directories(root / "lfm");
  fs::create_directories(root / "noconfig_tool");
  std::ofstream(root / "lfm" / "tokenizer_config.json") << lfm_cfg;
  std::ofstream(root / "lfm" / "tokenizer.json")
      << "{\"added_tokens\":[{\"id\":124905,\"content\":\"<|tool_call_start|>\"}]}";
  std::ofstream(root / "noconfig_tool" / "tokenizer.json")
      << "{\"added_tokens\":[{\"id\":124905,\"content\":\"<|tool_call_start|>\"}]}";
  const std::string lfm = (root / "lfm").string();
  CHECK(ResolveDialectKind(std::nullopt, lfm, false) == DialectKind::kLfm2);
  CHECK(ResolveDialectKind(std::nullopt, (root / "noconfig_tool").string(), false) == DialectKind::kQwen35);
  CHECK(ResolveDialectKind(DialectKind::kQwen35, lfm, false) == DialectKind::kQwen35);  // explicit wins
  CHECK(ResolveDialectKind(DialectKind::kLfm2, "", false) == DialectKind::kLfm2);
  // no tokenizer dir: the container architecture decides
  CHECK(ResolveDialectKind(std::nullopt, "", false, true) == DialectKind::kLfm2);
  CHECK(ResolveDialectKind(std::nullopt, "", true, false) == DialectKind::kGemma4);
  CHECK(ResolveDialectKind(std::nullopt, "", false, false) == DialectKind::kQwen35);
  fs::remove_all(root);

  CHECK(ResolveTokenizerDir(Lfm2Dialect(), "") == Lfm2Dialect().default_tokenizer_dir);
  CHECK(ResolveTokenizerDir(Lfm2Dialect(), "X:\\lfm") == "X:\\lfm");
}

void TestLfm2ArchCheck() {
  CHECK(ArchNameIsLfm2("lfm2_moe") && ArchNameIsLfm2("lfm2") && !ArchNameIsLfm2("qwen3_5") && !ArchNameIsLfm2(""));
  CHECK(CheckDialectAgainstArch(Lfm2Dialect(), "lfm2_moe").empty());
  CHECK(CheckDialectAgainstArch(Lfm2Dialect(), "").empty());
  CHECK(!CheckDialectAgainstArch(Lfm2Dialect(), "qwen3_5").empty());
  CHECK(!CheckDialectAgainstArch(Lfm2Dialect(), "gemma4_unified").empty());
  CHECK(!CheckDialectAgainstArch(Qwen35Dialect(), "lfm2_moe").empty());
  CHECK(!CheckDialectAgainstArch(Gemma4Dialect(), "lfm2_moe").empty());
  CHECK(CheckDialectAgainstArch(Qwen35Dialect(), "qwen3_5").empty());  // unchanged
  // next to qwen4_moe (merge of origin/main): the LFM2 and qwen4_moe dialects refuse each other's containers
  CHECK(!CheckDialectAgainstArch(Lfm2Dialect(), "qwen4_moe").empty());
  CHECK(CheckDialectAgainstArch(Qwen4MoeDialect(), "lfm2_moe").find("--dialect lfm2") != std::string::npos);
  CHECK(ResolveDialectKindForArch(std::nullopt, "", "lfm2_moe") == DialectKind::kLfm2);
  CHECK(ResolveDialectKindForArch(DialectKind::kQwen35, "", "lfm2_moe") == DialectKind::kQwen35);  // explicit wins
}

// qwen4_moe: the flag refusals and the default-tokenizer-dir check (the dialect table itself is TestQwen4Moe below).
void TestQwen4MoeFlags() {
  const auto& q = Qwen35Dialect();
  const auto& e = Qwen4MoeDialect();
  DialectKind k;
  CHECK(!ParseDialectName("qwen4_exp", &k));  // the qwen4_exp dialect is gone
  CHECK(CheckDialectAgainstArch(e, "qwen4_moe").empty());
  CHECK(CheckDialectAgainstArch(q, "qwen4_moe").empty());
  CHECK(ResolveDialectKindForArch(std::nullopt, "", "qwen4_moe") == DialectKind::kQwen4Moe);
  CHECK(ResolveDialectKindForArch(DialectKind::kQwen35, "", "qwen4_moe") == DialectKind::kQwen35);
  CHECK(ResolveDialectKind(std::nullopt, "", false) == DialectKind::kQwen35);
  CHECK(ResolveDialectKind(std::nullopt, "", true) == DialectKind::kGemma4);

  // flags a qwen4_moe container refuses
  Qwen4MoeFlags f;
  CHECK(CheckQwen4MoeFlags(f).empty());
  f.tp = 2;
  CHECK(CheckQwen4MoeFlags(f).empty());
  f.tp = 4;
  CHECK(CheckQwen4MoeFlags(f).find("--tp 4") != std::string::npos);
  f = Qwen4MoeFlags{};
  f.pp = 2;
  CHECK(CheckQwen4MoeFlags(f).find("--pp 2") != std::string::npos);
  f.pp = 1;
  CHECK(CheckQwen4MoeFlags(f).empty());
  f.pp = -1;
  CHECK(CheckQwen4MoeFlags(f).empty());
  f = Qwen4MoeFlags{};
  f.mtp = 3;
  CHECK(CheckQwen4MoeFlags(f).empty());
  f.mtp = 16;
  CHECK(CheckQwen4MoeFlags(f).find("--mtp 16") != std::string::npos);
  f.tp = 2;
  f.mtp = 8;
  CHECK(CheckQwen4MoeFlags(f).find("--mtp 8") != std::string::npos);
  f = Qwen4MoeFlags{};
  f.dflash = true;
  CHECK(CheckQwen4MoeFlags(f).empty());  // the DFlash2 drafter is served
  f.mtp = 2;
  CHECK(CheckQwen4MoeFlags(f).find("--dflash together with --mtp") != std::string::npos);
  // --batch (docs/qwen4moe-batch.md): plain batched decode only
  f = Qwen4MoeFlags{};
  f.batch = 4;
  CHECK(CheckQwen4MoeFlags(f).empty());
  f.tp = 2;
  CHECK(CheckQwen4MoeFlags(f).empty());
  f.mtp = 2;
  CHECK(CheckQwen4MoeFlags(f).find("--batch 4 together with --mtp") != std::string::npos);
  f.mtp = 0;
  f.dflash = true;
  CHECK(CheckQwen4MoeFlags(f).find("--batch 4 together with --dflash") != std::string::npos);
  {
    const Qwen4MoeFlags g = MakeQwen4MoeFlags(1, 1, 0, false, false, false, 8);
    CHECK(g.batch == 8 && CheckQwen4MoeFlags(g).empty());
  }
  f = Qwen4MoeFlags{};
  f.images = true;  // vision is served (docs/qwen4moe-vision.md)
  CHECK(CheckQwen4MoeFlags(f).empty());
  f = Qwen4MoeFlags{};
  f.vision_on = true;
  CHECK(CheckQwen4MoeFlags(f).empty());
  // every refused flag is named in the one message
  f.tp = 4;
  f.pp = 2;
  f.mtp = 16;
  f.dflash = true;
  f.images = true;
  const std::string all = CheckQwen4MoeFlags(f);
  for (const char* want : {"--tp 4", "--pp 2", "--mtp 16", "--dflash"}) {
    CHECK(all.find(want) != std::string::npos);
  }

  // the default tokenizer directory must exist for qwen4_moe, with an actionable message when it does not
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "r4dx_test_dialect_q4moe_tok";
  fs::remove_all(root);
  fs::create_directories(root / "has");
  std::ofstream(root / "has" / "tokenizer.json") << "{}";
  const std::string has = (root / "has").string();
  const std::string missing = (root / "missing").string();
  const std::string miss_err = CheckDefaultTokenizerDir(e, missing, /*user_given=*/false);
  CHECK(miss_err.find("--tokenizer-dir") != std::string::npos && miss_err.find(missing) != std::string::npos);
  CHECK(CheckDefaultTokenizerDir(e, has, false).empty());
  CHECK(CheckDefaultTokenizerDir(e, missing, /*user_given=*/true).empty());  // the loader names that one itself
  CHECK(CheckDefaultTokenizerDir(q, missing, false).empty());                // other dialects: unchanged
  CHECK(CheckDefaultTokenizerDir(Gemma4Dialect(), missing, false).empty());
  fs::remove_all(root);
}

// Nanbeige4.3-33B (docs/nanbeige-plan.md 5.3): Qwen's text surface under its own name, its own EOS / BOS / tokenizer
// directory, and the dense llama arch's only dialect.
void TestNanbeige() {
  const auto& n = NanbeigeDialect();
  const auto& q = Qwen35Dialect();
  CHECK(n.kind == DialectKind::kNanbeige && std::string(n.name) == "nanbeige");
  CHECK(n.reasoning.close == q.reasoning.close && n.reasoning.open == q.reasoning.open &&
        n.prompt_reasoning_open == "<think>\n" && n.tool_open == "<tool_call>" && n.tool_close == "</tool_call>");
  CHECK(!n.chat_template_polyfills && n.bos_on_raw_prompt && !n.has_reasoning_effort && !n.forces_thinking);
  CHECK(n.eos_ids == std::vector<int32_t>{166101});
  CHECK(n.default_tokenizer_dir.find("Nanbeige4.3-33B-tok") != std::string::npos);
  CHECK(&DialectFor(DialectKind::kNanbeige) == &n);
  DialectKind k = DialectKind::kQwen35;
  CHECK(ParseDialectName("nanbeige", &k) && k == DialectKind::kNanbeige);
  // Detection: LlamaTokenizer + <|im_start|> BOS; either alone is not Nanbeige.
  CHECK(DetectDialect(R"({"tokenizer_class": "LlamaTokenizer", "bos_token": "<|im_start|>"})", false) == DialectKind::kNanbeige);
  CHECK(DetectDialect(R"({"tokenizer_class": "LlamaTokenizer", "bos_token": "<s>"})", false) == DialectKind::kQwen35);
  CHECK(DetectDialect(R"({"tokenizer_class": "Qwen2Tokenizer", "bos_token": "<|im_start|>"})", false) == DialectKind::kQwen35);
  CHECK(DetectDialect(R"({"tokenizer_class": "GemmaTokenizer", "bos_token": "<|im_start|>"})", false) == DialectKind::kGemma4);
  CHECK(ResolveDialectKindForArch(std::nullopt, "", "llama") == DialectKind::kNanbeige);
  CHECK(ResolveDialectKindForArch(std::nullopt, "", "qwen3_5") == DialectKind::kQwen35);
  // Prompt state: the Qwen rules.
  CHECK(n.ReasoningStart(true, "...<|im_start|>assistant\n<think>\n") == Start::kInReasoning);
  CHECK(n.ReasoningStart(false, "...<|im_start|>assistant\n<think>\n\n</think>\n\n") == Start::kAnswer);
  CHECK(n.CheckpointSuffix(true, "x<think>\n") == "<think>\n");
  // Arch cross-check: nanbeige <-> llama only.
  CHECK(CheckDialectAgainstArch(n, "llama").empty());
  CHECK(!CheckDialectAgainstArch(n, "qwen3_5").empty() && !CheckDialectAgainstArch(n, "lfm2_moe").empty());
  const std::string err = CheckDialectAgainstArch(q, "llama");
  CHECK(err.find("--dialect nanbeige") != std::string::npos);
  CHECK(!CheckDialectAgainstArch(Gemma4Dialect(), "llama").empty() && !CheckDialectAgainstArch(Lfm2Dialect(), "llama").empty());
  // The other dialects are unchanged on their own archs.
  CHECK(CheckDialectAgainstArch(q, "qwen3_5").empty() && CheckDialectAgainstArch(Lfm2Dialect(), "lfm2_moe").empty());
}

void TestQwen4Moe() {
  const auto& m = Qwen4MoeDialect();
  CHECK(m.kind == DialectKind::kQwen4Moe);
  CHECK(std::string(m.name) == "qwen4_moe");
  CHECK(&DialectFor(DialectKind::kQwen4Moe) == &m);
  CHECK(m.prompt_reasoning_open == "<think>");
  CHECK(m.prompt_reasoning_closed == "<think></think>");
  CHECK(m.keep_special_on_decode ==
        std::vector<std::string>({"<think>", "</think>", "<tool_call>", "</tool_call>"}));
  CHECK(!m.chat_template_polyfills && !m.bos_on_raw_prompt && m.has_reasoning_effort);
  CHECK(m.eos_ids == std::vector<int32_t>({248046, 248044}));

  CHECK(DetectDialect(R"({"tokenizer_class":"TokenizersBackend","response_template":{"fields":{"reasoning_content":{"open":"<think>","close":"</think>"}}}})", false) ==
        DialectKind::kQwen4Moe);

  DialectKind k = DialectKind::kQwen35;
  CHECK(ParseDialectName("qwen4_moe", &k) && k == DialectKind::kQwen4Moe);
  CHECK(ResolveDialectKindForArch(std::nullopt, "", "qwen4_moe") == DialectKind::kQwen4Moe);
  CHECK(CheckDialectAgainstArch(m, "qwen4_moe").empty());
  CHECK(CheckDialectAgainstArch(m, "qwen3_5").empty());
  CHECK(!CheckDialectAgainstArch(m, "gemma4_unified").empty());
  CHECK(!CheckDialectAgainstArch(m, "lfm2_moe").empty());

  const std::string pthink = "<|im_start|>assistant\n<think>";
  CHECK(m.ReasoningStart(true, pthink) == Start::kInReasoning);
  CHECK(m.ReasoningStart(false, "<|im_start|>assistant\n<think></think>") == Start::kAnswer);
  CHECK(m.ReasoningOpenInPrompt(true, pthink));
  CHECK(m.CheckpointSuffix(true, pthink) == "<think>");

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "r4dx_test_dialect_q4moe_tok";
  fs::remove_all(root);
  fs::create_directories(root / "compat_only" / "tokenizer-compat");
  std::ofstream(root / "compat_only" / "tokenizer-compat" / "tokenizer.json") << "{}";
  std::ofstream(root / "compat_only" / "tokenizer-compat" / "tokenizer_config.json")
      << R"({"tokenizer_class":"TokenizersBackend","response_template":{"fields":{"reasoning_content":{"open":"<think>"}}}})";
  const std::string resolved = ResolveTokenizerDir(m, (root / "compat_only").string());
  CHECK(resolved == (root / "compat_only" / "tokenizer-compat").string() ||
        resolved == (root / "compat_only").string() + "/tokenizer-compat");
  CHECK(ResolveDialectKindForArch(std::nullopt, (root / "compat_only").string(), "qwen3_5") == DialectKind::kQwen4Moe);
  CHECK(ResolveDialectKindForArch(std::nullopt, (root / "compat_only").string(), "qwen4_moe") == DialectKind::kQwen4Moe);
  const std::string miss_err = CheckDefaultTokenizerDir(m, (root / "missing").string(), /*user_given=*/false);
  CHECK(miss_err.find("tokenizer-compat") != std::string::npos);
  fs::remove_all(root);
}

}  // namespace

int main() {
  TestLfm2Table();
  TestLfm2PromptState();
  TestLfm2Detect();
  TestLfm2ArchCheck();
  TestResolve();
  TestTables();
  TestParseName();
  TestDetect();
  TestArchCheck();
  TestPromptState();
  TestQwen4MoeFlags();
  TestQwen4Moe();
  TestNanbeige();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::puts("test_dialect: OK");
  return 0;
}
