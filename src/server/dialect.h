// r4dx::server::ModelDialect -- the per-model-family text surface the server needs beyond what the
// chat template renders: where reasoning opens/closes, how tool calls are delimited, which special
// tokens must survive detokenization, and a few prompt/sampling conventions (docs/gemma4-plan.md
// section 5.3's table). Pure data plus a few CPU-only helpers: no HIP, no r4dx::model dependency, so
// it is unit-testable alone (tests/server/test_dialect.cpp) like reasoning_splitter.h.
//
// Selected once (Engine::LoadAndStart, task M1-14) from `--dialect {auto|qwen35|gemma4|lfm2|qwen4_moe|...}`. Qwen3.5
// is the default and its entries reproduce today's hard-coded server behavior byte for byte.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "r4dx/models_root.h"
#include "reasoning_splitter.h"

namespace r4dx::server {

enum class DialectKind { kQwen35, kGemma4, kLfm2, kQwen4Moe, kNanbeige, kInkling2, kHyV3, kGlimmer, kNemoChonk };

// The historical tokenizer directory (server_args.h / src/cli/cli_args.h defaults), <R4DX_MODELS_ROOT>\Huihui-Qwen3.8-27B-abliterated (root default E:\models): what an empty
// --tokenizer-dir resolves to for the Qwen dialect, whose ModelDialect::default_tokenizer_dir is empty.
inline std::string QwenDefaultTokenizerDir() { return r4dx::ModelsPath("Huihui-Qwen3.8-27B-abliterated"); }

struct ModelDialect {
  DialectKind kind = DialectKind::kQwen35;
  const char* name = "qwen35";

  // Reasoning markers. Qwen: opener is part of the prompt ("<think>\n"), only the close tag is ever
  // scanned. Gemma: the model generates "<|channel>thought\n" ... "<channel|>" itself.
  ReasoningSyntax reasoning;
  // The text a rendered prompt ends with when thinking is ON and the reasoning span is already open
  // in the prompt: Qwen "<think>\n", Gemma "<|channel>thought\n" (only after a tool response).
  std::string prompt_reasoning_open;
  // Gemma, thinking OFF: the template appends this empty, pre-closed span to the generation prompt.
  std::string prompt_reasoning_closed;

  // Tool-call delimiters (the gate's opener and the parser's span markers).
  std::string tool_open;
  std::string tool_close;

  // Special tokens whose text must reach the splitter/parser (decode keep-list; empty for Qwen,
  // whose markers are non-special added tokens).
  std::vector<std::string> keep_special_on_decode;

  bool chat_template_polyfills = true;   // minja polyfills (must be off for Gemma)
  bool bos_on_raw_prompt = false;        // /v1/completions prepends bos_id()
  bool has_reasoning_effort = true;      // template understands `reasoning_effort`
  // LFM2.5: the model ALWAYS thinks (the generation prompt ends with an open "<think>", there is no
  // thinking-off prompt), so the request's enable_thinking / reasoning_effort / --think are ignored and
  // the resolved enable_thinking is true (usage.reasoning_tokens is always reported). False elsewhere.
  bool forces_thinking = false;
  // Inkling-2: the generation is a stream of typed PARTS (<|message_model|> [name] <|content_thinking|> | <|content_text|> |
  // <|content_invoke_tool_json|> ... <|end_message|>), parsed by Inkling2StreamParser (inkling2_stream_parser.h). The text
  // ReasoningSplitter / ReasoningLocator / ToolStreamGate and the `reasoning` / `tool_*` markers below do not apply to it.
  bool structured_parts = false;
  // Inkling-2: `reasoning_effort` / `reasoning.effort` may be a JSON number (the template renders "Thinking effort level: <n>",
  // range [0, 0.99], validated by ResolveInkling2ReasoningEffort). Every other dialect keeps the 400 on a non-string effort.
  bool numeric_reasoning_effort = false;
  // The model's own generation_config sampling defaults, applied to a request that leaves the field out (and
  // only where the operator did not pass the matching --default-* flag). Empty (every field nullopt) for Qwen
  // and Gemma: their requests keep exactly the server's --default-* values, as before this struct existed.
  struct SamplingDefaults {
    std::optional<float> temperature;
    std::optional<int> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> repetition_penalty;
  } sampling;
  // Default EOS ids (generation_config.json); empty means "use the tokenizer's own list" (Qwen).
  std::vector<int32_t> eos_ids;
  // Default tokenizer directory (empty: the server's historical hard-coded default).
  std::string default_tokenizer_dir;

  // Where generated text starts relative to reasoning, given the resolved `enable_thinking` and the
  // rendered prompt. Qwen thinking on: kInReasoning (prompt ends "<think>\n"); off: kAnswer.
  // Gemma thinking on: kInReasoning when the prompt ends with `prompt_reasoning_open` (after a tool
  // response), else kExpectOpener; thinking off: kExpectOpener as well (the pre-closed span is in the
  // prompt, so the model normally answers directly, but a stray opener is still split cleanly).
  ReasoningSplitter::StartState ReasoningStart(bool enable_thinking, std::string_view rendered_prompt) const;

  // True iff the rendered prompt ends with an open reasoning span (OnStart's
  // `reasoning_open_in_prompt`).
  bool ReasoningOpenInPrompt(bool enable_thinking, std::string_view rendered_prompt) const;

  // Text suffix of the rendered prompt that the engine's checkpoint logic must stay clear of (the
  // text whose token count is `ckpt_back`, task M1-14): Qwen thinking on "<think>\n" (1 token),
  // Gemma thinking off "<|channel>thought\n<channel|>" (expected 4 tokens). Empty when none applies;
  // the caller encodes it to count tokens.
  std::string CheckpointSuffix(bool enable_thinking, std::string_view rendered_prompt) const;
};

const ModelDialect& Qwen35Dialect();
const ModelDialect& Gemma4Dialect();
const ModelDialect& Lfm2Dialect();
// Qwen4-35B-A3B (`qwen4_moe`): `<think>` opened in the prompt (no trailing newline), `</think>` closes;
// `tokenizer-compat/` provides `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, EOS [248046, 248044].
const ModelDialect& Qwen4MoeDialect();
// Nanbeige4.3-33B (the dense `llama` arch, docs/nanbeige-plan.md 5.3): Qwen's text surface ("<think>\n" opened in the
// prompt, "</think>" closes; "<tool_call>" with <function=..><parameter=..> bodies, the Qwen XML parser), EOS
// <|im_end|> (166101), no reasoning_effort, no polyfills (the template is rendered as written: its golden passes
// without them), BOS <|im_start|> on raw prompts (the tokenizer's post-processor; chat prompts carry it as text),
// default tokenizer directory <R4DX_MODELS_ROOT>\Nanbeige\Nanbeige4.3-33B-tok (chat_template.jinja extracted there).
const ModelDialect& NanbeigeDialect();
// Inkling-2-Mini (arch "inkling2_loop", docs/inkling2-plan.md section 6): typed-part output (structured_parts), the five part
// markers kept by decode, EOS <|content_model_end_sampling|> (200006), sampling temperature 1.0 (generation_config.json), no BOS,
// no polyfills (the chat template renders as written), the template takes `reasoning_effort` (a level name or a number in
// [0, 0.99]; enable_thinking=false means effort "none"), and it has NO generation prompt: the prompt ends after the last message and
// the model emits its own <|message_model|>, so CheckpointSuffix is always empty (see its definition for why).
const ModelDialect& Inkling2Dialect();
const ModelDialect& HyV3Dialect();
// Muse Glimmer 1.5 (arch "muse_glimmer", docs/glimmer-plan.md section 5): recipient-channel output
// (`<|start|>assistant to=self<|message|>` thinking / `to=user` answer / `to=<tool>` tool calls, the
// response_template's open patterns), `<atem:function_calls>` tool blocks, EOS [200001, 200008],
// sampling temperature 1.0 / top_p 0.95 / top_k 64 (generation_config.json), reasoning_effort
// low|medium|high|xhigh (default xhigh).
const ModelDialect& GlimmerDialect();
const ModelDialect& NemoChonkDialect();
const ModelDialect& DialectFor(DialectKind kind);

// "qwen35" / "gemma4" / "lfm2" / "qwen4_moe" / "nanbeige" / "inkling2" / "hy_v3" / "glimmer" / "nemochonk" (case-sensitive).
// Returns false for anything else (including "auto").
bool ParseDialectName(std::string_view s, DialectKind* out);

// `--dialect auto`: Gemma iff tokenizer_config.json says `tokenizer_class == "GemmaTokenizer"` or
// `has_turn_token` (the vocab contains "<|turn>"); otherwise Qwen. Malformed JSON counts as "no
// information" (falls back on `has_turn_token`).
//
// LFM2.5 (`has_tool_call_token`: the vocab contains "<|tool_call_start|>"): tokenizer_config.json has
// `bos_token == "<|startoftext|>"` AND the vocab has that tool token (checked after Gemma, so a Gemma
// config still wins). The default for `has_tool_call_token` keeps every existing two-argument call as is.
// Nanbeige: tokenizer_config.json has `tokenizer_class == "LlamaTokenizer"` AND `bos_token == "<|im_start|>"`.
// Inkling-2 (`has_inkling2_tokens`: the vocab contains BOTH "<|message_model|>" and "<|content_model_end_sampling|>"; checked
// after Gemma and LFM2).
// Glimmer (`has_glimmer_tokens`: the vocab contains "<|start|>" (the recipient-channel opener, absent from every
// other family); checked after Gemma, LFM2 and Inkling-2).
DialectKind DetectDialect(std::string_view tokenizer_config_json, bool has_turn_token,
                          bool has_tool_call_token = false, bool has_inkling2_tokens = false,
                          bool has_glimmer_tokens = false);

// The dialect a run uses (shared by r4dx-server's Engine and r4dx-cli, task M1-14): `requested` (an
// explicit --dialect) wins; otherwise, when `tokenizer_dir` is non-empty, DetectDialect over its
// tokenizer_config.json and a scan of tokenizer.json for the "<|turn>" token; otherwise (no tokenizer
// dir given) `container_is_gemma` / `container_is_lfm2` -- the container header's architecture.
DialectKind ResolveDialectKind(std::optional<DialectKind> requested, const std::string& tokenizer_dir,
                               bool container_is_gemma, bool container_is_lfm2 = false);

// ResolveDialectKind with the container's architecture string (ArchName(DetectArch(container)): "qwen3_5",
// "gemma4_unified", "lfm2_moe", "qwen4_moe"; empty/unknown = Qwen3.5) instead of the bools ("lfm2*" is
// container_is_lfm2, ArchNameIsLfm2). Same rules, plus: a "qwen4_moe"
// container resolves to kQwen4Moe whenever the tokenizer (or its absence) does not say Gemma. A Gemma
// tokenizer on a qwen4_moe container still resolves to kGemma4, which CheckDialectAgainstArch then refuses.
// A "llama" container with no tokenizer dir resolves to kNanbeige (the only llama checkpoint r4dx serves); an "inkling2_loop"
// container with no tokenizer dir resolves to kInkling2.
DialectKind ResolveDialectKindForArch(std::optional<DialectKind> requested, const std::string& tokenizer_dir,
                                      std::string_view container_arch);

// The fail-fast message for the qwen4_moe dialect when no --tokenizer-dir was given and the default
// tokenizer directory has no tokenizer.json: `resolved_dir` is ResolveTokenizerDir's answer, `user_given` whether
// --tokenizer-dir named it. "" in every other case (other dialects, an explicit directory -- the tokenizer
// loader's own error names that one -- or a directory that is there), so Qwen3.5 and Gemma behave as before.
std::string CheckDefaultTokenizerDir(const ModelDialect& d, const std::string& resolved_dir, bool user_given);

// What r4dx-cli / r4dx-server were asked for that a qwen4_moe container cannot do (
// the model owns its two-card split, so no --tp/--pp; MTP and the DFlash2 drafter are exclusive of each other and there is no vision tower).
struct Qwen4MoeFlags {
  int64_t tp = 1;           // --tp
  int64_t pp = -1;          // --pp (-1: not given, follows R4DX_PP, which the loader refuses on its own)
  int64_t mtp = 0;          // --mtp K
  bool dflash = false;      // --dflash <container> given
  bool vision_on = false;   // --vision on
  bool images = false;      // --image given (CLI only)
  int64_t batch = 0;        // --batch N (server only; docs/qwen4moe-batch.md): plain batched decode, no speculation
};
// The one place the CLI and the server's engine turn their parsed arguments into Qwen4MoeFlags (plain values, so
// neither caller's arg struct leaks in here). `images` is only meaningful for the CLI (--image).
Qwen4MoeFlags MakeQwen4MoeFlags(int64_t tp, int64_t pp, int64_t mtp, bool dflash_given, bool vision_on, bool images,
                                int64_t batch = 0);
// "" when every flag is acceptable, otherwise one fail-fast message naming every refused flag. Run before the model
// load (the loader throws too, later and less precisely).
std::string CheckQwen4MoeFlags(const Qwen4MoeFlags& f);

// `requested` when non-empty; else the dialect's default_tokenizer_dir, else (Qwen) the historical
// QwenDefaultTokenizerDir(). Resolves `<dir>/tokenizer-compat` when `<dir>/tokenizer.json` is absent.
std::string ResolveTokenizerDir(const ModelDialect& d, const std::string& requested);

// Cross-check a chosen dialect against the loaded model's architecture string (TextModel::Config(),
// task M1-24; empty means unknown and always passes). Returns "" when consistent, otherwise a
// fail-fast error message.
std::string CheckDialectAgainstArch(const ModelDialect& d, std::string_view model_arch);

// True iff `model_arch` (a container `__metadata__.model_arch` / r4dx::model::ArchName spelling) names the
// LFM2 family: the "lfm2" prefix ("lfm2_moe"). String-only on purpose: server code must not depend on
// Arch::kLfm2Moe (lane C's arch.h change), only on the spelling it writes.
bool ArchNameIsLfm2(std::string_view model_arch);
// True iff `model_arch` is the Inkling-2 container spelling "inkling2_loop" (string-only, like ArchNameIsLfm2: the model lane owns
// the Arch enum).
bool ArchNameIsInkling2(std::string_view model_arch);
// True iff `model_arch` is the Muse Glimmer container spelling "muse_glimmer" (string-only, like ArchNameIsLfm2).
bool ArchNameIsGlimmer(std::string_view model_arch);

}  // namespace r4dx::server
