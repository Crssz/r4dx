#include <iostream>
#include <string>

#include "dialect.h"

using r4dx::server::CheckDialectAgainstArch;
using r4dx::server::DialectFor;
using r4dx::server::DialectKind;
using r4dx::server::NemoChonkDialect;
using r4dx::server::ParseDialectName;
using r4dx::server::ResolveDialectKindForArch;

namespace {

int g_checks = 0;

void Check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  DialectKind k = DialectKind::kQwen35;
  Check(ParseDialectName("nemochonk", &k) && k == DialectKind::kNemoChonk, "ParseDialectName");

  const auto& d = DialectFor(DialectKind::kNemoChonk);
  Check(std::string(d.name) == "nemochonk", "name");
  Check(d.reasoning.open == "[THINK]" && d.reasoning.close == "[/THINK]", "reasoning markers");
  Check(d.tool_open == "[TOOL_CALLS]", "tool_open");
  Check(d.eos_ids.size() == 1 && d.eos_ids[0] == 2, "eos_ids");
  Check(d.bos_on_raw_prompt, "bos_on_raw_prompt");
  Check(!d.chat_template_polyfills, "polyfills off");

  Check(ResolveDialectKindForArch(std::nullopt, "", "nemochonk") == DialectKind::kNemoChonk, "auto resolve");
  Check(CheckDialectAgainstArch(d, "nemochonk").empty(), "match nemochonk");
  Check(!CheckDialectAgainstArch(d, "qwen3_5").empty(), "mismatch qwen3_5");
  Check(!CheckDialectAgainstArch(DialectFor(DialectKind::kQwen35), "nemochonk").empty(), "qwen35 vs nemochonk");

  // NemoChonk emits [THINK]...[/THINK] after [/INST], never leaving the span open in the prompt.
  Check(!d.ReasoningOpenInPrompt(true, "[INST]hi[/INST]"), "ReasoningOpenInPrompt true");
  Check(!d.ReasoningOpenInPrompt(false, "[INST]hi[/INST]"), "ReasoningOpenInPrompt false");
  Check(d.ReasoningStart(true, "[INST]hi[/INST]") == r4dx::server::ReasoningSplitter::StartState::kExpectOpener,
        "ReasoningStart true -> kExpectOpener");
  Check(d.ReasoningStart(false, "[INST]hi[/INST]") == r4dx::server::ReasoningSplitter::StartState::kExpectOpener,
        "ReasoningStart false -> kExpectOpener");

  // Also ensure the singleton matches
  Check(&d == &NemoChonkDialect(), "singleton");

  std::cout << "test_nemochonk_dialect: PASS (" << g_checks << " checks)\n";
  return 0;
}
