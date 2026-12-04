// tests/server/test_q4moe_dialect.cpp -- the container-header half of the qwen4_moe dialect wiring: a synthetic
// safetensors shell whose `__metadata__.model_arch` is "qwen4_moe" must resolve to the qwen4_moe dialect with no flag,
// a Gemma request against it must be refused, an explicit request must still win, and the retired qwen4_exp arch is
// refused. CPU only (r4dx_model_arch + r4dx_server_core); the pure-dialect checks are in test_dialect.cpp.

#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include "arch.h"
#include "dialect.h"
#include "nlohmann/json.hpp"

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
namespace fs = std::filesystem;
using r4dx::model::Arch;

// A safetensors shell: u64 LE header length, then the JSON header holding only `__metadata__` (no tensors).
std::string WriteShell(const fs::path& path, const nlohmann::json& metadata) {
  const std::string header = nlohmann::json{{"__metadata__", metadata}}.dump();
  const uint64_t len = header.size();
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&len), 8);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  return path.string();
}

void WriteFile(const fs::path& path, const std::string& body) { std::ofstream(path, std::ios::binary) << body; }

DialectKind Resolve(const std::string& container, std::optional<DialectKind> requested, const std::string& tok_dir) {
  return ResolveDialectKindForArch(requested, tok_dir, r4dx::model::ArchName(r4dx::model::DetectArch(container)));
}

}  // namespace

int main() {
  // arch name <-> dialect name round trip
  CHECK(std::string(r4dx::model::ArchName(Arch::kQwen4Moe)) == "qwen4_moe");
  CHECK(r4dx::model::DetectArchFromMetadata({{"model_arch", "qwen4_moe"}}) == Arch::kQwen4Moe);
  DialectKind parsed;
  CHECK(ParseDialectName(r4dx::model::ArchName(Arch::kQwen4Moe), &parsed) && parsed == DialectKind::kQwen4Moe);
  CHECK(std::string(Qwen4MoeDialect().name) == r4dx::model::ArchName(Arch::kQwen4Moe));

  // the legacy qwen4_exp (Swift-1.5) arch is no longer accepted
  bool legacy_refused = false;
  try {
    r4dx::model::DetectArchFromMetadata({{"model_arch", "qwen4_exp"}});
  } catch (const std::exception&) {
    legacy_refused = true;
  }
  CHECK(legacy_refused);
  CHECK(!ParseDialectName("qwen4_exp", &parsed));

  const fs::path root = fs::temp_directory_path() / "r4dx_test_q4moe_dialect";
  fs::remove_all(root);
  fs::create_directories(root / "qwen_tok");
  fs::create_directories(root / "gemma_tok");
  WriteFile(root / "qwen_tok" / "tokenizer_config.json", R"({"tokenizer_class":"Qwen2Tokenizer"})");
  WriteFile(root / "qwen_tok" / "tokenizer.json", "{}");
  WriteFile(root / "gemma_tok" / "tokenizer_config.json", R"({"tokenizer_class":"GemmaTokenizer"})");
  WriteFile(root / "gemma_tok" / "tokenizer.json", "{}");
  const std::string qwen_tok = (root / "qwen_tok").string();
  const std::string gemma_tok = (root / "gemma_tok").string();

  const std::string q4m = WriteShell(root / "q4moe.r4dx", {{"model_arch", "qwen4_moe"}, {"model_id", "Qwen/Qwen4-35B-A3B"}});
  const std::string q35 = WriteShell(root / "q35.r4dx", {{"model_arch", "qwen3_5"}});
  const std::string gem = WriteShell(root / "gemma.r4dx", {{"model_arch", "gemma4_unified"}});
  // model_config alone (no model_arch) also names qwen4_moe
  const std::string q4m_cfg_only =
      WriteShell(root / "q4mcfg.r4dx", {{"model_config", {{"model_type", "qwen4_moe"}}}});

  CHECK(r4dx::model::DetectArch(q4m) == Arch::kQwen4Moe);
  CHECK(r4dx::model::DetectArch(q4m_cfg_only) == Arch::kQwen4Moe);
  CHECK(r4dx::model::ContainerModelArchName(q4m) == "qwen4_moe");
  CHECK(r4dx::model::ContainerModelArchName(q4m_cfg_only) == "qwen4_moe");

  // no flag, no tokenizer dir: the container header alone picks the dialect
  CHECK(Resolve(q4m, std::nullopt, "") == DialectKind::kQwen4Moe);
  CHECK(Resolve(q4m_cfg_only, std::nullopt, "") == DialectKind::kQwen4Moe);
  CHECK(Resolve(q35, std::nullopt, "") == DialectKind::kQwen35);
  CHECK(Resolve(gem, std::nullopt, "") == DialectKind::kGemma4);
  // a Qwen tokenizer dir does not change a qwen4_moe container's dialect
  CHECK(Resolve(q4m, std::nullopt, qwen_tok) == DialectKind::kQwen4Moe);
  CHECK(Resolve(q35, std::nullopt, qwen_tok) == DialectKind::kQwen35);
  // a Gemma tokenizer on a qwen4_moe container resolves to gemma4 ... and the arch check refuses that
  CHECK(Resolve(q4m, std::nullopt, gemma_tok) == DialectKind::kGemma4);
  const std::string arch = r4dx::model::ArchName(r4dx::model::DetectArchFromMetadata(r4dx::model::ReadContainerMetadata(q4m)));
  CHECK(arch == "qwen4_moe");
  CHECK(!CheckDialectAgainstArch(DialectFor(Resolve(q4m, std::nullopt, gemma_tok)), arch).empty());
  CHECK(!CheckDialectAgainstArch(Gemma4Dialect(), arch).empty());
  // the auto-resolved dialect passes its own container's check
  CHECK(CheckDialectAgainstArch(DialectFor(Resolve(q4m, std::nullopt, "")), arch).empty());
  // an explicit --dialect wins over the container and the tokenizer dir
  CHECK(Resolve(q4m, DialectKind::kQwen35, "") == DialectKind::kQwen35);
  CHECK(Resolve(q35, DialectKind::kQwen4Moe, qwen_tok) == DialectKind::kQwen4Moe);
  CHECK(Resolve(q4m, DialectKind::kGemma4, "") == DialectKind::kGemma4);

  // --max-ctx: qwen4_moe keeps the caller's value (the file is not read)
  CHECK(r4dx::model::ResolveContainerMaxCtx(q4m, Arch::kQwen4Moe, /*requested_given=*/false, 262144,
                                            /*extended_ctx=*/false) == 262144);
  CHECK(r4dx::model::ResolveContainerMaxCtx(q4m, Arch::kQwen4Moe, /*requested_given=*/true, 32768,
                                            /*extended_ctx=*/false) == 32768);

  fs::remove_all(root);
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::puts("test_q4moe_dialect: OK");
  return 0;
}
