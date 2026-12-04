#include "arch.h"

#include "gemma_config.h"
#include "hy_v3_config.h"
#include "inkling2_config.h"
#include "lfm2_config.h"
#include "llama_config.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace r4dx::model {

namespace {

bool IsGemma4Name(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "gemma4_unified" || s == "Gemma4UnifiedForConditionalGeneration";
}

bool IsLfm2Name(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "lfm2_moe" || s == "Lfm2MoeForCausalLM";
}

bool IsQwen4MoeName(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "qwen4_moe" || s == "Qwen4MoeForConditionalGeneration" || s == "Qwen4MoeForCausalLM";
}

bool IsQwen35MoeName(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "qwen3_5_moe" || s == "Qwen3_5MoeForConditionalGeneration" || s == "Qwen3_5MoeForCausalLM";
}

bool IsLlamaName(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "llama" || s == "LlamaForCausalLM";
}

bool IsInkling2Name(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "inkling2_loop" || s == "Inkling2LoopForConditionalGeneration" || s == "Inkling2LoopForCausalLM";
}

bool IsHyV3Name(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "hy_v3" || s == "HYV3ForCausalLM" || s == "HYV3SpeechForCausalLM";
}

bool EndsWith(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

nlohmann::json ReadContainerHeader(const std::string& container_path) {
  std::ifstream f(container_path, std::ios::binary);
  if (!f) return nullptr;
  uint64_t header_len = 0;
  f.read(reinterpret_cast<char*>(&header_len), 8);
  // A safetensors header is a JSON object of a few hundred KB at most here (Gemma 12B: ~90 KB). A
  // length past 1 GiB is not one: leave the file to the Qwen loader's own diagnostics.
  if (!f || header_len == 0 || header_len > (uint64_t{1} << 30)) return nullptr;
  std::string header_json(static_cast<size_t>(header_len), '\0');
  f.read(header_json.data(), static_cast<std::streamsize>(header_len));
  if (!f) return nullptr;
  nlohmann::json header = nlohmann::json::parse(header_json, nullptr, /*allow_exceptions=*/false);
  if (!header.is_object()) return nullptr;
  return header;
}

}  // namespace

Arch DetectArchFromMetadata(const nlohmann::json& metadata) {
  if (!metadata.is_object()) return Arch::kQwen35;
  if (metadata.contains("model_arch")) {
    const nlohmann::json& a = metadata.at("model_arch");
    const std::string s = a.is_string() ? a.get<std::string>() : std::string();
    if (s == ArchName(Arch::kGemma4)) return Arch::kGemma4;
    if (s == ArchName(Arch::kLfm2Moe)) return Arch::kLfm2Moe;
    if (s == ArchName(Arch::kQwen4Moe)) return Arch::kQwen4Moe;
    if (s == ArchName(Arch::kQwen35Moe)) return Arch::kQwen35Moe;
    if (s == ArchName(Arch::kLlama)) return Arch::kLlama;
    if (s == ArchName(Arch::kInkling2Loop)) return Arch::kInkling2Loop;
    if (s == ArchName(Arch::kHyV3)) return Arch::kHyV3;
    if (s == ArchName(Arch::kQwen35)) return Arch::kQwen35;
    throw std::runtime_error("r4dx::model::DetectArch: unknown __metadata__.model_arch " + a.dump() +
                             " (this build knows 'gemma4_unified', 'lfm2_moe', 'qwen4_moe', 'qwen3_5_moe', 'llama', "
                             "'inkling2_loop', 'hy_v3' and 'qwen3_5')");
  }
  if (metadata.contains("model_config") && metadata.at("model_config").is_object()) {
    const nlohmann::json& mc = metadata.at("model_config");
    if (mc.contains("model_type") && IsGemma4Name(mc.at("model_type"))) return Arch::kGemma4;
    if (mc.contains("model_type") && IsLfm2Name(mc.at("model_type"))) return Arch::kLfm2Moe;
    if (mc.contains("model_type") && IsQwen4MoeName(mc.at("model_type"))) return Arch::kQwen4Moe;
    if (mc.contains("model_type") && IsQwen35MoeName(mc.at("model_type"))) return Arch::kQwen35Moe;
    if (mc.contains("model_type") && IsLlamaName(mc.at("model_type"))) return Arch::kLlama;
    if (mc.contains("model_type") && IsInkling2Name(mc.at("model_type"))) return Arch::kInkling2Loop;
    if (mc.contains("model_type") && IsHyV3Name(mc.at("model_type"))) return Arch::kHyV3;
    if (mc.contains("architectures") && mc.at("architectures").is_array()) {
      for (const auto& a : mc.at("architectures"))
        if (IsHyV3Name(a)) return Arch::kHyV3;
      for (const auto& a : mc.at("architectures"))
        if (IsInkling2Name(a)) return Arch::kInkling2Loop;
      for (const auto& a : mc.at("architectures")) {
        if (IsGemma4Name(a)) return Arch::kGemma4;
        if (IsLfm2Name(a)) return Arch::kLfm2Moe;
      }
      for (const auto& a : mc.at("architectures"))
        if (IsQwen4MoeName(a)) return Arch::kQwen4Moe;
      for (const auto& a : mc.at("architectures"))
        if (IsQwen35MoeName(a)) return Arch::kQwen35Moe;
      for (const auto& a : mc.at("architectures"))
        if (IsLlamaName(a)) return Arch::kLlama;
    }
  }
  return Arch::kQwen35;
}

nlohmann::json ReadContainerMetadata(const std::string& container_path) {
  const nlohmann::json header = ReadContainerHeader(container_path);
  if (!header.is_object() || !header.contains("__metadata__")) return nullptr;
  return header.at("__metadata__");
}

std::string ContainerModelArchName(const std::string& container_path) {
  const nlohmann::json meta = ReadContainerMetadata(container_path);
  if (!meta.is_object()) return ArchName(Arch::kQwen35);
  return ArchName(DetectArchFromMetadata(meta));
}

Arch DetectArch(const std::string& container_path) {
  const nlohmann::json meta = ReadContainerMetadata(container_path);
  if (meta.is_null()) return Arch::kQwen35;
  return DetectArchFromMetadata(meta);
}

bool Qwen4MoeDefaultsToTrellis(const std::string& container_path) {
  const nlohmann::json meta = ReadContainerMetadata(container_path);
  if (meta.is_null()) return false;
  const Arch arch = DetectArchFromMetadata(meta);
  if (arch != Arch::kQwen4Moe && arch != Arch::kQwen35Moe) return false;  // qwen3_5_moe follows the same rule
  return meta.is_object() && meta.contains("quant") && meta.at("quant").is_object() &&
         meta.at("quant").contains("trellis");
}

std::optional<std::string> DetectDefaultLayout(const std::string& container_path) {
  const nlohmann::json hdr = ReadContainerHeader(container_path);
  if (!hdr.is_object() || !hdr.contains("__metadata__")) return std::nullopt;
  const nlohmann::json& meta = hdr.at("__metadata__");
  const Arch arch = DetectArchFromMetadata(meta);
  const bool quant_trellis = meta.is_object() && meta.contains("quant") && meta.at("quant").is_object() &&
                             meta.at("quant").contains("trellis");
  int n_trellis = 0;
  int n_mxfp8 = 0;
  int n_w8a16 = 0;
  int n_w4a16 = 0;
  int n_bf16 = 0;
  for (const auto& [k, _] : hdr.items()) {
    if (k == "__metadata__") continue;
    if (EndsWith(k, ".trellis.w")) ++n_trellis;
    else if (EndsWith(k, ".mxfp8.wq")) ++n_mxfp8;
    else if (EndsWith(k, ".w8a16.wq")) ++n_w8a16;
    else if (EndsWith(k, ".w4a16.wq")) ++n_w4a16;
    else if (EndsWith(k, ".bf16.w")) ++n_bf16;
  }
  if (quant_trellis || n_trellis > 0) return std::string("trellis");
  if (arch == Arch::kInkling2Loop && n_mxfp8 > 0) return std::string("mxfp8");
  if (n_w8a16 > n_bf16 && n_w8a16 >= n_w4a16) return std::string("w8a16");
  if (n_w4a16 > n_bf16 && n_w4a16 > n_w8a16) return std::string("w4a16");
  return std::nullopt;
}

bool ContainerHasNvfp4Experts(const std::string& container_path) {
  const nlohmann::json hdr = ReadContainerHeader(container_path);
  if (!hdr.is_object() || !hdr.contains("__metadata__")) return false;
  if (DetectArchFromMetadata(hdr.at("__metadata__")) != Arch::kInkling2Loop) return false;
  for (const auto& [k, _] : hdr.items()) {
    if (k == "__metadata__") continue;
    if (k.find(".moe.nvfp4.") != std::string::npos) return true;
  }
  return false;
}

int64_t ResolveContainerMaxCtx(const std::string& container_path, Arch arch, bool requested_given,
                               int64_t requested, bool extended_ctx) {
  if (arch == Arch::kLfm2Moe) {
    const nlohmann::json meta = ReadContainerMetadata(container_path);
    if (!meta.is_object() || !meta.contains("model_config"))
      throw std::runtime_error("ResolveContainerMaxCtx: " + container_path +
                               " has no __metadata__.model_config (needed for the LFM2 context default)");
    return Lfm2Config::FromModelConfig(meta.at("model_config")).ResolveMaxCtx(requested_given ? requested : 0);
  }
  if (arch == Arch::kLlama) {
    const nlohmann::json meta = ReadContainerMetadata(container_path);
    if (!meta.is_object() || !meta.contains("model_config"))
      throw std::runtime_error("ResolveContainerMaxCtx: " + container_path +
                               " has no __metadata__.model_config (needed for the Llama context default)");
    return LlamaConfig::FromModelConfig(meta.at("model_config")).ResolveMaxCtx(requested_given ? requested : 0);
  }
  if (arch == Arch::kInkling2Loop) {
    // The bound is the KV budget, not the config: no config field is needed (docs/inkling2-plan.md 0.4).
    return Inkling2Config::ResolveMaxCtx(requested_given ? requested : 0);
  }
  if (arch == Arch::kHyV3) {
    const nlohmann::json meta = ReadContainerMetadata(container_path);
    if (!meta.is_object() || !meta.contains("model_config"))
      throw std::runtime_error("ResolveContainerMaxCtx: " + container_path + " has no __metadata__.model_config");
    return HyV3Config::FromModelConfig(meta.at("model_config")).ResolveMaxCtx(requested_given ? requested : 0);
  }
  // kQwen35, kQwen4Moe and kQwen35Moe keep the caller's value (arch.h); only Gemma (and LFM2, Llama above) derive a default.
  if (arch != Arch::kGemma4) return requested;
  const nlohmann::json meta = ReadContainerMetadata(container_path);
  if (!meta.is_object() || !meta.contains("model_config"))
    throw std::runtime_error("ResolveContainerMaxCtx: " + container_path +
                             " has no __metadata__.model_config (needed for the Gemma context default)");
  const GemmaConfig cfg = GemmaConfig::FromModelConfig(meta.at("model_config"));
  const int64_t want = requested_given ? requested : (extended_ctx ? GemmaConfig::kExtendedMaxCtx : 0);
  return cfg.ResolveMaxCtx(want, extended_ctx);
}

}  // namespace r4dx::model
