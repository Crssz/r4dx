#include "arch.h"

#include "gemma_config.h"
#include "glimmer_config.h"
#include "hy_v3_config.h"
#include "inkling2_config.h"
#include "lfm2_config.h"
#include "llama_config.h"
#include "nemochonk_config.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>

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

bool IsGlimmerName(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "muse_glimmer" || s == "MuseGlimmerForConditionalGeneration" ||
         s == "muse_glimmer_text" || s == "MuseGlimmerTextModel";
}

bool IsNemoChonkName(const nlohmann::json& v) {
  if (!v.is_string()) return false;
  const std::string s = v.get<std::string>();
  return s == "nemochonk" || s == "NemoChonkForCausalLM";
}

bool EndsWith(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool ReadHeaderBytes(const std::string& container_path, std::string* out) {
  std::ifstream f(container_path, std::ios::binary);
  if (!f) return false;
  uint64_t header_len = 0;
  f.read(reinterpret_cast<char*>(&header_len), 8);
  // A safetensors header is a JSON object of a few hundred KB at most here (Gemma 12B: ~90 KB). A
  // length past 1 GiB is not one: leave the file to the Qwen loader's own diagnostics.
  if (!f || header_len == 0 || header_len > (uint64_t{1} << 30)) return false;
  out->resize(static_cast<size_t>(header_len));
  f.read(out->data(), static_cast<std::streamsize>(header_len));
  return static_cast<bool>(f);
}

void SkipWs(const char*& p, const char* end) {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
}

bool ParsePlainString(const char*& p, const char* end, std::string_view& out) {
  if (p >= end || *p != '"') return false;
  ++p;
  const char* start = p;
  while (p < end) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c == '"') {
      out = std::string_view(start, static_cast<size_t>(p - start));
      ++p;
      return true;
    }
    if (c == '\\' || c < 0x20) return false;
    ++p;
  }
  return false;
}

bool SkipJsonString(const char*& p, const char* end) {
  if (p >= end || *p != '"') return false;
  ++p;
  while (p < end) {
    const char c = *p++;
    if (c == '"') return true;
    if (c == '\\') {
      if (p >= end) return false;
      ++p;
    }
  }
  return false;
}

bool SkipJsonValue(const char*& p, const char* end) {
  SkipWs(p, end);
  if (p >= end) return false;
  const char c = *p;
  if (c == '"') return SkipJsonString(p, end);
  if (c == '{' || c == '[') {
    int depth = 0;
    while (p < end) {
      const char ch = *p;
      if (ch == '"') {
        if (!SkipJsonString(p, end)) return false;
        continue;
      }
      if (ch == '{' || ch == '[') {
        ++depth;
      } else if (ch == '}' || ch == ']') {
        --depth;
        if (depth == 0) {
          ++p;
          return true;
        }
      }
      ++p;
    }
    return false;
  }
  while (p < end) {
    const char ch = *p;
    if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
    ++p;
  }
  return true;
}

nlohmann::json ReadContainerHeader(const std::string& container_path) {
  std::string header_json;
  if (!ReadHeaderBytes(container_path, &header_json)) return nullptr;
  nlohmann::json header = nlohmann::json::parse(header_json, nullptr, /*allow_exceptions=*/false);
  if (!header.is_object()) return nullptr;
  return header;
}

bool ScanSafetensorsHeader(const std::string& container_path, nlohmann::json* meta_out,
                           const std::function<void(std::string_view)>& on_key) {
  std::string header_json;
  if (!ReadHeaderBytes(container_path, &header_json)) return false;
  const char* p = header_json.data();
  const char* const end = p + header_json.size();
  std::string_view meta_slice;
  bool fast_ok = false;
  SkipWs(p, end);
  if (p < end && *p == '{') {
    ++p;
    SkipWs(p, end);
    if (p < end && *p == '}') {
      ++p;
      SkipWs(p, end);
      fast_ok = (p == end);
    } else {
      while (p < end) {
        std::string_view key;
        if (!ParsePlainString(p, end, key)) break;
        SkipWs(p, end);
        if (p >= end || *p != ':') break;
        ++p;
        SkipWs(p, end);
        const char* const val_start = p;
        if (!SkipJsonValue(p, end)) break;
        if (key == "__metadata__") {
          meta_slice = std::string_view(val_start, static_cast<size_t>(p - val_start));
          if (!on_key) {
            fast_ok = true;
            break;
          }
        } else if (on_key) {
          on_key(key);
        }
        SkipWs(p, end);
        if (p < end && *p == ',') {
          ++p;
          SkipWs(p, end);
          continue;
        }
        if (p < end && *p == '}') {
          ++p;
          SkipWs(p, end);
          fast_ok = (p == end);
          break;
        }
        break;
      }
    }
  }
  if (fast_ok) {
    if (meta_out != nullptr) {
      if (meta_slice.empty()) {
        *meta_out = nullptr;
      } else {
        *meta_out = nlohmann::json::parse(meta_slice.begin(), meta_slice.end(), nullptr, /*allow_exceptions=*/false);
        if (meta_out->is_discarded()) return false;
      }
    }
    return true;
  }
  nlohmann::json hdr = nlohmann::json::parse(header_json, nullptr, /*allow_exceptions=*/false);
  if (!hdr.is_object()) return false;
  if (meta_out != nullptr) {
    *meta_out = hdr.contains("__metadata__") ? hdr.at("__metadata__") : nlohmann::json(nullptr);
  }
  if (on_key) {
    for (const auto& [k, _] : hdr.items()) {
      if (k != "__metadata__") on_key(k);
    }
  }
  return true;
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
    if (s == ArchName(Arch::kGlimmer)) return Arch::kGlimmer;
    if (s == ArchName(Arch::kNemoChonk)) return Arch::kNemoChonk;
    if (s == ArchName(Arch::kQwen35)) return Arch::kQwen35;
    throw std::runtime_error("r4dx::model::DetectArch: unknown __metadata__.model_arch " + a.dump() +
                             " (this build knows 'gemma4_unified', 'lfm2_moe', 'qwen4_moe', 'qwen3_5_moe', 'llama', "
                             "'inkling2_loop', 'hy_v3', 'muse_glimmer', 'nemochonk' and 'qwen3_5')");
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
    if (mc.contains("model_type") && IsGlimmerName(mc.at("model_type"))) return Arch::kGlimmer;
    if (mc.contains("model_type") && IsNemoChonkName(mc.at("model_type"))) return Arch::kNemoChonk;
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
      for (const auto& a : mc.at("architectures"))
        if (IsGlimmerName(a)) return Arch::kGlimmer;
      for (const auto& a : mc.at("architectures"))
        if (IsNemoChonkName(a)) return Arch::kNemoChonk;
    }
  }
  return Arch::kQwen35;
}

nlohmann::json ReadContainerMetadata(const std::string& container_path) {
  nlohmann::json meta;
  if (!ScanSafetensorsHeader(container_path, &meta, {})) return nullptr;
  return meta;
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
  nlohmann::json meta;
  int n_trellis = 0;
  int n_mxfp8 = 0;
  int n_w8a16 = 0;
  int n_w4a16 = 0;
  int n_w4a4 = 0;
  int n_bf16 = 0;
  const bool ok = ScanSafetensorsHeader(container_path, &meta, [&](std::string_view k) {
    if (EndsWith(k, ".trellis.w")) ++n_trellis;
    else if (EndsWith(k, ".mxfp8.wq")) ++n_mxfp8;
    else if (EndsWith(k, ".w8a16.wq")) ++n_w8a16;
    else if (EndsWith(k, ".w4a16.wq")) ++n_w4a16;
    else if (EndsWith(k, ".w4a4.wq")) ++n_w4a4;
    else if (EndsWith(k, ".bf16.w")) ++n_bf16;
  });
  if (!ok || meta.is_null()) return std::nullopt;
  const Arch arch = DetectArchFromMetadata(meta);
  const bool quant_trellis = meta.is_object() && meta.contains("quant") && meta.at("quant").is_object() &&
                             meta.at("quant").contains("trellis");
  if (quant_trellis || n_trellis > 0) return std::string("trellis");
  if (arch == Arch::kInkling2Loop && n_mxfp8 > 0) return std::string("mxfp8");
  // qwen4_moe's mxfp8 body (docs/qwen4moe-fp8.md): mostly .mxfp8.wq linears, a w4a16 or bf16 head.
  if (n_mxfp8 > n_bf16 && n_mxfp8 > n_w4a16 && n_mxfp8 > n_w8a16) return std::string("mxfp8");
  if (n_w8a16 > n_bf16 && n_w8a16 >= n_w4a16) return std::string("w8a16");
  if (n_w4a4 > n_bf16 && n_w4a4 > n_w4a16) return std::string("w4a4");
  if (n_w4a16 > n_bf16 && n_w4a16 > n_w8a16) return std::string("w4a16");
  return std::nullopt;
}

bool ContainerHasNvfp4Experts(const std::string& container_path) {
  nlohmann::json meta;
  bool found = false;
  if (!ScanSafetensorsHeader(container_path, &meta, [&](std::string_view k) {
        if (!found && k.find(".moe.nvfp4.") != std::string_view::npos) found = true;
      })) {
    return false;
  }
  if (meta.is_null() || DetectArchFromMetadata(meta) != Arch::kInkling2Loop) return false;
  return found;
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
  if (arch == Arch::kGlimmer) {
    const nlohmann::json meta = ReadContainerMetadata(container_path);
    if (!meta.is_object() || !meta.contains("model_config"))
      throw std::runtime_error("ResolveContainerMaxCtx: " + container_path +
                               " has no __metadata__.model_config (needed for the Glimmer context default)");
    return GlimmerConfig::FromModelConfig(meta.at("model_config"))
        .ResolveMaxCtx(requested_given ? requested : 0);
  }
  if (arch == Arch::kNemoChonk) {
    const nlohmann::json meta = ReadContainerMetadata(container_path);
    if (!meta.is_object() || !meta.contains("model_config"))
      throw std::runtime_error("ResolveContainerMaxCtx: " + container_path +
                               " has no __metadata__.model_config (needed for the NemoChonk context default)");
    return NemoChonkConfig::FromModelConfig(meta.at("model_config"))
        .ResolveMaxCtx(requested_given ? requested : 0);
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
