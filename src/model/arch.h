// r4dx::model::Arch -- which text-model family a container holds, decided from its header alone
// (docs/gemma4-plan.md 3.2, task M1-1 / M1-24; docs/qwen4moe-plan.md 4.1, task M1-1).
//
// LoadTextModel (tp_model.cpp) calls DetectArch(container_path) before it builds anything: kQwen35
// goes down the unchanged Model / TpModel branches, kGemma4 to LoadGemmaTextModel, kQwen4Moe to
// LoadQwen4MoeTextModel. The enum is also
// carried on ModelConfig::arch (model_config.h), so a TextModel's Config() tells the server which
// family it loaded (server dialect cross-check, CheckDialectAgainstArch).
//
// CPU-only and HIP-free: arch.cpp reads the safetensors-shell header (8-byte length + JSON), never
// a tensor.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "nlohmann/json.hpp"

namespace r4dx::model {

enum class Arch {
  kQwen35,    // Qwen3.5/3.8 hybrid GDN + full attention (every container before Gemma support)
  kGemma4,    // gemma4_unified: sliding + full attention, sandwich norms, GeGLU, tied head
  kLfm2Moe,   // lfm2_moe (LFM2.5-24B-A2B): ShortConv + attention, dense then 64-expert MoE FFN, tied head
  kQwen4Moe,  // qwen4_moe (Qwen4-35B-A3B): GDN + QSA, 256-expert MoE, hyper-connections, PLE
  kQwen35Moe, // qwen3_5_moe (Ornith-1.5-122B): the Qwen3.5 GDN + full-attention hybrid with a 256-expert top-8 MoE FFN
  kLlama,     // llama (Nanbeige4.3-33B): dense, every layer full GQA attention + SwiGLU MLP, untied head
  kInkling2Loop,  // inkling2_loop (Inkling-2-Mini): 24 stored layers, 6-17 looped 3x (48 visits), no RoPE, AttnRes, 128-expert MoE
  kHyV3,      // hy_v3 (Hy-MT3-30B-A3B): full GQA attention + qk_norm, dense layer 0 then 128-expert MoE + shared expert, untied head
  kGlimmer,   // muse_glimmer (Muse Glimmer 1.5-30B): 3 sliding + 1 global gated GQA + SwiGLU MLP, untied head
  kNemoChonk, // nemochonk (NemoChonk-Nano-95B-A7B): 3-stream hyper-conn, GDP + MQA/DSA, shortcut latent MoE
};

// Stable on-disk / log spelling: `__metadata__.model_arch` for Gemma, LFM2 and qwen4_moe, "qwen3_5"
// for Qwen (which carries no such key). server/dialect.cpp's CheckDialectAgainstArch keys off the
// "gemma" / "lfm2" prefixes, so "qwen4_moe" pairs with the Qwen dialect.
inline const char* ArchName(Arch a) {
  switch (a) {
    case Arch::kQwen35:
      return "qwen3_5";
    case Arch::kGemma4:
      return "gemma4_unified";
    case Arch::kLfm2Moe:
      return "lfm2_moe";
    case Arch::kQwen4Moe:
      return "qwen4_moe";
    case Arch::kQwen35Moe:
      return "qwen3_5_moe";
    case Arch::kLlama:
      return "llama";
    case Arch::kInkling2Loop:
      return "inkling2_loop";
    case Arch::kHyV3:
      return "hy_v3";
    case Arch::kGlimmer:
      return "muse_glimmer";
    case Arch::kNemoChonk:
      return "nemochonk";
  }
  return "qwen3_5";  // unreachable: every enumerator is handled above
}

// The arch a `__metadata__` object describes:
//   1. `model_arch` present: "gemma4_unified" -> kGemma4, "qwen4_moe" -> kQwen4Moe, "llama" -> kLlama,
//      "muse_glimmer" -> kGlimmer, "qwen3_5" ->
//      kQwen35, anything else throws std::runtime_error (an unknown family must not be loaded as Qwen);
//   2. otherwise `model_config.model_type` / `model_config.architectures` naming Gemma 4
//      ("gemma4_unified", "Gemma4UnifiedForConditionalGeneration") -> kGemma4, or naming qwen4_moe
//      ("qwen4_moe", "Qwen4MoeForConditionalGeneration") -> kQwen4Moe, or naming Llama ("llama",
//      "LlamaForCausalLM") -> kLlama, or naming Muse Glimmer ("muse_glimmer",
//      "MuseGlimmerForConditionalGeneration") -> kGlimmer;
//   3. otherwise kQwen35: every container written before `model_arch` existed (and the selftest
//      containers, which have no model_config at all).
Arch DetectArchFromMetadata(const nlohmann::json& metadata);

// DetectArchFromMetadata of `container_path`'s `__metadata__`. A file that cannot be opened, is not
// a safetensors shell, or has no `__metadata__` yields kQwen35: that is today's behaviour, and the
// Qwen loader then reports its own (unchanged) error for the same file.
Arch DetectArch(const std::string& container_path);

// `container_path`'s `__metadata__` object (the safetensors-shell header only, never a tensor), or a
// null json when the file cannot be opened / is not a shell / has no `__metadata__`.
nlohmann::json ReadContainerMetadata(const std::string& container_path);

// Raw architecture name string for dialect selection: returns "qwen4_moe" when the container's
// `__metadata__.model_arch` (or `model_config`) identifies `qwen4_moe`, else `ArchName(DetectArch(container_path))`.
std::string ContainerModelArchName(const std::string& container_path);

// True for a qwen4_moe container whose `__metadata__` carries a `quant.trellis` payload: such a container runs the
// trellis layout when no --layout was given (docs/qwen4moe.md "Run"). r4dx-cli and r4dx-server apply it only when
// --layout was not given; every other arch (and a qwen4_moe container without the payload) is false. Throws what
// DetectArchFromMetadata throws for an unknown `model_arch`.
bool Qwen4MoeDefaultsToTrellis(const std::string& container_path);

// Auto-detect the default --layout for `container_path` when --layout is omitted or "auto".
// Returns std::nullopt when the container defaults to bf16 (e.g. bf16-only or dual bf16+w4a16)
// or cannot be read. Throws what DetectArchFromMetadata throws for an unknown `model_arch`.
std::optional<std::string> DetectDefaultLayout(const std::string& container_path);

// True for an inkling2_loop container whose header contains native NVFP4 expert tensors (".moe.nvfp4.").
bool ContainerHasNvfp4Experts(const std::string& container_path);

// The `max_ctx` a run on `container_path` gets (docs/gemma4-plan.md section 9.1, task M1-14), shared by
// r4dx-cli and r4dx-server so the two cannot drift:
//   * kQwen35 and kQwen4Moe: `requested` unchanged -- the callers' own default (262144, which is
//     also qwen4_moe's max_position_embeddings) and every explicit value behave exactly as before
//     this function existed; the file is not read;
//   * kLlama: LlamaConfig::ResolveMaxCtx on the container's model_config: the default is min(32768,
//     max_position_embeddings) (KV, not the rope, is the limit: docs/nanbeige-plan.md 2.2), an explicit value larger
//     than max_position_embeddings throws; `extended_ctx` does not change that;
//   * kLfm2Moe: Lfm2Config::ResolveMaxCtx on the container's (flat) model_config: the default is the config's
//     max_position_embeddings (131072), an explicit larger value throws std::invalid_argument (no rope
//     scaling exists beyond it, so there is no extended-context opt-in; `extended_ctx` does not change that);
//   * kInkling2Loop: Inkling2Config::ResolveMaxCtx (docs/inkling2-plan.md 0.4): the default is 131072 (the KV budget,
//     not the checkpoint's 1048576 model_max_length), an explicit value up to 1048576 is allowed, above it throws;
//   * kGemma4: GemmaConfig::ResolveMaxCtx on the container's text_config. `requested_given` false means
//     the user passed no --max-ctx: the default is the checkpoint's max_position_embeddings (131072
//     for Huihui), or kExtendedMaxCtx (262144) when `extended_ctx` (the opt-in flag) is set. An explicit
//     value above the checkpoint's own limit throws std::invalid_argument unless `extended_ctx`.
// Throws std::runtime_error when a Gemma container's model_config does not parse.
int64_t ResolveContainerMaxCtx(const std::string& container_path, Arch arch, bool requested_given,
                               int64_t requested, bool extended_ctx);

}  // namespace r4dx::model
