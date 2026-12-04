// r4dx-convert's GGUF source for qwen4_moe (Qwen4-35B-A3B): a llama.cpp `qwen4exp` GGUF (e.g.
// orcarouter/Qwen4-35B-A3B-abliterated-GGUF, mixed Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / BF16 / F16 / F32)
// presented to the converter as the HF checkpoint's own tensor names, dequantized on demand.
//
// `r4dx-convert --input <HF dir> --gguf-source <file.gguf>`: the HF directory supplies config.json,
// model.safetensors.index.json (tensor enumeration) and, with --vision on, the model.visual.* shards; every
// language-model, lm_head and mtp.* tensor comes from the GGUF through this overlay, so the rest of the
// qwen4_moe branch (qwen4moe_layout.cpp, the quantizers, the writer) runs unchanged.
//
// The overlay inverts every transform llama.cpp b12973's convert_hf_to_gguf (conversion/qwen4exp.py,
// conversion/qwen.py: _LinearAttentionVReorderBase, Qwen3NextModel, Qwen2MoeModel, _QwenMtpMixin) applies:
//   * zero-centred norm gammas stored +1 (every `*norm.weight` but linear_attn.norm, plus the PLE and indexer
//     norms)                                                                       -> value - 1
//   * linear_attn.A_log stored as ssm_a = -exp(A_log)                               -> log(-ssm_a)
//   * GDN V heads reordered from grouped-by-K-head to tiled (num_k 16, 2 V per K): the V rows of in_proj_qkv,
//     in_proj_z, in_proj_a / in_proj_b, A_log, dt_bias, the V channels of conv1d, the input columns of out_proj
//                                                                                   -> the inverse permutation
//   * merged weights: attn_qkv_gate = [in_proj_qkv ; in_proj_z], ssm_beta_alpha = [in_proj_b ; in_proj_a]
//     (GDN layers), hc_{attn,ffn}_down_inject = [input_mix_weight_down ; block_inject_weight] (every layer),
//     indexer.{q,k}_proj = index_qk_proj split, nextn.eh_proj = [fc_embedding | fc_hidden] (columns)
//                                                                                   -> row / column slices
//   * fused 3-D experts split into ffn_{gate,up,down}_exps [E, ., .]              -> per-expert 2-D slices
//     (`<p>.mlp.experts.{e}.{gate,up,down}_proj.weight`, the names the qwen4_moe layout registers)
//   * conv1d weights squeezed [C, k]                                               -> [C, 1, k]
// The PLE n-gram table (per_layer_token_embd, IQ4_NL) is NOT provided here: it goes to the --ngram-sidecar file
// (tools/reference/qwen4moe/ngram_sidecar.py from-gguf).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"
#include "r4dx_convert/gguf_reader.hpp"
#include "r4dx_convert/safetensors_reader.hpp"

namespace r4dx_convert::qwen4moe_gguf {

// One virtual HF tensor: a 2-D view [rows, cols] of one GGUF tensor (an expert slice of a 3-D one), rows picked by
// `row_map` (empty = rows [row0, row0 + rows) of the source), columns by `col_map` (empty = [col0, col0 + cols)),
// then an element-wise op. 1-D sources are one row. `shape` is the HF shape (its element count == rows * cols).
struct Recipe {
  enum class Op { kNone, kMinusOne, kLogNeg };
  std::string gguf;
  int64_t expert = -1;  // >= 0: slice `expert` of a 3-D [E, ne1, ne0] tensor
  int64_t rows = 0, cols = 0;
  int64_t row0 = 0, col0 = 0;
  std::vector<int64_t> row_map, col_map;
  Op op = Op::kNone;
  TensorMeta meta;  // dtype BF16 (F32 for A_log / dt_bias), HF shape
};

class GgufOverlay final : public TensorOverlay {
 public:
  // Opens `gguf_path`, checks its `qwen4exp.*` hyperparameters against `config` (text_config), builds one Recipe per
  // HF text / lm_head / mtp tensor and checks every GGUF tensor but the n-gram table is used by some recipe. Throws
  // std::runtime_error naming the first mismatch.
  static std::shared_ptr<GgufOverlay> Create(const std::string& gguf_path, const nlohmann::json& config);

  size_t TensorCount() const { return recipes_.size(); }
  const GgufReader& Reader() const { return *gguf_; }
  // Per GGUF type, the number of source tensors read (for the run log / metadata).
  nlohmann::json SourceTypes() const;

  bool Provides(const std::string& name) const override;
  const TensorMeta& Meta(const std::string& name) const override;
  const uint8_t* Data(const std::string& name) const override;
  const uint8_t* DataRows(const std::string& name, int64_t row0, int64_t nrows,
                          std::vector<uint8_t>& scratch) const override;
  // Drops every checkpoint name under model.language_model., mtp. and lm_head (the GGUF replaces them, the
  // n-gram shards included: the sidecar holds the table) and adds the virtual names. model.visual.* stays.
  void RewriteNames(std::vector<std::string>& names) const override;

  // The recipe of `name` (tests).
  const Recipe& RecipeOf(const std::string& name) const;
  // Rows [row0, row0 + nrows) of `name` as float32, after the op (tests and the BF16/F32 encoders).
  std::vector<float> RowsF32(const std::string& name, int64_t row0, int64_t nrows) const;

 private:
  GgufOverlay() = default;

  std::unique_ptr<GgufReader> gguf_;
  std::unordered_map<std::string, Recipe> recipes_;
};

// Installs the overlay on `model`; returns it (its TensorCount() is the number of virtual tensors).
std::shared_ptr<GgufOverlay> InstallGgufSource(ShardedModel& model, const std::string& gguf_path,
                                               const nlohmann::json& config);

}  // namespace r4dx_convert::qwen4moe_gguf
