#include "qwen4moe_edit.h"

#include <stdexcept>

#include "r4dx_convert/safetensors_reader.hpp"

namespace r4dx::model {

namespace {

[[noreturn]] void Fail(const std::string& path, const std::string& what) {
  throw std::runtime_error("qwen4moe edit in " + path + ": " + what);
}

}  // namespace

std::shared_ptr<const Qwen4MoeEdit> LoadQwen4MoeEdit(const std::string& container_path, const nlohmann::json& metadata,
                                                     int64_t hidden, int64_t num_layers) {
  if (!metadata.is_object() || !metadata.contains("edit")) return nullptr;
  const nlohmann::json& e = metadata.at("edit");
  if (!e.is_object() || e.value("version", 0) != 1 || e.value("kind", std::string()) != "rank_output_projection") {
    Fail(container_path, "__metadata__.edit is not a version-1 rank_output_projection record");
  }
  const int k = e.value("rank", 0);
  if (k < 1 || k > 4) Fail(container_path, "rank must be 1..4");
  if (!e.contains("blocks") || !e.at("blocks").is_object()) Fail(container_path, "__metadata__.edit has no blocks");

  r4dx_convert::SafetensorsReader reader(r4dx_convert::Utf8ToWide(container_path));
  auto edit = std::make_shared<Qwen4MoeEdit>();
  edit->source = e.value("source", std::string());
  edit->hidden = hidden;
  auto read_block = [&](const std::string& b, Qwen4MoeEditBlock& out) {
    const std::string basis = b + ".basis", strength = b + ".strength";
    if (!reader.Has(basis) || !reader.Has(strength)) Fail(container_path, "missing " + basis + " / " + strength);
    const auto& mb = reader.Meta(basis);
    const auto& ms = reader.Meta(strength);
    if (mb.dtype != "F32" || mb.shape != std::vector<int64_t>{hidden, k}) {
      Fail(container_path, basis + " must be F32 [" + std::to_string(hidden) + ", " + std::to_string(k) + "]");
    }
    if (ms.dtype != "F32" || ms.ElemCount() != 1) Fail(container_path, strength + " must be F32 [1]");
    out.basis.resize(static_cast<size_t>(hidden * k));
    reader.ReadTensor(basis, out.basis.data());
    reader.ReadTensor(strength, &out.strength);
  };
  for (const auto& [key, blocks] : e.at("blocks").items()) {
    const int64_t li = std::stoll(key);
    if (li < 0 || li >= num_layers) Fail(container_path, "layer " + key + " out of range");
    Qwen4MoeEditLayer& L = edit->layers[li];
    L.k = k;
    for (const auto& blk : blocks) {
      const std::string name = blk.get<std::string>();
      const std::string stem = "edit.layers." + key + "." + name;
      if (name == "mixer") {
        L.has_mixer = true;
        read_block(stem, L.mixer);
      } else if (name == "moe") {
        L.has_moe = true;
        read_block(stem, L.moe);
      } else {
        Fail(container_path, "unknown block '" + name + "' on layer " + key);
      }
    }
  }
  if (edit->layers.empty()) Fail(container_path, "no edited layers");
  return edit;
}

}  // namespace r4dx::model
