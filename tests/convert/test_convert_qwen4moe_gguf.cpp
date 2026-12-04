// tests/convert/test_convert_qwen4moe_gguf.cpp -- CPU-only (ctest `convert_qwen4moe_gguf`).
//
// The qwen4_moe GGUF source (src/convert/qwen4moe_gguf_source.hpp) against the HF checkpoint it was made from:
// every virtual tensor whose HF original is on disk (Qwen/Qwen4-35B-A3B bf16 shards; only some may be downloaded)
// is compared element-wise. Each llama.cpp transform the overlay inverts (V-head reorder, +1 norms, -exp(A_log),
// merged qkv|z, beta|alpha, down|inject, indexer q|k, expert slices) shows up here as a relative error near the
// source quantization's (Q8_0 ~0.5 %, F32 / BF16 exact up to the -1 / log round trip) when right and near sqrt(2)
// when a permutation or slice is wrong. The GGUF is abliterated (a refusal direction projected out of the weights
// that WRITE to the residual stream), so those tensors get a looser bound; the readers must match tightly.
//
//   R4DX_Q4MOE_GGUF    default E:\models\orcarouter\Qwen4-35B-A3B-abliterated-GGUF\Qwen4-35B-A3B-abliterated-Mix-33G.gguf
//   R4DX_Q4MOE_HF_DIR  default E:\models\Qwen\Qwen4-35B-A3B (config.json + index; shards that are absent are skipped)
// Exits 77 (SKIPPED) when either is absent.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "qwen4moe_gguf_source.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx_convert/safetensors_reader.hpp"

namespace fs = std::filesystem;
using r4dx_convert::ShardedModel;
using r4dx_convert::qwen4moe_gguf::GgufOverlay;

namespace {

std::string Env(const char* k, const char* def) {
  const char* v = std::getenv(k);
  return v && *v ? v : def;
}

bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// The class a tensor belongs to for the report and its bound: "writer" tensors write into the residual stream
// (abliteration changed them), everything else reads it.
std::string ClassOf(const std::string& n) {
  std::string c = n;
  for (const char* p : {"model.language_model.layers.", "mtp.layers."}) {
    if (c.rfind(p, 0) == 0) {
      const size_t dot = c.find('.', std::string(p).size());
      c = c.substr(dot + 1);
    }
  }
  if (c.rfind("mlp.experts.", 0) == 0) c = "mlp.experts.N." + c.substr(c.find('.', 12) + 1);
  return c;
}

bool IsWriter(const std::string& cls) {
  return EndsWith(cls, "o_proj.weight") || EndsWith(cls, "out_proj.weight") || EndsWith(cls, "down_proj.weight") ||
         EndsWith(cls, "block_inject_weight.weight") || EndsWith(cls, "embed_tokens.weight") ||
         EndsWith(cls, "value_proj.weight") || EndsWith(cls, "input_mix_weight_up.weight");
}

}  // namespace

int main() {
  const std::string gguf = Env("R4DX_Q4MOE_GGUF",
                               "E:\\models\\orcarouter\\Qwen4-35B-A3B-abliterated-GGUF\\Qwen4-35B-A3B-abliterated-Mix-33G.gguf");
  const std::string hf_dir = Env("R4DX_Q4MOE_HF_DIR", "E:\\models\\Qwen\\Qwen4-35B-A3B");
  if (!fs::exists(fs::u8path(gguf)) || !fs::exists(fs::u8path(hf_dir) / "model.safetensors.index.json")) {
    std::printf("SKIP: %s or %s\\model.safetensors.index.json is absent\n", gguf.c_str(), hf_dir.c_str());
    return 77;
  }
  nlohmann::json config;
  std::ifstream(fs::u8path(hf_dir) / "config.json") >> config;
  nlohmann::json index;
  std::ifstream(fs::u8path(hf_dir) / "model.safetensors.index.json") >> index;

  std::shared_ptr<GgufOverlay> ov = GgufOverlay::Create(gguf, config);
  std::printf("overlay: %zu virtual tensors\n", ov->TensorCount());
  ShardedModel hf(hf_dir);  // no overlay: the checkpoint's own bytes

  struct Stat {
    int n = 0;
    double worst = 0.0;
    std::string worst_name;
  };
  std::map<std::string, Stat> by_class;
  int compared = 0, failures = 0, skipped_absent = 0;
  for (auto it = index.at("weight_map").begin(); it != index.at("weight_map").end(); ++it) {
    const std::string name = it.key();
    if (!ov->Provides(name)) continue;
    const fs::path shard = fs::u8path(hf_dir) / it.value().get<std::string>();
    std::error_code ec;
    if (!fs::exists(shard, ec)) {
      ++skipped_absent;
      continue;
    }
    const r4dx_convert::TensorMeta& hm = hf.Meta(name);
    const r4dx_convert::TensorMeta& om = ov->Meta(name);
    if (hm.shape != om.shape) {
      std::printf("FAIL %s: HF shape %s, overlay %s\n", name.c_str(), nlohmann::json(hm.shape).dump().c_str(),
                  nlohmann::json(om.shape).dump().c_str());
      ++failures;
      continue;
    }
    const std::vector<float> got = ov->RowsF32(name, 0, ov->RecipeOf(name).rows);
    const uint8_t* raw = hf.Data(name);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      float want = 0.0f;
      if (hm.dtype == "BF16") want = r4dx::core::Bf16ToFloat(reinterpret_cast<const uint16_t*>(raw)[i]);
      else if (hm.dtype == "F32") want = reinterpret_cast<const float*>(raw)[i];
      else {
        std::printf("FAIL %s: HF dtype %s not handled\n", name.c_str(), hm.dtype.c_str());
        ++failures;
        break;
      }
      const double d = static_cast<double>(got[i]) - want;
      num += d * d;
      den += static_cast<double>(want) * want;
    }
    const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    Stat& s = by_class[ClassOf(name)];
    ++s.n;
    if (rel > s.worst) {
      s.worst = rel;
      s.worst_name = name;
    }
    ++compared;
  }

  // Routed experts: HF stores them fused (<p>mlp.experts.gate_up_proj [E, 2I, H] = gate | up, down_proj [E, H, I]);
  // the overlay provides <p>mlp.experts.{e}.{gate,up,down}_proj.weight. Every 8th expert of each fused tensor on disk.
  for (auto it = index.at("weight_map").begin(); it != index.at("weight_map").end(); ++it) {
    const std::string name = it.key();
    const bool gu = EndsWith(name, "mlp.experts.gate_up_proj"), dn = EndsWith(name, "mlp.experts.down_proj");
    if (!gu && !dn) continue;
    std::error_code ec;
    if (!fs::exists(fs::u8path(hf_dir) / it.value().get<std::string>(), ec)) {
      ++skipped_absent;
      continue;
    }
    const std::string pre = name.substr(0, name.size() - (gu ? std::strlen("gate_up_proj") : std::strlen("down_proj")));
    const r4dx_convert::TensorMeta& hm = hf.Meta(name);
    if (hm.dtype != "BF16" || hm.shape.size() != 3) {
      std::printf("FAIL %s: want a 3-D BF16 tensor, got %s %s\n", name.c_str(), hm.dtype.c_str(),
                  nlohmann::json(hm.shape).dump().c_str());
      ++failures;
      continue;
    }
    const int64_t E = hm.shape[0], R = hm.shape[1], C = hm.shape[2];
    const uint16_t* raw = reinterpret_cast<const uint16_t*>(hf.Data(name));
    for (int64_t e = 0; e < E; e += 8) {
      struct Part {
        std::string virt;
        int64_t row0;
      };
      std::vector<Part> parts;
      if (gu) {
        parts = {{pre + std::to_string(e) + ".gate_proj.weight", 0}, {pre + std::to_string(e) + ".up_proj.weight", R / 2}};
      } else {
        parts = {{pre + std::to_string(e) + ".down_proj.weight", 0}};
      }
      for (const Part& p : parts) {
        if (!ov->Provides(p.virt)) {
          std::printf("FAIL %s: overlay does not provide it\n", p.virt.c_str());
          ++failures;
          continue;
        }
        const r4dx_convert::TensorMeta& om = ov->Meta(p.virt);
        const int64_t rows = om.shape[0], cols = om.shape[1];
        if (cols != C || rows != (gu ? R / 2 : R)) {
          std::printf("FAIL %s: overlay [%lld, %lld] vs HF %s\n", p.virt.c_str(), (long long)rows, (long long)cols,
                      nlohmann::json(hm.shape).dump().c_str());
          ++failures;
          continue;
        }
        const std::vector<float> got = ov->RowsF32(p.virt, 0, rows);
        double num = 0.0, den = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
          const uint16_t* src = raw + (e * R + p.row0 + r) * C;
          for (int64_t c = 0; c < cols; ++c) {
            const double want = r4dx::core::Bf16ToFloat(src[c]);
            const double d = got[static_cast<size_t>(r * cols + c)] - want;
            num += d * d;
            den += want * want;
          }
        }
        const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        Stat& s = by_class[ClassOf(p.virt)];
        ++s.n;
        if (rel > s.worst) {
          s.worst = rel;
          s.worst_name = p.virt;
        }
        ++compared;
      }
    }
  }

  // Bounds: readers -- the GGUF quantization alone (the Mix-33G build is Q4_K..Q8_0 / BF16 / F32 there);
  // writers -- quantization plus the abliteration edit. A wrong permutation / slice is ~1.4.
  for (const auto& [cls, s] : by_class) {
    const double bound = IsWriter(cls) ? 0.35 : 0.12;
    const bool ok = s.worst <= bound;
    if (!ok) ++failures;
    std::printf("%-4s %-58s n=%-4d worst rel err %.5f (bound %.2f%s) %s\n", ok ? "OK" : "FAIL", cls.c_str(), s.n,
                s.worst, bound, IsWriter(cls) ? ", writer" : "", s.worst_name.c_str());
  }
  std::printf("%d tensors compared, %d skipped (shard not downloaded), %d failure(s)\n", compared, skipped_absent,
              failures);
  if (compared == 0) {
    std::printf("SKIP: no HF shard with a text tensor is on disk\n");
    return 77;
  }
  if (failures) return 1;
  std::printf("PASS\n");
  return 0;
}
