// r4dx_convert::w4a4_rotate -- the w4a4 output-rotation svh source (quant_w4a4.hpp's contract):
// reads the trellis oracle's per-linear svh (the same F16 tensors --trellis-from imports) and
// hands EmitLinearLayouts the svh pointer its QuantOptions carries ([N], container row order).
// The oracle's suh has no role in w4a4: the kernels take a plain (unrotated) activation, so
// there is no input-side transform to fold; only the output-side fold uses svh.
//
// r4dx-convert --w4a4-rotate-from <oracle dir or its weights_override.json> builds one of these;
// every w4a4 linear whose base the manifest covers folds with its oracle svh and emits that svh.
// A base the manifest does not cover folds with svh = 1 and emits svh = 1.0[N] (a warning,
// once per base) -- the fold's H_N and 1/128 are unconditional, so an uncovered linear is still a
// valid w4a4 linear, just without the oracle's output scaling.
#pragma once

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "r4dx/core/dtype.hpp"  // F16ToFloat
#include "r4dx_convert/safetensors_reader.hpp"

namespace r4dx_convert {

namespace fs = std::filesystem;

// One linear's rotation data: svh [N] in container row order.
struct W4a4Rotation {
  std::vector<float> svh;
};

class W4a4RotationSource {
 public:
  explicit W4a4RotationSource(const std::string& from) {
    if (from.empty()) return;
    enabled_ = true;
    fs::path p = fs::u8path(from);
    std::error_code ec;
    if (fs::is_directory(p, ec)) p /= "weights_override.json";
    if (!fs::is_regular_file(p, ec))
      throw std::runtime_error("--w4a4-rotate-from " + from + ": no weights_override.json there");
    manifest_dir_ = fs::absolute(p, ec).parent_path().u8string();
    const std::string text = [&] {
      std::ifstream f(p);
      if (!f) throw std::runtime_error("--w4a4-rotate-from " + from + ": cannot read the manifest");
      return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }();
    try {
      man_ = nlohmann::json::parse(text);
    } catch (const std::exception& e) {
      throw std::runtime_error("--w4a4-rotate-from: manifest is not JSON: " + std::string(e.what()));
    }
    if (!man_.contains("tensors") || !man_["tensors"].is_object())
      throw std::runtime_error("--w4a4-rotate-from: manifest has no \"tensors\" object");
  }

  bool Enabled() const { return enabled_; }

  // One container base from its HF names, in part order (gate_up: gate's then up's). Loads each
  // record's .svh [n] F16 tensor. Throws on a record without
  // k / n / file or a missing / wrongly-sized tensor; a base absent from the manifest is NOT an
  // error here (Find returns null and the caller warns once).
  void Resolve(const std::string& base, const std::vector<std::string>& hf_names) {
    if (rot_.count(base)) return;
    const nlohmann::json& tensors = man_.at("tensors");
    int64_t N = 0, K = 0;
    std::vector<std::pair<std::string, const nlohmann::json*>> recs;  // (HF name, record)
    for (const auto& h : hf_names) {
      if (!tensors.contains(h)) return;  // uncovered: the caller warns, no rotation for this base
      const nlohmann::json& r = tensors.at(h);
      if (!r.contains("k") || !r.contains("n") || !r.contains("file"))
        throw std::runtime_error("--w4a4-rotate-from: record " + h + " has no k / n / file");
      recs.emplace_back(h, &r);
      if (K == 0)
        K = r.at("k").get<int64_t>();
      else if (r.at("k").get<int64_t>() != K)
        throw std::runtime_error("--w4a4-rotate-from: " + base + " parts disagree on K");
      N += r.at("n").get<int64_t>();
    }
    W4a4Rotation rot;
    rot.svh.assign(static_cast<size_t>(N), 0.0f);
    int64_t row = 0;
    for (const auto& [hf, r] : recs) {
      const int64_t n = r->at("n").get<int64_t>();
      fs::path fp = fs::u8path(r->at("file").get<std::string>());
      if (fp.is_relative()) fp = fs::path(manifest_dir_) / fp;
      const SafetensorsReader& rd = Reader(fp.u8string());
      LoadSvh(rd, hf, n, rot.svh.data() + row);
      row += n;
    }
    rot_.emplace(base, std::move(rot));
  }

  const W4a4Rotation* Find(const std::string& base) const {
    const auto it = rot_.find(base);
    return it == rot_.end() ? nullptr : &it->second;
  }

 private:
  const SafetensorsReader& Reader(const std::string& path) {
    auto it = readers_.find(path);
    if (it == readers_.end())
      it = readers_.emplace(path, std::make_unique<SafetensorsReader>(Utf8ToWide(path))).first;
    return *it->second;
  }
  void Need(const SafetensorsReader& rd, const std::string& hf, const std::string& suffix,
            int64_t bytes) {
    const std::string name = hf + suffix;
    if (!rd.Has(name))
      throw std::runtime_error("--w4a4-rotate-from: oracle tensor '" + name + "' is missing");
    const uint64_t got = rd.Meta(name).end - rd.Meta(name).begin;
    if (got != static_cast<uint64_t>(bytes))
      throw std::runtime_error("--w4a4-rotate-from: '" + name + "' is " + std::to_string(got) +
                               " bytes, expected " + std::to_string(bytes));
  }
  void LoadSvh(const SafetensorsReader& rd, const std::string& hf, int64_t n, float* out) {
    Need(rd, hf, ".svh", n * 2);
    const uint8_t* p = rd.Data(hf + ".svh");
    for (int64_t i = 0; i < n; ++i) out[i] = r4dx::core::F16ToFloat((uint16_t)(p[2 * i] | (p[2 * i + 1] << 8)));
  }
  bool enabled_ = false;
  std::string manifest_dir_;
  nlohmann::json man_ = nlohmann::json::object();
  std::map<std::string, W4a4Rotation> rot_;
  std::map<std::string, std::unique_ptr<SafetensorsReader>> readers_;
};

}  // namespace r4dx_convert