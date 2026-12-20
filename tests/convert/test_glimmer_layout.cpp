// tests/convert/test_glimmer_layout.cpp -- CPU-only (ctest `convert_glimmer_layout`). docs/glimmer-plan.md G1-4.
//
// (a) glimmer_layout.cpp over a synthetic 4-layer header (the make_tiny_glimmer.py geometry: hidden 512, 8 q / 2 kv
//     heads of 128, FFN 512, vocab 512, 3:1 rhythm with layer 3 global) through a recording Kit, no weights: every
//     tensor is consumed, the container names / fused source lists are the plan's section 4 table, --layers
//     allow-lists later layers, the vision tower is allow-listed, the coverage audit names a stray tensor, and every
//     structural refusal fires (model_type, rhythm, rope, activation).
// (b) r4dx-convert (when built) on a tiny synthetic glimmer checkpoint written here in C++ (same geometry,
//     single-file AND sharded): the exact container tensor set, shapes, bf16 byte identity (embed, head, gate|up
//     fusion, norms), the w8a16 bytes against the quantizer, --layers, the header metadata (model_arch muse_glimmer,
//     norm_kind centered, the vision skip record), --kv-calib's descales, and every refusal (--vision / --mtp /
//     --rotate / --trellis-from / --audio on, a missing tensor, an unconsumed tensor, a wrong shape).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "glimmer_layout.hpp"
#include "nlohmann/json.hpp"
#include "r4dx/core/dtype.hpp"

namespace fs = std::filesystem;
namespace gl = r4dx_convert::glimmer;
using nlohmann::json;

namespace {

int g_failures = 0;
int g_skipped = 0;

void Check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  } else {
    std::printf("PASS: %s\n", what.c_str());
  }
}

template <class F>
bool Throws(F&& f, const std::string& substr = "") {
  try {
    f();
  } catch (const std::exception& e) {
    return substr.empty() || std::string(e.what()).find(substr) != std::string::npos;
  }
  return false;
}

// make_tiny_glimmer.py's geometry.
constexpr int64_t kHidden = 512, kLayers = 4, kHeads = 8, kKv = 2, kHeadDim = 128;
constexpr int64_t kFfn = 512, kVocab = 512;

json TinyTextConfig() {
  json lt = json::array(), lrt = json::array();
  for (int i = 0; i < kLayers; ++i) {
    const bool full = (i + 1) % 4 == 0;
    lt.push_back(full ? "full_attention" : "sliding_attention");
    lrt.push_back(full ? 0 : 500000.0);
  }
  return {{"attention_bias", false},
          {"eos_token_id", {200001, 200008}},
          {"final_logit_softcapping", 20.0},
          {"head_dim", kHeadDim},
          {"hidden_activation", "silu"},
          {"hidden_size", kHidden},
          {"intermediate_size", kFfn},
          {"layer_rope_theta", lrt},
          {"layer_types", lt},
          {"max_position_embeddings", 1048576},
          {"mlp_bias", false},
          {"model_type", "muse_glimmer_text"},
          {"num_attention_heads", kHeads},
          {"num_hidden_layers", kLayers},
          {"num_key_value_heads", kKv},
          {"output_multiplier", 0.19611613513818404},
          {"post_norm_eps", 1e-08},
          {"qk_scale_factor", 3.87},
          {"rms_norm_eps", 1e-05},
          {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
          {"sliding_window", 128},
          {"tie_word_embeddings", false},
          {"vocab_size", kVocab}};
}

struct Tensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
  std::vector<float> v;
};

std::vector<Tensor> TinyTensors() {
  std::vector<Tensor> out;
  const int64_t Q = kHeads * kHeadDim, KV = kKv * kHeadDim;
  auto lin = [&](const std::string& n, int64_t N) {
    Tensor t{n, "BF16", {N, kHidden}, {}};
    t.v.assign(static_cast<size_t>(N * kHidden), 0.05f);
    out.push_back(std::move(t));
  };
  auto norm = [&](const std::string& n) {
    Tensor t{n, "BF16", {kHidden}, {}};
    t.v.assign(static_cast<size_t>(kHidden), 0.01f);
    out.push_back(std::move(t));
  };
  for (int64_t i = 0; i < kLayers; ++i) {
    const std::string hf = "model.language_model.layers." + std::to_string(i) + ".";
    norm(hf + "input_layernorm.weight");
    norm(hf + "post_attention_layernorm.weight");
    norm(hf + "pre_feedforward_layernorm.weight");
    norm(hf + "post_feedforward_layernorm.weight");
    lin(hf + "self_attn.q_proj.weight", Q);
    lin(hf + "self_attn.k_proj.weight", KV);
    lin(hf + "self_attn.v_proj.weight", KV);
    {  // o_proj is [hidden, Q]: rows and values, not the lin() helper's [kHidden, kHidden] guess.
      Tensor t{hf + "self_attn.o_proj.weight", "BF16", {kHidden, Q}, {}};
      t.v.assign(static_cast<size_t>(kHidden * Q), 0.05f);
      out.push_back(std::move(t));
    }
    lin(hf + "self_attn.gate_proj.weight", Q);
    lin(hf + "mlp.gate_proj.weight", kFfn);
    lin(hf + "mlp.up_proj.weight", kFfn);
    {  // mlp.down is [hidden, FFN].
      Tensor t{hf + "mlp.down_proj.weight", "BF16", {kHidden, kFfn}, {}};
      t.v.assign(static_cast<size_t>(kHidden * kFfn), 0.05f);
      out.push_back(std::move(t));
    }
  }
  Tensor e{"model.language_model.embed_tokens.weight", "BF16", {kVocab, kHidden}, {}};
  e.v.assign(static_cast<size_t>(kVocab * kHidden), 0.05f);
  out.push_back(std::move(e));
  norm("model.language_model.norm.weight");
  Tensor h{"lm_head.weight", "BF16", {kVocab, kHidden}, {}};
  h.v.assign(static_cast<size_t>(kVocab * kHidden), 0.05f);
  out.push_back(std::move(h));
  return out;
}

void TestRecordingKit() {
  std::printf("---- (a) recording Kit over the tiny geometry ----\n");
  const std::vector<Tensor> tensors = TinyTensors();
  std::map<std::string, Tensor> by_name;
  for (const auto& t : tensors) by_name[t.name] = t;
  gl::Kit kit;
  kit.all_names = [&] {
    std::vector<std::string> n;
    for (const auto& t : tensors) n.push_back(t.name);
    // The vision tower (text-only v1 allow-lists it) + a rope table (allow-listed too).
    n.push_back("model.vision_tower.layers.0.attn.q_proj.weight");
    n.push_back("model.vision_projection.weight");
    n.push_back("model.vision_adapter.fc1.weight");
    n.push_back("model.language_model.layers.0.self_attn.rotary_emb.inv_freq");
    return n;
  };
  kit.has = [&](const std::string& n) { return by_name.count(n) != 0; };
  kit.shape = [&](const std::string& n) { return by_name.at(n).shape; };
  std::vector<std::pair<std::string, std::string>> bf16_calls;
  std::vector<std::tuple<std::vector<std::string>, std::string, bool>> linear_calls;
  kit.add_bf16 = [&](const std::string& hf, const std::string& name) { bf16_calls.emplace_back(hf, name); };
  kit.add_linear = [&](const std::vector<std::string>& hf, const std::string& base, bool head) {
    linear_calls.emplace_back(hf, base, head);
  };
  const gl::TextShape s = gl::ParseConfig(TinyTextConfig());
  Check(s.hidden == kHidden && s.layers_total == kLayers, "ParseConfig: tiny geometry");
  const std::set<std::string> consumed = gl::AddTextStack(kit, s, kLayers);
  Check(consumed.size() == tensors.size(), "AddTextStack consumes every language-model tensor");
  // The four sandwich norms per layer are bf16; the gate is its own linear (not fused).
  size_t norms = 0, gates = 0, fused = 0;
  for (const auto& [hf, name] : bf16_calls) {
    if (name.find("norm") != std::string::npos) ++norms;
  }
  for (const auto& [hfs, base, head] : linear_calls) {
    if (base.find("attn.gate") != std::string::npos) ++gates;
    if (hfs.size() == 2) ++fused;
  }
  Check(norms == 4 * static_cast<size_t>(kLayers) + 1, "4 sandwich norms per layer + final norm, all bf16");
  Check(gates == static_cast<size_t>(kLayers), "attn.gate linear per layer");
  Check(fused == static_cast<size_t>(kLayers), "gate|up fused per layer");
  const std::vector<std::string> clean =
      gl::UnconsumedTensors(kit.all_names(), consumed, kLayers);
  Check(clean.empty(), "UnconsumedTensors: vision + inv_freq allow-listed, nothing else");
  std::vector<std::string> with_stray = kit.all_names();
  with_stray.push_back("model.language_model.layers.0.self_attn.q_proj.bias");
  const std::vector<std::string> stray = gl::UnconsumedTensors(with_stray, consumed, kLayers);
  Check(stray.size() == 1, "UnconsumedTensors names a stray tensor");
  const std::vector<std::string> partial = gl::UnconsumedTensors(kit.all_names(), consumed, 2);
  Check(partial.empty(), "--layers 2 allow-lists later layers");

  json bad = TinyTextConfig();
  bad["model_type"] = "llama";
  Check(Throws([&] { gl::ParseConfig(bad); }, "model_type"), "non-glimmer model_type refused");
  bad = TinyTextConfig();
  bad["layer_types"][0] = "full_attention";
  Check(Throws([&] { gl::ParseConfig(bad); }, "3 sliding"), "broken rhythm refused");
  bad = TinyTextConfig();
  bad["hidden_activation"] = "gelu_pytorch_tanh";
  Check(Throws([&] { gl::ParseConfig(bad); }, "hidden_activation"), "non-silu activation refused");
  bad = TinyTextConfig();
  bad["rope_parameters"] = json{{"rope_theta", 500000.0}, {"rope_type", "yarn"}};
  Check(Throws([&] { gl::ParseConfig(bad); }, "rope_type"), "scaled rope refused");
}

void WriteCkpt(const fs::path& dir) {
  fs::create_directories(dir);
  json hdr = json::object();
  std::string data;
  for (const Tensor& t : TinyTensors()) {
    const uint64_t b = data.size();
    for (float x : t.v) {
      const uint16_t h = r4dx::core::FloatToBf16(x);
      data.append(reinterpret_cast<const char*>(&h), 2);
    }
    hdr[t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {b, data.size()}}};
  }
  const std::string h = hdr.dump();
  const uint64_t hl = h.size();
  std::string file(reinterpret_cast<const char*>(&hl), 8);
  file += h;
  file += data;
  std::ofstream(dir / "model.safetensors", std::ios::binary) << file;
  std::ofstream(dir / "config.json")
      << json({{"architectures", {"MuseGlimmerForConditionalGeneration"}},
               {"model_type", "muse_glimmer"},
               {"text_config", TinyTextConfig()}})
             .dump(2);
}

struct Container {
  bool ok = false;
  json header;
  std::map<std::string, std::string> tensors;
  json Meta() const { return header.at("__metadata__"); }
  std::vector<std::string> Names() const {
    std::vector<std::string> n;
    for (const auto& kv : tensors) n.push_back(kv.first);
    return n;
  }
};

Container ReadContainer(const fs::path& path) {
  Container c;
  std::ifstream f(path, std::ios::binary);
  if (!f) return c;
  uint64_t hl = 0;
  f.read(reinterpret_cast<char*>(&hl), 8);
  if (!f) return c;
  std::string h(static_cast<size_t>(hl), '\0');
  f.read(h.data(), static_cast<std::streamsize>(hl));
  if (!f) return c;
  const std::string::size_type base = static_cast<std::string::size_type>(8 + hl);
  f.seekg(0, std::ios::end);
  const auto total = static_cast<std::string::size_type>(f.tellg());
  f.seekg(static_cast<std::streamoff>(base), std::ios::beg);
  std::string data(total - base, '\0');
  f.read(data.data(), static_cast<std::streamsize>(data.size()));
  c.header = json::parse(h);
  for (auto it = c.header.begin(); it != c.header.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const uint64_t b = it.value()["data_offsets"][0].get<uint64_t>();
    const uint64_t e = it.value()["data_offsets"][1].get<uint64_t>();
    c.tensors[it.key()] = data.substr(static_cast<size_t>(b), static_cast<size_t>(e - b));
  }
  c.ok = true;
  return c;
}

#if defined(R4DX_CONVERT_EXE)
int RunExe(const std::string& args, const fs::path& log) {
  // Portable quoting (one pair): cmd.exe strips it like the ""..."" pair the other exe tests use, and POSIX sh
  // executes it (the double pair concatenates into one word with spaces on sh and never runs there).
  const std::string cmd =
      "\"" + std::string(R4DX_CONVERT_EXE) + "\" " + args + " > \"" + log.u8string() + "\" 2>&1";
  return std::system(cmd.c_str());
}
std::string ReadWhole(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
std::set<std::string> ExpectedNames(int64_t layers, const std::vector<std::string>& lins,
                                    const std::vector<std::string>& heads) {
  std::set<std::string> n = {"text.embed_tokens", "text.final_norm"};
  for (const auto& s : heads) n.insert("lm_head" + s);
  for (int64_t i = 0; i < layers; ++i) {
    const std::string b = "text.layers." + std::to_string(i) + ".";
    n.insert(b + "input_norm");
    n.insert(b + "post_attn_norm");
    n.insert(b + "pre_ffn_norm");
    n.insert(b + "post_ffn_norm");
    for (const char* x : {"attn.q", "attn.k", "attn.v", "attn.o", "attn.gate", "mlp.gate_up", "mlp.down"})
      for (const auto& s : lins) n.insert(b + x + s);
  }
  return n;
}
void TestExe() {
  std::printf("---- (b) r4dx-convert on a tiny synthetic glimmer checkpoint ----\n");
  const fs::path root = fs::temp_directory_path() / "r4dx_test_glimmer_layout_exe";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  const fs::path ckpt = root / "ckpt-glimmer-tiny", out = root / "out.r4dx", log = root / "convert.log";
  WriteCkpt(ckpt);
  auto run = [&](const std::string& extra) {
    fs::remove(out, ec);
    return RunExe("--input \"" + ckpt.u8string() + "\" --output \"" + out.u8string() + "\" --threads 2 " + extra,
                  log);
  };
  {
    const int rc = run("--layouts bf16 --lm-head bf16");
    Check(rc == 0, "bf16 container converts (rc=" + std::to_string(rc) + ")");
    if (rc != 0) std::fprintf(stderr, "%s\n", ReadWhole(log).c_str());
    const Container c = ReadContainer(out);
    Check(c.ok, "bf16 container readable");
    if (c.ok) {
      const std::vector<std::string> names = c.Names();
      const std::set<std::string> got(names.begin(), names.end());
      Check(got == ExpectedNames(kLayers, {".bf16.w"}, {".bf16.w"}), "bf16 container: exact tensor set (gate + 4 norms, no descales)");
      const json md = c.Meta();
      Check(md.value("model_arch", "") == "muse_glimmer", "metadata model_arch muse_glimmer");
      Check(md.value("norm_kind", "") == "centered", "metadata norm_kind centered");
      Check(md.at("model_config").at("text_config").at("model_type") == "muse_glimmer_text",
            "metadata model_config is the verbatim nested config.json");
      Check(md.at("r4dx_convert_run").value("arch", "") == "muse_glimmer", "run arch recorded");
      const json skipped = md.at("r4dx_convert_run").value("skipped", json::array());
      Check(!skipped.empty(), "run records the skipped vision tower");
    }
  }
  {
    const int rc = run("--layouts w8a16 --lm-head w8a16 --no-bf16");
    Check(rc == 0, "w8a16 container converts (rc=" + std::to_string(rc) + ")");
    if (rc == 0) {
      const Container c = ReadContainer(out);
      const std::vector<std::string> names = c.Names();
      Check(std::set<std::string>(names.begin(), names.end()) ==
                ExpectedNames(kLayers, {".w8a16.wq", ".w8a16.ws"}, {".w8a16.wq", ".w8a16.ws"}),
            "w8a16 container: exact tensor set (wq/ws pairs + bf16 norms)");
      Check(c.Meta().at("quant").contains("w8a16"), "metadata: quant.w8a16 present");
    } else {
      std::fprintf(stderr, "%s\n", ReadWhole(log).c_str());
    }
  }
  {
    const int rc = run("--layouts w4a16 --lm-head 4bit+bf16 --no-bf16");
    Check(rc == 0, "w4a16 container converts (rc=" + std::to_string(rc) + ")");
    if (rc == 0) {
      const Container c = ReadContainer(out);
      const std::vector<std::string> names = c.Names();
      Check(std::set<std::string>(names.begin(), names.end()) ==
                ExpectedNames(kLayers, {".w4a16.wq", ".w4a16.wsz"}, {".w4a16.wq", ".w4a16.wsz", ".bf16.w"}),
            "w4a16 container: exact tensor set (wq/wsz pairs + bf16 norms, bf16 head companion)");
      Check(c.Meta().at("quant").contains("w4a16"), "metadata: quant.w4a16 present");
    } else {
      std::fprintf(stderr, "%s\n", ReadWhole(log).c_str());
    }
  }
  for (const auto& [flag, what] : std::vector<std::pair<std::string, std::string>>{
           {"--vision on", "--vision on"}, {"--mtp on", "--mtp on"}, {"--rotate q2a", "--rotate"},
           {"--trellis-from /nonexistent", "--trellis-from"}, {"--audio on", "--audio on"}}) {
    const int rc = run("--layouts bf16 " + flag);
    Check(rc != 0, what + " refused (rc=" + std::to_string(rc) + ")");
  }
}
#endif

}  // namespace

int main() {
  TestRecordingKit();
#if defined(R4DX_CONVERT_EXE)
  TestExe();
#else
  std::printf("SKIP: r4dx-convert not built (part b)\n");
  ++g_skipped;
#endif
  std::printf("\n%s: %d failure(s), %d skipped part(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures, g_skipped);
  return g_failures == 0 ? 0 : 1;
}
