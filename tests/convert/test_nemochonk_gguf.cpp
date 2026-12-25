#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "nlohmann/json.hpp"
#include "r4dx_convert/safetensors_reader.hpp"

namespace {

int g_checks = 0;

void Check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

nlohmann::json ReadHeader(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  Check(static_cast<bool>(f), "open container " + path);
  uint64_t len = 0;
  f.read(reinterpret_cast<char*>(&len), 8);
  std::string s(static_cast<size_t>(len), '\0');
  f.read(s.data(), static_cast<std::streamsize>(len));
  return nlohmann::json::parse(s);
}

}  // namespace

int main() {
#ifndef R4DX_CONVERT_EXE
  std::cout << "test_nemochonk_gguf: SKIP (r4dx-convert not built)\n";
  return 77;
#else
  const std::string tmp = "/tmp/test_nemochonk_gguf";
  const std::string mk_cmd = "python3 \"" R4DX_SOURCE_DIR "/tools/convert_ref/make_tiny_nemochonk.py\" --out-dir " + tmp;
  Check(std::system(mk_cmd.c_str()) == 0, "make_tiny_nemochonk.py");

  const std::string gguf = tmp + "/tiny_nemochonk.gguf";
  const std::string out_bf16 = tmp + "/tiny_bf16.r4dx";
  const std::string out_mix = tmp + "/tiny_w8_w4.r4dx";

  const std::string cmd_bf16 = std::string("\"") + R4DX_CONVERT_EXE + "\" --gguf " + gguf + " --out " + out_bf16 +
                               " --layout bf16 --threads 2";
  Check(std::system(cmd_bf16.c_str()) == 0, "r4dx-convert bf16");

  const auto h_bf = ReadHeader(out_bf16);
  const auto& m_bf = h_bf.at("__metadata__");
  Check(m_bf.at("model_arch") == "nemochonk", "bf16 model_arch");
  Check(m_bf.at("expert_layout") == "bf16", "bf16 expert_layout");
  Check(h_bf.contains("text.embed_tokens"), "text.embed_tokens");
  Check(h_bf.contains("text.hc_head_read"), "text.hc_head_read");
  Check(h_bf.contains("text.layers.0.gdp.q.bf16.w"), "layer 0 gdp.q");
  Check(h_bf.contains("text.layers.0.mlp.up.bf16.w"), "layer 0 mlp.up");
  Check(!h_bf.contains("text.layers.1.ffn_norm"), "layer 1 has no ffn");
  Check(h_bf.contains("text.layers.2.attn.q.bf16.w"), "layer 2 attn.q");
  Check(h_bf.contains("text.layers.2.indexer.q_proj.bf16.w"), "layer 2 indexer.q_proj");
  Check(h_bf.contains("text.layers.2.moe.experts.up.bf16.w"), "layer 2 experts.up bf16");
  Check(h_bf.contains("text.layers.3.gdp.q.bf16.w"), "layer 3 gdp.q");
  Check(h_bf.contains("text.layers.3.moe.experts.down.bf16.w"), "layer 3 experts.down bf16");

  // Also test default hybrid w8a16 body + w4a16 g64 experts conversion!
  const std::string cmd_mix = std::string("\"") + R4DX_CONVERT_EXE + "\" --gguf " + gguf + " --out " + out_mix +
                              " --layout w8a16 --threads 2";
  Check(std::system(cmd_mix.c_str()) == 0, "r4dx-convert w8a16+w4a16");
  const auto h_mx = ReadHeader(out_mix);
  const auto& m_mx = h_mx.at("__metadata__");
  Check(m_mx.at("expert_layout") == "w4a16", "mix expert_layout");
  Check(h_mx.contains("lm_head.w8a16.wq"), "mix lm_head w8a16");
  Check(h_mx.contains("text.layers.2.attn.q.w8a16.wq"), "mix attn.q w8a16");
  Check(h_mx.contains("text.layers.2.moe.experts.up.w4a16.wq"), "mix experts.up w4a16.wq");
  Check(h_mx.contains("text.layers.2.moe.experts.up.w4a16.wsz"), "mix experts.up w4a16.wsz");
  Check(h_mx.contains("text.layers.2.moe.experts.down.w4a16.wq"), "mix experts.down w4a16.wq");
  // gdp.alpha has N=4 (<16), so ResolveLinearLayout gracefully falls back to bf16
  Check(h_mx.contains("text.layers.0.gdp.alpha.bf16.w"), "mix gdp.alpha fallback bf16");

  std::cout << "test_nemochonk_gguf: PASS (" << g_checks << " checks)\n";
  return 0;
#endif
}
