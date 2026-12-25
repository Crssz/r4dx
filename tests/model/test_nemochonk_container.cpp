#include <cstdlib>
#include <iostream>
#include <string>

#include "nemochonk_container.h"
#include "nemochonk_container_info.h"

using r4dx::model::ChooseNemoChonkSplit;
using r4dx::model::InspectNemoChonkContainer;
using r4dx::model::NemoChonkContainer;
using r4dx::model::NemoChonkLoadOptions;

namespace {

int g_checks = 0;

void Check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
#ifndef R4DX_CONVERT_EXE
  std::cout << "test_nemochonk_container: SKIP (r4dx-convert not built)\n";
  return 77;
#else
  const std::string tmp = "/tmp/test_nemochonk_container";
  const std::string mk_cmd =
      "python3 \"" R4DX_SOURCE_DIR "/tools/convert_ref/make_tiny_nemochonk.py\" --out-dir " + tmp;
  Check(std::system(mk_cmd.c_str()) == 0, "make_tiny_nemochonk.py");
  const std::string gguf = tmp + "/tiny_nemochonk.gguf";
  const std::string out_bf16 = tmp + "/tiny_bf16.r4dx";
  const std::string out_mix = tmp + "/tiny_w8_w4.r4dx";
  Check(std::system((std::string("\"") + R4DX_CONVERT_EXE + "\" --gguf " + gguf + " --out " + out_bf16 +
                     " --layout bf16 --threads 2")
                        .c_str()) == 0,
        "convert bf16");
  Check(std::system((std::string("\"") + R4DX_CONVERT_EXE + "\" --gguf " + gguf + " --out " + out_mix +
                     " --layout w8a16 --threads 2")
                        .c_str()) == 0,
        "convert w8a16+w4a16");

  const auto info_bf = InspectNemoChonkContainer(out_bf16);
  Check(info_bf.config.num_hidden_layers == 4, "bf16 layers");
  Check(info_bf.expert_layout == "bf16", "bf16 expert_layout");
  const int64_t split = ChooseNemoChonkSplit(info_bf);
  Check(split >= 1 && split <= 3, "valid split index");

  // Full load (bf16)
  {
    const auto c = NemoChonkContainer::Load(out_bf16);
    Check(c.HasEmbed() && c.HasHead() && c.NumLoadedLayers() == 4, "full bf16 load");
    Check(c.Layer(0).is_recr && c.Layer(0).has_dense_ffn, "layer 0");
    Check(c.Layer(1).is_recr && !c.Layer(1).has_dense_ffn && !c.Layer(1).has_moe, "layer 1");
    Check(!c.Layer(2).is_recr && c.Layer(2).has_moe && !c.Layer(2).moe_experts.is_w4a16, "layer 2 bf16");
    Check(c.Layer(3).is_recr && c.Layer(3).has_moe, "layer 3 bf16");
  }

  // Split load (hybrid w8a16 + w4a16)
  {
    const auto info_mx = InspectNemoChonkContainer(out_mix);
    Check(info_mx.has_w8a16 && info_mx.expert_layout == "w4a16", "mix info");
    const int64_t k = ChooseNemoChonkSplit(info_mx);
    NemoChonkLoadOptions o0{0, k, true, false};
    NemoChonkLoadOptions o1{k, 4, false, true};
    const auto s0 = NemoChonkContainer::Load(out_mix, o0);
    const auto s1 = NemoChonkContainer::Load(out_mix, o1);
    Check(s0.HasEmbed() && !s0.HasHead() && s0.NumLoadedLayers() == k, "stage 0");
    Check(!s1.HasEmbed() && s1.HasHead() && s1.NumLoadedLayers() == 4 - k, "stage 1");
    const auto& l2 = (2 < k) ? s0.Layer(2) : s1.Layer(2);
    Check(l2.moe_experts.is_w4a16 && l2.moe_experts.w4a16_group == 64, "layer 2 w4a16 experts");
  }

  std::cout << "test_nemochonk_container: PASS (" << g_checks << " checks)\n";
  return 0;
#endif
}
