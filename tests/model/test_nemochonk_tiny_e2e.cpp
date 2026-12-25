#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "nemochonk_model.h"
#include "nlohmann/json.hpp"

using r4dx::model::NemoChonkModel;
using r4dx::model::NemoChonkModelOptions;

namespace {

int g_checks = 0;

void Check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

int Argmax(const std::vector<float>& v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
  }
  return best;
}

float MaxAbsErr(const std::vector<float>& a, const std::vector<float>& b) {
  Check(a.size() == b.size(), "logit size mismatch");
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

}  // namespace

int main() {
#ifndef R4DX_CONVERT_EXE
  std::cout << "test_nemochonk_tiny_e2e: SKIP (r4dx-convert not built)\n";
  return 77;
#else
  const std::string tmp = "/tmp/test_nemochonk_tiny_e2e";
  Check(std::system(("python3 \"" R4DX_SOURCE_DIR "/tools/convert_ref/make_tiny_nemochonk.py\" --out-dir " + tmp)
                        .c_str()) == 0,
        "make_tiny_nemochonk.py");
  const std::string gguf = tmp + "/tiny_nemochonk.gguf";
  const std::string c_bf16 = tmp + "/tiny_bf16.r4dx";
  const std::string c_mix = tmp + "/tiny_w8_w4.r4dx";
  Check(std::system((std::string("\"") + R4DX_CONVERT_EXE + "\" --gguf " + gguf + " --out " + c_bf16 +
                     " --layout bf16 --threads 2")
                        .c_str()) == 0,
        "convert bf16");
  Check(std::system((std::string("\"") + R4DX_CONVERT_EXE + "\" --gguf " + gguf + " --out " + c_mix +
                     " --layout w8a16 --threads 2")
                        .c_str()) == 0,
        "convert w8a16+w4a16");

  nlohmann::json golden;
  {
    std::ifstream ifs(tmp + "/golden.json");
    Check(static_cast<bool>(ifs), "open golden.json");
    ifs >> golden;
  }
  const std::vector<int32_t> tokens = golden.at("tokens").get<std::vector<int32_t>>();
  const auto exp_logits = golden.at("logits").get<std::vector<std::vector<float>>>();
  Check(tokens.size() == 8 && exp_logits.size() == 8, "golden has 8 positions");

  // 1) bf16 single-stage prefill vs fp32 Python reference (exercises dense pos<=3 and sparse DSA pos>=4!)
  std::vector<float> single_last;
  {
    NemoChonkModelOptions o;
    o.container_path = c_bf16;
    o.max_ctx = 64;
    o.prefill_chunk = 16;
    NemoChonkModel m = NemoChonkModel::Load(o);
    const auto got = m.ForwardAllLogits(tokens);
    float worst_err = 0.0f;
    for (size_t t = 0; t < tokens.size(); ++t) {
      const float err = MaxAbsErr(got[t], exp_logits[t]);
      worst_err = std::max(worst_err, err);
      const int g_top = Argmax(got[t]);
      const int e_top = Argmax(exp_logits[t]);
      std::cout << "  pos " << t << ": max_abs_err=" << err << " g_top=" << g_top << " e_top=" << e_top << "\n";
      std::vector<float> sorted = exp_logits[t];
      std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
      const float margin = sorted[0] - sorted[1];
      if (margin > 0.05f) {
        Check(g_top == e_top, "bf16 greedy mismatch at pos " + std::to_string(t) + " (got " + std::to_string(g_top) +
                                  ", exp " + std::to_string(e_top) + ", margin=" + std::to_string(margin) +
                                  ", max_err=" + std::to_string(err) + ")");
      } else {
        Check(exp_logits[t][static_cast<size_t>(g_top)] >= sorted[0] - 2.0f * err,
              "bf16 near-tie greedy out of error band at pos " + std::to_string(t));
      }
    }
    std::cout << "  bf16 ForwardAllLogits worst_max_abs_err=" << worst_err << "\n";
    // Position 4 has a 0.0011 router tie at layer 3 (expert 2: 0.77585 vs expert 6: 0.77471),
    // which bf16 rounding can flip; other positions use fp8 e4m3fn KV cache (3 mantissa bits).
    for (size_t t = 0; t < tokens.size(); ++t) {
      const float err = MaxAbsErr(got[t], exp_logits[t]);
      const float tol = (t == 4) ? 1.0f : 0.15f;
      Check(err < tol, "bf16 max_abs_err at pos " + std::to_string(t) + " (got " + std::to_string(err) + ")");
    }

    // Verify prefill + decode matches ForwardAllLogits!
    m.Reset();
    const std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + 5);
    (void)m.Prefill(prefix);
    m.SaveCheckpoint();
    std::vector<float> l5 = m.DecodeStep(tokens[5]);
    std::vector<float> l6 = m.DecodeStep(tokens[6]);
    single_last = m.DecodeStep(tokens[7]);
    Check(MaxAbsErr(l5, got[5]) < 1e-5f, "decode pos 5 == prefill");
    Check(MaxAbsErr(l6, got[6]) < 1e-5f, "decode pos 6 == prefill");
    Check(MaxAbsErr(single_last, got[7]) < 1e-5f, "decode pos 7 == prefill");

    // Verify RestoreCheckpoint determinism
    m.RestoreCheckpoint();
    Check(m.PositionCount() == 5, "checkpoint restored pos=5");
    Check(MaxAbsErr(m.DecodeStep(tokens[5]), l5) == 0.0f, "checkpoint replay pos 5 bit-exact");
    Check(MaxAbsErr(m.DecodeStep(tokens[6]), l6) == 0.0f, "checkpoint replay pos 6 bit-exact");
    Check(MaxAbsErr(m.DecodeStep(tokens[7]), single_last) == 0.0f, "checkpoint replay pos 7 bit-exact");

    // Verify DecodeStepGreedy (HIP graph capture on pos 5 + replay on pos 6, 7)
    m.RestoreCheckpoint();
    Check(m.DecodeStepGreedy(tokens[5]) == Argmax(l5), "graph DecodeStepGreedy pos 5 == Argmax(l5)");
    Check(m.DecodeStepGreedy(tokens[6]) == Argmax(l6), "graph DecodeStepGreedy pos 6 == Argmax(l6)");
    Check(m.DecodeStepGreedy(tokens[7]) == Argmax(single_last), "graph DecodeStepGreedy pos 7 == Argmax(l7)");
  }

  // 2) Emulated 2-stage layer split MUST be bit-identical to single-stage!
  {
    NemoChonkModelOptions o;
    o.container_path = c_bf16;
    o.max_ctx = 64;
    o.prefill_chunk = 16;
    o.split_layer = 2;
    NemoChonkModel m = NemoChonkModel::Load(o);
    Check(m.NumStages() == 2, "2 stages loaded");
    const std::vector<float> split_last = m.Prefill(tokens);
    Check(MaxAbsErr(split_last, single_last) == 0.0f, "2-stage split bit-identical to 1-stage");

    // Verify 2-stage DecodeStepGreedy (HIP graph capture + replay across split)
    m.Reset();
    const std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + 5);
    (void)m.Prefill(prefix);
    m.SaveCheckpoint();
    const int32_t e5 = Argmax(m.DecodeStep(tokens[5]));
    const int32_t e6 = Argmax(m.DecodeStep(tokens[6]));
    const int32_t e7 = Argmax(m.DecodeStep(tokens[7]));
    m.RestoreCheckpoint();
    Check(m.DecodeStepGreedy(tokens[5]) == e5, "2-stage graph DecodeStepGreedy pos 5");
    Check(m.DecodeStepGreedy(tokens[6]) == e6, "2-stage graph DecodeStepGreedy pos 6");
    Check(m.DecodeStepGreedy(tokens[7]) == e7, "2-stage graph DecodeStepGreedy pos 7");
  }

  // 3) Hybrid w8a16 body + w4a16 g64 experts container
  {
    NemoChonkModelOptions o;
    o.container_path = c_mix;
    o.max_ctx = 64;
    o.prefill_chunk = 16;
    NemoChonkModel m = NemoChonkModel::Load(o);
    const auto got = m.ForwardAllLogits(tokens);
    float worst_err = 0.0f;
    for (size_t t = 0; t < tokens.size(); ++t) {
      const float err = MaxAbsErr(got[t], exp_logits[t]);
      worst_err = std::max(worst_err, err);
    }
    std::cout << "  w8a16+w4a16 ForwardAllLogits worst_max_abs_err=" << worst_err << "\n";
    Check(std::isfinite(worst_err) && worst_err < 1.5f,
          "w8a16+w4a16 max_abs_err < 1.5 (got " + std::to_string(worst_err) + ")");

    // Verify WMMA w4a16 M1 decode matches grouped prefill closely (no lane/indexing bugs).
    m.Reset();
    const std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + 5);
    (void)m.Prefill(prefix);
    (void)m.DecodeStep(tokens[5]);
    (void)m.DecodeStep(tokens[6]);
    const std::vector<float> decode_last = m.DecodeStep(tokens[7]);
    const float pd_err = MaxAbsErr(decode_last, got[7]);
    std::cout << "  w8a16+w4a16 prefill-vs-decode pos 7 max_abs_err=" << pd_err << "\n";
    Check(pd_err < 0.05f, "w8a16+w4a16 prefill vs decode pos 7 < 0.05 (got " + std::to_string(pd_err) + ")");
  }

  std::cout << "test_nemochonk_tiny_e2e: PASS (" << g_checks << " checks)\n";
  return 0;
#endif
}
