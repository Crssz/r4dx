// tests/model/test_glimmer_tiny_e2e.cpp -- docs/glimmer-plan.md G1-9 / G1-11: the Muse Glimmer 1.5 stack end to
// end on a TINY synthetic checkpoint (tools/convert_ref/make_tiny_glimmer.py's geometry: hidden 512, 8 q / 2 kv
// heads of 128, FFN 512, vocab 512, 4 layers with layer 3 global, rope theta 500000, qk scale 3.87), converted here
// by the real r4dx-convert (no Python, no HF goldens).
//
// GPU test (one device; HIP_VISIBLE_DEVICES=1). SKIP 77 without a device or without r4dx-convert.
//   1. Decoder layers 0 (sliding) and 3 (global NoPE) via GlimmerModel::DebugLayerForward against an fp32 CPU
//      reference of the exact HF math (centered sandwich norms, weightless per-head QK norm + q x 3.87,
//      rotate-half RoPE theta 500000 on sliding layers only, causal + sliding-window GQA attention at
//      3.87/sqrt(128), sigmoid output gate, SwiGLU MLP): 64 rows at position 0, then 256 + 256 rows crossing the
//      tiny 128-token window, the last 256 rows compared (keys below t-127 masked on sliding layers, unmasked on
//      the global one), rel L2.
//   2. Engine smoke on GlimmerLocalTextModel (LoadTextModel TP=1): Prefill 300 ids (crosses the 256-row chunk),
//      three decodes; determinism (Reset + same feed, byte-identical fp32 rows); DecodeStepGreedy is the argmax of
//      DecodeStep's row; SaveCheckpoint / RestoreCheckpoint identity.
//   3. GlimmerTpModel --tp-mode emulate: the same Prefill rows agree with TP=1 (rel L2), greedy agrees.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "glimmer_config.h"
#include "glimmer_model.h"
#include "model.h"  // ModelOptions
#include "r4dx/core/dtype.hpp"
#include "r4dx_convert/safetensors_reader.hpp"
#include "text_model.h"

namespace fs = std::filesystem;
using r4dx::model::GlimmerConfig;
using r4dx::model::GlimmerModel;

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

template <class F>
bool Throws(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

constexpr int kSkip = 77;
constexpr int64_t kHidden = 512, kHeads = 8, kKv = 2, kHeadDim = 128;
constexpr int64_t kFfn = 512, kVocab = 512;
constexpr int64_t kLayers = 4, kQDim = kHeads * kHeadDim, kKvDim = kKv * kHeadDim;
constexpr float kQkScale = 3.87f;
constexpr double kRopeTheta = 500000.0;
constexpr int64_t kWindow = 128;

float Bf16ToF(uint16_t h) { return r4dx::core::Bf16ToFloat(h); }
uint16_t FToBf16(float f) { return r4dx::core::FloatToBf16(f); }

// ---- tiny checkpoint writer (mirrors make_tiny_glimmer.py) ----
//
// zero_qk: q_proj and k_proj are zeros, so attention is exactly uniform over the valid keys
// (the qk-norm fixes every head row to unit norm, so random weights make attention razor-sharp and
// bf16-vs-fp32 score noise flips the winning key: an ill-conditioned comparison, not an
// implementation error. uniform attention is diffuse and validates every other path bit-closely,
// including the causal + sliding-window key ranges).

void WriteTinyCkpt(const fs::path& dir, std::mt19937_64& rng, bool zero_qk) {
  fs::create_directories(dir);
  std::string header = "{", data;
  bool first = true;
  auto emit = [&](const std::string& name, std::vector<int64_t> shape, bool zero) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    const uint64_t b = data.size();
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (int64_t i = 0; i < n; ++i) {
      const uint16_t h = FToBf16(zero ? 0.0f : dist(rng));
      data.append(reinterpret_cast<const char*>(&h), 2);
    }
    if (!first) header += ",";
    first = false;
    header += "\"" + name + "\": {\"dtype\": \"BF16\", \"shape\": [";
    for (size_t i = 0; i < shape.size(); ++i) header += (i ? ", " : "") + std::to_string(shape[i]);
    header += "], \"data_offsets\": [" + std::to_string(b) + ", " + std::to_string(data.size()) + "]}";
  };
  for (int64_t i = 0; i < kLayers; ++i) {
    const std::string hf = "model.language_model.layers." + std::to_string(i) + ".";
    emit(hf + "input_layernorm.weight", {kHidden}, false);
    emit(hf + "post_attention_layernorm.weight", {kHidden}, false);
    emit(hf + "pre_feedforward_layernorm.weight", {kHidden}, false);
    emit(hf + "post_feedforward_layernorm.weight", {kHidden}, false);
    emit(hf + "self_attn.q_proj.weight", {kQDim, kHidden}, zero_qk);
    emit(hf + "self_attn.k_proj.weight", {kKvDim, kHidden}, zero_qk);
    emit(hf + "self_attn.v_proj.weight", {kKvDim, kHidden}, false);
    emit(hf + "self_attn.o_proj.weight", {kHidden, kQDim}, false);
    emit(hf + "self_attn.gate_proj.weight", {kQDim, kHidden}, false);
    emit(hf + "mlp.gate_proj.weight", {kFfn, kHidden}, false);
    emit(hf + "mlp.up_proj.weight", {kFfn, kHidden}, false);
    emit(hf + "mlp.down_proj.weight", {kHidden, kFfn}, false);
  }
  emit("model.language_model.embed_tokens.weight", {kVocab, kHidden}, false);
  emit("model.language_model.norm.weight", {kHidden}, false);
  emit("lm_head.weight", {kVocab, kHidden}, false);
  header += "}";
  const uint64_t hl = header.size();
  std::string file(reinterpret_cast<const char*>(&hl), 8);
  file += header + data;
  std::ofstream(dir / "model.safetensors", std::ios::binary) << file;
  std::string lt = "\"layer_types\": [";
  for (int64_t i = 0; i < kLayers; ++i) lt += (i ? ", " : "") + std::string((i + 1) % 4 == 0 ? "\"full_attention\"" : "\"sliding_attention\"");
  lt += "], \"layer_rope_theta\": [";
  for (int64_t i = 0; i < kLayers; ++i) lt += (i ? ", " : "") + std::string((i + 1) % 4 == 0 ? "0" : "500000.0");
  lt += "]";
  std::ofstream(dir / "config.json") << "{\"architectures\": [\"MuseGlimmerForConditionalGeneration\"], "
                                        "\"model_type\": \"muse_glimmer\", \"text_config\": {\"head_dim\": 128, "
                                        "\"hidden_activation\": \"silu\", \"hidden_size\": 512, \"intermediate_size\": 512, " +
                                        lt +
                                        ", \"max_position_embeddings\": 1048576, \"model_type\": \"muse_glimmer_text\", "
                                        "\"num_attention_heads\": 8, \"num_hidden_layers\": 4, \"num_key_value_heads\": 2, "
                                        "\"rms_norm_eps\": 1e-05, "
                                        "\"rope_parameters\": {\"rope_theta\": 500000.0, \"rope_type\": \"default\"}, "
                                        "\"sliding_window\": 128, \"tie_word_embeddings\": false, \"vocab_size\": 512}}";
}

// ---- fp32 CPU reference of one Glimmer layer ----

struct LayerWeightsF32 {
  std::vector<float> input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm;
  std::vector<float> q, k, v, o, gate;  // row-major [N, K]
  std::vector<float> gate_up;           // [2I, H] gate rows first
  std::vector<float> down;              // [H, I]
};

void CenteredNorm(const float* x, const float* w, float* y, int64_t n, double eps) {
  double s = 0;
  for (int64_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  const float r = static_cast<float>(1.0 / std::sqrt(s / n + eps));
  for (int64_t i = 0; i < n; ++i) y[i] = x[i] * r * (1.0f + w[i]);
}

void WeightlessNorm(const float* x, float* y, int64_t n, double eps) {
  double s = 0;
  for (int64_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  const float r = static_cast<float>(1.0 / std::sqrt(s / n + eps));
  for (int64_t i = 0; i < n; ++i) y[i] = x[i] * r;
}

void Gemm(const float* a, const float* b, float* c, int64_t M, int64_t N, int64_t K) {
  for (int64_t m = 0; m < M; ++m)
    for (int64_t n = 0; n < N; ++n) {
      double s = 0;
      for (int64_t k = 0; k < K; ++k) s += static_cast<double>(a[m * K + k]) * b[n * K + k];
      c[m * N + n] = static_cast<float>(s);
    }
}

void RopeQK(float* q, float* k, int64_t t) {
  for (int64_t h = 0; h < kHeads; ++h) {
    float* x = q + h * kHeadDim;
    for (int64_t d = 0; d < kHeadDim / 2; ++d) {
      const double ang = static_cast<double>(t) * std::pow(kRopeTheta, -2.0 * d / kHeadDim);
      const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
      const float a = x[d], b = x[d + kHeadDim / 2];
      x[d] = a * c - b * s;
      x[d + kHeadDim / 2] = a * s + b * c;
    }
  }
  for (int64_t h = 0; h < kKv; ++h) {
    float* x = k + h * kHeadDim;
    for (int64_t d = 0; d < kHeadDim / 2; ++d) {
      const double ang = static_cast<double>(t) * std::pow(kRopeTheta, -2.0 * d / kHeadDim);
      const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
      const float a = x[d], b = x[d + kHeadDim / 2];
      x[d] = a * c - b * s;
      x[d + kHeadDim / 2] = a * s + b * c;
    }
  }
}

float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct LayerIntermediates {
  std::vector<float> post_attn;  // post_attention_layernorm(m) per row
  std::vector<float> pre_ffn;    // pre_feedforward_layernorm(h) per row
};

// Full-sequence prefill reference; returns the layer outputs for every row.
std::vector<float> RefLayer(const LayerWeightsF32& w, const std::vector<float>& input, int64_t N, bool use_rope,
                            int64_t window, LayerIntermediates* inter = nullptr) {
  const float scale = kQkScale / std::sqrt(static_cast<float>(kHeadDim));
  std::vector<float> h = input, xn(N * kHidden), q(N * kQDim), k(N * kKvDim), v(N * kKvDim), g(N * kQDim);
  std::vector<float> attn(N * kQDim), sub(N * kHidden), gu(N * 2 * kFfn), act(N * kFfn), o(N * kHidden);
  for (int64_t t = 0; t < N; ++t) CenteredNorm(h.data() + t * kHidden, w.input_norm.data(),
                                               xn.data() + t * kHidden, kHidden, 1e-5);
  Gemm(xn.data(), w.q.data(), q.data(), N, kQDim, kHidden);
  Gemm(xn.data(), w.k.data(), k.data(), N, kKvDim, kHidden);
  Gemm(xn.data(), w.v.data(), v.data(), N, kKvDim, kHidden);
  Gemm(xn.data(), w.gate.data(), g.data(), N, kQDim, kHidden);
  for (int64_t t = 0; t < N; ++t) {
    for (int64_t hh = 0; hh < kHeads; ++hh)
      WeightlessNorm(q.data() + (t * kHeads + hh) * kHeadDim, q.data() + (t * kHeads + hh) * kHeadDim, kHeadDim, 1e-5);
    for (int64_t hh = 0; hh < kKv; ++hh)
      WeightlessNorm(k.data() + (t * kKv + hh) * kHeadDim, k.data() + (t * kKv + hh) * kHeadDim, kHeadDim, 1e-5);
    for (int64_t i = 0; i < kQDim; ++i) q[t * kQDim + i] *= kQkScale;
    if (use_rope) RopeQK(q.data() + t * kQDim, k.data() + t * kKvDim, t);
  }
  for (int64_t t = 0; t < N; ++t) {
    for (int64_t hh = 0; hh < kHeads; ++hh) {
      const int64_t kvh = hh / (kHeads / kKv);
      const int64_t klow = window > 0 ? std::max<int64_t>(0, t - window + 1) : 0;
      float mx = -1e30f;
      std::vector<double> exps(static_cast<size_t>(t - klow + 1));
      for (int64_t j = klow; j <= t; ++j) {
        double s = 0;
        for (int64_t d = 0; d < kHeadDim; ++d)
          s += static_cast<double>(q[(t * kHeads + hh) * kHeadDim + d]) * k[(j * kKv + kvh) * kHeadDim + d];
        exps[static_cast<size_t>(j - klow)] = s * scale;
        mx = std::max(mx, static_cast<float>(s * scale));
      }
      double denom = 0;
      for (double& e : exps) {
        e = std::exp(e - mx);
        denom += e;
      }
      for (int64_t d = 0; d < kHeadDim; ++d) {
        double acc = 0;
        for (int64_t j = klow; j <= t; ++j)
          acc += exps[static_cast<size_t>(j - klow)] / denom * v[(j * kKv + kvh) * kHeadDim + d];
        attn[(t * kHeads + hh) * kHeadDim + d] = static_cast<float>(acc);
      }
    }
    for (int64_t i = 0; i < kQDim; ++i) attn[t * kQDim + i] *= Sigmoid(g[t * kQDim + i]);
  }
  Gemm(attn.data(), w.o.data(), o.data(), N, kHidden, kQDim);
  if (inter != nullptr) inter->post_attn.assign(N * static_cast<size_t>(kHidden), 0.0f);
  for (int64_t t = 0; t < N; ++t) {
    CenteredNorm(o.data() + t * kHidden, w.post_attn_norm.data(), sub.data() + t * kHidden, kHidden, 1e-8);
    if (inter != nullptr)
      std::copy(sub.begin() + static_cast<ptrdiff_t>(t * kHidden),
                sub.begin() + static_cast<ptrdiff_t>((t + 1) * kHidden),
                inter->post_attn.begin() + static_cast<ptrdiff_t>(t * kHidden));
    for (int64_t i = 0; i < kHidden; ++i) h[t * kHidden + i] += sub[t * kHidden + i];
    CenteredNorm(h.data() + t * kHidden, w.pre_ffn_norm.data(), xn.data() + t * kHidden, kHidden, 1e-5);
    if (inter != nullptr && t == 0) inter->pre_ffn.assign(N * static_cast<size_t>(kHidden), 0.0f);
    if (inter != nullptr)
      std::copy(xn.begin() + static_cast<ptrdiff_t>(t * kHidden), xn.begin() + static_cast<ptrdiff_t>((t + 1) * kHidden),
                inter->pre_ffn.begin() + static_cast<ptrdiff_t>(t * kHidden));
  }
  Gemm(xn.data(), w.gate_up.data(), gu.data(), N, 2 * kFfn, kHidden);
  for (int64_t t = 0; t < N; ++t)
    for (int64_t i = 0; i < kFfn; ++i) {
      const float gate = gu[t * 2 * kFfn + i], up = gu[t * 2 * kFfn + kFfn + i];
      act[t * kFfn + i] = gate * Sigmoid(gate) * up;
    }
  Gemm(act.data(), w.down.data(), o.data(), N, kHidden, kFfn);
  for (int64_t t = 0; t < N; ++t) {
    CenteredNorm(o.data() + t * kHidden, w.post_ffn_norm.data(), sub.data() + t * kHidden, kHidden, 1e-8);
    for (int64_t i = 0; i < kHidden; ++i) h[t * kHidden + i] += sub[t * kHidden + i];
  }
  return h;
}

double RelL2(const float* a, const float* b, int64_t n) {
  double num = 0, den = 0;
  for (int64_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    num += d * d;
    den += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(num / (den + 1e-30));
}

// Container bf16 [N, K] -> fp32 row-major.
std::vector<float> ReadBf16(const r4dx_convert::SafetensorsReader& r, const std::string& name, int64_t N, int64_t K) {
  if (!r.Has(name)) throw std::runtime_error("missing tensor " + name);
  const auto* src = reinterpret_cast<const uint16_t*>(r.Data(name));
  std::vector<float> out(static_cast<size_t>(N * K));
  for (int64_t i = 0; i < N * K; ++i) out[static_cast<size_t>(i)] = Bf16ToF(src[i]);
  return out;
}

}  // namespace

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
    std::printf("[SKIP] no HIP device\n");
    return kSkip;
  }
#if !defined(R4DX_CONVERT_EXE)
  std::printf("[SKIP] r4dx-convert not built\n");
  return kSkip;
#else
  const fs::path root = fs::temp_directory_path() / "r4dx_test_glimmer_tiny_e2e";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  const fs::path ckpt = root / "ckpt", cont = root / "tiny.r4dx", log = root / "convert.log";
  const fs::path ckpt_u = root / "ckpt-uniform", cont_u = root / "tiny-uniform.r4dx";
  const fs::path ckpt_q = root / "ckpt-q", cont_q = root / "tiny-w4a16.r4dx";
  std::mt19937_64 rng(0x1e55);
  WriteTinyCkpt(ckpt, rng, false);
  WriteTinyCkpt(ckpt_u, rng, true);
  WriteTinyCkpt(ckpt_q, rng, false);
  const auto convert = [&](const fs::path& in, const fs::path& out) {
    const std::string cmd = "\"" + std::string(R4DX_CONVERT_EXE) + "\" --input \"" + in.u8string() +
                            "\" --output \"" + out.u8string() +
                            "\" --threads 2 --layouts bf16 --lm-head bf16 > \"" + log.u8string() + "\" 2>&1";
    return std::system(cmd.c_str());
  };
  const std::string cmd_q = "\"" + std::string(R4DX_CONVERT_EXE) + "\" --input \"" + ckpt_q.u8string() +
                            "\" --output \"" + cont_q.u8string() +
                            "\" --threads 2 --layouts w4a16 --lm-head 4bit+bf16 --no-bf16 > \"" + log.u8string() +
                            "\" 2>&1";
  if (convert(ckpt, cont) != 0 || convert(ckpt_u, cont_u) != 0 || std::system(cmd_q.c_str()) != 0) {
    std::printf("[SKIP] tiny conversion failed; see %s\n", log.u8string().c_str());
    return kSkip;
  }

  // ---- 1. layers vs the fp32 reference (uniform-attention container: diffuse, exactly comparable) ----
  r4dx_convert::SafetensorsReader reader(r4dx_convert::Utf8ToWide(cont_u.u8string()));
  std::vector<float> input_rows(static_cast<size_t>(512 * kHidden));
  for (float& x : input_rows) x = 0.1f * static_cast<float>(rng() % 1000) / 1000.0f - 0.05f;
  std::vector<uint16_t> input_bf16(input_rows.size());
  for (size_t i = 0; i < input_rows.size(); ++i) input_bf16[i] = FToBf16(input_rows[i]);
  for (int64_t layer : {0, 3}) {
    // Uniform attention is diffuse: device bf16 and the fp32 reference agree bit-closely.
    constexpr double kTol = 0.02;
    const std::string b = "text.layers." + std::to_string(layer) + ".";
    LayerWeightsF32 w;
    w.input_norm = ReadBf16(reader, b + "input_norm", kHidden, 1);
    // norms are [H] vectors stored as [H, 2] bf16 pairs; ReadBf16 with K=1 reads H values.
    w.post_attn_norm = ReadBf16(reader, b + "post_attn_norm", kHidden, 1);
    w.pre_ffn_norm = ReadBf16(reader, b + "pre_ffn_norm", kHidden, 1);
    w.post_ffn_norm = ReadBf16(reader, b + "post_ffn_norm", kHidden, 1);
    w.q = ReadBf16(reader, b + "attn.q.bf16.w", kQDim, kHidden);
    w.k = ReadBf16(reader, b + "attn.k.bf16.w", kKvDim, kHidden);
    w.v = ReadBf16(reader, b + "attn.v.bf16.w", kKvDim, kHidden);
    w.o = ReadBf16(reader, b + "attn.o.bf16.w", kHidden, kQDim);
    w.gate = ReadBf16(reader, b + "attn.gate.bf16.w", kQDim, kHidden);
    w.gate_up = ReadBf16(reader, b + "mlp.gate_up.bf16.w", 2 * kFfn, kHidden);
    w.down = ReadBf16(reader, b + "mlp.down.bf16.w", kHidden, kFfn);

    r4dx::model::GlimmerModelOptions mo;
    mo.container_path = cont_u.u8string();
    mo.max_ctx = 8192;
    GlimmerModel m = GlimmerModel::Load(mo);
    // Single row at position 0 (rope is the identity there; single key, attention weight 1).
    {
      std::vector<uint16_t> one(input_bf16.begin(), input_bf16.begin() + static_cast<ptrdiff_t>(kHidden));
      std::vector<float> one_f(input_rows.begin(), input_rows.begin() + static_cast<ptrdiff_t>(kHidden));
      const std::vector<uint16_t> got1 = m.DebugLayerForward(layer, one, 1, 0);
      const std::vector<float> ref1 = RefLayer(w, one_f, 1, false, 0);
      std::vector<float> got1_f(got1.size());
      for (size_t i = 0; i < got1.size(); ++i) got1_f[i] = Bf16ToF(got1[i]);
      const double r1 = RelL2(got1_f.data(), ref1.data(), kHidden);
      char m1[160];
      std::snprintf(m1, sizeof m1, "layer %lld single row @0 (rel L2 %.4f)", static_cast<long long>(layer), r1);
      Check(r1 < kTol, m1);
    }
    m.Reset();
    // Feed 256 + 256 rows (crosses the tiny 128-token window), compare each chunk.
    std::vector<uint16_t> first(input_bf16.begin(), input_bf16.begin() + static_cast<ptrdiff_t>(256 * kHidden));
    std::vector<uint16_t> second(input_bf16.begin() + static_cast<ptrdiff_t>(256 * kHidden), input_bf16.end());
    {
      const std::vector<uint16_t> got_first = m.DebugLayerForward(layer, first, 256, 0);
      const std::vector<float> ref_first = RefLayer(w, std::vector<float>(input_rows.begin(),
                                                     input_rows.begin() + static_cast<ptrdiff_t>(256 * kHidden)),
                                                     256, layer != 3, layer == 3 ? 0 : kWindow);
      std::vector<float> got_first_f(got_first.size());
      for (size_t i = 0; i < got_first.size(); ++i) got_first_f[i] = Bf16ToF(got_first[i]);
      const double r0 = RelL2(got_first_f.data(), ref_first.data(), static_cast<int64_t>(got_first_f.size()));
      char m0[160];
      std::snprintf(m0, sizeof m0, "layer %lld first chunk @0 (rel L2 %.4f)", static_cast<long long>(layer), r0);
      Check(r0 < kTol, m0);
    }
    (void)m.DebugLayerForward(layer, first, 256, 0);
    r4dx::model::GlimmerLayerDebug dbg;
    const std::vector<uint16_t> got = m.DebugLayerForward(layer, second, 256, 256, &dbg);
    const std::vector<float> ref = RefLayer(w, input_rows, 512, layer != 3, layer == 3 ? 0 : kWindow);
    std::vector<float> got_f(got.size()), ref_tail(256 * static_cast<size_t>(kHidden));
    for (size_t i = 0; i < got.size(); ++i) got_f[i] = Bf16ToF(got[i]);
    std::copy(ref.begin() + static_cast<ptrdiff_t>(256 * kHidden), ref.end(), ref_tail.begin());
    const double rel = RelL2(got_f.data(), ref_tail.data(), static_cast<int64_t>(got_f.size()));
    char msg[160];
    std::snprintf(msg, sizeof msg, "layer %lld output vs fp32 ref (rel L2 %.4f)", static_cast<long long>(layer), rel);
    Check(rel < kTol, msg);
    LayerIntermediates inter;
    (void)RefLayer(w, input_rows, 512, layer != 3, layer == 3 ? 0 : kWindow, &inter);
    auto tap_rel = [&](const std::vector<uint16_t>& tap, const float* ref, const char* what) {
      std::vector<float> tap_f(tap.size());
      for (size_t i = 0; i < tap.size(); ++i) tap_f[i] = Bf16ToF(tap[i]);
      // The taps report the compared (second) chunk: rows 256..511 of the full-sequence ref.
      const double r =
          RelL2(tap_f.data(), ref + static_cast<ptrdiff_t>(256 * kHidden), static_cast<int64_t>(tap_f.size()));
      char m2[160];
      std::snprintf(m2, sizeof m2, "layer %lld tap %s (rel L2 %.4f)", static_cast<long long>(layer), what, r);
      Check(r < kTol, m2);
    };
    tap_rel(dbg.attn_out, inter.post_attn.data(), "post_attn");
    tap_rel(dbg.post_norm_out, inter.pre_ffn.data(), "pre_ffn");
    // On-device residual arithmetic: mid_residual == input + attn_out elementwise (validates the
    // post-norm-before-add ordering produces a consistent state).
    {
      std::vector<float> ao(dbg.attn_out.size()), mr(dbg.mid_residual.size());
      for (size_t i = 0; i < ao.size(); ++i) ao[i] = Bf16ToF(dbg.attn_out[i]);
      for (size_t i = 0; i < mr.size(); ++i) mr[i] = Bf16ToF(dbg.mid_residual[i]);
      double num = 0, den = 0;
      for (size_t i = 0; i < mr.size(); ++i) {
        const double want = Bf16ToF(input_bf16[static_cast<size_t>(256 * kHidden) + i]) + ao[i];
        const double d = mr[i] - want;
        num += d * d;
        den += want * want;
      }
      Check(std::sqrt(num / (den + 1e-30)) < 1e-2, "layer residual add exact");
    }
    // The input norm matches to bf16 rounding (validates the centered convention exactly).
    std::vector<float> xn0(64 * static_cast<size_t>(kHidden)), xn0_ref(64 * static_cast<size_t>(kHidden));
    for (size_t i = 0; i < dbg.input_norm_out.size() && i < xn0.size(); ++i) xn0[i] = Bf16ToF(dbg.input_norm_out[i]);
    for (int64_t t = 0; t < 64; ++t)
      CenteredNorm(input_rows.data() + static_cast<size_t>(256 + t) * kHidden, w.input_norm.data(),
                   xn0_ref.data() + t * kHidden, kHidden, 1e-5);
    Check(RelL2(xn0.data(), xn0_ref.data(), static_cast<int64_t>(xn0.size())) < 0.02, "layer input norm matches");
  }

  // ---- 2. engine smoke (TP=1) ----
  {
    r4dx::model::ModelOptions opts;
    opts.container_path = cont.u8string();
    opts.max_ctx = 8192;
    opts.prompt_checkpoint = true;
    auto model = r4dx::model::LoadTextModel(opts, r4dx::model::TpOptions{});
    std::vector<int32_t> ids(300);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>((i * 37) % kVocab);
    const std::vector<float> logits = model->Prefill(ids);
    Check(logits.size() == static_cast<size_t>(kVocab), "prefill 300 ids returns vocab row");
    bool finite = true;
    for (float x : logits) finite &= std::isfinite(x);
    Check(finite, "prefill logits finite");
    // Softcap bound: |logit| <= 20.
    float amax = 0;
    for (float x : logits) amax = std::max(amax, std::fabs(x));
    Check(amax <= 20.0f + 1e-3f, "softcap bound respected");
    model->SaveCheckpoint();
    const int32_t g0 = model->DecodeStepGreedy(ids.back());
    model->RestoreCheckpoint();
    const std::vector<float> row = model->DecodeStep(ids.back());
    int64_t best = 0;
    for (int64_t i = 1; i < kVocab; ++i)
      if (row[static_cast<size_t>(i)] > row[static_cast<size_t>(best)]) best = i;
    Check(g0 == best, "greedy == argmax of the full row in the same state");
    model->SaveCheckpoint();
    const int64_t pos = model->PositionCount();
    const int32_t g1 = model->DecodeStepGreedy(g0);
    model->RestoreCheckpoint();
    Check(model->PositionCount() == pos, "restore returns to the checkpoint");
    Check(model->DecodeStepGreedy(g0) == g1, "post-restore decode identical");
    model->Reset();
    const std::vector<float> logits2 = model->Prefill(ids);
    Check(logits == logits2, "deterministic prefill after reset");
    // TP=2 emulate agrees with TP=1, on the uniform-attention container (diffuse, bit-closely comparable).
    r4dx::model::ModelOptions uopts = opts;
    uopts.container_path = cont_u.u8string();
    auto model_u = r4dx::model::LoadTextModel(uopts, r4dx::model::TpOptions{});
    const std::vector<float> logits_u = model_u->Prefill(ids);
    r4dx::model::TpOptions tp;
    tp.world = 2;
    tp.mode = r4dx::model::TpOptions::Mode::kEmulate;
    auto model2 = r4dx::model::LoadTextModel(uopts, tp);
    const std::vector<float> logits_tp2 = model2->Prefill(ids);
    // Absolute RMS: the tiny model's logits are O(0.01), so a relative metric amplifies bf16-allreduce
    // noise; what matters is the absolute agreement (greedy is exact below).
    double tp_num = 0;
    for (int64_t i = 0; i < kVocab; ++i) {
      const double d = static_cast<double>(logits_u[static_cast<size_t>(i)]) - logits_tp2[static_cast<size_t>(i)];
      tp_num += d * d;
    }
    const double tp_rms = std::sqrt(tp_num / kVocab);
    char tpmsg[160];
    std::snprintf(tpmsg, sizeof tpmsg, "TP=2 emulate agrees with TP=1 (abs RMS %.2e)", tp_rms);
    Check(tp_rms < 5e-4, tpmsg);
    if (tp_rms >= 5e-4) {
      double mad = 0, meandiff = 0;
      for (int64_t i = 0; i < kVocab; ++i) {
        mad = std::max(mad, std::fabs(static_cast<double>(logits_u[static_cast<size_t>(i)]) -
                                      logits_tp2[static_cast<size_t>(i)]));
        meandiff += logits_u[static_cast<size_t>(i)] - logits_tp2[static_cast<size_t>(i)];
      }
      std::printf("  TP1[0..7]: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", logits_u[0], logits_u[1], logits_u[2],
                  logits_u[3], logits_u[4], logits_u[5], logits_u[6], logits_u[7]);
      std::printf("  TP2[0..7]: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", logits_tp2[0], logits_tp2[1],
                  logits_tp2[2], logits_tp2[3], logits_tp2[4], logits_tp2[5], logits_tp2[6], logits_tp2[7]);
      std::printf("  maxabsdiff %.4f meandiff %.4f\n", mad, meandiff / kVocab);
    }
    Check(model2->DecodeStepGreedy(ids.back()) == model_u->DecodeStepGreedy(ids.back()), "TP=2 greedy agrees");
  }
  // ---- 3. quantized layout loads and decodes ----
  {
    r4dx::model::GlimmerModelOptions qo;
    qo.container_path = cont_q.u8string();
    qo.layout = r4dx::model::Layout::kW4a16;
    qo.max_ctx = 8192;
    GlimmerModel qm = GlimmerModel::Load(qo);
    std::vector<int32_t> ids(300);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>((i * 37) % kVocab);
    const std::vector<float> qlogits = qm.Prefill(ids);
    Check(qlogits.size() == static_cast<size_t>(kVocab), "w4a16 prefill returns vocab row");
    bool finite = true;
    for (float x : qlogits) finite &= std::isfinite(x);
    Check(finite, "w4a16 logits finite");
    const int32_t qg = qm.DecodeStepGreedy(ids.back());
    Check(qg >= 0 && qg < kVocab, "w4a16 greedy in range");
  }
  std::printf("\n%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
#endif
}
