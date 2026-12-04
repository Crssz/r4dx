// tool_q4moe_tp_parity -- TP=1 vs TP=2 layer-by-layer capture, isolated-layer, and logit parity check for qwen4_moe.
// Modes:
//   --mode tp1     : loads Qwen4MoeModel on device 0 (pass HIP_VISIBLE_DEVICES=1) and dumps captures + logits
//   --mode tp2     : loads Qwen4MoeTpModel (--tp 2 real) and dumps rank-0 captures + merged logits
//   --mode compare : CPU comparison of two dumps (layer-by-layer diffs, topk_ids flips, isolated layers, KL, top-5)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "nlohmann/json.hpp"
#include "qwen4moe_container.h"
#include "qwen4moe_model.h"
#include "qwen4moe_stage.h"
#include "qwen4moe_tp_model.h"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"

using r4dx::model::Layout;
using r4dx::model::ModelOptions;
using r4dx::model::Qwen4MoeCapture;
using r4dx::model::Qwen4MoeContainer;
using r4dx::model::Qwen4MoeModel;
using r4dx::model::Qwen4MoeModelOptions;
using r4dx::model::Qwen4MoeTpModel;
using r4dx::model::TpOptions;

namespace {

constexpr int kIsoLayers[] = {0, 3, 4, 10};

struct Args {
  std::string mode;
  std::string container = "E:\\models\\r4dx\\qwen4-35b-a3b-abliterated-w4a16.r4dx";
  std::string tokens_json;
  std::string prompt_ids;
  std::string decode_ids = "785,13180,374,6303";
  int64_t max_ctx = 4096;
  std::string dump;
  std::string save_iso_inputs;
  std::string iso_inputs;
  std::string a;
  std::string b;
};

std::vector<int32_t> ParseCsv(const std::string& csv) {
  std::vector<int32_t> out;
  if (csv.empty()) return out;
  size_t pos = 0;
  while (pos < csv.size()) {
    size_t comma = csv.find(',', pos);
    if (comma == std::string::npos) comma = csv.size();
    const std::string item = csv.substr(pos, comma - pos);
    if (item.empty()) throw std::invalid_argument("empty integer in csv: '" + csv + "'");
    out.push_back(std::stoi(item));
    pos = comma + 1;
  }
  return out;
}

std::vector<int32_t> LoadTokensJson(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open tokens json: " + path);
  const nlohmann::json j = nlohmann::json::parse(f);
  if (!j.contains("segments") || !j.at("segments").is_array() || j.at("segments").empty()) {
    throw std::runtime_error("tokens json has no segments[0]: " + path);
  }
  return j.at("segments").at(0).at("token_ids").get<std::vector<int32_t>>();
}

Args ParseArgs(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    const auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(k + " requires a value");
      return argv[++i];
    };
    if (k == "--mode") args.mode = next();
    else if (k == "--container") args.container = next();
    else if (k == "--tokens-json") args.tokens_json = next();
    else if (k == "--prompt-ids") args.prompt_ids = next();
    else if (k == "--decode-ids") args.decode_ids = next();
    else if (k == "--max-ctx") args.max_ctx = std::stoll(next());
    else if (k == "--dump") args.dump = next();
    else if (k == "--save-iso-inputs") args.save_iso_inputs = next();
    else if (k == "--iso-inputs") args.iso_inputs = next();
    else if (k == "--a") args.a = next();
    else if (k == "--b") args.b = next();
    else throw std::invalid_argument("unknown flag: " + k);
  }
  if (args.mode != "tp1" && args.mode != "tp2" && args.mode != "compare") {
    throw std::invalid_argument("--mode must be tp1, tp2, or compare");
  }
  return args;
}

struct CapturedTensor {
  std::string name;
  std::vector<float> data;
};

struct DumpData {
  uint32_t vocab = 0;
  std::vector<CapturedTensor> tensors;
  std::vector<float> prefill_logits;
  std::vector<std::vector<float>> decode_logits;
};

bool StartsWith(const std::string& s, const char* prefix) {
  const size_t n = std::strlen(prefix);
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool EndsWith(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool WantPrefillCapture(const std::string& name) {
  return name == "mixer_out" || EndsWith(name, ".attn_out") || EndsWith(name, ".moe_out") ||
         EndsWith(name, ".residual_ple") || EndsWith(name, ".residual_out") || EndsWith(name, ".attn_mix") ||
         EndsWith(name, ".mlp_mix") || EndsWith(name, ".topk_ids");
}

std::vector<float> CaptureLastRowBf16(const Qwen4MoeCapture& c) {
  if (c.stream != nullptr) R4DX_HIP_CHECK(hipStreamSynchronize(c.stream));
  std::vector<uint16_t> raw(static_cast<size_t>(c.cols));
  const uint16_t* last_row = static_cast<const uint16_t*>(c.dev) + (c.rows - 1) * c.cols;
  R4DX_HIP_CHECK(hipMemcpy(raw.data(), last_row, raw.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
  std::vector<float> floats(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) floats[i] = r4dx::core::Bf16ToFloat(raw[i]);
  return floats;
}

std::vector<float> CaptureLastRowTopkIds(const Qwen4MoeCapture& c) {
  const int32_t* last_row = static_cast<const int32_t*>(c.dev) + (c.rows - 1) * c.cols;
  std::vector<float> floats(static_cast<size_t>(c.cols));
  for (int64_t i = 0; i < c.cols; ++i) floats[static_cast<size_t>(i)] = static_cast<float>(last_row[i]);
  return floats;
}

int IsoLayerIndexOfResidualIn(const std::string& name) {
  for (int L : kIsoLayers) {
    if (name == "layer" + std::to_string(L) + ".residual_in") return L;
  }
  return -1;
}

r4dx::model::Qwen4MoeCaptureFn MakePrefillCaptureFn(std::vector<CapturedTensor>* out,
                                                     std::map<int, std::vector<uint16_t>>* iso_res_in = nullptr) {
  return [out, iso_res_in](const Qwen4MoeCapture& c) {
    if (iso_res_in != nullptr && c.dtype == Qwen4MoeCapture::Dtype::kBf16 && !c.on_host) {
      const int iso_l = IsoLayerIndexOfResidualIn(c.name);
      if (iso_l >= 0 && c.rows > 0 && c.cols > 0 && c.dev != nullptr) {
        if (c.stream != nullptr) R4DX_HIP_CHECK(hipStreamSynchronize(c.stream));
        std::vector<uint16_t> full(static_cast<size_t>(c.rows * c.cols));
        R4DX_HIP_CHECK(hipMemcpy(full.data(), c.dev, full.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        if (c.first_pos == 0) {
          (*iso_res_in)[iso_l] = std::move(full);
        } else {
          auto& dst = (*iso_res_in)[iso_l];
          dst.insert(dst.end(), full.begin(), full.end());
        }
      }
    }
    if (!WantPrefillCapture(c.name)) return;
    if (c.rows < 1 || c.cols < 1 || c.dev == nullptr) return;
    if (c.name == "layer0.attn_mix" && !out->empty()) out->clear();
    if (EndsWith(c.name, ".topk_ids")) {
      if (c.dtype != Qwen4MoeCapture::Dtype::kI32 || !c.on_host) return;
      out->push_back({c.name, CaptureLastRowTopkIds(c)});
      return;
    }
    if (c.dtype != Qwen4MoeCapture::Dtype::kBf16 || c.on_host) return;
    out->push_back({c.name, CaptureLastRowBf16(c)});
  };
}

r4dx::model::Qwen4MoeCaptureFn MakeIsoCaptureFn(int layer, bool capture_pre_o, bool capture_rest,
                                                 std::vector<CapturedTensor>* out, const char* name_prefix = "") {
  const std::string base = "layer" + std::to_string(layer) + ".";
  return [base, capture_pre_o, capture_rest, out, name_prefix](const Qwen4MoeCapture& c) {
    if (c.rows < 1 || c.cols < 1 || c.dev == nullptr) return;
    if (c.name == base + "attn_pre_o") {
      if (!capture_pre_o || c.dtype != Qwen4MoeCapture::Dtype::kBf16 || c.on_host) return;
      out->push_back({std::string(name_prefix) + c.name, CaptureLastRowBf16(c)});
      return;
    }
    if (!capture_rest) return;
    if (c.name == base + "topk_ids") {
      if (c.dtype != Qwen4MoeCapture::Dtype::kI32 || !c.on_host) return;
      out->push_back({std::string(name_prefix) + c.name, CaptureLastRowTopkIds(c)});
      return;
    }
    if (c.name == base + "attn_out" || c.name == base + "moe_out" || c.name == base + "residual_out") {
      if (c.dtype != Qwen4MoeCapture::Dtype::kBf16 || c.on_host) return;
      out->push_back({std::string(name_prefix) + c.name, CaptureLastRowBf16(c)});
    }
  };
}

template <class T>
void WritePod(std::ofstream& f, const T& v) {
  f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <class T>
void ReadPod(std::ifstream& f, T* v) {
  if (!f.read(reinterpret_cast<char*>(v), sizeof(T))) throw std::runtime_error("unexpected EOF reading dump");
}

void WriteIsoInputs(const std::string& path, const std::map<int, std::vector<uint16_t>>& m) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open iso inputs for write: " + path);
  const uint32_t n = static_cast<uint32_t>(m.size());
  WritePod(f, n);
  for (const auto& kv : m) {
    const int32_t layer_idx = static_cast<int32_t>(kv.first);
    const uint64_t count = static_cast<uint64_t>(kv.second.size());
    WritePod(f, layer_idx);
    WritePod(f, count);
    f.write(reinterpret_cast<const char*>(kv.second.data()),
            static_cast<std::streamsize>(count * sizeof(uint16_t)));
  }
  if (!f) throw std::runtime_error("error writing iso inputs: " + path);
}

std::map<int, std::vector<uint16_t>> ReadIsoInputs(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open iso inputs for read: " + path);
  uint32_t n = 0;
  ReadPod(f, &n);
  std::map<int, std::vector<uint16_t>> m;
  for (uint32_t i = 0; i < n; ++i) {
    int32_t layer_idx = -1;
    uint64_t count = 0;
    ReadPod(f, &layer_idx);
    ReadPod(f, &count);
    std::vector<uint16_t> buf(static_cast<size_t>(count));
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(uint16_t)))) {
      throw std::runtime_error("EOF reading iso input buffer");
    }
    m[static_cast<int>(layer_idx)] = std::move(buf);
  }
  return m;
}

void WriteDump(const std::string& path, const DumpData& d) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open dump for write: " + path);
  const char magic[4] = {'Q', '4', 'T', 'P'};
  f.write(magic, 4);
  const uint32_t version = 1;
  const uint32_t num_tensors = static_cast<uint32_t>(d.tensors.size());
  const uint32_t vocab = d.vocab;
  const uint32_t num_decode = static_cast<uint32_t>(d.decode_logits.size());
  WritePod(f, version);
  WritePod(f, num_tensors);
  WritePod(f, vocab);
  WritePod(f, num_decode);
  for (const CapturedTensor& t : d.tensors) {
    const uint32_t name_len = static_cast<uint32_t>(t.name.size());
    const uint64_t count = static_cast<uint64_t>(t.data.size());
    WritePod(f, name_len);
    f.write(t.name.data(), name_len);
    WritePod(f, count);
    f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(count * sizeof(float)));
  }
  f.write(reinterpret_cast<const char*>(d.prefill_logits.data()),
          static_cast<std::streamsize>(d.prefill_logits.size() * sizeof(float)));
  for (const auto& dl : d.decode_logits) {
    f.write(reinterpret_cast<const char*>(dl.data()), static_cast<std::streamsize>(dl.size() * sizeof(float)));
  }
  if (!f) throw std::runtime_error("error writing dump: " + path);
}

DumpData ReadDump(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open dump for read: " + path);
  char magic[4] = {};
  if (!f.read(magic, 4) || std::memcmp(magic, "Q4TP", 4) != 0) {
    throw std::runtime_error("bad magic in dump: " + path);
  }
  uint32_t version = 0, num_tensors = 0, vocab = 0, num_decode = 0;
  ReadPod(f, &version);
  if (version != 1) throw std::runtime_error("unsupported dump version: " + std::to_string(version));
  ReadPod(f, &num_tensors);
  ReadPod(f, &vocab);
  ReadPod(f, &num_decode);
  DumpData d;
  d.vocab = vocab;
  d.tensors.resize(num_tensors);
  for (uint32_t i = 0; i < num_tensors; ++i) {
    uint32_t name_len = 0;
    uint64_t count = 0;
    ReadPod(f, &name_len);
    d.tensors[i].name.resize(name_len);
    if (!f.read(d.tensors[i].name.data(), name_len)) throw std::runtime_error("EOF reading tensor name");
    ReadPod(f, &count);
    d.tensors[i].data.resize(static_cast<size_t>(count));
    if (!f.read(reinterpret_cast<char*>(d.tensors[i].data.data()),
                static_cast<std::streamsize>(count * sizeof(float)))) {
      throw std::runtime_error("EOF reading tensor data");
    }
  }
  d.prefill_logits.resize(vocab);
  if (!f.read(reinterpret_cast<char*>(d.prefill_logits.data()),
              static_cast<std::streamsize>(vocab * sizeof(float)))) {
    throw std::runtime_error("EOF reading prefill logits");
  }
  d.decode_logits.resize(num_decode);
  for (uint32_t k = 0; k < num_decode; ++k) {
    d.decode_logits[k].resize(vocab);
    if (!f.read(reinterpret_cast<char*>(d.decode_logits[k].data()),
                static_cast<std::streamsize>(vocab * sizeof(float)))) {
      throw std::runtime_error("EOF reading decode logits");
    }
  }
  return d;
}

struct VecStats {
  double max_abs = 0.0;
  double rms_diff = 0.0;
  double rel_rms = 0.0;
  double cos_sim = 1.0;
};

VecStats CompareVec(const std::vector<float>& a, const std::vector<float>& b) {
  VecStats s;
  double sum_sq_diff = 0.0, sum_sq_a = 0.0, sum_sq_b = 0.0, dot = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double va = a[i], vb = b[i];
    const double diff = std::abs(va - vb);
    if (diff > s.max_abs) s.max_abs = diff;
    sum_sq_diff += diff * diff;
    sum_sq_a += va * va;
    sum_sq_b += vb * vb;
    dot += va * vb;
  }
  const double n = static_cast<double>(a.size());
  s.rms_diff = std::sqrt(sum_sq_diff / std::max(1.0, n));
  const double rms_a = std::sqrt(sum_sq_a / std::max(1.0, n));
  s.rel_rms = s.rms_diff / std::max(rms_a, 1e-12);
  const double denom = std::sqrt(sum_sq_a) * std::sqrt(sum_sq_b);
  s.cos_sim = denom > 0.0 ? (dot / denom) : 1.0;
  return s;
}

double ComputeKl(const std::vector<float>& a, const std::vector<float>& b) {
  auto log_softmax = [](const std::vector<float>& v) {
    double max_v = -std::numeric_limits<double>::infinity();
    for (float x : v) max_v = std::max(max_v, static_cast<double>(x));
    double sum_exp = 0.0;
    for (float x : v) sum_exp += std::exp(static_cast<double>(x) - max_v);
    const double lse = max_v + std::log(sum_exp);
    std::vector<double> lsm(v.size());
    for (size_t i = 0; i < v.size(); ++i) lsm[i] = static_cast<double>(v[i]) - lse;
    return lsm;
  };
  const std::vector<double> la = log_softmax(a), lb = log_softmax(b);
  double kl = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double pa = std::exp(la[i]);
    if (pa > 0.0) kl += pa * (la[i] - lb[i]);
  }
  return kl;
}

void PrintTopkDiff(const std::string& name, const std::vector<float>& a, const std::vector<float>& b) {
  std::vector<int32_t> ia(a.size()), ib(b.size());
  for (size_t i = 0; i < a.size(); ++i) ia[i] = static_cast<int32_t>(std::llround(a[i]));
  for (size_t i = 0; i < b.size(); ++i) ib[i] = static_cast<int32_t>(std::llround(b[i]));
  int pos_match = 0;
  for (size_t i = 0; i < ia.size() && i < ib.size(); ++i) {
    if (ia[i] == ib[i]) ++pos_match;
  }
  std::vector<int32_t> sa = ia, sb = ib;
  std::sort(sa.begin(), sa.end());
  std::sort(sb.begin(), sb.end());
  std::vector<int32_t> common;
  std::set_intersection(sa.begin(), sa.end(), sb.begin(), sb.end(), std::back_inserter(common));
  const bool flip = (sa != sb);
  std::printf("%-26s  pos=%d/%zu  set=%zu/%zu%s  A=[",
              name.c_str(), pos_match, ia.size(), common.size(), ia.size(), flip ? "  [ROUTER_FLIP]" : "");
  for (size_t i = 0; i < ia.size(); ++i) std::printf("%s%d", i ? "," : "", ia[i]);
  std::printf("]  B=[");
  for (size_t i = 0; i < ib.size(); ++i) std::printf("%s%d", i ? "," : "", ib[i]);
  std::printf("]\n");
}

void PrintLogitStats(const char* label, const std::vector<float>& a, const std::vector<float>& b) {
  const VecStats vs = CompareVec(a, b);
  const double kl = ComputeKl(a, b);
  std::vector<int32_t> ord_a(a.size()), ord_b(b.size());
  std::iota(ord_a.begin(), ord_a.end(), 0);
  std::iota(ord_b.begin(), ord_b.end(), 0);
  auto sort_desc = [](const std::vector<float>& v, std::vector<int32_t>& ord) {
    std::sort(ord.begin(), ord.end(), [&](int32_t i, int32_t j) {
      return v[static_cast<size_t>(i)] > v[static_cast<size_t>(j)];
    });
  };
  sort_desc(a, ord_a);
  sort_desc(b, ord_b);
  auto rank_of = [](const std::vector<int32_t>& ord, int32_t target) -> int {
    for (size_t i = 0; i < ord.size(); ++i) {
      if (ord[i] == target) return static_cast<int>(i);
    }
    return -1;
  };
  const double margin_a = a[static_cast<size_t>(ord_a[0])] - a[static_cast<size_t>(ord_a[1])];
  const double margin_b = b[static_cast<size_t>(ord_b[0])] - b[static_cast<size_t>(ord_b[1])];
  std::printf("\n=== Logits: %s ===\n", label);
  std::printf("max_abs=%.6g  rms_diff=%.6g  rel_rms=%.6g  cos_sim=%.8f  KL(A||B)=%.6g\n",
              vs.max_abs, vs.rms_diff, vs.rel_rms, vs.cos_sim, kl);
  std::printf("A top-5 (margin=%.4f):", margin_a);
  for (int i = 0; i < 5; ++i) {
    const int32_t id = ord_a[static_cast<size_t>(i)];
    std::printf(" [%d]=%.4f", id, a[static_cast<size_t>(id)]);
  }
  std::printf("\nB top-5 (margin=%.4f):", margin_b);
  for (int i = 0; i < 5; ++i) {
    const int32_t id = ord_b[static_cast<size_t>(i)];
    std::printf(" [%d]=%.4f", id, b[static_cast<size_t>(id)]);
  }
  const int32_t arg_a = ord_a[0], arg_b = ord_b[0];
  std::printf("\nA argmax [%d] (%.4f) -> B rank=%d logit=%.4f\n",
              arg_a, a[static_cast<size_t>(arg_a)], rank_of(ord_b, arg_a), b[static_cast<size_t>(arg_a)]);
  std::printf("B argmax [%d] (%.4f) -> A rank=%d logit=%.4f\n",
              arg_b, b[static_cast<size_t>(arg_b)], rank_of(ord_a, arg_b), a[static_cast<size_t>(arg_b)]);
}

int RunCompare(const Args& args) {
  if (args.a.empty() || args.b.empty()) throw std::invalid_argument("compare requires --a and --b");
  const DumpData da = ReadDump(args.a);
  const DumpData db = ReadDump(args.b);
  if (da.vocab != db.vocab) {
    throw std::runtime_error("vocab mismatch: " + std::to_string(da.vocab) + " vs " + std::to_string(db.vocab));
  }
  if (da.decode_logits.size() != db.decode_logits.size()) {
    throw std::runtime_error("decode count mismatch");
  }
  if (da.tensors.size() != db.tensors.size()) {
    throw std::runtime_error("tensor capture count mismatch: " + std::to_string(da.tensors.size()) + " vs " +
                             std::to_string(db.tensors.size()));
  }
  bool in_iso = false;
  std::printf("=== Full-Prefill Captures ===\n");
  for (size_t i = 0; i < da.tensors.size(); ++i) {
    const auto& ta = da.tensors[i];
    const auto& tb = db.tensors[i];
    if (ta.name != tb.name || ta.data.size() != tb.data.size()) {
      throw std::runtime_error("tensor mismatch at " + std::to_string(i) + ": " + ta.name + " vs " + tb.name +
                               " (" + std::to_string(ta.data.size()) + " vs " + std::to_string(tb.data.size()) + ")");
    }
    if (!in_iso && StartsWith(ta.name, "iso.")) {
      in_iso = true;
      std::printf("\n=== Isolated-Layer Captures (identical residual_in) ===\n");
    }
    if (EndsWith(ta.name, ".topk_ids")) {
      PrintTopkDiff(ta.name, ta.data, tb.data);
      continue;
    }
    const VecStats s = CompareVec(ta.data, tb.data);
    const bool high = s.rel_rms > 0.02 || s.cos_sim < 0.999;
    std::printf("%-26s  len=%5zu  max_abs=%9.5f  rms=%9.5f  rel_rms=%9.6f  cos=%.7f%s\n",
                ta.name.c_str(), ta.data.size(), s.max_abs, s.rms_diff, s.rel_rms, s.cos_sim,
                high ? "  [HIGH]" : "");
  }
  PrintLogitStats("prefill", da.prefill_logits, db.prefill_logits);
  for (size_t k = 0; k < da.decode_logits.size(); ++k) {
    const std::string label = "decode[" + std::to_string(k) + "]";
    PrintLogitStats(label.c_str(), da.decode_logits[k], db.decode_logits[k]);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = ParseArgs(argc, argv);
    if (args.mode == "compare") return RunCompare(args);
    if (args.dump.empty()) throw std::invalid_argument("--dump is required for tp1/tp2");

    std::vector<int32_t> prompt_ids;
    if (!args.tokens_json.empty()) {
      prompt_ids = LoadTokensJson(args.tokens_json);
    } else if (!args.prompt_ids.empty()) {
      prompt_ids = ParseCsv(args.prompt_ids);
    } else {
      throw std::invalid_argument("tp1/tp2 requires --tokens-json or --prompt-ids");
    }
    const std::vector<int32_t> decode_ids = ParseCsv(args.decode_ids);
    const auto detected = r4dx::model::DetectDefaultLayout(args.container);
    const Layout layout = detected ? r4dx::model::LayoutFromName(*detected) : Layout::kBf16;

    DumpData out;
    if (args.mode == "tp1") {
      Qwen4MoeModelOptions opt;
      opt.container_path = args.container;
      opt.layout = layout;
      opt.max_ctx = args.max_ctx;
      opt.devices = {0, 0};
      auto m = Qwen4MoeModel::Load(opt);
      out.vocab = static_cast<uint32_t>(m->Config().vocab_size);
      std::map<int, std::vector<uint16_t>> iso_res_in;
      auto* res_ptr = args.save_iso_inputs.empty() ? nullptr : &iso_res_in;
      m->SetCapture(MakePrefillCaptureFn(&out.tensors, res_ptr));
      out.prefill_logits = m->Prefill(prompt_ids);
      m->SetCapture(nullptr);
      out.decode_logits.reserve(decode_ids.size());
      for (int32_t id : decode_ids) out.decode_logits.push_back(m->DecodeStep(id));
      if (!args.save_iso_inputs.empty()) {
        for (int L : kIsoLayers) {
          if (iso_res_in.find(L) == iso_res_in.end()) {
            throw std::runtime_error("missing captured residual_in for layer " + std::to_string(L));
          }
        }
        WriteIsoInputs(args.save_iso_inputs, iso_res_in);
        for (int L : kIsoLayers) {
          m->SetCapture(MakeIsoCaptureFn(L, /*capture_pre_o=*/true, /*capture_rest=*/true, &out.tensors, "iso."));
          m->RunLayerIsolated(prompt_ids, L, iso_res_in.at(L).data());
          m->SetCapture(nullptr);
        }
      }
    } else {
      ModelOptions opts;
      opts.container_path = args.container;
      opts.layout = layout;
      opts.max_ctx = args.max_ctx;
      TpOptions tp;
      tp.world = 2;
      tp.mode = TpOptions::Mode::kReal;
      auto tpm = Qwen4MoeTpModel::Load(opts, tp);
      out.vocab = static_cast<uint32_t>(tpm->Config().vocab_size);
      auto cap_fn = MakePrefillCaptureFn(&out.tensors);
      tpm->RunCollectiveForTest([&](Qwen4MoeModel& m, int rank) {
        if (rank == 0) m.SetCapture(cap_fn);
      });
      out.prefill_logits = tpm->Prefill(prompt_ids);
      tpm->RunCollectiveForTest([](Qwen4MoeModel& m, int rank) {
        if (rank == 0) m.SetCapture(nullptr);
      });
      out.decode_logits.reserve(decode_ids.size());
      for (int32_t id : decode_ids) out.decode_logits.push_back(tpm->DecodeStep(id));
      if (!args.iso_inputs.empty()) {
        const auto iso_res_in = ReadIsoInputs(args.iso_inputs);
        for (int L : kIsoLayers) {
          const auto it = iso_res_in.find(L);
          if (it == iso_res_in.end()) {
            throw std::runtime_error("iso inputs file missing layer " + std::to_string(L));
          }
          std::vector<CapturedTensor> rank_caps[2];
          tpm->RunCollectiveForTest([&](Qwen4MoeModel& m, int rank) {
            m.SetCapture(MakeIsoCaptureFn(L, /*capture_pre_o=*/true, /*capture_rest=*/(rank == 0),
                                          &rank_caps[rank]));
            m.RunLayerIsolated(prompt_ids, L, it->second.data());
            m.SetCapture(nullptr);
          });
          const std::string pre_o_name = "layer" + std::to_string(L) + ".attn_pre_o";
          for (CapturedTensor& t : rank_caps[0]) {
            if (t.name == pre_o_name) {
              for (const CapturedTensor& r1 : rank_caps[1]) {
                if (r1.name == pre_o_name) {
                  t.data.insert(t.data.end(), r1.data.begin(), r1.data.end());
                  break;
                }
              }
            }
            out.tensors.push_back({"iso." + t.name, std::move(t.data)});
          }
        }
      }
    }
    WriteDump(args.dump, out);
    std::printf("wrote %s (%zu captured tensors, %u vocab, %zu decode steps)\n",
                args.dump.c_str(), out.tensors.size(), out.vocab, out.decode_logits.size());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
