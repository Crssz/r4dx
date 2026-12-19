#include "qwen4moe_container.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>

#include "async_uploader.h"
#include "container_load_util.h"
#include "r4dx/core/direct_storage.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/r4d.hpp"  // GemmTrellisTicketsBytes / GemmTrellisZeroTickets

namespace r4dx::model {

using namespace container_util;
using qwen4moe::ExpertClassStorage;
using qwen4moe::ExpertLinears;
using qwen4moe::HcWeights;
using qwen4moe::MoeWeights;
using qwen4moe::PleWeights;
using qwen4moe::QsaWeights;

namespace {

const std::string kWho = "r4dx::model::Qwen4MoeContainer: ";

// ---- name / size helpers ----------------------------------------------------------------------------------------

std::string LayerPrefix(int64_t i) { return "text.layers." + std::to_string(i) + "."; }

uint64_t SpanOf(const SafetensorsReader& r, const std::string& name) {
  const auto& m = r.Meta(name);
  return m.end - m.begin;
}

int64_t TicketBytes(int64_t N) { return static_cast<int64_t>(core::r4d::GemmTrellisTicketsBytes(static_cast<int>(N))); }

// The on-disk form a linear resolves to: the requested layout, its bf16 twin, or the bare tensor (the three tiers
// of LoadQuantLinearWithFallback, whose rules this mirrors exactly).
struct Tier {
  enum Kind { kLayout, kBf16W, kBare } kind = kLayout;
  Layout layout = Layout::kBf16;
  int bits = 0;   // trellis: the linear's KB
  int group = 0;  // w4a16: QuantLinear::w4a16_group
  bool SameAs(const Tier& o) const {
    return kind == o.kind && layout == o.layout && bits == o.bits && group == o.group;
  }
};

Tier ResolveTier(const SafetensorsReader& r, const LinearLoadMeta& meta, const std::string& base, Layout requested) {
  Tier t;
  requested = Qwen4MoeBodyLayoutFor(r, meta, base, requested);
  if (HasLayout(r, meta, base, requested)) {
    t.kind = Tier::kLayout;
    t.layout = requested;
    if (requested == Layout::kTrellis) t.bits = TrellisFor(meta, base).bits;
    if (requested == Layout::kW4a16) t.group = meta.w4a16.Resolve(base);
    return t;
  }
  if (requested == Layout::kW4a16 && meta.w4a16.groups.Mapped(base)) {
    throw std::runtime_error(kWho + "'" + base + "' is listed in __metadata__.quant.w4a16.groups but '" +
                             meta.w4a16.groups.WszName(base) + "' is missing; not falling back");
  }
  t.layout = Layout::kBf16;
  if (HasLayout(r, meta, base, Layout::kBf16)) {
    t.kind = Tier::kBf16W;
    return t;
  }
  if (r.Has(base)) {
    t.kind = Tier::kBare;
    return t;
  }
  throw std::runtime_error(kWho + "no tensor found for '" + base + "' in any known on-disk form (requested " +
                           LayoutName(requested) + ", bf16, or bare)");
}

struct Bytes {
  int64_t device = 0;   // what the upload allocates (sign vectors widened fp16 -> fp32)
  int64_t tickets = 0;  // this linear's ticket slice (trellis)
};

// Checks `base`'s tensors at tier `t` against [N, K] (container_util's own checks for w4a16 / trellis) and returns
// the device bytes an upload of it allocates.
Bytes LinearBytes(const SafetensorsReader& r, const LinearLoadMeta& meta, const std::string& base, const Tier& t,
                  int64_t N, int64_t K) {
  Bytes b;
  const uint64_t nk = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
  if (t.kind != Tier::kLayout || t.layout == Layout::kBf16) {
    const std::string name = t.kind == Tier::kBare ? base : base + ".bf16.w";
    if (SpanOf(r, name) != nk * 2) {
      throw std::runtime_error(kWho + "tensor '" + name + "' is " + std::to_string(SpanOf(r, name)) +
                               " bytes, a bf16 [" + std::to_string(N) + ", " + std::to_string(K) + "] needs " +
                               std::to_string(nk * 2));
    }
    b.device = static_cast<int64_t>(nk * 2);
    return b;
  }
  if (t.layout == Layout::kW4a16) {
    const std::string wsz = meta.w4a16.groups.WszName(base);
    CheckW4a16Shape(r, base, wsz, N, K, meta.w4a16.KernelGroup(base));
    b.device = static_cast<int64_t>(SpanOf(r, base + ".w4a16.wq") + SpanOf(r, wsz));
    return b;
  }
  if (t.layout == Layout::kMxfp8) {
    CheckMxfp8Shape(r, base, N, K);
    b.device = static_cast<int64_t>(nk + nk / 32);
    return b;
  }
  if (t.layout == Layout::kW8a16) {
    if (!meta.w8a16) throw std::logic_error(kWho + "'" + base + "' sized as w8a16 without quant.w8a16");
    CheckW8a16Shape(r, base, N, K, meta.w8a16->group);
    b.device = static_cast<int64_t>(nk + nk / static_cast<uint64_t>(meta.w8a16->group) * 2);
    return b;
  }
  if (t.layout == Layout::kW4a4) {
    // w4a4: .w4a4.wq uint32[N*K/8] + .w4a4.wsz uint32[N*K/128] + .w4a4.svh fp32[N]; no
    // tickets (the GEMM's tickets are the linear's own arena scratch, ApplyLinear's w4a4 case).
    b.device = static_cast<int64_t>(SpanOf(r, base + ".w4a4.wq") + SpanOf(r, base + ".w4a4.wsz") +
                                    SpanOf(r, base + ".w4a4.svh"));
    return b;
  }
  const TrellisLinearSpec& ts = TrellisFor(meta, base);
  CheckTrellisShape(r, base, ts, N, K, meta.path);
  b.device = static_cast<int64_t>(SpanOf(r, base + ".trellis.w") + 2 * SpanOf(r, base + ".trellis.suh") +
                                  2 * SpanOf(r, base + ".trellis.svh"));
  b.tickets = TicketBytes(N);
  return b;
}

LinearLoadMeta MakeMeta(const SafetensorsReader& reader, const nlohmann::json& metadata, const std::string& path,
                        Layout body, Layout head) {
  LinearLoadMeta meta;
  meta.path = path;
  meta.trellis = ParseTrellisMetadata(metadata, path);
  CheckTrellisChoice(meta.trellis, /*rotated=*/false, body, path);
  meta.w4a16 = CheckQuantGroups(metadata, path, body, head, Layout::kBf16);
  // a mixed body (trellis experts + MXFP8 projections, Qwen4MoeBodyLayoutFor): the MXFP8 block is checked too
  meta.mxfp8 = CheckMxfp8Choice(metadata, path, Qwen4MoeMixedMx(metadata, body) ? Layout::kMxfp8 : body, head);
  if (body == Layout::kW8a16 || head == Layout::kW8a16) {
    meta.w8a16 = CheckW8a16Choice(metadata, path, body, head, Layout::kBf16);
  } else if (Qwen4MoeHasW8(metadata)) {  // --dense-layouts w8a16 next to a trellis / MXFP8 body (Qwen4MoeBodyLayoutFor)
    meta.w8a16 = CheckW8a16Choice(metadata, path, Layout::kW8a16, head, Layout::kBf16);
  }
  CheckW4a16GroupTensors(reader, meta.w4a16.groups, path);
  CheckTrellisTensors(reader, meta.trellis, path);
  return meta;
}

std::string ExpertBase(const std::string& prefix, int64_t e, const char* cls) {
  return prefix + "moe.experts." + std::to_string(e) + "." + cls;
}

// ---- metadata ---------------------------------------------------------------------------------------------------

std::optional<Qwen4MoeNgramRef> ParseNgramRef(const nlohmann::json& metadata, const std::string& path) {
  if (!metadata.contains("ngram_sidecar") || metadata.at("ngram_sidecar").is_null()) return std::nullopt;
  const nlohmann::json& n = metadata.at("ngram_sidecar");
  const std::string who = kWho + path + ": __metadata__.ngram_sidecar ";
  if (!n.is_object()) throw std::runtime_error(who + "is not an object");
  Qwen4MoeNgramRef ref;
  const char* path_key = n.contains("path") ? "path" : (n.contains("file") ? "file" : nullptr);
  if (path_key == nullptr || !n.at(path_key).is_string() || n.at(path_key).get<std::string>().empty()) {
    throw std::runtime_error(who + "has no non-empty string 'path'");
  }
  ref.path = n.at(path_key).get<std::string>();
  if (!n.contains("sha256") || !n.at("sha256").is_string() || n.at("sha256").get<std::string>().size() != 64) {
    throw std::runtime_error(who + "has no 64-character 'sha256'");
  }
  ref.sha256 = n.at("sha256").get<std::string>();
  if (!n.contains("rows") || !n.at("rows").is_number_integer() || n.at("rows").get<int64_t>() <= 0) {
    throw std::runtime_error(who + "has no positive integer 'rows'");
  }
  ref.rows = n.at("rows").get<int64_t>();
  if (n.contains("row_bytes")) {
    if (!n.at("row_bytes").is_number_integer() || n.at("row_bytes").get<int64_t>() <= 0) {
      throw std::runtime_error(who + "'row_bytes' is not a positive integer");
    }
    ref.row_bytes = n.at("row_bytes").get<int64_t>();
  }
  const size_t slash = path.find_last_of("/\\");
  const bool absolute = ref.path.size() > 1 && (ref.path[1] == ':' || ref.path[0] == '/' || ref.path[0] == '\\');
  ref.resolved_path = absolute || slash == std::string::npos ? ref.path : path.substr(0, slash + 1) + ref.path;
  // R4DX_Q4_NGRAM_PATH: read the sidecar from another place (e.g. a faster drive); the sha256 / rows checks still apply
  if (const char* e = std::getenv("R4DX_Q4_NGRAM_PATH"); e != nullptr && *e != '\0') ref.resolved_path = e;
  return ref;
}

// ---- Inspect's table --------------------------------------------------------------------------------------------

struct Problems {
  std::vector<std::string> list;
  template <class Fn>
  void Guard(Fn&& fn) {
    try {
      fn();
    } catch (const std::exception& e) {
      list.push_back(e.what());
    }
  }
};

// A raw tensor of `elems` elements of `elem_bytes` each; returns its device bytes (`device_elem_bytes` per element,
// differing from the disk width for the widened ones).
int64_t Raw(const SafetensorsReader& r, Problems& bad, const std::string& name, int64_t elems, int64_t elem_bytes,
            int64_t device_elem_bytes = 0) {
  if (!r.Has(name)) {
    bad.list.push_back("missing tensor '" + name + "'");
    return 0;
  }
  if (SpanOf(r, name) != static_cast<uint64_t>(elems * elem_bytes)) {
    bad.list.push_back("tensor '" + name + "' is " + std::to_string(SpanOf(r, name)) + " bytes, expected " +
                       std::to_string(elems * elem_bytes) + " (" + std::to_string(elems) + " x " +
                       std::to_string(elem_bytes) + ")");
    return 0;
  }
  return elems * (device_elem_bytes != 0 ? device_elem_bytes : elem_bytes);
}

struct ExpertClassInfo {
  int64_t device = 0, tickets = 0;
  int bits = 0;
};

ExpertClassInfo InspectExpertClass(const SafetensorsReader& r, const LinearLoadMeta& meta, Layout requested,
                                   const Qwen4MoeConfig& c, const std::string& prefix, const char* cls, int64_t N,
                                   int64_t K, Problems& bad) {
  ExpertClassInfo out;
  const bool gate_up = std::strcmp(cls, "gate_up") == 0;
  Tier first;
  for (int64_t e = 0; e < c.num_experts; ++e) {
    const std::string base = ExpertBase(prefix, e, cls);
    const size_t problems_before = bad.list.size();
    bad.Guard([&] {
      const Tier t = ResolveTier(r, meta, base, requested);
      if (e == 0) {
        first = t;
      } else if (!t.SameAs(first)) {
        throw std::runtime_error(kWho + "expert " + std::to_string(e) + " under " + prefix + "class " + cls +
                                 " resolves to a different layout / KB / group than expert 0 (a class must be " +
                                 "uniform per layer: one launch config serves every expert)");
      }
      if (t.kind == Tier::kLayout && t.layout == Layout::kTrellis) {
        const TrellisLinearSpec& ts = TrellisFor(meta, base);
        const bool parts_ok = gate_up ? ts.parts == std::vector<int64_t>{c.moe_intermediate_size, c.moe_intermediate_size}
                                      : ts.parts.empty();
        if (!parts_ok) {
          throw std::runtime_error(kWho + "trellis linear '" + base + "' has " + std::to_string(ts.Parts()) +
                                   " part(s); gate_up needs [" + std::to_string(c.moe_intermediate_size) + ", " +
                                   std::to_string(c.moe_intermediate_size) + "], down a single part");
        }
      }
      const Bytes b = LinearBytes(r, meta, base, t, N, K);
      out.device += b.device;
      out.tickets += b.tickets;
    });
    if (bad.list.size() > problems_before) break;  // one problem per class is enough to refuse the container
  }
  out.bits = first.kind == Tier::kLayout && first.layout == Layout::kTrellis ? first.bits : 0;
  return out;
}

// ---- IQR experts (docs/qwen4moe-iqr.md) -----------------------------------------------------------------------------
// Each expert of a class is iqrmad (`.iqrmad.{codes,rs,cf}`), rotated w8a16 (`.w8a16.{wq,ws}`) or bf16 (`.bf16.w`);
// the non-bf16 ones of a class must share one form.
enum class IqrForm { kMad, kW8, kBf16 };

IqrForm IqrFormOf(const SafetensorsReader& r, const std::string& base) {
  if (r.Has(base + ".iqrmad.codes")) return IqrForm::kMad;
  if (r.Has(base + ".w8a16.wq")) return IqrForm::kW8;
  if (r.Has(base + ".bf16.w")) return IqrForm::kBf16;
  throw std::runtime_error(kWho + "IQR expert '" + base + "' has no iqrmad, w8a16 or bf16 tensors");
}

void CheckIqrSpan(const SafetensorsReader& r, const std::string& name, uint64_t bytes) {
  if (SpanOf(r, name) != bytes) {
    throw std::runtime_error(kWho + "tensor '" + name + "' is " + std::to_string(SpanOf(r, name)) + " bytes, expected " +
                             std::to_string(bytes));
  }
}

// The device bytes of one IQR class (all slots of the main form allocated, plus the bf16 experts), checking sizes.
int64_t InspectIqrClass(const SafetensorsReader& r, const Qwen4MoeConfig& c, const std::string& prefix, const char* cls,
                        int64_t N, int64_t K, Problems& bad) {
  int64_t bytes = 0;
  bad.Guard([&] {
    if (N % 128 != 0 || K % 128 != 0) throw std::runtime_error(kWho + prefix + cls + ": IQR needs N, K % 128 == 0");
    const uint64_t nk = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    std::optional<IqrForm> main;
    int64_t n_bf16 = 0;
    for (int64_t e = 0; e < c.num_experts; ++e) {
      const std::string base = ExpertBase(prefix, e, cls);
      const IqrForm f = IqrFormOf(r, base);
      if (f == IqrForm::kBf16) {
        CheckIqrSpan(r, base + ".bf16.w", nk * 2);
        ++n_bf16;
        continue;
      }
      if (main && *main != f) throw std::runtime_error(kWho + base + ": mixes iqrmad and w8a16 experts in one class");
      main = f;
      if (f == IqrForm::kMad) {
        CheckIqrSpan(r, base + ".iqrmad.codes", nk / 2);
        CheckIqrSpan(r, base + ".iqrmad.rs", static_cast<uint64_t>(N) * 4);
        CheckIqrSpan(r, base + ".iqrmad.cf", static_cast<uint64_t>(K) / 128 * 4);
      } else {
        CheckIqrSpan(r, base + ".w8a16.wq", nk);
        CheckIqrSpan(r, base + ".w8a16.ws", nk / 128 * 2);
      }
    }
    if (!main) throw std::runtime_error(kWho + prefix + cls + ": every expert is bf16");
    const uint64_t per = *main == IqrForm::kMad ? nk / 2 + static_cast<uint64_t>(N) * 4 + static_cast<uint64_t>(K) / 32
                                                : nk + nk / 64;
    bytes = static_cast<int64_t>(per * static_cast<uint64_t>(c.num_experts) + nk * 2 * static_cast<uint64_t>(n_bf16));
  });
  return bytes;
}

std::vector<uint64_t> UploadPtrTable(const std::vector<uint64_t>& host, core::DeviceBuffer<uint64_t>& dst) {
  dst = core::DeviceBuffer<uint64_t>(host.size());
  R4DX_HIP_CHECK(hipMemcpy(dst.data(), host.data(), host.size() * 8, hipMemcpyHostToDevice));
  return host;
}

}  // namespace

// ---- Info --------------------------------------------------------------------------------------------------------

std::vector<int64_t> Qwen4MoeContainerInfo::PerLayerDeviceBytes() const {
  std::vector<int64_t> v;
  v.reserve(layer_bytes.size());
  for (const Qwen4MoeLayerBytes& b : layer_bytes) v.push_back(b.Total());
  return v;
}

int64_t Qwen4MoeContainerInfo::TotalDeviceBytes() const {
  int64_t t = TailDeviceBytes();
  for (const Qwen4MoeLayerBytes& b : layer_bytes) t += b.Total();
  return t;
}

Qwen4MoeSplit ChooseSplit(const std::vector<int64_t>& per_layer_bytes, int64_t head_bytes, int64_t tail_bytes,
                          int64_t cap_bytes) {
  const std::string who = "r4dx::model::ChooseSplit: ";
  const int64_t L = static_cast<int64_t>(per_layer_bytes.size());
  if (L < 2) throw std::invalid_argument(who + "need at least two layers to split, got " + std::to_string(L));
  if (head_bytes < 0 || tail_bytes < 0 || cap_bytes <= 0) {
    throw std::invalid_argument(who + "head_bytes, tail_bytes must be >= 0 and cap_bytes > 0");
  }
  int64_t total = 0;
  for (int64_t b : per_layer_bytes) {
    if (b < 0) throw std::invalid_argument(who + "a layer has negative bytes");
    total += b;
  }
  Qwen4MoeSplit best;
  int64_t best_diff = 0;
  int64_t below = 0;
  for (int64_t k = 1; k < L; ++k) {
    below += per_layer_bytes[static_cast<size_t>(k - 1)];
    const int64_t d0 = head_bytes + below, d1 = tail_bytes + (total - below);
    if (d0 > cap_bytes || d1 > cap_bytes) continue;
    const int64_t diff = d0 > d1 ? d0 - d1 : d1 - d0;
    if (best.k == 0 || diff < best_diff) {
      best = {k, d0, d1};
      best_diff = diff;
    }
  }
  if (best.k == 0) {
    throw std::runtime_error(who + "no layer boundary keeps both cards within " + std::to_string(cap_bytes) +
                             " bytes: " + std::to_string(head_bytes + tail_bytes + total) + " bytes of weights (" +
                             std::to_string(total) + " in " + std::to_string(L) + " layers, head " +
                             std::to_string(head_bytes) + ", tail " + std::to_string(tail_bytes) + ")");
  }
  return best;
}

// ---- Inspect -----------------------------------------------------------------------------------------------------

Qwen4MoeContainerInfo Qwen4MoeContainer::Inspect(const std::string& path, std::optional<Layout> body,
                                                 std::optional<Layout> head) {
  SafetensorsReader reader(Utf8ToWide(path));
  if (!reader.HasMetadata()) throw std::runtime_error(kWho + path + " has no __metadata__");
  const nlohmann::json metadata = nlohmann::json::parse(reader.MetadataJson());
  const std::string who = kWho + path + ": ";
  if (!metadata.is_object()) throw std::runtime_error(who + "__metadata__ is not an object");
  const std::string ma = metadata.value("model_arch", std::string());
  if (ma != "qwen4_moe") {
    throw std::runtime_error(who + "__metadata__.model_arch is '" + ma + "', not qwen4_moe");
  }
  if (!metadata.contains("model_config")) throw std::runtime_error(who + "no __metadata__.model_config");

  Qwen4MoeContainerInfo info;
  info.path = path;
  info.metadata = metadata;
  info.model_id = metadata.value("model_id", std::string());
  info.config_sha256 = metadata.value("config_sha256", std::string());
  info.config = Qwen4MoeConfig::FromJson(metadata.at("model_config"));
  info.model_config = info.config.ToModelConfig();
  info.ngram = ParseNgramRef(metadata, path);
  info.tensor_names.reserve(reader.Tensors().size());
  for (const auto& kv : reader.Tensors()) info.tensor_names.push_back(kv.first);
  std::sort(info.tensor_names.begin(), info.tensor_names.end());

  const Qwen4MoeConfig& c = info.config;
  info.layers_present = c.num_hidden_layers;
  if (metadata.contains("layers_present")) {
    const nlohmann::json& lp = metadata.at("layers_present");
    if (!lp.is_number_integer() || lp.get<int64_t>() < 1 || lp.get<int64_t>() > c.num_hidden_layers) {
      throw std::runtime_error(who + "__metadata__.layers_present is " + lp.dump() + ", want an integer in [1, " +
                               std::to_string(c.num_hidden_layers) + "]");
    }
    info.layers_present = lp.get<int64_t>();
  }
  info.trellis = ParseTrellisMetadata(metadata, path);
  info.has_trellis = info.trellis.has_value();
  const bool auto_w8 = !body && !info.has_trellis && metadata.contains("quant") && metadata.at("quant").is_object() &&
                       metadata.at("quant").contains("w8a16") &&
                       !reader.Has("layers.0.moe.experts.0.gate_up.bf16.w") &&
                       reader.Has("layers.0.moe.experts.0.gate_up.w8a16.wq");
  info.body_layout = body ? *body : (info.has_trellis ? Layout::kTrellis : (auto_w8 ? Layout::kW8a16 : Layout::kBf16));
  info.head_layout = head ? (*head == Layout::kTrellis ? Layout::kW4a16 : *head)
                          : (reader.Has("lm_head.w4a4.wq")    ? Layout::kW4a4
                            : reader.Has("lm_head.w4a16.wq")   ? Layout::kW4a16
                             : reader.Has("lm_head.w8a16.wq") ? Layout::kW8a16  // --lm-head w8a16 (trellis45)
                             : reader.Has("lm_head.mxfp8.wq") ? Layout::kMxfp8  // docs/qwen4moe-fp8.md
                                                              : Layout::kBf16);
  if (metadata.contains("quant") && metadata.at("quant").is_object() && metadata.at("quant").contains("rot128")) {
    // docs/qwen4moe-iqr.md: the container fixes every linear's form; a --layout other than w8a16 cannot be honoured
    const nlohmann::json& rq = metadata.at("quant").at("rot128");
    if (!rq.is_object() || rq.value("version", 0) != 1 || !rq.contains("linears") || !rq.at("linears").is_array()) {
      throw std::runtime_error(who + "__metadata__.quant.rot128 is not a version-1 block with a linears list");
    }
    if ((body && *body != Layout::kW8a16) || (head && *head != Layout::kW8a16)) {
      throw std::runtime_error(who + "an IQR container is read as stored (--layout w8a16 or none), not as " +
                               LayoutName(body ? *body : *head));
    }
    if (metadata.at("quant").contains("iqrmad")) {
      const nlohmann::json& m = metadata.at("quant").at("iqrmad");
      if (m.value("version", 0) != 1 || m.value("bits", 0) != 4 || m.value("state_bits", 0) != 16 ||
          m.value("run_rows", 0) != 128 || m.value("a", int64_t{0}) != 0xB5297B || m.value("b", int64_t{0}) != 0x2545F491) {
        throw std::runtime_error(who + "__metadata__.quant.iqrmad is not the form this runtime decodes (v1, 4 bits, "
                                 "L 16, runs of 128, mad 0xB5297B / 0x2545F491): " + m.dump());
      }
    }
    info.iqr = true;
    for (const auto& n : rq.at("linears")) info.rot128.push_back(n.get<std::string>());
    std::sort(info.rot128.begin(), info.rot128.end());
    info.body_layout = Layout::kW8a16;
    info.head_layout = Layout::kW8a16;
  }
  const LinearLoadMeta meta = MakeMeta(reader, metadata, path, info.body_layout, info.head_layout);

  const int64_t H = c.hidden_size, S = c.hc_count * H, lr = c.hc_lowrank;
  const int64_t I = c.moe_intermediate_size, Si = c.shared_expert_intermediate_size, E = c.num_experts;
  const int64_t key_dim = c.linear_num_key_heads * c.linear_key_head_dim;
  const int64_t value_dim = c.linear_num_value_heads * c.linear_value_head_dim;
  const int64_t conv_dim = 2 * key_dim + value_dim;
  const int64_t qdim = c.num_attention_heads * c.head_dim, kvdim = c.num_key_value_heads * c.head_dim;
  const int64_t idx_rows = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim;

  Problems bad;
  const auto linear = [&](const std::string& base, Layout lay, int64_t N, int64_t K, int64_t* device, int64_t* tickets) {
    bad.Guard([&] {
      const Bytes b = LinearBytes(reader, meta, base, ResolveTier(reader, meta, base, lay), N, K);
      *device += b.device;
      *tickets += b.tickets;
    });
  };
  const auto hc = [&](const std::string& b, bool inject) {
    int64_t n = 0;
    n += Raw(reader, bad, b + "norm", S, 2);
    n += Raw(reader, bad, b + "down", lr * S, 2);
    n += Raw(reader, bad, b + "up", S * lr, 2);
    if (inject) n += Raw(reader, bad, b + "inject", c.hc_count * S, 2);
    return n;
  };

  info.embed_host_bytes = Raw(reader, bad, "text.embed_tokens", c.vocab_size * H, 2);
  info.hc_final_bytes = hc("text.hc_final.", false);
  {
    int64_t tk = 0;
    linear("lm_head", info.head_layout, c.vocab_size, H, &info.lm_head_bytes, &tk);
  }

  info.gate_up_kb.assign(static_cast<size_t>(info.layers_present), 0);
  info.down_kb.assign(static_cast<size_t>(info.layers_present), 0);
  info.layer_bytes.assign(static_cast<size_t>(info.layers_present), Qwen4MoeLayerBytes());
  for (int64_t i = 0; i < info.layers_present; ++i) {
    const std::string b = LayerPrefix(i);
    Qwen4MoeLayerBytes& lb = info.layer_bytes[static_cast<size_t>(i)];
    lb.hc = hc(b + "hc.attn.", true) + hc(b + "hc.mlp.", true);
    if (c.IsQsaLayer(i)) {
      linear(b + "attn.qg", info.body_layout, 2 * qdim, H, &lb.mixer, &lb.tickets);
      linear(b + "attn.k", info.body_layout, kvdim, H, &lb.mixer, &lb.tickets);
      linear(b + "attn.v", info.body_layout, kvdim, H, &lb.mixer, &lb.tickets);
      linear(b + "attn.o", info.body_layout, H, qdim, &lb.mixer, &lb.tickets);
      lb.mixer += Raw(reader, bad, b + "attn.q_norm", c.head_dim, 2);
      lb.mixer += Raw(reader, bad, b + "attn.k_norm", c.head_dim, 2);
      lb.mixer += Raw(reader, bad, b + "attn.k_descale", c.num_key_value_heads, 4);
      lb.mixer += Raw(reader, bad, b + "attn.v_descale", c.num_key_value_heads, 4);
      lb.mixer += Raw(reader, bad, b + "attn.indexer.qk", idx_rows * H, 2);
      lb.mixer += Raw(reader, bad, b + "attn.indexer.q_norm", c.indexer_head_dim, 2);
      lb.mixer += Raw(reader, bad, b + "attn.indexer.k_norm", c.indexer_head_dim, 2);
    } else {
      linear(b + "gdn.in_proj_qkv", info.body_layout, conv_dim, H, &lb.mixer, &lb.tickets);
      linear(b + "gdn.in_proj_z", info.body_layout, value_dim, H, &lb.mixer, &lb.tickets);
      lb.mixer += Raw(reader, bad, b + "gdn.in_proj_a", c.linear_num_value_heads * H, 2);
      lb.mixer += Raw(reader, bad, b + "gdn.in_proj_b", c.linear_num_value_heads * H, 2);
      lb.mixer += Raw(reader, bad, b + "gdn.conv1d_weight", conv_dim * c.linear_conv_kernel_dim, 2);
      lb.mixer += Raw(reader, bad, b + "gdn.A_log", c.linear_num_value_heads, 4);
      lb.mixer += Raw(reader, bad, b + "gdn.dt_bias", c.linear_num_value_heads, 4);
      lb.mixer += Raw(reader, bad, b + "gdn.norm_weight", c.linear_value_head_dim, 2, 4);  // widened to fp32
      linear(b + "gdn.out_proj", info.body_layout, H, value_dim, &lb.mixer, &lb.tickets);
    }
    lb.dense += Raw(reader, bad, b + "moe.router", E * H, 2);
    lb.dense += Raw(reader, bad, b + "moe.shared_gate", H, 2);
    int64_t unused_tk = 0;
    const Layout shared_layout = info.iqr ? Layout::kW8a16 : Layout::kBf16;
    linear(b + "moe.shared.gate", shared_layout, Si, H, &lb.dense, &unused_tk);
    linear(b + "moe.shared.up", shared_layout, Si, H, &lb.dense, &unused_tk);
    linear(b + "moe.shared.down", shared_layout, H, Si, &lb.dense, &unused_tk);
    if (info.iqr) {
      lb.experts = InspectIqrClass(reader, c, b, "gate_up", 2 * I, H, bad) + InspectIqrClass(reader, c, b, "down", H, I, bad);
      if (c.IsPleLayer(i)) {
        lb.ple += Raw(reader, bad, b + "ple.key_proj", S * H, 2);
        lb.ple += Raw(reader, bad, b + "ple.value_proj", H * H, 2);
        lb.ple += Raw(reader, bad, b + "ple.norm_key", S, 2);
        lb.ple += Raw(reader, bad, b + "ple.norm_query", S, 2);
        lb.ple += Raw(reader, bad, b + "ple.norm_conv", S, 2);
        lb.ple += Raw(reader, bad, b + "ple.conv1d", S * c.ple_conv_kernel_size, 2);
      }
      continue;
    }
    const ExpertClassInfo gu = InspectExpertClass(reader, meta, info.body_layout, c, b, "gate_up", 2 * I, H, bad);
    const ExpertClassInfo dn = InspectExpertClass(reader, meta, info.body_layout, c, b, "down", H, I, bad);
    lb.experts = gu.device + dn.device;
    lb.tickets += gu.tickets + dn.tickets;
    info.gate_up_kb[static_cast<size_t>(i)] = gu.bits;
    info.down_kb[static_cast<size_t>(i)] = dn.bits;
    if (c.IsPleLayer(i)) {
      lb.ple += Raw(reader, bad, b + "ple.key_proj", S * H, 2);
      lb.ple += Raw(reader, bad, b + "ple.value_proj", H * H, 2);
      lb.ple += Raw(reader, bad, b + "ple.norm_key", S, 2);
      lb.ple += Raw(reader, bad, b + "ple.norm_query", S, 2);
      lb.ple += Raw(reader, bad, b + "ple.norm_conv", S, 2);
      lb.ple += Raw(reader, bad, b + "ple.conv1d", S * c.ple_conv_kernel_size, 2);
    } else if (reader.Has(b + "ple.key_proj")) {
      bad.list.push_back("layer " + std::to_string(i) + " carries ple.* but is not a PLE layer of the config");
    }
  }
  if (reader.Has("mtp.fc_embedding")) {
    info.has_mtp = true;
    int64_t mtp_b = 0;
    mtp_b += Raw(reader, bad, "mtp.pre_fc_norm_embedding", H, 2);
    mtp_b += Raw(reader, bad, "mtp.pre_fc_norm_hidden", S, 2);
    mtp_b += Raw(reader, bad, "mtp.fc_embedding", H * H, 2);
    mtp_b += Raw(reader, bad, "mtp.fc_hidden", H * H, 2);
    mtp_b += hc("mtp.hc_final.", false);
    const std::string mb = "mtp.layers.0.";
    mtp_b += hc(mb + "hc.attn.", true) + hc(mb + "hc.mlp.", true);
    int64_t mtp_tk = 0;
    linear(mb + "attn.qg", info.body_layout, 2 * qdim, H, &mtp_b, &mtp_tk);
    linear(mb + "attn.k", info.body_layout, kvdim, H, &mtp_b, &mtp_tk);
    linear(mb + "attn.v", info.body_layout, kvdim, H, &mtp_b, &mtp_tk);
    linear(mb + "attn.o", info.body_layout, H, qdim, &mtp_b, &mtp_tk);
    mtp_b += Raw(reader, bad, mb + "attn.q_norm", c.head_dim, 2);
    mtp_b += Raw(reader, bad, mb + "attn.k_norm", c.head_dim, 2);
    mtp_b += Raw(reader, bad, mb + "attn.k_descale", c.num_key_value_heads, 4);
    mtp_b += Raw(reader, bad, mb + "attn.v_descale", c.num_key_value_heads, 4);
    mtp_b += Raw(reader, bad, mb + "attn.indexer.qk", idx_rows * H, 2);
    mtp_b += Raw(reader, bad, mb + "attn.indexer.q_norm", c.indexer_head_dim, 2);
    mtp_b += Raw(reader, bad, mb + "attn.indexer.k_norm", c.indexer_head_dim, 2);
    mtp_b += Raw(reader, bad, mb + "moe.router", E * H, 2);
    mtp_b += Raw(reader, bad, mb + "moe.shared_gate", H, 2);
    int64_t unused_tk = 0;
    linear(mb + "moe.shared.gate", Layout::kBf16, Si, H, &mtp_b, &unused_tk);
    linear(mb + "moe.shared.up", Layout::kBf16, Si, H, &mtp_b, &unused_tk);
    linear(mb + "moe.shared.down", Layout::kBf16, H, Si, &mtp_b, &unused_tk);
    const ExpertClassInfo mgu = InspectExpertClass(reader, meta, info.body_layout, c, mb, "gate_up", 2 * I, H, bad);
    const ExpertClassInfo mdn = InspectExpertClass(reader, meta, info.body_layout, c, mb, "down", H, I, bad);
    mtp_b += mgu.device + mdn.device + mtp_tk + mgu.tickets + mdn.tickets;
    info.mtp_device_bytes = mtp_b;
  }
  if (!bad.list.empty()) {
    std::string msg = who + std::to_string(bad.list.size()) + " problem(s) in the tensor table:";
    for (size_t j = 0; j < bad.list.size() && j < 20; ++j) msg += "\n  - " + bad.list[j];
    if (bad.list.size() > 20) msg += "\n  ... and " + std::to_string(bad.list.size() - 20) + " more";
    throw std::runtime_error(msg);
  }
  return info;
}

// ---- Load --------------------------------------------------------------------------------------------------------

namespace {

struct DeviceScope {
  int prev = -1;
  bool active = false;
  explicit DeviceScope(int dev) {
    if (dev < 0) return;
    R4DX_HIP_CHECK(hipGetDevice(&prev));
    R4DX_HIP_CHECK(hipSetDevice(dev));
    active = true;
  }
  ~DeviceScope() {
    if (active) static_cast<void>(hipSetDevice(prev));
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;
};

void CopyToDevice(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  if (AsyncUploader* u = AsyncUploadScope::Current()) {
    u->UploadFromHost(src, bytes, dst);
    return;
  }
  R4DX_HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

// fp16 bytes -> fp32 into `staging`, then to `dst` (the trellis sign vectors' device form).
void CopyWidenedF16(float* dst, const uint8_t* src, size_t elems, std::vector<float>& staging) {
  staging.resize(elems);
  for (size_t i = 0; i < elems; ++i) {
    uint16_t h;
    std::memcpy(&h, src + 2 * i, 2);
    staging[i] = core::F16ToFloat(h);
  }
  CopyToDevice(dst, staging.data(), elems * sizeof(float));
}

// Single-pass parallel batched streaming for w4a16 gate_up + down experts into VRAM via AsyncUploader.
void LoadLayerExpertsW4a16Fast(const SafetensorsReader& r, const LinearLoadMeta& meta, const Qwen4MoeConfig& c,
                               const std::string& prefix, int64_t gu_N, int64_t gu_K, int64_t dn_N, int64_t dn_K,
                               ExpertClassStorage& gu_store, ExpertClassStorage& dn_store,
                               std::vector<ExpertLinears>& experts, AsyncUploader& uploader) {
  const int64_t E = c.num_experts;
  const std::string gu_base0 = ExpertBase(prefix, 0, "gate_up");
  const std::string dn_base0 = ExpertBase(prefix, 0, "down");
  const Tier gu_first = ResolveTier(r, meta, gu_base0, Layout::kW4a16);
  const Tier dn_first = ResolveTier(r, meta, dn_base0, Layout::kW4a16);

  const size_t gu_wq_per = static_cast<size_t>(gu_N) * static_cast<size_t>(gu_K) / 2;
  const size_t gu_wsz_per = static_cast<size_t>(SpanOf(r, meta.w4a16.groups.WszName(gu_base0)) / 4);
  const size_t gu_wsz_bytes = gu_wsz_per * 4;
  const size_t dn_wq_per = static_cast<size_t>(dn_N) * static_cast<size_t>(dn_K) / 2;
  const size_t dn_wsz_per = static_cast<size_t>(SpanOf(r, meta.w4a16.groups.WszName(dn_base0)) / 4);
  const size_t dn_wsz_bytes = dn_wsz_per * 4;

  gu_store.layout = Layout::kW4a16;
  gu_store.N = gu_N;
  gu_store.K = gu_K;
  gu_store.experts = E;
  gu_store.bits = 0;
  gu_store.w4a16_group = meta.w4a16.KernelGroup(gu_base0);
  gu_store.wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * gu_wq_per);
  gu_store.wsz = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * gu_wsz_per);

  dn_store.layout = Layout::kW4a16;
  dn_store.N = dn_N;
  dn_store.K = dn_K;
  dn_store.experts = E;
  dn_store.bits = 0;
  dn_store.w4a16_group = meta.w4a16.KernelGroup(dn_base0);
  dn_store.wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * dn_wq_per);
  dn_store.wsz = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * dn_wsz_per);

  for (int64_t e = 0; e < E; ++e) {
    const std::string gub = ExpertBase(prefix, e, "gate_up");
    const std::string dnb = ExpertBase(prefix, e, "down");
    const Tier gut = ResolveTier(r, meta, gub, Layout::kW4a16);
    const Tier dnt = ResolveTier(r, meta, dnb, Layout::kW4a16);
    if (!gut.SameAs(gu_first)) {
      throw std::runtime_error(kWho + "expert " + std::to_string(e) + " under " + prefix +
                               "class gate_up resolves to a different layout / KB / group than expert 0");
    }
    if (!dnt.SameAs(dn_first)) {
      throw std::runtime_error(kWho + "expert " + std::to_string(e) + " under " + prefix +
                               "class down resolves to a different layout / KB / group than expert 0");
    }
    CheckW4a16Shape(r, gub, meta.w4a16.groups.WszName(gub), gu_N, gu_K, meta.w4a16.KernelGroup(gub));
    CheckW4a16Shape(r, dnb, meta.w4a16.groups.WszName(dnb), dn_N, dn_K, meta.w4a16.KernelGroup(dnb));

    QuantLinear qg;
    qg.layout = Layout::kW4a16;
    qg.N = gu_N;
    qg.K = gu_K;
    qg.w4a16_group = gut.group;
    qg.wq = core::DeviceBuffer<uint8_t>::View(gu_store.wq.data() + static_cast<size_t>(e) * gu_wq_per, gu_wq_per);
    qg.w4a16_wsz = core::DeviceBuffer<uint32_t>::View(gu_store.wsz.data() + static_cast<size_t>(e) * gu_wsz_per, gu_wsz_per);
    experts[static_cast<size_t>(e)].gate_up = std::move(qg);

    QuantLinear qd;
    qd.layout = Layout::kW4a16;
    qd.N = dn_N;
    qd.K = dn_K;
    qd.w4a16_group = dnt.group;
    qd.wq = core::DeviceBuffer<uint8_t>::View(dn_store.wq.data() + static_cast<size_t>(e) * dn_wq_per, dn_wq_per);
    qd.w4a16_wsz = core::DeviceBuffer<uint32_t>::View(dn_store.wsz.data() + static_cast<size_t>(e) * dn_wsz_per, dn_wsz_per);
    experts[static_cast<size_t>(e)].down = std::move(qd);
  }

  const size_t per_expert = gu_wq_per + gu_wsz_bytes + dn_wq_per + dn_wsz_bytes;
  const int64_t batch_e = std::max<int64_t>(1, std::min<int64_t>(E, static_cast<int64_t>(AsyncUploader::kSlotBytes / per_expert)));
  const hipStream_t s = uploader.Stream();

  for (int64_t e0 = 0; e0 < E; e0 += batch_e) {
    const int64_t n = std::min(batch_e, E - e0);
    uint8_t* slot = nullptr;
    size_t cap = 0;
    const int slot_idx = uploader.AcquireFullSlot(&slot, &cap);
    uint8_t* const p_gu_wq = slot;
    uint8_t* const p_gu_wsz = p_gu_wq + static_cast<size_t>(n) * gu_wq_per;
    uint8_t* const p_dn_wq = p_gu_wsz + static_cast<size_t>(n) * gu_wsz_bytes;
    uint8_t* const p_dn_wsz = p_dn_wq + static_cast<size_t>(n) * dn_wq_per;

    const uint64_t base_off = r.FileOffset(ExpertBase(prefix, e0, "gate_up") + ".w4a16.wq");
    bool contiguous = true;
    for (int64_t j = 0; j < n; ++j) {
      const uint64_t exp_off = base_off + static_cast<uint64_t>(j) * per_expert;
      const std::string gub = ExpertBase(prefix, e0 + j, "gate_up");
      const std::string dnb = ExpertBase(prefix, e0 + j, "down");
      if (r.FileOffset(gub + ".w4a16.wq") != exp_off ||
          r.FileOffset(meta.w4a16.groups.WszName(gub)) != exp_off + gu_wq_per ||
          r.FileOffset(dnb + ".w4a16.wq") != exp_off + gu_wq_per + gu_wsz_bytes ||
          r.FileOffset(meta.w4a16.groups.WszName(dnb)) != exp_off + gu_wq_per + gu_wsz_bytes + dn_wq_per) {
        contiguous = false;
        break;
      }
    }

    if (contiguous) {
      const int64_t n_parts = std::min<int64_t>(uploader.NumWorkers(), n);
      uploader.ParallelFor(n_parts, [&](int wid, int64_t p) {
        const int64_t j0 = (n * p) / n_parts;
        const int64_t j1 = (n * (p + 1)) / n_parts;
        const int64_t cnt = j1 - j0;
        if (cnt <= 0) return;
        std::vector<uint8_t>& scratch = uploader.WorkerScratch(wid);
        const size_t total_bytes = static_cast<size_t>(cnt) * per_expert;
        if (scratch.size() < total_bytes) scratch.resize(total_bytes);
        uploader.ReadFileWorker(wid, r.Path(), base_off + static_cast<uint64_t>(j0) * per_expert, total_bytes,
                                scratch.data());
        for (int64_t k = 0; k < cnt; ++k) {
          const int64_t j = j0 + k;
          const uint8_t* src = scratch.data() + static_cast<size_t>(k) * per_expert;
          std::memcpy(p_gu_wq + static_cast<size_t>(j) * gu_wq_per, src, gu_wq_per);
          std::memcpy(p_gu_wsz + static_cast<size_t>(j) * gu_wsz_bytes, src + gu_wq_per, gu_wsz_bytes);
          std::memcpy(p_dn_wq + static_cast<size_t>(j) * dn_wq_per, src + gu_wq_per + gu_wsz_bytes, dn_wq_per);
          std::memcpy(p_dn_wsz + static_cast<size_t>(j) * dn_wsz_bytes, src + gu_wq_per + gu_wsz_bytes + dn_wq_per,
                      dn_wsz_bytes);
        }
      });
    } else {
      uploader.ParallelFor(n, [&](int wid, int64_t j) {
        const std::string gub = ExpertBase(prefix, e0 + j, "gate_up");
        const std::string dnb = ExpertBase(prefix, e0 + j, "down");
        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(gub + ".w4a16.wq"), gu_wq_per,
                                p_gu_wq + static_cast<size_t>(j) * gu_wq_per);
        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(meta.w4a16.groups.WszName(gub)), gu_wsz_bytes,
                                p_gu_wsz + static_cast<size_t>(j) * gu_wsz_bytes);
        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(dnb + ".w4a16.wq"), dn_wq_per,
                                p_dn_wq + static_cast<size_t>(j) * dn_wq_per);
        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(meta.w4a16.groups.WszName(dnb)), dn_wsz_bytes,
                                p_dn_wsz + static_cast<size_t>(j) * dn_wsz_bytes);
      });
    }

    R4DX_HIP_CHECK(hipMemcpyAsync(gu_store.wq.data() + static_cast<size_t>(e0) * gu_wq_per, p_gu_wq,
                                  static_cast<size_t>(n) * gu_wq_per, hipMemcpyHostToDevice, s));
    R4DX_HIP_CHECK(hipMemcpyAsync(gu_store.wsz.data() + static_cast<size_t>(e0) * gu_wsz_per, p_gu_wsz,
                                  static_cast<size_t>(n) * gu_wsz_bytes, hipMemcpyHostToDevice, s));
    R4DX_HIP_CHECK(hipMemcpyAsync(dn_store.wq.data() + static_cast<size_t>(e0) * dn_wq_per, p_dn_wq,
                                  static_cast<size_t>(n) * dn_wq_per, hipMemcpyHostToDevice, s));
    R4DX_HIP_CHECK(hipMemcpyAsync(dn_store.wsz.data() + static_cast<size_t>(e0) * dn_wsz_per, p_dn_wsz,
                                  static_cast<size_t>(n) * dn_wsz_bytes, hipMemcpyHostToDevice, s));
    uploader.CommitFullSlot(slot_idx);
  }
}

// One (layer, class) of routed experts: ONE buffer per tensor kind holding all `E` experts back to back, and
// per-expert QuantLinear views into it (plan 4.11 item 5). `member` selects gate_up / down of ExpertLinears.
void LoadExpertClass(const SafetensorsReader& r, const LinearLoadMeta& meta, Layout requested, const Qwen4MoeConfig& c,
                     const std::string& prefix, const char* cls, int64_t N, int64_t K, ExpertClassStorage& st,
                     std::vector<ExpertLinears>& experts, QuantLinear ExpertLinears::*member, int* fallbacks) {
  const int64_t E = c.num_experts;
  const Tier first = ResolveTier(r, meta, ExpertBase(prefix, 0, cls), requested);
  st.layout = first.layout;
  st.N = N;
  st.K = K;
  st.experts = E;
  st.bits = first.layout == Layout::kTrellis ? first.bits : 0;
  const size_t nk = static_cast<size_t>(N) * static_cast<size_t>(K);
  std::vector<float> staging;

  const auto base_of = [&](int64_t e) { return ExpertBase(prefix, e, cls); };
  const auto tier_of = [&](int64_t e) {
    const Tier t = ResolveTier(r, meta, base_of(e), requested);
    if (!t.SameAs(first)) {
      throw std::runtime_error(kWho + "expert " + std::to_string(e) + " under " + prefix + "class " + cls +
                               " resolves to a different layout / KB / group than expert 0");
    }
    if (t.kind != Tier::kLayout && fallbacks != nullptr) ++*fallbacks;
    return t;
  };

  if (AsyncUploader* u = AsyncUploadScope::Current(); u != nullptr && first.layout == Layout::kBf16) {
    st.bf16_w = core::DeviceBuffer<uint16_t>(static_cast<size_t>(E) * nk);
    for (int64_t e = 0; e < E; ++e) {
      const Tier t = tier_of(e);
      const std::string name = t.kind == Tier::kBare ? base_of(e) : base_of(e) + ".bf16.w";
      static_cast<void>(LinearBytes(r, meta, base_of(e), t, N, K));
      uint16_t* dst = st.bf16_w.data() + static_cast<size_t>(e) * nk;
      u->UploadFromFile(r.Path(), r.FileOffset(name), nk * 2, dst);
      QuantLinear q;
      q.layout = Layout::kBf16;
      q.N = N;
      q.K = K;
      q.bf16_w = core::DeviceBuffer<uint16_t>::View(dst, nk);
      experts[static_cast<size_t>(e)].*member = std::move(q);
    }
    return;
  }
  switch (first.layout) {
    case Layout::kBf16: {
      st.bf16_w = core::DeviceBuffer<uint16_t>(static_cast<size_t>(E) * nk);
      for (int64_t e = 0; e < E; ++e) {
        const Tier t = tier_of(e);
        const std::string name = t.kind == Tier::kBare ? base_of(e) : base_of(e) + ".bf16.w";
        static_cast<void>(LinearBytes(r, meta, base_of(e), t, N, K));  // checks the tensor's size
        uint16_t* dst = st.bf16_w.data() + static_cast<size_t>(e) * nk;
        CopyToDevice(dst, r.Data(name), nk * 2);
        QuantLinear q;
        q.layout = Layout::kBf16;
        q.N = N;
        q.K = K;
        q.bf16_w = core::DeviceBuffer<uint16_t>::View(dst, nk);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      break;
    }
    case Layout::kW4a16: {
      const std::string wsz0 = meta.w4a16.groups.WszName(base_of(0));
      const size_t wq_per = nk / 2;
      const size_t wsz_per = static_cast<size_t>(SpanOf(r, wsz0) / 4);
      st.w4a16_group = meta.w4a16.KernelGroup(base_of(0));
      st.wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * wq_per);
      st.wsz = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * wsz_per);
      for (int64_t e = 0; e < E; ++e) {
        const Tier t = tier_of(e);
        const std::string base = base_of(e);
        const std::string wsz = meta.w4a16.groups.WszName(base);
        CheckW4a16Shape(r, base, wsz, N, K, meta.w4a16.KernelGroup(base));
        uint8_t* dq = st.wq.data() + static_cast<size_t>(e) * wq_per;
        uint32_t* ds = st.wsz.data() + static_cast<size_t>(e) * wsz_per;
        CopyToDevice(dq, r.Data(base + ".w4a16.wq"), wq_per);
        CopyToDevice(ds, r.Data(wsz), wsz_per * 4);
        QuantLinear q;
        q.layout = Layout::kW4a16;
        q.N = N;
        q.K = K;
        q.w4a16_group = t.group;
        q.wq = core::DeviceBuffer<uint8_t>::View(dq, wq_per);
        q.w4a16_wsz = core::DeviceBuffer<uint32_t>::View(ds, wsz_per);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      break;
    }
    case Layout::kW8a16: {
      if (!meta.w8a16) {
        throw std::runtime_error(kWho + prefix + "class " + cls + ": w8a16 experts without __metadata__.quant.w8a16");
      }
      const int group = meta.w8a16->group;
      st.w8a16_group = group;
      const size_t wq_per = nk, ws_per = nk / static_cast<size_t>(group);
      st.w8_wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * wq_per);
      st.w8_ws = core::DeviceBuffer<uint16_t>(static_cast<size_t>(E) * ws_per);
      std::vector<uint64_t> hq(static_cast<size_t>(E)), hs(static_cast<size_t>(E));
      for (int64_t e = 0; e < E; ++e) {
        tier_of(e);
        const std::string base = base_of(e);
        CheckW8a16Shape(r, base, N, K, group);
        uint8_t* dq = st.w8_wq.data() + static_cast<size_t>(e) * wq_per;
        uint16_t* ds = st.w8_ws.data() + static_cast<size_t>(e) * ws_per;
        CopyToDevice(dq, r.Data(base + ".w8a16.wq"), wq_per);
        CopyToDevice(ds, r.Data(base + ".w8a16.ws"), ws_per * 2);
        hq[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(dq);
        hs[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(ds);
        QuantLinear q;
        q.layout = Layout::kW8a16;
        q.N = N;
        q.K = K;
        q.w8a16_group = group;
        q.w8_wq = core::DeviceBuffer<uint8_t>::View(dq, wq_per);
        q.w8_ws = core::DeviceBuffer<uint16_t>::View(ds, ws_per);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      st.w8_wq_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      st.w8_ws_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      R4DX_HIP_CHECK(hipMemcpy(st.w8_wq_ptrs.data(), hq.data(), hq.size() * 8, hipMemcpyHostToDevice));
      R4DX_HIP_CHECK(hipMemcpy(st.w8_ws_ptrs.data(), hs.data(), hs.size() * 8, hipMemcpyHostToDevice));
      break;
    }
    case Layout::kMxfp8: {
      // docs/qwen4moe-fp8.md: all E experts back to back, plus the [E] pointer tables the grouped MXFP8 MoE kernels
      // (mxfp8_gemm.h r4dx_gemm_mxfp8_moe_decode / _prefill_mb) index by expert id.
      const size_t wq_per = nk, ws_per = nk / 32;
      st.mx_wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * wq_per);
      st.mx_ws = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * ws_per);
      std::vector<uint64_t> hq(static_cast<size_t>(E)), hs(static_cast<size_t>(E));
      for (int64_t e = 0; e < E; ++e) {
        tier_of(e);
        const std::string base = base_of(e);
        CheckMxfp8Shape(r, base, N, K);
        uint8_t* dq = st.mx_wq.data() + static_cast<size_t>(e) * wq_per;
        uint8_t* ds = st.mx_ws.data() + static_cast<size_t>(e) * ws_per;
        CopyToDevice(dq, r.Data(base + r4dx_convert::mxfp8::kWqSuffix), wq_per);
        CopyToDevice(ds, r.Data(base + r4dx_convert::mxfp8::kWsSuffix), ws_per);
        hq[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(dq);
        hs[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(ds);
        QuantLinear q;
        q.layout = Layout::kMxfp8;
        q.N = N;
        q.K = K;
        q.mx_wq = core::DeviceBuffer<uint8_t>::View(dq, wq_per);
        q.mx_ws = core::DeviceBuffer<uint8_t>::View(ds, ws_per);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      st.mx_wq_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      st.mx_ws_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      R4DX_HIP_CHECK(hipMemcpy(st.mx_wq_ptrs.data(), hq.data(), hq.size() * 8, hipMemcpyHostToDevice));
      R4DX_HIP_CHECK(hipMemcpy(st.mx_ws_ptrs.data(), hs.data(), hs.size() * 8, hipMemcpyHostToDevice));
      break;
    }
    case Layout::kW4a4: {
      // w4a4: .w4a4.wq uint32[N*K/8] (the iu4 fragment-map nibbles) and .w4a4.wsz
      // uint32[N*K/128] (group-128 f16 scale | f16(zp-8) << 16), all E experts back to back; the
      // per-expert QuantLinear views are what the decode kernel's wq / wsz arguments take.
      const size_t wq_per = nk / 8;
      const size_t wsz_per = nk / 128;
      st.w4a4_wq = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * wq_per);
      st.w4a4_wsz = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * wsz_per);
      st.w4a4_svh = core::DeviceBuffer<float>(static_cast<size_t>(E) * static_cast<size_t>(N));
      for (int64_t e = 0; e < E; ++e) {
        tier_of(e);
        const std::string base = base_of(e);
        const uint64_t wq_bytes = r.Meta(base + ".w4a4.wq").end - r.Meta(base + ".w4a4.wq").begin;
        if (wq_bytes != wq_per * 4) {
          throw std::runtime_error(kWho + "'" + base + ".w4a4.wq' is " + std::to_string(wq_bytes) +
                                   " bytes, expected " + std::to_string(wq_per * 4) + "'");
        }
        const uint64_t wsz_bytes = r.Meta(base + ".w4a4.wsz").end - r.Meta(base + ".w4a4.wsz").begin;
        if (wsz_bytes != wsz_per * 4) {
          throw std::runtime_error(kWho + "'" + base + ".w4a4.wsz' is " + std::to_string(wsz_bytes) +
                                   " bytes, expected " + std::to_string(wsz_per * 4) + "'");
        }
        const uint64_t svh_bytes = r.Meta(base + ".w4a4.svh").end - r.Meta(base + ".w4a4.svh").begin;
        if (svh_bytes != static_cast<uint64_t>(N) * 4) {
          throw std::runtime_error(kWho + "'" + base + ".w4a4.svh' is " + std::to_string(svh_bytes) +
                                   " bytes, expected " + std::to_string(static_cast<uint64_t>(N) * 4) + "'");
        }
        uint32_t* dq = st.w4a4_wq.data() + static_cast<size_t>(e) * wq_per;
        uint32_t* ds = st.w4a4_wsz.data() + static_cast<size_t>(e) * wsz_per;
        float* dv = st.w4a4_svh.data() + static_cast<size_t>(e) * static_cast<size_t>(N);
        CopyToDevice(dq, r.Data(base + ".w4a4.wq"), wq_per * 4);
        CopyToDevice(ds, r.Data(base + ".w4a4.wsz"), wsz_per * 4);
        CopyToDevice(dv, r.Data(base + ".w4a4.svh"), static_cast<size_t>(N) * 4);
        QuantLinear q;
        q.layout = Layout::kW4a4;
        q.N = N;
        q.K = K;
        q.w4a4_wq = core::DeviceBuffer<uint32_t>::View(dq, wq_per);
        q.w4a4_wsz = core::DeviceBuffer<uint32_t>::View(ds, wsz_per);
        q.w4a4_svh = core::DeviceBuffer<float>::View(dv, static_cast<size_t>(N));
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      break;
    }
    case Layout::kTrellis: {
      const TrellisLinearSpec& ts0 = TrellisFor(meta, base_of(0));
      const size_t parts = static_cast<size_t>(ts0.Parts());
      const size_t w_per = nk * static_cast<size_t>(first.bits) / 32;
      const size_t suh_per = parts * static_cast<size_t>(K), svh_per = static_cast<size_t>(N);
      st.trellis_w = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * w_per);
      st.trellis_suh = core::DeviceBuffer<float>(static_cast<size_t>(E) * suh_per);
      st.trellis_svh = core::DeviceBuffer<float>(static_cast<size_t>(E) * svh_per);
      for (int64_t e = 0; e < E; ++e) {
        tier_of(e);
        const std::string base = base_of(e);
        const TrellisLinearSpec& ts = TrellisFor(meta, base);
        CheckTrellisShape(r, base, ts, N, K, meta.path);
        if (ts.Parts() != ts0.Parts() || ts.parts != ts0.parts) {
          throw std::runtime_error(kWho + "trellis linear '" + base + "' has other parts than expert 0 of its class");
        }
        uint32_t* dw = st.trellis_w.data() + static_cast<size_t>(e) * w_per;
        float* dsuh = st.trellis_suh.data() + static_cast<size_t>(e) * suh_per;
        float* dsvh = st.trellis_svh.data() + static_cast<size_t>(e) * svh_per;
        CopyToDevice(dw, r.Data(base + ".trellis.w"), w_per * 4);
        CopyWidenedF16(dsuh, r.Data(base + ".trellis.suh"), suh_per, staging);
        CopyWidenedF16(dsvh, r.Data(base + ".trellis.svh"), svh_per, staging);
        QuantLinear q;
        q.layout = Layout::kTrellis;
        q.N = N;
        q.K = K;
        SetTrellisFields(q, ts);
        q.trellis_part_n[0] = ts.parts.empty() ? N : ts.parts[0];
        q.trellis_part_n[1] = ts.parts.empty() ? 0 : ts.parts[1];
        q.trellis_w = core::DeviceBuffer<uint32_t>::View(dw, w_per);
        q.trellis_suh = core::DeviceBuffer<float>::View(dsuh, suh_per);
        q.trellis_svh = core::DeviceBuffer<float>::View(dsvh, svh_per);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      break;
    }
  }
}

// docs/qwen4moe-iqr.md: one IQR (layer, class). The main form's buffers hold all E slots (an outlier's slot is unused,
// its pointer 0); the bf16 experts are packed back to back. Sizes were checked by InspectIqrClass.
void LoadIqrExpertClass(const SafetensorsReader& r, const Qwen4MoeConfig& c, const std::string& prefix, const char* cls,
                        int64_t N, int64_t K, ExpertClassStorage& st, std::vector<ExpertLinears>& experts,
                        QuantLinear ExpertLinears::*member) {
  const int64_t E = c.num_experts;
  const size_t nk = static_cast<size_t>(N) * static_cast<size_t>(K);
  st.N = N;
  st.K = K;
  st.experts = E;
  st.layout = Layout::kBf16;
  std::vector<IqrForm> forms(static_cast<size_t>(E));
  for (int64_t e = 0; e < E; ++e) {
    forms[static_cast<size_t>(e)] = IqrFormOf(r, ExpertBase(prefix, e, cls));
    if (forms[static_cast<size_t>(e)] == IqrForm::kBf16) ++st.iqr_n_bf16;
  }
  const IqrForm main = *std::find_if(forms.begin(), forms.end(), [](IqrForm f) { return f != IqrForm::kBf16; });
  st.iqr = main == IqrForm::kMad ? ExpertClassStorage::Iqr::kMad : ExpertClassStorage::Iqr::kW8;
  const size_t codes_per = nk / 8, rs_per = static_cast<size_t>(N), cf_per = static_cast<size_t>(K) / 128;
  const size_t wq_per = nk, ws_per = nk / 128;
  if (main == IqrForm::kMad) {
    st.iqr_codes = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * codes_per);
    st.iqr_rs = core::DeviceBuffer<float>(static_cast<size_t>(E) * rs_per);
    st.iqr_cf = core::DeviceBuffer<float>(static_cast<size_t>(E) * cf_per);
  } else {
    st.iqr_w8_wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * wq_per);
    st.iqr_w8_ws = core::DeviceBuffer<uint16_t>(static_cast<size_t>(E) * ws_per);
  }
  if (st.iqr_n_bf16 > 0) st.iqr_bf16 = core::DeviceBuffer<uint16_t>(static_cast<size_t>(st.iqr_n_bf16) * nk);
  std::vector<uint64_t> pc(static_cast<size_t>(E), 0), pr(pc), pf(pc), pq(pc), ps(pc), pb(pc);
  int64_t nb = 0;
  for (int64_t e = 0; e < E; ++e) {
    const std::string base = ExpertBase(prefix, e, cls);
    const size_t es = static_cast<size_t>(e);
    QuantLinear q;
    q.N = N;
    q.K = K;
    if (forms[es] == IqrForm::kBf16) {
      uint16_t* dst = st.iqr_bf16.data() + static_cast<size_t>(nb++) * nk;
      CopyToDevice(dst, r.Data(base + ".bf16.w"), nk * 2);
      pb[es] = reinterpret_cast<uint64_t>(dst);
      q.layout = Layout::kBf16;
      q.bf16_w = core::DeviceBuffer<uint16_t>::View(dst, nk);
    } else if (forms[es] == IqrForm::kMad) {
      uint32_t* dc = st.iqr_codes.data() + es * codes_per;
      float* dr = st.iqr_rs.data() + es * rs_per;
      float* df = st.iqr_cf.data() + es * cf_per;
      CopyToDevice(dc, r.Data(base + ".iqrmad.codes"), codes_per * 4);
      CopyToDevice(dr, r.Data(base + ".iqrmad.rs"), rs_per * 4);
      CopyToDevice(df, r.Data(base + ".iqrmad.cf"), cf_per * 4);
      pc[es] = reinterpret_cast<uint64_t>(dc);
      pr[es] = reinterpret_cast<uint64_t>(dr);
      pf[es] = reinterpret_cast<uint64_t>(df);
      q.layout = Layout::kBf16;  // no per-expert GEMM form: only the grouped IQR kernels read it
    } else {
      uint8_t* dq = st.iqr_w8_wq.data() + es * wq_per;
      uint16_t* dw = st.iqr_w8_ws.data() + es * ws_per;
      CopyToDevice(dq, r.Data(base + ".w8a16.wq"), wq_per);
      CopyToDevice(dw, r.Data(base + ".w8a16.ws"), ws_per * 2);
      pq[es] = reinterpret_cast<uint64_t>(dq);
      ps[es] = reinterpret_cast<uint64_t>(dw);
      q.layout = Layout::kW8a16;
      q.w8a16_group = 128;
      q.rot128 = true;
      q.w8_wq = core::DeviceBuffer<uint8_t>::View(dq, wq_per);
      q.w8_ws = core::DeviceBuffer<uint16_t>::View(dw, ws_per);
    }
    experts[es].*member = std::move(q);
  }
  if (main == IqrForm::kMad) {
    UploadPtrTable(pc, st.iqr_codes_ptrs);
    UploadPtrTable(pr, st.iqr_rs_ptrs);
    UploadPtrTable(pf, st.iqr_cf_ptrs);
  } else {
    UploadPtrTable(pq, st.iqr_w8_wq_ptrs);
    UploadPtrTable(ps, st.iqr_w8_ws_ptrs);
  }
  UploadPtrTable(pb, st.iqr_bf16_ptrs);
}

}  // namespace

Qwen4MoeContainer Qwen4MoeContainer::Load(const std::string& path, const Qwen4MoeLoadOptions& o) {
  if (o.tp_world > 1) return LoadShard(path, o);
  struct TransportScope {
    std::optional<AsyncUploadScope> async_scope;
    std::optional<core::DirectLoadScope> direct_scope;
    TransportScope() {
      if (FastLoadEnabled()) async_scope.emplace();
      else direct_scope.emplace();
    }
  } transport_scope;
  Qwen4MoeContainer c;
  c.info_ = o.pre_inspected != nullptr ? *o.pre_inspected : Inspect(path, o.layout, o.lm_head_layout);
  c.local_config_ = c.info_.config;
  const Qwen4MoeConfig& cfg = c.info_.config;
  const int64_t last = o.layer_last < 0 ? c.info_.layers_present : o.layer_last;
  if (o.layer_first < 0 || o.layer_first > last || last > c.info_.layers_present) {
    const bool prefix = c.info_.layers_present < cfg.num_hidden_layers;
    throw std::invalid_argument(kWho + "layer range [" + std::to_string(o.layer_first) + ", " + std::to_string(last) +
                                ") is outside the " + std::to_string(c.info_.layers_present) + " layers " +
                                (prefix ? "present in the prefix container (config: " + std::to_string(cfg.num_hidden_layers) +
                                              ") "
                                        : std::string("of ")) +
                                path);
  }
  DeviceScope scope(o.device);
  R4DX_HIP_CHECK(hipGetDevice(&c.device_));

  SafetensorsReader reader(Utf8ToWide(path));
  const LinearLoadMeta meta = MakeMeta(reader, c.info_.metadata, path, c.info_.body_layout, c.info_.head_layout);
  if (meta.w4a16.check_default_per_linear) LogW4a16Groups(meta.w4a16.groups, path);
  const Layout body = c.info_.body_layout;
  int fallbacks = 0;
  const auto rot = [&](QuantLinear q, const std::string& base) {
    q.rot128 = std::binary_search(c.info_.rot128.begin(), c.info_.rot128.end(), base);
    return q;
  };
  const auto linear = [&](const std::string& base, int64_t N, int64_t K) {
    return rot(LoadQuantLinearWithFallback(reader, meta, base, Qwen4MoeBodyLayoutFor(reader, meta, base, body), N, K, &fallbacks),
               base);
  };
  const auto raw_u16 = [&](const std::string& name) { return UploadRawU16(reader, name); };
  const auto load_hc = [&](const std::string& b, bool inject) {
    HcWeights h;
    h.norm = raw_u16(b + "norm");
    h.down = raw_u16(b + "down");
    h.up = raw_u16(b + "up");
    if (inject) h.inject = raw_u16(b + "inject");
    return h;
  };

  const int64_t H = cfg.hidden_size, I = cfg.moe_intermediate_size, Si = cfg.shared_expert_intermediate_size;
  const int64_t key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
  const int64_t value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
  const int64_t conv_dim = 2 * key_dim + value_dim;
  const int64_t qdim = cfg.num_attention_heads * cfg.head_dim, kvdim = cfg.num_key_value_heads * cfg.head_dim;

  const auto load_layer = [&](const std::string& b, bool is_qsa, bool has_ple) {
    qwen4moe::LayerWeights lw;
    lw.qsa = is_qsa;
    lw.hc_attn = load_hc(b + "hc.attn.", true);
    lw.hc_mlp = load_hc(b + "hc.mlp.", true);
    if (lw.qsa) {
      QsaWeights a;
      a.qg = linear(b + "attn.qg", 2 * qdim, H);
      a.k = linear(b + "attn.k", kvdim, H);
      a.v = linear(b + "attn.v", kvdim, H);
      a.o = linear(b + "attn.o", H, qdim);
      a.q_norm = raw_u16(b + "attn.q_norm");
      a.k_norm = raw_u16(b + "attn.k_norm");
      a.k_descale = UploadRawF32(reader, b + "attn.k_descale");
      a.v_descale = UploadRawF32(reader, b + "attn.v_descale");
      a.indexer_qk = raw_u16(b + "attn.indexer.qk");
      a.indexer_q_norm = raw_u16(b + "attn.indexer.q_norm");
      a.indexer_k_norm = raw_u16(b + "attn.indexer.k_norm");
      lw.attn = std::move(a);
    } else {
      qwen4moe::GdnWeights g;
      g.in_proj_qkv = linear(b + "gdn.in_proj_qkv", conv_dim, H);
      g.in_proj_z = linear(b + "gdn.in_proj_z", value_dim, H);
      g.in_proj_a = raw_u16(b + "gdn.in_proj_a");
      g.in_proj_b = raw_u16(b + "gdn.in_proj_b");
      g.conv1d_weight = raw_u16(b + "gdn.conv1d_weight");
      g.A_log = UploadRawF32(reader, b + "gdn.A_log");
      g.dt_bias = UploadRawF32(reader, b + "gdn.dt_bias");
      g.norm_weight = UploadWidenedF32(reader, b + "gdn.norm_weight");
      g.out_proj = linear(b + "gdn.out_proj", H, value_dim);
      lw.gdn = std::move(g);
    }
    MoeWeights& m = lw.moe;
    m.router = raw_u16(b + "moe.router");
    m.shared_gate = raw_u16(b + "moe.shared_gate");
    const Layout shared_layout = c.info_.iqr ? Layout::kW8a16 : Layout::kBf16;
    m.shared.gate = rot(LoadQuantLinearWithFallback(reader, meta, b + "moe.shared.gate", Qwen4MoeBodyLayoutFor(reader, meta, b + "moe.shared.gate", shared_layout), Si, H, &fallbacks),
                        b + "moe.shared.gate");
    m.shared.up = rot(LoadQuantLinearWithFallback(reader, meta, b + "moe.shared.up", Qwen4MoeBodyLayoutFor(reader, meta, b + "moe.shared.up", shared_layout), Si, H, &fallbacks),
                      b + "moe.shared.up");
    m.shared.down = rot(LoadQuantLinearWithFallback(reader, meta, b + "moe.shared.down", Qwen4MoeBodyLayoutFor(reader, meta, b + "moe.shared.down", shared_layout), H, Si, &fallbacks),
                        b + "moe.shared.down");
    m.experts.resize(static_cast<size_t>(cfg.num_experts));
    if (c.info_.iqr) {
      LoadIqrExpertClass(reader, cfg, b, "gate_up", 2 * I, H, m.gate_up_store, m.experts, &ExpertLinears::gate_up);
      LoadIqrExpertClass(reader, cfg, b, "down", H, I, m.down_store, m.experts, &ExpertLinears::down);
      if (has_ple) {
        PleWeights p;
        p.key_proj = raw_u16(b + "ple.key_proj");
        p.value_proj = raw_u16(b + "ple.value_proj");
        p.norm_key = raw_u16(b + "ple.norm_key");
        p.norm_query = raw_u16(b + "ple.norm_query");
        p.norm_conv = raw_u16(b + "ple.norm_conv");
        p.conv1d = raw_u16(b + "ple.conv1d");
        lw.ple = std::move(p);
      }
      return lw;
    }
    AsyncUploader* uploader = AsyncUploadScope::Current();
    const bool fast_w4 = uploader != nullptr && body == Layout::kW4a16 &&
                         HasLayout(reader, meta, ExpertBase(b, 0, "gate_up"), Layout::kW4a16) &&
                         HasLayout(reader, meta, ExpertBase(b, 0, "down"), Layout::kW4a16);
    if (fast_w4) {
      LoadLayerExpertsW4a16Fast(reader, meta, cfg, b, 2 * I, H, H, I, m.gate_up_store, m.down_store, m.experts,
                                *uploader);
    } else {
      LoadExpertClass(reader, meta, body, cfg, b, "gate_up", 2 * I, H, m.gate_up_store, m.experts,
                      &ExpertLinears::gate_up, &fallbacks);
      LoadExpertClass(reader, meta, body, cfg, b, "down", H, I, m.down_store, m.experts, &ExpertLinears::down,
                      &fallbacks);
    }
    if (has_ple) {
      PleWeights p;
      p.key_proj = raw_u16(b + "ple.key_proj");
      p.value_proj = raw_u16(b + "ple.value_proj");
      p.norm_key = raw_u16(b + "ple.norm_key");
      p.norm_query = raw_u16(b + "ple.norm_query");
      p.norm_conv = raw_u16(b + "ple.norm_conv");
      p.conv1d = raw_u16(b + "ple.conv1d");
      lw.ple = std::move(p);
    }
    return lw;
  };

  c.first_layer_ = o.layer_first;
  c.layers_.reserve(static_cast<size_t>(last - o.layer_first));
  for (int64_t i = o.layer_first; i < last; ++i) {
    c.layers_.push_back(load_layer(LayerPrefix(i), cfg.IsQsaLayer(i), cfg.IsPleLayer(i)));
  }

  if (o.load_head || o.load_hc_final) {
    c.hc_final_ = load_hc("text.hc_final.", false);
    c.has_hc_final_ = true;
  }
  if (o.load_head) {
    c.lm_head_ = LoadQuantLinearWithFallback(reader, meta, "lm_head", c.info_.head_layout, cfg.vocab_size, H, &fallbacks);
    c.has_head_ = true;
  }
  if (o.load_mtp && c.info_.has_mtp) {
    qwen4moe::MtpWeights mw;
    mw.pre_fc_norm_embedding = raw_u16("mtp.pre_fc_norm_embedding");
    mw.pre_fc_norm_hidden = raw_u16("mtp.pre_fc_norm_hidden");
    mw.fc_embedding = raw_u16("mtp.fc_embedding");
    mw.fc_hidden = raw_u16("mtp.fc_hidden");
    mw.layer = load_layer("mtp.layers.0.", /*is_qsa=*/true, /*has_ple=*/false);
    mw.hc_final = load_hc("mtp.hc_final.", false);
    c.mtp_ = std::move(mw);
  }
  if (o.load_embed) {
    const int64_t n = ElemCountBySize(reader, "text.embed_tokens", 2);
    if (o.shared_embed_host) {
      if (o.shared_embed_host->size() != static_cast<size_t>(n)) {
        throw std::invalid_argument(kWho + "shared_embed_host holds " + std::to_string(o.shared_embed_host->size()) +
                                    " elements, text.embed_tokens has " + std::to_string(n));
      }
      c.embed_host_ = o.shared_embed_host;
    } else {
      auto buf = std::make_shared<core::PinnedBuffer<uint16_t>>(static_cast<size_t>(n), hipHostMallocPortable);
      if (FastLoadEnabled()) {
        ParallelReadFile(reader.Path(), reader.FileOffset("text.embed_tokens"), static_cast<uint64_t>(n) * 2,
                         buf->data(), LoadThreadCount(8));
      } else {
        std::memcpy(buf->data(), reader.Data("text.embed_tokens"), static_cast<size_t>(n) * 2);
      }
      c.embed_host_ = std::move(buf);
    }
  }
  if (fallbacks > 0) {
    std::fprintf(stderr, "r4dx: %d linear(s) in %s do not carry the requested layout and were loaded as bf16\n",
                 fallbacks, path.c_str());
  }
  if (meta.trellis) c.AssignTrellisTickets();
  return c;
}

// ---- members -----------------------------------------------------------------------------------------------------

template <class Fn>
void Qwen4MoeContainer::ForEachLinear(Fn&& fn) {
  const auto each_layer = [&](qwen4moe::LayerWeights& lw) {
    if (lw.attn) {
      fn(lw.attn->qg);
      fn(lw.attn->k);
      fn(lw.attn->v);
      fn(lw.attn->o);
    }
    if (lw.gdn) {
      fn(lw.gdn->in_proj_qkv);
      fn(lw.gdn->in_proj_z);
      fn(lw.gdn->out_proj);
    }
    for (ExpertLinears& e : lw.moe.experts) {
      fn(e.gate_up);
      fn(e.down);
    }
  };
  for (qwen4moe::LayerWeights& lw : layers_) each_layer(lw);
  if (mtp_) each_layer(mtp_->layer);
}

void Qwen4MoeContainer::AssignTrellisTickets() {
  size_t total = 0;
  int64_t n = 0;
  ForEachLinear([&](QuantLinear& q) {
    if (q.layout != Layout::kTrellis) return;
    total += core::r4d::GemmTrellisTicketsBytes(static_cast<int>(q.N)) / sizeof(uint32_t);
    ++n;
  });
  trellis_linears_ = n;
  trellis_tickets_ = core::DeviceBuffer<uint32_t>(total);
  trellis_tickets_.Zero();
  size_t off = 0;
  ForEachLinear([&](QuantLinear& q) {
    if (q.layout != Layout::kTrellis) return;
    q.trellis_tickets = trellis_tickets_.data() + off;
    off += core::r4d::GemmTrellisTicketsBytes(static_cast<int>(q.N)) / sizeof(uint32_t);
  });
}

void Qwen4MoeContainer::ZeroTrellisTickets(hipStream_t stream) {
  if (trellis_tickets_.empty()) return;
  core::r4d::GemmTrellisZeroTickets(trellis_tickets_.data(), trellis_tickets_.bytes(), stream);
}

template <class Fn>
void Qwen4MoeContainer::ForEachBuffer(Fn&& fn) const {
  const auto linear = [&](const QuantLinear& q) {
    fn(q.bf16_w);
    fn(q.wq);
    fn(q.w4a16_wsz);
    fn(q.w4a4_wq);
    fn(q.w4a4_wsz);
    fn(q.w4a4_svh);
    fn(q.trellis_w);
    fn(q.trellis_suh);
    fn(q.trellis_svh);
    fn(q.trellis_wscale);
    fn(q.trellis_i8_sw);
    fn(q.trellis_i8_swc);
    fn(q.w8_wq);
    fn(q.w8_ws);
    fn(q.mx_wq);
    fn(q.mx_ws);
  };
  const auto hc = [&](const HcWeights& h) {
    fn(h.norm);
    fn(h.down);
    fn(h.up);
    fn(h.inject);
  };
  const auto store = [&](const ExpertClassStorage& s) {
    fn(s.bf16_w);
    fn(s.wq);
    fn(s.wsz);
    fn(s.w4a4_wq);
    fn(s.w4a4_wsz);
    fn(s.w4a4_svh);
    fn(s.trellis_w);
    fn(s.trellis_suh);
    fn(s.trellis_svh);
    fn(s.mx_wq);
    fn(s.mx_ws);
    fn(s.iqr_codes);
    fn(s.iqr_rs);
    fn(s.iqr_cf);
    fn(s.iqr_w8_wq);
    fn(s.iqr_w8_ws);
    fn(s.iqr_bf16);
  };
  const auto each_layer = [&](const qwen4moe::LayerWeights& lw) {
    hc(lw.hc_attn);
    hc(lw.hc_mlp);
    if (lw.attn) {
      const QsaWeights& a = *lw.attn;
      linear(a.qg);
      linear(a.k);
      linear(a.v);
      linear(a.o);
      fn(a.q_norm);
      fn(a.k_norm);
      fn(a.k_descale);
      fn(a.v_descale);
      fn(a.indexer_qk);
      fn(a.indexer_q_norm);
      fn(a.indexer_k_norm);
    }
    if (lw.gdn) {
      const qwen4moe::GdnWeights& g = *lw.gdn;
      linear(g.in_proj_qkv);
      linear(g.in_proj_z);
      fn(g.in_proj_a);
      fn(g.in_proj_b);
      fn(g.conv1d_weight);
      fn(g.A_log);
      fn(g.dt_bias);
      fn(g.norm_weight);
      linear(g.out_proj);
    }
    const MoeWeights& m = lw.moe;
    fn(m.router);
    fn(m.shared_gate);
    linear(m.shared.gate);
    linear(m.shared.up);
    linear(m.shared.down);
    store(m.gate_up_store);
    store(m.down_store);
    for (const ExpertLinears& e : m.experts) {  // views: owned() is false, so they add nothing
      linear(e.gate_up);
      linear(e.down);
    }
    if (lw.ple) {
      const PleWeights& p = *lw.ple;
      fn(p.key_proj);
      fn(p.value_proj);
      fn(p.norm_key);
      fn(p.norm_query);
      fn(p.norm_conv);
      fn(p.conv1d);
    }
  };
  for (const qwen4moe::LayerWeights& lw : layers_) each_layer(lw);
  if (has_hc_final_) hc(hc_final_);
  if (has_head_) linear(lm_head_);
  if (mtp_) {
    fn(mtp_->pre_fc_norm_embedding);
    fn(mtp_->pre_fc_norm_hidden);
    fn(mtp_->fc_embedding);
    fn(mtp_->fc_hidden);
    each_layer(mtp_->layer);
    hc(mtp_->hc_final);
  }
  fn(trellis_tickets_);
}

int64_t Qwen4MoeContainer::DeviceBytes() const {
  int64_t total = 0;
  ForEachBuffer([&](const auto& b) {
    if (b.owned()) total += static_cast<int64_t>(b.bytes());
  });
  return total;
}

const qwen4moe::LayerWeights& Qwen4MoeContainer::Layer(int64_t i) const {
  if (i < first_layer_ || i >= EndLayer()) {
    throw std::out_of_range(kWho + "layer " + std::to_string(i) + " is outside the loaded range [" +
                            std::to_string(first_layer_) + ", " + std::to_string(EndLayer()) + ")");
  }
  return layers_[static_cast<size_t>(i - first_layer_)];
}

const uint16_t* Qwen4MoeContainer::EmbedTokensHost() const {
  if (!embed_host_) throw std::logic_error(kWho + "text.embed_tokens was not loaded (load_embed = false)");
  return embed_host_->data();
}

const qwen4moe::HcWeights& Qwen4MoeContainer::HcFinal() const {
  if (!has_hc_final_) throw std::logic_error(kWho + "text.hc_final was not loaded (load_head = false and load_hc_final = false)");
  return hc_final_;
}

const QuantLinear& Qwen4MoeContainer::LmHead() const {
  if (!has_head_) throw std::logic_error(kWho + "the head was not loaded (load_head = false)");
  return lm_head_;
}

const qwen4moe::MtpWeights& Qwen4MoeContainer::Mtp() const {
  if (!mtp_) throw std::logic_error(kWho + "MTP weights were not loaded");
  return *mtp_;
}

}  // namespace r4dx::model
