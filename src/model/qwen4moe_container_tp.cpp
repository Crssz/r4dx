// Qwen4MoeContainer::LoadShard -- the tensor-parallel (`--tp 2`) loader of a qwen4_moe container (mirroring
// qwen35moe_container_tp.cpp / docs/qwen35moe-tp-design.md 2.3). Every rank gathers its slice of every tensor from the
// one container (tp::RuleFor + qwen35moe_tp::PlanTrellisLinear; no per-rank file, no re-pack).
//
// A separate translation unit on purpose: the TP=1 loader (qwen4moe_container.cpp) stays untouched.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "container_load_util.h"
#include "qwen35moe_tp_shard.h"
#include "qwen4moe_container.h"
#include "r4dx/core/direct_storage.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/core/pinned_buffer.hpp"
#include "r4dx/core/r4d.hpp"
#include "shard_loader.h"

namespace r4dx::model {

namespace q35tp = qwen35moe_tp;

using namespace container_util;
using qwen4moe::ExpertClassStorage;
using qwen4moe::ExpertLinears;
using qwen4moe::HcWeights;
using qwen4moe::MoeWeights;
using qwen4moe::PleWeights;
using qwen4moe::QsaWeights;

namespace {

const std::string kWho = "r4dx::model::Qwen4MoeContainer(TP): ";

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

std::string ExpertBase(const std::string& prefix, int64_t e, const char* cls) {
  return prefix + "moe.experts." + std::to_string(e) + "." + cls;
}

uint64_t SpanOf(const SafetensorsReader& r, const std::string& name) {
  const auto& m = r.Meta(name);
  return m.end - m.begin;
}

void CopyToDevice(void* dst, const void* src, size_t bytes) {
  if (bytes != 0) R4DX_HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

void WidenF16(const uint8_t* src, size_t elems, float* dst) {
  for (size_t i = 0; i < elems; ++i) {
    uint16_t h;
    std::memcpy(&h, src + 2 * i, 2);
    dst[i] = core::F16ToFloat(h);
  }
}

size_t GatherInto(const SafetensorsReader& r, const std::string& name, const std::vector<tp::ByteRun>& plan,
                  uint8_t* dst) {
  const uint8_t* src = r.Data(name);
  const uint64_t span = SpanOf(r, name);
  size_t o = 0;
  for (const tp::ByteRun& run : plan) {
    if (run.src_off > span || run.bytes > span - run.src_off) {
      throw std::out_of_range(kWho + "a byte run of '" + name + "' reaches past its " + std::to_string(span) + " bytes");
    }
    std::memcpy(dst + o, src + run.src_off, run.bytes);
    o += run.bytes;
  }
  return o;
}

size_t RunsBytes(const std::vector<tp::ByteRun>& runs) {
  size_t t = 0;
  for (const tp::ByteRun& r : runs) t += r.bytes;
  return t;
}

void LoadExpertClassSharded(const SafetensorsReader& r, const LinearLoadMeta& meta, const ModelConfig& gm,
                            Layout requested, const Qwen4MoeConfig& c, int world, int rank, const std::string& prefix,
                            const char* cls, int64_t N, int64_t K, ExpertClassStorage& st,
                            std::vector<ExpertLinears>& experts, QuantLinear ExpertLinears::*member, int* fallbacks) {
  const int64_t E = c.num_experts;
  const std::string base0 = ExpertBase(prefix, 0, cls);
  const tp::ShardRule rule = tp::RuleFor(base0, gm);

  Layout layout = requested;
  bool bare = false;
  if (!HasLayout(r, meta, base0, requested)) {
    layout = Layout::kBf16;
    if (!HasLayout(r, meta, base0, Layout::kBf16)) {
      if (!r.Has(base0)) throw std::runtime_error(kWho + "no tensor found for '" + base0 + "'");
      bare = true;
    }
  }
  const auto name_of = [&](int64_t e, const char* tail) { return ExpertBase(prefix, e, cls) + tail; };
  st.layout = layout;
  st.experts = E;
  st.bits = 0;

  int64_t rn = N, rk = K;
  std::vector<tp::Range> rows;
  tp::Range cols{0, K};
  if (rule.split == tp::Split::kRows) {
    rows = tp::RankRows(rule, world, rank);
    rn = 0;
    for (const tp::Range& g : rows) rn += g.count;
  } else {
    cols = tp::RankCols(rule, world, rank);
    rk = cols.count;
  }
  st.N = rn;
  st.K = rk;
  const auto plan_of = [&](const tp::PartShape& sh) {
    return rule.split == tp::Split::kRows ? tp::PlanRows(sh, rows) : tp::PlanCols(sh, cols);
  };
  const auto shape = [&](tp::Part p, int group) {
    tp::PartShape s;
    s.part = p;
    s.N = N;
    s.K = K;
    s.group = group;
    return s;
  };

  switch (layout) {
    case Layout::kBf16: {
      const std::vector<tp::ByteRun> plan = plan_of(shape(tp::Part::kBf16, 0));
      const size_t per = RunsBytes(plan);
      std::vector<uint8_t> host(static_cast<size_t>(E) * per);
      for (int64_t e = 0; e < E; ++e) {
        const std::string name = bare ? ExpertBase(prefix, e, cls) : name_of(e, ".bf16.w");
        if (SpanOf(r, name) != static_cast<uint64_t>(N) * static_cast<uint64_t>(K) * 2) {
          throw std::runtime_error(kWho + "tensor '" + name + "' has the wrong size for a bf16 [" +
                                   std::to_string(N) + ", " + std::to_string(K) + "]");
        }
        GatherInto(r, name, plan, host.data() + static_cast<size_t>(e) * per);
        if (!bare && fallbacks != nullptr && layout != requested) ++*fallbacks;
      }
      st.bf16_w = core::DeviceBuffer<uint16_t>(host.size() / 2);
      CopyToDevice(st.bf16_w.data(), host.data(), host.size());
      const size_t nk = per / 2;
      for (int64_t e = 0; e < E; ++e) {
        QuantLinear q;
        q.layout = Layout::kBf16;
        q.N = rn;
        q.K = rk;
        q.bf16_w = core::DeviceBuffer<uint16_t>::View(st.bf16_w.data() + static_cast<size_t>(e) * nk, nk);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      break;
    }
    case Layout::kW4a16: {
      const int group = meta.w4a16.Resolve(base0);
      const std::string wsz0 = meta.w4a16.groups.WszName(base0);
      CheckW4a16Shape(r, base0, wsz0, N, K, meta.w4a16.KernelGroup(base0));
      const int kgroup = meta.w4a16.KernelGroup(base0);
      st.w4a16_group = kgroup;
      const std::vector<tp::ByteRun> pq = plan_of(shape(tp::Part::kW4Wq, 0)),
                                     pz = plan_of(shape(tp::Part::kW4a16Wsz, kgroup));
      const size_t perq = RunsBytes(pq), perz = RunsBytes(pz);
      std::vector<uint8_t> hq(static_cast<size_t>(E) * perq), hz(static_cast<size_t>(E) * perz);
      for (int64_t e = 0; e < E; ++e) {
        const std::string base = ExpertBase(prefix, e, cls);
        GatherInto(r, base + ".w4a16.wq", pq, hq.data() + static_cast<size_t>(e) * perq);
        GatherInto(r, meta.w4a16.groups.WszName(base), pz, hz.data() + static_cast<size_t>(e) * perz);
      }
      st.wq = core::DeviceBuffer<uint8_t>(hq.size());
      st.wsz = core::DeviceBuffer<uint32_t>(hz.size() / 4);
      CopyToDevice(st.wq.data(), hq.data(), hq.size());
      CopyToDevice(st.wsz.data(), hz.data(), hz.size());
      for (int64_t e = 0; e < E; ++e) {
        QuantLinear q;
        q.layout = Layout::kW4a16;
        q.N = rn;
        q.K = rk;
        q.w4a16_group = group;
        q.wq = core::DeviceBuffer<uint8_t>::View(st.wq.data() + static_cast<size_t>(e) * perq, perq);
        q.w4a16_wsz = core::DeviceBuffer<uint32_t>::View(st.wsz.data() + static_cast<size_t>(e) * (perz / 4), perz / 4);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      break;
    }
    case Layout::kW8a16:
      throw std::runtime_error(kWho + prefix + "class " + cls +
                               ": w8a16 is not supported for qwen4_moe experts");
    case Layout::kMxfp8:
      throw std::runtime_error(kWho + prefix + "class " + cls +
                               ": mxfp8 is not supported for qwen4_moe experts");
    case Layout::kTrellis: {
      const TrellisLinearSpec& ts0 = TrellisFor(meta, base0);
      const int bits = ts0.bits;
      st.bits = bits;
      const q35tp::TrellisSlicePlan p0 = q35tp::PlanTrellisLinear(rule, N, K, bits, ts0.parts, world, rank);
      const size_t w_per = p0.w_bytes / 4, suh_per = p0.suh_elems, svh_per = p0.svh_elems;
      std::vector<uint8_t> hw(static_cast<size_t>(E) * p0.w_bytes);
      std::vector<float> hsuh(static_cast<size_t>(E) * suh_per), hsvh(static_cast<size_t>(E) * svh_per);
      std::vector<uint8_t> tmp;
      for (int64_t e = 0; e < E; ++e) {
        const std::string base = ExpertBase(prefix, e, cls);
        const TrellisLinearSpec& ts = TrellisFor(meta, base);
        CheckTrellisShape(r, base, ts, N, K, meta.path);
        if (ts.bits != bits || ts.parts != ts0.parts) {
          throw std::runtime_error(kWho + "expert " + std::to_string(e) + " under " + prefix + "class " + cls +
                                   " has another KB / parts than expert 0 of its class");
        }
        const q35tp::TrellisSlicePlan p = q35tp::PlanTrellisLinear(rule, N, K, bits, ts.parts, world, rank);
        GatherInto(r, base + ".trellis.w", p.w, hw.data() + static_cast<size_t>(e) * p0.w_bytes);
        tmp.resize(p.suh_elems * 2);
        GatherInto(r, base + ".trellis.suh", p.suh, tmp.data());
        WidenF16(tmp.data(), p.suh_elems, hsuh.data() + static_cast<size_t>(e) * suh_per);
        tmp.resize(p.svh_elems * 2);
        GatherInto(r, base + ".trellis.svh", p.svh, tmp.data());
        WidenF16(tmp.data(), p.svh_elems, hsvh.data() + static_cast<size_t>(e) * svh_per);
      }
      st.trellis_w = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * w_per);
      st.trellis_suh = core::DeviceBuffer<float>(hsuh.size());
      st.trellis_svh = core::DeviceBuffer<float>(hsvh.size());
      CopyToDevice(st.trellis_w.data(), hw.data(), hw.size());
      CopyToDevice(st.trellis_suh.data(), hsuh.data(), hsuh.size() * sizeof(float));
      CopyToDevice(st.trellis_svh.data(), hsvh.data(), hsvh.size() * sizeof(float));
      for (int64_t e = 0; e < E; ++e) {
        QuantLinear q;
        q.layout = Layout::kTrellis;
        q.N = p0.N;
        q.K = p0.K;
        SetTrellisFields(q, ts0);
        q.trellis_tp_shard = true;
        q.trellis_part_n[0] = p0.part_n[0];
        q.trellis_part_n[1] = p0.part_n[1];
        q.trellis_w = core::DeviceBuffer<uint32_t>::View(st.trellis_w.data() + static_cast<size_t>(e) * w_per, w_per);
        q.trellis_suh = core::DeviceBuffer<float>::View(st.trellis_suh.data() + static_cast<size_t>(e) * suh_per, suh_per);
        q.trellis_svh = core::DeviceBuffer<float>::View(st.trellis_svh.data() + static_cast<size_t>(e) * svh_per, svh_per);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      break;
    }
  }
}

}  // namespace

std::shared_ptr<const core::PinnedBuffer<uint16_t>> Qwen4MoeContainer::LoadEmbeddingHost(const std::string& path) {
  SafetensorsReader reader(Utf8ToWide(path));
  const int64_t n = ElemCountBySize(reader, "text.embed_tokens", 2);
  auto buf = std::make_shared<core::PinnedBuffer<uint16_t>>(static_cast<size_t>(n), hipHostMallocPortable);
  std::memcpy(buf->data(), reader.Data("text.embed_tokens"), static_cast<size_t>(n) * 2);
  return buf;
}

Qwen4MoeContainer Qwen4MoeContainer::LoadShard(const std::string& path, const Qwen4MoeLoadOptions& o) {
  const core::DirectLoadScope direct_load;
  if (o.tp_world != 2 && o.tp_world != 1) throw std::invalid_argument(kWho + "tp_world must be 1 or 2");
  if (o.tp_rank < 0 || o.tp_rank >= o.tp_world) throw std::invalid_argument(kWho + "tp_rank out of range");
  Qwen4MoeContainer c;
  c.info_ = Inspect(path, o.layout, o.lm_head_layout);
  const Qwen4MoeConfig& cfg = c.info_.config;  // GLOBAL
  c.local_config_ = Qwen4MoeConfig::Shard(cfg, o.tp_world, o.tp_rank);
  const int64_t last = o.layer_last < 0 ? c.info_.layers_present : o.layer_last;
  if (o.layer_first < 0 || o.layer_first > last || last > c.info_.layers_present) {
    throw std::invalid_argument(kWho + "layer range [" + std::to_string(o.layer_first) + ", " + std::to_string(last) +
                                ") is outside the " + std::to_string(c.info_.layers_present) + " layers of " + path);
  }
  DeviceScope scope(o.device);
  R4DX_HIP_CHECK(hipGetDevice(&c.device_));

  SafetensorsReader reader(Utf8ToWide(path));
  LinearLoadMeta meta;
  meta.path = path;
  meta.trellis = ParseTrellisMetadata(c.info_.metadata, path);
  CheckTrellisChoice(meta.trellis, /*rotated=*/false, c.info_.body_layout, path);
  meta.w4a16 = CheckQuantGroups(c.info_.metadata, path, c.info_.body_layout, c.info_.head_layout, Layout::kBf16);
  CheckW4a16GroupTensors(reader, meta.w4a16.groups, path);
  CheckTrellisTensors(reader, meta.trellis, path);
  if (meta.w4a16.check_default_per_linear) LogW4a16Groups(meta.w4a16.groups, path);

  const Layout body = c.info_.body_layout;
  const ModelConfig& gm = c.info_.model_config;  // UNSHARDED generic config tp::RuleFor classifies against
  ShardLoader L(reader, gm, o.tp_world, o.tp_rank, meta);
  int fallbacks = 0;

  const auto load_hc = [&](const std::string& b, bool inject) {
    HcWeights h;
    h.norm = L.Raw<uint16_t>(b + "norm");
    h.down = L.Raw<uint16_t>(b + "down");
    h.up = L.Raw<uint16_t>(b + "up");
    if (inject) h.inject = L.Raw<uint16_t>(b + "inject");
    return h;
  };

  const int64_t H = cfg.hidden_size, I = cfg.moe_intermediate_size, Si = cfg.shared_expert_intermediate_size;
  const int64_t value_dim = cfg.ValueDim();
  const int64_t conv_dim = cfg.ConvDim();
  const int64_t qdim = cfg.num_attention_heads * cfg.head_dim, kvdim = cfg.num_key_value_heads * cfg.head_dim;

  const auto load_layer = [&](const std::string& b, bool is_qsa, bool has_ple) {
    qwen4moe::LayerWeights lw;
    lw.qsa = is_qsa;
    lw.hc_attn = load_hc(b + "hc.attn.", true);
    lw.hc_mlp = load_hc(b + "hc.mlp.", true);
    if (lw.qsa) {
      QsaWeights a;
      a.qg = L.Linear(b + "attn.qg", body, 2 * qdim, H, &fallbacks);
      a.k = L.Linear(b + "attn.k", body, kvdim, H, &fallbacks);
      a.v = L.Linear(b + "attn.v", body, kvdim, H, &fallbacks);
      a.o = L.Linear(b + "attn.o", body, H, qdim, &fallbacks);
      a.q_norm = L.Raw<uint16_t>(b + "attn.q_norm");
      a.k_norm = L.Raw<uint16_t>(b + "attn.k_norm");
      a.k_descale = L.Raw<float>(b + "attn.k_descale");
      a.v_descale = L.Raw<float>(b + "attn.v_descale");
      a.indexer_qk = L.Raw<uint16_t>(b + "attn.indexer.qk");
      a.indexer_q_norm = L.Raw<uint16_t>(b + "attn.indexer.q_norm");
      a.indexer_k_norm = L.Raw<uint16_t>(b + "attn.indexer.k_norm");
      lw.attn = std::move(a);
    } else {
      qwen4moe::GdnWeights g;
      g.in_proj_qkv = L.Linear(b + "gdn.in_proj_qkv", body, conv_dim, H, &fallbacks);
      g.in_proj_z = L.Linear(b + "gdn.in_proj_z", body, value_dim, H, &fallbacks);
      g.in_proj_a = L.Raw<uint16_t>(b + "gdn.in_proj_a");
      g.in_proj_b = L.Raw<uint16_t>(b + "gdn.in_proj_b");
      g.conv1d_weight = L.Raw<uint16_t>(b + "gdn.conv1d_weight");
      g.A_log = L.Raw<float>(b + "gdn.A_log");
      g.dt_bias = L.Raw<float>(b + "gdn.dt_bias");
      g.norm_weight = L.WidenedF32(b + "gdn.norm_weight");
      g.out_proj = L.Linear(b + "gdn.out_proj", body, H, value_dim, &fallbacks);
      lw.gdn = std::move(g);
    }
    MoeWeights& m = lw.moe;
    m.router = L.Raw<uint16_t>(b + "moe.router");
    m.shared_gate = L.Raw<uint16_t>(b + "moe.shared_gate");
    m.shared.gate = L.Linear(b + "moe.shared.gate", Layout::kBf16, Si, H, &fallbacks);
    m.shared.up = L.Linear(b + "moe.shared.up", Layout::kBf16, Si, H, &fallbacks);
    m.shared.down = L.Linear(b + "moe.shared.down", Layout::kBf16, H, Si, &fallbacks);
    m.experts.resize(static_cast<size_t>(cfg.num_experts));
    LoadExpertClassSharded(reader, meta, gm, body, cfg, o.tp_world, o.tp_rank, b, "gate_up", 2 * I, H, m.gate_up_store,
                           m.experts, &ExpertLinears::gate_up, &fallbacks);
    LoadExpertClassSharded(reader, meta, gm, body, cfg, o.tp_world, o.tp_rank, b, "down", H, I, m.down_store, m.experts,
                           &ExpertLinears::down, &fallbacks);
    if (has_ple) {
      PleWeights p;
      p.key_proj = L.Raw<uint16_t>(b + "ple.key_proj");
      p.value_proj = L.Raw<uint16_t>(b + "ple.value_proj");
      p.norm_key = L.Raw<uint16_t>(b + "ple.norm_key");
      p.norm_query = L.Raw<uint16_t>(b + "ple.norm_query");
      p.norm_conv = L.Raw<uint16_t>(b + "ple.norm_conv");
      p.conv1d = L.Raw<uint16_t>(b + "ple.conv1d");
      lw.ple = std::move(p);
    }
    return lw;
  };

  c.first_layer_ = o.layer_first;
  c.layers_.reserve(static_cast<size_t>(last - o.layer_first));
  for (int64_t i = o.layer_first; i < last; ++i) {
    c.layers_.push_back(load_layer("text.layers." + std::to_string(i) + ".", cfg.IsQsaLayer(i), cfg.IsPleLayer(i)));
  }

  if (o.load_head) {
    c.hc_final_ = load_hc("text.hc_final.", false);
    c.lm_head_ = L.Linear("lm_head", c.info_.head_layout, cfg.vocab_size, H, &fallbacks);
    c.has_head_ = true;
  }
  if (o.load_mtp && c.info_.has_mtp) {
    qwen4moe::MtpWeights mw;
    mw.pre_fc_norm_embedding = L.Raw<uint16_t>("mtp.pre_fc_norm_embedding");
    mw.pre_fc_norm_hidden = L.Raw<uint16_t>("mtp.pre_fc_norm_hidden");
    mw.fc_embedding = L.Raw<uint16_t>("mtp.fc_embedding");
    mw.fc_hidden = L.Raw<uint16_t>("mtp.fc_hidden");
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
      std::memcpy(buf->data(), reader.Data("text.embed_tokens"), static_cast<size_t>(n) * 2);
      c.embed_host_ = std::move(buf);
    }
  }
  if (fallbacks > 0) {
    std::fprintf(stderr, "r4dx: %d linear(s) in %s do not carry the requested layout and were loaded as bf16\n",
                 fallbacks, path.c_str());
  }
  if (meta.trellis) c.AssignTrellisTickets();
  const ShardLoadStats& st = L.Stats();
  std::fprintf(stderr,
               "[r4dx::model::Qwen4MoeContainer] rank %d/%d: %d tensors sliced, %d replicated, %.3f GiB uploaded by the shard loader\n",
               o.tp_rank, o.tp_world, st.sharded, st.replicated,
               static_cast<double>(st.uploaded_bytes) / (1024.0 * 1024.0 * 1024.0));
  return c;
}

}  // namespace r4dx::model
