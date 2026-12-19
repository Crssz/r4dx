// Qwen4MoeContainer::LoadShard -- the tensor-parallel (`--tp 2`) loader of a qwen4_moe container (mirroring
// qwen35moe_container_tp.cpp / docs/qwen35moe-tp-design.md 2.3). Every rank gathers its slice of every tensor from the
// one container (tp::RuleFor + qwen35moe_tp::PlanTrellisLinear; no per-rank file, no re-pack).
//
// A separate translation unit on purpose: the TP=1 loader (qwen4moe_container.cpp) stays untouched.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>

#include "async_uploader.h"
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
  if (bytes == 0) return;
  if (AsyncUploader* u = AsyncUploadScope::Current()) {
    u->UploadFromHost(src, bytes, dst);
    return;
  }
  R4DX_HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}

void GatherRunsFromSpan(const uint8_t* src, uint64_t span, const std::vector<tp::ByteRun>& plan, uint8_t* dst) {
  size_t o = 0;
  for (const tp::ByteRun& run : plan) {
    if (run.src_off > span || run.bytes > span - run.src_off) {
      throw std::out_of_range(kWho + "a byte run reaches past its " + std::to_string(span) + " bytes");
    }
    std::memcpy(dst + o, src + run.src_off, run.bytes);
    o += run.bytes;
  }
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
    case Layout::kW4a4: {
      // w4a4 experts: wq / wsz slice with the same plans as w4a16's (tile-major nibbles and
      // (t,g,r) scale dwords at group 128); svh is fp32[N] per expert, cut by the rank's rows
      // on a row split (gate_up: [gate slice; up slice] in RankRows order, matching the local
      // [2*I] layout the grouped kernel + silu_mul expect) and replicated on a column split
      // (down: full N on every rank, partial sums all-reduced by the stage).
      const std::vector<tp::ByteRun> pq = plan_of(shape(tp::Part::kW4Wq, 0)),
                                     pz = plan_of(shape(tp::Part::kW4a16Wsz, 128));
      tp::PartShape svh_shape;
      svh_shape.part = tp::Part::kElem;
      svh_shape.N = N;
      svh_shape.row_bytes = 4;
      const std::vector<tp::ByteRun> pv =
          rule.split == tp::Split::kRows ? tp::PlanRows(svh_shape, rows)
                                         : std::vector<tp::ByteRun>{tp::ByteRun{0, static_cast<uint64_t>(N) * 4}};
      const size_t perq = RunsBytes(pq), perz = RunsBytes(pz), perv = RunsBytes(pv);
      std::vector<uint8_t> hq(static_cast<size_t>(E) * perq), hz(static_cast<size_t>(E) * perz),
          hv(static_cast<size_t>(E) * perv);
      for (int64_t e = 0; e < E; ++e) {
        const std::string base = ExpertBase(prefix, e, cls);
        GatherInto(r, base + ".w4a4.wq", pq, hq.data() + static_cast<size_t>(e) * perq);
        GatherInto(r, base + ".w4a4.wsz", pz, hz.data() + static_cast<size_t>(e) * perz);
        GatherInto(r, base + ".w4a4.svh", pv, hv.data() + static_cast<size_t>(e) * perv);
      }
      st.w4a4_wq = core::DeviceBuffer<uint32_t>(hq.size() / 4);
      st.w4a4_wsz = core::DeviceBuffer<uint32_t>(hz.size() / 4);
      st.w4a4_svh = core::DeviceBuffer<float>(hv.size() / 4);
      CopyToDevice(st.w4a4_wq.data(), hq.data(), hq.size());
      CopyToDevice(st.w4a4_wsz.data(), hz.data(), hz.size());
      CopyToDevice(st.w4a4_svh.data(), hv.data(), hv.size());
      for (int64_t e = 0; e < E; ++e) {
        QuantLinear q;
        q.layout = Layout::kW4a4;
        q.N = rn;
        q.K = rk;
        q.w4a4_wq = core::DeviceBuffer<uint32_t>::View(st.w4a4_wq.data() + static_cast<size_t>(e) * (perq / 4),
                                                       perq / 4);
        q.w4a4_wsz = core::DeviceBuffer<uint32_t>::View(st.w4a4_wsz.data() + static_cast<size_t>(e) * (perz / 4),
                                                        perz / 4);
        q.w4a4_svh = core::DeviceBuffer<float>::View(st.w4a4_svh.data() + static_cast<size_t>(e) * (perv / 4),
                                                     perv / 4);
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
      const std::vector<tp::ByteRun> pq = plan_of(shape(tp::Part::kW8Wq, group)),
                                     ps = plan_of(shape(tp::Part::kW8a16Ws, group));
      const size_t perq = RunsBytes(pq), pers = RunsBytes(ps);
      std::vector<uint8_t> hq(static_cast<size_t>(E) * perq), hs(static_cast<size_t>(E) * pers);
      for (int64_t e = 0; e < E; ++e) {
        const std::string base = ExpertBase(prefix, e, cls);
        CheckW8a16Shape(r, base, N, K, group);
        GatherInto(r, base + ".w8a16.wq", pq, hq.data() + static_cast<size_t>(e) * perq);
        GatherInto(r, base + ".w8a16.ws", ps, hs.data() + static_cast<size_t>(e) * pers);
      }
      st.w8_wq = core::DeviceBuffer<uint8_t>(hq.size());
      st.w8_ws = core::DeviceBuffer<uint16_t>(hs.size() / 2);
      CopyToDevice(st.w8_wq.data(), hq.data(), hq.size());
      CopyToDevice(st.w8_ws.data(), hs.data(), hs.size());
      std::vector<uint64_t> tq(static_cast<size_t>(E)), ts(static_cast<size_t>(E));
      for (int64_t e = 0; e < E; ++e) {
        uint8_t* dq = st.w8_wq.data() + static_cast<size_t>(e) * perq;
        uint16_t* ds = st.w8_ws.data() + static_cast<size_t>(e) * (pers / 2);
        tq[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(dq);
        ts[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(ds);
        QuantLinear q;
        q.layout = Layout::kW8a16;
        q.N = rn;
        q.K = rk;
        q.w8a16_group = group;
        q.w8_wq = core::DeviceBuffer<uint8_t>::View(dq, perq);
        q.w8_ws = core::DeviceBuffer<uint16_t>::View(ds, pers / 2);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      st.w8_wq_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      st.w8_ws_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      R4DX_HIP_CHECK(hipMemcpy(st.w8_wq_ptrs.data(), tq.data(), tq.size() * 8, hipMemcpyHostToDevice));
      R4DX_HIP_CHECK(hipMemcpy(st.w8_ws_ptrs.data(), ts.data(), ts.size() * 8, hipMemcpyHostToDevice));
      break;
    }
    case Layout::kMxfp8: {
      // docs/qwen4moe-fp8.md: whole 16-row tiles / 32-K groups per rank (tp_shard.h kW8Wq at group 32 + kMxfp8Ws),
      // all E experts back to back, plus the [E] pointer tables of the grouped MXFP8 MoE kernels.
      const std::vector<tp::ByteRun> pq = plan_of(shape(tp::Part::kW8Wq, 32)), ps = plan_of(shape(tp::Part::kMxfp8Ws, 32));
      const size_t perq = RunsBytes(pq), pers = RunsBytes(ps);
      std::vector<uint8_t> hq(static_cast<size_t>(E) * perq), hs(static_cast<size_t>(E) * pers);
      for (int64_t e = 0; e < E; ++e) {
        const std::string base = ExpertBase(prefix, e, cls);
        CheckMxfp8Shape(r, base, N, K);
        GatherInto(r, base + r4dx_convert::mxfp8::kWqSuffix, pq, hq.data() + static_cast<size_t>(e) * perq);
        GatherInto(r, base + r4dx_convert::mxfp8::kWsSuffix, ps, hs.data() + static_cast<size_t>(e) * pers);
      }
      st.mx_wq = core::DeviceBuffer<uint8_t>(hq.size());
      st.mx_ws = core::DeviceBuffer<uint8_t>(hs.size());
      CopyToDevice(st.mx_wq.data(), hq.data(), hq.size());
      CopyToDevice(st.mx_ws.data(), hs.data(), hs.size());
      std::vector<uint64_t> tq(static_cast<size_t>(E)), ts(static_cast<size_t>(E));
      for (int64_t e = 0; e < E; ++e) {
        uint8_t* dq = st.mx_wq.data() + static_cast<size_t>(e) * perq;
        uint8_t* ds = st.mx_ws.data() + static_cast<size_t>(e) * pers;
        tq[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(dq);
        ts[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(ds);
        QuantLinear q;
        q.layout = Layout::kMxfp8;
        q.N = rn;
        q.K = rk;
        q.mx_wq = core::DeviceBuffer<uint8_t>::View(dq, perq);
        q.mx_ws = core::DeviceBuffer<uint8_t>::View(ds, pers);
        experts[static_cast<size_t>(e)].*member = std::move(q);
      }
      st.mx_wq_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      st.mx_ws_ptrs = core::DeviceBuffer<uint64_t>(static_cast<size_t>(E));
      R4DX_HIP_CHECK(hipMemcpy(st.mx_wq_ptrs.data(), tq.data(), tq.size() * 8, hipMemcpyHostToDevice));
      R4DX_HIP_CHECK(hipMemcpy(st.mx_ws_ptrs.data(), ts.data(), ts.size() * 8, hipMemcpyHostToDevice));
      break;
    }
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

// docs/qwen4moe-iqr.md: one IQR (layer, class) under TP. gate_up (kRows): whole 128-row runs (iqrmad units [run][kb]
// keep every column block); down (kCols): every run, the rank's 128-column blocks, and that slice of cf. rs is per row
// (all rows of a kCols class: the rank's partial sums share it). w8a16 experts and the bf16 outliers take tp_shard's
// kW8Wq / kW8a16Ws / kBf16 plans. Layout and tables as the TP=1 LoadIqrExpertClass.
void LoadIqrExpertClassSharded(const SafetensorsReader& r, const ModelConfig& gm, const Qwen4MoeConfig& c, int world,
                               int rank, const std::string& prefix, const char* cls, int64_t N, int64_t K,
                               ExpertClassStorage& st, std::vector<ExpertLinears>& experts,
                               QuantLinear ExpertLinears::*member) {
  enum class Form { kMad, kW8, kBf16 };
  const int64_t E = c.num_experts;
  const tp::ShardRule rule = tp::RuleFor(ExpertBase(prefix, 0, cls), gm);
  std::vector<tp::Range> rows;
  tp::Range cols{0, K};
  int64_t rn = N, rk = K;
  if (rule.split == tp::Split::kRows) {
    rows = tp::RankRows(rule, world, rank);
    rn = 0;
    for (const tp::Range& g : rows) {
      if (g.begin % 128 != 0 || g.count % 128 != 0) throw std::runtime_error(kWho + prefix + cls + ": rank rows are not whole 128-row runs");
      rn += g.count;
    }
  } else if (rule.split == tp::Split::kCols) {
    cols = tp::RankCols(rule, world, rank);
    if (cols.begin % 128 != 0 || cols.count % 128 != 0) throw std::runtime_error(kWho + prefix + cls + ": rank columns are not whole 128-blocks");
    rk = cols.count;
  } else {
    throw std::runtime_error(kWho + prefix + cls + ": expert class is neither row- nor column-split");
  }
  const auto plan_of = [&](tp::Part p, int group) {
    tp::PartShape s;
    s.part = p;
    s.N = N;
    s.K = K;
    s.group = group;
    return rule.split == tp::Split::kRows ? tp::PlanRows(s, rows) : tp::PlanCols(s, cols);
  };
  std::vector<Form> forms(static_cast<size_t>(E));
  int64_t n_bf16 = 0;
  std::optional<Form> main;
  for (int64_t e = 0; e < E; ++e) {
    const std::string base = ExpertBase(prefix, e, cls);
    Form f = r.Has(base + ".iqrmad.codes") ? Form::kMad : r.Has(base + ".w8a16.wq") ? Form::kW8 : Form::kBf16;
    if (f == Form::kBf16 && !r.Has(base + ".bf16.w")) throw std::runtime_error(kWho + base + ": no IQR expert tensors");
    forms[static_cast<size_t>(e)] = f;
    if (f == Form::kBf16) ++n_bf16;
    else main = f;
  }
  if (!main) throw std::runtime_error(kWho + prefix + cls + ": every expert is bf16");
  st.N = rn;
  st.K = rk;
  st.experts = E;
  st.layout = Layout::kBf16;
  st.iqr = *main == Form::kMad ? ExpertClassStorage::Iqr::kMad : ExpertClassStorage::Iqr::kW8;
  st.iqr_n_bf16 = n_bf16;
  const int64_t nkb = K / 128, rkb = rk / 128;
  const size_t unit = 2048 * 4;  // bytes of one 128 x 128 iqrmad unit
  const size_t codes_per = static_cast<size_t>(rn / 128) * static_cast<size_t>(rkb) * unit;
  const size_t rs_per = static_cast<size_t>(rn) * 4, cf_per = static_cast<size_t>(rkb) * 4;
  std::vector<tp::ByteRun> pq, ps, pb;
  if (*main == Form::kW8) pq = plan_of(tp::Part::kW8Wq, 128), ps = plan_of(tp::Part::kW8a16Ws, 128);
  if (n_bf16 > 0) pb = plan_of(tp::Part::kBf16, 0);
  const size_t perq = RunsBytes(pq), pers = RunsBytes(ps), perb = RunsBytes(pb);
  std::vector<uint8_t> h_main, h_rs, h_cf, h_ws, h_bf;
  if (*main == Form::kMad) {
    h_main.resize(static_cast<size_t>(E) * codes_per);
    h_rs.resize(static_cast<size_t>(E) * rs_per);
    h_cf.resize(static_cast<size_t>(E) * cf_per);
  } else {
    h_main.resize(static_cast<size_t>(E) * perq);
    h_ws.resize(static_cast<size_t>(E) * pers);
  }
  h_bf.resize(static_cast<size_t>(n_bf16) * perb);
  std::vector<int64_t> bf_slot(static_cast<size_t>(E), -1);
  int64_t nb = 0;
  for (int64_t e = 0; e < E; ++e) {
    const std::string base = ExpertBase(prefix, e, cls);
    const size_t es = static_cast<size_t>(e);
    if (forms[es] == Form::kBf16) {
      bf_slot[es] = nb;
      GatherInto(r, base + ".bf16.w", pb, h_bf.data() + static_cast<size_t>(nb++) * perb);
    } else if (forms[es] == Form::kMad) {
      const uint8_t* codes = r.Data(base + ".iqrmad.codes");
      const uint8_t* rsrc = r.Data(base + ".iqrmad.rs");
      const uint8_t* csrc = r.Data(base + ".iqrmad.cf");
      if (SpanOf(r, base + ".iqrmad.codes") != static_cast<uint64_t>(N) * K / 2) throw std::runtime_error(kWho + base + ": codes size");
      uint8_t* dc = h_main.data() + es * codes_per;
      uint8_t* dr = h_rs.data() + es * rs_per;
      if (rule.split == tp::Split::kRows) {
        for (const tp::Range& g : rows) {
          const size_t bytes = static_cast<size_t>(g.count / 128) * static_cast<size_t>(nkb) * unit;
          std::memcpy(dc, codes + static_cast<size_t>(g.begin / 128) * static_cast<size_t>(nkb) * unit, bytes);
          dc += bytes;
          std::memcpy(dr, rsrc + static_cast<size_t>(g.begin) * 4, static_cast<size_t>(g.count) * 4);
          dr += static_cast<size_t>(g.count) * 4;
        }
        std::memcpy(h_cf.data() + es * cf_per, csrc, cf_per);
      } else {
        const int64_t kb0 = cols.begin / 128;
        for (int64_t run = 0; run < N / 128; ++run) {
          std::memcpy(dc + static_cast<size_t>(run) * static_cast<size_t>(rkb) * unit,
                      codes + (static_cast<size_t>(run) * static_cast<size_t>(nkb) + static_cast<size_t>(kb0)) * unit,
                      static_cast<size_t>(rkb) * unit);
        }
        std::memcpy(dr, rsrc, rs_per);
        std::memcpy(h_cf.data() + es * cf_per, csrc + static_cast<size_t>(kb0) * 4, cf_per);
      }
    } else {
      GatherInto(r, base + ".w8a16.wq", pq, h_main.data() + es * perq);
      GatherInto(r, base + ".w8a16.ws", ps, h_ws.data() + es * pers);
    }
  }
  std::vector<uint64_t> pa(static_cast<size_t>(E), 0), pr(pa), pf(pa), pbt(pa);
  if (*main == Form::kMad) {
    st.iqr_codes = core::DeviceBuffer<uint32_t>(h_main.size() / 4);
    st.iqr_rs = core::DeviceBuffer<float>(h_rs.size() / 4);
    st.iqr_cf = core::DeviceBuffer<float>(h_cf.size() / 4);
    CopyToDevice(st.iqr_codes.data(), h_main.data(), h_main.size());
    CopyToDevice(st.iqr_rs.data(), h_rs.data(), h_rs.size());
    CopyToDevice(st.iqr_cf.data(), h_cf.data(), h_cf.size());
  } else {
    st.iqr_w8_wq = core::DeviceBuffer<uint8_t>(h_main.size());
    st.iqr_w8_ws = core::DeviceBuffer<uint16_t>(h_ws.size() / 2);
    CopyToDevice(st.iqr_w8_wq.data(), h_main.data(), h_main.size());
    CopyToDevice(st.iqr_w8_ws.data(), h_ws.data(), h_ws.size());
  }
  if (n_bf16 > 0) {
    st.iqr_bf16 = core::DeviceBuffer<uint16_t>(h_bf.size() / 2);
    CopyToDevice(st.iqr_bf16.data(), h_bf.data(), h_bf.size());
  }
  for (int64_t e = 0; e < E; ++e) {
    const size_t es = static_cast<size_t>(e);
    QuantLinear q;
    q.N = rn;
    q.K = rk;
    q.layout = Layout::kBf16;
    if (forms[es] == Form::kBf16) {
      uint16_t* d = st.iqr_bf16.data() + static_cast<size_t>(bf_slot[es]) * (perb / 2);
      pbt[es] = reinterpret_cast<uint64_t>(d);
      q.bf16_w = core::DeviceBuffer<uint16_t>::View(d, perb / 2);
    } else if (forms[es] == Form::kMad) {
      pa[es] = reinterpret_cast<uint64_t>(st.iqr_codes.data() + es * (codes_per / 4));
      pr[es] = reinterpret_cast<uint64_t>(st.iqr_rs.data() + es * (rs_per / 4));
      pf[es] = reinterpret_cast<uint64_t>(st.iqr_cf.data() + es * (cf_per / 4));
    } else {
      uint8_t* dq = st.iqr_w8_wq.data() + es * perq;
      uint16_t* dw = st.iqr_w8_ws.data() + es * (pers / 2);
      pa[es] = reinterpret_cast<uint64_t>(dq);
      pr[es] = reinterpret_cast<uint64_t>(dw);
      q.layout = Layout::kW8a16;
      q.w8a16_group = 128;
      q.rot128 = true;
      q.w8_wq = core::DeviceBuffer<uint8_t>::View(dq, perq);
      q.w8_ws = core::DeviceBuffer<uint16_t>::View(dw, pers / 2);
    }
    experts[es].*member = std::move(q);
  }
  const auto table = [](const std::vector<uint64_t>& h, core::DeviceBuffer<uint64_t>& d) {
    d = core::DeviceBuffer<uint64_t>(h.size());
    R4DX_HIP_CHECK(hipMemcpy(d.data(), h.data(), h.size() * 8, hipMemcpyHostToDevice));
  };
  if (*main == Form::kMad) {
    table(pa, st.iqr_codes_ptrs);
    table(pr, st.iqr_rs_ptrs);
    table(pf, st.iqr_cf_ptrs);
  } else {
    table(pa, st.iqr_w8_wq_ptrs);
    table(pr, st.iqr_w8_ws_ptrs);
  }
  table(pbt, st.iqr_bf16_ptrs);
}

void LoadLayerExpertsShardedW4a16Fast(
    const SafetensorsReader& r, const LinearLoadMeta& meta, const ModelConfig& gm, const Qwen4MoeConfig& c, int world,
    int rank, const std::string& prefix, int64_t gu_N, int64_t gu_K, int64_t dn_N, int64_t dn_K,
    ExpertClassStorage& gu_store, ExpertClassStorage& dn_store, std::vector<ExpertLinears>& experts,
    AsyncUploader& uploader, TpExpertBatchShare* expert_share, uint64_t* share_seq) {
  const int64_t E = c.num_experts;
  const std::string gu_base0 = ExpertBase(prefix, 0, "gate_up");
  const std::string dn_base0 = ExpertBase(prefix, 0, "down");
  const tp::ShardRule gu_rule = tp::RuleFor(gu_base0, gm);
  const tp::ShardRule dn_rule = tp::RuleFor(dn_base0, gm);

  const auto shard_dims = [&](const tp::ShardRule& rule, int64_t N, int64_t K, int64_t* rn, int64_t* rk,
                              std::vector<tp::Range>* rows, tp::Range* cols) {
    *rn = N;
    *rk = K;
    *cols = tp::Range{0, K};
    if (rule.split == tp::Split::kRows) {
      *rows = tp::RankRows(rule, world, rank);
      *rn = 0;
      for (const tp::Range& g : *rows) *rn += g.count;
    } else {
      *cols = tp::RankCols(rule, world, rank);
      *rk = cols->count;
    }
  };
  const auto make_shape = [](tp::Part p, int64_t N, int64_t K, int group) {
    tp::PartShape s;
    s.part = p;
    s.N = N;
    s.K = K;
    s.group = group;
    return s;
  };

  int64_t gu_rn = 0, gu_rk = 0, dn_rn = 0, dn_rk = 0;
  std::vector<tp::Range> gu_rows, dn_rows;
  tp::Range gu_cols{0, gu_K}, dn_cols{0, dn_K};
  shard_dims(gu_rule, gu_N, gu_K, &gu_rn, &gu_rk, &gu_rows, &gu_cols);
  shard_dims(dn_rule, dn_N, dn_K, &dn_rn, &dn_rk, &dn_rows, &dn_cols);

  const int gu_group = meta.w4a16.Resolve(gu_base0);
  const int gu_kgroup = meta.w4a16.KernelGroup(gu_base0);
  const int dn_group = meta.w4a16.Resolve(dn_base0);
  const int dn_kgroup = meta.w4a16.KernelGroup(dn_base0);

  const auto plan_of = [&](const tp::ShardRule& rule, const std::vector<tp::Range>& rows, tp::Range cols,
                           const tp::PartShape& sh) {
    return rule.split == tp::Split::kRows ? tp::PlanRows(sh, rows) : tp::PlanCols(sh, cols);
  };
  const std::vector<tp::ByteRun> gu_pq = plan_of(gu_rule, gu_rows, gu_cols, make_shape(tp::Part::kW4Wq, gu_N, gu_K, 0));
  const std::vector<tp::ByteRun> gu_pz =
      plan_of(gu_rule, gu_rows, gu_cols, make_shape(tp::Part::kW4a16Wsz, gu_N, gu_K, gu_kgroup));
  const std::vector<tp::ByteRun> dn_pq = plan_of(dn_rule, dn_rows, dn_cols, make_shape(tp::Part::kW4Wq, dn_N, dn_K, 0));
  const std::vector<tp::ByteRun> dn_pz =
      plan_of(dn_rule, dn_rows, dn_cols, make_shape(tp::Part::kW4a16Wsz, dn_N, dn_K, dn_kgroup));

  const size_t gu_perq = RunsBytes(gu_pq), gu_perz = RunsBytes(gu_pz);
  const size_t dn_perq = RunsBytes(dn_pq), dn_perz = RunsBytes(dn_pz);

  gu_store.layout = Layout::kW4a16;
  gu_store.experts = E;
  gu_store.bits = 0;
  gu_store.N = gu_rn;
  gu_store.K = gu_rk;
  gu_store.w4a16_group = gu_kgroup;
  gu_store.wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * gu_perq);
  gu_store.wsz = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * (gu_perz / 4));

  dn_store.layout = Layout::kW4a16;
  dn_store.experts = E;
  dn_store.bits = 0;
  dn_store.N = dn_rn;
  dn_store.K = dn_rk;
  dn_store.w4a16_group = dn_kgroup;
  dn_store.wq = core::DeviceBuffer<uint8_t>(static_cast<size_t>(E) * dn_perq);
  dn_store.wsz = core::DeviceBuffer<uint32_t>(static_cast<size_t>(E) * (dn_perz / 4));

  for (int64_t e = 0; e < E; ++e) {
    const std::string gub = ExpertBase(prefix, e, "gate_up");
    const std::string dnb = ExpertBase(prefix, e, "down");
    CheckW4a16Shape(r, gub, meta.w4a16.groups.WszName(gub), gu_N, gu_K, gu_kgroup);
    CheckW4a16Shape(r, dnb, meta.w4a16.groups.WszName(dnb), dn_N, dn_K, dn_kgroup);

    QuantLinear qg;
    qg.layout = Layout::kW4a16;
    qg.N = gu_rn;
    qg.K = gu_rk;
    qg.w4a16_group = gu_group;
    qg.wq = core::DeviceBuffer<uint8_t>::View(gu_store.wq.data() + static_cast<size_t>(e) * gu_perq, gu_perq);
    qg.w4a16_wsz =
        core::DeviceBuffer<uint32_t>::View(gu_store.wsz.data() + static_cast<size_t>(e) * (gu_perz / 4), gu_perz / 4);
    experts[static_cast<size_t>(e)].gate_up = std::move(qg);

    QuantLinear qd;
    qd.layout = Layout::kW4a16;
    qd.N = dn_rn;
    qd.K = dn_rk;
    qd.w4a16_group = dn_group;
    qd.wq = core::DeviceBuffer<uint8_t>::View(dn_store.wq.data() + static_cast<size_t>(e) * dn_perq, dn_perq);
    qd.w4a16_wsz =
        core::DeviceBuffer<uint32_t>::View(dn_store.wsz.data() + static_cast<size_t>(e) * (dn_perz / 4), dn_perz / 4);
    experts[static_cast<size_t>(e)].down = std::move(qd);
  }

  const uint64_t gu_wq_disk = static_cast<uint64_t>(gu_N) * static_cast<uint64_t>(gu_K) / 2;
  const uint64_t gu_wsz_disk = static_cast<uint64_t>(gu_N) * (static_cast<uint64_t>(gu_K) / gu_kgroup) * 4;
  const uint64_t dn_wq_disk = static_cast<uint64_t>(dn_N) * static_cast<uint64_t>(dn_K) / 2;
  const uint64_t dn_wsz_disk = static_cast<uint64_t>(dn_N) * (static_cast<uint64_t>(dn_K) / dn_kgroup) * 4;
  const uint64_t per_expert_disk = gu_wq_disk + gu_wsz_disk + dn_wq_disk + dn_wsz_disk;

  const size_t per_expert_out = gu_perq + gu_perz + dn_perq + dn_perz;
  const int64_t batch_e =
      std::max<int64_t>(1, std::min<int64_t>(E, static_cast<int64_t>(AsyncUploader::kSlotBytes / per_expert_out)));
  const hipStream_t s = uploader.Stream();

  for (int64_t e0 = 0; e0 < E; e0 += batch_e) {
    const int64_t n = std::min(batch_e, E - e0);
    uint8_t* slot = nullptr;
    size_t cap = 0;
    const int slot_idx = uploader.AcquireFullSlot(&slot, &cap);
    uint8_t* const p_gu_wq = slot;
    uint8_t* const p_gu_wsz = p_gu_wq + static_cast<size_t>(n) * gu_perq;
    uint8_t* const p_dn_wq = p_gu_wsz + static_cast<size_t>(n) * gu_perz;
    uint8_t* const p_dn_wsz = p_dn_wq + static_cast<size_t>(n) * dn_perq;

    const uint64_t base_off = r.FileOffset(ExpertBase(prefix, e0, "gate_up") + ".w4a16.wq");
    bool contiguous = true;
    for (int64_t j = 0; j < n; ++j) {
      const uint64_t exp_off = base_off + static_cast<uint64_t>(j) * per_expert_disk;
      const std::string gub = ExpertBase(prefix, e0 + j, "gate_up");
      const std::string dnb = ExpertBase(prefix, e0 + j, "down");
      if (r.FileOffset(gub + ".w4a16.wq") != exp_off ||
          r.FileOffset(meta.w4a16.groups.WszName(gub)) != exp_off + gu_wq_disk ||
          r.FileOffset(dnb + ".w4a16.wq") != exp_off + gu_wq_disk + gu_wsz_disk ||
          r.FileOffset(meta.w4a16.groups.WszName(dnb)) != exp_off + gu_wq_disk + gu_wsz_disk + dn_wq_disk) {
        contiguous = false;
        break;
      }
    }

    if (contiguous && expert_share != nullptr && world == 2) {
      const uint64_t seq = ++(*share_seq);
      const uint64_t total_disk = static_cast<uint64_t>(n) * per_expert_disk;
      const uint8_t* const raw = rank == 0
                                     ? expert_share->LeaderReadAndPublish(seq, uploader, r.Path(), base_off, total_disk)
                                     : expert_share->FollowerWait(seq);
      const int64_t n_parts = std::min<int64_t>(uploader.NumWorkers(), n);
      uploader.ParallelFor(n_parts, [&](int /*wid*/, int64_t p) {
        const int64_t j0 = (n * p) / n_parts;
        const int64_t j1 = (n * (p + 1)) / n_parts;
        for (int64_t j = j0; j < j1; ++j) {
          const uint8_t* src = raw + static_cast<size_t>(j) * static_cast<size_t>(per_expert_disk);
          GatherRunsFromSpan(src, gu_wq_disk, gu_pq, p_gu_wq + static_cast<size_t>(j) * gu_perq);
          GatherRunsFromSpan(src + gu_wq_disk, gu_wsz_disk, gu_pz, p_gu_wsz + static_cast<size_t>(j) * gu_perz);
          GatherRunsFromSpan(src + gu_wq_disk + gu_wsz_disk, dn_wq_disk, dn_pq,
                             p_dn_wq + static_cast<size_t>(j) * dn_perq);
          GatherRunsFromSpan(src + gu_wq_disk + gu_wsz_disk + dn_wq_disk, dn_wsz_disk, dn_pz,
                             p_dn_wsz + static_cast<size_t>(j) * dn_perz);
        }
      });
      if (rank != 0) expert_share->FollowerConsumed(seq);
    } else if (contiguous) {
      const int64_t n_parts = std::min<int64_t>(uploader.NumWorkers(), n);
      uploader.ParallelFor(n_parts, [&](int wid, int64_t p) {
        const int64_t j0 = (n * p) / n_parts;
        const int64_t j1 = (n * (p + 1)) / n_parts;
        const int64_t cnt = j1 - j0;
        if (cnt <= 0) return;
        std::vector<uint8_t>& scratch = uploader.WorkerScratch(wid);
        const size_t total_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(per_expert_disk);
        if (scratch.size() < total_bytes) scratch.resize(total_bytes);
        uploader.ReadFileWorker(wid, r.Path(), base_off + static_cast<uint64_t>(j0) * per_expert_disk, total_bytes,
                                scratch.data());
        for (int64_t k = 0; k < cnt; ++k) {
          const int64_t j = j0 + k;
          const uint8_t* src = scratch.data() + static_cast<size_t>(k) * static_cast<size_t>(per_expert_disk);
          GatherRunsFromSpan(src, gu_wq_disk, gu_pq, p_gu_wq + static_cast<size_t>(j) * gu_perq);
          GatherRunsFromSpan(src + gu_wq_disk, gu_wsz_disk, gu_pz, p_gu_wsz + static_cast<size_t>(j) * gu_perz);
          GatherRunsFromSpan(src + gu_wq_disk + gu_wsz_disk, dn_wq_disk, dn_pq,
                             p_dn_wq + static_cast<size_t>(j) * dn_perq);
          GatherRunsFromSpan(src + gu_wq_disk + gu_wsz_disk + dn_wq_disk, dn_wsz_disk, dn_pz,
                             p_dn_wsz + static_cast<size_t>(j) * dn_perz);
        }
      });
    } else {
      uploader.ParallelFor(n, [&](int wid, int64_t j) {
        std::vector<uint8_t>& scratch = uploader.WorkerScratch(wid);
        const size_t max_disk =
            static_cast<size_t>(std::max({gu_wq_disk, gu_wsz_disk, dn_wq_disk, dn_wsz_disk}));
        if (scratch.size() < max_disk) scratch.resize(max_disk);
        const std::string gub = ExpertBase(prefix, e0 + j, "gate_up");
        const std::string dnb = ExpertBase(prefix, e0 + j, "down");

        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(gub + ".w4a16.wq"), gu_wq_disk, scratch.data());
        GatherRunsFromSpan(scratch.data(), gu_wq_disk, gu_pq, p_gu_wq + static_cast<size_t>(j) * gu_perq);

        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(meta.w4a16.groups.WszName(gub)), gu_wsz_disk, scratch.data());
        GatherRunsFromSpan(scratch.data(), gu_wsz_disk, gu_pz, p_gu_wsz + static_cast<size_t>(j) * gu_perz);

        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(dnb + ".w4a16.wq"), dn_wq_disk, scratch.data());
        GatherRunsFromSpan(scratch.data(), dn_wq_disk, dn_pq, p_dn_wq + static_cast<size_t>(j) * dn_perq);

        uploader.ReadFileWorker(wid, r.Path(), r.FileOffset(meta.w4a16.groups.WszName(dnb)), dn_wsz_disk, scratch.data());
        GatherRunsFromSpan(scratch.data(), dn_wsz_disk, dn_pz, p_dn_wsz + static_cast<size_t>(j) * dn_perz);
      });
    }

    R4DX_HIP_CHECK(hipMemcpyAsync(gu_store.wq.data() + static_cast<size_t>(e0) * gu_perq, p_gu_wq,
                                  static_cast<size_t>(n) * gu_perq, hipMemcpyHostToDevice, s));
    R4DX_HIP_CHECK(hipMemcpyAsync(gu_store.wsz.data() + static_cast<size_t>(e0) * (gu_perz / 4), p_gu_wsz,
                                  static_cast<size_t>(n) * gu_perz, hipMemcpyHostToDevice, s));
    R4DX_HIP_CHECK(hipMemcpyAsync(dn_store.wq.data() + static_cast<size_t>(e0) * dn_perq, p_dn_wq,
                                  static_cast<size_t>(n) * dn_perq, hipMemcpyHostToDevice, s));
    R4DX_HIP_CHECK(hipMemcpyAsync(dn_store.wsz.data() + static_cast<size_t>(e0) * (dn_perz / 4), p_dn_wsz,
                                  static_cast<size_t>(n) * dn_perz, hipMemcpyHostToDevice, s));
    uploader.CommitFullSlot(slot_idx);
  }
}

}  // namespace

std::shared_ptr<const core::PinnedBuffer<uint16_t>> Qwen4MoeContainer::LoadEmbeddingHost(const std::string& path) {
  SafetensorsReader reader(Utf8ToWide(path));
  const int64_t n = ElemCountBySize(reader, "text.embed_tokens", 2);
  auto buf = std::make_shared<core::PinnedBuffer<uint16_t>>(static_cast<size_t>(n), hipHostMallocPortable);
  if (FastLoadEnabled()) {
    ParallelReadFile(reader.Path(), reader.FileOffset("text.embed_tokens"), static_cast<uint64_t>(n) * 2, buf->data(),
                     LoadThreadCount(8));
  } else {
    std::memcpy(buf->data(), reader.Data("text.embed_tokens"), static_cast<size_t>(n) * 2);
  }
  return buf;
}

Qwen4MoeContainer Qwen4MoeContainer::LoadShard(const std::string& path, const Qwen4MoeLoadOptions& o) {
  try {
    struct TransportScope {
      std::optional<AsyncUploadScope> async_scope;
      std::optional<core::DirectLoadScope> direct_scope;
      TransportScope() {
        if (FastLoadEnabled()) async_scope.emplace();
        else direct_scope.emplace();
      }
    } transport_scope;
    if (o.tp_world != 2 && o.tp_world != 1) throw std::invalid_argument(kWho + "tp_world must be 1 or 2");
    if (o.tp_rank < 0 || o.tp_rank >= o.tp_world) throw std::invalid_argument(kWho + "tp_rank out of range");
    Qwen4MoeContainer c;
    c.info_ = o.pre_inspected != nullptr ? *o.pre_inspected : Inspect(path, o.layout, o.lm_head_layout);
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
  meta.mxfp8 = CheckMxfp8Choice(c.info_.metadata, path,
                                Qwen4MoeMixedMx(c.info_.metadata, c.info_.body_layout) ? Layout::kMxfp8 : c.info_.body_layout,
                                c.info_.head_layout);
  if (c.info_.iqr || Qwen4MoeHasW8(c.info_.metadata) ||
      c.info_.body_layout == Layout::kW8a16 || c.info_.head_layout == Layout::kW8a16) {
    // docs/qwen4moe-iqr.md: ShardLoader slices w8a16 by whole tiles / group-aligned K runs; v1's TP=1-only rule is LFM2's
    meta.w8a16 = CheckW8a16Choice(c.info_.metadata, path, Layout::kW8a16, Layout::kW8a16, Layout::kBf16, /*tp_world=*/1);
  }
  CheckW4a16GroupTensors(reader, meta.w4a16.groups, path);
  CheckTrellisTensors(reader, meta.trellis, path);
  if (meta.w4a16.check_default_per_linear) LogW4a16Groups(meta.w4a16.groups, path);

  const Layout body = c.info_.body_layout;
  const ModelConfig& gm = c.info_.model_config;  // UNSHARDED generic config tp::RuleFor classifies against
  ShardLoader L(reader, gm, o.tp_world, o.tp_rank, meta);
  int fallbacks = 0;
  const auto lin = [&](const std::string& base, Layout lay, int64_t N, int64_t K) {
    QuantLinear q = L.Linear(base, Qwen4MoeBodyLayoutFor(reader, meta, base, lay), N, K, &fallbacks);
    q.rot128 = std::binary_search(c.info_.rot128.begin(), c.info_.rot128.end(), base);
    return q;
  };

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

  uint64_t share_seq = 0;
  TpExpertBatchShare* const expert_share = (o.tp_world == 2 && TpSharedReadEnabled()) ? o.tp_expert_share.get() : nullptr;
  const auto load_layer = [&](const std::string& b, bool is_qsa, bool has_ple) {
    qwen4moe::LayerWeights lw;
    lw.qsa = is_qsa;
    lw.hc_attn = load_hc(b + "hc.attn.", true);
    lw.hc_mlp = load_hc(b + "hc.mlp.", true);
    if (lw.qsa) {
      QsaWeights a;
      a.qg = lin(b + "attn.qg", body, 2 * qdim, H);
      a.k = lin(b + "attn.k", body, kvdim, H);
      a.v = lin(b + "attn.v", body, kvdim, H);
      a.o = lin(b + "attn.o", body, H, qdim);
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
      g.in_proj_qkv = lin(b + "gdn.in_proj_qkv", body, conv_dim, H);
      g.in_proj_z = lin(b + "gdn.in_proj_z", body, value_dim, H);
      g.in_proj_a = L.Raw<uint16_t>(b + "gdn.in_proj_a");
      g.in_proj_b = L.Raw<uint16_t>(b + "gdn.in_proj_b");
      g.conv1d_weight = L.Raw<uint16_t>(b + "gdn.conv1d_weight");
      g.A_log = L.Raw<float>(b + "gdn.A_log");
      g.dt_bias = L.Raw<float>(b + "gdn.dt_bias");
      g.norm_weight = L.WidenedF32(b + "gdn.norm_weight");
      g.out_proj = lin(b + "gdn.out_proj", body, H, value_dim);
      lw.gdn = std::move(g);
    }
    MoeWeights& m = lw.moe;
    m.router = L.Raw<uint16_t>(b + "moe.router");
    m.shared_gate = L.Raw<uint16_t>(b + "moe.shared_gate");
    const Layout shared_layout = c.info_.iqr ? Layout::kW8a16 : Layout::kBf16;
    m.shared.gate = lin(b + "moe.shared.gate", shared_layout, Si, H);
    m.shared.up = lin(b + "moe.shared.up", shared_layout, Si, H);
    m.shared.down = lin(b + "moe.shared.down", shared_layout, H, Si);
    m.experts.resize(static_cast<size_t>(cfg.num_experts));
    if (c.info_.iqr) {
      LoadIqrExpertClassSharded(reader, gm, cfg, o.tp_world, o.tp_rank, b, "gate_up", 2 * I, H, m.gate_up_store, m.experts,
                                &ExpertLinears::gate_up);
      LoadIqrExpertClassSharded(reader, gm, cfg, o.tp_world, o.tp_rank, b, "down", H, I, m.down_store, m.experts,
                                &ExpertLinears::down);
    } else {
    AsyncUploader* uploader = AsyncUploadScope::Current();
    const bool fast_w4 = uploader != nullptr && body == Layout::kW4a16 &&
                         HasLayout(reader, meta, ExpertBase(b, 0, "gate_up"), Layout::kW4a16) &&
                         HasLayout(reader, meta, ExpertBase(b, 0, "down"), Layout::kW4a16);
    if (fast_w4) {
      LoadLayerExpertsShardedW4a16Fast(reader, meta, gm, cfg, o.tp_world, o.tp_rank, b, 2 * I, H, H, I,
                                       m.gate_up_store, m.down_store, m.experts, *uploader, expert_share, &share_seq);
    } else {
      LoadExpertClassSharded(reader, meta, gm, body, cfg, o.tp_world, o.tp_rank, b, "gate_up", 2 * I, H,
                             m.gate_up_store, m.experts, &ExpertLinears::gate_up, &fallbacks);
      LoadExpertClassSharded(reader, meta, gm, body, cfg, o.tp_world, o.tp_rank, b, "down", H, I, m.down_store,
                             m.experts, &ExpertLinears::down, &fallbacks);
    }
    }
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

  if (o.load_head || o.load_hc_final) {
    c.hc_final_ = load_hc("text.hc_final.", false);
    c.has_hc_final_ = true;
  }
  if (o.load_head) {
    c.lm_head_ = lin("lm_head", c.info_.head_layout, cfg.vocab_size, H);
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
  const ShardLoadStats& st = L.Stats();
  std::fprintf(stderr,
               "[r4dx::model::Qwen4MoeContainer] rank %d/%d: %d tensors sliced, %d replicated, %.3f GiB uploaded by the shard loader\n",
               o.tp_rank, o.tp_world, st.sharded, st.replicated,
               static_cast<double>(st.uploaded_bytes) / (1024.0 * 1024.0 * 1024.0));
  return c;
  } catch (...) {
    if (o.tp_expert_share) o.tp_expert_share->Fail();
    throw;
  }
}

}  // namespace r4dx::model
