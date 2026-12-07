// Qwen4MoeTpModel: copy-adapted from qwen35moe_tp_model.cpp (DFlash2 and MTP wired up, exclusive of each other). Vision:
// rank 0 owns the tower (docs/tp.md 8.3), the merged rows are host rows both ranks splice.
#include "qwen4moe_tp_model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "async_uploader.h"
#include "model.h"                    // ModelOptions
#include "qwen4moe_hybrid_budget.h"
#include "qwen4moe_local_text_model.h"  // MakeQwen4MoeModelOptions
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/direct_storage.hpp"
#include "r4dx/core/error.hpp"
#include "tp/tp_comm_noop.h"
#include "tp/tp_submit.h"

extern "C" __declspec(dllimport) long __stdcall SetThreadDescription(void* thread, const wchar_t* description);
extern "C" __declspec(dllimport) void* __stdcall GetCurrentThread();

namespace r4dx::model {

namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr std::chrono::seconds kShutdownWait{30};

const char* ModeName(TpOptions::Mode m) {
  switch (m) {
    case TpOptions::Mode::kReal: return "real";
    case TpOptions::Mode::kEmulate: return "emulate";
    case TpOptions::Mode::kNoop: return "noop";
  }
  return "?";
}

std::string WhatOf(const std::exception_ptr& e) {
  try {
    std::rethrow_exception(e);
  } catch (const std::exception& x) {
    return x.what();
  } catch (...) {
    return "unknown exception";
  }
}

bool IsTpAborted(const std::exception_ptr& e) {
  try {
    std::rethrow_exception(e);
  } catch (const core::TpAbortedError&) {
    return true;
  } catch (...) {
    return false;
  }
}

int VisibleDeviceCount() {
  int n = 0;
  hipError_t err = hipSuccess;
  std::thread t([&] {
    err = hipGetDeviceCount(&n);
    (void)hipGetLastError();
  });
  t.join();
  if (err != hipSuccess) n = 0;
  return n;
}

std::string GetEnvVar(const char* name) {
  char* v = nullptr;
  size_t len = 0;
  std::string out;
  if (_dupenv_s(&v, &len, name) == 0 && v != nullptr) out = v;
  std::free(v);
  return out;
}

std::string HipVisibleDevices() { return GetEnvVar("HIP_VISIBLE_DEVICES"); }

void ParseTpFaultEnv(const std::string& value, TpOptions* tp) {
  const auto malformed = [&value] {
    return std::invalid_argument("Qwen4MoeTpModel::Load: R4DX_TP_FAULT must be \"<rank>:<n>:<kind>\" (three non-negative "
                                 "integers, e.g. 1:3000:1), got \"" + value + "\"");
  };
  int64_t field[3] = {0, 0, 0};
  size_t start = 0;
  for (int i = 0; i < 3; ++i) {
    const size_t end = i < 2 ? value.find(':', start) : value.size();
    if (end == std::string::npos) throw malformed();
    const std::string item = value.substr(start, end - start);
    if (item.empty() || item.size() > 12 || item.find_first_not_of("0123456789") != std::string::npos) throw malformed();
    field[i] = std::stoll(item);
    start = end + 1;
  }
  if (field[0] > 1 || field[2] > 1) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: R4DX_TP_FAULT \"" + value + "\": rank and kind must be 0 or 1");
  }
  tp->fault_rank = static_cast<int>(field[0]);
  tp->fault_at_allreduce = field[1];
  tp->fault_kind = static_cast<int>(field[2]);
}

struct DeviceProbe {
  std::string name, arch;
  int pci_domain = -1, pci_bus = -1, pci_device = -1;
  int can_map_host = 0;
  size_t total = 0, free_bytes = 0;
  uint64_t dxgi_budget = 0, dxgi_usage = 0;
  bool dxgi_ok = false;
  int wall_clock_khz = 0;

  uint64_t EffectiveFreeBytes() const {
    if (!dxgi_ok) return static_cast<uint64_t>(free_bytes);
    const uint64_t dxgi_free = dxgi_budget > dxgi_usage ? dxgi_budget - dxgi_usage : 0;
    return std::min<uint64_t>(static_cast<uint64_t>(free_bytes), dxgi_free);
  }
};

}  // namespace

// ---- load ---------------------------------------------------------------------------------------

std::unique_ptr<Qwen4MoeTpModel> Qwen4MoeTpModel::Load(const ModelOptions& opts, const TpOptions& tp_arg) {
  const bool load_prof = LoadProfileEnabled();
  const auto t_load0 = std::chrono::steady_clock::now();
  const auto ms_since = [](std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
  };
  TpOptions tp = tp_arg;
  const std::string fault_env = GetEnvVar("R4DX_TP_FAULT");
  if (!fault_env.empty()) {
    if (tp.fault_rank == -1) {
      ParseTpFaultEnv(fault_env, &tp);
    } else {
      std::fprintf(stderr, "[r4dx-tp] R4DX_TP_FAULT=%s ignored: TpOptions already arms a fault\n", fault_env.c_str());
    }
  }
  if (tp.world != 2) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: TpOptions::world must be 2, got " + std::to_string(tp.world));
  }
  {
    const TpRankOptions d;
    if (opts.tp.world != d.world || opts.tp.rank != d.rank || opts.tp.comm != nullptr || opts.tp.shared_embed_host ||
        opts.tp.embed_device_resident_decided != -1 || !opts.tp.vision_weights_on_this_rank ||
        opts.tp.dflash_codebooks) {
      throw std::invalid_argument("Qwen4MoeTpModel::Load: ModelOptions::tp must be default -- Qwen4MoeTpModel fills in every "
                                  "rank's options itself");
    }
  }
  Qwen4MoeModelOptions g = MakeQwen4MoeModelOptions(opts);
  // DFlash2 under TP: every rank loads the (small) drafter next to its shard and runs it redundantly on the replicated taps; the codebooks are read
  // ONCE here, on the facade thread (CPU only), and shared.
  if (!g.dflash_container.empty()) g.dflash_codebooks = DflashDraft::LoadHostCodebooks(g.dflash_container);
  if (g.mtp_draft_k > 7) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: --mtp must be <= 7 under tensor parallelism (got " +
                                std::to_string(g.mtp_draft_k) + ")");
  }
  const int64_t warmup_positions = Qwen4MoeModel::WarmupPositions();
  if (g.max_ctx > 0 && g.max_ctx < warmup_positions) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: --max-ctx must be at least " + std::to_string(warmup_positions) +
                                " under tensor parallelism (the load-time warm-up prefills a full chunk and decodes), got " +
                                std::to_string(g.max_ctx));
  }
  if (tp.ar_timeout_ms < tp::kArTimeoutMinMs || tp.ar_timeout_ms > tp::kArTimeoutMaxMs) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: ar_timeout_ms must be in [10, 1500], got " +
                                std::to_string(tp.ar_timeout_ms));
  }
  (void)tp::MailboxLayout::Make(tp.ar_nb_small, tp.ar_nb_large);
  if (tp.submit_layers < 0 || tp.submit_layers > 64 || tp.max_inflight_units < 0 || tp.max_inflight_units > 64) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: submit_layers and max_inflight_units must be in [0, 64], got " +
                                std::to_string(tp.submit_layers) + " and " + std::to_string(tp.max_inflight_units));
  }
  const bool noop = tp.mode == TpOptions::Mode::kNoop;
  const bool real = tp.mode == TpOptions::Mode::kReal;
  if (noop && (tp.noop_rank < 0 || tp.noop_rank >= tp.world)) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: noop_rank must be 0 or 1, got " + std::to_string(tp.noop_rank));
  }
  if (!noop && tp.noop_rank != 0) {
    throw std::invalid_argument("Qwen4MoeTpModel::Load: noop_rank is a --tp-mode noop option");
  }
  if (tp.fault_rank != -1) {
    if (tp.fault_rank < 0 || tp.fault_rank >= tp.world || tp.fault_at_allreduce <= 0 ||
        (tp.fault_kind != tp::kFaultThrow && tp.fault_kind != tp::kFaultStall)) {
      throw std::invalid_argument("Qwen4MoeTpModel::Load: fault injection needs 0 <= fault_rank < 2, fault_at_allreduce > 0 "
                                  "and fault_kind 0 or 1");
    }
    if (noop) {
      throw std::invalid_argument("Qwen4MoeTpModel::Load: fault injection needs a real transport or the emulated one "
                                  "(--tp-mode emulate); NoopComm moves nothing to fault");
    }
    std::fprintf(stderr,
                 "[r4dx-tp] *** FAULT INJECTION ARMED%s: rank %d will %s at its all-reduce #%lld after warm-up "
                 "(test-only) ***\n",
                 tp.fault_rank == tp_arg.fault_rank ? "" : " (R4DX_TP_FAULT)", tp.fault_rank,
                 tp.fault_kind == tp::kFaultThrow ? "throw" : "stall 700 ms", static_cast<long long>(tp.fault_at_allreduce));
  }

  const int visible = VisibleDeviceCount();
  if (visible < 1) throw core::TpError("Qwen4MoeTpModel::Load: no visible HIP device");
  std::vector<int> devices;
  if (real) {
    if (visible < 2) {
      const std::string hvd = HipVisibleDevices();
      throw core::TpError("Qwen4MoeTpModel::Load: --tp 2 --tp-mode real needs two visible HIP devices; HIP_VISIBLE_DEVICES=" +
                          (hvd.empty() ? std::string("<unset>") : hvd) + " exposes " + std::to_string(visible) +
                          ". Unset it (or set it to 0,1).");
    }
    if (tp.devices.empty()) {
      devices = {visible - 1, visible - 2};
    } else if (tp.devices.size() != 2 || tp.devices[0] == tp.devices[1]) {
      throw std::invalid_argument("Qwen4MoeTpModel::Load: --tp-mode real needs --tp-devices with two different ordinals "
                                  "(rank 0, rank 1), or auto");
    } else {
      devices = tp.devices;
    }
  } else {
    int device = visible - 1;
    if (!tp.devices.empty()) {
      if (tp.devices.size() > 2 || (tp.devices.size() == 2 && (noop || tp.devices[0] != tp.devices[1]))) {
        throw std::invalid_argument(std::string("Qwen4MoeTpModel::Load: --tp-mode ") + ModeName(tp.mode) +
                                    " runs on ONE device; give --tp-devices a single ordinal");
      }
      device = tp.devices[0];
    }
    devices.assign(noop ? 1 : 2, device);
  }
  for (int d : devices) {
    if (d < 0 || d >= visible) {
      throw std::invalid_argument("Qwen4MoeTpModel::Load: HIP device " + std::to_string(d) + " is not visible (" +
                                  std::to_string(visible) + " visible device(s))");
    }
  }
  if (real && tp.fault_rank != -1 && tp.fault_kind == tp::kFaultStall &&
      devices[static_cast<size_t>(1 - tp.fault_rank)] == 0) {
    std::fprintf(stderr,
                 "[r4dx-tp] WARNING: the stall fault on rank %d makes rank %d's all-reduce spin for up to %d ms on HIP "
                 "device 0 (with HIP_VISIBLE_DEVICES unset, the desktop card, which cannot preempt compute)\n",
                 tp.fault_rank, 1 - tp.fault_rank, tp.ar_timeout_ms);
  }

  const int n_slots = noop ? 1 : 2;
  std::vector<DeviceProbe> probe(static_cast<size_t>(n_slots));
  std::vector<double> clock_khz(static_cast<size_t>(n_slots), 0.0);
  double latency_us = -1.0;
  struct Caps {
    std::string id;
    int64_t layers = 0, vocab = 0, hidden = 0;
  };
  std::vector<Caps> caps(static_cast<size_t>(n_slots));
  ModelConfig rank0_global_config;
  std::shared_ptr<const core::PinnedBuffer<uint16_t>> shared_embed;

  std::unique_ptr<Qwen4MoeTpModel> m(new Qwen4MoeTpModel());
  m->lopts_ = g;
  m->tp_ = tp;
  m->stall_limit_ = noop ? tp::ProgressWatchdog::kNoStallLimit : std::chrono::milliseconds(60000);
  const auto kNoStall = tp::ProgressWatchdog::kNoStallLimit;

  for (int i = 0; i < n_slots; ++i) {
    auto s = std::make_unique<RankSlot>();
    s->index = i;
    s->rank = noop ? tp.noop_rank : i;
    s->device = devices[static_cast<size_t>(i)];
    const int dev = s->device, rank = s->rank;
    s->worker = std::make_unique<tp::RankWorker>(
        rank,
        [dev, rank] {
          R4DX_HIP_CHECK(hipSetDevice(dev));
          const std::wstring name = L"r4dx-tp-rank" + std::to_wstring(rank);
          (void)SetThreadDescription(GetCurrentThread(), name.c_str());
        },
        &m->done_, m->timing_);
    m->ranks_.push_back(std::move(s));
  }

  const auto t_probe0 = std::chrono::steady_clock::now();
  m->Run(m->AllSlots(),
         [&](RankSlot& s) {
           hipDeviceProp_t p;
           R4DX_HIP_CHECK(hipGetDeviceProperties(&p, s.device));
           DeviceProbe& d = probe[static_cast<size_t>(s.index)];
           d.name = p.name;
           d.arch = p.gcnArchName;
           d.pci_domain = p.pciDomainID;
           d.pci_bus = p.pciBusID;
           d.pci_device = p.pciDeviceID;
           d.can_map_host = p.canMapHostMemory;
           R4DX_HIP_CHECK(hipDeviceGetAttribute(&d.wall_clock_khz, hipDeviceAttributeWallClockRate, s.device));
           R4DX_HIP_CHECK(hipMemGetInfo(&d.free_bytes, &d.total));
           const core::LocalVramBudget b = core::QueryLocalVramBudget(s.device);
           d.dxgi_ok = b.ok;
           d.dxgi_budget = b.budget_bytes;
           d.dxgi_usage = b.usage_bytes;
         },
         CmdKind::kPlain, kNoStall);
  for (const auto& s : m->ranks_) {
    const DeviceProbe& d = probe[static_cast<size_t>(s->index)];
    if (d.dxgi_ok) {
      std::fprintf(stderr,
                   "[r4dx-tp] rank %d -> HIP device %d (%s, %s, pci %02x:%02x, %.2f/%.2f GiB free, dxgi %.2f GiB avail) "
                   "[mode %s, qwen4_moe]\n",
                   s->rank, s->device, d.name.c_str(), d.arch.c_str(), d.pci_bus, d.pci_device,
                   static_cast<double>(d.free_bytes) / kGiB, static_cast<double>(d.total) / kGiB,
                   static_cast<double>(d.EffectiveFreeBytes()) / kGiB, ModeName(tp.mode));
    } else {
      std::fprintf(stderr, "[r4dx-tp] rank %d -> HIP device %d (%s, %s, pci %02x:%02x, %.2f/%.2f GiB free) [mode %s, qwen4_moe]\n",
                   s->rank, s->device, d.name.c_str(), d.arch.c_str(), d.pci_bus, d.pci_device,
                   static_cast<double>(d.free_bytes) / kGiB, static_cast<double>(d.total) / kGiB, ModeName(tp.mode));
    }
  }
  if (real) {
    const DeviceProbe &a = probe[0], &b = probe[1];
    if (a.pci_domain == b.pci_domain && a.pci_bus == b.pci_bus) {
      throw core::TpError("Qwen4MoeTpModel::Load: --tp-mode real needs two physical GPUs, but HIP devices " +
                          std::to_string(devices[0]) + " and " + std::to_string(devices[1]) +
                          " are the same one (pci bus " + std::to_string(a.pci_bus) +
                          "); for both ranks on one device use --tp-mode emulate");
    }
    if (a.arch != b.arch) {
      throw core::TpError("Qwen4MoeTpModel::Load: --tp-mode real needs two GPUs of the same architecture, got " + a.arch +
                          " (HIP device " + std::to_string(devices[0]) + ") and " + b.arch + " (HIP device " +
                          std::to_string(devices[1]) + ")");
    }
    for (size_t i = 0; i < probe.size(); ++i) {
      if (probe[i].can_map_host != 1) {
        throw core::TpError("Qwen4MoeTpModel::Load: HIP device " + std::to_string(devices[i]) +
                            " cannot map host memory (canMapHostMemory = 0); the two-GPU all-reduce needs it");
      }
    }
    m->Run(m->AllSlots(), [&](RankSlot& s) { clock_khz[static_cast<size_t>(s.index)] = tp::CheckWallClockRate(); },
           CmdKind::kPlain, kNoStall);
    for (const auto& s : m->ranks_) {
      const size_t i = static_cast<size_t>(s->index);
      std::fprintf(stderr, "[r4dx-tp] rank %d: device wall clock %.0f kHz measured (%d kHz reported)\n", s->rank,
                   clock_khz[i], probe[i].wall_clock_khz);
    }
  }

  const double probe_ms = ms_since(t_probe0);
  const auto t_comm0 = std::chrono::steady_clock::now();
  if (noop) {
    m->Run(m->AllSlots(), [&](RankSlot& s) { s.noop = tp::MakeNoopComm(tp.world, s.rank); }, CmdKind::kPlain, kNoStall);
  } else {
    m->group_ = tp::TpGroup::Create(real ? tp::TpGroup::Mode::kReal : tp::TpGroup::Mode::kEmulate, tp.world,
                                    tp::TpGroup::Geometry{tp.ar_nb_small, tp.ar_nb_large}, tp.ar_timeout_ms);
    tp::TpGroup* const group = m->group_.get();
    if (real) {
      m->Run({0}, [group](RankSlot&) { group->AllocateMailbox(); }, CmdKind::kPlain, kNoStall);
    }
    m->Run(m->AllSlots(), [group](RankSlot& s) { s.endpoint = group->CreateEndpoint(s.rank, &s.worker->Heartbeat()); },
           CmdKind::kPlain, kNoStall);
  }
  for (const auto& s : m->ranks_) s->facade_comm = s->Comm();
  std::fprintf(stderr, "[r4dx-tp] comm group ready (%s)\n", ModeName(tp.mode));

  const double comm_ms = ms_since(t_comm0);
  const auto t_embed0 = std::chrono::steady_clock::now();
  m->Run({0}, [&](RankSlot&) { shared_embed = Qwen4MoeContainer::LoadEmbeddingHost(g.container_path); }, CmdKind::kPlain, kNoStall);
  std::fprintf(stderr, "[r4dx-tp] text.embed_tokens: %.2f GiB pinned, shared by both ranks\n",
               static_cast<double>(shared_embed->bytes()) / kGiB);
  const double embed_ms = ms_since(t_embed0);

  const auto t_insp0 = std::chrono::steady_clock::now();
  const Qwen4MoeContainerInfo tp_info = Qwen4MoeContainer::Inspect(g.container_path, g.layout, g.lm_head_layout);
  const double inspect_ms = ms_since(t_insp0);

  // One n-gram reader for both ranks (they read the same rows); R4DX_Q4_NGRAM_SHARE=0 gives each rank its own again.
  const auto t_ranks0 = std::chrono::steady_clock::now();
  std::shared_ptr<Qwen4MoeNgramShare> ngram_share;
  if (const std::string e = GetEnvVar("R4DX_Q4_NGRAM_SHARE"); e != "0") ngram_share = std::make_shared<Qwen4MoeNgramShare>();
  std::shared_ptr<TpExpertBatchShare> expert_share;
  if (!noop && TpSharedReadEnabled()) expert_share = std::make_shared<TpExpertBatchShare>();
  // docs/qwen4moe-hybrid.md: R4DX_Q4_HYBRID=auto|on|<k> prefills prompts of >= R4DX_Q4_HYBRID_MIN rows (default 8192)
  // as a two-GPU layer pipeline over both ranks' shards, then decodes as --tp 2. "auto" / "on" picks the split from
  // measured free VRAM (DXGI local budget + hipMemGetInfo) and falls back cleanly to TP2 if it does not fit.
  int64_t hybrid_split = g.hybrid_split;
  bool hybrid_auto = false;
  if (const std::string e = GetEnvVar("R4DX_Q4_HYBRID"); !e.empty()) {
    if (e == "0" || e == "off") {
      hybrid_split = 0;
    } else if (e == "on" || e == "auto") {
      hybrid_auto = true;
    } else {
      hybrid_split = std::stoll(e);
    }
  }
  if (hybrid_auto) {
    if (noop) {
      std::fprintf(stderr, "[r4dx-tp] hybrid prefill disabled (noop transport); using TP2\n");
    } else if (g.mtp_draft_k > 0 || g.batch_slots > 0) {
      std::fprintf(stderr,
                   "[r4dx-tp] hybrid prefill disabled (unsupported with MTP or batch_slots); using TP2\n");
    } else {
      const Qwen4MoeConfig& qcfg = tp_info.config;
      const int64_t L = tp_info.layers_present;
      qwen4moe::HybridSplitInput hi;
      hi.num_layers = L;
      if (!g.dflash_container.empty()) hi.fixed_overhead_bytes += static_cast<int64_t>(0.5 * kGiB);
      for (int64_t p : qcfg.ple_layer_indices) {
        if (p < L) hi.max_ple_layer = std::max(hi.max_ple_layer, p);
      }
      hi.rank_layer_bytes.resize(static_cast<size_t>(L));
      hi.comp_layer_bytes.resize(static_cast<size_t>(L));
      hi.is_qsa.resize(static_cast<size_t>(L));
      for (int64_t l = 0; l < L; ++l) {
        const Qwen4MoeLayerBytes& lb = tp_info.layer_bytes[static_cast<size_t>(l)];
        const int64_t sharded_half = (lb.mixer + lb.dense + lb.experts + lb.tickets + 1) / 2;
        hi.rank_layer_bytes[static_cast<size_t>(l)] = lb.hc + lb.ple + sharded_half;
        hi.comp_layer_bytes[static_cast<size_t>(l)] = lb.hc + sharded_half;  // complement skips PLE
        hi.is_qsa[static_cast<size_t>(l)] = qcfg.IsQsaLayer(l);
      }
      hi.tail_bytes = tp_info.hc_final_bytes + (tp_info.lm_head_bytes + 1) / 2;
      const int64_t eff_ctx = g.max_ctx > 0 ? g.max_ctx : qcfg.max_position_embeddings;
      hi.qsa_bytes_per_layer = qwen4moe::EstimateQsaBytesPerLayer(
          eff_ctx, std::max<int64_t>(1, qcfg.num_key_value_heads / 2), qcfg.head_dim, qcfg.indexer_head_dim,
          qcfg.indexer_compress_ratio);
      for (const auto& s : m->ranks_) {
        hi.free_bytes[s->rank] = static_cast<int64_t>(probe[static_cast<size_t>(s->index)].EffectiveFreeBytes());
      }
      const qwen4moe::HybridSplitPlan plan = qwen4moe::ChooseHybridSplit(hi);
      if (plan.split > 0) {
        hybrid_split = plan.split;
        std::fprintf(stderr,
                     "[r4dx-tp] hybrid auto-split: k=%lld (est. rank 0 %.2f/%.2f GiB, rank 1 %.2f/%.2f GiB; "
                     "planned free %.2f / %.2f GiB)\n",
                     static_cast<long long>(plan.split),
                     static_cast<double>(plan.needed_bytes[0]) / kGiB, static_cast<double>(hi.free_bytes[0]) / kGiB,
                     static_cast<double>(plan.needed_bytes[1]) / kGiB, static_cast<double>(hi.free_bytes[1]) / kGiB,
                     static_cast<double>(plan.free_after_bytes[0]) / kGiB,
                     static_cast<double>(plan.free_after_bytes[1]) / kGiB);
      } else {
        std::fprintf(stderr, "[r4dx-tp] hybrid prefill disabled (%s); using TP2\n", plan.reason.c_str());
      }
    }
  }
  if (hybrid_split > 0) {
    if (noop) throw std::invalid_argument("Qwen4MoeTpModel::Load: hybrid prefill needs a real or emulated transport");
    m->hybrid_ = std::make_shared<Qwen4MoeHybridShared>();
    for (const auto& s : m->ranks_) m->hybrid_->heartbeat[s->rank] = &s->worker->Heartbeat();
    if (const std::string e = GetEnvVar("R4DX_Q4_HYBRID_MIN"); !e.empty()) m->hybrid_min_rows_ = std::stoll(e);
    std::fprintf(stderr, "[r4dx-tp] hybrid prefill: layers [0, %lld) on rank 0, [%lld, %lld) on rank 1, prompts >= %lld rows\n",
                 static_cast<long long>(hybrid_split), static_cast<long long>(hybrid_split),
                 static_cast<long long>(tp_info.layers_present), static_cast<long long>(m->hybrid_min_rows_));
  }
  m->Run(m->AllSlots(),
         [&](RankSlot& s) {
           Qwen4MoeModelOptions ro = g;
           ro.hybrid_split = hybrid_split;
           ro.hybrid = m->hybrid_;
           ro.ngram_share = ngram_share;
           ro.tp_world = tp.world;
           ro.tp_rank = s.rank;
           ro.tp_device = s.device;
           ro.tp_comm = s.Comm();
           ro.tp_submit_layers = tp.submit_layers;
           ro.tp_max_inflight_units = tp.max_inflight_units;
           ro.shared_embed_host = shared_embed;
           ro.pre_inspected = &tp_info;
           ro.tp_expert_share = expert_share;
           ro.vision_load_tower = s.rank == 0;  // one tower; host rows feed both ranks
           try {
             s.model = Qwen4MoeModel::Load(ro);
           } catch (...) {
             if (expert_share) expert_share->Fail();
             throw;
           }
           std::fprintf(stderr, "[r4dx-tp] rank %d: model loaded\n", s.rank);
         },
         CmdKind::kPlain, kNoStall);
  const double ranks_ms = ms_since(t_ranks0);
  const auto t_selftest0 = std::chrono::steady_clock::now();

  m->Run(m->AllSlots(),
         [&](RankSlot& s) {
           core::TpComm* c = s.Comm();
           c->SelfTest();
           {
             s.aux_stream.emplace();
             const hipStream_t st = s.aux_stream->get();
             constexpr int kIters = 200;
             const int64_t kElems = s.model->Config().hidden_size;  // 2048 -> 4 KiB
             core::DeviceBuffer<uint16_t> buf(static_cast<size_t>(kElems));
             R4DX_HIP_CHECK(hipMemsetAsync(buf.data(), 0, buf.bytes(), st));
             hipEvent_t e0 = nullptr, e1 = nullptr;
             const bool timer = s.index == 0;
             if (timer) {
               R4DX_HIP_CHECK(hipEventCreate(&e0));
               R4DX_HIP_CHECK(hipEventCreate(&e1));
               R4DX_HIP_CHECK(hipEventRecord(e0, st));
             }
             for (int i = 0; i < kIters; ++i) c->AllReduceSumBf16(buf.data(), kElems, st);
             if (timer) R4DX_HIP_CHECK(hipEventRecord(e1, st));
             if (!tp::SyncWithWatchdog(st)) throw core::TpTimeoutError("tp: warm-up latency sample stuck > 30 s");
             if (timer) {
               float ms = 0.0f;
               R4DX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
               (void)hipEventDestroy(e0);
               (void)hipEventDestroy(e1);
               latency_us = 1000.0 * static_cast<double>(ms) / kIters;
             }
             c->CheckHealthy();
           }
           c->SetAllReduceTimeoutMs(tp::kArTimeoutMaxMs);
           s.model->TpWarmup();
           c->SetAllReduceTimeoutMs(tp.ar_timeout_ms);
         },
         CmdKind::kCollective);
  std::fprintf(stderr, "[r4dx-tp] all-reduce self-test OK (%s), isolated L(4 KiB) = %.2f us\n", ModeName(tp.mode),
               latency_us);
  const double selftest_ms = ms_since(t_selftest0);
  if (load_prof) {
    std::fprintf(stderr,
                 "[r4dx::load_profile] Qwen4MoeTpModel::Load: total %.1f ms | probe %.1f | comm %.1f | embed %.1f | "
                 "inspect %.1f | ranks_load %.1f | selftest+warmup %.1f\n",
                 ms_since(t_load0), probe_ms, comm_ms, embed_ms, inspect_ms, ranks_ms, selftest_ms);
  }

  m->Run(m->AllSlots(),
         [&](RankSlot& s) {
           const Qwen4MoeModel& mm = *s.model;
           Caps& c = caps[static_cast<size_t>(s.index)];
           c.id = mm.ModelId();
           c.layers = mm.NumLoadedLayers();
           c.vocab = mm.Config().vocab_size;
           c.hidden = mm.Config().hidden_size;
           if (s.index == 0) rank0_global_config = mm.GenericConfig();
         },
         CmdKind::kPlain, kNoStall);
  m->global_config_ = rank0_global_config;
  for (size_t i = 1; i < caps.size(); ++i) {
    const Caps &a = caps[0], &b = caps[i];
    if (a.id != b.id || a.layers != b.layers || a.vocab != b.vocab || a.hidden != b.hidden) {
      throw core::TpDivergenceError("Qwen4MoeTpModel::Load: the ranks disagree on the loaded model's identity");
    }
  }
  m->model_id_ = caps[0].id;
  m->num_loaded_layers_ = caps[0].layers;
  m->cached_position_ = 0;
  m->cached_fallback_rows_ = 0;
  m->mtp_enabled_ = (g.mtp_draft_k > 0);
  m->dflash_enabled_ = !g.dflash_container.empty();
  for (const auto& s : m->ranks_) {
    if (s->rank != 0 || !s->model) continue;
    m->vision_slot_ = s->index;
    m->has_vision_ = s->model->HasVision();
    m->image_token_id_ = s->model->ImageTokenId();
    m->video_token_id_ = s->model->VideoTokenId();
    m->vision_merge_ = s->model->VisionMergeSize();
  }

  if (tp.fault_rank >= 0) m->ArmFaultInjection(tp.fault_rank, tp.fault_at_allreduce, tp.fault_kind);
  m->state_ = State::kReady;
  return m;
}

// ---- shutdown -----------------------------------------------------------------------------------

Qwen4MoeTpModel::~Qwen4MoeTpModel() {
  if (ranks_.empty()) return;
  if (state_ != State::kReady) AbortAllFromFacade(core::kAbortShutdown, "tp: shutdown");
  const auto wait_idle = [&](const char* what) {
    std::unique_lock<std::mutex> lk(done_.mu);
    const bool ok = done_.cv.wait_until(lk, std::chrono::steady_clock::now() + kShutdownWait, [&] {
      for (const auto& s : ranks_) {
        if (!s->worker->Idle()) return false;
      }
      return true;
    });
    if (!ok) {
      lk.unlock();
      for (const auto& s : ranks_) {
        if (!s->worker->Idle()) {
          std::fprintf(stderr, "[r4dx-tp] rank %d did not finish in 30 s at shutdown (%s)\n", s->rank, what);
        }
      }
      std::fflush(stderr);
      std::quick_exit(3);
    }
  };
  wait_idle("running command");
  for (const auto& s : ranks_) {
    RankSlot* sp = s.get();
    sp->worker->Post([sp] {
      try {
        if (sp->endpoint) sp->endpoint->SyncStreams();
      } catch (...) {
      }
    });
  }
  wait_idle("stream drain");
  for (const auto& s : ranks_) {
    s->facade_comm = nullptr;
    RankSlot* sp = s.get();
    sp->worker->Post([sp] {
      sp->model.reset();
      sp->endpoint.reset();
      sp->noop.reset();
      sp->aux_stream.reset();
      (void)hipDeviceSynchronize();
    });
  }
  wait_idle("teardown");
  for (const auto& s : ranks_) (void)s->worker->TakeError();
  if (hybrid_ != nullptr) {
    std::shared_ptr<Qwen4MoeHybridShared>* hy = &hybrid_;
    ranks_[0]->worker->Post([hy] { hy->reset(); });
    wait_idle("hybrid free");
    (void)ranks_[0]->worker->TakeError();
  }
  if (group_ != nullptr) {
    std::unique_ptr<tp::TpGroup>* g = &group_;
    ranks_[0]->worker->Post([g] { g->reset(); });
    wait_idle("mailbox free");
    (void)ranks_[0]->worker->TakeError();
  }
  ranks_.clear();
}

// ---- command plumbing ---------------------------------------------------------------------------

std::vector<int> Qwen4MoeTpModel::AllSlots() const {
  std::vector<int> v;
  for (const auto& s : ranks_) v.push_back(s->index);
  return v;
}

void Qwen4MoeTpModel::Run(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind,
                          std::chrono::milliseconds stall) {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  auto shared = std::make_shared<std::function<void(RankSlot&)>>(body);
  std::vector<tp::RankWorker*> workers;
  for (int i : slots) {
    RankSlot* s = ranks_[static_cast<size_t>(i)].get();
    workers.push_back(s->worker.get());
    s->worker->Post([shared, s, kind] {
      try {
        (*shared)(*s);
        if (kind == CmdKind::kCollective) {
          if (core::TpComm* c = s->Comm()) c->CheckHealthy();
        }
      } catch (...) {
        if (kind == CmdKind::kCollective) {
          const std::exception_ptr e = std::current_exception();
          if (!IsTpAborted(e)) {
            if (core::TpComm* c = s->Comm()) c->Abort(core::kAbortHost, WhatOf(e));
          }
        }
        throw;
      }
    });
  }
  tp::ProgressWatchdog watchdog(stall);
  if (tp::WaitAllIdle(workers, done_, timing_, watchdog) == tp::WaitResult::kStalled) {
    state_ = State::kFatal;
    AbortAllFromFacade(core::kAbortShutdown, "tp: progress watchdog -- no rank made progress; the group is fatal");
    for (int i : slots) {
      const RankSlot& s = *ranks_[static_cast<size_t>(i)];
      std::fprintf(stderr, "[r4dx-tp] rank %d (dev %d): no progress for %lld s -- posted %llu, done %llu, heartbeat %llu\n",
                   s.rank, s.device, static_cast<long long>(stall.count() / 1000),
                   static_cast<unsigned long long>(s.worker->Posted()),
                   static_cast<unsigned long long>(s.worker->Done()),
                   static_cast<unsigned long long>(s.worker->Heartbeat().load(std::memory_order_relaxed)));
    }
    std::fflush(stderr);
    throw core::TpTimeoutError("tp: no rank made progress for " + std::to_string(stall.count() / 1000) +
                               " s (a rank is stuck inside a HIP call); the group is fatal, restart the process");
  }
  std::exception_ptr root, first_aborted;
  bool any = false;
  for (int i : slots) {
    RankSlot& s = *ranks_[static_cast<size_t>(i)];
    std::exception_ptr e = s.worker->TakeError();
    if (!e) continue;
    any = true;
    std::fprintf(stderr, "[r4dx-tp] rank %d (dev %d): %s\n", s.rank, s.device, WhatOf(e).c_str());
    if (IsTpAborted(e)) {
      if (!first_aborted) first_aborted = e;
    } else if (!root) {
      root = e;
    }
  }
  if (!any) return;
  std::fflush(stderr);
  std::rethrow_exception(root ? root : first_aborted);
}

void Qwen4MoeTpModel::RunGuarded(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind,
                                 std::chrono::milliseconds stall) {
  try {
    Run(slots, body, kind, stall);
  } catch (...) {
    if (state_ != State::kFatal) state_ = State::kNeedsRecovery;
    throw;
  }
}

void Qwen4MoeTpModel::AbortAllFromFacade(uint32_t code, const char* why) noexcept {
  for (const auto& s : ranks_) {
    if (s->facade_comm != nullptr) s->facade_comm->Abort(code, why);
  }
}

void Qwen4MoeTpModel::RequireReady() const {
  if (state_ == State::kNeedsRecovery) {
    throw core::TpStateError("tp: group aborted by an earlier error; call Reset() first");
  }
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
}

void Qwen4MoeTpModel::Diverged(const std::string& what) {
  state_ = State::kNeedsRecovery;
  std::fprintf(stderr, "[r4dx-tp] divergence: %s\n", what.c_str());
  throw core::TpDivergenceError("tp: " + what);
}

template <class T>
void Qwen4MoeTpModel::RequireAllEqual(const std::vector<T>& v, const char* what) {
  for (size_t i = 1; i < v.size(); ++i) {
    bool same;
    if constexpr (std::is_same_v<T, std::vector<float>>) {
      same = v[i].size() == v[0].size() &&
             (v[0].empty() || std::memcmp(v[i].data(), v[0].data(), v[0].size() * sizeof(float)) == 0);
    } else {
      same = v[i] == v[0];
    }
    if (!same) Diverged(std::string("ranks returned different ") + what + " (rank 0 vs rank " + std::to_string(i) + ")");
  }
}

void Qwen4MoeTpModel::RequireRngsEqual(const std::vector<std::mt19937_64>& rngs, const char* what) {
  for (size_t i = 1; i < rngs.size(); ++i) {
    if (!(rngs[i] == rngs[0])) {
      Diverged(std::string("ranks consumed different draws in ") + what + " (rank 0 vs rank " + std::to_string(i) + ")");
    }
  }
}

// ---- recovery and sequence state ----------------------------------------------------------------

void Qwen4MoeTpModel::Recover() {
  if (group_ != nullptr) {
    tp::TpGroup::RankRunner rr;
    rr.run_all = [this](const std::function<void(int)>& f) {
      Run(AllSlots(), [f](RankSlot& s) { f(s.rank); }, CmdKind::kPlain);
    };
    rr.run_one = [this](int rank, const std::function<void()>& f) {
      for (const auto& s : ranks_) {
        if (s->rank == rank) {
          Run({s->index}, [f](RankSlot&) { f(); }, CmdKind::kPlain);
          return;
        }
      }
      throw std::logic_error("Qwen4MoeTpModel::Recover: no rank " + std::to_string(rank));
    };
    group_->Recover(rr);
  } else {
    Run(AllSlots(), [](RankSlot& s) { s.noop->ResetCounters(); }, CmdKind::kPlain);
  }
}

void Qwen4MoeTpModel::Reset() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  const auto reset_ranks = [this] { RunAll([](Qwen4MoeModel& m, int) { m.Reset(); }); };
  if (state_ == State::kNeedsRecovery) {
    try {
      Recover();
      reset_ranks();
    } catch (const std::exception& e) {
      state_ = State::kFatal;
      std::fprintf(stderr, "[r4dx-tp] recovery FAILED, the group is fatal (restart the process): %s\n", e.what());
      throw;
    }
    std::fprintf(stderr, "[r4dx-tp] recovered: group reset after an earlier error\n");
    state_ = State::kReady;
  } else {
    try {
      reset_ranks();
    } catch (...) {
      if (state_ != State::kFatal) state_ = State::kNeedsRecovery;
      throw;
    }
  }
  cached_position_ = 0;
}

void Qwen4MoeTpModel::SaveCheckpoint() {
  RunCollective([](Qwen4MoeModel& m, int) { m.SaveCheckpoint(); });
}

void Qwen4MoeTpModel::RestoreCheckpoint() {
  RunCollective([](Qwen4MoeModel& m, int) { m.RestoreCheckpoint(); });
}

// ---- host-only / diagnostics --------------------------------------------------------------------

std::vector<VramReport> Qwen4MoeTpModel::VramImpl() {
  auto out = std::make_shared<std::vector<VramReport>>(ranks_.size());
  Run(AllSlots(),
      [out](RankSlot& s) {
        size_t free_b = 0, total_b = 0;
        R4DX_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
        VramReport& r = (*out)[static_cast<size_t>(s.index)];
        r.rank = s.rank;
        r.device = s.device;
        r.used_gib = static_cast<double>(total_b - free_b) / kGiB;
        r.free_gib = static_cast<double>(free_b) / kGiB;
        r.total_gib = static_cast<double>(total_b) / kGiB;
        r.buffers_gib = static_cast<double>(core::DeviceBufferBytes(s.device)) / kGiB;
      },
      CmdKind::kPlain);
  return *out;
}

std::vector<VramReport> Qwen4MoeTpModel::Vram() const {
  if (state_ == State::kFatal) return cached_vram_;
  cached_vram_ = const_cast<Qwen4MoeTpModel*>(this)->VramImpl();
  return cached_vram_;
}

std::vector<std::array<uint64_t, 2>> Qwen4MoeTpModel::CallCounts() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  auto out = std::make_shared<std::vector<std::array<uint64_t, 2>>>(ranks_.size());
  Run(AllSlots(), [out](RankSlot& s) { (*out)[static_cast<size_t>(s.index)] = s.Comm()->CallCounts(); }, CmdKind::kPlain);
  return *out;
}

std::vector<core::TpCommStats> Qwen4MoeTpModel::CommStats() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  auto out = std::make_shared<std::vector<core::TpCommStats>>(ranks_.size());
  Run(AllSlots(), [out](RankSlot& s) { (*out)[static_cast<size_t>(s.index)] = s.Comm()->Stats(); }, CmdKind::kPlain);
  return *out;
}

std::vector<tp::SubmitBounder::Stats> Qwen4MoeTpModel::SubmitStats() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  auto out = std::make_shared<std::vector<tp::SubmitBounder::Stats>>(ranks_.size());
  Run(AllSlots(), [out](RankSlot& s) { (*out)[static_cast<size_t>(s.index)] = s.model->TpSubmitStats(); },
      CmdKind::kPlain);
  return *out;
}

std::string Qwen4MoeTpModel::StatsLine() {
  const std::vector<core::TpCommStats> cs = CommStats();
  const std::vector<tp::SubmitBounder::Stats> ss = SubmitStats();
  std::string devs;
  for (const auto& s : ranks_) devs += (devs.empty() ? "" : ",") + std::to_string(s->device);
  double wait_max = 0, cap_wait_max = 0;
  uint64_t aborts = 0, units = 0, cap_waits = 0;
  for (const core::TpCommStats& c : cs) {
    wait_max = std::max(wait_max, c.host_exchange_wait_us_max);
    aborts += c.aborts;
  }
  for (const tp::SubmitBounder::Stats& s : ss) {
    units = std::max(units, s.units);
    cap_waits = std::max(cap_waits, s.waits);
    cap_wait_max = std::max(cap_wait_max, s.wait_us_max);
  }
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "tp: mode=%s devices=%s ar_calls=%llu/%llu host_exchanges=%llu max_exchange_wait=%.0fus aborts=%llu "
                "submit=%d/%d units=%llu cap_waits=%llu max_cap_wait=%.0fus",
                ModeName(tp_.mode), devs.c_str(), static_cast<unsigned long long>(cs[0].ar_calls[0]),
                static_cast<unsigned long long>(cs[0].ar_calls[1]), static_cast<unsigned long long>(cs[0].host_exchanges),
                wait_max, static_cast<unsigned long long>(aborts), tp_.submit_layers, tp_.max_inflight_units,
                static_cast<unsigned long long>(units), static_cast<unsigned long long>(cap_waits), cap_wait_max);
  return buf;
}

void Qwen4MoeTpModel::ArmFaultInjection(int rank, int64_t at_allreduce, int kind) {
  RequireReady();
  for (const auto& s : ranks_) {
    if (s->rank != rank) continue;
    if (!s->endpoint) {
      throw std::invalid_argument("Qwen4MoeTpModel::ArmFaultInjection: fault injection needs --tp-mode emulate or real");
    }
    Run({s->index}, [at_allreduce, kind](RankSlot& x) { x.endpoint->ArmFaultInjection(at_allreduce, kind); },
        CmdKind::kPlain);
    return;
  }
  throw std::invalid_argument("Qwen4MoeTpModel::ArmFaultInjection: no rank " + std::to_string(rank) + " in this group");
}

void Qwen4MoeTpModel::RunCollectiveForTest(const std::function<void(Qwen4MoeModel&, int)>& fn) {
  RunCollective([this, fn](Qwen4MoeModel& m, int slot) { fn(m, ranks_[static_cast<size_t>(slot)]->rank); });
}

// ---- unsupported features / profiling -----------------------------------------------------------

void Qwen4MoeTpModel::EncodeImages(const float* pixel_values, int64_t total_patches, const std::vector<vision::GridThw>& grids,
                                   ImageRows* out, vision::VisionEncodeStats* stats) {
  if (!has_vision_) throw std::runtime_error("Qwen4MoeTpModel::EncodeImages: no vision tower is loaded (container without vision.*, or --vision off)");
  // rank 0's worker owns the tower's device; the rows come back as host rows (docs/tp.md 8.3)
  Run({vision_slot_},
      [pixel_values, total_patches, &grids, out, stats](RankSlot& s) {
        s.model->EncodeImages(pixel_values, total_patches, grids, &out->host, stats);
      },
      CmdKind::kPlain);
  out->SetFilled(/*on_host=*/true, static_cast<int64_t>(out->host.size()) / global_config_.hidden_size);
}

std::vector<float> Qwen4MoeTpModel::PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                                      const std::vector<ImageSpan>& images) {
  if (images.empty()) return Prefill(token_ids);
  std::vector<std::vector<float>> r = RunCollective(
      [ids = token_ids, images](Qwen4MoeModel& m, int) { return m.PrefillMultimodal(ids, images); });
  RequireAllEqual(r, "PrefillMultimodal logits");
  return std::move(r[0]);
}

std::vector<int32_t> Qwen4MoeTpModel::DecodeStepMtpGreedy(int32_t token_id, int64_t k) {
  if (!mtp_enabled_) {
    throw std::runtime_error("Qwen4MoeTpModel::DecodeStepMtpGreedy: MTP is not enabled on this model");
  }
  const std::vector<std::vector<int32_t>> r =
      RunCollective([token_id, k](Qwen4MoeModel& m, int) { return m.DecodeStepMtpGreedy(token_id, k); });
  RequireAllEqual(r, "DecodeStepMtpGreedy round");
  return r[0];
}
std::vector<int32_t> Qwen4MoeTpModel::DecodeStepMtpSampled(int32_t token_id, int64_t k,
                                                           const kernels::SampleParams& params, std::mt19937_64& rng) {
  if (!mtp_enabled_) {
    throw std::runtime_error("Qwen4MoeTpModel::DecodeStepMtpSampled: MTP is not enabled on this model");
  }
  auto rngs = std::make_shared<std::vector<std::mt19937_64>>(ranks_.size(), rng);
  const std::vector<std::vector<int32_t>> r = RunCollective([token_id, k, params, rngs](Qwen4MoeModel& m, int slot) {
    return m.DecodeStepMtpSampled(token_id, k, params, (*rngs)[static_cast<size_t>(slot)]);
  });
  RequireAllEqual(r, "DecodeStepMtpSampled round");
  RequireRngsEqual(*rngs, "DecodeStepMtpSampled");
  rng = (*rngs)[0];
  return r[0];
}
// Every rank runs the SAME round (identical drafts -- the drafter reads the replicated taps and merges its per-rank top-16 with the peer's in rank
// order -- and the verify window's merged argmax rows), so the accepted tokens agree; RequireAllEqual says so.
std::vector<int32_t> Qwen4MoeTpModel::DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                             int64_t* walk_len_out) {
  if (!dflash_enabled_) throw std::runtime_error("Qwen4MoeTpModel::DecodeStepDflashGreedy: no drafter is loaded (--dflash)");
  auto walks = std::make_shared<std::vector<int64_t>>(ranks_.size(), 0);
  std::vector<std::vector<int32_t>> r = RunCollective([token_id, k, p_min, n_min, walks](Qwen4MoeModel& m, int slot) {
    return m.DecodeStepDflashGreedy(token_id, k, p_min, n_min, &(*walks)[static_cast<size_t>(slot)]);
  });
  RequireAllEqual(r, "DecodeStepDflashGreedy round");
  RequireAllEqual(*walks, "DecodeStepDflashGreedy walk_len");
  if (walk_len_out != nullptr) *walk_len_out = (*walks)[0];
  return std::move(r[0]);
}
// Sample-and-match (Qwen4MoeModel::DecodeStepDflashSampled): every rank draws from its own copy of the same rng over the same
// merged verify rows, so the rounds and the rng states agree (checked, as for DecodeStepMtpSampled).
std::vector<int32_t> Qwen4MoeTpModel::DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                              const kernels::SampleParams& params, std::mt19937_64& rng,
                                                              int64_t* walk_len_out) {
  if (!dflash_enabled_) throw std::runtime_error("Qwen4MoeTpModel::DecodeStepDflashSampled: no drafter is loaded (--dflash)");
  auto rngs = std::make_shared<std::vector<std::mt19937_64>>(ranks_.size(), rng);
  auto walks = std::make_shared<std::vector<int64_t>>(ranks_.size(), 0);
  std::vector<std::vector<int32_t>> r = RunCollective([token_id, k, p_min, n_min, params, rngs, walks](Qwen4MoeModel& m, int slot) {
    return m.DecodeStepDflashSampled(token_id, k, p_min, n_min, params, (*rngs)[static_cast<size_t>(slot)],
                                     &(*walks)[static_cast<size_t>(slot)]);
  });
  RequireAllEqual(r, "DecodeStepDflashSampled round");
  RequireAllEqual(*walks, "DecodeStepDflashSampled walk_len");
  RequireRngsEqual(*rngs, "DecodeStepDflashSampled");
  rng = (*rngs)[0];
  if (walk_len_out != nullptr) *walk_len_out = (*walks)[0];
  return std::move(r[0]);
}
void Qwen4MoeTpModel::SetDflashInjectionEnabled(bool enabled) {
  if (!dflash_enabled_) return;
  RunAll([enabled](Qwen4MoeModel& m, int) { m.SetDflashInjectionEnabled(enabled); });
}

StepProfile Qwen4MoeTpModel::DecodeStepProfiled(int32_t) {
  RequireReady();
  throw core::TpUnsupportedError("Qwen4MoeTpModel::DecodeStepProfiled: profiling is not supported under tensor "
                                 "parallelism");
}

StepProfile Qwen4MoeTpModel::PrefillProfiled(const std::vector<int32_t>&) {
  RequireReady();
  throw core::TpUnsupportedError("Qwen4MoeTpModel::PrefillProfiled: profiling is not supported under tensor "
                                 "parallelism");
}

// ---- forward ------------------------------------------------------------------------------------

std::vector<float> Qwen4MoeTpModel::Prefill(const std::vector<int32_t>& token_ids) {
  if (hybrid_ && static_cast<int64_t>(token_ids.size()) >= hybrid_min_rows_) {
    hybrid_->Reset();
    std::vector<std::vector<float>> r =
        RunCollective([ids = token_ids](Qwen4MoeModel& m, int) { return m.PrefillHybrid(ids); });
    RequireAllEqual(r, "PrefillHybrid logits");
    return std::move(r[0]);
  }
  std::vector<std::vector<float>> r = RunCollective([ids = token_ids](Qwen4MoeModel& m, int) { return m.Prefill(ids); });
  RequireAllEqual(r, "Prefill logits");
  return std::move(r[0]);
}

std::vector<float> Qwen4MoeTpModel::DecodeStep(int32_t token_id) {
  std::vector<std::vector<float>> r = RunCollective([token_id](Qwen4MoeModel& m, int) { return m.DecodeStep(token_id); });
  RequireAllEqual(r, "DecodeStep logits");
  return std::move(r[0]);
}

int32_t Qwen4MoeTpModel::DecodeStepGreedy(int32_t token_id) {
  const std::vector<int32_t> r = RunCollective([token_id](Qwen4MoeModel& m, int) { return m.DecodeStepGreedy(token_id); });
  RequireAllEqual(r, "DecodeStepGreedy token");
  return r[0];
}

int32_t Qwen4MoeTpModel::DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) {
  auto rngs = std::make_shared<std::vector<std::mt19937_64>>(ranks_.size(), rng);
  const std::vector<int32_t> r = RunCollective([token_id, params, rngs](Qwen4MoeModel& m, int slot) {
    return m.DecodeStepSampled(token_id, params, (*rngs)[static_cast<size_t>(slot)]);
  });
  RequireAllEqual(r, "DecodeStepSampled token");
  RequireRngsEqual(*rngs, "DecodeStepSampled");
  rng = (*rngs)[0];
  return r[0];
}

void Qwen4MoeTpModel::BatchImport(int slot) {
  RunCollective([slot](Qwen4MoeModel& m, int) { m.BatchImport(slot); });
}

void Qwen4MoeTpModel::BatchRelease(int slot) {
  RunCollective([slot](Qwen4MoeModel& m, int) { m.BatchRelease(slot); });
}

std::vector<int32_t> Qwen4MoeTpModel::DecodeBatch(const std::vector<BatchDecodeRow>& rows) {
  // every rank samples from its OWN copy of each sampled row's rng; the copies must end up identical (the same number of draws), and the
  // caller's rngs take rank 0's
  auto rngs = std::make_shared<std::vector<std::vector<std::mt19937_64>>>(ranks_.size(), std::vector<std::mt19937_64>(rows.size()));
  for (auto& per_rank : *rngs) {
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i].rng != nullptr) per_rank[i] = *rows[i].rng;
    }
  }
  const std::vector<std::vector<int32_t>> r = RunCollective([rows, rngs](Qwen4MoeModel& m, int slot) {
    std::vector<BatchDecodeRow> local = rows;
    for (size_t i = 0; i < local.size(); ++i) {
      local[i].rng = rows[i].rng != nullptr ? &(*rngs)[static_cast<size_t>(slot)][i] : nullptr;
    }
    return m.DecodeBatch(local);
  });
  RequireAllEqual(r, "DecodeBatch tokens");
  for (size_t i = 0; i < rows.size(); ++i) {
    if (rows[i].rng == nullptr) continue;
    for (size_t k = 1; k < rngs->size(); ++k) {
      if (!((*rngs)[k][i] == (*rngs)[0][i])) {
        Diverged("ranks consumed different draws in DecodeBatch (row " + std::to_string(i) + ")");
      }
    }
    *rows[i].rng = (*rngs)[0][i];
  }
  return r[0];
}

}  // namespace r4dx::model
