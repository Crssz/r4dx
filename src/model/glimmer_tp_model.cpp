// GlimmerTpModel: copy-adapted from gemma_tp_model.cpp (docs/glimmer-plan.md N1-7). The command plumbing, the error state
// machine, recovery and shutdown are GemmaTpModel's line for line; what changed: GlimmerModel instead of GemmaModel, no
// vision / audio / DFlash, GlimmerModel::TpWarmup / WarmupPositions, the identity cached at load.
#include "glimmer_tp_model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "glimmer_local_text_model.h"  // MakeGlimmerModelOptions
#include "model.h"                  // ModelOptions
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/platform.hpp"
#include "tp/tp_comm_noop.h"
#include "tp/tp_submit.h"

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

std::string GetEnvVar(const char* name) { return r4dx::GetEnv(name); }

std::string HipVisibleDevices() { return GetEnvVar("HIP_VISIBLE_DEVICES"); }

// R4DX_TP_FAULT="<rank>:<n>:<kind>" (docs/tp.md 9.1): same grammar and refusals as tp_model.cpp's.
void ParseTpFaultEnv(const std::string& value, TpOptions* tp) {
  const auto malformed = [&value] {
    return std::invalid_argument("GlimmerTpModel::Load: R4DX_TP_FAULT must be \"<rank>:<n>:<kind>\" (three non-negative "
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
    throw std::invalid_argument("GlimmerTpModel::Load: R4DX_TP_FAULT \"" + value + "\": rank and kind must be 0 or 1");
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
  int wall_clock_khz = 0;
};

}  // namespace

// ---- load ---------------------------------------------------------------------------------------

std::unique_ptr<GlimmerTpModel> GlimmerTpModel::Load(const ModelOptions& opts, const TpOptions& tp_arg) {
  TpOptions tp = tp_arg;
  const std::string fault_env = GetEnvVar("R4DX_TP_FAULT");
  if (!fault_env.empty()) {
    if (tp.fault_rank == -1) {
      ParseTpFaultEnv(fault_env, &tp);
    } else {
      std::fprintf(stderr, "[r4dx-tp] R4DX_TP_FAULT=%s ignored: TpOptions already arms a fault\n", fault_env.c_str());
    }
  }
  // 1. Validate (docs/tp.md 2.9 step 1).
  if (tp.world != 2) {
    throw std::invalid_argument("GlimmerTpModel::Load: TpOptions::world must be 2, got " + std::to_string(tp.world));
  }
  {
    const TpRankOptions d;
    if (opts.tp.world != d.world || opts.tp.rank != d.rank || opts.tp.comm != nullptr || opts.tp.shared_embed_host ||
        opts.tp.embed_device_resident_decided != -1 || !opts.tp.vision_weights_on_this_rank ||
        opts.tp.dflash_codebooks) {
      // (dflash_codebooks must be default: GlimmerTpModel loads it once for both ranks below)
      throw std::invalid_argument("GlimmerTpModel::Load: ModelOptions::tp must be default -- GlimmerTpModel fills in every "
                                  "rank's options itself");
    }
  }
  // The Glimmer option mapping (MTP / --vision on refused; DFlash2 allowed) -- the same one TP=1 runs.
  GlimmerModelOptions g = MakeGlimmerModelOptions(opts);
  // DFlash: the drafter is replicated per rank (its top-k merged across the vocab shards, docs/tp.md 8.2);
  // Glimmer's verify window runs up to k + 1 <= 16 rows under TP=2 (~20 ms).
  if (!g.dflash_container.empty() && g.dflash_draft_k > 15) {
    throw std::invalid_argument("GlimmerTpModel::Load: dflash_draft_k must be at most 15 under tensor parallelism, got " +
                                std::to_string(g.dflash_draft_k));
  }
  // One host copy of the selector codebooks (2 x vocab x rank bf16) for both ranks.
  if (!g.dflash_container.empty()) g.dflash_codebooks = DflashDraft::LoadHostCodebooks(g.dflash_container);
  const int64_t warmup_positions = GlimmerModel::WarmupPositions(g);
  if (g.max_ctx > 0 && g.max_ctx < warmup_positions) {
    throw std::invalid_argument("GlimmerTpModel::Load: --max-ctx must be at least " + std::to_string(warmup_positions) +
                                " under tensor parallelism (the load-time warm-up prefills a full chunk and decodes), got " +
                                std::to_string(g.max_ctx));
  }
  if (tp.ar_timeout_ms < tp::kArTimeoutMinMs || tp.ar_timeout_ms > tp::kArTimeoutMaxMs) {
    throw std::invalid_argument("GlimmerTpModel::Load: ar_timeout_ms must be in [10, 1500], got " +
                                std::to_string(tp.ar_timeout_ms));
  }
  (void)tp::MailboxLayout::Make(tp.ar_nb_small, tp.ar_nb_large);  // throws unless both nb are in [1, 64]
  if (tp.submit_layers < 0 || tp.submit_layers > 64 || tp.max_inflight_units < 0 || tp.max_inflight_units > 64) {
    throw std::invalid_argument("GlimmerTpModel::Load: submit_layers and max_inflight_units must be in [0, 64], got " +
                                std::to_string(tp.submit_layers) + " and " + std::to_string(tp.max_inflight_units));
  }
  const bool noop = tp.mode == TpOptions::Mode::kNoop;
  const bool real = tp.mode == TpOptions::Mode::kReal;
  if (noop && (tp.noop_rank < 0 || tp.noop_rank >= tp.world)) {
    throw std::invalid_argument("GlimmerTpModel::Load: noop_rank must be 0 or 1, got " + std::to_string(tp.noop_rank));
  }
  if (!noop && tp.noop_rank != 0) {
    throw std::invalid_argument("GlimmerTpModel::Load: noop_rank is a --tp-mode noop option");
  }
  if (tp.fault_rank != -1) {
    if (tp.fault_rank < 0 || tp.fault_rank >= tp.world || tp.fault_at_allreduce <= 0 ||
        (tp.fault_kind != tp::kFaultThrow && tp.fault_kind != tp::kFaultStall)) {
      throw std::invalid_argument("GlimmerTpModel::Load: fault injection needs 0 <= fault_rank < 2, fault_at_allreduce > 0 "
                                  "and fault_kind 0 or 1");
    }
    if (noop) {
      throw std::invalid_argument("GlimmerTpModel::Load: fault injection needs a real transport or the emulated one "
                                  "(--tp-mode emulate); NoopComm moves nothing to fault");
    }
    std::fprintf(stderr,
                 "[r4dx-tp] *** FAULT INJECTION ARMED%s: rank %d will %s at its all-reduce #%lld after warm-up "
                 "(test-only) ***\n",
                 tp.fault_rank == tp_arg.fault_rank ? "" : " (R4DX_TP_FAULT)", tp.fault_rank,
                 tp.fault_kind == tp::kFaultThrow ? "throw" : "stall 700 ms", static_cast<long long>(tp.fault_at_allreduce));
  }

  // Devices (docs/tp.md 9.2): emulate and noop use ONE device (the last visible by default); real mode uses two, by default
  // in descending order from the last visible one (rank 0 = device 1, rank 1 = device 0).
  const int visible = VisibleDeviceCount();
  if (visible < 1) throw core::TpError("GlimmerTpModel::Load: no visible HIP device");
  std::vector<int> devices;
  if (real) {
    if (visible < 2) {
      const std::string hvd = HipVisibleDevices();
      throw core::TpError("GlimmerTpModel::Load: --tp 2 --tp-mode real needs two visible HIP devices; HIP_VISIBLE_DEVICES=" +
                          (hvd.empty() ? std::string("<unset>") : hvd) + " exposes " + std::to_string(visible) +
                          ". Unset it (or set it to 0,1).");
    }
    if (tp.devices.empty()) {
      devices = {visible - 1, visible - 2};
    } else if (tp.devices.size() != 2 || tp.devices[0] == tp.devices[1]) {
      throw std::invalid_argument("GlimmerTpModel::Load: --tp-mode real needs --tp-devices with two different ordinals "
                                  "(rank 0, rank 1), or auto");
    } else {
      devices = tp.devices;
    }
  } else {
    int device = visible - 1;
    if (!tp.devices.empty()) {
      if (tp.devices.size() > 2 || (tp.devices.size() == 2 && (noop || tp.devices[0] != tp.devices[1]))) {
        throw std::invalid_argument(std::string("GlimmerTpModel::Load: --tp-mode ") + ModeName(tp.mode) +
                                    " runs on ONE device; give --tp-devices a single ordinal");
      }
      device = tp.devices[0];
    }
    devices.assign(noop ? 1 : 2, device);
  }
  for (int d : devices) {
    if (d < 0 || d >= visible) {
      throw std::invalid_argument("GlimmerTpModel::Load: HIP device " + std::to_string(d) + " is not visible (" +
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
  // Everything the load commands' rank closures touch is declared BEFORE `m` (Appendix B N53).
  const int n_slots = noop ? 1 : 2;
  std::vector<DeviceProbe> probe(static_cast<size_t>(n_slots));
  std::vector<double> clock_khz(static_cast<size_t>(n_slots), 0.0);
  double latency_us = -1.0;
  struct Caps {
    std::string id;
    int64_t layers = 0, vocab = 0, hidden = 0;
    bool dflash = false;
    bool has_vision = false;
  };
  std::vector<Caps> caps(static_cast<size_t>(n_slots));
  ModelConfig rank0_global_config;

  std::unique_ptr<GlimmerTpModel> m(new GlimmerTpModel());
  m->lopts_ = g;
  m->tp_ = tp;
  m->stall_limit_ = noop ? tp::ProgressWatchdog::kNoStallLimit : std::chrono::milliseconds(60000);
  const auto kNoStall = tp::ProgressWatchdog::kNoStallLimit;

  // 2. Spawn the rank threads.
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
          const std::string name = "r4dx-tp-rank" + std::to_string(rank);
          r4dx::SetCurrentThreadName(name.c_str());
        },
        &m->done_, m->timing_);
    m->ranks_.push_back(std::move(s));
  }

  // 3. Probe every rank's device.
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
         },
         CmdKind::kPlain, kNoStall);
  for (const auto& s : m->ranks_) {
    const DeviceProbe& d = probe[static_cast<size_t>(s->index)];
    std::fprintf(stderr, "[r4dx-tp] rank %d -> HIP device %d (%s, %s, pci %02x:%02x, %.2f/%.2f GiB free) [mode %s, glimmer]\n",
                 s->rank, s->device, d.name.c_str(), d.arch.c_str(), d.pci_bus, d.pci_device,
                 static_cast<double>(d.free_bytes) / kGiB, static_cast<double>(d.total) / kGiB, ModeName(tp.mode));
  }
  if (real) {
    const DeviceProbe &a = probe[0], &b = probe[1];
    if (a.pci_domain == b.pci_domain && a.pci_bus == b.pci_bus) {
      throw core::TpError("GlimmerTpModel::Load: --tp-mode real needs two physical GPUs, but HIP devices " +
                          std::to_string(devices[0]) + " and " + std::to_string(devices[1]) +
                          " are the same one (pci bus " + std::to_string(a.pci_bus) +
                          "); for both ranks on one device use --tp-mode emulate");
    }
    if (a.arch != b.arch) {
      throw core::TpError("GlimmerTpModel::Load: --tp-mode real needs two GPUs of the same architecture, got " + a.arch +
                          " (HIP device " + std::to_string(devices[0]) + ") and " + b.arch + " (HIP device " +
                          std::to_string(devices[1]) + ")");
    }
    for (size_t i = 0; i < probe.size(); ++i) {
      if (probe[i].can_map_host != 1) {
        throw core::TpError("GlimmerTpModel::Load: HIP device " + std::to_string(devices[i]) +
                            " cannot map host memory (canMapHostMemory = 0); the two-GPU all-reduce needs it");
      }
    }
    // 4. Wall-clock check (docs/tp.md 2.9 step 4), before any spinning kernel.
    m->Run(m->AllSlots(), [&](RankSlot& s) { clock_khz[static_cast<size_t>(s.index)] = tp::CheckWallClockRate(); },
           CmdKind::kPlain, kNoStall);
    for (const auto& s : m->ranks_) {
      const size_t i = static_cast<size_t>(s->index);
      std::fprintf(stderr, "[r4dx-tp] rank %d: device wall clock %.0f kHz measured (%d kHz reported)\n", s->rank,
                   clock_khz[i], probe[i].wall_clock_khz);
    }
  }

  // 7. The comm group and each rank's endpoint, created on its own thread.
  if (noop) {
    m->Run(m->AllSlots(), [&](RankSlot& s) { s.noop = tp::MakeNoopComm(tp.world, s.rank); }, CmdKind::kPlain, kNoStall);
  } else {
    m->group_ = tp::TpGroup::Create(real ? tp::TpGroup::Mode::kReal : tp::TpGroup::Mode::kEmulate, tp.world,
                                    tp::TpGroup::Geometry{tp.ar_nb_small, tp.ar_nb_large}, tp.ar_timeout_ms);
    tp::TpGroup* const group = m->group_.get();
    if (real) {
      m->Run({0}, [group, &devices](RankSlot&) {
        group->AllocateMailbox();
        (void)group->TryPrepareP2P(devices[0], devices[1]);
      }, CmdKind::kPlain, kNoStall);
    }
    m->Run(m->AllSlots(), [group](RankSlot& s) { s.endpoint = group->CreateEndpoint(s.rank, &s.worker->Heartbeat()); },
           CmdKind::kPlain, kNoStall);
  }
  for (const auto& s : m->ranks_) s->facade_comm = s->Comm();

  // 8. Every rank's GlimmerModel, loaded in parallel (no collectives yet).
  m->Run(m->AllSlots(),
         [&](RankSlot& s) {
           GlimmerModelOptions ro = g;
           ro.tp_world = tp.world;
           ro.tp_rank = s.rank;
           ro.tp_comm = s.Comm();
           ro.tp_submit_layers = tp.submit_layers;
           ro.tp_max_inflight_units = tp.max_inflight_units;
           ro.vision_weights_on_this_rank = (s.rank == 0);
           s.model.emplace(GlimmerModel::Load(ro));
         },
         CmdKind::kPlain, kNoStall);

  // 9. Warm-up, ONE collective command: the comm self-test and a latency sample, then every path once
  //    (GlimmerModel::TpWarmup) under the relaxed 1500 ms all-reduce timeout, then back to the configured one.
  m->Run(m->AllSlots(),
         [&](RankSlot& s) {
           core::TpComm* c = s.Comm();
           c->SelfTest();
           {
             s.aux_stream.emplace();
             const hipStream_t st = s.aux_stream->get();
             constexpr int kIters = 200;
             constexpr int64_t kElems = 2048;  // one hidden row: 4 KiB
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

  // 10. The host-only values every state may read, from rank 0; every other rank must agree.
  m->Run(m->AllSlots(),
         [&](RankSlot& s) {
           const GlimmerModel& mm = *s.model;
           Caps& c = caps[static_cast<size_t>(s.index)];
           c.id = mm.GetContainer().ModelId();
           c.layers = mm.GetContainer().NumLoadedLayers();
           c.vocab = mm.Config().vocab_size;
           c.hidden = mm.Config().hidden_size;
           c.dflash = mm.DflashEnabled();
           c.has_vision = mm.HasVision();
           if (s.index == 0) rank0_global_config = mm.GetContainer().GenericConfig();
         },
         CmdKind::kPlain, kNoStall);
  m->global_config_ = rank0_global_config;
  for (size_t i = 1; i < caps.size(); ++i) {
    const Caps &a = caps[0], &b = caps[i];
    if (a.id != b.id || a.layers != b.layers || a.vocab != b.vocab || a.hidden != b.hidden || a.dflash != b.dflash) {
      throw core::TpDivergenceError("GlimmerTpModel::Load: the ranks disagree on the loaded model's identity");
    }
  }
  m->model_id_ = caps[0].id;
  m->num_loaded_layers_ = caps[0].layers;
  m->has_vision_ = caps[0].has_vision;
  m->dflash_enabled_ = caps[0].dflash;
  m->dflash_injection_ = true;  // the GlimmerModel default
  m->cached_position_ = 0;
  m->cached_fallback_rows_ = 0;

  if (tp.fault_rank >= 0) m->ArmFaultInjection(tp.fault_rank, tp.fault_at_allreduce, tp.fault_kind);
  m->state_ = State::kReady;
  return m;
}

// ---- shutdown -----------------------------------------------------------------------------------

GlimmerTpModel::~GlimmerTpModel() {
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
  if (group_ != nullptr) {
    std::unique_ptr<tp::TpGroup>* g = &group_;
    ranks_[0]->worker->Post([g] { g->reset(); });
    wait_idle("mailbox free");
    (void)ranks_[0]->worker->TakeError();
  }
  ranks_.clear();
}

// ---- command plumbing ---------------------------------------------------------------------------

std::vector<int> GlimmerTpModel::AllSlots() const {
  std::vector<int> v;
  for (const auto& s : ranks_) v.push_back(s->index);
  return v;
}

void GlimmerTpModel::Run(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind,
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

void GlimmerTpModel::RunGuarded(const std::vector<int>& slots, const std::function<void(RankSlot&)>& body, CmdKind kind,
                             std::chrono::milliseconds stall) {
  try {
    Run(slots, body, kind, stall);
  } catch (...) {
    if (state_ != State::kFatal) state_ = State::kNeedsRecovery;
    throw;
  }
}

void GlimmerTpModel::AbortAllFromFacade(uint32_t code, const char* why) noexcept {
  for (const auto& s : ranks_) {
    if (s->facade_comm != nullptr) s->facade_comm->Abort(code, why);
  }
}

void GlimmerTpModel::RequireReady() const {
  if (state_ == State::kNeedsRecovery) {
    throw core::TpStateError("tp: group aborted by an earlier error; call Reset() first");
  }
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
}

void GlimmerTpModel::Diverged(const std::string& what) {
  state_ = State::kNeedsRecovery;
  std::fprintf(stderr, "[r4dx-tp] divergence: %s\n", what.c_str());
  throw core::TpDivergenceError("tp: " + what);
}

template <class T>
void GlimmerTpModel::RequireAllEqual(const std::vector<T>& v, const char* what) {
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

void GlimmerTpModel::RequireRngsEqual(const std::vector<std::mt19937_64>& rngs, const char* what) {
  for (size_t i = 1; i < rngs.size(); ++i) {
    if (!(rngs[i] == rngs[0])) {
      Diverged(std::string("ranks consumed different draws in ") + what + " (rank 0 vs rank " + std::to_string(i) + ")");
    }
  }
}

// ---- recovery and sequence state ----------------------------------------------------------------

void GlimmerTpModel::Recover() {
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
      throw std::logic_error("GlimmerTpModel::Recover: no rank " + std::to_string(rank));
    };
    group_->Recover(rr);
  } else {
    Run(AllSlots(), [](RankSlot& s) { s.noop->ResetCounters(); }, CmdKind::kPlain);
  }
}

void GlimmerTpModel::Reset() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  // GlimmerModel::Reset on every rank (no collectives): rewinds each rank's position.
  const auto reset_ranks = [this] { RunAll([](GlimmerModel& m, int) { m.Reset(); }); };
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

void GlimmerTpModel::SaveCheckpoint() {
  RunCollective([](GlimmerModel& m, int) { m.SaveCheckpoint(); });
}

void GlimmerTpModel::RestoreCheckpoint() {
  RunCollective([](GlimmerModel& m, int) { m.RestoreCheckpoint(); });  // re-caches PositionCount()
}

// ---- host-only / diagnostics --------------------------------------------------------------------

std::vector<VramReport> GlimmerTpModel::VramImpl() {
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

std::vector<VramReport> GlimmerTpModel::Vram() const {
  if (state_ == State::kFatal) return cached_vram_;
  cached_vram_ = const_cast<GlimmerTpModel*>(this)->VramImpl();
  return cached_vram_;
}

std::vector<std::array<uint64_t, 2>> GlimmerTpModel::CallCounts() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  auto out = std::make_shared<std::vector<std::array<uint64_t, 2>>>(ranks_.size());
  Run(AllSlots(), [out](RankSlot& s) { (*out)[static_cast<size_t>(s.index)] = s.Comm()->CallCounts(); }, CmdKind::kPlain);
  return *out;
}

std::vector<core::TpCommStats> GlimmerTpModel::CommStats() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  auto out = std::make_shared<std::vector<core::TpCommStats>>(ranks_.size());
  Run(AllSlots(), [out](RankSlot& s) { (*out)[static_cast<size_t>(s.index)] = s.Comm()->Stats(); }, CmdKind::kPlain);
  return *out;
}

std::vector<tp::SubmitBounder::Stats> GlimmerTpModel::SubmitStats() {
  if (state_ == State::kFatal) throw core::TpStateError("tp: fatal, restart the process");
  auto out = std::make_shared<std::vector<tp::SubmitBounder::Stats>>(ranks_.size());
  Run(AllSlots(), [out](RankSlot& s) { (*out)[static_cast<size_t>(s.index)] = s.model->TpSubmitStats(); },
      CmdKind::kPlain);
  return *out;
}

std::string GlimmerTpModel::StatsLine() {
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

void GlimmerTpModel::ArmFaultInjection(int rank, int64_t at_allreduce, int kind) {
  RequireReady();
  for (const auto& s : ranks_) {
    if (s->rank != rank) continue;
    if (!s->endpoint) {
      throw std::invalid_argument("GlimmerTpModel::ArmFaultInjection: fault injection needs --tp-mode emulate or real");
    }
    Run({s->index}, [at_allreduce, kind](RankSlot& x) { x.endpoint->ArmFaultInjection(at_allreduce, kind); },
        CmdKind::kPlain);
    return;
  }
  throw std::invalid_argument("GlimmerTpModel::ArmFaultInjection: no rank " + std::to_string(rank) + " in this group");
}

void GlimmerTpModel::RunCollectiveForTest(const std::function<void(GlimmerModel&, int)>& fn) {
  RunCollective([this, fn](GlimmerModel& m, int slot) { fn(m, ranks_[static_cast<size_t>(slot)]->rank); });
}

// ---- unsupported features / profiling -----------------------------------------------------------

void GlimmerTpModel::EncodeImages(const float* pixel_values, int64_t total_patches,
                                  const std::vector<vision::GridThw>& grids, ImageRows* out,
                                  vision::VisionEncodeStats* stats) {
  RequireReady();
  if (!has_vision_) {
    throw std::runtime_error("GlimmerTpModel::EncodeImages: container has no vision tower (or --vision off)");
  }
  if (pixel_values == nullptr || out == nullptr || grids.empty()) {
    throw std::invalid_argument("GlimmerTpModel::EncodeImages: invalid arguments");
  }
  int64_t sum = 0;
  for (const auto& g : grids) {
    if (g.t != 1 || g.h <= 0 || g.w <= 0 || (g.h % 2) != 0 || (g.w % 2) != 0) {
      throw std::invalid_argument("GlimmerTpModel::EncodeImages: bad grid");
    }
    sum += g.h * g.w;
  }
  if (sum != total_patches) {
    throw std::invalid_argument("GlimmerTpModel::EncodeImages: total_patches mismatch");
  }
  struct EncodeState {
    std::vector<float> pixels;
    std::vector<vision::GridThw> grids;
    std::vector<uint16_t> rows;
    int64_t merged_tokens = 0;
  };
  constexpr int64_t kGlimmerPatchDim = 2 * 3 * 14 * 14;  // 1176
  auto st = std::make_shared<EncodeState>();
  st->pixels.assign(pixel_values, pixel_values + total_patches * kGlimmerPatchDim);
  st->grids = grids;
  const auto t0 = std::chrono::steady_clock::now();
  constexpr std::chrono::milliseconds kEncodeStallLimit{10 * 60 * 1000};
  RunGuarded({0},
             [st, total_patches](RankSlot& s) {
               core::DeviceBuffer<uint16_t> dev;
               s.model->EncodeImages(st->pixels.data(), total_patches, st->grids, &dev);
               st->rows.resize(dev.size());
               if (!dev.empty()) dev.CopyToHost(st->rows.data(), dev.size());
               st->merged_tokens = static_cast<int64_t>(dev.size()) / s.model->Config().hidden_size;
             },
             CmdKind::kPlain, std::max(stall_limit_, kEncodeStallLimit));
  out->host = std::move(st->rows);
  out->SetFilled(/*on_host=*/true, st->merged_tokens);
  if (stats != nullptr) {
    stats->total_patches = total_patches;
    stats->merged_tokens = st->merged_tokens;
    stats->num_segments = static_cast<int64_t>(grids.size());
    stats->encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
}

std::vector<float> GlimmerTpModel::PrefillMultimodal(const std::vector<int32_t>& token_ids,
                                                     const std::vector<ImageSpan>& images) {
  if (images.empty()) return Prefill(token_ids);
  if (!has_vision_) {
    throw std::runtime_error("GlimmerTpModel::PrefillMultimodal: image spans given but model has no vision tower");
  }
  struct OwnedRows {
    std::vector<uint16_t> data;
    std::vector<size_t> at;
  };
  const int64_t hidden = global_config_.hidden_size;
  auto owned = std::make_shared<OwnedRows>();
  size_t total = 0;
  for (const ImageSpan& sp : images) {
    if (!sp.embeds_on_host) {
      throw std::invalid_argument("GlimmerTpModel::PrefillMultimodal: image rows must be host-resident under TP");
    }
    if (sp.embeds == nullptr || sp.tokens <= 0 || sp.offset < 0 ||
        sp.offset + sp.tokens > static_cast<int64_t>(token_ids.size())) {
      throw std::invalid_argument("GlimmerTpModel::PrefillMultimodal: invalid image span");
    }
    owned->at.push_back(total);
    total += static_cast<size_t>(sp.tokens * hidden);
  }
  owned->data.resize(total);
  std::vector<ImageSpan> spans = images;
  for (size_t i = 0; i < spans.size(); ++i) {
    std::memcpy(owned->data.data() + owned->at[i], spans[i].embeds,
                static_cast<size_t>(spans[i].tokens * hidden) * sizeof(uint16_t));
    spans[i].embeds = owned->data.data() + owned->at[i];
  }
  std::vector<std::vector<float>> r =
      RunCollective([ids = token_ids, spans = std::move(spans), owned](GlimmerModel& m, int) {
        (void)owned;
        return m.PrefillMultimodal(ids, spans);
      });
  RequireAllEqual(r, "PrefillMultimodal logits");
  return std::move(r[0]);
}

std::vector<int32_t> GlimmerTpModel::DecodeStepMtpGreedy(int32_t, int64_t) {
  throw std::runtime_error("GlimmerTpModel: MTP is not available for Glimmer (the checkpoint has no MTP head)");
}
std::vector<int32_t> GlimmerTpModel::DecodeStepMtpSampled(int32_t, int64_t, const kernels::SampleParams&, std::mt19937_64&) {
  throw std::runtime_error("GlimmerTpModel: MTP is not available for Glimmer (the checkpoint has no MTP head)");
}
std::vector<int32_t> GlimmerTpModel::DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                          int64_t* walk_len_out) {
  RequireReady();
  if (!dflash_enabled_) throw std::runtime_error("GlimmerTpModel::DecodeStepDflash{Greedy,Sampled}: DFlash is not enabled on this model");
  auto walks = std::make_shared<std::vector<int64_t>>(ranks_.size(), 0);
  std::vector<std::vector<int32_t>> r = RunCollective([token_id, k, p_min, n_min, walks](GlimmerModel& m, int slot) {
    return m.DecodeStepDflashGreedy(token_id, k, p_min, n_min, &(*walks)[static_cast<size_t>(slot)]);
  });
  RequireAllEqual(r, "DecodeStepDflashGreedy round");
  RequireAllEqual(*walks, "DecodeStepDflashGreedy walk_len");
  if (walk_len_out != nullptr) *walk_len_out = (*walks)[0];
  return std::move(r[0]);
}

std::vector<int32_t> GlimmerTpModel::DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                           const kernels::SampleParams& params, std::mt19937_64& rng,
                                                           int64_t* walk_len_out) {
  RequireReady();
  if (!dflash_enabled_) throw std::runtime_error("GlimmerTpModel::DecodeStepDflash{Greedy,Sampled}: DFlash is not enabled on this model");
  // Every rank draws from its own copy of the caller's generator (sample-and-match, one draw per emitted token); the copies
  // must end in the same state.
  auto rngs = std::make_shared<std::vector<std::mt19937_64>>(ranks_.size(), rng);
  auto walks = std::make_shared<std::vector<int64_t>>(ranks_.size(), 0);
  std::vector<std::vector<int32_t>> r =
      RunCollective([token_id, k, p_min, n_min, params, rngs, walks](GlimmerModel& m, int slot) {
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

StepProfile GlimmerTpModel::DecodeStepProfiled(int32_t) {
  RequireReady();
  throw core::TpUnsupportedError("GlimmerTpModel::DecodeStepProfiled: profiling is not supported under tensor "
                                 "parallelism (docs/tp.md 1.2)");
}

StepProfile GlimmerTpModel::PrefillProfiled(const std::vector<int32_t>&) {
  RequireReady();
  throw core::TpUnsupportedError("GlimmerTpModel::PrefillProfiled: profiling is not supported under tensor "
                                 "parallelism (docs/tp.md 1.2)");
}

// ---- forward ------------------------------------------------------------------------------------
// Every closure owns what it reads (Appendix B N53): arguments are captured by value, per-rank rng copies live in heap
// blocks the closure co-owns.

std::vector<float> GlimmerTpModel::Prefill(const std::vector<int32_t>& token_ids) {
  std::vector<std::vector<float>> r = RunCollective([ids = token_ids](GlimmerModel& m, int) { return m.Prefill(ids); });
  RequireAllEqual(r, "Prefill logits");
  return std::move(r[0]);
}

std::vector<float> GlimmerTpModel::DecodeStep(int32_t token_id) {
  std::vector<std::vector<float>> r = RunCollective([token_id](GlimmerModel& m, int) { return m.DecodeStep(token_id); });
  RequireAllEqual(r, "DecodeStep logits");
  return std::move(r[0]);
}

int32_t GlimmerTpModel::DecodeStepGreedy(int32_t token_id) {
  const std::vector<int32_t> r = RunCollective([token_id](GlimmerModel& m, int) { return m.DecodeStepGreedy(token_id); });
  RequireAllEqual(r, "DecodeStepGreedy token");
  return r[0];
}

int32_t GlimmerTpModel::DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) {
  auto rngs = std::make_shared<std::vector<std::mt19937_64>>(ranks_.size(), rng);
  const std::vector<int32_t> r = RunCollective([token_id, params, rngs](GlimmerModel& m, int slot) {
    return m.DecodeStepSampled(token_id, params, (*rngs)[static_cast<size_t>(slot)]);
  });
  RequireAllEqual(r, "DecodeStepSampled token");
  RequireRngsEqual(*rngs, "DecodeStepSampled");
  rng = (*rngs)[0];
  return r[0];
}

}  // namespace r4dx::model
