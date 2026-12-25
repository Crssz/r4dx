#include "nemochonk_model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "dflash_draft_weights.h"
#include "linear.h"
#include "nemochonk_container_info.h"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/kernels.h"
#include "r4dx/kernels/nemochonk_kernels.h"

namespace r4dx::model {

namespace {

constexpr size_t kArenaBytes = size_t{512} << 20;     // 512 MiB main scratch per stage (supports 256K DSA indexer)
constexpr size_t kAuxArenaBytes = size_t{16} << 20;   // 16 MiB scratch for MoE shared expert overlap
constexpr int64_t kDecodeSplitKv = 8;
constexpr int64_t kMaxVerifyWindow = 16;

void SetDev(int dev) {
  R4DX_HIP_CHECK(hipSetDevice(dev));
}

// Default on: dense/sparse split single-stream HIP graph capture beats eager dispatch on all
// prompt lengths (65.49 / 65.41 / 53.83 / 47.30 tok/s on 2x R9700). Opt out with R4DX_NC_GRAPH=0.
bool NcDecodeGraphEnabled() {
  static const bool v = [] {
    const char* e = std::getenv("R4DX_NC_GRAPH");
    if (e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0)) return false;
    return true;
  }();
  return v;
}

bool NcAuxStreamEnabled() {
  static const bool v = [] {
    const char* e = std::getenv("R4DX_NC_AUX_STREAM");
    if (e == nullptr || *e == '\0' || std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0) return true;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return false;
    return true;
  }();
  return v;
}

// R4DX_NC_DFLASH_TREE=1 enables Tree-DFlash2 branching using CandidateSelector (dense regime).
bool NcDflashTreeEnabled() {
  static const bool v = [] {
    const char* e = std::getenv("R4DX_NC_DFLASH_TREE");
    return e != nullptr && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
  }();
  return v;
}

int64_t NcDflashTreeMaxNodes() {
  static const int64_t v = [] {
    const char* e = std::getenv("R4DX_NC_DFLASH_TREE_NODES");
    if (e == nullptr || *e == '\0') return int64_t{12};
    const int64_t n = std::atoll(e);
    return std::max<int64_t>(2, std::min<int64_t>(16, n));
  }();
  return v;
}

// R4DX_NC_DFLASH_TAP=head|next|mean|sum (default: next, measured highest acceptance on NemoChonk).
std::string NcDflashTapName() {
  const char* e = std::getenv("R4DX_NC_DFLASH_TAP");
  if (e == nullptr || *e == '\0') return "next";
  const std::string s(e);
  if (s == "head" || s == "next" || s == "mean" || s == "sum") return s;
  throw std::invalid_argument("R4DX_NC_DFLASH_TAP='" + s + "' (want head|next|mean|sum)");
}

Layout ParseDflashLayout(const std::string& s) {
  if (s == "bf16") return Layout::kBf16;
  if (s == "w8a16") return Layout::kW8a16;
  if (s == "w4a16") return Layout::kW4a16;
  throw std::runtime_error("NemoChonkModel: unsupported dflash layout '" + s + "'");
}

template <class Record>
bool CaptureDecodeGraph(hipStream_t s, hipGraphExec_t* exec, Record&& record) {
  if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) != hipSuccess) return false;
  struct Guard {
    hipStream_t stream;
    bool capturing = true;
    hipGraph_t graph = nullptr;
    ~Guard() {
      if (capturing) static_cast<void>(hipStreamEndCapture(stream, &graph));
      if (graph != nullptr) static_cast<void>(hipGraphDestroy(graph));
    }
  } guard{s};
  record();
  guard.capturing = false;
  if (hipStreamEndCapture(s, &guard.graph) != hipSuccess) return false;
  return hipGraphInstantiate(exec, guard.graph, nullptr, nullptr, 0) == hipSuccess;
}

}  // namespace

NemoChonkModel::HipEvent::HipEvent(int dev) : device(dev) {
  SetDev(dev);
  R4DX_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
}

NemoChonkModel::HipEvent::~HipEvent() { Reset(); }

NemoChonkModel::HipEvent& NemoChonkModel::HipEvent::operator=(HipEvent&& o) noexcept {
  if (this != &o) {
    Reset();
    device = o.device;
    ev = o.ev;
    o.ev = nullptr;
  }
  return *this;
}

void NemoChonkModel::HipEvent::Reset() {
  if (ev != nullptr) {
    int prev = 0;
    const bool ok = (hipGetDevice(&prev) == hipSuccess);
    if (ok && prev != device) static_cast<void>(hipSetDevice(device));
    static_cast<void>(hipEventDestroy(ev));
    if (ok && prev != device) static_cast<void>(hipSetDevice(prev));
    ev = nullptr;
  }
}

NemoChonkModel::GraphExec::~GraphExec() { Reset(); }

NemoChonkModel::GraphExec& NemoChonkModel::GraphExec::operator=(GraphExec&& o) noexcept {
  if (this != &o) {
    Reset();
    device = o.device;
    exec = o.exec;
    o.exec = nullptr;
  }
  return *this;
}

void NemoChonkModel::GraphExec::Reset() {
  if (exec != nullptr) {
    int prev = 0;
    const bool ok = (hipGetDevice(&prev) == hipSuccess);
    if (ok && prev != device) static_cast<void>(hipSetDevice(device));
    static_cast<void>(hipGraphExecDestroy(exec));
    if (ok && prev != device) static_cast<void>(hipSetDevice(prev));
    exec = nullptr;
  }
}

NemoChonkModel NemoChonkModel::Load(const NemoChonkModelOptions& opts) {
  EnableW8WidePrefill();
  NemoChonkModel m;
  m.opts_ = opts;
  const NemoChonkContainerInfo info = InspectNemoChonkContainer(opts.container_path);
  const NemoChonkConfig& cfg = info.config;
  m.num_layers_ = cfg.num_hidden_layers;
  m.max_ctx_ = cfg.ResolveMaxCtx(opts.max_ctx);
  m.max_chunk_ = std::max<int64_t>(1, opts.prefill_chunk);

  int cur_dev = 0;
  R4DX_HIP_CHECK(hipGetDevice(&cur_dev));

  struct StagePlan {
    int device;
    int64_t begin, end;
    bool embed, head;
  };
  std::vector<StagePlan> plans;
  if (opts.split_devices.size() == 2) {
    const int64_t k = (opts.split_layer > 0 && opts.split_layer < m.num_layers_)
                          ? opts.split_layer
                          : ChooseNemoChonkSplit(info, m.num_layers_);
    plans.push_back({opts.split_devices[0], 0, k, true, false});
    plans.push_back({opts.split_devices[1], k, m.num_layers_, false, true});
  } else if (opts.split_layer > 0 && opts.split_layer < m.num_layers_) {
    plans.push_back({cur_dev, 0, opts.split_layer, true, false});
    plans.push_back({cur_dev, opts.split_layer, m.num_layers_, false, true});
  } else {
    plans.push_back({cur_dev, 0, m.num_layers_, true, true});
  }

  m.stages_.reserve(plans.size());
  for (const auto& p : plans) {
    SetDev(p.device);
    Stage st;
    st.device = p.device;
    st.decode_graph_dense.device = p.device;
    st.decode_graph_sparse.device = p.device;
    NemoChonkLoadOptions lo{p.begin, p.end, p.embed, p.head};
    st.container = NemoChonkContainer::Load(opts.container_path, lo);
    st.stream = core::Stream();
    st.aux_stream = core::Stream();
    st.arena = core::Arena(kArenaBytes);
    st.aux_arena = core::Arena(kAuxArenaBytes);
    st.moe_fork_ev = HipEvent(p.device);
    st.moe_join_ev = HipEvent(p.device);
    st.pos_dev = core::DeviceBuffer<int32_t>(1);
    st.pos_host = core::PinnedBuffer<int32_t>(1);

    const int n_buf = (plans.size() > 1) ? 2 : 1;
    const size_t stream_elems = static_cast<size_t>(m.max_chunk_ * cfg.num_streams * cfg.hidden_size);
    for (int bi = 0; bi < n_buf; ++bi) {
      st.streams_buf[bi] = core::DeviceBuffer<uint16_t>(stream_elems);
      if (p.embed) {
        st.ids_dev[bi] = core::DeviceBuffer<int32_t>(static_cast<size_t>(m.max_chunk_));
        st.ids_host[bi] = core::PinnedBuffer<int32_t>(static_cast<size_t>(m.max_chunk_));
      }
      if (plans.size() > 1) {
        st.xfer_host[bi] = core::PinnedBuffer<uint16_t>(stream_elems);
        st.xfer_done_ev[bi] = HipEvent(p.device);
        st.h2d_done_ev[bi] = HipEvent(p.device);
      }
    }
    if (p.head) {
      st.logits_bf16 = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.max_chunk_ * cfg.vocab_size));
      st.logits_f32 = core::DeviceBuffer<float>(static_cast<size_t>(m.max_chunk_ * cfg.vocab_size));
      st.argmax_dev = core::DeviceBuffer<int32_t>(1);
      st.argmax_host = core::PinnedBuffer<int32_t>(1);
      // Warm up per-stream argmax scratch outside HIP graph capture.
      R4DX_HIP_CHECK(hipMemsetAsync(st.logits_bf16.data(), 0,
                                    static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t), st.stream.get()));
      r4dx_argmax_bf16(reinterpret_cast<int64_t>(st.logits_bf16.data()),
                       reinterpret_cast<int64_t>(st.argmax_dev.data()), cfg.vocab_size,
                       reinterpret_cast<int64_t>(st.stream.get()));
    }

    st.states.resize(static_cast<size_t>(p.end - p.begin));
    for (int64_t gi = p.begin; gi < p.end; ++gi) {
      LayerState& ls = st.states[static_cast<size_t>(gi - p.begin)];
      ls.is_recr = cfg.IsRecurrent(gi);
      if (ls.is_recr) {
        const size_t conv_n = static_cast<size_t>((cfg.ssm_conv_kernel - 1) * cfg.GdpConvChannels());
        const size_t ssm_n = static_cast<size_t>(cfg.ssm_n_group * cfg.ssm_d_state * cfg.GdpVHeadDim());
        ls.conv_state = core::DeviceBuffer<float>(conv_n);
        ls.ssm_state = core::DeviceBuffer<float>(ssm_n);
        R4DX_HIP_CHECK(hipMemsetAsync(ls.conv_state.data(), 0, conv_n * sizeof(float), st.stream.get()));
        R4DX_HIP_CHECK(hipMemsetAsync(ls.ssm_state.data(), 0, ssm_n * sizeof(float), st.stream.get()));
      } else {
        ls.k_cache = core::DeviceBuffer<uint8_t>(static_cast<size_t>(m.max_ctx_ * cfg.head_dim));
        ls.v_cache = core::DeviceBuffer<uint8_t>(static_cast<size_t>(m.max_ctx_ * cfg.head_dim));
        ls.k_scale = core::DeviceBuffer<float>(static_cast<size_t>(m.max_ctx_));
        ls.v_scale = core::DeviceBuffer<float>(static_cast<size_t>(m.max_ctx_));
        ls.idx_k_cache = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.max_ctx_ * cfg.indexer_head_dim));
      }
    }
    st.stream.Synchronize();
    m.stages_.push_back(std::move(st));
  }

  // Enable direct peer-to-peer GPU memory access when splitting across two distinct devices.
  if (m.stages_.size() == 2 && m.stages_[0].device != m.stages_[1].device) {
    const int d0 = m.stages_[0].device;
    const int d1 = m.stages_[1].device;
    int can01 = 0, can10 = 0;
    if (hipDeviceCanAccessPeer(&can01, d0, d1) == hipSuccess &&
        hipDeviceCanAccessPeer(&can10, d1, d0) == hipSuccess &&
        can01 != 0 && can10 != 0) {
      SetDev(d0);
      hipError_t e01 = hipDeviceEnablePeerAccess(d1, 0);
      if (e01 == hipErrorPeerAccessAlreadyEnabled) {
        static_cast<void>(hipGetLastError());
        e01 = hipSuccess;
      }
      SetDev(d1);
      hipError_t e10 = hipDeviceEnablePeerAccess(d0, 0);
      if (e10 == hipErrorPeerAccessAlreadyEnabled) {
        static_cast<void>(hipGetLastError());
        e10 = hipSuccess;
      }
      if (e01 == hipSuccess && e10 == hipSuccess) {
        m.p2p_enabled_ = true;
        std::fprintf(stderr, "[nemochonk] enabled direct P2P transfer between GPU %d and GPU %d\n", d0, d1);
      } else {
        static_cast<void>(hipGetLastError());
      }
    }
  }

  // Optional DFlash2 speculative drafter (loaded on the last stage next to lm_head).
  if (!opts.dflash_container.empty()) {
    if (opts.dflash_draft_k <= 0) {
      throw std::invalid_argument("NemoChonkModel::Load: dflash_container is set but dflash_draft_k <= 0");
    }
    if (m.max_chunk_ < kMaxVerifyWindow) {
      throw std::invalid_argument("NemoChonkModel::Load: DFlash needs prefill_chunk >= 16");
    }
    const DflashDraftWeights peek = DflashDraftWeights::Open(opts.dflash_container);
    const Dflash2Config& dc = peek.Config();
    if (dc.target_layers.empty()) {
      throw std::runtime_error("NemoChonkModel::Load: dflash container has empty target_layers");
    }
    if (opts.dflash_draft_k > dc.block_size - 1) {
      throw std::invalid_argument("NemoChonkModel::Load: dflash_draft_k (" + std::to_string(opts.dflash_draft_k) +
                                  ") exceeds block_size - 1 (" + std::to_string(dc.block_size - 1) + ")");
    }
    if (dc.vocab_size != cfg.vocab_size) {
      throw std::runtime_error("NemoChonkModel::Load: dflash vocab_size mismatch");
    }
    if (dc.block_size > kMaxVerifyWindow) {
      throw std::runtime_error("NemoChonkModel::Load: dflash block_size > 16 is not supported");
    }

    const std::string tap_name = NcDflashTapName();
    m.dflash_tap_mode_ = (tap_name == "mean") ? 1 : (tap_name == "sum") ? 2 : 0;
    m.dflash_n_taps_ = static_cast<int64_t>(dc.target_layers.size());
    m.dflash_draft_k_ = opts.dflash_draft_k;

    // Fetch hc_head_read weights to host once so any stage can use them for "head"/"next" tap mode.
    std::vector<float> head_read_host(static_cast<size_t>(cfg.num_streams), 0.0f);
    {
      Stage& last = m.stages_.back();
      SetDev(last.device);
      R4DX_HIP_CHECK(hipMemcpy(head_read_host.data(), last.container.HcHeadRead().data(),
                               head_read_host.size() * sizeof(float), hipMemcpyDeviceToHost));
    }

    auto read_layer_attn_read = [&](int64_t global_idx) -> std::vector<float> {
      std::vector<float> buf(static_cast<size_t>(cfg.num_streams), 0.0f);
      for (auto& s_ref : m.stages_) {
        if (global_idx >= s_ref.container.LayerBegin() && global_idx < s_ref.container.LayerEnd()) {
          SetDev(s_ref.device);
          R4DX_HIP_CHECK(hipMemcpy(buf.data(), s_ref.container.Layer(global_idx).hc_attn_read.data(),
                                   buf.size() * sizeof(float), hipMemcpyDeviceToHost));
          return buf;
        }
      }
      throw std::runtime_error("NemoChonkModel::Load: layer " + std::to_string(global_idx) + " not loaded");
    };

    const size_t feat_elems = static_cast<size_t>(m.max_chunk_ * m.dflash_n_taps_ * cfg.hidden_size);
    for (size_t si = 0; si < m.stages_.size(); ++si) {
      Stage& st = m.stages_[si];
      SetDev(st.device);
      st.feat_dev = core::DeviceBuffer<uint16_t>(feat_elems);
      if (m.stages_.size() > 1 && si + 1 < m.stages_.size()) {
        st.feat_host = core::PinnedBuffer<uint16_t>(feat_elems);
      }
      if (m.stages_.size() > 1 && si == 0) {
        const size_t emb_elems = static_cast<size_t>(kMaxVerifyWindow * cfg.hidden_size);
        st.dflash_embed_dev = core::DeviceBuffer<uint16_t>(emb_elems);
        st.dflash_embed_host = core::PinnedBuffer<uint16_t>(emb_elems);
      }
      if (si + 1 == m.stages_.size()) {
        st.verify_argmax_dev = core::DeviceBuffer<int32_t>(static_cast<size_t>(kMaxVerifyWindow));
        st.verify_argmax_host = core::PinnedBuffer<int32_t>(static_cast<size_t>(kMaxVerifyWindow));
        st.tree_feat_compact = core::DeviceBuffer<uint16_t>(
            static_cast<size_t>(kMaxVerifyWindow * m.dflash_n_taps_ * cfg.hidden_size));
      }
      st.tree_parent_dev = core::DeviceBuffer<int32_t>(static_cast<size_t>(kMaxVerifyWindow));
      st.tree_mask_dev = core::DeviceBuffer<uint32_t>(static_cast<size_t>(kMaxVerifyWindow));
      // Allocate GDP rollback history buffers for VerifyWindow.
      for (auto& ls : st.states) {
        if (!ls.is_recr) continue;
        ls.conv_hist = core::DeviceBuffer<float>(static_cast<size_t>(kMaxVerifyWindow) * ls.conv_state.size());
        ls.ssm_hist = core::DeviceBuffer<float>(static_cast<size_t>(kMaxVerifyWindow) * ls.ssm_state.size());
      }
    }

    for (size_t k = 0; k < dc.target_layers.size(); ++k) {
      const int64_t tap_gi = dc.target_layers[k] - 1;
      if (tap_gi < 0 || tap_gi >= m.num_layers_) {
        throw std::runtime_error("NemoChonkModel::Load: dflash target_layer " +
                                 std::to_string(dc.target_layers[k]) + " out of range");
      }
      std::vector<float> w_host;
      if (m.dflash_tap_mode_ == 0) {
        if (tap_name == "head") {
          w_host = head_read_host;
        } else {
          w_host = (tap_gi + 1 < m.num_layers_) ? read_layer_attn_read(tap_gi + 1) : head_read_host;
        }
      }
      for (auto& st : m.stages_) {
        if (tap_gi >= st.container.LayerBegin() && tap_gi < st.container.LayerEnd()) {
          SetDev(st.device);
          TapSlot ts;
          ts.local_layer = tap_gi - st.container.LayerBegin();
          ts.tap_idx = static_cast<int64_t>(k);
          if (!w_host.empty()) {
            ts.w_read = core::DeviceBuffer<float>(w_host.size());
            ts.w_read.CopyFromHost(w_host.data(), w_host.size());
          }
          st.dflash_taps.push_back(std::move(ts));
          break;
        }
      }
    }

    Stage& last = m.stages_.back();
    SetDev(last.device);
    DflashDraftOptions dopt;
    dopt.container_path = opts.dflash_container;
    dopt.layout = dc.layout.empty() ? Layout::kBf16 : ParseDflashLayout(dc.layout);
    dopt.max_inject_rows = 64;
    dopt.lm_head_vocab = cfg.vocab_size;
    dopt.global_vocab = cfg.vocab_size;
    m.dflash_.emplace(DflashDraft::Load(dopt));
    std::fprintf(stderr,
                 "[nemochonk] loaded DFlash2 drafter on dev %d (layout=%s, block=%lld, k=%lld, tap_mode=%s, "
                 "taps=%lld)\n",
                 last.device, dc.layout.empty() ? "bf16" : dc.layout.c_str(),
                 static_cast<long long>(dc.block_size), static_cast<long long>(m.dflash_draft_k_),
                 tap_name.c_str(), static_cast<long long>(m.dflash_n_taps_));
  }

  SetDev(cur_dev);
  return m;
}

void NemoChonkModel::Reset() {
  for (auto& st : stages_) {
    SetDev(st.device);
    for (auto& ls : st.states) {
      if (ls.is_recr) {
        R4DX_HIP_CHECK(hipMemsetAsync(ls.conv_state.data(), 0, ls.conv_state.size() * sizeof(float), st.stream.get()));
        R4DX_HIP_CHECK(hipMemsetAsync(ls.ssm_state.data(), 0, ls.ssm_state.size() * sizeof(float), st.stream.get()));
      }
    }
    st.stream.Synchronize();
  }
  pos_ = 0;
  ckpt_pos_ = -1;
  verified_rows_ = 0;
  if (dflash_.has_value()) dflash_->Reset();
}

void NemoChonkModel::SaveCheckpoint() {
  for (auto& st : stages_) {
    SetDev(st.device);
    for (auto& ls : st.states) {
      if (!ls.is_recr) continue;
      if (ls.ckpt_conv.size() != ls.conv_state.size()) {
        ls.ckpt_conv = core::DeviceBuffer<float>(ls.conv_state.size());
      }
      if (ls.ckpt_ssm.size() != ls.ssm_state.size()) {
        ls.ckpt_ssm = core::DeviceBuffer<float>(ls.ssm_state.size());
      }
      R4DX_HIP_CHECK(hipMemcpyAsync(ls.ckpt_conv.data(), ls.conv_state.data(),
                                    ls.conv_state.size() * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
      R4DX_HIP_CHECK(hipMemcpyAsync(ls.ckpt_ssm.data(), ls.ssm_state.data(),
                                    ls.ssm_state.size() * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
    }
    st.stream.Synchronize();
  }
  ckpt_pos_ = pos_;
}

void NemoChonkModel::RestoreCheckpoint() {
  if (ckpt_pos_ < 0) {
    throw std::runtime_error("NemoChonkModel::RestoreCheckpoint: no checkpoint saved");
  }
  for (auto& st : stages_) {
    SetDev(st.device);
    for (auto& ls : st.states) {
      if (!ls.is_recr) continue;
      R4DX_HIP_CHECK(hipMemcpyAsync(ls.conv_state.data(), ls.ckpt_conv.data(),
                                    ls.conv_state.size() * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
      R4DX_HIP_CHECK(hipMemcpyAsync(ls.ssm_state.data(), ls.ckpt_ssm.data(),
                                    ls.ssm_state.size() * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
    }
    st.stream.Synchronize();
  }
  pos_ = ckpt_pos_;
  verified_rows_ = 0;
  if (dflash_.has_value()) dflash_->Rewind(ckpt_pos_);
}

void NemoChonkModel::RunLinear(hipStream_t s, core::Arena& arena, const QuantLinear& w,
                               const uint16_t* x, uint16_t* out, int64_t T) {
  if (w.layout == Layout::kBf16 && (w.N % 16 != 0 || w.K % 16 != 0)) {
    r4dx_nc_linear_bf16(x, w.bf16_w.data(), out, T, w.N, w.K, s);
    return;
  }
  try {
    ApplyLinear(s, arena, w, x, out, T);
  } catch (const std::bad_alloc&) {
    std::fprintf(stderr, "nemochonk: arena exhausted in linear N=%lld K=%lld T=%lld layout=%d used=%zu cap=%zu\n",
                 static_cast<long long>(w.N), static_cast<long long>(w.K), static_cast<long long>(T),
                 static_cast<int>(w.layout), arena.used_bytes(), arena.capacity_bytes());
    throw;
  }
}

void NemoChonkModel::RunStage(Stage& st, int slot, int64_t T, int64_t start_pos, const int32_t* pos_dev,
                              bool want_logits, bool all_rows, bool capture_argmax,
                              bool allow_aux, bool record_gdp_hist, bool force_indexer,
                              const int32_t* tree_parent_dev, const uint32_t* tree_mask_dev) {
  const NemoChonkConfig& cfg = st.container.Config();
  const int64_t H = cfg.hidden_size;
  const int64_t S = cfg.num_streams;
  const float eps = static_cast<float>(cfg.rms_norm_eps);
  const float ln_eps = static_cast<float>(cfg.layer_norm_eps);
  hipStream_t s = st.stream.get();
  hipStream_t aux_s = st.aux_stream.get();
  const bool use_aux = allow_aux && NcAuxStreamEnabled();
  const bool capture_feats = dflash_.has_value() && dflash_injection_enabled_ && !st.dflash_taps.empty();
  const int64_t n_layers = st.container.NumLoadedLayers();
  ScopedW4a16WideRows wide_w4(T > 64 ? std::min<int64_t>(T, 256) : 0);

  uint16_t* streams = st.streams_buf[slot].data();
  const auto stage_mark = st.arena.Mark();
  uint16_t* cur = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
  uint16_t* shortcut = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
  uint16_t* attn_out = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
  uint16_t* ffn_out = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
  uint16_t* head_h = (want_logits && st.container.HasHead())
                         ? st.arena.Alloc<uint16_t>(static_cast<size_t>((all_rows ? T : 1) * H))
                         : nullptr;
  bool head_norm_done = false;

  if (n_layers > 0) {
    const NemoChonkLayerWeights& lw0 = st.container.LayerByLocalIdx(0);
    r4dx_nc_hc_read_norm_bf16(streams, lw0.hc_attn_read.data(), lw0.attn_norm.data(), cur, T, S, H, eps, s);
    if (lw0.has_moe) {
      r4dx_nc_hc_read_norm_bf16(streams, lw0.hc_moe_read.data(), lw0.moe_pre_exp_norm.data(), shortcut, T, S, H, eps, s);
    }
  }

  for (int64_t local = 0; local < n_layers; ++local) {
    const int64_t gi = st.container.LayerBegin() + local;
    const NemoChonkLayerWeights& lw = st.container.LayerByLocalIdx(local);
    LayerState& ls = st.states[static_cast<size_t>(local)];
    const bool has_next = (local + 1 < n_layers);
    const NemoChonkLayerWeights* next_lw = has_next ? &st.container.LayerByLocalIdx(local + 1) : nullptr;

    const auto mark = st.arena.Mark();
    const auto aux_mark = st.aux_arena.Mark();

    if (lw.is_recr) {
      const int64_t qd = cfg.GdpQDim();
      const int64_t kd = cfg.GdpKDim();
      const int64_t vd = cfg.GdpVDim();
      const int64_t ch = qd + kd + vd;
      const int64_t gh = cfg.ssm_n_group;
      const int64_t gd = cfg.ssm_d_state;
      const int64_t gv = cfg.GdpVHeadDim();
      const int64_t gr = cfg.ssm_householder_count;

      uint16_t* q = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * qd));
      uint16_t* k = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * kd));
      uint16_t* v = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * vd));
      uint16_t* alpha = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * gh));
      uint16_t* beta = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * gh * gr));
      uint16_t* gate = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * cfg.ssm_d_inner));
      float* mixed = st.arena.Alloc<float>(static_cast<size_t>(T * ch));
      uint16_t* gdp_out = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * cfg.ssm_d_inner));

      RunLinear(s, st.arena, lw.gdp_q, cur, q, T);
      RunLinear(s, st.arena, lw.gdp_k, cur, k, T);
      RunLinear(s, st.arena, lw.gdp_v, cur, v, T);
      RunLinear(s, st.arena, lw.gdp_alpha, cur, alpha, T);
      RunLinear(s, st.arena, lw.gdp_beta, cur, beta, T);
      RunLinear(s, st.arena, lw.gdp_gate, cur, gate, T);

      float* conv_hist_ptr = record_gdp_hist ? ls.conv_hist.data() : nullptr;
      float* ssm_hist_ptr = record_gdp_hist ? ls.ssm_hist.data() : nullptr;
      float* gdp_raw_out = st.arena.Alloc<float>(static_cast<size_t>(T * gh * gv));
      float* gdp_decay = st.arena.Alloc<float>(static_cast<size_t>(T * gh));
      float* gdp_beta = st.arena.Alloc<float>(static_cast<size_t>(T * gh * gr));
      r4dx_nc_gdp_concat_conv_silu_f32(q, k, v, lw.gdp_conv1d.data(), ls.conv_state.data(), mixed,
                                       T, qd, kd, vd, cfg.ssm_conv_kernel, s, conv_hist_ptr, tree_parent_dev);
      r4dx_nc_gdp_recurrent_bf16(mixed, alpha, beta, gate, lw.gdp_a.data(), lw.gdp_dt_bias.data(),
                                 lw.gdp_norm.data(), ls.ssm_state.data(), gdp_out,
                                 T, gh, gd, gv, gr, eps, cfg.ssm_decay_min, s, ssm_hist_ptr,
                                 gdp_raw_out, gdp_decay, gdp_beta, tree_parent_dev);
      RunLinear(s, st.arena, lw.gdp_o, gdp_out, attn_out, T);
    } else {
      const int64_t nh = cfg.num_attention_heads;
      const int64_t hd = cfg.head_dim;
      const int64_t ih = cfg.indexer_n_heads;
      const int64_t idim = cfg.indexer_head_dim;
      const int64_t top_k = cfg.indexer_top_k;

      uint16_t* q = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * nh * hd));
      uint16_t* k = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * hd));
      uint16_t* v = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * hd));
      uint16_t* ki_raw = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * idim));
      uint16_t* mqa_out = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * nh * hd));

      RunLinear(s, st.arena, lw.attn_q, cur, q, T);
      RunLinear(s, st.arena, lw.attn_k, cur, k, T);
      RunLinear(s, st.arena, lw.attn_v, cur, v, T);
      r4dx_nc_append_kv_fp8(k, v, ls.k_cache.data(), ls.v_cache.data(),
                            ls.k_scale.data(), ls.v_scale.data(),
                            T, start_pos, pos_dev, hd, s);

      RunLinear(s, st.arena, lw.idx_k_proj, cur, ki_raw, T);
      r4dx_nc_layernorm_bf16_cache(ki_raw, lw.idx_k_norm.data(), lw.idx_k_norm_bias.data(),
                                   ls.idx_k_cache.data(), T, start_pos, pos_dev, idim, ln_eps, s);

      int32_t* sel = nullptr;
      const bool run_indexer = (tree_mask_dev == nullptr) &&
                               ((pos_dev != nullptr) ? force_indexer : (start_pos + T > top_k));
      if (run_indexer) {
        const int64_t max_n_kv = (pos_dev != nullptr) ? max_ctx_ : (start_pos + T);
        uint16_t* xn = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
        uint16_t* q_idx = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * ih * idim));
        uint16_t* w_idx = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * ih));
        float* score_scratch = st.arena.Alloc<float>(static_cast<size_t>(T * max_n_kv));
        sel = st.arena.Alloc<int32_t>(static_cast<size_t>(T * top_k));
        r4dx_nc_layernorm_bf16(cur, lw.idx_q_norm.data(), lw.idx_q_norm_bias.data(), xn, T, H, ln_eps, s);
        RunLinear(s, st.arena, lw.idx_q_proj, xn, q_idx, T);
        r4dx_nc_linear_bf16(cur, lw.idx_w_proj.data(), w_idx, T, ih, H, s);
        r4dx_nc_indexer_topk(q_idx, ls.idx_k_cache.data(), w_idx, sel, score_scratch,
                             T, start_pos, pos_dev, ih, idim, top_k, max_n_kv, s);
      }

      float* split_o = nullptr;
      float* split_m = nullptr;
      float* split_l = nullptr;
      const int64_t split_kv = (T == 1) ? kDecodeSplitKv : (T <= 16 ? 4 : 1);
      if (split_kv > 1) {
        split_o = st.arena.Alloc<float>(static_cast<size_t>(T * nh * split_kv * hd));
        split_m = st.arena.Alloc<float>(static_cast<size_t>(T * nh * split_kv));
        split_l = st.arena.Alloc<float>(static_cast<size_t>(T * nh * split_kv));
      }
      const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
      r4dx_nc_mqa_attn_fp8(q, ls.k_cache.data(), ls.v_cache.data(),
                           ls.k_scale.data(), ls.v_scale.data(), sel, mqa_out,
                           split_o, split_m, split_l,
                           T, start_pos, pos_dev, nh, hd, top_k, split_kv, scale, s, tree_mask_dev);
      RunLinear(s, st.arena, lw.attn_o, mqa_out, attn_out, T);
    }

    if (lw.has_dense_ffn || lw.has_moe) {
      uint16_t* cur_f = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
      r4dx_nc_hc_write_mix_read_norm_bf16(
          streams, lw.hc_attn_mix.data(), lw.hc_attn_write.data(), attn_out, streams,
          lw.hc_ffn_read.data(), lw.ffn_norm.data(), cur_f,
          nullptr, nullptr, nullptr,
          T, S, H, eps, s);

      if (lw.has_dense_ffn) {
        const int64_t dff = cfg.feed_forward_length[static_cast<size_t>(gi)];
        uint16_t* up = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * dff));
        RunLinear(s, st.arena, lw.mlp_up, cur_f, up, T);
        r4dx_nc_relu_sqr_tanh_clamp_bf16(up, up, T * dff, cfg.relu_clamp, s);
        RunLinear(s, st.arena, lw.mlp_down, up, ffn_out, T);
      } else {
        const int64_t eff = cfg.expert_feed_forward_length[static_cast<size_t>(gi)];
        const int64_t L = cfg.moe_latent_size;
        const int64_t E = cfg.num_experts;
        const int64_t K = cfg.num_experts_per_tok;

        int32_t* topk_ids = st.arena.Alloc<int32_t>(static_cast<size_t>(T * K));
        float* topk_w = st.arena.Alloc<float>(static_cast<size_t>(T * K));
        uint16_t* latent = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * L));
        uint16_t* lat_norm = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * L));
        uint16_t* routed_out = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
        uint16_t* sh_up = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * eff));
        uint16_t* sh_out = st.arena.Alloc<uint16_t>(static_cast<size_t>(T * H));
        float* prob_scratch = st.arena.Alloc<float>(static_cast<size_t>(T * E));
        float* sel_scratch = st.arena.Alloc<float>(static_cast<size_t>(T * E));
        const bool use_iq3 = lw.moe_experts.is_iq3xxs;
        const bool use_w4 = lw.moe_experts.is_w4a16;
        float* down_scratch = (use_w4 || use_iq3)
                                  ? st.arena.Alloc<float>(static_cast<size_t>(T * K * L))
                                  : nullptr;
        uint16_t* latent_f16 = (use_w4 || (use_iq3 && T >= 2))
                                   ? st.arena.Alloc<uint16_t>(static_cast<size_t>(T * L))
                                   : nullptr;
        uint16_t* exp_act_f16 = (use_w4 || (use_iq3 && T >= 2))
                                    ? st.arena.Alloc<uint16_t>(static_cast<size_t>(T * K * eff))
                                    : nullptr;
        float* exp_act_f32 = (use_w4 || (use_iq3 && T >= 2))
                                 ? nullptr
                                 : st.arena.Alloc<float>(static_cast<size_t>(T * K * eff));
        float* lat_f32 = (use_w4 || use_iq3)
                             ? nullptr
                             : st.arena.Alloc<float>(static_cast<size_t>(T * L));
        int32_t* exp_counts = nullptr;
        int32_t* exp_offsets = nullptr;
        int32_t* sorted_tk = nullptr;
        int32_t* grp_expert = nullptr;
        int32_t* grp_start = nullptr;
        int32_t* grp_count = nullptr;
        int32_t* plan_meta = nullptr;
        if ((use_w4 || use_iq3) && T >= 2) {
          const int64_t n_tk = T * K;
          const int64_t max_g = std::min<int64_t>(n_tk, E + n_tk / 16);
          exp_counts = st.arena.Alloc<int32_t>(static_cast<size_t>(E));
          exp_offsets = st.arena.Alloc<int32_t>(static_cast<size_t>(E + 1));
          sorted_tk = st.arena.Alloc<int32_t>(static_cast<size_t>(n_tk));
          grp_expert = st.arena.Alloc<int32_t>(static_cast<size_t>(max_g));
          grp_start = st.arena.Alloc<int32_t>(static_cast<size_t>(max_g));
          grp_count = st.arena.Alloc<int32_t>(static_cast<size_t>(max_g));
          plan_meta = st.arena.Alloc<int32_t>(1);
        }

        r4dx_nc_router_topk_f32(shortcut, lw.moe_router.data(), lw.moe_expert_bias.data(),
                                topk_ids, topk_w, prob_scratch, sel_scratch, T, H, E, K,
                                cfg.expert_weights_norm, cfg.router_bias_on_logits, cfg.expert_weights_scale, s);
        RunLinear(s, st.arena, lw.moe_latent_down, shortcut, latent, T);

        if (use_aux) {
          R4DX_HIP_CHECK(hipEventRecord(st.moe_fork_ev.ev, s));
          R4DX_HIP_CHECK(hipStreamWaitEvent(aux_s, st.moe_fork_ev.ev, 0));
          RunLinear(aux_s, st.aux_arena, lw.moe_shared_up, cur_f, sh_up, T);
          r4dx_nc_relu_sqr_tanh_clamp_bf16(sh_up, sh_up, T * eff, cfg.relu_clamp, aux_s);
          RunLinear(aux_s, st.aux_arena, lw.moe_shared_down, sh_up, sh_out, T);
          R4DX_HIP_CHECK(hipEventRecord(st.moe_join_ev.ev, aux_s));
        }

        if (use_iq3) {
          r4dx_nc_moe_experts_iq3xxs(latent, topk_ids, topk_w,
                                     lw.moe_experts.up_iq3xxs.data(), lw.moe_experts.down_iq3xxs.data(),
                                     lw.moe_experts.up_native_fmt, lw.moe_experts.down_native_fmt,
                                     exp_act_f32, down_scratch,
                                     lw.moe_routed_norm.data(), lat_norm, nullptr,
                                     T, L, E, eff, K, cfg.relu_clamp, eps, s,
                                     latent_f16, exp_act_f16,
                                     exp_counts, exp_offsets, sorted_tk,
                                     grp_expert, grp_start, grp_count, plan_meta);
        } else if (use_w4) {
          r4dx_nc_moe_experts_w4a16(latent, topk_ids, topk_w,
                                    lw.moe_experts.up_wq.data(), lw.moe_experts.up_wsz.data(),
                                    lw.moe_experts.down_wq.data(), lw.moe_experts.down_wsz.data(),
                                    latent_f16, exp_act_f16, down_scratch,
                                    exp_counts, exp_offsets, sorted_tk,
                                    grp_expert, grp_start, grp_count, plan_meta,
                                    lw.moe_routed_norm.data(), lat_norm, nullptr,
                                    T, L, E, eff, K, lw.moe_experts.w4a16_group,
                                    cfg.relu_clamp, eps, s);
        } else {
          r4dx_nc_moe_experts_bf16(latent, topk_ids, topk_w,
                                   lw.moe_experts.up_bf16.data(), lw.moe_experts.down_bf16.data(),
                                   exp_act_f32, lat_f32, T, L, eff, K, cfg.relu_clamp, s);
          r4dx_nc_rmsnorm_f32_to_bf16(lat_f32, lw.moe_routed_norm.data(), lat_norm, T, L, eps, s);
        }
        RunLinear(s, st.arena, lw.moe_latent_up, lat_norm, routed_out, T);

        if (use_aux) {
          R4DX_HIP_CHECK(hipStreamWaitEvent(s, st.moe_join_ev.ev, 0));
        } else {
          RunLinear(s, st.arena, lw.moe_shared_up, cur_f, sh_up, T);
          r4dx_nc_relu_sqr_tanh_clamp_bf16(sh_up, sh_up, T * eff, cfg.relu_clamp, s);
          RunLinear(s, st.arena, lw.moe_shared_down, sh_up, sh_out, T);
        }

        r4dx_nc_add_bf16(routed_out, sh_out, ffn_out, T * H, s);
      }

      if (has_next) {
        r4dx_nc_hc_write_mix_read_norm_bf16(
            streams, lw.hc_ffn_mix.data(), lw.hc_ffn_write.data(), ffn_out, streams,
            next_lw->hc_attn_read.data(), next_lw->attn_norm.data(), cur,
            next_lw->has_moe ? next_lw->hc_moe_read.data() : nullptr,
            next_lw->has_moe ? next_lw->moe_pre_exp_norm.data() : nullptr,
            next_lw->has_moe ? shortcut : nullptr,
            T, S, H, eps, s);
      } else if (head_h != nullptr && (all_rows || T == 1)) {
        r4dx_nc_hc_write_mix_read_norm_bf16(
            streams, lw.hc_ffn_mix.data(), lw.hc_ffn_write.data(), ffn_out, streams,
            st.container.HcHeadRead().data(), st.container.FinalNorm().data(), head_h,
            nullptr, nullptr, nullptr,
            T, S, H, eps, s);
        head_norm_done = true;
      } else {
        r4dx_nc_hc_write_mix_bf16(streams, lw.hc_ffn_mix.data(), lw.hc_ffn_write.data(), ffn_out, streams, T, S, H, s);
      }
    } else {
      // Attention/GDP-only layer (no FFN/MoE).
      if (has_next) {
        r4dx_nc_hc_write_mix_read_norm_bf16(
            streams, lw.hc_attn_mix.data(), lw.hc_attn_write.data(), attn_out, streams,
            next_lw->hc_attn_read.data(), next_lw->attn_norm.data(), cur,
            next_lw->has_moe ? next_lw->hc_moe_read.data() : nullptr,
            next_lw->has_moe ? next_lw->moe_pre_exp_norm.data() : nullptr,
            next_lw->has_moe ? shortcut : nullptr,
            T, S, H, eps, s);
      } else if (head_h != nullptr && (all_rows || T == 1)) {
        r4dx_nc_hc_write_mix_read_norm_bf16(
            streams, lw.hc_attn_mix.data(), lw.hc_attn_write.data(), attn_out, streams,
            st.container.HcHeadRead().data(), st.container.FinalNorm().data(), head_h,
            nullptr, nullptr, nullptr,
            T, S, H, eps, s);
        head_norm_done = true;
      } else {
        r4dx_nc_hc_write_mix_bf16(streams, lw.hc_attn_mix.data(), lw.hc_attn_write.data(), attn_out, streams, T, S, H, s);
      }
    }

    // DFlash2 post-block readout feature tap (streams holds the updated 3-stream residual).
    if (capture_feats) {
      for (const TapSlot& ts : st.dflash_taps) {
        if (ts.local_layer == local) {
          r4dx_nc_hc_read_bf16(streams, ts.w_read.data(),
                               st.feat_dev.data() + ts.tap_idx * H,
                               T, S, H, dflash_n_taps_ * H, dflash_tap_mode_, s);
          break;
        }
      }
    }

    st.arena.Rewind(mark);
    st.aux_arena.Rewind(aux_mark);  // aux stream work is stream-ordered; safe to reuse next layer
  }

  if (want_logits && st.container.HasHead()) {
    const int64_t V = cfg.vocab_size;
    if (!head_norm_done) {
      if (all_rows) {
        r4dx_nc_hc_read_norm_bf16(streams, st.container.HcHeadRead().data(), st.container.FinalNorm().data(),
                                  head_h, T, S, H, eps, s);
      } else {
        const uint16_t* last_stream = streams + (T - 1) * S * H;
        r4dx_nc_hc_read_norm_bf16(last_stream, st.container.HcHeadRead().data(), st.container.FinalNorm().data(),
                                  head_h, 1, S, H, eps, s);
      }
    }
    const int64_t out_rows = all_rows ? T : 1;
    RunLinear(s, st.arena, st.container.LmHead(), head_h, st.logits_bf16.data(), out_rows);
    if (capture_argmax) {
      r4dx_argmax_bf16(reinterpret_cast<int64_t>(st.logits_bf16.data()),
                       reinterpret_cast<int64_t>(st.argmax_dev.data()), V,
                       reinterpret_cast<int64_t>(s));
    } else if (!(record_gdp_hist && all_rows)) {
      r4dx_nc_bf16_to_f32(st.logits_bf16.data(), st.logits_f32.data(), out_rows * V, s);
    }
  }
  st.arena.Rewind(stage_mark);
}

void NemoChonkModel::InjectDflashRows(int64_t rows, int64_t start_pos, const uint16_t* feat_override) {
  if (!dflash_.has_value() || !dflash_injection_enabled_ || rows <= 0) return;
  Stage& last = stages_.back();
  SetDev(last.device);
  const int64_t H = Config().hidden_size;
  const int64_t feat_cols = dflash_n_taps_ * H;
  const uint16_t* src = (feat_override != nullptr) ? feat_override : last.feat_dev.data();
  for (int64_t off = 0; off < rows; off += 64) {
    const int64_t n = std::min<int64_t>(64, rows - off);
    dflash_->InjectFeatures(last.stream, last.arena,
                            src + off * feat_cols, n, start_pos + off);
  }
}

std::vector<float> NemoChonkModel::RunChunk(const std::vector<int32_t>& token_ids, bool want_logits) {
  const int64_t T = static_cast<int64_t>(token_ids.size());
  if (T <= 0) return {};
  if (pos_ + T > max_ctx_) {
    throw std::runtime_error("NemoChonkModel: context limit exceeded (" + std::to_string(pos_ + T) + " > " +
                             std::to_string(max_ctx_) + ")");
  }
  const NemoChonkConfig& cfg = Config();
  const int64_t S = cfg.num_streams;
  const int64_t H = cfg.hidden_size;
  const int64_t V = cfg.vocab_size;
  const bool feed_dflash = dflash_.has_value() && dflash_injection_enabled_;
  const int64_t start_pos = pos_;

  for (size_t si = 0; si < stages_.size(); ++si) {
    Stage& st = stages_[si];
    SetDev(st.device);
    if (si == 0) {
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipEventSynchronize(st.h2d_done_ev[0].ev));
      }
      std::memcpy(st.ids_host[0].data(), token_ids.data(), static_cast<size_t>(T) * sizeof(int32_t));
      R4DX_HIP_CHECK(hipMemcpyAsync(st.ids_dev[0].data(), st.ids_host[0].data(),
                                    static_cast<size_t>(T) * sizeof(int32_t),
                                    hipMemcpyHostToDevice, st.stream.get()));
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipEventRecord(st.h2d_done_ev[0].ev, st.stream.get()));
      }
      r4dx_nc_embed_repeat_bf16(st.container.EmbedTokensDevice().data(), st.ids_dev[0].data(),
                                st.streams_buf[0].data(), T, S, H, st.stream.get());
    } else {
      Stage& prev = stages_[si - 1];
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipStreamWaitEvent(st.stream.get(), prev.xfer_done_ev[0].ev, 0));
      } else {
        const size_t xfer_elems = static_cast<size_t>(T * S * H);
        R4DX_HIP_CHECK(hipMemcpyAsync(st.streams_buf[0].data(), prev.xfer_host[0].data(),
                                      xfer_elems * sizeof(uint16_t), hipMemcpyHostToDevice, st.stream.get()));
        if (feed_dflash && !prev.dflash_taps.empty()) {
          const size_t feat_elems = static_cast<size_t>(T * dflash_n_taps_ * H);
          R4DX_HIP_CHECK(hipMemcpyAsync(st.feat_dev.data(), prev.feat_host.data(),
                                        feat_elems * sizeof(uint16_t), hipMemcpyHostToDevice, st.stream.get()));
        }
      }
    }
    const bool is_last = (si + 1 == stages_.size());
    RunStage(st, /*slot=*/0, T, start_pos, /*pos_dev=*/nullptr, want_logits && is_last,
             /*all_rows=*/false, /*capture_argmax=*/false);
    if (!is_last) {
      const size_t xfer_elems = static_cast<size_t>(T * S * H);
      if (p2p_enabled_) {
        Stage& next = stages_[si + 1];
        R4DX_HIP_CHECK(hipStreamWaitEvent(st.stream.get(), next.h2d_done_ev[0].ev, 0));
        R4DX_HIP_CHECK(hipMemcpyPeerAsync(next.streams_buf[0].data(), next.device,
                                          st.streams_buf[0].data(), st.device,
                                          xfer_elems * sizeof(uint16_t), st.stream.get()));
        if (feed_dflash && !st.dflash_taps.empty()) {
          const size_t feat_elems = static_cast<size_t>(T * dflash_n_taps_ * H);
          R4DX_HIP_CHECK(hipMemcpyPeerAsync(next.feat_dev.data(), next.device,
                                            st.feat_dev.data(), st.device,
                                            feat_elems * sizeof(uint16_t), st.stream.get()));
        }
        R4DX_HIP_CHECK(hipEventRecord(st.xfer_done_ev[0].ev, st.stream.get()));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(st.xfer_host[0].data(), st.streams_buf[0].data(),
                                      xfer_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, st.stream.get()));
        if (feed_dflash && !st.dflash_taps.empty()) {
          const size_t feat_elems = static_cast<size_t>(T * dflash_n_taps_ * H);
          R4DX_HIP_CHECK(hipMemcpyAsync(st.feat_host.data(), st.feat_dev.data(),
                                        feat_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, st.stream.get()));
        }
        st.stream.Synchronize();
      }
    }
  }

  if (feed_dflash) {
    InjectDflashRows(T, start_pos);
  }
  if (p2p_enabled_ && stages_.size() > 1) {
    // Signal stage 0 that stage 1 has finished reading streams_buf[0] and feat_dev.
    Stage& last = stages_.back();
    SetDev(last.device);
    R4DX_HIP_CHECK(hipEventRecord(last.h2d_done_ev[0].ev, last.stream.get()));
  }
  pos_ += T;
  std::vector<float> out;
  if (want_logits) {
    Stage& last = stages_.back();
    SetDev(last.device);
    out.resize(static_cast<size_t>(V));
    R4DX_HIP_CHECK(hipMemcpyAsync(out.data(), last.logits_f32.data(),
                                  static_cast<size_t>(V) * sizeof(float), hipMemcpyDeviceToHost, last.stream.get()));
    last.stream.Synchronize();
  }
  return out;
}

std::vector<float> NemoChonkModel::Prefill(const std::vector<int32_t>& token_ids) {
  if (token_ids.empty()) return {};
  const int64_t total_T = static_cast<int64_t>(token_ids.size());
  if (pos_ + total_T > max_ctx_) {
    throw std::runtime_error("NemoChonkModel: context limit exceeded (" + std::to_string(pos_ + total_T) + " > " +
                             std::to_string(max_ctx_) + ")");
  }

  const size_t chunk_sz = static_cast<size_t>(max_chunk_);
  const size_t num_chunks = (token_ids.size() + chunk_sz - 1) / chunk_sz;

  // 1-stage, single-chunk, or DFlash-enabled prefill: sequential RunChunk path (clean feature injection).
  if (stages_.size() != 2 || num_chunks <= 1 || (dflash_.has_value() && dflash_injection_enabled_)) {
    std::vector<float> last_logits;
    for (size_t off = 0; off < token_ids.size(); off += chunk_sz) {
      const size_t end = std::min(token_ids.size(), off + chunk_sz);
      const std::vector<int32_t> chunk(token_ids.begin() + static_cast<ptrdiff_t>(off),
                                       token_ids.begin() + static_cast<ptrdiff_t>(end));
      last_logits = RunChunk(chunk, end == token_ids.size());
    }
    return last_logits;
  }

  // Overlapped 2-GPU double-buffered pipeline prefill (no DFlash).
  const NemoChonkConfig& cfg = Config();
  const int64_t S = cfg.num_streams;
  const int64_t H = cfg.hidden_size;
  const int64_t V = cfg.vocab_size;
  Stage& st0 = stages_[0];
  Stage& st1 = stages_[1];
  const int64_t base_pos = pos_;

  for (size_t c = 0; c <= num_chunks; ++c) {
    if (c < num_chunks) {
      const int slot = static_cast<int>(c & 1);
      const size_t off = c * chunk_sz;
      const size_t end = std::min(token_ids.size(), off + chunk_sz);
      const int64_t T = static_cast<int64_t>(end - off);
      const size_t xfer_elems = static_cast<size_t>(T * S * H);

      SetDev(st0.device);
      if (c >= 2) {
        R4DX_HIP_CHECK(hipEventSynchronize(st0.xfer_done_ev[slot].ev));
        if (!p2p_enabled_) {
          R4DX_HIP_CHECK(hipEventSynchronize(st1.h2d_done_ev[slot].ev));
        }
      }
      std::memcpy(st0.ids_host[slot].data(), token_ids.data() + off, static_cast<size_t>(T) * sizeof(int32_t));
      R4DX_HIP_CHECK(hipMemcpyAsync(st0.ids_dev[slot].data(), st0.ids_host[slot].data(),
                                    static_cast<size_t>(T) * sizeof(int32_t),
                                    hipMemcpyHostToDevice, st0.stream.get()));
      r4dx_nc_embed_repeat_bf16(st0.container.EmbedTokensDevice().data(), st0.ids_dev[slot].data(),
                                st0.streams_buf[slot].data(), T, S, H, st0.stream.get());
      RunStage(st0, slot, T, base_pos + static_cast<int64_t>(off), /*pos_dev=*/nullptr,
               /*want_logits=*/false, /*all_rows=*/false, /*capture_argmax=*/false);
      if (p2p_enabled_) {
        if (c >= 2) {
          R4DX_HIP_CHECK(hipStreamWaitEvent(st0.stream.get(), st1.h2d_done_ev[slot].ev, 0));
        }
        R4DX_HIP_CHECK(hipMemcpyPeerAsync(st1.streams_buf[slot].data(), st1.device,
                                          st0.streams_buf[slot].data(), st0.device,
                                          xfer_elems * sizeof(uint16_t), st0.stream.get()));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(st0.xfer_host[slot].data(), st0.streams_buf[slot].data(),
                                      xfer_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, st0.stream.get()));
      }
      R4DX_HIP_CHECK(hipEventRecord(st0.xfer_done_ev[slot].ev, st0.stream.get()));
    }

    if (c > 0) {
      const size_t pc = c - 1;
      const int pslot = static_cast<int>(pc & 1);
      const size_t poff = pc * chunk_sz;
      const size_t pend = std::min(token_ids.size(), poff + chunk_sz);
      const int64_t pT = static_cast<int64_t>(pend - poff);
      const size_t pxfer_elems = static_cast<size_t>(pT * S * H);
      const bool is_last = (pc + 1 == num_chunks);

      SetDev(st1.device);
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipStreamWaitEvent(st1.stream.get(), st0.xfer_done_ev[pslot].ev, 0));
      } else {
        R4DX_HIP_CHECK(hipEventSynchronize(st0.xfer_done_ev[pslot].ev));
        R4DX_HIP_CHECK(hipMemcpyAsync(st1.streams_buf[pslot].data(), st0.xfer_host[pslot].data(),
                                      pxfer_elems * sizeof(uint16_t), hipMemcpyHostToDevice, st1.stream.get()));
        R4DX_HIP_CHECK(hipEventRecord(st1.h2d_done_ev[pslot].ev, st1.stream.get()));
      }
      RunStage(st1, pslot, pT, base_pos + static_cast<int64_t>(poff), /*pos_dev=*/nullptr,
               /*want_logits=*/is_last, /*all_rows=*/false, /*capture_argmax=*/false);
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipEventRecord(st1.h2d_done_ev[pslot].ev, st1.stream.get()));
      }
    }
  }

  pos_ += total_T;
  SetDev(st1.device);
  std::vector<float> out(static_cast<size_t>(V));
  R4DX_HIP_CHECK(hipMemcpyAsync(out.data(), st1.logits_f32.data(),
                                static_cast<size_t>(V) * sizeof(float), hipMemcpyDeviceToHost, st1.stream.get()));
  st1.stream.Synchronize();
  return out;
}

std::vector<float> NemoChonkModel::DecodeStep(int32_t token_id) {
  return RunChunk({token_id}, true);
}

int32_t NemoChonkModel::DecodeStepGreedy(int32_t token_id) {
  if (pos_ + 1 > max_ctx_) {
    throw std::runtime_error("NemoChonkModel: context limit exceeded");
  }
  const NemoChonkConfig& cfg = Config();
  const int64_t S = cfg.num_streams;
  const int64_t H = cfg.hidden_size;
  const bool feed_dflash = dflash_.has_value() && dflash_injection_enabled_;
  const bool use_graph = NcDecodeGraphEnabled() && !feed_dflash;
  const int32_t cur_pos = static_cast<int32_t>(pos_);

  for (size_t si = 0; si < stages_.size(); ++si) {
    Stage& st = stages_[si];
    const bool is_last = (si + 1 == stages_.size());
    SetDev(st.device);

    if (si == 0) {
      *st.ids_host[0].data() = token_id;
      R4DX_HIP_CHECK(hipMemcpyAsync(st.ids_dev[0].data(), st.ids_host[0].data(), sizeof(int32_t),
                                    hipMemcpyHostToDevice, st.stream.get()));
    } else {
      Stage& prev = stages_[si - 1];
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipStreamWaitEvent(st.stream.get(), prev.xfer_done_ev[0].ev, 0));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(st.streams_buf[0].data(), prev.xfer_host[0].data(),
                                      static_cast<size_t>(S * H) * sizeof(uint16_t),
                                      hipMemcpyHostToDevice, st.stream.get()));
        if (feed_dflash && !prev.dflash_taps.empty()) {
          R4DX_HIP_CHECK(hipMemcpyAsync(st.feat_dev.data(), prev.feat_host.data(),
                                        static_cast<size_t>(dflash_n_taps_ * H) * sizeof(uint16_t),
                                        hipMemcpyHostToDevice, st.stream.get()));
        }
      }
    }

    const bool is_sparse = (pos_ >= cfg.indexer_top_k);
    GraphExec& gslot = is_sparse ? st.decode_graph_sparse : st.decode_graph_dense;
    bool& gfailed = is_sparse ? st.decode_graph_sparse_failed : st.decode_graph_dense_failed;

    if (use_graph && !gfailed) {
      *st.pos_host.data() = cur_pos;
      R4DX_HIP_CHECK(hipMemcpyAsync(st.pos_dev.data(), st.pos_host.data(), sizeof(int32_t),
                                    hipMemcpyHostToDevice, st.stream.get()));
      auto record_stage = [&]() {
        if (si == 0) {
          r4dx_nc_embed_repeat_bf16(st.container.EmbedTokensDevice().data(), st.ids_dev[0].data(),
                                    st.streams_buf[0].data(), 1, S, H, st.stream.get());
        }
        RunStage(st, /*slot=*/0, 1, /*start_pos=*/0, st.pos_dev.data(),
                 /*want_logits=*/is_last, /*all_rows=*/false, /*capture_argmax=*/is_last,
                 /*allow_aux=*/false, /*record_gdp_hist=*/false, /*force_indexer=*/is_sparse);
      };

      if (gslot.exec != nullptr) {
        R4DX_HIP_CHECK(hipGraphLaunch(gslot.exec, st.stream.get()));
      } else {
        hipGraphExec_t exec = nullptr;
        if (CaptureDecodeGraph(st.stream.get(), &exec, record_stage)) {
          gslot.exec = exec;
          R4DX_HIP_CHECK(hipGraphLaunch(gslot.exec, st.stream.get()));
        } else {
          gfailed = true;
          std::fprintf(stderr, "nemochonk: HIP graph capture failed on stage %zu (dev %d, sparse=%d); falling back to eager\n",
                       si, st.device, is_sparse ? 1 : 0);
          static_cast<void>(hipGetLastError());
          record_stage();
        }
      }
    } else {
      if (si == 0) {
        r4dx_nc_embed_repeat_bf16(st.container.EmbedTokensDevice().data(), st.ids_dev[0].data(),
                                  st.streams_buf[0].data(), 1, S, H, st.stream.get());
      }
      RunStage(st, /*slot=*/0, 1, /*start_pos=*/pos_, /*pos_dev=*/nullptr,
               /*want_logits=*/is_last, /*all_rows=*/false, /*capture_argmax=*/is_last,
               /*allow_aux=*/true);
    }

    if (!is_last) {
      if (p2p_enabled_) {
        Stage& next = stages_[si + 1];
        R4DX_HIP_CHECK(hipMemcpyPeerAsync(next.streams_buf[0].data(), next.device,
                                          st.streams_buf[0].data(), st.device,
                                          static_cast<size_t>(S * H) * sizeof(uint16_t), st.stream.get()));
        if (feed_dflash && !st.dflash_taps.empty()) {
          R4DX_HIP_CHECK(hipMemcpyPeerAsync(next.feat_dev.data(), next.device,
                                            st.feat_dev.data(), st.device,
                                            static_cast<size_t>(dflash_n_taps_ * H) * sizeof(uint16_t), st.stream.get()));
        }
        R4DX_HIP_CHECK(hipEventRecord(st.xfer_done_ev[0].ev, st.stream.get()));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(st.xfer_host[0].data(), st.streams_buf[0].data(),
                                      static_cast<size_t>(S * H) * sizeof(uint16_t),
                                      hipMemcpyDeviceToHost, st.stream.get()));
        if (feed_dflash && !st.dflash_taps.empty()) {
          R4DX_HIP_CHECK(hipMemcpyAsync(st.feat_host.data(), st.feat_dev.data(),
                                        static_cast<size_t>(dflash_n_taps_ * H) * sizeof(uint16_t),
                                        hipMemcpyDeviceToHost, st.stream.get()));
        }
        st.stream.Synchronize();
      }
    }
  }
  if (feed_dflash) {
    InjectDflashRows(1, pos_);
  }
  pos_ += 1;

  Stage& last = stages_.back();
  SetDev(last.device);
  R4DX_HIP_CHECK(hipMemcpyAsync(last.argmax_host.data(), last.argmax_dev.data(), sizeof(int32_t),
                                hipMemcpyDeviceToHost, last.stream.get()));
  last.stream.Synchronize();
  return *last.argmax_host.data();
}

int32_t NemoChonkModel::DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) {
  const std::vector<float> logits = DecodeStep(token_id);
  return kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()), params, rng);
}

std::vector<int32_t> NemoChonkModel::VerifyWindow(const std::vector<int32_t>& candidates,
                                                  const std::vector<int32_t>* tree_parent,
                                                  const std::vector<uint32_t>* tree_mask) {
  const int64_t W = static_cast<int64_t>(candidates.size());
  if (W < 1 || W > kMaxVerifyWindow) {
    throw std::invalid_argument("NemoChonkModel::VerifyWindow: candidates size must be in [1, 16]");
  }
  if (pos_ + W > max_ctx_) {
    throw std::runtime_error("NemoChonkModel::VerifyWindow: context limit exceeded");
  }
  const NemoChonkConfig& cfg = Config();
  const int64_t S = cfg.num_streams;
  const int64_t H = cfg.hidden_size;
  const int64_t V = cfg.vocab_size;
  const bool is_tree = (tree_parent != nullptr && tree_mask != nullptr);

  for (size_t si = 0; si < stages_.size(); ++si) {
    Stage& st = stages_[si];
    SetDev(st.device);
    if (is_tree) {
      R4DX_HIP_CHECK(hipMemcpyAsync(st.tree_parent_dev.data(), tree_parent->data(),
                                    static_cast<size_t>(W) * sizeof(int32_t),
                                    hipMemcpyHostToDevice, st.stream.get()));
      R4DX_HIP_CHECK(hipMemcpyAsync(st.tree_mask_dev.data(), tree_mask->data(),
                                    static_cast<size_t>(W) * sizeof(uint32_t),
                                    hipMemcpyHostToDevice, st.stream.get()));
    }
    if (si == 0) {
      std::memcpy(st.ids_host[0].data(), candidates.data(), static_cast<size_t>(W) * sizeof(int32_t));
      R4DX_HIP_CHECK(hipMemcpyAsync(st.ids_dev[0].data(), st.ids_host[0].data(),
                                    static_cast<size_t>(W) * sizeof(int32_t),
                                    hipMemcpyHostToDevice, st.stream.get()));
      r4dx_nc_embed_repeat_bf16(st.container.EmbedTokensDevice().data(), st.ids_dev[0].data(),
                                st.streams_buf[0].data(), W, S, H, st.stream.get());
    } else {
      Stage& prev = stages_[si - 1];
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipStreamWaitEvent(st.stream.get(), prev.xfer_done_ev[0].ev, 0));
      } else {
        const size_t xfer_elems = static_cast<size_t>(W * S * H);
        R4DX_HIP_CHECK(hipMemcpyAsync(st.streams_buf[0].data(), prev.xfer_host[0].data(),
                                      xfer_elems * sizeof(uint16_t), hipMemcpyHostToDevice, st.stream.get()));
        if (!prev.dflash_taps.empty()) {
          const size_t feat_elems = static_cast<size_t>(W * dflash_n_taps_ * H);
          R4DX_HIP_CHECK(hipMemcpyAsync(st.feat_dev.data(), prev.feat_host.data(),
                                        feat_elems * sizeof(uint16_t), hipMemcpyHostToDevice, st.stream.get()));
        }
      }
    }
    const bool is_last = (si + 1 == stages_.size());
    RunStage(st, /*slot=*/0, W, pos_, /*pos_dev=*/nullptr,
             /*want_logits=*/is_last, /*all_rows=*/true, /*capture_argmax=*/false,
             /*allow_aux=*/true, /*record_gdp_hist=*/true, /*force_indexer=*/false,
             is_tree ? st.tree_parent_dev.data() : nullptr,
             is_tree ? st.tree_mask_dev.data() : nullptr);
    if (!is_last) {
      const size_t xfer_elems = static_cast<size_t>(W * S * H);
      if (p2p_enabled_) {
        Stage& next = stages_[si + 1];
        R4DX_HIP_CHECK(hipMemcpyPeerAsync(next.streams_buf[0].data(), next.device,
                                          st.streams_buf[0].data(), st.device,
                                          xfer_elems * sizeof(uint16_t), st.stream.get()));
        if (!st.dflash_taps.empty()) {
          const size_t feat_elems = static_cast<size_t>(W * dflash_n_taps_ * H);
          R4DX_HIP_CHECK(hipMemcpyPeerAsync(next.feat_dev.data(), next.device,
                                            st.feat_dev.data(), st.device,
                                            feat_elems * sizeof(uint16_t), st.stream.get()));
        }
        R4DX_HIP_CHECK(hipEventRecord(st.xfer_done_ev[0].ev, st.stream.get()));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(st.xfer_host[0].data(), st.streams_buf[0].data(),
                                      xfer_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, st.stream.get()));
        if (!st.dflash_taps.empty()) {
          const size_t feat_elems = static_cast<size_t>(W * dflash_n_taps_ * H);
          R4DX_HIP_CHECK(hipMemcpyAsync(st.feat_host.data(), st.feat_dev.data(),
                                        feat_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, st.stream.get()));
        }
        st.stream.Synchronize();
      }
    }
  }

  Stage& last = stages_.back();
  SetDev(last.device);
  for (int64_t r = 0; r < W; ++r) {
    r4dx_argmax_bf16(reinterpret_cast<int64_t>(last.logits_bf16.data() + r * V),
                     reinterpret_cast<int64_t>(last.verify_argmax_dev.data() + r), V,
                     reinterpret_cast<int64_t>(last.stream.get()));
  }
  R4DX_HIP_CHECK(hipMemcpyAsync(last.verify_argmax_host.data(), last.verify_argmax_dev.data(),
                                static_cast<size_t>(W) * sizeof(int32_t),
                                hipMemcpyDeviceToHost, last.stream.get()));
  last.stream.Synchronize();

  verified_rows_ = W;
  return std::vector<int32_t>(last.verify_argmax_host.data(), last.verify_argmax_host.data() + W);
}

void NemoChonkModel::CommitVerifiedWindow(int64_t committed) {
  if (committed < 1 || committed > verified_rows_) {
    throw std::invalid_argument("NemoChonkModel::CommitVerifiedWindow: invalid committed count");
  }
  if (committed < verified_rows_) {
    for (auto& st : stages_) {
      SetDev(st.device);
      for (auto& ls : st.states) {
        if (!ls.is_recr) continue;
        const size_t conv_n = ls.conv_state.size();
        const size_t ssm_n = ls.ssm_state.size();
        R4DX_HIP_CHECK(hipMemcpyAsync(ls.conv_state.data(),
                                      ls.conv_hist.data() + static_cast<size_t>(committed - 1) * conv_n,
                                      conv_n * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
        R4DX_HIP_CHECK(hipMemcpyAsync(ls.ssm_state.data(),
                                      ls.ssm_hist.data() + static_cast<size_t>(committed - 1) * ssm_n,
                                      ssm_n * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
      }
      st.stream.Synchronize();
    }
  }
  pos_ += committed;
  verified_rows_ = 0;
}

void NemoChonkModel::CommitVerifiedTree(const std::vector<int32_t>& path) {
  const int64_t committed = static_cast<int64_t>(path.size());
  if (committed < 1 || committed > verified_rows_) {
    throw std::invalid_argument("NemoChonkModel::CommitVerifiedTree: invalid path size");
  }
  const int32_t last_node = path.back();
  const NemoChonkConfig& cfg = Config();
  const int64_t hd = cfg.head_dim;
  const int64_t idim = cfg.indexer_head_dim;

  for (auto& st : stages_) {
    SetDev(st.device);
    for (auto& ls : st.states) {
      if (ls.is_recr) {
        const size_t conv_n = ls.conv_state.size();
        const size_t ssm_n = ls.ssm_state.size();
        R4DX_HIP_CHECK(hipMemcpyAsync(ls.conv_state.data(),
                                      ls.conv_hist.data() + static_cast<size_t>(last_node) * conv_n,
                                      conv_n * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
        R4DX_HIP_CHECK(hipMemcpyAsync(ls.ssm_state.data(),
                                      ls.ssm_hist.data() + static_cast<size_t>(last_node) * ssm_n,
                                      ssm_n * sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
      } else {
        for (int64_t step = 0; step < committed; ++step) {
          const int32_t src_node = path[static_cast<size_t>(step)];
          if (src_node == step) continue;
          const int64_t src_pos = pos_ + src_node;
          const int64_t dst_pos = pos_ + step;
          R4DX_HIP_CHECK(hipMemcpyAsync(ls.k_cache.data() + dst_pos * hd, ls.k_cache.data() + src_pos * hd,
                                        static_cast<size_t>(hd), hipMemcpyDeviceToDevice, st.stream.get()));
          R4DX_HIP_CHECK(hipMemcpyAsync(ls.v_cache.data() + dst_pos * hd, ls.v_cache.data() + src_pos * hd,
                                        static_cast<size_t>(hd), hipMemcpyDeviceToDevice, st.stream.get()));
          R4DX_HIP_CHECK(hipMemcpyAsync(ls.k_scale.data() + dst_pos, ls.k_scale.data() + src_pos,
                                        sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
          R4DX_HIP_CHECK(hipMemcpyAsync(ls.v_scale.data() + dst_pos, ls.v_scale.data() + src_pos,
                                        sizeof(float), hipMemcpyDeviceToDevice, st.stream.get()));
          R4DX_HIP_CHECK(hipMemcpyAsync(ls.idx_k_cache.data() + dst_pos * idim,
                                        ls.idx_k_cache.data() + src_pos * idim,
                                        static_cast<size_t>(idim) * sizeof(uint16_t),
                                        hipMemcpyDeviceToDevice, st.stream.get()));
        }
      }
    }
    st.stream.Synchronize();
  }
  pos_ += committed;
  verified_rows_ = 0;
}

std::vector<int32_t> NemoChonkModel::DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                            int64_t* walk_len_out) {
  if (!dflash_.has_value()) {
    throw std::runtime_error("NemoChonkModel::DecodeStepDflashGreedy: no drafter loaded");
  }
  if (k < 0 || k > dflash_draft_k_) {
    throw std::runtime_error("NemoChonkModel::DecodeStepDflashGreedy: k out of range");
  }
  if (!dflash_injection_enabled_) {
    throw std::runtime_error("NemoChonkModel::DecodeStepDflashGreedy: drafter injection is disabled");
  }
  if (dflash_->InjectedCount() != pos_) {
    throw std::runtime_error("NemoChonkModel::DecodeStepDflashGreedy: drafter frontier (" +
                             std::to_string(dflash_->InjectedCount()) + ") != pos (" + std::to_string(pos_) + ")");
  }
  if (pos_ + 1 > max_ctx_) {
    throw std::runtime_error("NemoChonkModel::DecodeStepDflashGreedy: context limit exceeded");
  }
  k = std::min<int64_t>(k, max_ctx_ - pos_ - 1);

  const NemoChonkConfig& cfg = Config();
  const int64_t H = cfg.hidden_size;
  const int64_t V = cfg.vocab_size;
  Stage& first = stages_.front();
  Stage& last = stages_.back();

  DflashEmbeddingProvider embed;
  if (stages_.size() == 1) {
    embed = MakeEmbeddingProviderFromTable(first.container.EmbedTokensDevice().data(), H, V, 1.0f);
  } else {
    embed = [this, &first, &last, H, V](core::Stream& stream, const int32_t* ids_host, const int32_t*,
                                        int64_t n, uint16_t* out_dev) {
      SetDev(first.device);
      std::memcpy(first.ids_host[0].data(), ids_host, static_cast<size_t>(n) * sizeof(int32_t));
      R4DX_HIP_CHECK(hipMemcpyAsync(first.ids_dev[0].data(), first.ids_host[0].data(),
                                    static_cast<size_t>(n) * sizeof(int32_t),
                                    hipMemcpyHostToDevice, first.stream.get()));
      r4dx_embedding_gather_bf16(reinterpret_cast<int64_t>(first.container.EmbedTokensDevice().data()),
                                 reinterpret_cast<int64_t>(first.ids_dev[0].data()),
                                 reinterpret_cast<int64_t>(first.dflash_embed_dev.data()),
                                 n, H, V, reinterpret_cast<int64_t>(first.stream.get()));
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipMemcpyPeerAsync(out_dev, last.device,
                                          first.dflash_embed_dev.data(), first.device,
                                          static_cast<size_t>(n * H) * sizeof(uint16_t),
                                          first.stream.get()));
        R4DX_HIP_CHECK(hipEventRecord(first.xfer_done_ev[0].ev, first.stream.get()));
        SetDev(last.device);
        R4DX_HIP_CHECK(hipStreamWaitEvent(stream.get(), first.xfer_done_ev[0].ev, 0));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(first.dflash_embed_host.data(), first.dflash_embed_dev.data(),
                                      static_cast<size_t>(n * H) * sizeof(uint16_t),
                                      hipMemcpyDeviceToHost, first.stream.get()));
        first.stream.Synchronize();
        SetDev(last.device);
        R4DX_HIP_CHECK(hipMemcpyAsync(out_dev, first.dflash_embed_host.data(),
                                      static_cast<size_t>(n * H) * sizeof(uint16_t),
                                      hipMemcpyHostToDevice, stream.get()));
      }
    };
  }
  const DflashLmHeadProvider lm_head = MakeLmHeadProviderFromLinear(&last.container.LmHead());

  const bool use_tree = NcDflashTreeEnabled() && (pos_ + kMaxVerifyWindow <= cfg.indexer_top_k) && k > 0;
  SetDev(last.device);
  if (use_tree) {
    DflashTreeResult tree;
    const DflashDraftResult draft = dflash_->DraftRound(last.stream, last.arena, token_id, k, p_min, n_min,
                                                        embed, lm_head, nullptr, nullptr,
                                                        &tree, NcDflashTreeMaxNodes());
    last.arena.Reset();
    if (walk_len_out != nullptr) *walk_len_out = draft.walk_len;
    const std::vector<int32_t> argmax = VerifyWindow(tree.tokens, &tree.parent, &tree.mask);

    std::vector<int32_t> path{0};
    std::vector<int32_t> result{argmax[0]};
    int32_t cur = 0;
    const int64_t N = static_cast<int64_t>(tree.tokens.size());
    while (true) {
      const int32_t want = argmax[static_cast<size_t>(cur)];
      int32_t next_node = -1;
      for (int64_t c = cur + 1; c < N; ++c) {
        if (tree.parent[static_cast<size_t>(c)] == cur && tree.tokens[static_cast<size_t>(c)] == want) {
          next_node = static_cast<int32_t>(c);
          break;
        }
      }
      if (next_node < 0) break;
      path.push_back(next_node);
      result.push_back(argmax[static_cast<size_t>(next_node)]);
      cur = next_node;
    }

    const int64_t committed = static_cast<int64_t>(path.size());
    const int64_t feat_cols = dflash_n_taps_ * H;
    SetDev(last.device);
    for (int64_t step = 0; step < committed; ++step) {
      R4DX_HIP_CHECK(hipMemcpyAsync(last.tree_feat_compact.data() + step * feat_cols,
                                    last.feat_dev.data() + static_cast<int64_t>(path[static_cast<size_t>(step)]) * feat_cols,
                                    static_cast<size_t>(feat_cols) * sizeof(uint16_t),
                                    hipMemcpyDeviceToDevice, last.stream.get()));
    }
    InjectDflashRows(committed, dflash_->InjectedCount(), last.tree_feat_compact.data());
    CommitVerifiedTree(path);
    return result;
  }

  const DflashDraftResult draft = dflash_->DraftRound(last.stream, last.arena, token_id, k, p_min, n_min,
                                                      embed, lm_head);
  last.arena.Reset();
  if (walk_len_out != nullptr) *walk_len_out = draft.walk_len;

  std::vector<int32_t> cands;
  cands.reserve(draft.tokens.size() + 1);
  cands.push_back(token_id);
  cands.insert(cands.end(), draft.tokens.begin(), draft.tokens.end());
  const std::vector<int32_t> argmax = VerifyWindow(cands);

  int64_t accepted = 0;
  while (accepted < static_cast<int64_t>(draft.tokens.size()) &&
         argmax[static_cast<size_t>(accepted)] == draft.tokens[static_cast<size_t>(accepted)]) {
    ++accepted;
  }
  const int64_t committed = accepted + 1;
  std::vector<int32_t> result(argmax.begin(), argmax.begin() + committed);

  InjectDflashRows(committed, dflash_->InjectedCount());
  CommitVerifiedWindow(committed);
  return result;
}

std::vector<int32_t> NemoChonkModel::DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                             const kernels::SampleParams& params, std::mt19937_64& rng,
                                                             int64_t* walk_len_out) {
  if (params.temperature > 0.0f) {
    if (walk_len_out != nullptr) *walk_len_out = 0;
    return {DecodeStepSampled(token_id, params, rng)};
  }
  return DecodeStepDflashGreedy(token_id, k, p_min, n_min, walk_len_out);
}

std::vector<std::vector<float>> NemoChonkModel::ForwardAllLogits(const std::vector<int32_t>& token_ids) {
  const int64_t T = static_cast<int64_t>(token_ids.size());
  if (T <= 0) return {};
  if (T > max_chunk_) {
    throw std::runtime_error("NemoChonkModel::ForwardAllLogits: T exceeds max_chunk");
  }
  const NemoChonkConfig& cfg = Config();
  const int64_t S = cfg.num_streams;
  const int64_t H = cfg.hidden_size;
  const int64_t V = cfg.vocab_size;

  for (size_t si = 0; si < stages_.size(); ++si) {
    Stage& st = stages_[si];
    SetDev(st.device);
    if (si == 0) {
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipEventSynchronize(st.h2d_done_ev[0].ev));
      }
      std::memcpy(st.ids_host[0].data(), token_ids.data(), static_cast<size_t>(T) * sizeof(int32_t));
      R4DX_HIP_CHECK(hipMemcpyAsync(st.ids_dev[0].data(), st.ids_host[0].data(),
                                    static_cast<size_t>(T) * sizeof(int32_t),
                                    hipMemcpyHostToDevice, st.stream.get()));
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipEventRecord(st.h2d_done_ev[0].ev, st.stream.get()));
      }
      r4dx_nc_embed_repeat_bf16(st.container.EmbedTokensDevice().data(), st.ids_dev[0].data(),
                                st.streams_buf[0].data(), T, S, H, st.stream.get());
    } else {
      Stage& prev = stages_[si - 1];
      if (p2p_enabled_) {
        R4DX_HIP_CHECK(hipStreamWaitEvent(st.stream.get(), prev.xfer_done_ev[0].ev, 0));
      } else {
        const size_t xfer_elems = static_cast<size_t>(T * S * H);
        R4DX_HIP_CHECK(hipMemcpyAsync(st.streams_buf[0].data(), prev.xfer_host[0].data(),
                                      xfer_elems * sizeof(uint16_t), hipMemcpyHostToDevice, st.stream.get()));
      }
    }
    const bool is_last = (si + 1 == stages_.size());
    RunStage(st, /*slot=*/0, T, pos_, /*pos_dev=*/nullptr, is_last,
             /*all_rows=*/true, /*capture_argmax=*/false);
    if (!is_last) {
      const size_t xfer_elems = static_cast<size_t>(T * S * H);
      if (p2p_enabled_) {
        Stage& next = stages_[si + 1];
        R4DX_HIP_CHECK(hipMemcpyPeerAsync(next.streams_buf[0].data(), next.device,
                                          st.streams_buf[0].data(), st.device,
                                          xfer_elems * sizeof(uint16_t), st.stream.get()));
        R4DX_HIP_CHECK(hipEventRecord(st.xfer_done_ev[0].ev, st.stream.get()));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(st.xfer_host[0].data(), st.streams_buf[0].data(),
                                      xfer_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, st.stream.get()));
        st.stream.Synchronize();
      }
    }
  }
  pos_ += T;

  Stage& last = stages_.back();
  SetDev(last.device);
  std::vector<float> flat(static_cast<size_t>(T * V));
  R4DX_HIP_CHECK(hipMemcpyAsync(flat.data(), last.logits_f32.data(),
                                flat.size() * sizeof(float), hipMemcpyDeviceToHost, last.stream.get()));
  last.stream.Synchronize();

  std::vector<std::vector<float>> rows(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(V)));
  for (int64_t t = 0; t < T; ++t) {
    std::memcpy(rows[static_cast<size_t>(t)].data(), flat.data() + t * V, static_cast<size_t>(V) * sizeof(float));
  }
  return rows;
}

}  // namespace r4dx::model
