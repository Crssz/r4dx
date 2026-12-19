#include "qwen4moe_model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "async_uploader.h"
#include "container_load_util.h"
#include "position_ids.h"  // src/vision: BuildMropePositionIds
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/kernels.h"
#include "r4dx/kernels/summary_sampler.hpp"
#include "r4dx/model/qwen4moe/hc_kernels.h"

namespace r4dx::model {

namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

[[noreturn]] void Fail(const std::string& msg) { throw std::runtime_error("Qwen4MoeModel: " + msg); }

// Model::SummaryInvTemperature's rule (model.cpp): the device summary's measured tolerance band stops at ~0.01.
constexpr float kMinSummaryTemperature = 0.01f;
float SummaryInvTemperature(const kernels::SampleParams& params) {
  if (!(params.temperature > 0.0f)) return 0.0f;
  if (params.temperature < kMinSummaryTemperature) return 0.0f;
  const float inv = 1.0f / params.temperature;
  if (!(inv > 0.0f) || !(inv < std::numeric_limits<float>::infinity())) return 0.0f;
  return inv;
}

// R4DX_Q4_LOOKUP_MAX=N (0 = off): DFlash rounds also look the context up for the latest earlier occurrence of its last
// tokens and may verify up to N copied tokens (prompt-lookup speculation). Lossless: verify decides as for any draft.
int LookupMax() {
  static const int v = [] {
    const char* e = std::getenv("R4DX_Q4_LOOKUP_MAX");
    return e != nullptr ? std::max(0, std::min(32, std::atoi(e))) : 0;
  }();
  return v;
}
// R4DX_Q4_LOOKUP_TRUST=n (default 8): a suffix match of >= n tokens replaces the DFlash drafts even where they disagree.
int LookupTrust() {
  static const int v = [] {
    const char* e = std::getenv("R4DX_Q4_LOOKUP_TRUST");
    return e != nullptr ? std::atoi(e) : 8;
  }();
  return v;
}

// The continuation of the latest earlier occurrence of the longest suffix (8 down to 3 tokens) of seq, up to max_n
// tokens; *match = the suffix length (0 = none).
std::vector<int32_t> LookupContinuation(const std::vector<int32_t>& seq, int max_n, int* match) {
  *match = 0;
  const int64_t S = static_cast<int64_t>(seq.size());
  for (int n = 8; n >= 3; --n) {
    if (S < n + 1) continue;
    const int32_t* suf = seq.data() + S - n;
    for (int64_t j = S - n - 1; j >= 0; --j) {  // occurrence seq[j, j + n) ending before the suffix itself
      if (seq[static_cast<size_t>(j)] != suf[0]) continue;
      if (!std::equal(suf, suf + n, seq.data() + j)) continue;
      const int64_t c0 = j + n, c1 = std::min<int64_t>(S, c0 + max_n);
      if (c1 <= c0) continue;
      *match = n;
      return std::vector<int32_t>(seq.begin() + c0, seq.begin() + c1);
    }
  }
  return {};
}

std::string HexLower(const std::array<uint8_t, 32>& d) {
  static const char* kHex = "0123456789abcdef";
  std::string s;
  for (uint8_t b : d) {
    s.push_back(kHex[b >> 4]);
    s.push_back(kHex[b & 15]);
  }
  return s;
}

std::string Lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// "a,b" -> {a, b}
std::vector<int> ParseDevices(const std::string& s, const char* what) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t used = 0;
    int v = -1;
    try {
      v = std::stoi(tok, &used);
    } catch (const std::exception&) {
      used = 0;
    }
    if (used == 0 || used != tok.size() || v < 0) {
      throw std::invalid_argument(std::string(what) + "='" + s + "': '" + tok + "' is not a device ordinal");
    }
    out.push_back(v);
  }
  if (out.size() != 2) {
    throw std::invalid_argument(std::string(what) + "='" + s + "': want two device ordinals \"a,b\" (stage 0, stage 1)");
  }
  return out;
}

Qwen4MoeHcRefs HcRefs(const qwen4moe::HcWeights& w) {
  Qwen4MoeHcRefs r;
  r.norm = w.norm.data();
  r.down = w.down.data();
  r.up = w.up.data();
  r.inject = w.inject.empty() ? nullptr : w.inject.data();
  return r;
}

// The borrowed pointers of one resident layer (the container outlives the stage that uses them).
Qwen4MoeLayerRefs LayerRefsFromWeights(const qwen4moe::LayerWeights& lw, int64_t i) {
  Qwen4MoeLayerRefs r;
  r.index = i;
  r.qsa = lw.qsa;
  r.hc_attn = HcRefs(lw.hc_attn);
  r.hc_mlp = HcRefs(lw.hc_mlp);
  if (!lw.qsa) {
    if (!lw.gdn) Fail("layer " + std::to_string(i) + " has no GDN weights");
    const qwen4moe::GdnWeights& g = *lw.gdn;
    r.gdn.in_proj_qkv = &g.in_proj_qkv;
    r.gdn.in_proj_z = &g.in_proj_z;
    r.gdn.in_proj_a = g.in_proj_a.data();
    r.gdn.in_proj_b = g.in_proj_b.data();
    r.gdn.conv1d_weight = g.conv1d_weight.data();
    r.gdn.A_log = g.A_log.data();
    r.gdn.dt_bias = g.dt_bias.data();
    r.gdn.norm_weight = g.norm_weight.data();
    r.gdn.out_proj = &g.out_proj;
  } else {
    if (!lw.attn) Fail("layer " + std::to_string(i) + " has no attention weights");
    const qwen4moe::QsaWeights& a = *lw.attn;
    r.attn.qg = &a.qg;
    r.attn.k = &a.k;
    r.attn.v = &a.v;
    r.attn.o = &a.o;
    r.attn.q_norm = a.q_norm.data();
    r.attn.k_norm = a.k_norm.data();
    r.attn.indexer_qk = a.indexer_qk.data();
    r.attn.indexer_q_norm = a.indexer_q_norm.data();
    r.attn.indexer_k_norm = a.indexer_k_norm.data();
    r.attn.k_descale = a.k_descale.data();
    r.attn.v_descale = a.v_descale.data();
  }
  const qwen4moe::MoeWeights& mw = lw.moe;
  r.moe.router = mw.router.data();
  r.moe.shared_gate_proj = &mw.shared.gate;
  r.moe.shared_up_proj = &mw.shared.up;
  r.moe.shared_down_proj = &mw.shared.down;
  r.moe.shared_gate = mw.shared_gate.data();
  r.moe.expert_gate_up.reserve(mw.experts.size());
  r.moe.expert_down.reserve(mw.experts.size());
  for (const qwen4moe::ExpertLinears& e : mw.experts) {
    r.moe.expert_gate_up.push_back(&e.gate_up);
    r.moe.expert_down.push_back(&e.down);
  }
  using Iqr = qwen4moe::ExpertClassStorage::Iqr;
  if (mw.gate_up_store.iqr != Iqr::kNone || mw.down_store.iqr != Iqr::kNone) {
    const auto& g = mw.gate_up_store;
    const auto& d = mw.down_store;
    if (g.iqr != d.iqr) throw std::runtime_error("qwen4moe: an IQR layer's gate_up and down classes differ in form");
    Qwen4MoeMoeIqrPointers& q = r.moe.iqr_ptrs;
    q.kind = g.iqr == Iqr::kMad ? 1 : 2;
    if (q.kind == 1) {
      q.gate_up_a = g.iqr_codes_ptrs.data(), q.gate_up_b = g.iqr_rs_ptrs.data(), q.gate_up_c = g.iqr_cf_ptrs.data();
      q.down_a = d.iqr_codes_ptrs.data(), q.down_b = d.iqr_rs_ptrs.data(), q.down_c = d.iqr_cf_ptrs.data();
    } else {
      q.gate_up_a = g.iqr_w8_wq_ptrs.data(), q.gate_up_b = g.iqr_w8_ws_ptrs.data();
      q.down_a = d.iqr_w8_wq_ptrs.data(), q.down_b = d.iqr_w8_ws_ptrs.data();
    }
    q.gate_up_bf16 = g.iqr_bf16_ptrs.data();
    q.down_bf16 = d.iqr_bf16_ptrs.data();
    q.gate_up_has_bf16 = g.iqr_n_bf16 > 0;
    q.down_has_bf16 = d.iqr_n_bf16 > 0;
  } else if (mw.gate_up_store.layout == Layout::kTrellis && mw.down_store.layout == Layout::kTrellis) {
    r.moe.trellis_ptrs.gate_up_w = mw.gate_up_store.trellis_w.data();
    r.moe.trellis_ptrs.gate_up_suh = mw.gate_up_store.trellis_suh.data();
    r.moe.trellis_ptrs.gate_up_svh = mw.gate_up_store.trellis_svh.data();
    r.moe.trellis_ptrs.gate_up_bits = mw.gate_up_store.bits;
    r.moe.trellis_ptrs.down_w = mw.down_store.trellis_w.data();
    r.moe.trellis_ptrs.down_suh = mw.down_store.trellis_suh.data();
    r.moe.trellis_ptrs.down_svh = mw.down_store.trellis_svh.data();
    r.moe.trellis_ptrs.down_bits = mw.down_store.bits;
  } else if (mw.gate_up_store.layout == Layout::kW4a4 && mw.down_store.layout == Layout::kW4a4) {
    r.moe.w4a4_ptrs.gate_up_wq = mw.gate_up_store.w4a4_wq.data();
    r.moe.w4a4_ptrs.gate_up_wsz = mw.gate_up_store.w4a4_wsz.data();
    r.moe.w4a4_ptrs.gate_up_svh = mw.gate_up_store.w4a4_svh.data();
    r.moe.w4a4_ptrs.down_wq = mw.down_store.w4a4_wq.data();
    r.moe.w4a4_ptrs.down_wsz = mw.down_store.w4a4_wsz.data();
    r.moe.w4a4_ptrs.down_svh = mw.down_store.w4a4_svh.data();
  } else if (mw.gate_up_store.layout == Layout::kW4a16 && mw.down_store.layout == Layout::kW4a16) {
    r.moe.w4a16_ptrs.gate_up_wq = mw.gate_up_store.wq.data();
    r.moe.w4a16_ptrs.gate_up_wsz = mw.gate_up_store.wsz.data();
    r.moe.w4a16_ptrs.gate_up_group = mw.gate_up_store.w4a16_group;
    r.moe.w4a16_ptrs.down_wq = mw.down_store.wq.data();
    r.moe.w4a16_ptrs.down_wsz = mw.down_store.wsz.data();
    r.moe.w4a16_ptrs.down_group = mw.down_store.w4a16_group;
  } else if (mw.gate_up_store.layout == Layout::kMxfp8 && mw.down_store.layout == Layout::kMxfp8) {
    r.moe.mxfp8_ptrs.gate_up_wq = mw.gate_up_store.mx_wq_ptrs.data();
    r.moe.mxfp8_ptrs.gate_up_ws = mw.gate_up_store.mx_ws_ptrs.data();
    r.moe.mxfp8_ptrs.down_wq = mw.down_store.mx_wq_ptrs.data();
    r.moe.mxfp8_ptrs.down_ws = mw.down_store.mx_ws_ptrs.data();
  } else if (mw.gate_up_store.layout == Layout::kW8a16 && mw.down_store.layout == Layout::kW8a16) {
    r.moe.w8a16_ptrs.gate_up_wq = mw.gate_up_store.w8_wq_ptrs.data();
    r.moe.w8a16_ptrs.gate_up_ws = mw.gate_up_store.w8_ws_ptrs.data();
    r.moe.w8a16_ptrs.gate_up_group = mw.gate_up_store.w8a16_group;
    r.moe.w8a16_ptrs.down_wq = mw.down_store.w8_wq_ptrs.data();
    r.moe.w8a16_ptrs.down_ws = mw.down_store.w8_ws_ptrs.data();
    r.moe.w8a16_ptrs.down_group = mw.down_store.w8a16_group;
  }
  if (lw.ple) {
    const qwen4moe::PleWeights& p = *lw.ple;
    Qwen4MoePleRefs pr;
    pr.key_proj = p.key_proj.data();
    pr.value_proj = p.value_proj.data();
    pr.norm_key = p.norm_key.data();
    pr.norm_query = p.norm_query.data();
    pr.norm_conv = p.norm_conv.data();
    pr.conv1d = p.conv1d.data();
    r.ple = pr;
  }
  return r;
}

Qwen4MoeLayerRefs LayerRefs(const Qwen4MoeContainer& c, int64_t i) {
  return LayerRefsFromWeights(c.Layer(i), i);
}

Qwen4MoeMtpRefs MtpRefs(const Qwen4MoeContainer& c) {
  const qwen4moe::MtpWeights& mw = c.Mtp();
  Qwen4MoeMtpRefs r;
  r.pre_fc_norm_embedding = mw.pre_fc_norm_embedding.data();
  r.pre_fc_norm_hidden = mw.pre_fc_norm_hidden.data();
  r.fc_embedding = mw.fc_embedding.data();
  r.fc_hidden = mw.fc_hidden.data();
  r.layer = LayerRefsFromWeights(mw.layer, -1);
  r.hc_final = HcRefs(mw.hc_final);
  return r;
}

}  // namespace

// ---- load -----------------------------------------------------------------------------------------------------------

std::unique_ptr<Qwen4MoeModel> Qwen4MoeModel::Load(const Qwen4MoeModelOptions& options) {
  const bool load_prof = LoadProfileEnabled();
  const auto t_load0 = Clock::now();
  std::unique_ptr<Qwen4MoeModel> mp(new Qwen4MoeModel());
  Qwen4MoeModel& m = *mp;
  m.opt_ = options;
  m.prompt_checkpoint_ = options.prompt_checkpoint;

  const auto t_insp0 = Clock::now();
  const Qwen4MoeContainerInfo info = options.pre_inspected != nullptr
                                         ? *options.pre_inspected
                                         : Qwen4MoeContainer::Inspect(options.container_path, options.layout,
                                                                      options.lm_head_layout);
  const double inspect_ms = MsSince(t_insp0);
  if (options.mtp_draft_k < 0 || options.spec_window < 1) {
    throw std::invalid_argument("Qwen4MoeModel::Load: mtp_draft_k >= 0 and spec_window >= 1 required");
  }
  if (options.mtp_draft_k > 0 && !info.has_mtp) {
    throw std::runtime_error("Qwen4MoeModel::Load: --mtp " + std::to_string(options.mtp_draft_k) +
                             " requested, but container has no mtp.* weights (convert with --mtp on)");
  }
  int64_t eff_spec = std::max<int64_t>(options.spec_window, options.mtp_draft_k > 0 ? options.mtp_draft_k + 1 : 1);
  // ---- the DFlash2 drafter's contract with this container -----------------------------------------------------------
  std::optional<Dflash2Config> dc;
  std::vector<int64_t> taps;  // global layer indices (layer INPUTS) the drafter reads
  Qwen4MoeTapMode tap_mode = Qwen4MoeTapMode::kAttn;
  if (!options.dflash_container.empty()) {
    if (options.dflash_draft_k < 1) {
      throw std::invalid_argument("Qwen4MoeModel::Load: dflash_container is set but dflash_draft_k < 1");
    }
    if (options.mtp_draft_k > 0) {
      throw std::invalid_argument("Qwen4MoeModel::Load: --dflash and --mtp are exclusive");
    }
    const DflashDraftWeights peek = DflashDraftWeights::Open(options.dflash_container);  // CPU: metadata + directory only
    dc = peek.Config();
    if (dc->layout.empty()) Fail("the dflash container has no layout in its __metadata__.dflash2 block");
    if (dc->hidden_size != info.config.hidden_size) {
      Fail("the dflash container's hidden_size " + std::to_string(dc->hidden_size) + " != the target's " +
           std::to_string(info.config.hidden_size));
    }
    if (dc->vocab_size != info.config.vocab_size) {
      Fail("the dflash container's vocab_size " + std::to_string(dc->vocab_size) + " != the target's " +
           std::to_string(info.config.vocab_size) + " (it shares the target's embedding and lm_head)");
    }
    if (options.dflash_draft_k > dc->block_size - 1) {
      throw std::invalid_argument("Qwen4MoeModel::Load: dflash_draft_k " + std::to_string(options.dflash_draft_k) +
                                  " exceeds the drafter's block_size - 1 = " + std::to_string(dc->block_size - 1));
    }
    taps = options.dflash_target_layers.empty() ? dc->target_layers : options.dflash_target_layers;
    if (taps.size() != dc->target_layers.size()) Fail("dflash_target_layers must name as many layers as the drafter reads");
    for (int64_t l : taps) {
      if (l < 0 || l >= info.layers_present) {
        Fail("the dflash drafter reads the input of target layer " + std::to_string(l) + ", but this container has layers [0, " +
             std::to_string(info.layers_present) + ")");
      }
    }
    eff_spec = std::max<int64_t>(eff_spec, options.dflash_draft_k + 1);
    if (LookupMax() > 0) eff_spec = std::max<int64_t>(eff_spec, LookupMax() + 1);
    // R4DX_Q4_DFLASH_TAP: how the 4 hyper-connection streams entering a tapped layer become the drafter's ONE 2048-wide vector per tap.
    // The drafter's training code (a private sglang fork) is not public, so this is chosen empirically by acceptance rate:
    //   mix  the model's final hyper-connection mixer (text.hc_final, as applied after the last layer) on the 4 streams
    //   mean elementwise mean of the streams;  sum  elementwise sum;  s0  stream 0 only
    //   attn (default) the tapped layer's own attention-input mix (hc_attn Prep output, before the layer's norm-free block)
    // Measured 2026-12-05, TP2, k=7, two prompts, tokens/round: attn 2.51/2.89, mix 2.30/2.62, mean = sum 1.97/2.48, s0 1.80/1.99.
    if (const char* e = std::getenv("R4DX_Q4_DFLASH_TAP"); e != nullptr && *e != '\0') {
      const std::string v = Lower(e);
      if (v == "mix") tap_mode = Qwen4MoeTapMode::kMix;
      else if (v == "mean") tap_mode = Qwen4MoeTapMode::kMean;
      else if (v == "sum") tap_mode = Qwen4MoeTapMode::kSum;
      else if (v == "s0") tap_mode = Qwen4MoeTapMode::kS0;
      else if (v == "attn") tap_mode = Qwen4MoeTapMode::kAttn;
      else throw std::invalid_argument(std::string("R4DX_Q4_DFLASH_TAP='") + e + "' (want mix|mean|sum|s0|attn)");
    }
    m.tap_mode_ = tap_mode;
  }
  if (options.batch_slots != 0) {
    // docs/qwen4moe-batch.md: plain batched decode only -- the verify window (MTP, DFlash2) and the batch slots do not mix
    if (options.batch_slots < 1 || options.batch_slots > batch::kMaxSlots) {
      throw std::invalid_argument("Qwen4MoeModel::Load: batch_slots must be in [1, " + std::to_string(batch::kMaxSlots) + "], got " +
                                  std::to_string(options.batch_slots));
    }
    if (options.mtp_draft_k > 0 || !options.dflash_container.empty() || eff_spec > 1) {
      throw std::invalid_argument("Qwen4MoeModel::Load: batched decode (batch_slots > 0) cannot be combined with MTP, DFlash2 or a speculative window");
    }
    if (options.batch_ctx < 16 || options.batch_ctx % 16 != 0 || options.batch_ctx > options.max_ctx) {
      throw std::invalid_argument("Qwen4MoeModel::Load: batch_ctx must be a multiple of 16 in [16, max_ctx " + std::to_string(options.max_ctx) +
                                  "], got " + std::to_string(options.batch_ctx));
    }
  }
  m.mtp_draft_k_ = options.mtp_draft_k;
  m.spec_window_ = eff_spec;
  m.global_cfg_ = info.config;
  const bool tp = options.tp_world > 1;
  if (tp) {
    if (options.tp_world != 2 || options.tp_rank < 0 || options.tp_rank >= options.tp_world ||
        options.tp_device < 0 || options.tp_comm == nullptr) {
      throw std::invalid_argument("Qwen4MoeModel::Load: TP rank needs tp_world == 2, valid tp_rank/tp_device and non-null tp_comm");
    }
    m.cfg_ = Qwen4MoeConfig::Shard(info.config, options.tp_world, options.tp_rank);
  } else {
    if (options.tp_world != 1 || options.tp_rank != 0 || options.tp_comm != nullptr) {
      throw std::invalid_argument("Qwen4MoeModel::Load: tp_rank / tp_comm require tp_world > 1");
    }
    m.cfg_ = info.config;
  }
  m.generic_config_ = info.model_config;
  m.model_id_ = info.model_id;
  const Qwen4MoeConfig& cfg = m.cfg_;
  const int64_t L = info.layers_present;  // == cfg.num_hidden_layers unless the container is a prefix (r4dx-convert --layers N)

  if (options.max_ctx < 1) throw std::invalid_argument("Qwen4MoeModel::Load: max_ctx must be >= 1");
  if (options.max_ctx > cfg.max_position_embeddings) {
    throw std::invalid_argument("Qwen4MoeModel::Load: max_ctx " + std::to_string(options.max_ctx) +
                                " exceeds the checkpoint's max_position_embeddings " +
                                std::to_string(cfg.max_position_embeddings));
  }
  if (options.max_ctx > std::numeric_limits<int32_t>::max() / 2) {
    throw std::invalid_argument("Qwen4MoeModel::Load: max_ctx is too large for the 32-bit position arrays");
  }

  // ---- devices and the split -----------------------------------------------------------------------------------
  int visible = 0;
  R4DX_HIP_CHECK(hipGetDeviceCount(&visible));
  if (visible < 1) Fail("no HIP device");
  std::vector<int> devices = options.devices;
  if (tp) {
    if (options.tp_device >= visible) {
      throw std::invalid_argument("Qwen4MoeModel::Load: tp_device " + std::to_string(options.tp_device) + " is not visible");
    }
    devices = {options.tp_device, options.tp_device};
  } else if (devices.empty()) {
    if (const char* e = std::getenv("R4DX_Q4_DEVICES"); e != nullptr && *e != '\0') {
      devices = ParseDevices(e, "R4DX_Q4_DEVICES");
    } else {
      devices = visible >= 2 ? std::vector<int>{0, 1} : std::vector<int>{0, 0};
    }
  }
  if (devices.size() != 2) throw std::invalid_argument("Qwen4MoeModel::Load: devices must name two ordinals");
  for (int d : devices) {
    if (d < 0 || d >= visible) {
      throw std::invalid_argument("Qwen4MoeModel::Load: device ordinal " + std::to_string(d) + " is not visible (" +
                                  std::to_string(visible) + " HIP device(s))");
    }
  }
  int64_t split = options.split;
  if (split == 0) {
    if (const char* e = std::getenv("R4DX_Q4_SPLIT"); e != nullptr && *e != '\0') {
      char* end = nullptr;
      const long long v = std::strtoll(e, &end, 10);
      if (end == e || *end != '\0' || v < 0) {
        throw std::invalid_argument(std::string("R4DX_Q4_SPLIT='") + e + "' is not a layer index");
      }
      split = v;
    }
  }
  const bool two_stage = !tp && (devices[0] != devices[1] || split > 0);
  if (two_stage) {
    if (L < 2) Fail("a two-stage split needs at least two layers");
    if (split == 0) {
      split = ChooseSplit(info.PerLayerDeviceBytes(), /*head_bytes=*/0, info.TailDeviceBytes(), options.weight_cap_bytes).k;
    }
    if (split < 1 || split > L - 1) {
      throw std::invalid_argument("Qwen4MoeModel::Load: split " + std::to_string(split) + " is outside [1, " +
                                  std::to_string(L - 1) + "]");
    }
  } else {
    split = L;
  }
  m.split_ = split;
  m.gdn_recurrent_ = options.gdn_prefill_recurrent;
  if (const char* e = std::getenv("R4DX_Q4_GDN_PREFILL"); e != nullptr && *e != '\0') {
    const std::string v = Lower(e);
    if (v == "recurrent") {
      m.gdn_recurrent_ = true;
    } else if (v != "chunked") {
      throw std::invalid_argument(std::string("R4DX_Q4_GDN_PREFILL='") + e + "' (want chunked|recurrent)");
    }
  }
  if (m.gdn_recurrent_) {
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] GDN prefill through the recurrent decode kernels (reference path, slow)\n");
  }
  // --tp 2: 2048-row chunks, which the stage runs as two 1024-row halves with each half's all-reduce overlapped
  // (Qwen4MoeStage RunLayersOverlap; same bits at any chunk size). 32k TTFT 6.20 -> 5.62 s. R4DX_Q4_AR_OVERLAP=0 keeps 1024.
  if (tp) {
    const char* ov = std::getenv("R4DX_Q4_AR_OVERLAP");
    if (!(ov != nullptr && ov[0] == '0')) m.chunk_rows_ = std::min<int64_t>(2 * kPrefillChunkRows, kStageMaxRows);
  }
  m.hybrid_chunk_rows_ = std::min<int64_t>(m.chunk_rows_, kPrefillChunkRows);
  if (const char* e = std::getenv("R4DX_Q4_PREFILL_CHUNK"); e != nullptr && *e != '\0') {
    const int64_t v = std::stoll(e);
    if (v < 1 || v > kStageMaxRows) {
      throw std::invalid_argument(std::string("R4DX_Q4_PREFILL_CHUNK='") + e + "' (want 1.." + std::to_string(kStageMaxRows) + ")");
    }
    m.chunk_rows_ = v;
    m.hybrid_chunk_rows_ = v;
  }
  if (options.batch_slots > 0) m.chunk_rows_ = std::max<int64_t>(m.chunk_rows_, options.batch_slots);  // a batch step is one chunk of its rows

  // ---- containers and stages ------------------------------------------------------------------------------------
  struct Range {
    int device;
    int64_t first, last;
    bool embed, head;
  };
  std::vector<Range> ranges;
  if (two_stage) {
    ranges.push_back({devices[0], 0, split, true, false});
    ranges.push_back({devices[1], split, L, false, true});
  } else {
    ranges.push_back({devices[0], 0, L, true, true});
  }
  const auto t_cont0 = Clock::now();
  const auto make_load_opts = [&](const Range& r) {
    Qwen4MoeLoadOptions lo;
    lo.layout = options.layout;
    lo.lm_head_layout = options.lm_head_layout;
    lo.device = r.device;
    lo.layer_first = r.first;
    lo.layer_last = r.last;
    lo.load_embed = r.embed;
    lo.load_head = r.head;
    if (tap_mode == Qwen4MoeTapMode::kMix) {
      for (int64_t l : taps) lo.load_hc_final |= (l >= r.first && l < r.last);
    }
    lo.load_mtp = r.head && (options.mtp_draft_k > 0);
    lo.tp_world = options.tp_world;
    lo.tp_rank = options.tp_rank;
    lo.shared_embed_host = options.shared_embed_host;
    lo.pre_inspected = &info;
    lo.tp_expert_share = options.tp_expert_share;
    return lo;
  };
  if (ranges.size() == 2 && FastLoadEnabled()) {
    const Qwen4MoeLoadOptions lo0 = make_load_opts(ranges[0]);
    const Qwen4MoeLoadOptions lo1 = make_load_opts(ranges[1]);
    auto fut1 = std::async(std::launch::async, [&] {
      return std::make_unique<Qwen4MoeContainer>(Qwen4MoeContainer::Load(options.container_path, lo1));
    });
    std::unique_ptr<Qwen4MoeContainer> c0;
    try {
      c0 = std::make_unique<Qwen4MoeContainer>(Qwen4MoeContainer::Load(options.container_path, lo0));
    } catch (...) {
      try {
        (void)fut1.get();
      } catch (...) {
      }
      throw;
    }
    auto c1 = fut1.get();
    m.containers_.push_back(std::move(c0));
    m.containers_.push_back(std::move(c1));
  } else {
    for (const Range& r : ranges) {
      m.containers_.push_back(
          std::make_unique<Qwen4MoeContainer>(Qwen4MoeContainer::Load(options.container_path, make_load_opts(r))));
    }
  }
  // hybrid prefill (docs/qwen4moe-hybrid.md): the other rank's shards of this rank's pipeline range
  int64_t comp_lo = 0, comp_hi = 0;
  if (options.hybrid_split > 0) {
    const int64_t k = options.hybrid_split;
    if (!tp || options.hybrid == nullptr) Fail("hybrid_split needs --tp 2 and a shared hybrid state");
    if (k < 2 || k > L - 1) Fail("hybrid_split must be in [2, " + std::to_string(L - 1) + "]");
    for (int64_t p : cfg.ple_layer_indices) {
      if (p >= k) Fail("hybrid_split " + std::to_string(k) + " puts PLE layer " + std::to_string(p) + " on rank 1's side");
    }
    if (options.mtp_draft_k > 0 || options.batch_slots != 0) {
      Fail("hybrid prefill cannot be combined with MTP or batch slots");
    }
    comp_lo = options.tp_rank == 0 ? 0 : k;
    comp_hi = options.tp_rank == 0 ? k : L;
    Qwen4MoeLoadOptions lo = make_load_opts(ranges[0]);
    lo.tp_rank = 1 - options.tp_rank;
    lo.layer_first = comp_lo;
    lo.layer_last = comp_hi;
    lo.load_embed = false;
    lo.load_head = false;
    lo.load_hc_final = false;
    lo.load_mtp = false;
    lo.tp_expert_share = nullptr;
    m.comp_container_ = std::make_unique<Qwen4MoeContainer>(Qwen4MoeContainer::Load(options.container_path, lo));
    m.hybrid_ = options.hybrid;
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] hybrid: rank %d also holds rank %d's shards of layers [%lld, %lld), %.3f GiB\n",
                 options.tp_rank, 1 - options.tp_rank, static_cast<long long>(comp_lo), static_cast<long long>(comp_hi),
                 static_cast<double>(m.comp_container_->DeviceBytes()) / (1024.0 * 1024.0 * 1024.0));
  }
  const double containers_ms = MsSince(t_cont0);
  const auto t_stages0 = Clock::now();
  // docs/qwen4moe-edit.md: a container carrying __metadata__.edit (tools/qwen4moe/rad/embed_edit.py) gets that residual-
  // writer edit (OpenUncensored's directional ablation) applied to its block outputs: the container's weights were quantized
  // from the unedited checkpoint, the edit makes it run the edited model.
  const Qwen4MoeContainerInfo& edit_info = m.containers_.front()->Info();
  const std::shared_ptr<const Qwen4MoeEdit> edit =
      LoadQwen4MoeEdit(edit_info.path, edit_info.metadata, cfg.hidden_size, cfg.num_hidden_layers);
  if (edit) {
    std::fprintf(stderr, "[r4dx::q4] embedded edit (%s): %zu layers (%lld..%lld)\n", edit->source.c_str(),
                 edit->layers.size(), static_cast<long long>(edit->layers.begin()->first),
                 static_cast<long long>(edit->layers.rbegin()->first));
  }
  for (size_t s = 0; s < ranges.size(); ++s) {
    const Range& r = ranges[s];
    const Qwen4MoeContainer& c = *m.containers_[s];
    std::vector<Qwen4MoeLayerRefs> layers;
    for (int64_t i = r.first; i < r.last; ++i) layers.push_back(LayerRefs(c, i));
    std::optional<Qwen4MoeHeadRefs> head;
    if (r.head) {
      Qwen4MoeHeadRefs h;
      h.hc_final = HcRefs(c.HcFinal());
      h.lm_head = &c.LmHead();
      head = h;
    }
    Qwen4MoeStageOptions so;
    so.device = r.device;
    so.config = cfg;
    so.max_ctx = options.max_ctx;
    so.max_rows = m.chunk_rows_;
    so.prompt_checkpoint = options.prompt_checkpoint;
    so.spec_window = eff_spec;
    so.batch_slots = options.batch_slots;
    so.batch_ctx = options.batch_slots > 0 ? options.batch_ctx : 0;
    so.tp_comm = options.tp_comm;
    so.tp_submit_layers = options.tp_submit_layers;
    so.tp_max_inflight_units = options.tp_max_inflight_units;
    so.edit = edit;
    if (m.comp_container_) {
      for (int64_t i = comp_lo; i < comp_hi; ++i) so.complement.push_back(LayerRefs(*m.comp_container_, i));
    }
    if (dc) {
      for (size_t t = 0; t < taps.size(); ++t) {
        if (taps[t] >= r.first && taps[t] < r.last) {
          so.tap_layers.push_back(taps[t]);
          so.tap_slots.push_back(static_cast<int64_t>(t));
        }
      }
      so.tap_mode = tap_mode;
      so.tap_ring = dc->attention.sliding_window;
      if (!so.tap_layers.empty() && tap_mode == Qwen4MoeTapMode::kMix) so.tap_hc_final = HcRefs(c.HcFinal());
    }
    std::optional<Qwen4MoeMtpRefs> mtp =
        (r.head && options.mtp_draft_k > 0) ? std::make_optional(MtpRefs(c)) : std::nullopt;
    m.stages_.push_back(std::make_unique<Qwen4MoeStage>(so, std::move(layers), std::move(head), std::move(mtp)));
    {
      Qwen4MoeDeviceScope dev(r.device);
      m.containers_[s]->ZeroTrellisTickets(m.stages_[s]->Stream());
      if (m.comp_container_) m.comp_container_->ZeroTrellisTickets(m.stages_[s]->Stream());
      R4DX_HIP_CHECK(hipStreamSynchronize(m.stages_[s]->Stream()));
    }
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] stage %zu: layers [%lld, %lld) on device %d, %.3f GiB weights%s%s\n", s,
                 static_cast<long long>(r.first), static_cast<long long>(r.last), r.device,
                 static_cast<double>(c.DeviceBytes()) / (1024.0 * 1024.0 * 1024.0), r.embed ? ", host embedding" : "",
                 r.head ? ", final mixer + lm_head" : "");
  }
  const double stages_ms = MsSince(t_stages0);
  if (options.batch_slots > 0) {
    m.batch_slots_ = batch::SlotTable(options.batch_slots, options.batch_ctx);
    m.batch_ngram_.assign(static_cast<size_t>(options.batch_slots), qwen4moe::NgramIds::State{});
    const double gib = static_cast<double>(m.BatchBytes()) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] batched decode: %d slots x %lld tokens, %.3f GiB%s\n", options.batch_slots,
                 static_cast<long long>(options.batch_ctx), gib, tp ? " on this rank (every rank holds its share)" : " (GDN + KV + QSA keys + PLE conv, all stages)");
  }
  if (const char* e = std::getenv("R4DX_Q4_PROFILE"); e != nullptr && *e != '\0' && std::string(e) != "0") {
    m.profile_ = true;
    for (auto& st : m.stages_) st->SetProfile(true);
  }
  if (const char* e = std::getenv("R4DX_Q4_PREFILL_PROFILE"); e != nullptr && *e != '\0' && std::string(e) != "0") {
    m.pf_profile_ = true;
  }
  if (const char* e = std::getenv("R4DX_Q4_PREFILL_TRACE"); e != nullptr && *e != '\0' && std::string(e) != "0") {
    m.pf_trace_ = true;
  }

  // ---- host buffers -----------------------------------------------------------------------------------------------
  const size_t R = static_cast<size_t>(m.chunk_rows_);
  const unsigned int kMappedHostFlags = hipHostMallocPortable | hipHostMallocMapped;
  for (int b = 0; b < 2; ++b) {
    m.embed_rows_host_[b] = core::PinnedBuffer<uint16_t>(R * static_cast<size_t>(cfg.hidden_size), kMappedHostFlags);
    if (m.stages_.size() > 1) {
      m.handoff_host_[b] = core::PinnedBuffer<uint16_t>(R * static_cast<size_t>(cfg.hc_count * cfg.hidden_size));
    }
  }
  if (const char* e = std::getenv("R4DX_Q4_PREFILL_PIPELINE"); e != nullptr && std::string(e) == "0") m.pipeline_on_ = false;
  // ---- the vision tower (docs/qwen4moe-vision.md): Qwen3.5's tower, rows spliced on the host ---------------------------
  {
    const nlohmann::json md = container_util::ReadMetadata(options.container_path);
    const nlohmann::json& mc = md.at("model_config");
    if (mc.contains("vision_config") && mc.contains("image_token_id")) {
      m.image_token_id_ = mc.at("image_token_id").get<int64_t>();
      if (mc.contains("video_token_id")) m.video_token_id_ = mc.at("video_token_id").get<int64_t>();
    }
    const bool has = m.image_token_id_ >= 0 && Qwen35MoeVision::ContainerHasVision(options.container_path);
    if (options.vision > 0 && !has) {
      Fail("--vision on, but " + options.container_path + " carries no vision.* tensors (convert with r4dx-convert --vision on)");
    }
    m.vision_rows_ok_ = has && options.vision != 0;
    if (m.vision_rows_ok_ && options.vision_load_tower) {
      int vdev = options.vision_device;
      if (vdev < 0) {
        if (const char* e = std::getenv("R4DX_Q4_VISION_DEVICE"); e != nullptr && *e != '\0') {
          vdev = std::atoi(e);
        } else {
          vdev = m.stages_.back()->Device();
        }
      }
      if (vdev < 0 || vdev >= visible) Fail("vision device " + std::to_string(vdev) + " is not visible");
      m.vision_ = Qwen35MoeVision::Load(options.container_path, vdev, cfg.hidden_size);
      std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] vision tower on device %d, %.3f GiB weights (image %lld, video %lld, merge %lld)\n",
                   vdev, static_cast<double>(m.vision_->WeightBytes()) / (1024.0 * 1024.0 * 1024.0),
                   static_cast<long long>(m.image_token_id_), static_cast<long long>(m.video_token_id_),
                   static_cast<long long>(m.vision_->MergeSize()));
    }
  }
  // ---- the DFlash2 drafter ----------------------------------------------------------------------------------------
  if (dc) {
    const int64_t hidden = cfg.hidden_size;
    m.n_taps_ = static_cast<int64_t>(taps.size());
    m.tap_layers_ = taps;
    m.feat_cols_ = m.n_taps_ * hidden;
    m.tap_ring_ = dc->attention.sliding_window;
    const bool allow_tap_dev = [] {
      const char* e = std::getenv("R4DX_Q4_TAP_DEV");
      return e == nullptr || *e == '\0' || std::string(e) != "0";
    }();
    m.tap_on_device_ = allow_tap_dev && m.stages_.size() == 1 && !m.comp_container_;
    Qwen4MoeDeviceScope dev(m.stages_.back()->Device());
    if (m.tap_on_device_) {
      m.tap_dev_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(m.n_taps_ * m.tap_ring_ * hidden));
      R4DX_HIP_CHECK(hipEventCreateWithFlags(&m.dflash_tap_ev_, hipEventDisableTiming));
      for (auto& st : m.stages_) {
        if (st->HasTaps()) st->SetTapDestDev(m.tap_dev_.data());
      }
    } else {
      m.tap_host_ = core::PinnedBuffer<uint16_t>(static_cast<size_t>(m.n_taps_ * m.tap_ring_ * hidden));
      m.feat_stage_host_ = core::PinnedBuffer<uint16_t>(static_cast<size_t>(64 * m.feat_cols_));
      for (auto& st : m.stages_) {
        if (st->HasTaps()) st->SetTapDest(m.tap_host_.data());
      }
    }
    m.dflash_embed_host_ = core::PinnedBuffer<uint16_t>(static_cast<size_t>(dc->block_size * hidden), kMappedHostFlags);
    {
      void* dp = nullptr;
      if (hipHostGetDevicePointer(&dp, m.dflash_embed_host_.data(), 0) == hipSuccess) {
        m.dflash_embed_host_dev_ = dp;
      } else {
        static_cast<void>(hipGetLastError());
      }
    }
    m.dflash_stream_ = std::make_unique<core::Stream>();
    m.dflash_arena_.Reserve(size_t{128} << 20);
    m.dflash_feat_dev_ = core::DeviceBuffer<uint16_t>(static_cast<size_t>(64 * m.feat_cols_));
    DflashDraftOptions d;
    d.container_path = options.dflash_container;
    d.layout = LayoutFromName(dc->layout);
    d.max_inject_rows = 64;
    d.lm_head_vocab = cfg.VocabShardSize();  // the TARGET's lm_head rows: the whole vocabulary at TP=1, this rank's slice under TP
    if (tp) {
      // docs/tp.md 8.2: the drafter's per-rank top-16s are merged over the ranks (H7); the codebooks and token ids stay global
      d.vocab_offset = cfg.VocabShardBegin();
      d.global_vocab = cfg.vocab_size;
      d.comm = options.tp_comm;
      d.shared_codebooks = options.dflash_codebooks;
    }
    m.dflash_ = DflashDraft::Load(d);
    m.dflash_k_ = options.dflash_draft_k;
    m.dflash_stream_->Synchronize();
    static const char* const kModeName[] = {"mix", "mean", "sum", "s0", "attn"};
    std::fprintf(stderr,
                 "[r4dx::model::Qwen4MoeModel] DFlash2 drafter loaded: %s (layout %s, block %lld, k %lld, target layer inputs [",
                 options.dflash_container.c_str(), dc->layout.c_str(), static_cast<long long>(dc->block_size),
                 static_cast<long long>(options.dflash_draft_k));
    for (size_t i = 0; i < taps.size(); ++i) std::fprintf(stderr, "%s%lld", i ? "," : "", static_cast<long long>(taps[i]));
    std::fprintf(stderr, "], verify window %lld, block-causal %d, hyper-connection tap mode %s (R4DX_Q4_DFLASH_TAP))\n",
                 static_cast<long long>(eff_spec), m.dflash_->Config().attention.block_causal ? 1 : 0,
                 kModeName[static_cast<int>(tap_mode)]);
  }
  const auto t_ngram0 = Clock::now();
  // ---- the n-gram table -------------------------------------------------------------------------------------------
  m.ple_enabled_ = !cfg.ple_layer_indices.empty();
  if (m.ple_enabled_) {
    if (!info.ngram) {
      Fail("the container has PLE layers but carries no __metadata__.ngram_sidecar record (" + options.container_path + ")");
    }
    const Qwen4MoeNgramRef& ref = *info.ngram;
    // Open reads the 4 KiB header through the OS file cache and closes it again; the unbuffered reader starts after.
    qwen4moe::NgramSidecar sidecar = qwen4moe::NgramSidecar::Open(ref.resolved_path);
    const qwen4moe::NgramSidecarHeader& h = sidecar.header();
    if (HexLower(h.body_sha256) != Lower(ref.sha256)) {
      Fail("n-gram sidecar " + ref.resolved_path + " has body sha256 " + HexLower(h.body_sha256) +
           " but the container records " + ref.sha256 + " (a different table)");
    }
    if (static_cast<int64_t>(h.rows) != ref.rows) {
      Fail("n-gram sidecar " + ref.resolved_path + " has " + std::to_string(h.rows) + " rows, the container records " +
           std::to_string(ref.rows));
    }
    if (ref.row_bytes != 0 && static_cast<int64_t>(h.row_bytes) != ref.row_bytes) {
      Fail("n-gram sidecar " + ref.resolved_path + " has row_bytes " + std::to_string(h.row_bytes) +
           ", the container records " + std::to_string(ref.row_bytes));
    }
    if (static_cast<int64_t>(h.heads) * h.head_dim != cfg.ple_embed_dim) {
      Fail("n-gram sidecar rows are " + std::to_string(h.heads * h.head_dim) + " wide, the config's ple_embed_dim is " +
           std::to_string(cfg.ple_embed_dim));
    }
    if (h.eos_token_id != cfg.eos_token_id) {
      Fail("n-gram sidecar eos id " + std::to_string(h.eos_token_id) + " differs from the config's " +
           std::to_string(cfg.eos_token_id));
    }
    m.ngram_header_ = h;
    if (h.elem == 1) {
      // e4m3fn code -> bf16 (RNE) of code * scale
      m.ngram_fp8_ = true;
      for (int c = 0; c < 256; ++c) {
        const int sgn = c >> 7, ex = (c >> 3) & 15, man = c & 7;
        float v = ex == 0 ? std::ldexp(static_cast<float>(man), -9) : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, ex - 7);
        if (ex == 15 && man == 7) v = 0.0f;  // NaN code: never produced by the converter
        v = (sgn ? -v : v) * h.scale;
        uint32_t u;
        std::memcpy(&u, &v, 4);
        m.ngram_fp8_lut_[static_cast<size_t>(c)] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
      }
    }
    m.ngram_ids_ = std::make_unique<qwen4moe::NgramIds>(h);
    // Random 4 KiB sector reads: NVMe needs a deep queue for its IOPS (R4DX_Q4_NGRAM_QD, R4DX_Q4_NGRAM_THREADS).
    qwen4moe::NgramReader::Options ro;
    ro.queue_depth = 256;
    ro.completion_threads = 4;
    if (const char* e = std::getenv("R4DX_Q4_NGRAM_QD"); e != nullptr && *e != '\0') ro.queue_depth = std::stoul(e);
    if (const char* e = std::getenv("R4DX_Q4_NGRAM_THREADS"); e != nullptr && *e != '\0') ro.completion_threads = std::stoul(e);
    m.ngram_share_ = options.ngram_share;
    m.ngram_comm_ = options.tp_comm;
    m.ngram_follower_ = m.ngram_share_ && options.tp_rank != 0;
    size_t cache_mb = 0;  // R4DX_Q4_NGRAM_CACHE_MB: host-RAM row cache in front of the disk reader (default off: it costs ~3-5% of a cold TP1 prefill)
    if (const char* e = std::getenv("R4DX_Q4_NGRAM_CACHE_MB"); e != nullptr && *e != '\0') cache_mb = std::stoul(e);
    if (!m.ngram_follower_) {
      m.ngram_reader_ = std::make_unique<qwen4moe::NgramCachedReader>(sidecar, ro, cache_mb << 20);
    }
    for (int b = 0; b < 2; ++b) {
      m.ngram_ids_host_[b] = core::PinnedBuffer<int64_t>(R * qwen4moe::NgramIds::kHeads);
      m.ngram_rows_host_[b] = core::PinnedBuffer<uint16_t>(R * static_cast<size_t>(cfg.ple_embed_dim), kMappedHostFlags);
    }
    if (const char* e = std::getenv("R4DX_Q4_NGRAM_PREFETCH"); e != nullptr && std::string(e) == "0") {
      m.ngram_prefetch_on_ = false;
    }
  }
  const double ngram_ms = MsSince(t_ngram0);
  if (load_prof) {
    std::fprintf(stderr,
                 "[r4dx::load_profile] Qwen4MoeModel::Load (tp=%d): total %.1f ms | inspect %.1f | containers %.1f | "
                 "stages %.1f | ngram %.1f\n",
                 options.tp_world, MsSince(t_load0), inspect_ms, containers_ms, stages_ms, ngram_ms);
  }
  return mp;
}

Qwen4MoeModel::~Qwen4MoeModel() {
  DrainNgram();  // reads in flight write into the pinned buffers below
  ngram_next_ = nullptr;
  DropNgramPrefetch();
  SyncDflashInject();
  if (!stages_.empty() && (dflash_tap_ev_ != nullptr || dflash_ || dflash_stream_)) {
    Qwen4MoeDeviceScope dev(stages_.back()->Device());
    if (dflash_tap_ev_ != nullptr) {
      static_cast<void>(hipEventDestroy(dflash_tap_ev_));
      dflash_tap_ev_ = nullptr;
    }
    dflash_.reset();
    dflash_stream_.reset();
  }
  if (ngram_reader_ && pf_profile_ && ngram_reader_->hits() + ngram_reader_->misses() > 0) {
    const double n = static_cast<double>(ngram_reader_->hits() + ngram_reader_->misses());
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] n-gram row cache: %llu hits, %llu misses (hit rate %.1f%%), %zu rows capacity\n",
                 static_cast<unsigned long long>(ngram_reader_->hits()), static_cast<unsigned long long>(ngram_reader_->misses()),
                 100.0 * static_cast<double>(ngram_reader_->hits()) / n, ngram_reader_->capacity_rows());
  }
  ReportDecodeProfile();
  ReportPrefillProfile();
  if (dflash_stats_.rounds > 0) {
    const char* e = std::getenv("R4DX_Q4_DFLASH_STATS");
    if (e != nullptr && e[0] == '1') {
      std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] %s\n", DflashStatsLine().c_str());
      for (int t = 1; t < 16; ++t) {
        if (dflash_stats_.win_rounds[t] == 0) continue;
        std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] dflash verify window %d rows: %lld rounds, %.2f ms each\n", t,
                     static_cast<long long>(dflash_stats_.win_rounds[t]),
                     dflash_stats_.win_verify_ms[t] / static_cast<double>(dflash_stats_.win_rounds[t]));
      }
    }
  }
}

void Qwen4MoeModel::ReportPrefillProfile() noexcept {
  if (!pf_profile_ || pf_rows_ == 0) return;
  const Timings& s = pf_sum_;
  std::fprintf(stderr,
               "[r4dx::model::Qwen4MoeModel] prefill profile, %lld rows in %lld chunks (ms): total %.1f | embed+ngram %.1f | "
               "stage0 %.1f | PLE wait %.1f | handoff %.1f | stage1 %.1f | head %.1f | %.1f tok/s\n",
               static_cast<long long>(pf_rows_), static_cast<long long>(s.chunks), s.total_ms, s.embed_ms, s.stage_ms[0],
               s.ple_wait_ms, s.handoff_ms, s.stage_ms[1], s.head_ms,
               s.total_ms > 0 ? 1000.0 * static_cast<double>(pf_rows_) / s.total_ms : 0.0);
  pf_sum_ = Timings{};
  pf_rows_ = 0;
}

void Qwen4MoeModel::ProfileDecodeStep() {
  if (!profile_) return;
  // The stream-event reads wait for the events (one extra host call each) and run after total_ms was taken, so they do not
  // count in it.
  for (size_t s = 0; s < stages_.size(); ++s) last_.gpu_ms[std::min<size_t>(s, 1)] += stages_[s]->LastGpuMs();
  last_.head_gpu_ms += stages_.back()->LastHeadGpuMs();
  ++profile_steps_;
  Timings& s = profile_sum_;
  if (double idle = 0, pre = 0; stages_.size() == 1 && stages_.front()->LastStepGapsMs(&idle, &pre)) {
    s.idle_gpu_ms += idle;
    s.pre_gpu_ms += pre;
    ++s.gap_steps;
  }
  s.total_ms += last_.total_ms;
  s.embed_ms += last_.embed_ms;
  s.ple_wait_ms += last_.ple_wait_ms;
  s.handoff_ms += last_.handoff_ms;
  s.head_ms += last_.head_ms;
  s.head_gpu_ms += last_.head_gpu_ms;
  for (int i = 0; i < 2; ++i) {
    s.stage_ms[i] += last_.stage_ms[i];
    s.gpu_ms[i] += last_.gpu_ms[i];
  }
}

void Qwen4MoeModel::ReportDecodeProfile() noexcept {
  if (!profile_ || (profile_steps_ == 0 && mtp_rounds_ == 0)) return;
  if (profile_steps_ > 0) {
    const double n = static_cast<double>(profile_steps_);
    const Timings& s = profile_sum_;
    const double spans = s.gpu_ms[0] + s.gpu_ms[1] + s.head_gpu_ms;
    std::fprintf(stderr,
                 "[r4dx::model::Qwen4MoeModel] decode profile, mean of %lld steps (ms): total %.3f | embed %.3f | "
                 "stage0 host enqueue %.3f (GPU span %.3f) | PLE wait %.3f | handoff %.3f | stage1 host enqueue %.3f "
                 "(GPU span %.3f) | head %.3f (GPU span %.3f) | outside the GPU spans %.3f\n",
                 static_cast<long long>(profile_steps_), s.total_ms / n, s.embed_ms / n, s.stage_ms[0] / n, s.gpu_ms[0] / n,
                 s.ple_wait_ms / n, s.handoff_ms / n, s.stage_ms[1] / n, s.gpu_ms[1] / n, s.head_ms / n, s.head_gpu_ms / n,
                 (s.total_ms - spans) / n);
    if (s.gap_steps > 0) {
      const double g = static_cast<double>(s.gap_steps);
      std::fprintf(stderr,
                   "[r4dx::model::Qwen4MoeModel] decode GPU gaps, mean of %lld steps (ms): idle between steps %.3f | "
                   "embedding upload to the layers %.3f\n",
                   static_cast<long long>(s.gap_steps), s.idle_gpu_ms / g, s.pre_gpu_ms / g);
    }
    profile_steps_ = 0;
    profile_sum_ = Timings{};
  }
  if (mtp_rounds_ > 0) {
    const double r = static_cast<double>(mtp_rounds_);
    std::fprintf(stderr,
                 "[r4dx::model::Qwen4MoeModel] MTP profile, mean of %lld rounds (%.2f tok/round, ms): total %.3f | "
                 "draft %.3f | verify wall %.3f (GPU s0 %.3f, s1 %.3f) | head %.3f | commit+prime %.3f\n",
                 static_cast<long long>(mtp_rounds_), static_cast<double>(mtp_committed_) / r, mtp_total_ms_ / r,
                 mtp_draft_ms_ / r, mtp_verify_ms_ / r, mtp_verify_gpu_ms_[0] / r, mtp_verify_gpu_ms_[1] / r,
                 mtp_head_ms_ / r, mtp_commit_ms_ / r);
    mtp_rounds_ = 0;
    mtp_committed_ = 0;
    mtp_draft_ms_ = 0;
    mtp_verify_ms_ = 0;
    mtp_verify_gpu_ms_[0] = mtp_verify_gpu_ms_[1] = 0;
    mtp_head_ms_ = 0;
    mtp_commit_ms_ = 0;
    mtp_total_ms_ = 0;
  }
}

// ---- n-gram plumbing --------------------------------------------------------------------------------------------------

const uint16_t* Qwen4MoeModel::WaitNgramRows() {
  if (!ngram_reader_ && !ngram_follower_) Fail("a PLE layer asked for n-gram rows but the model has no n-gram reader");
  if (ngram_follower_) {
    // TP follower: the leader read this chunk's rows; copy them into our own pinned buffer (the leader may reuse its buffer
    // as soon as we say so, and the GPU copy from ours is asynchronous).
    const auto t0 = Clock::now();
    const uint16_t* src = ngram_share_->WaitPublished(ngram_serial_, ngram_comm_);
    std::copy_n(src, static_cast<size_t>(ngram_chunk_rows_ * cfg_.ple_embed_dim), ngram_rows_host_[ngram_cur_].data());
    ngram_share_->Consumed(ngram_serial_);
    ngram_wait_ms_ += MsSince(t0);
  } else if (ngram_pending_) {
    const auto t0 = Clock::now();
    const qwen4moe::NgramCachedReader::Handle h = *ngram_pending_;
    ngram_pending_.reset();  // Wait consumes the handle, also when it throws
    try {
      ngram_reader_->Wait(h);
    } catch (...) {
      if (ngram_share_) ngram_share_->Fail();
      throw;
    }
    if (ngram_fp8_) {
      // fp8 codes sit packed in the first half of the buffer: widen back to front (element i's bf16 lands on bytes
      // 2i, 2i + 1, which only hold codes already widened)
      uint16_t* d = ngram_rows_host_[ngram_cur_].data();
      const uint8_t* src = reinterpret_cast<const uint8_t*>(d);
      for (int64_t i = ngram_chunk_rows_ * cfg_.ple_embed_dim - 1; i >= 0; --i) d[i] = ngram_fp8_lut_[src[i]];
    }
    ngram_wait_ms_ += MsSince(t0);
  }
  if (ngram_share_ && !ngram_follower_ && !ngram_solo_) ngram_share_->Publish(ngram_serial_, ngram_rows_host_[ngram_cur_].data());
  // this chunk's rows are here: start reading the next chunk's while the GPU works on this one
  if (ngram_next_) {
    const std::function<void()> next = std::move(ngram_next_);
    ngram_next_ = nullptr;
    next();
  }
  return ngram_rows_host_[ngram_cur_].data();
}

void Qwen4MoeModel::DrainNgram() noexcept {
  if (!ngram_pending_ || !ngram_reader_) return;
  const qwen4moe::NgramCachedReader::Handle h = *ngram_pending_;
  ngram_pending_.reset();
  try {
    ngram_reader_->Wait(h);
  } catch (...) {
  }
}

void Qwen4MoeModel::PrefetchNgram(const int32_t* tokens, int64_t rows, int64_t pos) {
  if (!ple_enabled_ || ngram_prefetch_) return;
  for (int64_t t = 0; t < rows; ++t) {
    if (tokens[t] < 0 || tokens[t] >= cfg_.vocab_size) return;  // RunChunk reports it
  }
  const int buf = 1 - ngram_cur_;
  const qwen4moe::NgramIds::State pre = ngram_ids_->Snapshot();
  try {
    ngram_ids_->Generate(tokens, static_cast<size_t>(rows), ngram_ids_host_[buf].data());
    const uint64_t serial = ngram_serial_ + 1;
    qwen4moe::NgramCachedReader::Handle h = 0;
    if (ngram_reader_) {
      if (ngram_share_ && !ngram_solo_) ngram_share_->WaitConsumed(ngram_buf_serial_[buf], ngram_comm_);
      h = ngram_reader_->Submit(ngram_ids_host_[buf].data(), static_cast<size_t>(rows) * qwen4moe::NgramIds::kHeads,
                                ngram_rows_host_[buf].data());
      ngram_buf_serial_[buf] = serial;
    }
    ngram_prefetch_ = NgramPrefetch{h, buf, pos, rows, pre, serial};
  } catch (...) {
    ngram_ids_->Restore(pre);  // no prefetch: RunChunk generates and submits as usual
  }
}

void Qwen4MoeModel::DropNgramPrefetch() noexcept {
  if (!ngram_prefetch_) return;
  try {
    if (ngram_reader_) ngram_reader_->Wait(ngram_prefetch_->handle);
  } catch (...) {
  }
  ngram_ids_->Restore(ngram_prefetch_->pre);
  ngram_prefetch_.reset();
}

// ---- one chunk -------------------------------------------------------------------------------------------------------

void Qwen4MoeModel::RunChunk(const int32_t* tokens, int64_t rows, bool is_prefill, const Qwen4MoeHeadRequest* head,
                             HeadOut* out, const IsolatedLayer* iso, bool verify) {
  if (rows < 1 || rows > chunk_rows_) Fail("a chunk is 1.." + std::to_string(chunk_rows_) + " rows");
  if (verify && is_prefill) Fail("verify chunk cannot be prefill");
  if (pos_ + rows > opt_.max_ctx) {
    Fail("position " + std::to_string(pos_ + rows) + " exceeds max_ctx " + std::to_string(opt_.max_ctx));
  }
  // If a previous DFlash round left an async InjectCaptured reading tap_dev_/tap_host_, wait before RunLayers writes taps.
  // On the hot DecodeStepDflashImpl loop DraftRound already cleared dflash_inject_pending_, so this is a single branch.
  SyncDflashInject();
  const auto t_start = Clock::now();
  const int64_t hidden = cfg_.hidden_size;
  PrepChunkHost(tokens, rows, iso == nullptr ? embed_rows_host_[0].data() : nullptr);
  if (iso == nullptr && !mrope_block_images_.empty()) SpliceImageRows(pos_, rows, embed_rows_host_[0].data());
  last_.embed_ms += MsSince(t_start);

  Qwen4MoeChunk chunk;
  chunk.rows = rows;
  chunk.first_pos = pos_;
  chunk.is_prefill = is_prefill;
  chunk.verify = verify;
  chunk.gdn_prefill_recurrent = gdn_recurrent_;
  chunk.tap_row_lo = std::clamp<int64_t>(tap_min_pos_ - pos_, 0, rows);
  chunk.ple_rows = [this]() { return WaitNgramRows(); };
  if (iso != nullptr) chunk.only_layer = iso->layer;
  if (iso == nullptr) chunk.rope_pos3 = ChunkRope(pos_, rows, 0);

  // Both stages are driven in sequence on this thread; each Qwen4MoeStage method sets its own device scope. Stage s > 0
  // takes the residual stage s-1 left in pinned host memory.
  if (iso == nullptr) {
    const auto t_load = Clock::now();
    stages_.front()->LoadEmbedding(embed_rows_host_[0].data(), rows);
    last_.embed_ms += MsSince(t_load);
  }
  for (size_t s = 0; s < stages_.size(); ++s) {
    Qwen4MoeStage& st = *stages_[s];
    if (iso != nullptr) {
      if (iso->layer < st.FirstLayer() || iso->layer >= st.EndLayer()) continue;
      st.LoadResidual(iso->residual_in, rows);
      st.RunLayers(chunk);
      last_.stage_ms[std::min<size_t>(s, 1)] += st.LastRunMs();
      last_.ple_wait_ms += st.LastPleWaitMs();
      continue;
    }
    if (s > 0) {
      const auto t0 = Clock::now();
      st.LoadResidual(handoff_host_[0].data(), rows);
      last_.handoff_ms += MsSince(t0);
    }
    st.RunLayers(chunk);
    last_.stage_ms[std::min<size_t>(s, 1)] += st.LastRunMs();
    last_.ple_wait_ms += st.LastPleWaitMs();
    if (s + 1 < stages_.size()) {
      const auto t0 = Clock::now();
      st.StoreResidual(handoff_host_[0].data(), rows);
      last_.handoff_ms += MsSince(t0);
    }
  }
  // a stage without a PLE layer in range never consumed the rows: still settle the reads before the buffers are reused
  DrainNgram();

  if (iso == nullptr && !verify && MtpEnabled()) {
    Qwen4MoeStage& last = *stages_.back();
    std::vector<int32_t> r_seed, r_rest;  // the primed rows' rope rows (images)
    if (mrope_active_) {
      if (pos_ > 0) RopeRowsHost(pos_ - 1, 1, &r_seed);
      if (rows > 1) RopeRowsHost(pos_, rows - 1, &r_rest);
    }
    if (pos_ > 0) {
      last.MtpPrimeKv(pos_ - 1, 0, 1, embed_rows_host_[0].data(), /*from_seed=*/true, /*staging_offset=*/0,
                      r_seed.empty() ? nullptr : r_seed.data());
    }
    if (rows > 1) {
      last.MtpPrimeKv(pos_, 0, rows - 1, embed_rows_host_[0].data() + hidden, /*from_seed=*/false, /*staging_offset=*/1,
                      r_rest.empty() ? nullptr : r_rest.data());
    }
    last.SaveMtpSeed(rows - 1);
    if (head == nullptr) last.SyncStream();
  }

  if (verify) {
    last_.rows = rows;
    ++last_.chunks;
    return;
  }

  if (head != nullptr) {
    Qwen4MoeStage& last = *stages_.back();
    Qwen4MoeHeadResult r = last.Head(rows, *head);
    last_.head_ms += last.LastHeadMs();
    if (out != nullptr) {
      out->logits = std::move(r.logits);
      out->token = r.token;
      out->summary = r.summary;
    }
  }
  if (!verify) NoteTokens(tokens, rows, pos_);
  pos_ += rows;
  last_.rows = rows;
  ++last_.chunks;
}

void Qwen4MoeModel::PrepChunkHost(const int32_t* tokens, int64_t rows, uint16_t* embed_dst, const int* batch_slots) {
  const int64_t hidden = cfg_.hidden_size;
  // The embedding rows (host gather; a token outside the vocabulary throws here, before any state moves). A layer-isolated
  // chunk starts from the caller's residual and needs no embedding (embed_dst null).
  if (embed_dst != nullptr) {
    const uint16_t* table = containers_.front()->EmbedTokensHost();
    for (int64_t t = 0; t < rows; ++t) {
      const int32_t id = tokens[t];
      if (id < 0 || id >= cfg_.vocab_size) {
        throw std::out_of_range("Qwen4MoeModel: token id " + std::to_string(id) + " is outside [0, " +
                                std::to_string(cfg_.vocab_size) + ")");
      }
      std::copy_n(table + static_cast<int64_t>(id) * hidden, hidden, embed_dst + t * hidden);
    }
  }

  // The n-gram rows of the chunk's tokens: ids on the host, reads submitted now, awaited at the PLE layer.
  DrainNgram();
  ngram_wait_ms_ = 0;
  if (ple_enabled_) {
    if (batch_slots == nullptr && ngram_prefetch_ && ngram_prefetch_->pos == pos_ && ngram_prefetch_->rows == rows) {
      // Prefill's look-ahead already generated this chunk's ids and has its reads in flight
      if (ngram_reader_) ngram_pending_ = ngram_prefetch_->handle;
      ngram_cur_ = ngram_prefetch_->buf;
      ngram_prefetch_.reset();
    } else {
      DropNgramPrefetch();
      const qwen4moe::NgramIds::State snapshot = ngram_ids_->Snapshot();
      const std::vector<qwen4moe::NgramIds::State> saved_batch = batch_slots != nullptr ? batch_ngram_ : std::vector<qwen4moe::NgramIds::State>{};
      try {
        if (batch_slots != nullptr) {
          // one token per row, each from its own slot's history; the single sequence's history is put back afterwards
          for (int64_t r = 0; r < rows; ++r) {
            qwen4moe::NgramIds::State& slot_state = batch_ngram_[static_cast<size_t>(batch_slots[r])];
            ngram_ids_->Restore(slot_state);
            ngram_ids_->Generate(tokens + r, 1, ngram_ids_host_[ngram_cur_].data() + r * qwen4moe::NgramIds::kHeads);
            slot_state = ngram_ids_->Snapshot();
          }
          ngram_ids_->Restore(snapshot);
        } else {
          ngram_ids_->Generate(tokens, static_cast<size_t>(rows), ngram_ids_host_[ngram_cur_].data());
        }
        if (ngram_reader_) {
          if (ngram_share_ && !ngram_solo_) ngram_share_->WaitConsumed(ngram_buf_serial_[ngram_cur_], ngram_comm_);
          ngram_pending_ = ngram_reader_->Submit(ngram_ids_host_[ngram_cur_].data(),
                                                 static_cast<size_t>(rows) * qwen4moe::NgramIds::kHeads,
                                                 ngram_rows_host_[ngram_cur_].data());
          ngram_buf_serial_[ngram_cur_] = ngram_serial_ + 1;
        }
      } catch (...) {
        ngram_ids_->Restore(snapshot);
        if (batch_slots != nullptr) batch_ngram_ = saved_batch;
        throw;
      }
    }
    ++ngram_serial_;
    ngram_chunk_rows_ = rows;
  }

}

void Qwen4MoeModel::RunLayerIsolated(const std::vector<int32_t>& token_ids, int64_t layer, const uint16_t* residual_in) {
  if (token_ids.empty()) throw std::runtime_error("Qwen4MoeModel::RunLayerIsolated: token_ids is empty");
  if (residual_in == nullptr) throw std::invalid_argument("Qwen4MoeModel::RunLayerIsolated: residual_in is null");
  if (layer < 0 || layer >= cfg_.num_hidden_layers) {
    throw std::out_of_range("Qwen4MoeModel::RunLayerIsolated: layer " + std::to_string(layer) + " is outside [0, " +
                            std::to_string(cfg_.num_hidden_layers) + ")");
  }
  Reset();
  last_ = Timings{};
  const int64_t wide = cfg_.hc_count * cfg_.hidden_size;
  for (size_t off = 0; off < token_ids.size();) {
    const int64_t n = std::min<int64_t>(chunk_rows_, static_cast<int64_t>(token_ids.size() - off));
    const IsolatedLayer iso{layer, residual_in + static_cast<int64_t>(off) * wide};
    RunChunk(token_ids.data() + off, n, /*is_prefill=*/true, nullptr, nullptr, &iso);
    off += static_cast<size_t>(n);
  }
}

// ---- public forward ---------------------------------------------------------------------------------------------------

std::vector<float> Qwen4MoeModel::Prefill(const std::vector<int32_t>& token_ids) {
  if (token_ids.empty()) throw std::runtime_error("Qwen4MoeModel::Prefill: token_ids is empty");
  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;
  HeadOut out;
  const Qwen4MoeHeadRequest req{Qwen4MoeHeadRequest::Kind::kLogits, 0.0f};
  const bool pipelined = pipeline_on_ && stages_.size() == 2 && !capture_active_ &&
                         static_cast<int64_t>(token_ids.size()) > chunk_rows_;
  // The drafter only attends to the last sliding_window positions: tap (and later inject) only those rows of the prompt
  // (a gap, DflashDraft::InjectFeatures -- exact, the window masks the earlier keys for every later query).
  const int64_t p_start = pos_;
  const bool tapping = dflash_ && dflash_injection_;
  if (tapping) tap_min_pos_ = std::max<int64_t>(p_start, p_start + static_cast<int64_t>(token_ids.size()) - tap_ring_);
  struct TapGuard {
    int64_t* v;
    ~TapGuard() { *v = 0; }
  } tap_guard{&tap_min_pos_};
  if (pipelined) out.logits = PrefillPipelined(token_ids);
  for (size_t off = pipelined ? token_ids.size() : 0; off < token_ids.size();) {
    const int64_t n = std::min<int64_t>(chunk_rows_, static_cast<int64_t>(token_ids.size() - off));
    const bool last_chunk = off + static_cast<size_t>(n) == token_ids.size();
    if (!last_chunk && ple_enabled_ && ngram_prefetch_on_) {
      // once this chunk's n-gram rows arrive (its PLE layer), submit the next chunk's
      const size_t next_off = off + static_cast<size_t>(n);
      const int64_t next_n = std::min<int64_t>(chunk_rows_, static_cast<int64_t>(token_ids.size() - next_off));
      const int32_t* next_tokens = token_ids.data() + next_off;
      ngram_next_ = [this, next_tokens, next_n, n] { PrefetchNgram(next_tokens, next_n, pos_ + n); };
    }
    try {
      RunChunk(token_ids.data() + off, n, /*is_prefill=*/true, (last_chunk || capture_active_) ? &req : nullptr,
               last_chunk ? &out : nullptr);
    } catch (...) {
      ngram_next_ = nullptr;
      DropNgramPrefetch();
      throw;
    }
    ngram_next_ = nullptr;
    off += static_cast<size_t>(n);
  }
  if (tapping) InjectCaptured(static_cast<int64_t>(token_ids.size()), p_start, tap_min_pos_);
  at_prefill_end_ = true;
  last_.total_ms = MsSince(t0);
  if (pf_profile_) {
    Timings& p = pf_sum_;
    p.total_ms += last_.total_ms;
    p.embed_ms += last_.embed_ms;
    p.ple_wait_ms += last_.ple_wait_ms;
    p.handoff_ms += last_.handoff_ms;
    p.head_ms += last_.head_ms;
    p.stage_ms[0] += last_.stage_ms[0];
    p.stage_ms[1] += last_.stage_ms[1];
    p.chunks += last_.chunks;
    pf_rows_ += static_cast<int64_t>(token_ids.size());
  }
  return std::move(out.logits);
}

// The two-stage prefill as a pipeline: this thread runs stage 0 of chunk k + 1 while a worker runs stage 1 of chunk k
// (LoadResidual, RunLayers, the MTP KV priming, the head of the last chunk). At most one stage-1 job is in flight and
// the jobs run in chunk order, so every stage sees exactly the calls RunChunk would make, in the same order: the bytes are
// RunChunk's. Chunk k uses embed_rows_host_[k & 1] / handoff_host_[k & 1]; chunk k + 2 reuses them only after job k ended.
std::vector<float> Qwen4MoeModel::PrefillPipelined(const std::vector<int32_t>& token_ids) {
  SyncDflashInject();
  struct JobResult {
    double stage_ms = 0, handoff_ms = 0, head_ms = 0, load_ms = 0;
    std::vector<float> logits;
  };
  const Qwen4MoeHeadRequest req{Qwen4MoeHeadRequest::Kind::kLogits, 0.0f};
  const int64_t hidden = cfg_.hidden_size;
  Qwen4MoeStage& st0 = *stages_[0];
  Qwen4MoeStage& st1 = *stages_[1];
  std::future<JobResult> job;
  std::vector<float> logits;
  double prev_st1_load = 0, prev_st1 = 0;
  const auto collect = [&] {
    if (!job.valid()) return;
    JobResult r = job.get();
    last_.stage_ms[1] += r.stage_ms;
    last_.handoff_ms += r.handoff_ms;
    last_.head_ms += r.head_ms;
    prev_st1_load = r.load_ms;
    prev_st1 = r.stage_ms;
    if (!r.logits.empty()) logits = std::move(r.logits);
  };
  try {
    // Chunk plan: small chunks first (stage 1 starts sooner) and last (stage 0 idles for less while stage 1 drains), full
    // chunks between. R4DX_Q4_PREFILL_RAMP="256,512/512,256" = head sizes / tail sizes in rows (unset = uniform). The bytes do
    // not depend on the chunk sizes.
    std::vector<int64_t> plan;
    {
      std::vector<int64_t> head, tail;  // default: uniform (measured: every ramp tried was slower)
      if (const char* e = std::getenv("R4DX_Q4_PREFILL_RAMP"); e != nullptr) {
        const auto parse = [](const std::string& s) {
          std::vector<int64_t> v;
          size_t p = 0;
          while (p < s.size()) {
            size_t q = s.find(',', p);
            if (q == std::string::npos) q = s.size();
            if (q > p) v.push_back(std::stoll(s.substr(p, q - p)));
            p = q + 1;
          }
          return v;
        };
        const std::string s = e;
        const size_t slash = s.find('/');
        head = parse(s.substr(0, slash));
        tail = slash == std::string::npos ? std::vector<int64_t>{} : parse(s.substr(slash + 1));
      }
      int64_t reserved = 0;
      for (int64_t v : head) reserved += v;
      for (int64_t v : tail) reserved += v;
      const int64_t total = static_cast<int64_t>(token_ids.size());
      for (int64_t v : head) {
        if (v < 1 || v > chunk_rows_) Fail("R4DX_Q4_PREFILL_RAMP sizes must be in [1, chunk rows]");
      }
      for (int64_t v : tail) {
        if (v < 1 || v > chunk_rows_) Fail("R4DX_Q4_PREFILL_RAMP sizes must be in [1, chunk rows]");
      }
      if (reserved + chunk_rows_ > total) {  // too short for a ramp: uniform chunks
        head.clear();
        tail.clear();
      }
      int64_t left = total;
      for (int64_t v : head) {
        plan.push_back(v);
        left -= v;
      }
      int64_t tail_sum = 0;
      for (int64_t v : tail) tail_sum += v;
      left -= tail_sum;
      for (; left > 0; left -= chunk_rows_) plan.push_back(std::min(chunk_rows_, left));
      for (int64_t v : tail) plan.push_back(v);
    }
    int64_t k = 0;
    for (size_t off = 0; off < token_ids.size(); ++k) {
      const int64_t n = plan[static_cast<size_t>(k)];
      const bool last_chunk = off + static_cast<size_t>(n) == token_ids.size();
      if (pos_ + n > opt_.max_ctx) {
        Fail("position " + std::to_string(pos_ + n) + " exceeds max_ctx " + std::to_string(opt_.max_ctx));
      }
      const int b = static_cast<int>(k & 1);
      if (!last_chunk && ple_enabled_ && ngram_prefetch_on_) {
        const size_t next_off = off + static_cast<size_t>(n);
        const int64_t next_n = plan[static_cast<size_t>(k + 1)];
        const int32_t* next_tokens = token_ids.data() + next_off;
        ngram_next_ = [this, next_tokens, next_n, n] { PrefetchNgram(next_tokens, next_n, pos_ + n); };
      }

      // ---- stage 0, this thread ----
      const auto t_start = Clock::now();
      PrepChunkHost(token_ids.data() + off, n, embed_rows_host_[b].data());
      if (!mrope_block_images_.empty()) SpliceImageRows(pos_, n, embed_rows_host_[b].data());
      Qwen4MoeChunk chunk;
      chunk.rope_pos3 = ChunkRope(pos_, n, b);  // scratch b: chunk k + 2 reuses it only after job k ended
      chunk.rows = n;
      chunk.first_pos = pos_;
      chunk.is_prefill = true;
      chunk.gdn_prefill_recurrent = gdn_recurrent_;
  chunk.tap_row_lo = std::clamp<int64_t>(tap_min_pos_ - pos_, 0, n);
      chunk.ple_rows = [this]() { return WaitNgramRows(); };
      st0.LoadEmbedding(embed_rows_host_[b].data(), n);
      const double embed_chunk_ms = MsSince(t_start);
      last_.embed_ms += embed_chunk_ms;
      st0.RunLayers(chunk);
      last_.stage_ms[0] += st0.LastRunMs();
      last_.ple_wait_ms += st0.LastPleWaitMs();
      DrainNgram();
      ngram_next_ = nullptr;
      const auto t_store = Clock::now();
      st0.StoreResidual(handoff_host_[b].data(), n);
      const double store_chunk_ms = MsSince(t_store);
      last_.handoff_ms += store_chunk_ms;

      // ---- stage 1, the worker: after the previous chunk's job (stage 1 runs the chunks in order) ----
      const auto t_collect = Clock::now();
      collect();
      const double collect_wait_ms = MsSince(t_collect);
      if (pf_trace_) {
        std::fprintf(stderr,
                     "[r4dx::q4::pf_trace] chunk=%lld pos=%lld rows=%lld embed=%.1f st0=%.1f ple=%.1f store=%.1f "
                     "collect_wait=%.1f prev_st1_load=%.1f prev_st1=%.1f wall=%.1f\n",
                     static_cast<long long>(k), static_cast<long long>(pos_), static_cast<long long>(n),
                     embed_chunk_ms, st0.LastRunMs(), st0.LastPleWaitMs(), store_chunk_ms, collect_wait_ms,
                     prev_st1_load, prev_st1, MsSince(t_start));
      }
      Qwen4MoeChunk chunk1 = chunk;
      chunk1.ple_rows = nullptr;  // the PLE layer is in stage 0
      const int64_t first_pos = pos_;
      const bool mtp = MtpEnabled();
      std::vector<int32_t> r_seed, r_rest;
      if (mtp && mrope_active_) {
        if (first_pos > 0) RopeRowsHost(first_pos - 1, 1, &r_seed);
        if (n > 1) RopeRowsHost(first_pos, n - 1, &r_rest);
      }
      job = std::async(std::launch::async, [&st1, &req, chunk1, b, n, first_pos, last_chunk, mtp, hidden, this,
                                            r_seed = std::move(r_seed), r_rest = std::move(r_rest)] {
        JobResult r;
        const auto t0 = Clock::now();
        st1.LoadResidual(handoff_host_[b].data(), n);
        r.handoff_ms = MsSince(t0);
        r.load_ms = r.handoff_ms;
        st1.RunLayers(chunk1);
        r.stage_ms = st1.LastRunMs();
        if (mtp) {
          if (first_pos > 0) {
            st1.MtpPrimeKv(first_pos - 1, 0, 1, embed_rows_host_[b].data(), /*from_seed=*/true, /*staging_offset=*/0,
                           r_seed.empty() ? nullptr : r_seed.data());
          }
          if (n > 1) {
            st1.MtpPrimeKv(first_pos, 0, n - 1, embed_rows_host_[b].data() + hidden, /*from_seed=*/false,
                           /*staging_offset=*/1, r_rest.empty() ? nullptr : r_rest.data());
          }
          st1.SaveMtpSeed(n - 1);
          if (!last_chunk) st1.SyncStream();
        }
        if (last_chunk) {
          Qwen4MoeHeadResult h = st1.Head(n, req);
          r.head_ms = st1.LastHeadMs();
          r.logits = std::move(h.logits);
        }
        return r;
      });
      NoteTokens(token_ids.data() + off, n, pos_);
      pos_ += n;
      last_.rows = n;
      ++last_.chunks;
      off += static_cast<size_t>(n);
    }
    const auto t_final_collect = Clock::now();
    collect();
    if (pf_trace_) {
      std::fprintf(stderr, "[r4dx::q4::pf_trace] drain_final collect_wait=%.1f last_st1_load=%.1f last_st1=%.1f\n",
                   MsSince(t_final_collect), prev_st1_load, prev_st1);
    }
  } catch (...) {
    if (job.valid()) {
      try {
        job.get();
      } catch (...) {
      }
    }
    ngram_next_ = nullptr;
    DrainNgram();
    DropNgramPrefetch();
    throw;
  }
  return logits;
}

// docs/qwen4moe-hybrid.md. Both rank threads run this at once. Rank 0 owns layers [0, k) (its own shards and, in the stage's
// complement, rank 1's) and the embedding / n-gram rows; rank 1 owns [k, L). Chunk c: rank 0 runs it through [0, k) with
// both shards and parks the residual in ring slot c & 1; rank 1 picks it up and runs [k, L). Every layer computes exactly what
// --tp 2 computes (the same shard GEMMs, the all-reduce's add done locally), so the state each rank holds afterwards for its
// own range is what --tp 2 would have left -- except that the other rank's half of it sits in our complement: the hand-off at
// the end ships it over. A warm call (pos > 0) first ships the other direction, so the complement continues from the
// decoded state.
std::vector<float> Qwen4MoeModel::PrefillHybrid(const std::vector<int32_t>& token_ids) {
  SyncDflashInject();
  if (hybrid_ == nullptr) Fail("PrefillHybrid: the model was loaded without hybrid_split");
  if (token_ids.empty()) Fail("PrefillHybrid: token_ids is empty");
  if (capture_active_ || mrope_active_ || !mrope_block_images_.empty() || MtpEnabled() || stages_.size() != 1) {
    Fail("PrefillHybrid: text-only prefill without capture or MTP");
  }
  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;
  Qwen4MoeHybridShared& sh = *hybrid_;
  Qwen4MoeStage& st = *stages_.front();
  core::TpComm* const comm = opt_.tp_comm;
  const int rank = opt_.tp_rank;
  const int64_t k = opt_.hybrid_split, L = st.EndLayer();
  const int64_t my_lo = rank == 0 ? 0 : k, my_hi = rank == 0 ? k : L;
  const int64_t peer_lo = rank == 0 ? k : 0, peer_hi = rank == 0 ? L : k;
  const int64_t total = static_cast<int64_t>(token_ids.size());
  const int64_t p0 = pos_;
  if (p0 + total > opt_.max_ctx) Fail("position " + std::to_string(p0 + total) + " exceeds max_ctx " + std::to_string(opt_.max_ctx));
  const bool tapping = dflash_ && dflash_injection_;
  if (tapping) tap_min_pos_ = std::max<int64_t>(p0, p0 + total - tap_ring_);
  struct TapGuard {
    int64_t* v;
    ~TapGuard() { *v = 0; }
  } tap_guard{&tap_min_pos_};
  const int64_t R = hybrid_chunk_rows_;
  const int64_t wide = cfg_.hc_count * cfg_.hidden_size;

  // the blob of layers [lo, hi) at `pos`: `complement` selects the shard (see Qwen4MoeStage::ExportLayerState)
  const auto export_range = [&](int64_t lo, int64_t hi, bool complement, int64_t pos) {
    std::vector<uint8_t>& blob = sh.Blob(rank);
    size_t n = 0;
    for (int64_t l = lo; l < hi; ++l) n += st.LayerStateBytes(l, pos);
    blob.resize(n);
    size_t off = 0;
    for (int64_t l = lo; l < hi; ++l) {
      st.ExportLayerState(l, complement, pos, blob.data() + off);
      off += st.LayerStateBytes(l, pos);
      sh.Beat(rank);
    }
  };
  const auto import_range = [&](int64_t lo, int64_t hi, bool complement, int64_t pos) {
    const std::vector<uint8_t>& blob = sh.Blob(1 - rank);
    size_t off = 0;
    for (int64_t l = lo; l < hi; ++l) {
      const size_t n = st.LayerStateBytes(l, pos);
      if (off + n > blob.size()) Fail("PrefillHybrid: the other rank's state blob is short");
      st.ImportLayerState(l, complement, pos, blob.data() + off);
      off += n;
      sh.Beat(rank);
    }
  };

  std::vector<float> logits;
  double handoff_ms = 0;
  try {
    // ---- warm: our complement takes over the other rank's own state of our range ----
    if (p0 > 0) {
      const auto tw = Clock::now();
      export_range(peer_lo, peer_hi, /*complement=*/false, p0);
      sh.Add(Qwen4MoeHybridShared::kWarmPosted);
      sh.WaitAtLeast(Qwen4MoeHybridShared::kWarmPosted, 2, rank, comm);
      import_range(my_lo, my_hi, /*complement=*/true, p0);
      sh.Add(Qwen4MoeHybridShared::kWarmDone);
      sh.WaitAtLeast(Qwen4MoeHybridShared::kWarmDone, 2, rank, comm);  // our blob is free again
      handoff_ms += MsSince(tw);
    }

    // ---- the chunks ----
    if (rank == 0) ngram_solo_ = true;
    int64_t last_n = 0;
    int64_t c = 0;
    for (int64_t off = 0; off < total; ++c) {
      const int64_t n = std::min<int64_t>(R, total - off);
      const bool last_chunk = off + n == total;
      const int b = static_cast<int>(c & 1);
      Qwen4MoeChunk ch;
      ch.rows = n;
      ch.first_pos = pos_;
      ch.is_prefill = true;
      ch.gdn_prefill_recurrent = gdn_recurrent_;
      ch.tap_row_lo = tapping ? std::clamp<int64_t>(tap_min_pos_ - pos_, 0, n) : n;
      ch.dual = true;
      if (rank == 0) {
        if (!last_chunk && ple_enabled_ && ngram_prefetch_on_) {
          const int64_t next_n = std::min<int64_t>(R, total - off - n);
          const int32_t* next_tokens = token_ids.data() + off + n;
          ngram_next_ = [this, next_tokens, next_n, n] { PrefetchNgram(next_tokens, next_n, pos_ + n); };
        }
        const auto te = Clock::now();
        PrepChunkHost(token_ids.data() + off, n, embed_rows_host_[0].data());
        ch.ple_rows = [this]() { return WaitNgramRows(); };
        st.LoadEmbedding(embed_rows_host_[0].data(), n);
        last_.embed_ms += MsSince(te);
        st.RunLayers(ch);
        DrainNgram();
        ngram_next_ = nullptr;
        sh.WaitAtLeast(Qwen4MoeHybridShared::kConsumed, c - 1, rank, comm);  // slot b's previous chunk (c - 2) is through
        const auto ts = Clock::now();
        st.StoreResidual(sh.Slot(b, static_cast<size_t>(R * wide)), n);
        last_.handoff_ms += MsSince(ts);
        sh.Set(Qwen4MoeHybridShared::kFilled, c + 1);
      } else {
        if (ple_enabled_ && ngram_ids_) {
          // the n-gram history (the ids of later decode steps depend on it); the rows themselves are rank 0's business
          ngram_ids_->Generate(token_ids.data() + off, static_cast<size_t>(n), ngram_ids_host_[0].data());
        }
        sh.WaitAtLeast(Qwen4MoeHybridShared::kFilled, c + 1, rank, comm);
        const auto tl = Clock::now();
        st.LoadResidual(sh.Slot(b, static_cast<size_t>(R * wide)), n);
        last_.handoff_ms += MsSince(tl);
        st.RunLayers(ch);  // synchronizes: slot b may be refilled
        sh.Set(Qwen4MoeHybridShared::kConsumed, c + 1);
        if (last_chunk) {
          st.StoreResidual(sh.Tail(static_cast<size_t>(R * wide)), n);
          sh.Set(Qwen4MoeHybridShared::kLastRow, n);
        }
      }
      last_.stage_ms[rank] += st.LastRunMs();
      last_.ple_wait_ms += st.LastPleWaitMs();
      sh.Beat(rank);
      NoteTokens(token_ids.data() + off, n, pos_);
      pos_ += n;
      off += n;
      last_n = n;
      last_.rows = n;
      ++last_.chunks;
    }
    ngram_solo_ = false;

    // ---- the head: the ordinary collective one, over the last row ----
    sh.WaitAtLeast(Qwen4MoeHybridShared::kLastRow, 1, rank, comm);
    const auto th = Clock::now();
    st.LoadResidual(sh.Tail(static_cast<size_t>(R * wide)) + (last_n - 1) * wide, 1);
    const Qwen4MoeHeadRequest req{Qwen4MoeHeadRequest::Kind::kLogits, 0.0f};
    logits = st.Head(1, req).logits;
    last_.head_ms += MsSince(th);

    // ---- hand-off: the other rank's half of our range goes to the other rank's own layers ----
    const auto tx = Clock::now();
    export_range(my_lo, my_hi, /*complement=*/true, pos_);
    if (tapping) sh.tap_host[rank] = tap_host_.data();
    if (rank == 0) sh.leader_ngram_serial = ngram_serial_;
    sh.Add(Qwen4MoeHybridShared::kStatePosted);
    sh.WaitAtLeast(Qwen4MoeHybridShared::kStatePosted, 2, rank, comm);
    import_range(peer_lo, peer_hi, /*complement=*/false, pos_);
    if (tapping && sh.tap_host[1 - rank] != nullptr) {
      // copy the peer's tapped layers (only the last min(total, tap_ring_) rows) into our tap ring
      const int64_t hidden = cfg_.hidden_size;
      const int64_t start = std::max<int64_t>(p0, tap_min_pos_);
      const int64_t count = pos_ - start;
      const uint16_t* peer_tap = sh.tap_host[1 - rank];
      for (int64_t ti = 0; ti < n_taps_; ++ti) {
        const int64_t tl = tap_layers_[static_cast<size_t>(ti)];
        if (tl < peer_lo || tl >= peer_hi) continue;
        for (int64_t t = 0; t < count; ++t) {
          const int64_t slot = (start + t) % tap_ring_;
          const size_t off_e = static_cast<size_t>((ti * tap_ring_ + slot) * hidden);
          std::copy_n(peer_tap + off_e, static_cast<size_t>(hidden), tap_host_.data() + off_e);
        }
      }
    }
    if (ngram_follower_ && ngram_share_) {
      ngram_serial_ = sh.leader_ngram_serial;  // rank 0 took the n-gram path once per chunk; we did not
      ngram_share_->Consumed(ngram_serial_);   // its buffers carry those serials
    }
    sh.Add(Qwen4MoeHybridShared::kStateDone);
    sh.WaitAtLeast(Qwen4MoeHybridShared::kStateDone, 2, rank, comm);
    if (tapping) InjectCaptured(total, p0, tap_min_pos_);
    handoff_ms += MsSince(tx);
  } catch (...) {
    ngram_solo_ = false;
    ngram_next_ = nullptr;
    DrainNgram();
    DropNgramPrefetch();
    sh.Fail();
    throw;
  }
  last_.handoff_ms += handoff_ms;
  at_prefill_end_ = true;
  last_.total_ms = MsSince(t0);
  if (std::getenv("R4DX_Q4_HYBRID_TRACE") != nullptr) {
    std::fprintf(stderr, "[r4dx::q4::hybrid] rank %d: %lld rows, %lld chunks, stage %.1f ms, handoff %.1f ms (state %.1f), head %.1f, total %.1f ms\n",
                 rank, static_cast<long long>(total), static_cast<long long>(last_.chunks), last_.stage_ms[rank], last_.handoff_ms,
                 handoff_ms, last_.head_ms, last_.total_ms);
  }
  return logits;
}

std::vector<float> Qwen4MoeModel::DecodeStep(int32_t token_id) {
  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;
  HeadOut out;
  const Qwen4MoeHeadRequest req{Qwen4MoeHeadRequest::Kind::kLogits, 0.0f};
  const int64_t p0 = pos_;
  RunChunk(&token_id, 1, /*is_prefill=*/false, &req, &out);
  InjectCaptured(1, p0);
  last_.total_ms = MsSince(t0);
  ProfileDecodeStep();
  return std::move(out.logits);
}

int32_t Qwen4MoeModel::DecodeStepGreedy(int32_t token_id) {
  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;
  HeadOut out;
  const Qwen4MoeHeadRequest req{Qwen4MoeHeadRequest::Kind::kArgmax, 0.0f};
  const int64_t p0 = pos_;
  RunChunk(&token_id, 1, /*is_prefill=*/false, &req, &out);
  InjectCaptured(1, p0);
  last_.total_ms = MsSince(t0);
  ProfileDecodeStep();
  return out.token;
}

int32_t Qwen4MoeModel::DecodeStepSampled(int32_t token_id, const kernels::SampleParams& params, std::mt19937_64& rng) {
  // Model::DecodeStepSampled's contract: a greedy request keeps the greedy path and draws nothing; a degenerate
  // temperature takes the full-logits path; otherwise ONE draw, the device row summary, and the row-granular fallback.
  if (params.temperature <= 0.0f) return DecodeStepGreedy(token_id);
  const float inv_t = SummaryInvTemperature(params);
  const int64_t vocab = cfg_.vocab_size;
  if (inv_t == 0.0f) {
    const std::vector<float> logits = DecodeStep(token_id);
    return kernels::SampleCanonical(logits.data(), vocab, params, kernels::DrawUniform01(rng));
  }
  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;
  HeadOut out;
  const Qwen4MoeHeadRequest req{Qwen4MoeHeadRequest::Kind::kSummary, inv_t};
  const int64_t p0 = pos_;
  RunChunk(&token_id, 1, /*is_prefill=*/false, &req, &out);
  InjectCaptured(1, p0);
  last_.total_ms = MsSince(t0);
  ProfileDecodeStep();
  const double u = kernels::DrawUniform01(rng);
  const kernels::SummarySampleResult r = kernels::SampleFromSummary(out.summary, params, u);
  if (r.resolved) return r.token;
  ++sampled_fallback_rows_;
  const std::vector<float> row = stages_.back()->LastLogitsRow();  // this step's own fp32 row, no second lm_head pass
  return kernels::SampleCanonical(row.data(), vocab, params, u);
}

std::vector<int32_t> Qwen4MoeModel::DecodeStepMtpGreedy(int32_t token_id, int64_t k) {
  return DecodeStepMtpImpl(token_id, k, /*params=*/nullptr, /*rng=*/nullptr);
}

std::vector<int32_t> Qwen4MoeModel::DecodeStepMtpSampled(int32_t token_id, int64_t k,
                                                          const kernels::SampleParams& params, std::mt19937_64& rng) {
  if (params.temperature <= 0.0f) return DecodeStepMtpImpl(token_id, k, /*params=*/nullptr, /*rng=*/nullptr);
  return DecodeStepMtpImpl(token_id, k, &params, &rng);
}

std::vector<int32_t> Qwen4MoeModel::DecodeStepMtpImpl(int32_t token_id, int64_t k,
                                                      const kernels::SampleParams* params, std::mt19937_64* rng) {
  if (!MtpEnabled()) Fail("DecodeStepMtp: MTP is not enabled on this model");
  if (k < 0 || k > mtp_draft_k_) {
    Fail("DecodeStepMtp: k must be in [0, " + std::to_string(mtp_draft_k_) + "], got " + std::to_string(k));
  }
  if (pos_ < 1) Fail("DecodeStepMtp: Prefill must run before DecodeStepMtp");
  if (pos_ + 1 > opt_.max_ctx) {
    Fail("DecodeStepMtp: position " + std::to_string(pos_ + 1) + " exceeds max_ctx " + std::to_string(opt_.max_ctx));
  }
  k = std::min<int64_t>(k, opt_.max_ctx - pos_ - 1);
  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;

  const auto t_draft0 = Clock::now();
  std::vector<int32_t> drafts;
  if (k > 0) {
    drafts = stages_.back()->MtpDraft(pos_ - 1, k, token_id, containers_.front()->EmbedTokensHost(), cfg_.vocab_size,
                                      mrope_delta_);
  } else {
    const int64_t hidden = cfg_.hidden_size;
    if (token_id < 0 || token_id >= cfg_.vocab_size) {
      throw std::out_of_range("Qwen4MoeModel: token id " + std::to_string(token_id) + " is outside [0, " +
                              std::to_string(cfg_.vocab_size) + ")");
    }
    std::copy_n(containers_.front()->EmbedTokensHost() + static_cast<int64_t>(token_id) * hidden, hidden,
                embed_rows_host_[0].data());
    std::vector<int32_t> r_seed;
    if (mrope_active_) RopeRowsHost(pos_ - 1, 1, &r_seed);
    stages_.back()->MtpPrimeKv(pos_ - 1, 0, 1, embed_rows_host_[0].data(), /*from_seed=*/true, /*staging_offset=*/0,
                               r_seed.empty() ? nullptr : r_seed.data());
  }
  const double draft_ms = MsSince(t_draft0);

  std::vector<int32_t> candidates;
  candidates.reserve(drafts.size() + 1);
  candidates.push_back(token_id);
  candidates.insert(candidates.end(), drafts.begin(), drafts.end());
  const int64_t T = static_cast<int64_t>(candidates.size());

  qwen4moe::NgramIds::State verify_ngram_pre;
  if (ple_enabled_) verify_ngram_pre = ngram_ids_->Snapshot();

  const auto t_verify0 = Clock::now();
  RunChunk(candidates.data(), T, /*is_prefill=*/false, nullptr, nullptr, nullptr, /*verify=*/true);
  const double verify_ms = MsSince(t_verify0);

  const auto t_head0 = Clock::now();
  const bool sampled = (params != nullptr && params->temperature > 0.0f);
  const float inv_t = sampled ? SummaryInvTemperature(*params) : 0.0f;
  const bool use_summaries = sampled && inv_t > 0.0f;
  std::vector<int32_t> preds;
  std::vector<kernels::RowSummary> summaries;
  if (use_summaries) {
    summaries = stages_.back()->HeadRowsSummary(T, inv_t);
  } else {
    preds = stages_.back()->HeadRows(T);
  }
  const double head_ms = MsSince(t_head0);

  const int64_t vocab = cfg_.vocab_size;
  const int64_t m = static_cast<int64_t>(drafts.size());
  std::vector<int32_t> round;
  round.reserve(static_cast<size_t>(T));
  int64_t i = 0;
  for (;; ++i) {
    int32_t tok = -1;
    if (!sampled) {
      tok = preds[static_cast<size_t>(i)];
    } else if (use_summaries) {
      const double u = kernels::DrawUniform01(*rng);
      const kernels::SummarySampleResult r = kernels::SampleFromSummary(summaries[static_cast<size_t>(i)], *params, u);
      if (r.resolved) {
        tok = r.token;
      } else {
        ++sampled_fallback_rows_;
        const std::vector<float> row = stages_.back()->LastHeadRowsLogitsRow(i);
        tok = kernels::SampleCanonical(row.data(), vocab, *params, u);
      }
    } else {
      const std::vector<float> row = stages_.back()->LastHeadRowsLogitsRow(i);
      tok = kernels::SampleCanonical(row.data(), vocab, *params, kernels::DrawUniform01(*rng));
    }
    round.push_back(tok);
    if (i < m && tok == drafts[static_cast<size_t>(i)]) continue;
    break;
  }
  const int64_t num_accepted = i;
  const int64_t num_committed = num_accepted + 1;

  const auto t_commit0 = Clock::now();
  for (auto& st : stages_) st->CommitVerified(num_committed, pos_);
  if (ple_enabled_) {
    ngram_ids_->Restore(verify_ngram_pre);
    std::vector<int64_t> ngram_tmp(static_cast<size_t>(num_committed * qwen4moe::NgramIds::kHeads));
    ngram_ids_->Generate(candidates.data(), static_cast<size_t>(num_committed), ngram_tmp.data());
  }
  Qwen4MoeStage& last = *stages_.back();
  last.MtpTruncate(pos_);
  if (num_accepted > 0) {
    std::vector<int32_t> r_acc;
    if (mrope_active_) RopeRowsHost(pos_, num_accepted, &r_acc);
    last.MtpPrimeKv(pos_, 0, num_accepted, embed_rows_host_[0].data() + cfg_.hidden_size, /*from_seed=*/false,
                    /*staging_offset=*/0, r_acc.empty() ? nullptr : r_acc.data());
  }
  last.SaveMtpSeed(num_accepted);
  // No stream sync: the commit's GPU work is stream-ordered before the next round, and MtpPrimeKv's staging is guarded
  // by its own event (Qwen4MoeStage::MtpPrimeKv); the next draft step's argmax synchronizes anyway.
  const double commit_ms = MsSince(t_commit0);
  NoteTokens(candidates.data(), num_committed, pos_);
  pos_ += num_committed;
  at_prefill_end_ = false;
  last_.total_ms = MsSince(t0);
  if (profile_) {
    ++mtp_rounds_;
    mtp_committed_ += num_committed;
    mtp_draft_ms_ += draft_ms;
    mtp_verify_ms_ += verify_ms;
    for (size_t s = 0; s < stages_.size(); ++s) {
      mtp_verify_gpu_ms_[std::min<size_t>(s, 1)] += stages_[s]->LastGpuMs();
    }
    mtp_head_ms_ += head_ms;
    mtp_commit_ms_ += commit_ms;
    mtp_total_ms_ += last_.total_ms;
  }
  return round;
}

// ---- DFlash2 ---------------------------------------------------------------------------------------------------------

int64_t Qwen4MoeModel::DflashInjectedCount() const {
  if (!dflash_) Fail("DflashInjectedCount: no drafter is loaded");
  return dflash_->InjectedCount();
}

void Qwen4MoeModel::SyncDflashInject() {
  if (!dflash_inject_pending_) return;
  if (dflash_stream_ && !stages_.empty()) {
    Qwen4MoeDeviceScope dev(stages_.back()->Device());
    dflash_stream_->Synchronize();
  }
  dflash_inject_pending_ = false;
}

void Qwen4MoeModel::SetDflashInjectionEnabled(bool enabled) {
  if (enabled && !dflash_) Fail("SetDflashInjectionEnabled(true): no drafter is loaded");
  SyncDflashInject();
  dflash_injection_ = enabled;
  // No drafter feeding: the stages stop tapping too (a few small D2H copies per step a plain decode step can do without).
  if (dflash_) {
    for (auto& st : stages_) {
      if (!st->HasTaps()) continue;
      if (tap_on_device_) {
        st->SetTapDestDev(enabled ? tap_dev_.data() : nullptr);
      } else {
        st->SetTapDest(enabled ? tap_host_.data() : nullptr);
      }
    }
  }
}

// The tapped rows of positions [start_pos + skip, start_pos + rows) are in the tap ring (slot = position % tap_ring_), one
// [hidden] vector per tap: gather them into drafter feature rows [tap 0 | tap 1 | ...] and inject, <= 64 rows per call
// (DflashDraftOptions::max_inject_rows).
void Qwen4MoeModel::InjectCaptured(int64_t rows, int64_t start_pos, int64_t min_pos, bool sync_after, bool stage_synced) {
  if (!dflash_ || !dflash_injection_ || rows <= 0) return;
  const int64_t skip = std::clamp<int64_t>(min_pos - start_pos, 0, rows);
  if (skip >= rows) return;
  if (rows - skip > tap_ring_) Fail("InjectCaptured: " + std::to_string(rows - skip) + " rows exceed the tap ring (" + std::to_string(tap_ring_) + ")");
  const int64_t hidden = cfg_.hidden_size;
  Qwen4MoeDeviceScope dev(stages_.back()->Device());
  core::Stream& s = *dflash_stream_;
  SyncDflashInject();
  if (tap_on_device_) {
    if (!stage_synced && dflash_tap_ev_ != nullptr) {
      R4DX_HIP_CHECK(hipEventRecord(dflash_tap_ev_, stages_.front()->Stream()));
      R4DX_HIP_CHECK(hipStreamWaitEvent(s.get(), dflash_tap_ev_, 0));
    }
    for (int64_t r0 = skip; r0 < rows; r0 += 64) {
      const int64_t n = std::min<int64_t>(64, rows - r0);
      const int rc = q4x_tap_ring_gather_bf16(tap_dev_.data(), dflash_feat_dev_.data(), n_taps_, tap_ring_,
                                              static_cast<int>(hidden), start_pos + r0, n, s.get());
      if (rc != 0) Fail("InjectCaptured: q4x_tap_ring_gather_bf16 failed (" + std::to_string(rc) + ")");
      dflash_->InjectFeatures(s, dflash_arena_, dflash_feat_dev_.data(), n, start_pos + r0);
      if (r0 + 64 < rows || sync_after) {
        s.Synchronize();
        dflash_inject_pending_ = false;
      } else {
        dflash_inject_pending_ = true;
      }
    }
    dflash_arena_.Reset();
    return;
  }
  if (!stage_synced) {
    for (auto& st : stages_) st->SyncStream();  // the taps' D2H copies are enqueued on the stages' streams
  }
  for (int64_t r0 = skip; r0 < rows; r0 += 64) {
    const int64_t n = std::min<int64_t>(64, rows - r0);
    for (int64_t t = 0; t < n; ++t) {
      const int64_t slot = (start_pos + r0 + t) % tap_ring_;
      for (int64_t k = 0; k < n_taps_; ++k) {
        std::copy_n(tap_host_.data() + (k * tap_ring_ + slot) * hidden, hidden, feat_stage_host_.data() + t * feat_cols_ + k * hidden);
      }
    }
    R4DX_HIP_CHECK(hipMemcpyAsync(dflash_feat_dev_.data(), feat_stage_host_.data(), static_cast<size_t>(n * feat_cols_) * sizeof(uint16_t),
                                  hipMemcpyHostToDevice, s.get()));
    dflash_->InjectFeatures(s, dflash_arena_, dflash_feat_dev_.data(), n, start_pos + r0);
    if (r0 + 64 < rows || sync_after) {
      s.Synchronize();  // InjectFeatures stages its rope positions in ONE pinned array
      dflash_inject_pending_ = false;
    } else {
      dflash_inject_pending_ = true;
    }
  }
  dflash_arena_.Reset();
}

void Qwen4MoeModel::NoteTokens(const int32_t* tokens, int64_t n, int64_t at) {
  if (LookupMax() <= 0 || tokens == nullptr || n <= 0) return;
  if (at > static_cast<int64_t>(lookup_hist_.size())) {  // positions we never saw: no reliable history until Reset
    lookup_hist_.clear();
    return;
  }
  lookup_hist_.resize(static_cast<size_t>(at));
  lookup_hist_.insert(lookup_hist_.end(), tokens, tokens + n);
}

std::vector<int32_t> Qwen4MoeModel::DecodeStepDflashGreedy(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                           int64_t* walk_len_out) {
  return DecodeStepDflashImpl(token_id, k, p_min, n_min, walk_len_out, /*params=*/nullptr, /*rng=*/nullptr);
}

// temperature > 0: sample-and-match, exactly as DecodeStepMtpImpl -- row i of the verify window is sampled with one uniform
// draw and the round continues while the sample equals draft i. One draw per emitted token, so for a fixed seed the emitted
// sequence is the plain sampled decode's (the drafts only decide how many rows one forward covers).
std::vector<int32_t> Qwen4MoeModel::DecodeStepDflashSampled(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                            const kernels::SampleParams& params, std::mt19937_64& rng,
                                                            int64_t* walk_len_out) {
  if (params.temperature <= 0.0f) return DecodeStepDflashImpl(token_id, k, p_min, n_min, walk_len_out, nullptr, nullptr);
  return DecodeStepDflashImpl(token_id, k, p_min, n_min, walk_len_out, &params, &rng);
}

std::vector<int32_t> Qwen4MoeModel::DecodeStepDflashImpl(int32_t token_id, int64_t k, float p_min, int64_t n_min,
                                                         int64_t* walk_len_out, const kernels::SampleParams* params,
                                                         std::mt19937_64* rng) {
  if (!dflash_) Fail("DecodeStepDflashGreedy: no drafter is loaded (Qwen4MoeModelOptions::dflash_container)");
  if (k < 0 || k > dflash_k_) Fail("DecodeStepDflashGreedy: k must be in [0, " + std::to_string(dflash_k_) + "]");
  if (!dflash_injection_) {
    Fail("DecodeStepDflashGreedy: drafter injection is disabled (SetDflashInjectionEnabled(false)); its ring frontier lags the position");
  }
  if (dflash_->InjectedCount() != pos_) {
    Fail("DecodeStepDflashGreedy: drafter frontier (" + std::to_string(dflash_->InjectedCount()) + ") != position (" +
         std::to_string(pos_) + ")");
  }
  if (pos_ < 1) Fail("DecodeStepDflashGreedy: Prefill must run first");
  if (pos_ + 1 > opt_.max_ctx) Fail("DecodeStepDflashGreedy: position " + std::to_string(pos_ + 1) + " exceeds max_ctx");
  k = std::min<int64_t>(k, opt_.max_ctx - pos_ - 1);  // the window is k + 1 rows; k = 0 still verifies the anchor
  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;

  // ---- draft ----
  DflashDraftResult draft;
  {
    Qwen4MoeDeviceScope dev(stages_.back()->Device());
    const uint16_t* table = containers_.front()->EmbedTokensHost();
    const int64_t hidden = cfg_.hidden_size, vocab = cfg_.vocab_size;
    uint16_t* staging_host = dflash_embed_host_.data();
    void* staging_dev = dflash_embed_host_dev_;
    const DflashEmbeddingProvider embed = [table, hidden, vocab, staging_host, staging_dev](
                                              core::Stream& stream, const int32_t* ids_host, const int32_t*,
                                              int64_t n, uint16_t* out_dev) {
      for (int64_t i = 0; i < n; ++i) {
        const int32_t id = ids_host[i];
        if (id < 0 || id >= vocab) throw std::out_of_range("Qwen4MoeModel: drafter token id " + std::to_string(id) + " is outside the vocabulary");
        std::copy_n(table + static_cast<int64_t>(id) * hidden, hidden, staging_host + i * hidden);
      }
      if (staging_dev != nullptr) {
        r4dx_copy_bf16(reinterpret_cast<int64_t>(staging_dev), reinterpret_cast<int64_t>(out_dev), n * hidden,
                       reinterpret_cast<int64_t>(stream.get()));
      } else {
        R4DX_HIP_CHECK(hipMemcpyAsync(out_dev, staging_host, static_cast<size_t>(n * hidden) * sizeof(uint16_t),
                                      hipMemcpyHostToDevice, stream.get()));
      }
    };
    const DflashLmHeadProvider lm_head = MakeLmHeadProviderFromLinear(&containers_.back()->LmHead());
    draft = dflash_->DraftRound(*dflash_stream_, dflash_arena_, token_id, k, p_min, n_min, embed, lm_head);
    dflash_inject_pending_ = false;  // DraftRound synchronized *dflash_stream_
    dflash_arena_.Reset();
  }
  // R4DX_Q4_LOOKUP_MAX: the continuation of the latest earlier occurrence of the context's last tokens replaces the DFlash
  // drafts when it extends them (they are its prefix) or the match is >= LookupTrust() tokens long.
  bool lookup_used = false;
  if (LookupMax() > 0 && static_cast<int64_t>(lookup_hist_.size()) == pos_) {
    const int64_t cap = std::min<int64_t>(LookupMax(), opt_.max_ctx - pos_ - 1);
    if (cap > static_cast<int64_t>(draft.tokens.size())) {
      lookup_hist_.push_back(token_id);  // the anchor ends the searched sequence (popped below)
      int match = 0;
      std::vector<int32_t> look = LookupContinuation(lookup_hist_, static_cast<int>(cap), &match);
      lookup_hist_.pop_back();
      if (!look.empty()) {
        const size_t d = draft.tokens.size();
        const bool extends = look.size() > d && std::equal(draft.tokens.begin(), draft.tokens.end(), look.begin());
        if (extends || match >= LookupTrust()) {
          draft.tokens = std::move(look);
          lookup_used = true;
        }
      }
    }
  }
  const double draft_ms = MsSince(t0);
  if (walk_len_out != nullptr) *walk_len_out = draft.walk_len;
  last_drafts_ = draft.tokens;

  std::vector<int32_t> cands;
  cands.reserve(draft.tokens.size() + 1);
  cands.push_back(token_id);
  cands.insert(cands.end(), draft.tokens.begin(), draft.tokens.end());
  const int64_t T = static_cast<int64_t>(cands.size());

  // ---- verify: the MTP verify window (stages keep the GDN window state and the PLE conv state of every row) ----
  qwen4moe::NgramIds::State verify_ngram_pre;
  if (ple_enabled_) verify_ngram_pre = ngram_ids_->Snapshot();
  const auto t_verify0 = Clock::now();
  RunChunk(cands.data(), T, /*is_prefill=*/false, nullptr, nullptr, nullptr, /*verify=*/true);
  const bool sampled = (params != nullptr && params->temperature > 0.0f);
  const float inv_t = sampled ? SummaryInvTemperature(*params) : 0.0f;
  const bool use_summaries = sampled && inv_t > 0.0f;
  std::vector<int32_t> argmax;
  std::vector<kernels::RowSummary> summaries;
  if (use_summaries) {
    summaries = stages_.back()->HeadRowsSummary(T, inv_t);
  } else if (!sampled) {
    argmax = stages_.back()->HeadRows(T);
  } else {
    (void)stages_.back()->HeadRows(T);  // fills the rows' fp32 logits for LastHeadRowsLogitsRow
  }
  const double verify_ms = MsSince(t_verify0);

  // Acceptance: row i's token (argmax, or one sample) is emitted; draft i (cands[i + 1]) is confirmed iff it equals that token.
  const int64_t vocab = cfg_.vocab_size;
  const int64_t m = static_cast<int64_t>(draft.tokens.size());
  std::vector<int32_t> result;
  result.reserve(static_cast<size_t>(T));
  int64_t accepted = 0;
  for (;; ++accepted) {
    int32_t tok = -1;
    if (!sampled) {
      tok = argmax[static_cast<size_t>(accepted)];
    } else if (use_summaries) {
      const double u = kernels::DrawUniform01(*rng);
      const kernels::SummarySampleResult r = kernels::SampleFromSummary(summaries[static_cast<size_t>(accepted)], *params, u);
      if (r.resolved) {
        tok = r.token;
      } else {
        ++sampled_fallback_rows_;
        const std::vector<float> row = stages_.back()->LastHeadRowsLogitsRow(accepted);
        tok = kernels::SampleCanonical(row.data(), vocab, *params, u);
      }
    } else {
      const std::vector<float> row = stages_.back()->LastHeadRowsLogitsRow(accepted);
      tok = kernels::SampleCanonical(row.data(), vocab, *params, kernels::DrawUniform01(*rng));
    }
    result.push_back(tok);
    if (accepted < m && tok == draft.tokens[static_cast<size_t>(accepted)]) continue;
    break;
  }
  const int64_t committed = accepted + 1;  // the anchor + the accepted drafts

  // The committed rows' own taps (rows 0 .. committed-1 of the window) go into the drafter's ring at its frontier, THEN the model
  // commits. HeadRows/HeadRowsSummary already synced stages_.back(), and CommitVerified's stream work overlaps with
  // InjectFeatures + the next DraftRound on *dflash_stream_ (no redundant host syncs).
  const auto t_inj0 = Clock::now();
  InjectCaptured(committed, pos_, /*min_pos=*/0, /*sync_after=*/false, /*stage_synced=*/stages_.size() == 1);
  const double inject_ms = MsSince(t_inj0);
  const auto t_commit0 = Clock::now();
  for (auto& st : stages_) st->CommitVerified(committed, pos_);
  if (ple_enabled_) {
    ngram_ids_->Restore(verify_ngram_pre);
    std::vector<int64_t> ngram_tmp(static_cast<size_t>(committed * qwen4moe::NgramIds::kHeads));
    ngram_ids_->Generate(cands.data(), static_cast<size_t>(committed), ngram_tmp.data());
  }
  const double commit_ms = MsSince(t_commit0);
  NoteTokens(cands.data(), committed, pos_);
  if (lookup_used) ++lookup_rounds_;
  pos_ += committed;
  last_.total_ms = MsSince(t0);

  DflashStats& st = dflash_stats_;
  ++st.rounds;
  st.tokens += committed;
  st.drafted += static_cast<int64_t>(draft.tokens.size());
  st.accepted += accepted;
  st.total_ms += last_.total_ms;
  st.draft_ms += draft_ms;
  st.verify_ms += verify_ms;
  st.inject_ms += inject_ms;
  st.commit_ms += commit_ms;
  if (T < 16) {
    ++st.win_rounds[T];
    st.win_verify_ms[T] += verify_ms;
  }
  return result;
}

std::string Qwen4MoeModel::DflashStatsLine() const {
  const DflashStats& r = dflash_stats_;
  if (r.rounds == 0) return "";
  const double n = static_cast<double>(r.rounds);
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "dflash rounds: %lld, %.2f tokens/round, drafts accepted %lld/%lld (%.1f%%); per round %.1f ms = draft %.1f + verify %.1f + inject %.1f + commit %.1f",
                static_cast<long long>(r.rounds), static_cast<double>(r.tokens) / n, static_cast<long long>(r.accepted),
                static_cast<long long>(r.drafted), r.drafted > 0 ? 100.0 * static_cast<double>(r.accepted) / static_cast<double>(r.drafted) : 0.0,
                r.total_ms / n, r.draft_ms / n, r.verify_ms / n, r.inject_ms / n, r.commit_ms / n);
  std::string s = buf;
  if (LookupMax() > 0) s += "; lookup rounds " + std::to_string(lookup_rounds_);
  return s;
}

// ---- vision -----------------------------------------------------------------------------------------------------------

void Qwen4MoeModel::EncodeImages(const float* pixel_values, int64_t total_patches, const std::vector<vision::GridThw>& grids,
                                 std::vector<uint16_t>* rows, vision::VisionEncodeStats* stats) {
  if (!vision_) {
    throw std::runtime_error("Qwen4MoeModel::EncodeImages: no vision tower is loaded here (a container without vision.*, "
                             "--vision off, or a TP rank that does not own the tower)");
  }
  vision_->Encode(pixel_values, total_patches, grids, rows, stats);
}

// Inside the PrefillMultimodal block its own rows; everywhere else sequence index s ropes at s + mrope_delta_ on every axis.
void Qwen4MoeModel::RopeRowsHost(int64_t start, int64_t rows, std::vector<int32_t>* out3) const {
  out3->assign(static_cast<size_t>(3 * rows), 0);
  const int64_t n_block = static_cast<int64_t>(mrope_block_.size() / 3);
  for (int64_t t = 0; t < rows; ++t) {
    const int64_t s = start + t;
    const int64_t in_block = s - mrope_block_base_;
    for (int axis = 0; axis < 3; ++axis) {
      (*out3)[static_cast<size_t>(axis * rows + t)] =
          (n_block > 0 && in_block >= 0 && in_block < n_block)
              ? mrope_block_[static_cast<size_t>(axis * n_block + in_block)]
              : static_cast<int32_t>(s + mrope_delta_);
    }
  }
}

const int32_t* Qwen4MoeModel::ChunkRope(int64_t start, int64_t rows, int b) {
  if (!mrope_active_) return nullptr;
  RopeRowsHost(start, rows, &rope_rows_scratch_[b]);
  return rope_rows_scratch_[b].data();
}

void Qwen4MoeModel::SpliceImageRows(int64_t start, int64_t rows, uint16_t* embed_dst) const {
  const int64_t hidden = cfg_.hidden_size;
  for (const ImageSpan& sp : mrope_block_images_) {
    const int64_t s0 = mrope_block_base_ + sp.offset;
    const int64_t lo = std::max(s0, start);
    const int64_t hi = std::min(s0 + sp.tokens, start + rows);
    if (lo >= hi) continue;
    std::copy_n(sp.embeds + (lo - s0) * hidden, (hi - lo) * hidden, embed_dst + (lo - start) * hidden);
  }
}

std::vector<float> Qwen4MoeModel::PrefillMultimodal(const std::vector<int32_t>& token_ids, const std::vector<ImageSpan>& images) {
  if (token_ids.empty()) throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: token_ids is empty");
  if (images.empty()) return Prefill(token_ids);  // ropes through the conversation's delta once an image has been seen
  if (!vision_rows_ok_) {
    throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: image spans supplied but this model has no vision (--vision off "
                             "or a container without vision.*)");
  }
  const int64_t seq_len = static_cast<int64_t>(token_ids.size());
  const int merge = static_cast<int>(VisionMergeSize());
  std::vector<uint8_t> mm_ids(static_cast<size_t>(seq_len), vision::kMmTokenTypeText);
  std::vector<vision::GridThw> grids;
  int64_t prev_end = 0;
  for (const ImageSpan& sp : images) {
    const std::string at = "image span at offset " + std::to_string(sp.offset);
    if (sp.offset < prev_end || sp.tokens <= 0 || sp.offset + sp.tokens > seq_len) {
      throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: spans must be sorted, non-overlapping and inside token_ids; " + at +
                               " tokens " + std::to_string(sp.tokens) + " against " + std::to_string(seq_len) + " tokens");
    }
    if (sp.embeds == nullptr || !sp.embeds_on_host) {
      throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: " + at + " needs HOST rows (the embedding gather is a host gather)");
    }
    if (sp.grid.t != 1) {
      throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: " + at + " has grid t " + std::to_string(sp.grid.t) +
                               " (one span per image / video frame, t == 1)");
    }
    if (sp.grid.MergedTokenCount(merge) != sp.tokens) {
      throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: " + at + " claims " + std::to_string(sp.tokens) +
                               " tokens but its grid merges to " + std::to_string(sp.grid.MergedTokenCount(merge)));
    }
    const int32_t id0 = token_ids[static_cast<size_t>(sp.offset)];
    if (id0 != image_token_id_ && (video_token_id_ < 0 || id0 != video_token_id_)) {
      throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: token " + std::to_string(id0) + " at " + at +
                               " is neither the image (" + std::to_string(image_token_id_) + ") nor the video (" +
                               std::to_string(video_token_id_) + ") placeholder");
    }
    for (int64_t i = sp.offset; i < sp.offset + sp.tokens; ++i) {
      if (token_ids[static_cast<size_t>(i)] != id0) {
        throw std::runtime_error("Qwen4MoeModel::PrefillMultimodal: token at index " + std::to_string(i) + " inside the " + at +
                                 " is not its placeholder id " + std::to_string(id0));
      }
      mm_ids[static_cast<size_t>(i)] = vision::kMmTokenTypeImage;  // a video frame (t == 1) takes the same positions
    }
    grids.push_back(sp.grid);
    prev_end = sp.offset + sp.tokens;
  }
  if (pos_ + seq_len > opt_.max_ctx) {
    Fail("position " + std::to_string(pos_ + seq_len) + " exceeds max_ctx " + std::to_string(opt_.max_ctx));
  }
  const vision::MropePositions mp =
      vision::BuildMropePositionIds(mm_ids, grids, merge, /*seq_start=*/pos_, /*mrope_start=*/pos_ + mrope_delta_);
  const bool was_active = mrope_active_;
  mrope_block_ = mp.position_ids;
  mrope_block_base_ = pos_;
  mrope_block_images_ = images;
  mrope_active_ = true;
  struct BlockGuard {
    Qwen4MoeModel* m;
    bool was_active;
    bool ok = false;
    ~BlockGuard() {
      m->mrope_block_.clear();
      m->mrope_block_images_.clear();
      m->mrope_block_base_ = 0;
      if (!ok) m->mrope_active_ = was_active;
    }
  } guard{this, was_active};
  std::vector<float> logits = Prefill(token_ids);
  mrope_delta_ = mp.mrope_position_delta;
  if (dflash_) dflash_->SetRopeDelta(mrope_delta_);  // the drafter ropes at index + delta
  guard.ok = true;
  return logits;
}

// ---- state ------------------------------------------------------------------------------------------------------------
void Qwen4MoeModel::Reset() {  DrainNgram();
  ngram_next_ = nullptr;
  DropNgramPrefetch();
  ReportDecodeProfile();
  ReportPrefillProfile();
  for (size_t s = 0; s < stages_.size(); ++s) {
    Qwen4MoeDeviceScope dev(stages_[s]->Device());
    // a trellis GEMM that did not complete can leave its split-group tickets non-zero (container.cpp's Reset note)
    containers_[s]->ZeroTrellisTickets(stages_[s]->Stream());
    stages_[s]->Reset();
  }
  if (ngram_ids_) ngram_ids_->Reset();
  // ngram_serial_ / ngram_buf_serial_ stay monotonic across Reset (serial 0 is
  // the never-published initial value; the first real serial is 1), so a rank
  // still blocked in WaitPublished for a pre-Reset serial is satisfied by the
  // post-Reset Publish. See Qwen4MoeNgramShare::Reset.
  if (ngram_share_) ngram_share_->Reset();  // idempotent: both ranks call it inside one command
  pos_ = 0;
  lookup_hist_.clear();
  at_prefill_end_ = false;
  ckpt_pos_ = -1;
  tap_min_pos_ = 0;
  mrope_active_ = false;
  mrope_delta_ = 0;
  mrope_block_.clear();
  mrope_block_images_.clear();
  mrope_block_base_ = 0;
  if (dflash_) {
    SyncDflashInject();
    dflash_->Reset();  // host-only counters: the ring's bytes are overwritten before they are read again
    dflash_->SetRopeDelta(0);
  }
  last_ = Timings{};
}

void Qwen4MoeModel::SaveCheckpoint() {
  if (!prompt_checkpoint_) {
    throw std::runtime_error("Qwen4MoeModel::SaveCheckpoint: this model was loaded without ModelOptions::prompt_checkpoint");
  }
  if (pos_ == 0) throw std::runtime_error("Qwen4MoeModel::SaveCheckpoint: nothing has been fed yet");
  if (!at_prefill_end_) {
    throw std::runtime_error("Qwen4MoeModel::SaveCheckpoint: a decode step has run since the last prefill; checkpoint "
                             "right after Prefill");
  }
  DrainNgram();
  DropNgramPrefetch();
  SyncDflashInject();
  for (auto& st : stages_) st->SaveCheckpoint();
  if (ngram_ids_) ckpt_ngram_ = ngram_ids_->Snapshot();
  ckpt_pos_ = pos_;
  ckpt_mrope_active_ = mrope_active_;
  ckpt_mrope_delta_ = mrope_delta_;
}

void Qwen4MoeModel::RestoreCheckpoint() {
  if (!prompt_checkpoint_) {
    throw std::runtime_error("Qwen4MoeModel::RestoreCheckpoint: this model was loaded without ModelOptions::prompt_checkpoint");
  }
  if (ckpt_pos_ < 0) throw std::runtime_error("Qwen4MoeModel::RestoreCheckpoint: no checkpoint since Load()/Reset()");
  DrainNgram();
  DropNgramPrefetch();
  SyncDflashInject();
  for (auto& st : stages_) st->RestoreCheckpoint(ckpt_pos_);
  if (ngram_ids_) ngram_ids_->Restore(ckpt_ngram_);
  pos_ = ckpt_pos_;
  if (static_cast<int64_t>(lookup_hist_.size()) > pos_) lookup_hist_.resize(static_cast<size_t>(pos_));
  mrope_active_ = ckpt_mrope_active_;
  mrope_delta_ = ckpt_mrope_delta_;
  if (dflash_) dflash_->SetRopeDelta(mrope_delta_);
  at_prefill_end_ = true;  // the restored state IS a post-prefill state
  if (dflash_ && dflash_->InjectedCount() > pos_) dflash_->Rewind(pos_);
}

void Qwen4MoeModel::SetCapture(Qwen4MoeCaptureFn fn) {
  capture_active_ = static_cast<bool>(fn);
  for (auto& st : stages_) st->SetCapture(fn);
}

std::vector<VramReport> Qwen4MoeModel::Vram() const {
  std::vector<VramReport> out;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  for (size_t s = 0; s < stages_.size(); ++s) {
    VramReport r;
    r.rank = static_cast<int>(s);
    r.device = stages_[s]->Device();
    Qwen4MoeDeviceScope dev(r.device);
    size_t free_b = 0, total_b = 0;
    R4DX_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    r.used_gib = static_cast<double>(total_b - free_b) / kGiB;
    r.free_gib = static_cast<double>(free_b) / kGiB;
    r.total_gib = static_cast<double>(total_b) / kGiB;
    r.buffers_gib = static_cast<double>(core::DeviceBufferBytes(r.device)) / kGiB;
    out.push_back(r);
  }
  return out;
}

// ---- batched decode (docs/qwen4moe-batch.md) -----------------------------------------------------------------------------

int64_t Qwen4MoeModel::BatchBytes() const {
  int64_t b = 0;
  for (const auto& st : stages_) b += st->BatchBytes();
  return b;
}

void Qwen4MoeModel::BatchImport(int slot) {
  if (batch_slots_.Slots() == 0) {
    throw std::runtime_error("Qwen4MoeModel::BatchImport: this model was loaded without Qwen4MoeModelOptions::batch_slots");
  }
  if (slot < 0 || slot >= batch_slots_.Slots()) {
    throw std::invalid_argument("Qwen4MoeModel::BatchImport: slot " + std::to_string(slot) + " outside [0, " +
                                std::to_string(batch_slots_.Slots()) + ")");
  }
  if (pos_ < 1) throw std::runtime_error("Qwen4MoeModel::BatchImport: nothing to import (Prefill first)");
  if (pos_ >= batch_slots_.SlotCtx()) {
    throw std::runtime_error("Qwen4MoeModel::BatchImport: a " + std::to_string(pos_) + "-token sequence leaves no room in a " +
                             std::to_string(batch_slots_.SlotCtx()) + "-token batch slot (raise the batch context)");
  }
  DrainNgram();
  DropNgramPrefetch();
  for (auto& st : stages_) st->BatchImport(slot, pos_);
  if (ngram_ids_) batch_ngram_[static_cast<size_t>(slot)] = ngram_ids_->Snapshot();
  batch_slots_.Activate(slot, pos_, mrope_active_, mrope_active_ ? mrope_delta_ : 0);
}

void Qwen4MoeModel::BatchRelease(int slot) {
  if (batch_slots_.Slots() == 0) {
    throw std::runtime_error("Qwen4MoeModel::BatchRelease: this model was loaded without Qwen4MoeModelOptions::batch_slots");
  }
  batch_slots_.Release(slot);  // host only: the device state is overwritten by the next import
}

std::vector<int32_t> Qwen4MoeModel::DecodeBatch(const std::vector<BatchDecodeRow>& rows) {
  if (batch_slots_.Slots() == 0) {
    throw std::runtime_error("Qwen4MoeModel::DecodeBatch: this model was loaded without Qwen4MoeModelOptions::batch_slots");
  }
  const int T = static_cast<int>(rows.size());
  std::vector<int> slots(static_cast<size_t>(T));
  std::vector<int32_t> tokens(static_cast<size_t>(T));
  for (int r = 0; r < T; ++r) {
    slots[static_cast<size_t>(r)] = rows[static_cast<size_t>(r)].slot;
    tokens[static_cast<size_t>(r)] = rows[static_cast<size_t>(r)].token;
  }
  const std::string why = batch::CheckStep(batch_slots_, slots.data(), T);
  if (!why.empty()) throw std::invalid_argument("Qwen4MoeModel::DecodeBatch: " + why);
  // per row: greedy (no draw), a device row summary (inv_t > 0) or the full-row path (a temperature so small the summary is skipped)
  std::vector<float> inv_t(static_cast<size_t>(T), 0.0f);
  for (int r = 0; r < T; ++r) {
    const BatchDecodeRow& row = rows[static_cast<size_t>(r)];
    if (!(row.params.temperature > 0.0f)) continue;
    if (row.rng == nullptr) throw std::invalid_argument("Qwen4MoeModel::DecodeBatch: a sampled row needs its rng");
    inv_t[static_cast<size_t>(r)] = SummaryInvTemperature(row.params);
  }

  const auto t0 = Clock::now();
  last_ = Timings{};
  at_prefill_end_ = false;
  PrepChunkHost(tokens.data(), T, embed_rows_host_[0].data(), slots.data());
  last_.embed_ms += MsSince(t0);

  std::vector<int64_t> pos(static_cast<size_t>(T)), delta(static_cast<size_t>(T));
  for (int r = 0; r < T; ++r) {
    const batch::SlotState& st = batch_slots_.State(slots[static_cast<size_t>(r)]);
    pos[static_cast<size_t>(r)] = st.pos;
    delta[static_cast<size_t>(r)] = st.mrope ? st.mrope_delta : 0;
  }
  Qwen4MoeBatchRows br;
  br.rows = T;
  br.slots = slots.data();
  br.pos = pos.data();
  br.rope_delta = delta.data();
  Qwen4MoeChunk chunk;
  chunk.rows = T;
  chunk.first_pos = 0;
  chunk.is_prefill = false;
  chunk.batch = &br;
  chunk.ple_rows = [this]() { return WaitNgramRows(); };

  stages_.front()->LoadEmbedding(embed_rows_host_[0].data(), T);
  for (size_t s = 0; s < stages_.size(); ++s) {
    Qwen4MoeStage& st = *stages_[s];
    if (s > 0) {
      const auto th = Clock::now();
      st.LoadResidual(handoff_host_[0].data(), T);
      last_.handoff_ms += MsSince(th);
    }
    st.RunLayers(chunk);
    last_.stage_ms[std::min<size_t>(s, 1)] += st.LastRunMs();
    last_.ple_wait_ms += st.LastPleWaitMs();
    if (s + 1 < stages_.size()) {
      const auto th = Clock::now();
      st.StoreResidual(handoff_host_[0].data(), T);
      last_.handoff_ms += MsSince(th);
    }
  }
  DrainNgram();

  Qwen4MoeStage& last = *stages_.back();
  Qwen4MoeBatchHead head = last.HeadBatch(T, inv_t);
  last_.head_ms += last.LastHeadMs();
  std::vector<int32_t> out = std::move(head.tokens);

  // Sampled rows: exactly one draw each from the row's own rng, in row order. A resolved summary gives the token; otherwise the row's
  // full fp32 logits (this step's, still on the device) go to the canonical sampler with the SAME draw -- DecodeStepSampled's rule.
  const int64_t vocab = cfg_.vocab_size;
  for (int r = 0; r < T; ++r) {
    const BatchDecodeRow& row = rows[static_cast<size_t>(r)];
    if (!(row.params.temperature > 0.0f)) continue;
    const double u = kernels::DrawUniform01(*row.rng);
    if (inv_t[static_cast<size_t>(r)] > 0.0f) {
      const kernels::SummarySampleResult res = kernels::SampleFromSummary(head.summaries[static_cast<size_t>(r)], row.params, u);
      if (res.resolved) {
        out[static_cast<size_t>(r)] = res.token;
        continue;
      }
      ++sampled_fallback_rows_;
    }
    const std::vector<float> full = last.LastHeadRowsLogitsRow(r);
    out[static_cast<size_t>(r)] = kernels::SampleCanonical(full.data(), vocab, row.params, u);
  }

  for (int s : slots) batch_slots_.Advance(s);
  last_.rows = T;
  ++last_.chunks;
  last_.total_ms = MsSince(t0);
  return out;
}

void Qwen4MoeModel::BatchWarmup() {
  const int n = batch_slots_.Slots();
  if (n == 0) return;
  if (batch_slots_.SlotCtx() <= pos_ + 2 * n + 4) {
    std::fprintf(stderr, "[r4dx::model::Qwen4MoeModel] batched decode: batch context %lld is too small to warm up on; the first batched "
                         "steps will pay the first-use costs\n", static_cast<long long>(batch_slots_.SlotCtx()));
    return;
  }
  for (int s = 0; s < n; ++s) BatchImport(s);
  std::vector<BatchDecodeRow> rows;
  for (int count = 1; count <= n; ++count) {  // every row count: each takes its own GEMM tuning entries
    rows.clear();
    for (int s = 0; s < count; ++s) rows.push_back(BatchDecodeRow{s, static_cast<int32_t>(s), kernels::SampleParams{0.0f}, nullptr});
    (void)DecodeBatch(rows);
  }
  kernels::SampleParams sp;
  sp.temperature = 0.8f;
  sp.top_k = 40;
  std::vector<std::mt19937_64> rngs(static_cast<size_t>(n), std::mt19937_64(12345));  // every rank draws the same numbers
  rows.clear();
  for (int s = 0; s < n; ++s) rows.push_back(BatchDecodeRow{s, static_cast<int32_t>(s), sp, &rngs[static_cast<size_t>(s)]});
  (void)DecodeBatch(rows);  // the summary kernels and the sampled merge
  for (int s = 0; s < n; ++s) BatchRelease(s);
}
void Qwen4MoeModel::BatchWarmupFromScratch() {
  if (batch_slots_.Slots() == 0) return;
  Reset();
  std::vector<int32_t> ids(64);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>((static_cast<int64_t>(i) * 7919 + 13) % cfg_.vocab_size);
  (void)Prefill(ids);
  BatchWarmup();
  Reset();
}

void Qwen4MoeModel::TpWarmup() {
  if (!IsTp()) throw std::logic_error("Qwen4MoeModel::TpWarmup: only a tensor-parallel rank (tp_world > 1) warms up");
  if (opt_.max_ctx < WarmupPositions()) {
    throw std::invalid_argument("Qwen4MoeModel::TpWarmup: max_ctx " + std::to_string(opt_.max_ctx) + " < " +
                                std::to_string(WarmupPositions()) + " warm-up positions");
  }
  const auto ids = [&](int64_t n) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) v[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7919 + 13) % cfg_.vocab_size);
    return v;
  };
  Reset();
  (void)Prefill(ids(kChunkRows));  // M = 256 chunk, sliced all-reduces, host-routed MoE shapes
  Reset();
  (void)Prefill(ids(64));
  (void)DecodeStepGreedy(0);
  kernels::SampleParams sp;  // temperature 1: summary path + merge
  std::mt19937_64 rng(0x7e57);
  (void)DecodeStepSampled(1, sp, rng);
  (void)DecodeStep(2);  // full-row gather
  if (BatchSlots() > 0) BatchWarmup();  // docs/qwen4moe-batch.md: every batch row count, the sampled merge
  if (MtpEnabled()) {
    (void)DecodeStepMtpGreedy(3, opt_.mtp_draft_k);
    (void)DecodeStepMtpSampled(4, opt_.mtp_draft_k, sp, rng);
  }
  if (DflashEnabled()) {
    for (int round = 0; round < 3; ++round) (void)DecodeStepDflashGreedy(round, dflash_k_, 0.0f, 0);
  }
  Reset();
}

tp::SubmitBounder::Stats Qwen4MoeModel::TpSubmitStats() const { return stages_.front()->SubmitStats(); }

}  // namespace r4dx::model
