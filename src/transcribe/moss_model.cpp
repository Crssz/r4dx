#include "moss_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "moss_kernels.h"
#include "nlohmann/json.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx/core/error.hpp"
#include "r4dx/kernels/hy_v3_kernels.h"
#include "r4dx/kernels/kernels.h"
#include "r4dx_convert/safetensors_reader.hpp"
#include "utf8_path.hpp"

namespace r4dx::transcribe {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void CheckMossKernel(int rc, const char* name) {
  if (rc != 0) {
    throw std::runtime_error(std::string(name) + " failed with status " + std::to_string(rc));
  }
}

nlohmann::json ReadJsonFileOptional(const fs::path& p) {
  if (!fs::exists(p)) return nlohmann::json::object();
  std::ifstream f(p);
  if (!f) throw std::runtime_error("Failed to open " + PathToUtf8(p));
  nlohmann::json j;
  f >> j;
  return j;
}

r4dx::core::DeviceBuffer<uint16_t> UploadBf16Tensor(
    r4dx_convert::ShardedModel& sm, const std::string& name,
    const std::vector<int64_t>& expected_shape = {}) {
  const auto& meta = sm.Meta(name);
  if (meta.dtype != "BF16") {
    throw std::runtime_error("Expected BF16 tensor for '" + name + "', got " + meta.dtype);
  }
  if (!expected_shape.empty() && meta.shape != expected_shape) {
    throw std::runtime_error("Unexpected shape for '" + name + "'");
  }
  const int64_t elems = meta.ElemCount();
  r4dx::core::DeviceBuffer<uint16_t> buf(static_cast<size_t>(elems));
  const auto* ptr = reinterpret_cast<const uint16_t*>(sm.Data(name));
  buf.CopyFromHost(ptr, static_cast<size_t>(elems));
  return buf;
}

bool IsStructuralPiece(const std::string& s) {
  if (s.empty()) return true;
  for (unsigned char c : s) {
    if (std::isdigit(c)) continue;
    if (c == '[' || c == ']' || c == '.' || c == ':' || c == '\n' || c == '\r' || c == ' ' ||
        c == 'S') {
      continue;
    }
    return false;
  }
  return true;
}

int64_t Ptr(const r4dx::core::DeviceBuffer<uint16_t>& b) {
  return reinterpret_cast<int64_t>(b.data());
}
int64_t PtrU8(const r4dx::core::DeviceBuffer<uint8_t>& b) {
  return reinterpret_cast<int64_t>(b.data());
}
int64_t PtrI32(const r4dx::core::DeviceBuffer<int32_t>& b) {
  return reinterpret_cast<int64_t>(b.data());
}
int64_t PtrF32(const r4dx::core::DeviceBuffer<float>& b) {
  return reinterpret_cast<int64_t>(b.data());
}

template <class Record>
bool CaptureGraph(hipStream_t s, hipGraphExec_t* out_exec, Record&& record) {
  if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) != hipSuccess) return false;
  struct Guard {
    hipStream_t stream;
    bool capturing = true;
    hipGraph_t graph = nullptr;
    ~Guard() {
      if (capturing) {
        hipGraph_t dummy = nullptr;
        (void)hipStreamEndCapture(stream, &dummy);
        if (dummy != nullptr) (void)hipGraphDestroy(dummy);
      }
      if (graph != nullptr) (void)hipGraphDestroy(graph);
    }
  } guard{s};

  record();
  guard.capturing = false;
  if (hipStreamEndCapture(s, &guard.graph) != hipSuccess || guard.graph == nullptr) return false;
  return hipGraphInstantiate(out_exec, guard.graph, nullptr, nullptr, 0) == hipSuccess;
}

}  // namespace

MossModel::~MossModel() {
  InvalidateDecodeGraph();
  for (void*& ev : decode_ev_) {
    if (ev != nullptr) {
      (void)hipEventDestroy(static_cast<hipEvent_t>(ev));
      ev = nullptr;
    }
  }
  if (h_pinned_tok_ != nullptr) {
    (void)hipHostFree(h_pinned_tok_);
    h_pinned_tok_ = nullptr;
  }
}

void MossModel::InvalidateDecodeGraph() {
  if (decode_graph_exec_ != nullptr) {
    (void)hipGraphExecDestroy(static_cast<hipGraphExec_t>(decode_graph_exec_));
    decode_graph_exec_ = nullptr;
  }
  graph_rep_penalty_ = -1.0f;
  graph_freq_penalty_ = -1.0f;
  graph_freq_window_ = -1;
}

std::unique_ptr<MossModel> MossModel::Load(const std::string& model_dir, int device_id) {
  const fs::path model_p = Utf8ToPath(model_dir);
  if (!fs::exists(model_p)) {
    throw std::runtime_error("Model directory does not exist: " + model_dir);
  }

  R4DX_HIP_CHECK(hipSetDevice(device_id));
  auto m = std::unique_ptr<MossModel>(new MossModel());
  m->device_id_ = device_id;
  m->stream_ = r4dx::core::Stream();

  const nlohmann::json cfg_json = ReadJsonFileOptional(model_p / L"config.json");
  if (!cfg_json.empty()) {
    if (cfg_json.contains("model_type") &&
        cfg_json["model_type"].get<std::string>() != "moss_transcribe_diarize") {
      throw std::runtime_error("Unsupported model_type '" +
                               cfg_json["model_type"].get<std::string>() +
                               "' (expected moss_transcribe_diarize)");
    }
    m->cfg_.audio_merge_size = cfg_json.value("audio_merge_size", m->cfg_.audio_merge_size);
    m->cfg_.audio_token_id = cfg_json.value("audio_token_id", m->cfg_.audio_token_id);
    m->cfg_.tie_word_embeddings = cfg_json.value("tie_word_embeddings", m->cfg_.tie_word_embeddings);
    if (cfg_json.contains("audio_config")) {
      const auto& ac = cfg_json["audio_config"];
      m->cfg_.num_mel_bins = ac.value("num_mel_bins", m->cfg_.num_mel_bins);
      m->cfg_.whisper_d_model = ac.value("d_model", m->cfg_.whisper_d_model);
      m->cfg_.whisper_layers = ac.value("encoder_layers", m->cfg_.whisper_layers);
      m->cfg_.whisper_heads = ac.value("encoder_attention_heads", m->cfg_.whisper_heads);
      m->cfg_.whisper_ffn_dim = ac.value("encoder_ffn_dim", m->cfg_.whisper_ffn_dim);
      m->cfg_.max_source_positions = ac.value("max_source_positions", m->cfg_.max_source_positions);
    }
    if (cfg_json.contains("text_config")) {
      const auto& tc = cfg_json["text_config"];
      m->cfg_.hidden_size = tc.value("hidden_size", m->cfg_.hidden_size);
      m->cfg_.intermediate_size = tc.value("intermediate_size", m->cfg_.intermediate_size);
      m->cfg_.num_hidden_layers = tc.value("num_hidden_layers", m->cfg_.num_hidden_layers);
      m->cfg_.num_attention_heads = tc.value("num_attention_heads", m->cfg_.num_attention_heads);
      m->cfg_.num_key_value_heads = tc.value("num_key_value_heads", m->cfg_.num_key_value_heads);
      m->cfg_.head_dim = tc.value("head_dim", m->cfg_.head_dim);
      m->cfg_.vocab_size = tc.value("vocab_size", m->cfg_.vocab_size);
      m->cfg_.rms_norm_eps = tc.value("rms_norm_eps", m->cfg_.rms_norm_eps);
      if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        m->cfg_.rope_theta = tc["rope_parameters"].value("rope_theta", m->cfg_.rope_theta);
      } else {
        m->cfg_.rope_theta = tc.value("rope_theta", m->cfg_.rope_theta);
      }
    }
  }

  const nlohmann::json proc_json = ReadJsonFileOptional(model_p / L"processor_config.json");
  if (!proc_json.empty()) {
    m->cfg_.audio_merge_size = proc_json.value("audio_merge_size", m->cfg_.audio_merge_size);
    m->cfg_.audio_tokens_per_second =
        proc_json.value("audio_tokens_per_second", m->cfg_.audio_tokens_per_second);
    m->cfg_.time_marker_every_seconds =
        proc_json.value("time_marker_every_seconds", m->cfg_.time_marker_every_seconds);
    m->cfg_.enable_time_marker =
        proc_json.value("enable_time_marker", m->cfg_.enable_time_marker);
  }

  if (m->cfg_.num_mel_bins != 80 || m->cfg_.whisper_d_model != 1024 ||
      m->cfg_.whisper_heads != 16 || m->cfg_.max_source_positions != 1500) {
    throw std::runtime_error("Unsupported Whisper encoder geometry in config.json");
  }
  if (m->cfg_.head_dim != 128 || m->cfg_.num_attention_heads != 16 ||
      m->cfg_.num_key_value_heads != 8) {
    throw std::runtime_error("Unsupported Qwen3 attention geometry in config.json");
  }

  r4dx::Tokenizer::Options tok_opts;
  tok_opts.allow_unimplemented_normalizer = true;
  m->tok_ = r4dx::Tokenizer::from_directory(model_dir, tok_opts);

  for (int d = 0; d < 10; ++d) {
    const std::string s(1, static_cast<char>('0' + d));
    const auto ids = m->tok_.encode(s, false);
    if (ids.size() != 1) {
      throw std::runtime_error("Expected single token for digit '" + s + "'");
    }
    m->digit_ids_[static_cast<size_t>(d)] = ids[0];
  }

  const auto audio_ids = m->tok_.encode("<|audio_pad|>", true);
  if (audio_ids.size() == 1) {
    m->cfg_.audio_token_id = audio_ids[0];
  }

  std::vector<uint8_t> struct_mask(static_cast<size_t>(m->cfg_.vocab_size), 0);
  const int tok_vocab = static_cast<int>(m->tok_.vocab_size());
  for (int id = 0; id < std::min(tok_vocab, m->cfg_.vocab_size); ++id) {
    if (m->tok_.is_special(id) || IsStructuralPiece(m->tok_.decode({id}, true))) {
      struct_mask[id] = 1;
    }
  }
  m->d_structural_mask_.Resize(struct_mask.size());
  m->d_structural_mask_.CopyFromHost(struct_mask);

  r4dx_convert::ShardedModel sm(model_dir);

  m->conv1_w_ = UploadBf16Tensor(sm, "model.whisper_encoder.conv1.weight", {1024, 80, 3});
  m->conv1_b_ = UploadBf16Tensor(sm, "model.whisper_encoder.conv1.bias", {1024});
  m->conv2_w_ = UploadBf16Tensor(sm, "model.whisper_encoder.conv2.weight", {1024, 1024, 3});
  m->conv2_b_ = UploadBf16Tensor(sm, "model.whisper_encoder.conv2.bias", {1024});
  m->whisper_pos_emb_ =
      UploadBf16Tensor(sm, "model.whisper_encoder.embed_positions.weight", {1500, 1024});

  m->whisper_layers_.resize(m->cfg_.whisper_layers);
  const size_t w_proj_elems = 1024ULL * 1024ULL;
  for (int i = 0; i < m->cfg_.whisper_layers; ++i) {
    const std::string p = "model.whisper_encoder.layers." + std::to_string(i) + ".";
    auto& lw = m->whisper_layers_[i];
    lw.attn_ln_w = UploadBf16Tensor(sm, p + "self_attn_layer_norm.weight", {1024});
    lw.attn_ln_b = UploadBf16Tensor(sm, p + "self_attn_layer_norm.bias", {1024});

    // Fuse q_proj + k_proj + v_proj into [3072, 1024] & bias [3072] (k bias = 0)
    lw.qkv_w.Resize(w_proj_elems * 3);
    R4DX_HIP_CHECK(hipMemcpy(lw.qkv_w.data() + 0 * w_proj_elems,
                             sm.Data(p + "self_attn.q_proj.weight"),
                             w_proj_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    R4DX_HIP_CHECK(hipMemcpy(lw.qkv_w.data() + 1 * w_proj_elems,
                             sm.Data(p + "self_attn.k_proj.weight"),
                             w_proj_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    R4DX_HIP_CHECK(hipMemcpy(lw.qkv_w.data() + 2 * w_proj_elems,
                             sm.Data(p + "self_attn.v_proj.weight"),
                             w_proj_elems * sizeof(uint16_t), hipMemcpyHostToDevice));

    lw.qkv_b.Resize(3072);
    R4DX_HIP_CHECK(hipMemcpy(lw.qkv_b.data() + 0, sm.Data(p + "self_attn.q_proj.bias"),
                             1024 * sizeof(uint16_t), hipMemcpyHostToDevice));
    R4DX_HIP_CHECK(hipMemset(lw.qkv_b.data() + 1024, 0, 1024 * sizeof(uint16_t)));
    R4DX_HIP_CHECK(hipMemcpy(lw.qkv_b.data() + 2048, sm.Data(p + "self_attn.v_proj.bias"),
                             1024 * sizeof(uint16_t), hipMemcpyHostToDevice));

    lw.o_w = UploadBf16Tensor(sm, p + "self_attn.out_proj.weight", {1024, 1024});
    lw.o_b = UploadBf16Tensor(sm, p + "self_attn.out_proj.bias", {1024});
    lw.final_ln_w = UploadBf16Tensor(sm, p + "final_layer_norm.weight", {1024});
    lw.final_ln_b = UploadBf16Tensor(sm, p + "final_layer_norm.bias", {1024});
    lw.fc1_w = UploadBf16Tensor(sm, p + "fc1.weight", {4096, 1024});
    lw.fc1_b = UploadBf16Tensor(sm, p + "fc1.bias", {4096});
    lw.fc2_w = UploadBf16Tensor(sm, p + "fc2.weight", {1024, 4096});
    lw.fc2_b = UploadBf16Tensor(sm, p + "fc2.bias", {1024});
  }
  m->whisper_ln_w_ = UploadBf16Tensor(sm, "model.whisper_encoder.layer_norm.weight", {1024});
  m->whisper_ln_b_ = UploadBf16Tensor(sm, "model.whisper_encoder.layer_norm.bias", {1024});

  const int adapt_in = m->cfg_.whisper_d_model * m->cfg_.audio_merge_size;  // 4096
  m->vq_l0_w_ = UploadBf16Tensor(sm, "model.vq_adaptor.layers.0.weight", {1024, adapt_in});
  m->vq_l0_b_ = UploadBf16Tensor(sm, "model.vq_adaptor.layers.0.bias", {1024});
  m->vq_l2_w_ = UploadBf16Tensor(sm, "model.vq_adaptor.layers.2.weight", {1024, 1024});
  m->vq_l2_b_ = UploadBf16Tensor(sm, "model.vq_adaptor.layers.2.bias", {1024});
  m->vq_ln_w_ = UploadBf16Tensor(sm, "model.vq_adaptor.layers.3.weight", {1024});
  m->vq_ln_b_ = UploadBf16Tensor(sm, "model.vq_adaptor.layers.3.bias", {1024});

  m->embed_tokens_w_ = UploadBf16Tensor(
      sm, "model.language_model.embed_tokens.weight", {m->cfg_.vocab_size, m->cfg_.hidden_size});
  if (sm.Has("lm_head.weight")) {
    m->lm_head_w_ =
        UploadBf16Tensor(sm, "lm_head.weight", {m->cfg_.vocab_size, m->cfg_.hidden_size});
  }

  m->qwen_layers_.resize(m->cfg_.num_hidden_layers);
  const int H = m->cfg_.hidden_size;
  const int I = m->cfg_.intermediate_size;
  const int Q_dim = m->cfg_.num_attention_heads * m->cfg_.head_dim;
  const int KV_dim = m->cfg_.num_key_value_heads * m->cfg_.head_dim;

  for (int i = 0; i < m->cfg_.num_hidden_layers; ++i) {
    const std::string p = "model.language_model.layers." + std::to_string(i) + ".";
    auto& ql = m->qwen_layers_[i];
    ql.input_ln_w = UploadBf16Tensor(sm, p + "input_layernorm.weight", {H});

    // Fuse q_proj + k_proj + v_proj into [Q_dim + 2*KV_dim, H]
    const size_t q_elems = static_cast<size_t>(Q_dim) * H;
    const size_t kv_elems = static_cast<size_t>(KV_dim) * H;
    ql.qkv_w.Resize(q_elems + 2 * kv_elems);
    R4DX_HIP_CHECK(hipMemcpy(ql.qkv_w.data(), sm.Data(p + "self_attn.q_proj.weight"),
                             q_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    R4DX_HIP_CHECK(hipMemcpy(ql.qkv_w.data() + q_elems, sm.Data(p + "self_attn.k_proj.weight"),
                             kv_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    R4DX_HIP_CHECK(hipMemcpy(ql.qkv_w.data() + q_elems + kv_elems,
                             sm.Data(p + "self_attn.v_proj.weight"),
                             kv_elems * sizeof(uint16_t), hipMemcpyHostToDevice));

    ql.o_w = UploadBf16Tensor(sm, p + "self_attn.o_proj.weight", {H, Q_dim});
    ql.q_norm_w = UploadBf16Tensor(sm, p + "self_attn.q_norm.weight", {m->cfg_.head_dim});
    ql.k_norm_w = UploadBf16Tensor(sm, p + "self_attn.k_norm.weight", {m->cfg_.head_dim});
    ql.post_ln_w = UploadBf16Tensor(sm, p + "post_attention_layernorm.weight", {H});

    const size_t half_elems = static_cast<size_t>(I) * H;
    ql.gate_up_w.Resize(half_elems * 2);
    R4DX_HIP_CHECK(hipMemcpy(ql.gate_up_w.data(), sm.Data(p + "mlp.gate_proj.weight"),
                             half_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    R4DX_HIP_CHECK(hipMemcpy(ql.gate_up_w.data() + half_elems, sm.Data(p + "mlp.up_proj.weight"),
                             half_elems * sizeof(uint16_t), hipMemcpyHostToDevice));

    ql.down_w = UploadBf16Tensor(sm, p + "mlp.down_proj.weight", {H, I});
  }
  m->final_norm_w_ = UploadBf16Tensor(sm, "model.language_model.norm.weight", {H});

  // Whisper encoder reusable buffers
  m->w_mel_.Resize(static_cast<size_t>(kNumMels) * kMaxMelFrames);
  m->w_im2col1_.Resize(static_cast<size_t>(kMaxMelFrames) * kNumMels * 3);
  m->w_conv1_out_.Resize(static_cast<size_t>(kMaxMelFrames) * 1024);
  m->w_im2col2_.Resize(static_cast<size_t>(1500) * 1024 * 3);
  m->w_hidden_.Resize(static_cast<size_t>(1500) * 1024);
  m->w_norm_.Resize(static_cast<size_t>(1500) * 1024);
  m->w_qkv_.Resize(static_cast<size_t>(1500) * 3072);
  m->w_q_.Resize(static_cast<size_t>(1500) * 1024);
  m->w_k_.Resize(static_cast<size_t>(1500) * 1024);
  m->w_v_.Resize(static_cast<size_t>(1500) * 1024);
  m->w_attn_.Resize(static_cast<size_t>(1500) * 1024);
  m->w_ffn_.Resize(static_cast<size_t>(1500) * 4096);

  // Qwen3 scratch + device-side decode buffers
  m->EnsureDecoderCapacity(6144, 3072);
  m->d_hidden_alt_.Resize(static_cast<size_t>(m->cfg_.hidden_size));
  m->d_gqa_split_.Resize(static_cast<size_t>(m->cfg_.num_attention_heads) * 8 * 130);
  m->d_seen_mask_.Resize(static_cast<size_t>(m->cfg_.vocab_size));
  m->d_freq_counts_.Resize(static_cast<size_t>(m->cfg_.vocab_size));
  m->d_freq_ring_.Resize(512);
  m->d_cur_tok_.Resize(1);
  m->d_cur_pos_.Resize(1);
  m->d_ring_head_.Resize(1);
  m->d_ring_filled_.Resize(1);
  m->d_partial_vals_.Resize(512);
  m->d_partial_ids_.Resize(512);
  R4DX_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&m->h_pinned_tok_), 2 * sizeof(int32_t),
                               hipHostMallocDefault));
  for (void*& ev : m->decode_ev_) {
    hipEvent_t e = nullptr;
    R4DX_HIP_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    ev = static_cast<void*>(e);
  }

  return m;
}

void MossModel::EnsureDecoderCapacity(int needed_ctx, int needed_prefill_rows) {
  bool resized = false;
  if (needed_ctx > kv_capacity_) {
    resized = true;
    const int new_cap = std::max(needed_ctx, kv_capacity_ == 0 ? 6144 : kv_capacity_ * 2);
    k_caches_.resize(cfg_.num_hidden_layers);
    v_caches_.resize(cfg_.num_hidden_layers);
    const size_t per_layer =
        static_cast<size_t>(new_cap) * cfg_.num_key_value_heads * cfg_.head_dim;
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
      k_caches_[i].Resize(per_layer);
      v_caches_[i].Resize(per_layer);
    }
    kv_capacity_ = new_cap;
  }
  if (needed_prefill_rows > prefill_capacity_) {
    resized = true;
    const int new_rows =
        std::max(needed_prefill_rows, prefill_capacity_ == 0 ? 3072 : prefill_capacity_ * 2);
    const int Q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int KV_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    d_hidden_.Resize(static_cast<size_t>(new_rows) * cfg_.hidden_size);
    d_norm_.Resize(static_cast<size_t>(new_rows) * cfg_.hidden_size);
    d_qkv_.Resize(static_cast<size_t>(new_rows) * (Q_dim + 2 * KV_dim));
    d_q_.Resize(static_cast<size_t>(new_rows) * Q_dim);
    d_k_.Resize(static_cast<size_t>(new_rows) * KV_dim);
    d_v_.Resize(static_cast<size_t>(new_rows) * KV_dim);
    d_attn_.Resize(static_cast<size_t>(new_rows) * Q_dim);
    d_proj_.Resize(static_cast<size_t>(new_rows) * cfg_.hidden_size);
    d_gate_up_.Resize(static_cast<size_t>(new_rows) * 2 * cfg_.intermediate_size);
    d_act_.Resize(static_cast<size_t>(new_rows) * cfg_.intermediate_size);
    d_pos_ids_.Resize(static_cast<size_t>(new_rows));
    d_token_ids_.Resize(static_cast<size_t>(new_rows));
    d_audio_positions_.Resize(static_cast<size_t>(new_rows));
    prefill_capacity_ = new_rows;
  }
  if (resized) {
    InvalidateDecodeGraph();
  }
}

r4dx::core::DeviceBuffer<uint16_t> MossModel::EncodeAudio(const MelChunks& mel,
                                                          int* out_total_tokens) {
  int total_audio_tokens = 0;
  for (int len : mel.token_lengths) total_audio_tokens += len;
  if (out_total_tokens) *out_total_tokens = total_audio_tokens;

  const int M = cfg_.audio_merge_size;  // 4
  const int D = cfg_.whisper_d_model;   // 1024
  const int64_t s = reinterpret_cast<int64_t>(stream_.get());

  r4dx::core::DeviceBuffer<uint16_t> merged(static_cast<size_t>(total_audio_tokens) * M * D);
  size_t merged_offset = 0;
  const size_t chunk_mel_elems = static_cast<size_t>(kNumMels) * kMaxMelFrames;

  for (int c = 0; c < mel.num_chunks; ++c) {
    w_mel_.CopyFromHostAsync(mel.bf16_features.data() + static_cast<size_t>(c) * chunk_mel_elems,
                             chunk_mel_elems, stream_);

    // Conv1: [80, 3000] -> im2col -> tiled GEMM + bias + GELU
    CheckMossKernel(r4dx_moss_im2col_chfirst_bf16(Ptr(w_mel_), Ptr(w_im2col1_), 80, 3000, 1, s),
                    "im2col_chfirst");
    CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(w_im2col1_), Ptr(conv1_w_), Ptr(conv1_b_),
                                                    0, Ptr(w_conv1_out_), 3000, 240, 1024, 1, s),
                    "whisper_conv1");

    // Conv2: [3000, 1024] -> im2col -> tiled GEMM + bias + GELU
    CheckMossKernel(
        r4dx_moss_im2col_timemajor_bf16(Ptr(w_conv1_out_), Ptr(w_im2col2_), 3000, 1024, 2, s),
        "im2col_timemajor");
    CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(w_im2col2_), Ptr(conv2_w_), Ptr(conv2_b_),
                                                    0, Ptr(w_hidden_), 1500, 3072, 1024, 1, s),
                    "whisper_conv2");

    // + embed_positions
    r4dx_residual_add_bf16(Ptr(w_hidden_), Ptr(whisper_pos_emb_), Ptr(w_hidden_), 1500LL * 1024, s);

    // 24 WhisperEncoderLayers (fused QKV, WMMA FlashAttention, fused residual epilogues)
    for (int l = 0; l < cfg_.whisper_layers; ++l) {
      const auto& lw = whisper_layers_[l];
      r4dx_layernorm_bf16(Ptr(w_hidden_), Ptr(lw.attn_ln_w), Ptr(lw.attn_ln_b), Ptr(w_norm_), 1500,
                          1024, cfg_.whisper_ln_eps, s);

      CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(w_norm_), Ptr(lw.qkv_w), Ptr(lw.qkv_b),
                                                      0, Ptr(w_qkv_), 1500, 1024, 3072, 0, s),
                      "whisper_qkv");
      CheckMossKernel(
          r4dx_moss_split_qkv_bf16(Ptr(w_qkv_), Ptr(w_q_), Ptr(w_k_), Ptr(w_v_), 1500, 1024, 1024, s),
          "whisper_split_qkv");

      CheckMossKernel(r4dx_moss_whisper_attn_bf16(Ptr(w_q_), Ptr(w_k_), Ptr(w_v_), Ptr(w_attn_),
                                                  1500, 16, 64, 0.125f, s),
                      "whisper_attn");

      CheckMossKernel(
          r4dx_moss_gemm_bf16_epilogue_nt(Ptr(w_attn_), Ptr(lw.o_w), Ptr(lw.o_b), Ptr(w_hidden_),
                                          Ptr(w_hidden_), 1500, 1024, 1024, 0, s),
          "whisper_o_res");

      r4dx_layernorm_bf16(Ptr(w_hidden_), Ptr(lw.final_ln_w), Ptr(lw.final_ln_b), Ptr(w_norm_),
                          1500, 1024, cfg_.whisper_ln_eps, s);
      CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(w_norm_), Ptr(lw.fc1_w), Ptr(lw.fc1_b),
                                                      0, Ptr(w_ffn_), 1500, 1024, 4096, 1, s),
                      "whisper_fc1_gelu");
      CheckMossKernel(
          r4dx_moss_gemm_bf16_epilogue_nt(Ptr(w_ffn_), Ptr(lw.fc2_w), Ptr(lw.fc2_b), Ptr(w_hidden_),
                                          Ptr(w_hidden_), 1500, 4096, 1024, 0, s),
          "whisper_fc2_res");
    }

    r4dx_layernorm_bf16(Ptr(w_hidden_), Ptr(whisper_ln_w_), Ptr(whisper_ln_b_), Ptr(w_hidden_),
                        1500, 1024, cfg_.whisper_ln_eps, s);

    const size_t valid_elems = static_cast<size_t>(mel.token_lengths[c]) * M * D;
    R4DX_HIP_CHECK(hipMemcpyAsync(merged.data() + merged_offset, w_hidden_.data(),
                                  valid_elems * sizeof(uint16_t), hipMemcpyDeviceToDevice,
                                  stream_.get()));
    merged_offset += valid_elems;
  }

  // VQAdaptor
  r4dx::core::DeviceBuffer<uint16_t> adapted(static_cast<size_t>(total_audio_tokens) * D);
  r4dx::core::DeviceBuffer<uint16_t> vq_mid(static_cast<size_t>(total_audio_tokens) * D);

  CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(merged), Ptr(vq_l0_w_), Ptr(vq_l0_b_), 0,
                                                  Ptr(vq_mid), total_audio_tokens, M * D, D, 2, s),
                  "vq_l0_silu");
  CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(vq_mid), Ptr(vq_l2_w_), Ptr(vq_l2_b_), 0,
                                                  Ptr(adapted), total_audio_tokens, D, D, 0, s),
                  "vq_l2");
  r4dx_layernorm_bf16(Ptr(adapted), Ptr(vq_ln_w_), Ptr(vq_ln_b_), Ptr(adapted), total_audio_tokens,
                      D, cfg_.rms_norm_eps, s);

  return adapted;
}

void MossModel::RunQwenPrefill(int pos0, int T) {
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Qh = cfg_.num_attention_heads;
  const int KVh = cfg_.num_key_value_heads;
  const int Hd = cfg_.head_dim;
  const int Q_dim = Qh * Hd;
  const int KV_dim = KVh * Hd;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));
  const int64_t s = reinterpret_cast<int64_t>(stream_.get());

  r4dx_hy_v3_rmsnorm_bf16(Ptr(d_hidden_), Ptr(qwen_layers_[0].input_ln_w), Ptr(d_norm_), T, H,
                          cfg_.rms_norm_eps, s);

  for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto& ql = qwen_layers_[l];

    CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(d_norm_), Ptr(ql.qkv_w), 0, 0, Ptr(d_qkv_),
                                                    T, H, Q_dim + 2 * KV_dim, 0, s),
                    "qwen_pre_qkv");
    CheckMossKernel(
        r4dx_moss_split_qkv_bf16(Ptr(d_qkv_), Ptr(d_q_), Ptr(d_k_), Ptr(d_v_), T, Q_dim, KV_dim, s),
        "qwen_pre_split_qkv");

    r4dx_rmsnorm_plain_bf16(Ptr(d_q_), Ptr(ql.q_norm_w), Ptr(d_q_), static_cast<int64_t>(T) * Qh,
                            Hd, cfg_.rms_norm_eps, 0, s);
    r4dx_rmsnorm_plain_bf16(Ptr(d_k_), Ptr(ql.k_norm_w), Ptr(d_k_), static_cast<int64_t>(T) * KVh,
                            Hd, cfg_.rms_norm_eps, 0, s);

    r4dx_rope_neox_bf16(Ptr(d_q_), Ptr(d_k_), PtrI32(d_pos_ids_), T, Qh, KVh, Hd, cfg_.rope_theta,
                        s);

    CheckMossKernel(r4dx_moss_kv_append_bf16(Ptr(d_k_), Ptr(d_v_), Ptr(k_caches_[l]),
                                             Ptr(v_caches_[l]), pos0, T, KVh, Hd, s),
                    "kv_append");

    CheckMossKernel(r4dx_moss_causal_gqa_prefill_bf16(Ptr(d_q_), Ptr(k_caches_[l]),
                                                      Ptr(v_caches_[l]), Ptr(d_attn_), pos0, T, Qh,
                                                      KVh, Hd, scale, s),
                    "gqa_prefill");

    CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(d_attn_), Ptr(ql.o_w), 0, 0, Ptr(d_proj_),
                                                    T, Q_dim, H, 0, s),
                    "qwen_pre_o");
    r4dx_hy_v3_residual_rmsnorm_bf16(Ptr(d_hidden_), Ptr(d_proj_), Ptr(ql.post_ln_w), Ptr(d_norm_),
                                     T, H, cfg_.rms_norm_eps, s);

    CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(d_norm_), Ptr(ql.gate_up_w), 0, 0,
                                                    Ptr(d_gate_up_), T, H, 2 * I, 0, s),
                    "qwen_pre_gate_up");
    r4dx_silu_mul_wide_bf16(Ptr(d_gate_up_), Ptr(d_act_), T, I, 2 * I, s);
    CheckMossKernel(r4dx_moss_gemm_bf16_epilogue_nt(Ptr(d_act_), Ptr(ql.down_w), 0, 0, Ptr(d_proj_),
                                                    T, I, H, 0, s),
                    "qwen_pre_down");

    if (l + 1 < cfg_.num_hidden_layers) {
      r4dx_hy_v3_residual_rmsnorm_bf16(Ptr(d_hidden_), Ptr(d_proj_),
                                       Ptr(qwen_layers_[l + 1].input_ln_w), Ptr(d_norm_), T, H,
                                       cfg_.rms_norm_eps, s);
    } else {
      r4dx_residual_add_bf16(Ptr(d_hidden_), Ptr(d_proj_), Ptr(d_hidden_),
                             static_cast<int64_t>(T) * H, s);
    }
  }
}

void MossModel::RecordQwenDecodeStep(float rep_penalty, float freq_alpha, int freq_window) {
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Qh = cfg_.num_attention_heads;
  const int KVh = cfg_.num_key_value_heads;
  const int Hd = cfg_.head_dim;
  const int Q_dim = Qh * Hd;
  const int KV_dim = KVh * Hd;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));
  const int64_t s = reinterpret_cast<int64_t>(stream_.get());

  r4dx_embedding_gather_bf16(Ptr(embed_tokens_w_), PtrI32(d_cur_tok_), Ptr(d_hidden_), 1, H,
                             cfg_.vocab_size, s);

  for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto& ql = qwen_layers_[l];

    CheckMossKernel(
        r4dx_moss_res_rms_matvec_qkv_m1_bf16(
            l == 0 ? Ptr(d_hidden_) : Ptr(d_hidden_alt_), l == 0 ? 0 : Ptr(d_proj_),
            l == 0 ? 0 : Ptr(d_hidden_), Ptr(ql.input_ln_w), Ptr(ql.qkv_w), Ptr(d_q_), Ptr(d_k_),
            Ptr(d_v_), H, Q_dim, KV_dim, cfg_.rms_norm_eps, s),
        "dec_res_rms_qkv");
    CheckMossKernel(r4dx_moss_qwen3_attn_precore_dev_bf16(
                        Ptr(d_q_), Ptr(d_k_), Ptr(d_v_), Ptr(ql.q_norm_w), Ptr(ql.k_norm_w),
                        PtrI32(d_cur_pos_), Ptr(k_caches_[l]), Ptr(v_caches_[l]), Qh, KVh, Hd,
                        cfg_.rms_norm_eps, cfg_.rope_theta, s),
                    "dec_precore");
    CheckMossKernel(r4dx_moss_causal_gqa_decode_split_dev_bf16(
                        Ptr(d_q_), Ptr(k_caches_[l]), Ptr(v_caches_[l]), Ptr(d_attn_),
                        PtrF32(d_gqa_split_), PtrI32(d_cur_pos_), Qh, KVh, Hd, 8, scale, s),
                    "dec_gqa_split");
    CheckMossKernel(r4dx_moss_matvec_bf16(Ptr(d_attn_), Ptr(ql.o_w), Ptr(d_proj_), Q_dim, H, s),
                    "dec_o");

    CheckMossKernel(
        r4dx_moss_res_rms_matvec_gate_up_silu_m1_bf16(
            Ptr(d_hidden_), Ptr(d_proj_), Ptr(d_hidden_alt_), Ptr(ql.post_ln_w),
            Ptr(ql.gate_up_w), Ptr(d_act_), H, I, cfg_.rms_norm_eps, s),
        "dec_res_rms_gate_up_silu");
    CheckMossKernel(r4dx_moss_matvec_bf16(Ptr(d_act_), Ptr(ql.down_w), Ptr(d_proj_), I, H, s),
                    "dec_down");
  }

  const int64_t head_w = lm_head_w_.empty() ? Ptr(embed_tokens_w_) : Ptr(lm_head_w_);
  CheckMossKernel(
      r4dx_moss_lm_head_res_rms_penalized_argmax_step_f32(
          Ptr(d_hidden_alt_), Ptr(d_proj_), Ptr(final_norm_w_), head_w, PtrU8(d_seen_mask_),
          PtrU8(d_structural_mask_), freq_alpha > 0.0f ? PtrI32(d_freq_ring_) : 0,
          freq_alpha > 0.0f ? PtrI32(d_freq_counts_) : 0, PtrI32(d_ring_head_),
          PtrI32(d_ring_filled_), PtrF32(d_partial_vals_), PtrI32(d_partial_ids_),
          PtrI32(d_cur_tok_), PtrI32(d_cur_pos_), H, cfg_.vocab_size, cfg_.rms_norm_eps,
          rep_penalty, freq_alpha, freq_alpha > 0.0f ? freq_window : 0, s),
      "dec_lm_head_step");
}

void MossModel::LaunchQwenDecodeStep(float rep_penalty, float freq_alpha, int freq_window) {
  if (!decode_graph_disabled_) {
    const int eff_win = (freq_alpha > 0.0f) ? freq_window : 0;
    if (decode_graph_exec_ != nullptr && graph_rep_penalty_ == rep_penalty &&
        graph_freq_penalty_ == freq_alpha && graph_freq_window_ == eff_win) {
      R4DX_HIP_CHECK(
          hipGraphLaunch(static_cast<hipGraphExec_t>(decode_graph_exec_), stream_.get()));
      return;
    }

    InvalidateDecodeGraph();
    hipGraphExec_t exec = nullptr;
    const bool ok = CaptureGraph(stream_.get(), &exec, [&]() {
      RecordQwenDecodeStep(rep_penalty, freq_alpha, eff_win);
    });
    if (ok && exec != nullptr) {
      decode_graph_exec_ = static_cast<void*>(exec);
      graph_rep_penalty_ = rep_penalty;
      graph_freq_penalty_ = freq_alpha;
      graph_freq_window_ = eff_win;
      R4DX_HIP_CHECK(hipGraphLaunch(exec, stream_.get()));
      return;
    }
    if (exec != nullptr) (void)hipGraphExecDestroy(exec);
    decode_graph_disabled_ = true;
  }

  RecordQwenDecodeStep(rep_penalty, freq_alpha, freq_window);
}

ChunkDecodeResult MossModel::DecodeChunk(const float* samples, int64_t num_samples,
                                         const DecodeOptions& opts) {
  ChunkDecodeResult result;
  const int64_t s = reinterpret_cast<int64_t>(stream_.get());

  // 1. Mel & Whisper + VQAdaptor encode
  const auto t_enc0 = Clock::now();
  MelChunks mel = ComputeWhisperLogMelSubchunks(samples, num_samples);
  int total_audio_tokens = 0;
  r4dx::core::DeviceBuffer<uint16_t> audio_embeds = EncodeAudio(mel, &total_audio_tokens);
  stream_.Synchronize();
  const auto t_enc1 = Clock::now();
  result.stats.encode_ms = ElapsedMs(t_enc0, t_enc1);

  // 2. Build prompt
  const std::string before_audio =
      "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
      "<|im_start|>user\n<|audio_start|>";
  const std::string after_audio =
      "<|audio_end|>\n" + opts.prompt + "<|im_end|>\n<|im_start|>assistant\n";

  const std::vector<int32_t> before_ids = tok_.encode(before_audio, true);
  const std::vector<int32_t> after_ids = tok_.encode(after_audio, true);
  const std::vector<int32_t> audio_span =
      BuildAudioSpanIds(total_audio_tokens, cfg_.audio_token_id, digit_ids_,
                        cfg_.audio_tokens_per_second, cfg_.time_marker_every_seconds,
                        cfg_.enable_time_marker);

  std::vector<int32_t> prompt_ids;
  prompt_ids.reserve(before_ids.size() + audio_span.size() + after_ids.size());
  prompt_ids.insert(prompt_ids.end(), before_ids.begin(), before_ids.end());
  prompt_ids.insert(prompt_ids.end(), audio_span.begin(), audio_span.end());
  prompt_ids.insert(prompt_ids.end(), after_ids.begin(), after_ids.end());

  const int prompt_len = static_cast<int>(prompt_ids.size());
  result.stats.prompt_tokens = prompt_len;
  EnsureDecoderCapacity(prompt_len + opts.max_new_tokens + 16, prompt_len);

  std::vector<int32_t> audio_positions;
  audio_positions.reserve(static_cast<size_t>(total_audio_tokens));
  for (int i = 0; i < prompt_len; ++i) {
    if (prompt_ids[i] == cfg_.audio_token_id) {
      audio_positions.push_back(i);
    }
  }
  if (static_cast<int>(audio_positions.size()) != total_audio_tokens) {
    throw std::runtime_error("Internal mismatch between audio placeholder count and audio_embeds");
  }

  std::vector<int32_t> pos_ids(static_cast<size_t>(prompt_len));
  std::iota(pos_ids.begin(), pos_ids.end(), 0);

  d_token_ids_.CopyFromHostAsync(prompt_ids.data(), static_cast<size_t>(prompt_len), stream_);
  d_pos_ids_.CopyFromHostAsync(pos_ids.data(), static_cast<size_t>(prompt_len), stream_);
  if (!audio_positions.empty()) {
    d_audio_positions_.CopyFromHostAsync(audio_positions.data(), audio_positions.size(), stream_);
  }

  r4dx_embedding_gather_bf16(Ptr(embed_tokens_w_), PtrI32(d_token_ids_), Ptr(d_hidden_), prompt_len,
                             cfg_.hidden_size, cfg_.vocab_size, s);
  if (!audio_positions.empty()) {
    CheckMossKernel(r4dx_moss_scatter_audio_bf16(Ptr(d_hidden_), Ptr(audio_embeds),
                                                 PtrI32(d_audio_positions_), total_audio_tokens,
                                                 cfg_.hidden_size, s),
                    "scatter_audio");
  }

  // Prepare device-side penalty masks and ring buffers
  d_seen_mask_.ZeroAsync(stream_);
  CheckMossKernel(r4dx_moss_mark_seen_u8(PtrI32(d_token_ids_), prompt_len, PtrU8(d_seen_mask_),
                                          cfg_.vocab_size, s),
                  "mark_seen");
  if (opts.freq_penalty > 0.0f) {
    if (static_cast<size_t>(opts.freq_window) > d_freq_ring_.size()) {
      d_freq_ring_.Resize(static_cast<size_t>(opts.freq_window));
      InvalidateDecodeGraph();
    }
    d_freq_counts_.ZeroAsync(stream_);
    d_ring_head_.ZeroAsync(stream_);
    d_ring_filled_.ZeroAsync(stream_);
  }
  d_cur_pos_.CopyFromHostAsync(&prompt_len, 1, stream_);

  // 3. Prefill
  const auto t_pre0 = Clock::now();
  RunQwenPrefill(0, prompt_len);

  const int64_t last_hidden_ptr =
      Ptr(d_hidden_) + static_cast<int64_t>(prompt_len - 1) * cfg_.hidden_size * sizeof(uint16_t);
  r4dx_hy_v3_rmsnorm_bf16(last_hidden_ptr, Ptr(final_norm_w_), Ptr(d_norm_), 1, cfg_.hidden_size,
                          cfg_.rms_norm_eps, s);
  const int64_t head_w = lm_head_w_.empty() ? Ptr(embed_tokens_w_) : Ptr(lm_head_w_);
  CheckMossKernel(r4dx_moss_lm_head_penalized_argmax_f32(
                      Ptr(d_norm_), head_w, PtrU8(d_seen_mask_),
                      opts.freq_penalty > 0.0f ? PtrI32(d_freq_counts_) : 0,
                      PtrF32(d_partial_vals_), PtrI32(d_partial_ids_), PtrI32(d_cur_tok_),
                      cfg_.hidden_size, cfg_.vocab_size, opts.repetition_penalty, opts.freq_penalty,
                      s),
                  "pre_lm_head");
  // Mark tok_0 without incrementing cur_pos (step 0 attends at pos = prompt_len).
  CheckMossKernel(
      r4dx_moss_post_decode_step(
          PtrI32(d_cur_tok_), 0, PtrU8(d_seen_mask_), PtrU8(d_structural_mask_),
          opts.freq_penalty > 0.0f ? PtrI32(d_freq_ring_) : 0,
          opts.freq_penalty > 0.0f ? PtrI32(d_freq_counts_) : 0, PtrI32(d_ring_head_),
          PtrI32(d_ring_filled_), opts.freq_penalty > 0.0f ? opts.freq_window : 0, cfg_.vocab_size,
          s),
      "pre_post_step");

  R4DX_HIP_CHECK(hipMemcpyAsync(h_pinned_tok_, d_cur_tok_.data(), sizeof(int32_t),
                                hipMemcpyDeviceToHost, stream_.get()));
  stream_.Synchronize();
  const auto t_pre1 = Clock::now();
  result.stats.prefill_ms = ElapsedMs(t_pre0, t_pre1);

  auto is_eos = [&](int32_t id) -> bool {
    for (int32_t e : tok_.eos_ids()) {
      if (id == e) return true;
    }
    return false;
  };

  int32_t next_id = h_pinned_tok_[0];

  // 4. Graph-Captured Autoregressive Decode Loop with 1-step Async Pipelining
  const auto t_dec0 = Clock::now();
  if (opts.max_new_tokens > 0 && !is_eos(next_id)) {
    result.generated_ids.push_back(next_id);
    const int max_steps = opts.max_new_tokens - 1;
    if (max_steps > 0 && !(result.generated_ids.size() >= 12 && DetectTokenLoop(result.generated_ids))) {
      hipEvent_t evs[2] = {static_cast<hipEvent_t>(decode_ev_[0]),
                           static_cast<hipEvent_t>(decode_ev_[1])};
      LaunchQwenDecodeStep(opts.repetition_penalty, opts.freq_penalty, opts.freq_window);
      R4DX_HIP_CHECK(hipMemcpyAsync(&h_pinned_tok_[0], d_cur_tok_.data(), sizeof(int32_t),
                                    hipMemcpyDeviceToHost, stream_.get()));
      R4DX_HIP_CHECK(hipEventRecord(evs[0], stream_.get()));

      for (int step = 0; step < max_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_spec = (step + 1 < max_steps);
        if (has_spec) {
          LaunchQwenDecodeStep(opts.repetition_penalty, opts.freq_penalty, opts.freq_window);
          R4DX_HIP_CHECK(hipMemcpyAsync(&h_pinned_tok_[nxt], d_cur_tok_.data(), sizeof(int32_t),
                                        hipMemcpyDeviceToHost, stream_.get()));
          R4DX_HIP_CHECK(hipEventRecord(evs[nxt], stream_.get()));
        }
        R4DX_HIP_CHECK(hipEventSynchronize(evs[cur]));
        const int32_t tok = h_pinned_tok_[cur];
        if (is_eos(tok)) {
          if (has_spec) stream_.Synchronize();
          break;
        }
        result.generated_ids.push_back(tok);
        if (result.generated_ids.size() >= 12 && DetectTokenLoop(result.generated_ids)) {
          result.loop_detected = true;
          if (has_spec) stream_.Synchronize();
          break;
        }
      }
    }
  }
  const auto t_dec1 = Clock::now();
  result.stats.decode_ms = ElapsedMs(t_dec0, t_dec1);
  result.stats.generated_tokens = static_cast<int>(result.generated_ids.size());

  result.raw_text = tok_.decode(result.generated_ids, true);
  if (!result.loop_detected && DetectTextLoop(result.raw_text)) {
    result.loop_detected = true;
  }
  return result;
}

void MossModel::TranscribeChunkRecursive(const float* samples, const AudioChunk& chunk,
                                         const TranscribeOptions& opts, int depth,
                                         std::vector<ChunkTranscript>& out_chunks,
                                         TranscribeResult& totals) {
  const int64_t n = chunk.end_sample - chunk.start_sample;
  ChunkDecodeResult dec = DecodeChunk(samples + chunk.start_sample, n, opts.decode);

  totals.total_encode_ms += dec.stats.encode_ms;
  totals.total_prefill_ms += dec.stats.prefill_ms;
  totals.total_decode_ms += dec.stats.decode_ms;
  totals.total_prompt_tokens += dec.stats.prompt_tokens;
  totals.total_generated_tokens += dec.stats.generated_tokens;

  bool retried = false;
  if (dec.loop_detected && opts.loop_recovery) {
    if (opts.decode.freq_penalty < 0.15f) {
      DecodeOptions retry_opts = opts.decode;
      retry_opts.freq_penalty = 0.15f;
      ChunkDecodeResult retry_dec = DecodeChunk(samples + chunk.start_sample, n, retry_opts);
      totals.total_encode_ms += retry_dec.stats.encode_ms;
      totals.total_prefill_ms += retry_dec.stats.prefill_ms;
      totals.total_decode_ms += retry_dec.stats.decode_ms;
      totals.total_prompt_tokens += retry_dec.stats.prompt_tokens;
      totals.total_generated_tokens += retry_dec.stats.generated_tokens;
      retried = true;
      if (!retry_dec.loop_detected) {
        dec = std::move(retry_dec);
      }
    }

    if (dec.loop_detected && chunk.duration_sec() > opts.chunking.min_sec && depth < 2) {
      const auto sub = BisectAudioChunk(samples, chunk, kSampleRate);
      TranscribeChunkRecursive(samples, sub.first, opts, depth + 1, out_chunks, totals);
      TranscribeChunkRecursive(samples, sub.second, opts, depth + 1, out_chunks, totals);
      return;
    }
  }

  ChunkTranscript ct;
  ct.chunk_start_sec = chunk.start_sec();
  ct.chunk_end_sec = chunk.end_sec();
  ct.raw_text = std::move(dec.raw_text);
  ct.segments = ParseMossSegments(ct.raw_text, chunk.duration_sec());
  ct.loop_detected = dec.loop_detected;
  ct.retried_with_freq_penalty = retried;
  ct.bisected_depth = depth;
  ct.prompt_tokens = dec.stats.prompt_tokens;
  ct.generated_tokens = dec.stats.generated_tokens;
  out_chunks.push_back(std::move(ct));
}

TranscribeResult MossModel::TranscribeLongAudio(const float* samples, int64_t num_samples,
                                              const TranscribeOptions& opts) {
  TranscribeResult res;
  res.duration_sec = static_cast<double>(num_samples) / static_cast<double>(kSampleRate);
  const std::vector<AudioChunk> chunks =
      PlanAudioChunks(samples, num_samples, kSampleRate, opts.chunking);

  for (const auto& ch : chunks) {
    TranscribeChunkRecursive(samples, ch, opts, 0, res.chunks, res);
  }
  res.segments = StitchChunkSegments(res.chunks);
  return res;
}

}  // namespace r4dx::transcribe
