// src/transcribe/moss_model.hpp -- Native BF16 HIP runner for MOSS-Transcribe-Diarize-JA-NSFW.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "chunker.hpp"
#include "mel.hpp"
#include "r4dx/core/device_buffer.hpp"
#include "r4dx/core/stream.hpp"
#include "tokenizer.h"
#include "transcript.hpp"

namespace r4dx::transcribe {

struct MossConfig {
  // Whisper encoder
  int num_mel_bins = 80;
  int whisper_d_model = 1024;
  int whisper_layers = 24;
  int whisper_heads = 16;
  int whisper_ffn_dim = 4096;
  int max_source_positions = 1500;
  float whisper_ln_eps = 1e-5f;

  // VQAdaptor & audio processor
  int audio_merge_size = 4;
  int32_t audio_token_id = 151671;
  double audio_tokens_per_second = 12.5;
  int time_marker_every_seconds = 5;
  bool enable_time_marker = true;

  // Qwen3-0.6B text decoder
  int hidden_size = 1024;
  int intermediate_size = 3072;
  int num_hidden_layers = 28;
  int num_attention_heads = 16;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int vocab_size = 151936;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  bool tie_word_embeddings = true;
};

struct DecodeOptions {
  int max_new_tokens = 2048;
  float repetition_penalty = 1.10f;
  float freq_penalty = 0.0f;
  int freq_window = 160;
  std::string prompt = "Transcribe the audio with timestamps and speaker labels.";
};

struct TranscribeOptions {
  ChunkOptions chunking;
  DecodeOptions decode;
  bool loop_recovery = true;
};

struct ChunkRunStats {
  double encode_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int prompt_tokens = 0;
  int generated_tokens = 0;
};

struct ChunkDecodeResult {
  std::string raw_text;
  std::vector<int32_t> generated_ids;
  bool loop_detected = false;
  ChunkRunStats stats;
};

struct TranscribeResult {
  double duration_sec = 0.0;
  std::vector<ChunkTranscript> chunks;
  std::vector<Segment> segments;
  double total_encode_ms = 0.0;
  double total_prefill_ms = 0.0;
  double total_decode_ms = 0.0;
  int total_prompt_tokens = 0;
  int total_generated_tokens = 0;
};

class MossModel {
 public:
  static std::unique_ptr<MossModel> Load(const std::string& model_dir, int device_id = 0);

  ~MossModel();
  MossModel(const MossModel&) = delete;
  MossModel& operator=(const MossModel&) = delete;

  const MossConfig& Config() const { return cfg_; }
  const r4dx::Tokenizer& Tokenizer() const { return tok_; }

  r4dx::core::DeviceBuffer<uint16_t> EncodeAudio(const MelChunks& mel, int* out_total_tokens = nullptr);

  ChunkDecodeResult DecodeChunk(const float* samples, int64_t num_samples,
                                const DecodeOptions& opts);

  TranscribeResult TranscribeLongAudio(const float* samples, int64_t num_samples,
                                       const TranscribeOptions& opts);

 private:
  MossModel() = default;

  struct WhisperLayerWeights {
    r4dx::core::DeviceBuffer<uint16_t> attn_ln_w, attn_ln_b;
    r4dx::core::DeviceBuffer<uint16_t> qkv_w, qkv_b;  // fused [3072, 1024] & [3072]
    r4dx::core::DeviceBuffer<uint16_t> o_w, o_b;
    r4dx::core::DeviceBuffer<uint16_t> final_ln_w, final_ln_b;
    r4dx::core::DeviceBuffer<uint16_t> fc1_w, fc1_b;
    r4dx::core::DeviceBuffer<uint16_t> fc2_w, fc2_b;
  };

  struct QwenLayerWeights {
    r4dx::core::DeviceBuffer<uint16_t> input_ln_w;
    r4dx::core::DeviceBuffer<uint16_t> qkv_w;  // fused [Q_dim + 2*KV_dim, H] = [4096, 1024]
    r4dx::core::DeviceBuffer<uint16_t> o_w;
    r4dx::core::DeviceBuffer<uint16_t> q_norm_w, k_norm_w;
    r4dx::core::DeviceBuffer<uint16_t> post_ln_w;
    r4dx::core::DeviceBuffer<uint16_t> gate_up_w;  // fused [2 * I, H] = [6144, 1024]
    r4dx::core::DeviceBuffer<uint16_t> down_w;
  };

  void EnsureDecoderCapacity(int needed_ctx, int needed_prefill_rows);
  void InvalidateDecodeGraph();
  void RunQwenPrefill(int pos0, int T);
  void RecordQwenDecodeStep(float rep_penalty, float freq_alpha, int freq_window);
  void LaunchQwenDecodeStep(float rep_penalty, float freq_alpha, int freq_window);
  void TranscribeChunkRecursive(const float* samples, const AudioChunk& chunk,
                                const TranscribeOptions& opts, int depth,
                                std::vector<ChunkTranscript>& out_chunks,
                                TranscribeResult& totals);

  MossConfig cfg_;
  r4dx::Tokenizer tok_;
  std::array<int32_t, 10> digit_ids_{};

  r4dx::core::Stream stream_{r4dx::core::Stream::Default()};
  int device_id_ = 0;

  // Whisper weights
  r4dx::core::DeviceBuffer<uint16_t> conv1_w_, conv1_b_;
  r4dx::core::DeviceBuffer<uint16_t> conv2_w_, conv2_b_;
  r4dx::core::DeviceBuffer<uint16_t> whisper_pos_emb_;
  std::vector<WhisperLayerWeights> whisper_layers_;
  r4dx::core::DeviceBuffer<uint16_t> whisper_ln_w_, whisper_ln_b_;

  // VQAdaptor weights
  r4dx::core::DeviceBuffer<uint16_t> vq_l0_w_, vq_l0_b_;
  r4dx::core::DeviceBuffer<uint16_t> vq_l2_w_, vq_l2_b_;
  r4dx::core::DeviceBuffer<uint16_t> vq_ln_w_, vq_ln_b_;

  // Qwen3 weights
  r4dx::core::DeviceBuffer<uint16_t> embed_tokens_w_;
  r4dx::core::DeviceBuffer<uint16_t> lm_head_w_;  // empty when tied
  std::vector<QwenLayerWeights> qwen_layers_;
  r4dx::core::DeviceBuffer<uint16_t> final_norm_w_;

  // Reusable Whisper encoder scratch buffers
  r4dx::core::DeviceBuffer<uint16_t> w_mel_;
  r4dx::core::DeviceBuffer<uint16_t> w_im2col1_;
  r4dx::core::DeviceBuffer<uint16_t> w_conv1_out_;
  r4dx::core::DeviceBuffer<uint16_t> w_im2col2_;
  r4dx::core::DeviceBuffer<uint16_t> w_hidden_;
  r4dx::core::DeviceBuffer<uint16_t> w_norm_;
  r4dx::core::DeviceBuffer<uint16_t> w_qkv_;
  r4dx::core::DeviceBuffer<uint16_t> w_q_, w_k_, w_v_, w_attn_, w_ffn_;

  // Reusable Qwen3 KV cache and scratch buffers
  int kv_capacity_ = 0;
  int prefill_capacity_ = 0;
  std::vector<r4dx::core::DeviceBuffer<uint16_t>> k_caches_;
  std::vector<r4dx::core::DeviceBuffer<uint16_t>> v_caches_;
  r4dx::core::DeviceBuffer<uint16_t> d_hidden_;
  r4dx::core::DeviceBuffer<uint16_t> d_hidden_alt_;
  r4dx::core::DeviceBuffer<uint16_t> d_norm_;
  r4dx::core::DeviceBuffer<uint16_t> d_qkv_;
  r4dx::core::DeviceBuffer<uint16_t> d_q_;
  r4dx::core::DeviceBuffer<uint16_t> d_k_;
  r4dx::core::DeviceBuffer<uint16_t> d_v_;
  r4dx::core::DeviceBuffer<uint16_t> d_attn_;
  r4dx::core::DeviceBuffer<uint16_t> d_proj_;
  r4dx::core::DeviceBuffer<uint16_t> d_gate_up_;
  r4dx::core::DeviceBuffer<uint16_t> d_act_;
  r4dx::core::DeviceBuffer<float> d_gqa_split_;
  r4dx::core::DeviceBuffer<int32_t> d_pos_ids_;
  r4dx::core::DeviceBuffer<int32_t> d_token_ids_;
  r4dx::core::DeviceBuffer<int32_t> d_audio_positions_;

  // Device-side graph-capturable decode state & sampling buffers
  r4dx::core::DeviceBuffer<uint8_t> d_seen_mask_;
  r4dx::core::DeviceBuffer<uint8_t> d_structural_mask_;
  r4dx::core::DeviceBuffer<int32_t> d_freq_ring_;
  r4dx::core::DeviceBuffer<int32_t> d_freq_counts_;
  r4dx::core::DeviceBuffer<int32_t> d_cur_tok_;
  r4dx::core::DeviceBuffer<int32_t> d_cur_pos_;
  r4dx::core::DeviceBuffer<int32_t> d_ring_head_;
  r4dx::core::DeviceBuffer<int32_t> d_ring_filled_;
  r4dx::core::DeviceBuffer<float> d_partial_vals_;
  r4dx::core::DeviceBuffer<int32_t> d_partial_ids_;
  int32_t* h_pinned_tok_ = nullptr;
  void* decode_ev_[2] = {nullptr, nullptr};

  // HIP Graph cache for decode step
  void* decode_graph_exec_ = nullptr;
  bool decode_graph_disabled_ = false;
  float graph_rep_penalty_ = -1.0f;
  float graph_freq_penalty_ = -1.0f;
  int graph_freq_window_ = -1;
};

}  // namespace r4dx::transcribe
