// src/transcribe/mel.hpp -- WhisperFeatureExtractor log-mel frontend and MOSS audio span expansion.
#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <vector>

namespace r4dx::transcribe {

inline constexpr int kSampleRate = 16000;
inline constexpr int kNfft = 400;
inline constexpr int kHopLength = 160;
inline constexpr int kNumMels = 80;
inline constexpr int kChunkSeconds = 30;
inline constexpr int kChunkSamples = kSampleRate * kChunkSeconds;  // 480000
inline constexpr int kMaxMelFrames = 3000;                         // 480000 / 160
inline constexpr int kNumFreqBins = kNfft / 2 + 1;                 // 201
inline constexpr int kWhisperEncoderStride = 2;
inline constexpr int kDefaultAudioMergeSize = 4;

struct MelChunks {
  int num_chunks = 0;
  std::vector<int> token_lengths;         // valid merged tokens per 30s sub-chunk
  std::vector<uint16_t> bf16_features;    // [num_chunks, 80, 3000] row-major BF16
};

// Exact 400-point real-to-complex DFT (mixed-radix 16 x 5 x 5).
// `in400` has 400 real float samples; `out201` receives bins 0..200.
void ComputeRfft400(const float* in400, std::complex<float>* out201);

// Slaney-normalized 80-bin mel filterbank: [80, 201] row-major float32.
std::vector<float> BuildWhisperMelFilters();

// Matches processing_moss_transcribe_diarize.py::_compute_audio_token_length.
int ComputeAudioTokenLength(int64_t num_samples, int hop_length = kHopLength,
                            int audio_merge_size = kDefaultAudioMergeSize);

// Splits raw 16 kHz mono float32 waveform into 30s sub-chunks, computes Whisper log-mel
// features ([num_chunks, 80, 3000] BF16) and per-sub-chunk valid merged token lengths.
MelChunks ComputeWhisperLogMelSubchunks(const float* samples, int64_t num_samples);

// Matches processing_moss_transcribe_diarize.py::MossTranscribeDiarizeProcessor._audio_span_ids.
std::vector<int32_t> BuildAudioSpanIds(int total_audio_tokens, int32_t audio_token_id,
                                         const std::array<int32_t, 10>& digit_ids,
                                         double audio_tokens_per_second = 12.5,
                                         int time_marker_every_seconds = 5,
                                         bool enable_time_marker = true);

}  // namespace r4dx::transcribe
