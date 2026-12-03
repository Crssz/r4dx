// src/transcribe/chunker.hpp -- Silence-aware long-form audio chunking and bisection.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace r4dx::transcribe {

struct AudioChunk {
  int64_t start_sample = 0;
  int64_t end_sample = 0;
  int sample_rate = 16000;

  double start_sec() const {
    return static_cast<double>(start_sample) / static_cast<double>(sample_rate);
  }
  double end_sec() const {
    return static_cast<double>(end_sample) / static_cast<double>(sample_rate);
  }
  double duration_sec() const { return end_sec() - start_sec(); }
};

struct ChunkOptions {
  double target_sec = 120.0;
  double min_sec = 30.0;
  double max_sec = 180.0;
  double search_sec = 10.0;
  bool fixed = false;
};

// Plans seamless non-overlapping chunks covering [0, num_samples).
// When `opts.fixed` is false, searches within [target - search_sec, target + search_sec]
// (clamped to [min_sec, max_sec]) for the lowest 200ms RMS energy valley.
std::vector<AudioChunk> PlanAudioChunks(const float* samples, int64_t num_samples, int sample_rate,
                                        const ChunkOptions& opts = {});

// Splits `chunk` into two seamless sub-chunks at the quietest 200ms RMS point within its middle 40%.
std::pair<AudioChunk, AudioChunk> BisectAudioChunk(const float* samples, const AudioChunk& chunk,
                                                   int sample_rate);

}  // namespace r4dx::transcribe
