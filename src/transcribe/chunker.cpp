#include "chunker.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace r4dx::transcribe {
namespace {

int64_t FindQuietestCut(const float* samples, int64_t search_start, int64_t search_end,
                        int sample_rate) {
  if (search_end <= search_start) return search_start;
  const int64_t win = std::max<int64_t>(1, static_cast<int64_t>(0.200 * sample_rate));
  const int64_t hop = std::max<int64_t>(1, static_cast<int64_t>(0.050 * sample_rate));
  const int64_t half_win = win / 2;

  int64_t best_pos = (search_start + search_end) / 2;
  double best_energy = 1e30;

  for (int64_t center = search_start; center <= search_end; center += hop) {
    const int64_t a = std::max<int64_t>(search_start, center - half_win);
    const int64_t b = std::min<int64_t>(search_end, center + half_win);
    if (b <= a) continue;
    double sum_sq = 0.0;
    for (int64_t i = a; i < b; ++i) {
      const double v = static_cast<double>(samples[i]);
      sum_sq += v * v;
    }
    const double mean_sq = sum_sq / static_cast<double>(b - a);
    if (mean_sq < best_energy) {
      best_energy = mean_sq;
      best_pos = center;
    }
  }
  return best_pos;
}

}  // namespace

std::vector<AudioChunk> PlanAudioChunks(const float* samples, int64_t num_samples, int sample_rate,
                                        const ChunkOptions& opts) {
  if (num_samples <= 0 || sample_rate <= 0) {
    throw std::runtime_error("PlanAudioChunks: num_samples and sample_rate must be positive");
  }
  if (opts.min_sec <= 0.0 || opts.max_sec < opts.min_sec || opts.target_sec <= 0.0) {
    throw std::runtime_error("PlanAudioChunks: invalid chunk duration options");
  }

  std::vector<AudioChunk> chunks;
  const int64_t max_samples = static_cast<int64_t>(opts.max_sec * sample_rate);
  const int64_t min_samples = static_cast<int64_t>(opts.min_sec * sample_rate);
  const int64_t target_samples = static_cast<int64_t>(opts.target_sec * sample_rate);
  const int64_t search_samples = static_cast<int64_t>(opts.search_sec * sample_rate);

  if (num_samples <= max_samples) {
    chunks.push_back(AudioChunk{0, num_samples, sample_rate});
    return chunks;
  }

  int64_t cur = 0;
  while (cur < num_samples) {
    const int64_t remaining = num_samples - cur;
    if (remaining <= max_samples) {
      chunks.push_back(AudioChunk{cur, num_samples, sample_rate});
      break;
    }

    int64_t cut = cur + target_samples;
    if (!opts.fixed && samples != nullptr) {
      const int64_t lo = std::max(cur + min_samples, cut - search_samples);
      int64_t hi = std::min(cur + max_samples, cut + search_samples);
      // Avoid leaving a tiny tail shorter than min_samples when possible.
      hi = std::min(hi, num_samples - min_samples);
      if (hi > lo) {
        cut = FindQuietestCut(samples, lo, hi, sample_rate);
      } else {
        cut = std::min(cur + target_samples, num_samples - min_samples);
      }
    } else {
      cut = std::min(cut, num_samples);
    }

    if (cut <= cur) cut = std::min(cur + max_samples, num_samples);
    chunks.push_back(AudioChunk{cur, cut, sample_rate});
    cur = cut;
  }

  return chunks;
}

std::pair<AudioChunk, AudioChunk> BisectAudioChunk(const float* samples, const AudioChunk& chunk,
                                                   int sample_rate) {
  const int64_t len = chunk.end_sample - chunk.start_sample;
  if (len < 2) {
    throw std::runtime_error("BisectAudioChunk: chunk too short to bisect");
  }
  const int64_t lo = chunk.start_sample + static_cast<int64_t>(0.30 * len);
  const int64_t hi = chunk.start_sample + static_cast<int64_t>(0.70 * len);
  const int64_t cut =
      (samples && hi > lo) ? FindQuietestCut(samples, lo, hi, sample_rate)
                           : (chunk.start_sample + len / 2);
  return {AudioChunk{chunk.start_sample, cut, sample_rate},
          AudioChunk{cut, chunk.end_sample, sample_rate}};
}

}  // namespace r4dx::transcribe
