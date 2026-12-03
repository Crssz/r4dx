#include "mel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <thread>

#include "audio_embed.h"

namespace r4dx::transcribe {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct FftTwiddles400 {
  std::array<std::complex<float>, 400> w400;
  std::array<std::complex<float>, 16> w16;
  std::array<std::complex<float>, 25> w25;
  std::array<std::complex<float>, 5> w5;
};

const FftTwiddles400& GetFftTwiddles400() {
  static const FftTwiddles400 tw = []() {
    FftTwiddles400 t;
    for (int k = 0; k < 400; ++k) {
      const double ang = -2.0 * kPi * k / 400.0;
      t.w400[k] = std::complex<float>(static_cast<float>(std::cos(ang)),
                                      static_cast<float>(std::sin(ang)));
    }
    for (int k = 0; k < 16; ++k) {
      const double ang = -2.0 * kPi * k / 16.0;
      t.w16[k] = std::complex<float>(static_cast<float>(std::cos(ang)),
                                     static_cast<float>(std::sin(ang)));
    }
    for (int k = 0; k < 25; ++k) {
      const double ang = -2.0 * kPi * k / 25.0;
      t.w25[k] = std::complex<float>(static_cast<float>(std::cos(ang)),
                                     static_cast<float>(std::sin(ang)));
    }
    for (int k = 0; k < 5; ++k) {
      const double ang = -2.0 * kPi * k / 5.0;
      t.w5[k] = std::complex<float>(static_cast<float>(std::cos(ang)),
                                    static_cast<float>(std::sin(ang)));
    }
    return t;
  }();
  return tw;
}

// 400-point complex FFT (16 x 5 x 5) in float32 using precomputed twiddles.
void ComputeCfft400F32(std::complex<float>* buf) {
  const auto& tw = GetFftTwiddles400();
  std::complex<float> tmp[400];

  // 25 DFTs of size 16
  for (int n2 = 0; n2 < 25; ++n2) {
    std::complex<float> x[16];
    for (int i = 0; i < 16; ++i) {
      const int rev = ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3);
      x[rev] = buf[25 * i + n2];
    }
    for (int len = 2; len <= 16; len <<= 1) {
      const int half = len >> 1;
      const int step = 16 / len;
      for (int i = 0; i < 16; i += len) {
        for (int j = 0; j < half; ++j) {
          const auto t = tw.w16[j * step] * x[i + j + half];
          const auto u = x[i + j];
          x[i + j] = u + t;
          x[i + j + half] = u - t;
        }
      }
    }
    for (int k1 = 0; k1 < 16; ++k1) {
      tmp[k1 * 25 + n2] = x[k1] * tw.w400[(k1 * n2) % 400];
    }
  }

  // 16 DFTs of size 25 (5 x 5)
  for (int k1 = 0; k1 < 16; ++k1) {
    const std::complex<float>* row = tmp + k1 * 25;
    std::complex<float> mid[25];
    for (int b = 0; b < 5; ++b) {
      for (int p = 0; p < 5; ++p) {
        std::complex<float> s(0.0f, 0.0f);
        for (int a = 0; a < 5; ++a) {
          s += row[5 * a + b] * tw.w5[(a * p) % 5];
        }
        mid[p * 5 + b] = s * tw.w25[(p * b) % 25];
      }
    }
    for (int p = 0; p < 5; ++p) {
      for (int q = 0; q < 5; ++q) {
        std::complex<float> s(0.0f, 0.0f);
        for (int b = 0; b < 5; ++b) {
          s += mid[p * 5 + b] * tw.w5[(b * q) % 5];
        }
        const int k2 = 5 * q + p;
        buf[k1 + 16 * k2] = s;
      }
    }
  }
}

const std::vector<float>& GetHannWindow400() {
  static const std::vector<float> win = []() {
    std::vector<float> w(kNfft);
    for (int n = 0; n < kNfft; ++n) {
      w[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * n / static_cast<double>(kNfft))));
    }
    return w;
  }();
  return win;
}

double HzToSlaneyMel(double freq) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;  // 15.0
  const double logstep = std::log(6.4) / 27.0;
  if (freq >= min_log_hz) {
    return min_log_mel + std::log(freq / min_log_hz) / logstep;
  }
  return freq / f_sp;
}

double SlaneyMelToHz(double mel) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;  // 15.0
  const double logstep = std::log(6.4) / 27.0;
  if (mel >= min_log_mel) {
    return min_log_hz * std::exp(logstep * (mel - min_log_mel));
  }
  return f_sp * mel;
}

struct SparseMelFilters {
  std::vector<float> dense;
  std::array<int, kNumMels> k_begin{};
  std::array<int, kNumMels> k_end{};
};

const SparseMelFilters& GetSparseMelFilters() {
  static const SparseMelFilters sm = []() {
    SparseMelFilters res;
    res.dense = BuildWhisperMelFilters();
    for (int m = 0; m < kNumMels; ++m) {
      int kb = kNumFreqBins;
      int ke = 0;
      const float* row = res.dense.data() + static_cast<size_t>(m) * kNumFreqBins;
      for (int k = 0; k < kNumFreqBins; ++k) {
        if (row[k] != 0.0f) {
          if (k < kb) kb = k;
          if (k + 1 > ke) ke = k + 1;
        }
      }
      res.k_begin[m] = kb;
      res.k_end[m] = ke;
    }
    return res;
  }();
  return sm;
}

}  // namespace

void ComputeRfft400(const float* in400, std::complex<float>* out201) {
  std::complex<float> buf[kNfft];
  for (int i = 0; i < kNfft; ++i) {
    buf[i] = std::complex<float>(in400[i], 0.0f);
  }
  ComputeCfft400F32(buf);
  for (int k = 0; k < kNumFreqBins; ++k) {
    out201[k] = buf[k];
  }
}

std::vector<float> BuildWhisperMelFilters() {
  std::vector<float> filters(static_cast<size_t>(kNumMels) * kNumFreqBins, 0.0f);
  const double mel_min = HzToSlaneyMel(0.0);
  const double mel_max = HzToSlaneyMel(8000.0);

  std::array<double, kNumMels + 2> f_pts{};
  for (int i = 0; i < kNumMels + 2; ++i) {
    const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) /
                                     static_cast<double>(kNumMels + 1);
    f_pts[i] = SlaneyMelToHz(mel);
  }

  std::array<double, kNumFreqBins> fft_freqs{};
  for (int k = 0; k < kNumFreqBins; ++k) {
    fft_freqs[k] = static_cast<double>(k) * (static_cast<double>(kSampleRate) / kNfft);
  }

  for (int m = 0; m < kNumMels; ++m) {
    const double f_low = f_pts[m];
    const double f_center = f_pts[m + 1];
    const double f_high = f_pts[m + 2];
    const double enorm = 2.0 / (f_high - f_low);
    const double d_low = f_center - f_low;
    const double d_high = f_high - f_center;
    for (int k = 0; k < kNumFreqBins; ++k) {
      const double lower = (fft_freqs[k] - f_low) / d_low;
      const double upper = (f_high - fft_freqs[k]) / d_high;
      const double val = std::max(0.0, std::min(lower, upper)) * enorm;
      filters[static_cast<size_t>(m) * kNumFreqBins + k] = static_cast<float>(val);
    }
  }
  return filters;
}

int ComputeAudioTokenLength(int64_t num_samples, int hop_length, int audio_merge_size) {
  if (num_samples <= 0) {
    throw std::runtime_error("ComputeAudioTokenLength: num_samples must be positive");
  }
  const int64_t stride = static_cast<int64_t>(hop_length) * kWhisperEncoderStride * audio_merge_size;
  return static_cast<int>((num_samples - 1) / stride + 1);
}

MelChunks ComputeWhisperLogMelSubchunks(const float* samples, int64_t num_samples) {
  if (!samples || num_samples <= 0) {
    throw std::runtime_error("ComputeWhisperLogMelSubchunks: audio must contain at least one sample");
  }

  const std::vector<float>& hann = GetHannWindow400();
  const SparseMelFilters& mel_filters = GetSparseMelFilters();
  (void)GetFftTwiddles400();

  const int num_chunks = static_cast<int>((num_samples + kChunkSamples - 1) / kChunkSamples);
  MelChunks out;
  out.num_chunks = num_chunks;
  out.token_lengths.reserve(num_chunks);
  out.bf16_features.resize(static_cast<size_t>(num_chunks) * kNumMels * kMaxMelFrames);

  for (int c = 0; c < num_chunks; ++c) {
    const int64_t start = static_cast<int64_t>(c) * kChunkSamples;
    const int64_t valid = std::min<int64_t>(kChunkSamples, num_samples - start);
    out.token_lengths.push_back(ComputeAudioTokenLength(valid));
  }

  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  const int n_threads = std::max(1, std::min(hw > 0 ? hw : 4, 8));

  constexpr int kPad = kNfft / 2;  // 200
  std::vector<float> padded(kChunkSamples + kNfft, 0.0f);
  std::vector<float> chunk_buf(kChunkSamples, 0.0f);
  std::vector<float> log_spec(static_cast<size_t>(kNumMels) * kMaxMelFrames);

  for (int c = 0; c < num_chunks; ++c) {
    const int64_t start = static_cast<int64_t>(c) * kChunkSamples;
    const int64_t valid = std::min<int64_t>(kChunkSamples, num_samples - start);

    std::fill(chunk_buf.begin(), chunk_buf.end(), 0.0f);
    std::copy(samples + start, samples + start + valid, chunk_buf.begin());

    for (int i = 0; i < kPad; ++i) {
      padded[i] = chunk_buf[kPad - i];
    }
    std::copy(chunk_buf.begin(), chunk_buf.end(), padded.begin() + kPad);
    for (int i = 0; i < kPad; ++i) {
      padded[kPad + kChunkSamples + i] = chunk_buf[kChunkSamples - 2 - i];
    }

    std::vector<float> thread_max(static_cast<size_t>(n_threads), -1e30f);
    auto worker = [&](int tid) {
      const int t_begin = (kMaxMelFrames * tid) / n_threads;
      const int t_end = (kMaxMelFrames * (tid + 1)) / n_threads;
      float local_max = -1e30f;

      std::complex<float> buf[kNfft];
      float pwr[kNumFreqBins];

      for (int t = t_begin; t < t_end; ++t) {
        const float* src = padded.data() + static_cast<size_t>(t) * kHopLength;
        for (int n = 0; n < kNfft; ++n) {
          buf[n] = std::complex<float>(src[n] * hann[n], 0.0f);
        }
        ComputeCfft400F32(buf);
        for (int k = 0; k < kNumFreqBins; ++k) {
          const float re = buf[k].real();
          const float im = buf[k].imag();
          pwr[k] = re * re + im * im;
        }
        for (int m = 0; m < kNumMels; ++m) {
          const float* filt = mel_filters.dense.data() + static_cast<size_t>(m) * kNumFreqBins;
          const int kb = mel_filters.k_begin[m];
          const int ke = mel_filters.k_end[m];
          float acc = 0.0f;
          for (int k = kb; k < ke; ++k) {
            acc += filt[k] * pwr[k];
          }
          const float v = std::log10(std::max(acc, 1e-10f));
          log_spec[static_cast<size_t>(m) * kMaxMelFrames + t] = v;
          if (v > local_max) local_max = v;
        }
      }
      thread_max[tid] = local_max;
    };

    if (n_threads == 1) {
      worker(0);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(n_threads - 1));
      for (int tid = 1; tid < n_threads; ++tid) {
        pool.emplace_back(worker, tid);
      }
      worker(0);
      for (auto& th : pool) th.join();
    }

    float max_val = -1e30f;
    for (float mv : thread_max) {
      if (mv > max_val) max_val = mv;
    }

    const float floor_val = max_val - 8.0f;
    uint16_t* bf16_dst = out.bf16_features.data() +
                         static_cast<size_t>(c) * kNumMels * kMaxMelFrames;

    auto norm_worker = [&](int tid) {
      const size_t total = log_spec.size();
      const size_t i_begin = (total * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
      const size_t i_end = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
      for (size_t i = i_begin; i < i_end; ++i) {
        const float norm = (std::max(log_spec[i], floor_val) + 4.0f) / 4.0f;
        bf16_dst[i] = r4dx::audio::F32ToBf16(norm);
      }
    };

    if (n_threads == 1) {
      norm_worker(0);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(n_threads - 1));
      for (int tid = 1; tid < n_threads; ++tid) {
        pool.emplace_back(norm_worker, tid);
      }
      norm_worker(0);
      for (auto& th : pool) th.join();
    }
  }

  return out;
}

std::vector<int32_t> BuildAudioSpanIds(int total_audio_tokens, int32_t audio_token_id,
                                         const std::array<int32_t, 10>& digit_ids,
                                         double audio_tokens_per_second,
                                         int time_marker_every_seconds,
                                         bool enable_time_marker) {
  std::vector<int32_t> output;
  if (total_audio_tokens <= 0) return output;

  if (!enable_time_marker || time_marker_every_seconds <= 0) {
    output.assign(static_cast<size_t>(total_audio_tokens), audio_token_id);
    return output;
  }

  const int tokens_per_marker =
      static_cast<int>(audio_tokens_per_second * static_cast<double>(time_marker_every_seconds));
  if (tokens_per_marker <= 0) {
    output.assign(static_cast<size_t>(total_audio_tokens), audio_token_id);
    return output;
  }

  const double duration = static_cast<double>(total_audio_tokens) / audio_tokens_per_second;
  const int max_sec = static_cast<int>(duration);
  int consumed = 0;
  output.reserve(static_cast<size_t>(total_audio_tokens) + 64);

  for (int sec = time_marker_every_seconds; sec <= max_sec; sec += time_marker_every_seconds) {
    const int pos = (sec / time_marker_every_seconds) * tokens_per_marker;
    const int segment_len = pos - consumed;
    if (segment_len > 0) {
      output.insert(output.end(), static_cast<size_t>(segment_len), audio_token_id);
      consumed += segment_len;
    }
    const std::string sec_str = std::to_string(sec);
    for (char ch : sec_str) {
      output.push_back(digit_ids[static_cast<size_t>(ch - '0')]);
    }
  }

  const int remainder = total_audio_tokens - consumed;
  if (remainder > 0) {
    output.insert(output.end(), static_cast<size_t>(remainder), audio_token_id);
  }
  return output;
}

}  // namespace r4dx::transcribe
