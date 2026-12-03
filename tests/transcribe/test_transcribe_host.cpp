#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "audio_embed.h"
#include "audio_io.hpp"
#include "chunker.hpp"
#include "cli_args.hpp"
#include "mel.hpp"
#include "nlohmann/json.hpp"
#include "transcript.hpp"
#include "utf8_path.hpp"

#define REQUIRE(cond)                                                                   \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "REQUIRE failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)

namespace fs = std::filesystem;
using namespace r4dx::transcribe;

namespace {

constexpr double kPi = 3.14159265358979323846;

void TestRfft400() {
  std::vector<float> x(kNfft);
  for (int i = 0; i < kNfft; ++i) {
    x[i] = std::sin(0.13f * i) + 0.5f * std::cos(0.41f * i) - 0.2f * ((i % 7) - 3);
  }
  std::complex<float> got[kNumFreqBins];
  ComputeRfft400(x.data(), got);

  double max_err = 0.0;
  for (int k = 0; k < kNumFreqBins; ++k) {
    std::complex<double> ref(0.0, 0.0);
    for (int n = 0; n < kNfft; ++n) {
      const double ang = -2.0 * kPi * k * n / static_cast<double>(kNfft);
      ref += static_cast<double>(x[n]) * std::complex<double>(std::cos(ang), std::sin(ang));
    }
    const double err = std::abs(std::complex<double>(got[k].real(), got[k].imag()) - ref);
    if (err > max_err) max_err = err;
  }
  std::printf("[host] Rfft400 max_err = %.3e\n", max_err);
  REQUIRE(max_err < 1e-4);
}

void TestMelFiltersAndLogMel() {
  const std::vector<float> filters = BuildWhisperMelFilters();
  REQUIRE(filters.size() == static_cast<size_t>(kNumMels) * kNumFreqBins);
  for (int m = 0; m < kNumMels; ++m) {
    double row_sum = 0.0;
    for (int k = 0; k < kNumFreqBins; ++k) {
      const float v = filters[static_cast<size_t>(m) * kNumFreqBins + k];
      REQUIRE(v >= 0.0f);
      row_sum += v;
    }
    REQUIRE(row_sum > 0.0);
  }

  REQUIRE(ComputeAudioTokenLength(1) == 1);
  REQUIRE(ComputeAudioTokenLength(1280) == 1);
  REQUIRE(ComputeAudioTokenLength(1281) == 2);
  REQUIRE(ComputeAudioTokenLength(480000) == 375);

  std::vector<float> wav(kSampleRate * 2 + kSampleRate / 2);
  for (size_t i = 0; i < wav.size(); ++i) {
    wav[i] = 0.25f * std::sin(2.0f * static_cast<float>(kPi) * 440.0f * i / kSampleRate);
  }
  const MelChunks mel = ComputeWhisperLogMelSubchunks(wav.data(), static_cast<int64_t>(wav.size()));
  REQUIRE(mel.num_chunks == 1);
  REQUIRE(mel.token_lengths.size() == 1);
  REQUIRE(mel.token_lengths[0] == ComputeAudioTokenLength(static_cast<int64_t>(wav.size())));
  REQUIRE(mel.bf16_features.size() == static_cast<size_t>(kNumMels) * kMaxMelFrames);

  float min_v = 1e30f, max_v = -1e30f;
  for (uint16_t b : mel.bf16_features) {
    const float v = r4dx::audio::Bf16ToF32(b);
    REQUIRE(std::isfinite(v));
    if (v < min_v) min_v = v;
    if (v > max_v) max_v = v;
  }
  REQUIRE(max_v - min_v <= 2.02f);
  std::printf("[host] LogMel range [%.3f, %.3f], token_len=%d\n", min_v, max_v, mel.token_lengths[0]);
}

void TestAudioSpanIds() {
  std::array<int32_t, 10> digits{};
  for (int i = 0; i < 10; ++i) digits[i] = 15 + i;
  const int32_t audio_tok = 151671;

  const auto ids5 = BuildAudioSpanIds(1500, audio_tok, digits, 12.5, 5, true);
  int count_audio = 0;
  for (int32_t id : ids5) {
    if (id == audio_tok) ++count_audio;
  }
  REQUIRE(count_audio == 1500);
  REQUIRE(ids5[61] == audio_tok);
  REQUIRE(ids5[62] == digits[5]);
  REQUIRE(ids5[63] == audio_tok);

  const auto ids2 = BuildAudioSpanIds(100, audio_tok, digits, 12.5, 2, true);
  int count_audio2 = 0;
  for (int32_t id : ids2) {
    if (id == audio_tok) ++count_audio2;
  }
  REQUIRE(count_audio2 == 100);
  REQUIRE(ids2[24] == audio_tok);
  REQUIRE(ids2[25] == digits[2]);

  std::printf("[host] BuildAudioSpanIds passed (marker@5s=%zu ids)\n", ids5.size());
}

void TestChunker() {
  const int64_t total = static_cast<int64_t>(250) * kSampleRate;
  std::vector<float> samples(static_cast<size_t>(total), 0.2f);
  const int64_t sil_a = static_cast<int64_t>(118) * kSampleRate;
  const int64_t sil_b = static_cast<int64_t>(120) * kSampleRate;
  std::fill(samples.begin() + sil_a, samples.begin() + sil_b, 0.0f);

  ChunkOptions opts;
  opts.target_sec = 120.0;
  opts.min_sec = 30.0;
  opts.max_sec = 180.0;
  opts.search_sec = 10.0;

  const auto chunks = PlanAudioChunks(samples.data(), total, kSampleRate, opts);
  REQUIRE(chunks.size() == 2);
  REQUIRE(chunks[0].start_sample == 0);
  REQUIRE(chunks[0].end_sample == chunks[1].start_sample);
  REQUIRE(chunks[1].end_sample == total);
  REQUIRE(chunks[0].end_sec() >= 117.9 && chunks[0].end_sec() <= 120.1);

  const auto bisected = BisectAudioChunk(samples.data(), chunks[0], kSampleRate);
  REQUIRE(bisected.first.start_sample == chunks[0].start_sample);
  REQUIRE(bisected.first.end_sample == bisected.second.start_sample);
  REQUIRE(bisected.second.end_sample == chunks[0].end_sample);
  std::printf("[host] Chunker cut at %.2fs (inside [118,120] silence)\n", chunks[0].end_sec());
}

void TestParsingLoopAndExporters() {
  const std::string raw =
      "[0.11][[S01]]こんにちは。[1.03]"
      "[1.11][S02]はい、元気です。[00:02.42]\n"
      "[01:02:03.50][S01]続きです。";
  const auto segs = ParseMossSegments(raw, 40000.0);
  REQUIRE(segs.size() == 3);
  REQUIRE(std::abs(segs[0].start_sec - 0.11) < 1e-6);
  REQUIRE(std::abs(segs[0].end_sec - 1.03) < 1e-6);
  REQUIRE(segs[0].speaker == "S01");
  REQUIRE(segs[0].text == "こんにちは。");

  REQUIRE(std::abs(segs[1].start_sec - 1.11) < 1e-6);
  REQUIRE(std::abs(segs[1].end_sec - 2.42) < 1e-6);
  REQUIRE(segs[1].speaker == "S02");

  REQUIRE(std::abs(segs[2].start_sec - 3723.50) < 1e-6);
  REQUIRE(std::abs(segs[2].end_sec - 40000.0) < 1e-6);

  ChunkTranscript c0;
  c0.chunk_start_sec = 0.0;
  c0.chunk_end_sec = 100.0;
  c0.segments = {Segment{1.0, 2.5, "S01", "A"}};
  ChunkTranscript c1;
  c1.chunk_start_sec = 100.0;
  c1.chunk_end_sec = 200.0;
  c1.segments = {Segment{0.5, 3.0, "S02", "B"}};
  const auto stitched = StitchChunkSegments({c0, c1});
  REQUIRE(stitched.size() == 2);
  REQUIRE(std::abs(stitched[1].start_sec - 100.5) < 1e-6);
  REQUIRE(std::abs(stitched[1].end_sec - 103.0) < 1e-6);

  std::vector<int32_t> toks = {1, 2, 3};
  for (int r = 0; r < 6; ++r) {
    toks.push_back(42);
    toks.push_back(99);
  }
  REQUIRE(DetectTokenLoop(toks));
  REQUIRE(!DetectTokenLoop({1, 2, 3, 4, 5, 6, 7, 8}));

  std::string rep_text;
  for (int i = 0; i < 12; ++i) rep_text += "あっ、あっ、";
  REQUIRE(DetectTextLoop(rep_text));

  const std::string txt = FormatTxt(stitched);
  REQUIRE(txt.find("[100.50][S02]B[103.00]") != std::string::npos);

  const std::string srt = FormatSrt(stitched, true);
  REQUIRE(srt.find("00:01:40,500 --> 00:01:43,000") != std::string::npos);
  REQUIRE(srt.find("[S02] B") != std::string::npos);

  const std::string vtt = FormatVtt(stitched, true);
  REQUIRE(vtt.rfind("WEBVTT", 0) == 0);
  REQUIRE(vtt.find("<v S02>B") != std::string::npos);

  const std::string jstr = FormatJson("in.wav", "model_dir", 200.0, {c0, c1}, stitched);
  const auto j = nlohmann::json::parse(jstr);
  REQUIRE(j["segments"].size() == 2);
  REQUIRE(j["chunks"].size() == 2);
  std::printf("[host] Parsing, stitching, loop detection, and exporters passed\n");
}

void WriteSyntheticWav(const fs::path& wav_path, uint32_t sr, int n_samples) {
  const uint32_t data_bytes = static_cast<uint32_t>(n_samples) * 2;
  const uint32_t riff_size = 36 + data_bytes;
  std::vector<uint8_t> wav(44 + data_bytes, 0);
  std::memcpy(wav.data() + 0, "RIFF", 4);
  std::memcpy(wav.data() + 4, &riff_size, 4);
  std::memcpy(wav.data() + 8, "WAVEfmt ", 8);
  uint32_t fmt_sz = 16;
  uint16_t audio_fmt = 1, channels = 1, block_align = 2, bps = 16;
  uint32_t byte_rate = sr * 2;
  std::memcpy(wav.data() + 16, &fmt_sz, 4);
  std::memcpy(wav.data() + 20, &audio_fmt, 2);
  std::memcpy(wav.data() + 22, &channels, 2);
  std::memcpy(wav.data() + 24, &sr, 4);
  std::memcpy(wav.data() + 28, &byte_rate, 4);
  std::memcpy(wav.data() + 32, &block_align, 2);
  std::memcpy(wav.data() + 34, &bps, 2);
  std::memcpy(wav.data() + 36, "data", 4);
  std::memcpy(wav.data() + 40, &data_bytes, 4);
  for (int i = 0; i < n_samples; ++i) {
    int16_t s = static_cast<int16_t>(10000.0 * std::sin(2.0 * kPi * 440.0 * i / sr));
    std::memcpy(wav.data() + 44 + i * 2, &s, 2);
  }
  std::ofstream f(wav_path, std::ios::binary | std::ios::trunc);
  REQUIRE(static_cast<bool>(f));
  f.write(reinterpret_cast<const char*>(wav.data()), static_cast<std::streamsize>(wav.size()));
  REQUIRE(static_cast<bool>(f));
}

void TestCliArgsAndWavRoundTrip() {
  const char* argv[] = {"r4dx-transcribe", "--model", "M", "--format", "srt,json",
                        "--output-dir",    "out",     "--stats",  "a.wav"};
  const auto args = ParseTranscribeCliArgs(9, const_cast<char**>(argv));
  REQUIRE(args.model_dir == "M");
  REQUIRE(!args.formats.txt && args.formats.srt && !args.formats.vtt && args.formats.json);
  REQUIRE(args.output_dir == "out");
  REQUIRE(args.stats);
  REQUIRE(args.inputs.size() == 1 && args.inputs[0] == "a.wav");

  const fs::path tmp_dir = fs::temp_directory_path() / "r4dx_transcribe_host_test";
  fs::create_directories(tmp_dir);
  const fs::path wav_path = tmp_dir / "test16k.wav";

  const int n_samples = 1600;
  WriteSyntheticWav(wav_path, 16000, n_samples);

  const auto found = CollectMediaFiles({PathToUtf8(tmp_dir)}, false);
  REQUIRE(found.size() == 1);
  const auto loaded = LoadAudioFile(found[0]);
  REQUIRE(loaded.sample_rate == 16000);
  REQUIRE(loaded.samples.size() == static_cast<size_t>(n_samples));
  REQUIRE(std::abs(loaded.samples[10] -
                   std::sin(2.0 * kPi * 440.0 * 10 / 16000.0) * 10000.0 / 32768.0) < 1e-4);

  fs::remove_all(tmp_dir);
  std::printf("[host] CLI args and WAV round-trip passed\n");
}

void TestUnicodePaths() {
  const std::string dir_utf8 = PathToUtf8(fs::temp_directory_path()) +
                               "/r4dx_unicode_\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88_\xC3\xA9";
  const fs::path tmp_dir = Utf8ToPath(dir_utf8);
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);

  // "音声 テスト.wav" (16 kHz -> native DecodeWav path)
  const std::string wav16_name = "\xE9\x9F\xB3\xE5\xA3\xB0 \xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88.wav";
  const fs::path wav16_p = tmp_dir / Utf8ToPath(wav16_name);
  WriteSyntheticWav(wav16_p, 16000, 1600);

  // "動画_44k_テスト.wav" (44.1 kHz -> ffmpeg CreateProcessW pipe path)
  const std::string wav44_name = "\xE5\x8B\x95\xE7\x94\xBB_44k_\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88.wav";
  const fs::path wav44_p = tmp_dir / Utf8ToPath(wav44_name);
  WriteSyntheticWav(wav44_p, 44100, 4410);

  const std::string roundtrip_utf8 = PathToUtf8(wav16_p);
  REQUIRE(Utf8ToPath(roundtrip_utf8) == wav16_p);

  const auto found = CollectMediaFiles({PathToUtf8(tmp_dir)}, false);
  REQUIRE(found.size() == 2);

  const auto loaded16 = LoadAudioFile(PathToUtf8(wav16_p));
  REQUIRE(loaded16.sample_rate == 16000);
  REQUIRE(loaded16.samples.size() == 1600);

  const auto loaded44 = LoadAudioFile(PathToUtf8(wav44_p));
  REQUIRE(loaded44.sample_rate == 16000);
  REQUIRE(loaded44.samples.size() > 1400 && loaded44.samples.size() < 1800);

  const std::string jstr = FormatJson(PathToUtf8(wav16_p), PathToUtf8(tmp_dir), 0.1, {}, {});
  const auto j = nlohmann::json::parse(jstr);
  REQUIRE(j["input_file"].get<std::string>() == PathToUtf8(wav16_p));
  REQUIRE(j["model"].get<std::string>() == PathToUtf8(tmp_dir));

  fs::remove_all(tmp_dir);
  std::printf("[host] Unicode paths (native WAV + ffmpeg + JSON) passed\n");
}

}  // namespace

int main() {
  TestRfft400();
  TestMelFiltersAndLogMel();
  TestAudioSpanIds();
  TestChunker();
  TestParsingLoopAndExporters();
  TestCliArgsAndWavRoundTrip();
  TestUnicodePaths();
  std::printf("ALL test_transcribe_host CHECKS PASSED\n");
  return 0;
}
