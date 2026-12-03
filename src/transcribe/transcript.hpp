// src/transcribe/transcript.hpp -- MOSS transcript parsing, chunk stitching, loop detection, and exporters.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace r4dx::transcribe {

struct Segment {
  double start_sec = 0.0;
  double end_sec = 0.0;
  std::string speaker;  // e.g. "S01"
  std::string text;
};

struct ChunkTranscript {
  double chunk_start_sec = 0.0;
  double chunk_end_sec = 0.0;
  std::string raw_text;
  std::vector<Segment> segments;
  bool loop_detected = false;
  bool retried_with_freq_penalty = false;
  int bisected_depth = 0;
  int prompt_tokens = 0;
  int generated_tokens = 0;
};

// Collapses occasional double brackets like [[S01]] -> [S01] and [[12.34]] -> [12.34].
std::string NormalizeMossBrackets(const std::string& raw);

// Parses `[start][S01]text[end]` segments from a single chunk's output.
// Supports decimal seconds (`12.34`) and `MM:SS(.ss)` / `HH:MM:SS(.ss)`.
std::vector<Segment> ParseMossSegments(const std::string& raw, double chunk_duration_sec);

// Offsets each chunk's segments by `chunk.chunk_start_sec` and enforces monotonic bounds.
std::vector<Segment> StitchChunkSegments(const std::vector<ChunkTranscript>& chunks);

// Detects runaway repetitive loops in generated token IDs or text.
bool DetectTokenLoop(const std::vector<int32_t>& token_ids, int min_repeats = 6, int max_ngram = 48);
bool DetectTextLoop(const std::string& text);

// Output formatters.
std::string FormatTxt(const std::vector<Segment>& segs);
std::string FormatSrt(const std::vector<Segment>& segs, bool include_speaker = true);
std::string FormatVtt(const std::vector<Segment>& segs, bool include_speaker = true);
std::string FormatJson(const std::string& input_file, const std::string& model_dir,
                       double duration_sec, const std::vector<ChunkTranscript>& chunks,
                       const std::vector<Segment>& segs);

}  // namespace r4dx::transcribe
