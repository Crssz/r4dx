// src/transcribe/cli_args.hpp -- Command-line argument parsing for r4dx-transcribe.
#pragma once

#include <string>
#include <vector>

#include "utf8_path.hpp"

namespace r4dx::transcribe {

struct OutputFormats {
  bool txt = true;
  bool srt = false;
  bool vtt = false;
  bool json = false;

  bool Any() const { return txt || srt || vtt || json; }
  int Count() const { return (txt ? 1 : 0) + (srt ? 1 : 0) + (vtt ? 1 : 0) + (json ? 1 : 0); }
};

struct TranscribeCliArgs {
  std::string model_dir = Utf8ModelsPath("MOSS-Transcribe-Diarize-JA-NSFW");
  int device_id = 0;

  std::vector<std::string> inputs;
  std::string output_path;
  std::string output_dir;
  bool in_place = false;
  OutputFormats formats;
  bool no_speaker_prefix = false;
  bool recursive = false;
  bool skip_existing = false;

  double chunk_sec = 120.0;
  double min_chunk_sec = 30.0;
  double max_chunk_sec = 180.0;
  bool fixed_chunks = false;

  int max_new_tokens = 2048;
  float repetition_penalty = 1.10f;
  float freq_penalty = 0.0f;
  int freq_window = 160;
  bool loop_recovery = true;

  std::string prompt = "Transcribe the audio with timestamps and speaker labels.";
  std::string ffmpeg_path = "ffmpeg";

  bool stats = false;
  bool quiet = false;
  bool show_help = false;
};

// Parses argv[1..argc-1]; throws std::runtime_error on invalid flags or arguments.
TranscribeCliArgs ParseTranscribeCliArgs(int argc, char** argv);

std::string TranscribeUsageText(const char* prog_name);

}  // namespace r4dx::transcribe
