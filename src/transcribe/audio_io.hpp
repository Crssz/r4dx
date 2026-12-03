// src/transcribe/audio_io.hpp -- Audio/video loading (native 16kHz WAV or ffmpeg) and media discovery.
#pragma once

#include <string>
#include <vector>

namespace r4dx::transcribe {

struct LoadedAudio {
  int sample_rate = 16000;
  std::vector<float> samples;  // 16 kHz mono float32
};

// Loads an audio or video file into 16 kHz mono float32 samples.
// If `path` is a .wav already at 16 kHz, decodes natively via r4dx::audio::DecodeWav.
// Otherwise spawns `ffmpeg` (`-v error -i <path> -vn -ac 1 -ar 16000 -f f32le pipe:1`).
LoadedAudio LoadAudioFile(const std::string& path, const std::string& ffmpeg_path = "ffmpeg");

// Expands file and directory paths into a sorted list of media files.
std::vector<std::string> CollectMediaFiles(const std::vector<std::string>& inputs, bool recursive);

// Returns true if `ext` (with or without leading dot, case-insensitive) is a supported audio/video extension.
bool IsSupportedMediaExtension(const std::string& ext);

}  // namespace r4dx::transcribe
