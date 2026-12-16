#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#endif

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "audio_io.hpp"
#include "cli_args.hpp"
#include "moss_model.hpp"
#include "transcript.hpp"
#include "utf8_path.hpp"

namespace {

namespace fs = std::filesystem;

void WriteTextFileUtf8(const fs::path& p, const std::string& content) {
  if (p.has_parent_path()) {
    fs::create_directories(p.parent_path());
  }
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  if (!f) {
    throw std::runtime_error("Failed to open output file for writing: " +
                             r4dx::transcribe::PathToUtf8(p));
  }
  f.write(content.data(), static_cast<std::streamsize>(content.size()));
  if (!f) {
    throw std::runtime_error("Failed while writing output file: " +
                             r4dx::transcribe::PathToUtf8(p));
  }
}

struct OutputTarget {
  fs::path txt;
  fs::path srt;
  fs::path vtt;
  fs::path json;
};

OutputTarget ResolveOutputTargets(const std::string& input_file,
                                  const r4dx::transcribe::TranscribeCliArgs& args) {
  OutputTarget tgt;
  const fs::path in_p = r4dx::transcribe::Utf8ToPath(input_file);
  if (!args.output_path.empty()) {
    const fs::path out_p = r4dx::transcribe::Utf8ToPath(args.output_path);
    if (args.formats.txt) tgt.txt = out_p;
    if (args.formats.srt) tgt.srt = out_p;
    if (args.formats.vtt) tgt.vtt = out_p;
    if (args.formats.json) tgt.json = out_p;
    return tgt;
  }

  fs::path base_dir;
  if (!args.output_dir.empty()) {
    base_dir = r4dx::transcribe::Utf8ToPath(args.output_dir);
  } else if (args.in_place) {
    base_dir = in_p.parent_path();
  } else {
    return tgt;
  }

  const fs::path stem = in_p.stem();
  if (args.formats.txt) tgt.txt = base_dir / (stem.wstring() + L".txt");
  if (args.formats.srt) tgt.srt = base_dir / (stem.wstring() + L".srt");
  if (args.formats.vtt) tgt.vtt = base_dir / (stem.wstring() + L".vtt");
  if (args.formats.json) tgt.json = base_dir / (stem.wstring() + L".json");
  return tgt;
}

bool AllTargetsExist(const OutputTarget& tgt, const r4dx::transcribe::OutputFormats& fmt) {
  auto exists_or_unused = [](bool enabled, const fs::path& p) {
    return !enabled || (!p.empty() && fs::exists(p));
  };
  return exists_or_unused(fmt.txt, tgt.txt) && exists_or_unused(fmt.srt, tgt.srt) &&
         exists_or_unused(fmt.vtt, tgt.vtt) && exists_or_unused(fmt.json, tgt.json);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);

  std::vector<std::string> utf8_arg_storage;
  std::vector<char*> utf8_argv;
  int w_argc = 0;
  if (LPWSTR* w_argv = CommandLineToArgvW(GetCommandLineW(), &w_argc)) {
    utf8_arg_storage.reserve(static_cast<size_t>(w_argc));
    utf8_argv.reserve(static_cast<size_t>(w_argc));
    for (int i = 0; i < w_argc; ++i) {
      utf8_arg_storage.push_back(r4dx::transcribe::WideToUtf8(w_argv[i]));
    }
    LocalFree(w_argv);
    for (auto& s : utf8_arg_storage) {
      utf8_argv.push_back(s.data());
    }
    argc = w_argc;
    argv = utf8_argv.data();
  }
#endif

  r4dx::transcribe::TranscribeCliArgs args;
  try {
    args = r4dx::transcribe::ParseTranscribeCliArgs(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n\n%s", e.what(),
                 r4dx::transcribe::TranscribeUsageText(argc > 0 ? argv[0] : "r4dx-transcribe").c_str());
    return 2;
  }

  if (args.show_help) {
    std::printf("%s",
                r4dx::transcribe::TranscribeUsageText(argc > 0 ? argv[0] : "r4dx-transcribe").c_str());
    return 0;
  }

  try {
    const fs::path model_p = r4dx::transcribe::Utf8ToPath(args.model_dir);
    if (!fs::exists(model_p) || !fs::exists(model_p / "config.json") ||
        !fs::exists(model_p / "tokenizer.json")) {
      std::fprintf(stderr,
                   "Error: MOSS-Transcribe-Diarize checkpoint not found in '%s'.\n"
                   "Download it first with:\n"
                   "  hf download jaykwok/MOSS-Transcribe-Diarize-JA-NSFW --local-dir \"%s\"\n",
                   args.model_dir.c_str(), args.model_dir.c_str());
      return 1;
    }

    const std::vector<std::string> files =
        r4dx::transcribe::CollectMediaFiles(args.inputs, args.recursive);
    if (files.empty()) {
      std::fprintf(stderr, "Error: no supported audio/video files found in the given inputs.\n");
      return 1;
    }

    if (files.size() > 1 && !args.output_path.empty()) {
      std::fprintf(stderr,
                   "Error: --output cannot be used with %zu input files; use --output-dir or --in-place.\n",
                   files.size());
      return 2;
    }

    if (files.size() > 1 && args.output_dir.empty() && !args.in_place && args.formats.Count() > 1) {
      std::fprintf(stderr,
                   "Error: multiple formats with multiple inputs require --output-dir or --in-place.\n");
      return 2;
    }

    if (!args.quiet) {
      std::fprintf(stderr, "[moss] Loading model from %s (device %d)...\n", args.model_dir.c_str(),
                   args.device_id);
    }
    auto model = r4dx::transcribe::MossModel::Load(args.model_dir, args.device_id);

    r4dx::transcribe::TranscribeOptions t_opts;
    t_opts.chunking.target_sec = args.chunk_sec;
    t_opts.chunking.min_sec = args.min_chunk_sec;
    t_opts.chunking.max_sec = args.max_chunk_sec;
    t_opts.chunking.fixed = args.fixed_chunks;
    t_opts.decode.max_new_tokens = args.max_new_tokens;
    t_opts.decode.repetition_penalty = args.repetition_penalty;
    t_opts.decode.freq_penalty = args.freq_penalty;
    t_opts.decode.freq_window = args.freq_window;
    t_opts.decode.prompt = args.prompt;
    t_opts.loop_recovery = args.loop_recovery;

    const bool write_to_files =
        !args.output_path.empty() || !args.output_dir.empty() || args.in_place;

    for (size_t idx = 0; idx < files.size(); ++idx) {
      const std::string& file = files[idx];
      const OutputTarget tgt = ResolveOutputTargets(file, args);
      if (write_to_files && args.skip_existing && AllTargetsExist(tgt, args.formats)) {
        if (!args.quiet) {
          std::fprintf(stderr, "[%zu/%zu] Skipping existing: %s\n", idx + 1, files.size(),
                       file.c_str());
        }
        continue;
      }

      if (!args.quiet) {
        std::fprintf(stderr, "[%zu/%zu] Transcribing: %s\n", idx + 1, files.size(), file.c_str());
      }

      const r4dx::transcribe::LoadedAudio audio =
          r4dx::transcribe::LoadAudioFile(file, args.ffmpeg_path);
      const r4dx::transcribe::TranscribeResult res = model->TranscribeLongAudio(
          audio.samples.data(), static_cast<int64_t>(audio.samples.size()), t_opts);

      const bool spk = !args.no_speaker_prefix;
      if (write_to_files) {
        if (args.formats.txt) WriteTextFileUtf8(tgt.txt, r4dx::transcribe::FormatTxt(res.segments));
        if (args.formats.srt)
          WriteTextFileUtf8(tgt.srt, r4dx::transcribe::FormatSrt(res.segments, spk));
        if (args.formats.vtt)
          WriteTextFileUtf8(tgt.vtt, r4dx::transcribe::FormatVtt(res.segments, spk));
        if (args.formats.json) {
          WriteTextFileUtf8(tgt.json,
                            r4dx::transcribe::FormatJson(file, args.model_dir, res.duration_sec,
                                                         res.chunks, res.segments));
        }
      } else {
        if (files.size() > 1) {
          std::printf("==> %s <==\n", file.c_str());
        }
        if (args.formats.txt) {
          std::printf("%s", r4dx::transcribe::FormatTxt(res.segments).c_str());
        } else if (args.formats.srt) {
          std::printf("%s", r4dx::transcribe::FormatSrt(res.segments, spk).c_str());
        } else if (args.formats.vtt) {
          std::printf("%s", r4dx::transcribe::FormatVtt(res.segments, spk).c_str());
        } else if (args.formats.json) {
          std::printf("%s", r4dx::transcribe::FormatJson(file, args.model_dir, res.duration_sec,
                                                         res.chunks, res.segments)
                                .c_str());
        }
      }

      if (args.stats) {
        const double total_s =
            (res.total_encode_ms + res.total_prefill_ms + res.total_decode_ms) / 1000.0;
        const double rtf = (res.duration_sec > 0.0) ? (total_s / res.duration_sec) : 0.0;
        const double dec_tps = (res.total_decode_ms > 0.0)
                                   ? (res.total_generated_tokens / (res.total_decode_ms / 1000.0))
                                   : 0.0;
        std::fprintf(stderr,
                     "  [stats] audio=%.2fs chunks=%zu prompt_tok=%d gen_tok=%d "
                     "encode=%.1fms prefill=%.1fms decode=%.1fms (%.1f tok/s) RTF=%.4f\n",
                     res.duration_sec, res.chunks.size(), res.total_prompt_tokens,
                     res.total_generated_tokens, res.total_encode_ms, res.total_prefill_ms,
                     res.total_decode_ms, dec_tps, rtf);
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
  return 0;
}
