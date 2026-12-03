#include "cli_args.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <string>

namespace r4dx::transcribe {
namespace {

std::string ToLower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

OutputFormats ParseFormats(const std::string& spec) {
  OutputFormats fmt{};
  fmt.txt = false;
  std::stringstream ss(spec);
  std::string item;
  bool any = false;
  while (std::getline(ss, item, ',')) {
    item = ToLower(item);
    if (item.empty()) continue;
    any = true;
    if (item == "txt") {
      fmt.txt = true;
    } else if (item == "srt") {
      fmt.srt = true;
    } else if (item == "vtt") {
      fmt.vtt = true;
    } else if (item == "json") {
      fmt.json = true;
    } else if (item == "all") {
      fmt.txt = fmt.srt = fmt.vtt = fmt.json = true;
    } else {
      throw std::runtime_error("Unknown --format token '" + item +
                               "' (expected txt, srt, vtt, json, or all)");
    }
  }
  if (!any) {
    throw std::runtime_error("--format cannot be empty");
  }
  return fmt;
}

bool ParseBoolVal(const std::string& val, const char* flag) {
  const std::string v = ToLower(val);
  if (v == "on" || v == "true" || v == "1" || v == "yes") return true;
  if (v == "off" || v == "false" || v == "0" || v == "no") return false;
  throw std::runtime_error(std::string(flag) + ": expected on|off (got '" + val + "')");
}

int ParseIntVal(const std::string& val, const char* flag) {
  size_t idx = 0;
  int v = 0;
  try {
    v = std::stoi(val, &idx);
  } catch (...) {
    throw std::runtime_error(std::string(flag) + ": invalid integer '" + val + "'");
  }
  if (idx != val.size()) {
    throw std::runtime_error(std::string(flag) + ": invalid integer '" + val + "'");
  }
  return v;
}

double ParseDoubleVal(const std::string& val, const char* flag) {
  size_t idx = 0;
  double v = 0.0;
  try {
    v = std::stod(val, &idx);
  } catch (...) {
    throw std::runtime_error(std::string(flag) + ": invalid number '" + val + "'");
  }
  if (idx != val.size()) {
    throw std::runtime_error(std::string(flag) + ": invalid number '" + val + "'");
  }
  return v;
}

}  // namespace

TranscribeCliArgs ParseTranscribeCliArgs(int argc, char** argv) {
  TranscribeCliArgs args;
  bool format_set = false;

  auto need_val = [&](int& i, const char* flag) -> std::string {
    if (i + 1 >= argc) {
      throw std::runtime_error(std::string("Missing value for ") + flag);
    }
    return argv[++i];
  };

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      args.show_help = true;
      return args;
    } else if (a == "--model") {
      args.model_dir = need_val(i, "--model");
    } else if (a == "--device") {
      args.device_id = ParseIntVal(need_val(i, "--device"), "--device");
    } else if (a == "-o" || a == "--output") {
      args.output_path = need_val(i, "--output");
    } else if (a == "--output-dir") {
      args.output_dir = need_val(i, "--output-dir");
    } else if (a == "--in-place") {
      args.in_place = true;
    } else if (a == "--format") {
      args.formats = ParseFormats(need_val(i, "--format"));
      format_set = true;
    } else if (a == "--no-speaker-prefix") {
      args.no_speaker_prefix = true;
    } else if (a == "-r" || a == "--recursive") {
      args.recursive = true;
    } else if (a == "--skip-existing") {
      args.skip_existing = true;
    } else if (a == "--chunk-sec") {
      args.chunk_sec = ParseDoubleVal(need_val(i, "--chunk-sec"), "--chunk-sec");
    } else if (a == "--min-chunk-sec") {
      args.min_chunk_sec = ParseDoubleVal(need_val(i, "--min-chunk-sec"), "--min-chunk-sec");
    } else if (a == "--max-chunk-sec") {
      args.max_chunk_sec = ParseDoubleVal(need_val(i, "--max-chunk-sec"), "--max-chunk-sec");
    } else if (a == "--fixed-chunks") {
      args.fixed_chunks = true;
    } else if (a == "--max-new-tokens") {
      args.max_new_tokens = ParseIntVal(need_val(i, "--max-new-tokens"), "--max-new-tokens");
    } else if (a == "--repetition-penalty") {
      args.repetition_penalty =
          static_cast<float>(ParseDoubleVal(need_val(i, "--repetition-penalty"), "--repetition-penalty"));
    } else if (a == "--freq-penalty") {
      args.freq_penalty =
          static_cast<float>(ParseDoubleVal(need_val(i, "--freq-penalty"), "--freq-penalty"));
    } else if (a == "--freq-window") {
      args.freq_window = ParseIntVal(need_val(i, "--freq-window"), "--freq-window");
    } else if (a == "--loop-recovery") {
      if (i + 1 < argc) {
        const std::string next = ToLower(argv[i + 1]);
        if (next == "on" || next == "off" || next == "true" || next == "false" ||
            next == "1" || next == "0") {
          args.loop_recovery = ParseBoolVal(argv[++i], "--loop-recovery");
          continue;
        }
      }
      args.loop_recovery = true;
    } else if (a == "--no-loop-recovery") {
      args.loop_recovery = false;
    } else if (a == "--prompt") {
      args.prompt = need_val(i, "--prompt");
    } else if (a == "--ffmpeg") {
      args.ffmpeg_path = need_val(i, "--ffmpeg");
    } else if (a == "--stats") {
      args.stats = true;
    } else if (a == "--quiet") {
      args.quiet = true;
    } else if (a == "--") {
      for (int j = i + 1; j < argc; ++j) args.inputs.emplace_back(argv[j]);
      break;
    } else if (!a.empty() && a[0] == '-') {
      throw std::runtime_error("Unknown option: " + a);
    } else {
      args.inputs.push_back(a);
    }
  }

  if (args.inputs.empty()) {
    throw std::runtime_error("At least one input audio/video file or directory is required");
  }
  if (args.device_id < 0) {
    throw std::runtime_error("--device must be >= 0");
  }
  if (args.min_chunk_sec <= 0.0 || args.chunk_sec < args.min_chunk_sec ||
      args.max_chunk_sec < args.chunk_sec) {
    throw std::runtime_error("Chunk durations must satisfy 0 < min-chunk-sec <= chunk-sec <= max-chunk-sec");
  }
  if (args.max_new_tokens <= 0) {
    throw std::runtime_error("--max-new-tokens must be > 0");
  }
  if (args.repetition_penalty <= 0.0f) {
    throw std::runtime_error("--repetition-penalty must be > 0");
  }
  if (args.freq_penalty < 0.0f) {
    throw std::runtime_error("--freq-penalty must be >= 0");
  }
  if (args.freq_window <= 0) {
    throw std::runtime_error("--freq-window must be > 0");
  }
  if (!args.output_path.empty() && !args.output_dir.empty()) {
    throw std::runtime_error("--output and --output-dir cannot be used together");
  }
  if (!args.output_path.empty() && args.in_place) {
    throw std::runtime_error("--output and --in-place cannot be used together");
  }
  if (!args.output_dir.empty() && args.in_place) {
    throw std::runtime_error("--output-dir and --in-place cannot be used together");
  }
  if (!format_set && !args.output_path.empty()) {
    // Infer format from -o extension when --format was not explicitly passed.
    const size_t dot = args.output_path.find_last_of('.');
    if (dot != std::string::npos) {
      const std::string ext = ToLower(args.output_path.substr(dot));
      if (ext == ".srt") {
        args.formats = OutputFormats{false, true, false, false};
      } else if (ext == ".vtt") {
        args.formats = OutputFormats{false, false, true, false};
      } else if (ext == ".json") {
        args.formats = OutputFormats{false, false, false, true};
      }
    }
  }
  if (!args.output_path.empty() && args.formats.Count() > 1) {
    throw std::runtime_error("--output cannot be used with multiple formats (use --output-dir or --in-place)");
  }

  return args;
}

std::string TranscribeUsageText(const char* prog_name) {
  std::ostringstream oss;
  oss << "Usage: " << (prog_name ? prog_name : "r4dx-transcribe")
      << " [options] <audio/video file or folder>...\n\n"
      << "Transcribe and speaker-diarize Japanese audio/video with jaykwok/MOSS-Transcribe-Diarize-JA-NSFW\n"
      << "natively on AMD RDNA4 (gfx1201) via HIP.\n\n"
      << "Model & Device:\n"
      << "  --model <dir>               HF checkpoint directory (default: "
      << Utf8ModelsPath("MOSS-Transcribe-Diarize-JA-NSFW") << ")\n"
      << "  --device <id>               HIP device ordinal (default: 0)\n\n"
      << "Input & Output:\n"
      << "  -o, --output <file>         Write single output file (default: stdout for single txt/srt/vtt/json)\n"
      << "  --output-dir <dir>          Write per-input outputs into <dir> (ideal for batch folders)\n"
      << "  --in-place                  Write outputs alongside each input file\n"
      << "  --format <list>             txt, srt, vtt, json, all, or comma-separated (default: txt)\n"
      << "  --no-speaker-prefix         Omit [S01] / <v S01> tags in SRT and VTT subtitles\n"
      << "  -r, --recursive             Recurse into subdirectories when an input is a folder\n"
      << "  --skip-existing             Skip inputs whose target output file(s) already exist\n\n"
      << "Chunking & Decoding:\n"
      << "  --chunk-sec <sec>           Target chunk length in seconds (default: 120)\n"
      << "  --min-chunk-sec <sec>       Minimum chunk length (default: 30)\n"
      << "  --max-chunk-sec <sec>       Maximum chunk length (default: 180)\n"
      << "  --fixed-chunks              Disable silence-valley cut search\n"
      << "  --max-new-tokens <N>        Max generated tokens per chunk (default: 2048)\n"
      << "  --repetition-penalty <P>    HF repetition penalty (default: 1.10)\n"
      << "  --freq-penalty <alpha>      Recent-window content-token penalty (default: 0.0)\n"
      << "  --freq-window <N>           Recent token window for freq penalty (default: 160)\n"
      << "  --loop-recovery [on|off]    Retry with freq penalty / bisect on loop (default: on)\n"
      << "  --no-loop-recovery          Disable automatic loop recovery\n"
      << "  --prompt <text>             User instruction text\n"
      << "  --ffmpeg <path>             ffmpeg executable path (default: ffmpeg)\n\n"
      << "Diagnostics:\n"
      << "  --stats                     Print encode/prefill/decode timings and RTF to stderr\n"
      << "  --quiet                     Suppress progress messages on stderr\n"
      << "  -h, --help                  Show this help\n";
  return oss.str();
}

}  // namespace r4dx::transcribe
