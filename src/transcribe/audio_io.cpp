#include "audio_io.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio_wav.h"
#include "mel.hpp"
#include "utf8_path.hpp"

namespace r4dx::transcribe {
namespace {

namespace fs = std::filesystem;

std::string ToLowerAscii(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

std::wstring QuoteWinArg(const std::wstring& arg) {
  if (arg.empty()) return L"\"\"";
  if (arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
  std::wstring out = L"\"";
  for (auto it = arg.begin();; ++it) {
    size_t backslashes = 0;
    while (it != arg.end() && *it == L'\\') {
      ++it;
      ++backslashes;
    }
    if (it == arg.end()) {
      out.append(backslashes * 2, L'\\');
      break;
    } else if (*it == L'"') {
      out.append(backslashes * 2 + 1, L'\\');
      out.push_back(L'"');
    } else {
      out.append(backslashes, L'\\');
      out.push_back(*it);
    }
  }
  out.push_back(L'"');
  return out;
}

bool TryLoadNativeWav16k(const fs::path& p, LoadedAudio& out) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streamoff sz = f.tellg();
  if (sz <= 0) return false;
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) return false;

  r4dx::audio::WavAudio wav = r4dx::audio::DecodeWav(bytes.data(), bytes.size());
  if (wav.sample_rate != kSampleRate) {
    return false;  // Let ffmpeg resample cleanly.
  }
  out.sample_rate = wav.sample_rate;
  out.samples = std::move(wav.samples);
  return true;
}

LoadedAudio LoadViaFfmpeg(const std::string& path, const std::string& ffmpeg_path) {
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;

  HANDLE out_read = nullptr, out_write = nullptr;
  HANDLE err_read = nullptr, err_write = nullptr;
  if (!CreatePipe(&out_read, &out_write, &sa, 0)) {
    throw std::runtime_error("LoadAudioFile: CreatePipe(stdout) failed");
  }
  if (!CreatePipe(&err_read, &err_write, &sa, 0)) {
    CloseHandle(out_read);
    CloseHandle(out_write);
    throw std::runtime_error("LoadAudioFile: CreatePipe(stderr) failed");
  }
  SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
  SetHandleInformation(err_read, HANDLE_FLAG_INHERIT, 0);

  const std::wstring exe_w = Utf8ToWide(ffmpeg_path);
  std::wstring path_w = Utf8ToWide(path);
  if (!path_w.empty() && path_w[0] == L'-') {
    path_w = L".\\" + path_w;
  }
  std::wstring cmd = QuoteWinArg(exe_w) +
                     L" -nostdin -v error -i " + QuoteWinArg(path_w) +
                     L" -vn -ac 1 -ar 16000 -f f32le pipe:1";

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdOutput = out_write;
  si.hStdError = err_write;
  si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                                 CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
  CloseHandle(out_write);
  CloseHandle(err_write);

  if (!ok) {
    const DWORD err = GetLastError();
    CloseHandle(out_read);
    CloseHandle(err_read);
    throw std::runtime_error("LoadAudioFile: failed to launch '" + ffmpeg_path +
                             "' (Win32 error " + std::to_string(err) +
                             "). Install ffmpeg or pass --ffmpeg <path>.");
  }

  std::string err_text;
  std::thread err_thread([&]() {
    char buf[4096];
    DWORD got = 0;
    while (ReadFile(err_read, buf, sizeof(buf), &got, nullptr) && got > 0) {
      err_text.append(buf, got);
    }
  });

  std::vector<uint8_t> raw_bytes;
  uint8_t buf[65536];
  DWORD got = 0;
  while (ReadFile(out_read, buf, sizeof(buf), &got, nullptr) && got > 0) {
    raw_bytes.insert(raw_bytes.end(), buf, buf + got);
  }

  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD exit_code = 1;
  GetExitCodeProcess(pi.hProcess, &exit_code);
  err_thread.join();

  CloseHandle(out_read);
  CloseHandle(err_read);
  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);

  if (exit_code != 0) {
    throw std::runtime_error("ffmpeg exited with code " + std::to_string(exit_code) +
                             " for '" + path + "'" +
                             (err_text.empty() ? "" : ": " + err_text));
  }
  if (raw_bytes.size() < sizeof(float)) {
    throw std::runtime_error("LoadAudioFile: decoded zero audio samples from '" + path + "'");
  }

  const size_t n_samples = raw_bytes.size() / sizeof(float);
  LoadedAudio audio;
  audio.sample_rate = kSampleRate;
  audio.samples.resize(n_samples);
  std::memcpy(audio.samples.data(), raw_bytes.data(), n_samples * sizeof(float));
  return audio;
}

}  // namespace

bool IsSupportedMediaExtension(const std::string& ext) {
  std::string e = ToLowerAscii(ext);
  if (!e.empty() && e[0] != '.') e = "." + e;
  static const char* const kExts[] = {
      ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma",
      ".mp4", ".mkv", ".webm", ".mov", ".avi", ".ts",  ".m4v",  ".flv",
  };
  for (const char* k : kExts) {
    if (e == k) return true;
  }
  return false;
}

LoadedAudio LoadAudioFile(const std::string& path, const std::string& ffmpeg_path) {
  const fs::path p(Utf8ToWide(path));
  if (!fs::exists(p)) {
    throw std::runtime_error("LoadAudioFile: file does not exist: " + path);
  }
  if (ToLowerAscii(WideToUtf8(p.extension().wstring())) == ".wav") {
    LoadedAudio wav;
    try {
      if (TryLoadNativeWav16k(p, wav)) {
        return wav;
      }
    } catch (...) {
      // Fall back to ffmpeg for unusual WAV variants if needed.
    }
  }
  return LoadViaFfmpeg(path, ffmpeg_path);
}

std::vector<std::string> CollectMediaFiles(const std::vector<std::string>& inputs, bool recursive) {
  std::vector<std::string> files;
  for (const std::string& in : inputs) {
    const fs::path p(Utf8ToWide(in));
    if (!fs::exists(p)) {
      throw std::runtime_error("Input path does not exist: " + in);
    }
    if (fs::is_regular_file(p)) {
      files.push_back(WideToUtf8(p.wstring()));
    } else if (fs::is_directory(p)) {
      if (recursive) {
        for (const auto& ent : fs::recursive_directory_iterator(p)) {
          if (ent.is_regular_file() &&
              IsSupportedMediaExtension(WideToUtf8(ent.path().extension().wstring()))) {
            files.push_back(WideToUtf8(ent.path().wstring()));
          }
        }
      } else {
        for (const auto& ent : fs::directory_iterator(p)) {
          if (ent.is_regular_file() &&
              IsSupportedMediaExtension(WideToUtf8(ent.path().extension().wstring()))) {
            files.push_back(WideToUtf8(ent.path().wstring()));
          }
        }
      }
    }
  }
  std::sort(files.begin(), files.end());
  files.erase(std::unique(files.begin(), files.end()), files.end());
  return files;
}

}  // namespace r4dx::transcribe
