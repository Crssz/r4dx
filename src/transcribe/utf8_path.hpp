// src/transcribe/utf8_path.hpp -- UTF-8 <-> UTF-16 / std::filesystem::path helpers for Windows Unicode paths.
#pragma once

#include <filesystem>
#include <string>

namespace r4dx::transcribe {

// Converts UTF-8 string to UTF-16 wstring (falls back to CP_ACP if input is invalid UTF-8).
std::wstring Utf8ToWide(const std::string& s);

// Converts UTF-16 wstring to UTF-8 string.
std::string WideToUtf8(const std::wstring& w);

// Constructs a std::filesystem::path from a UTF-8 string without ACP mangling on Windows.
inline std::filesystem::path Utf8ToPath(const std::string& s) {
#ifdef _WIN32
  return std::filesystem::path(Utf8ToWide(s));
#else
  return std::filesystem::path(s);
#endif
}

// Extracts a UTF-8 string from a std::filesystem::path without ACP encoding exceptions.
inline std::string PathToUtf8(const std::filesystem::path& p) {
#ifdef _WIN32
  return WideToUtf8(p.wstring());
#else
  return p.string();
#endif
}

// Reads R4DX_MODELS_ROOT as UTF-8 (using _wdupenv_s on Windows), defaulting to "E:\\models".
std::string Utf8ModelsRoot();

// <Utf8ModelsRoot()>\<rel> with platform separators.
std::string Utf8ModelsPath(const std::string& rel);

}  // namespace r4dx::transcribe
