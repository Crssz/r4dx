#include "utf8_path.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cstdlib>

namespace r4dx::transcribe {

std::wstring Utf8ToWide(const std::string& s) {
  if (s.empty()) return {};
#ifdef _WIN32
  int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                                static_cast<int>(s.size()), nullptr, 0);
  UINT cp = CP_UTF8;
  DWORD flags = MB_ERR_INVALID_CHARS;
  if (len <= 0) {
    cp = CP_ACP;
    flags = 0;
    len = MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), nullptr, 0);
  }
  if (len <= 0) return std::wstring(s.begin(), s.end());
  std::wstring w(static_cast<size_t>(len), L'\0');
  MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), w.data(), len);
  return w;
#else
  return std::wstring(s.begin(), s.end());
#endif
}

std::string WideToUtf8(const std::wstring& w) {
  if (w.empty()) return {};
#ifdef _WIN32
  const int len =
      WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  if (len <= 0) return {};
  std::string s(static_cast<size_t>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr, nullptr);
  return s;
#else
  return std::string(w.begin(), w.end());
#endif
}

std::string Utf8ModelsRoot() {
  std::string root;
#ifdef _WIN32
  wchar_t* wenv = nullptr;
  size_t wlen = 0;
  if (_wdupenv_s(&wenv, &wlen, L"R4DX_MODELS_ROOT") == 0 && wenv != nullptr) {
    root = WideToUtf8(std::wstring(wenv));
  }
  std::free(wenv);
#else
  if (const char* env = std::getenv("R4DX_MODELS_ROOT")) root = env;
#endif
  if (root.empty()) {
#ifdef _WIN32
    root = "E:\\models";
#else
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
      root = std::string(home) + "/models";
    } else {
      root = "/models";
    }
#endif
  }
  while (root.size() > 1 && (root.back() == '/' || root.back() == '\\')) root.pop_back();
  return root;
}

std::string Utf8ModelsPath(const std::string& rel) {
#ifdef _WIN32
  const char sep = '\\', other = '/';
#else
  const char sep = '/', other = '\\';
#endif
  std::string out = Utf8ModelsRoot();
  if (!rel.empty()) {
    out.push_back(sep);
    for (char c : rel) out.push_back(c == other ? sep : c);
  }
  return out;
}

}  // namespace r4dx::transcribe
