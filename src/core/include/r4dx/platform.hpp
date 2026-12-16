// r4dx/platform.hpp -- small cross-platform OS/CRT helpers (no <windows.h> leak).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#endif

#ifdef _WIN32
// Declared by hand rather than through <windows.h> so Win32 macros never leak into model headers.
extern "C" __declspec(dllimport) long __stdcall SetThreadDescription(void* thread, const wchar_t* description);
extern "C" __declspec(dllimport) void* __stdcall GetCurrentThread();
#endif

namespace r4dx {

inline std::string GetEnv(const char* name) {
  std::string out;
#ifdef _MSC_VER
  char* v = nullptr;
  size_t len = 0;
  if (_dupenv_s(&v, &len, name) == 0 && v != nullptr) out = v;
  std::free(v);
#else
  if (const char* v = std::getenv(name)) out = v;
#endif
  return out;
}

inline int SetEnv(const char* name, const char* value) {
#ifdef _WIN32
  return _putenv_s(name, value != nullptr ? value : "");
#else
  if (value == nullptr || *value == '\0') return ::setenv(name, "", 1);
  return ::setenv(name, value, 1);
#endif
}

inline std::FILE* FOpen(const char* path, const char* mode) {
#ifdef _MSC_VER
  std::FILE* f = nullptr;
  if (fopen_s(&f, path, mode) != 0) return nullptr;
  return f;
#else
  return std::fopen(path, mode);
#endif
}

inline int FSeek64(std::FILE* f, int64_t offset, int whence) {
#ifdef _WIN32
  return _fseeki64(f, offset, whence);
#else
  return ::fseeko(f, static_cast<off_t>(offset), whence);
#endif
}

inline int FCommit(std::FILE* f) {
#ifdef _WIN32
  return _commit(_fileno(f));
#else
  return ::fsync(fileno(f));
#endif
}

inline bool LocalTime(std::time_t t, std::tm* out) {
#ifdef _WIN32
  return localtime_s(out, &t) == 0;
#else
  return localtime_r(&t, out) != nullptr;
#endif
}

inline bool GmTime(std::time_t t, std::tm* out) {
#ifdef _WIN32
  return gmtime_s(out, &t) == 0;
#else
  return gmtime_r(&t, out) != nullptr;
#endif
}

inline void SetCurrentThreadName(const char* name) {
  if (name == nullptr) return;
#ifdef _WIN32
  std::wstring w;
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(name); *p != 0; ++p) {
    w.push_back(static_cast<wchar_t>(*p));
  }
  (void)SetThreadDescription(GetCurrentThread(), w.c_str());
#elif defined(__linux__)
  // Linux pthread_setname_np caps names at 16 bytes including NUL.
  char buf[16];
  std::strncpy(buf, name, sizeof(buf) - 1);
  buf[sizeof(buf) - 1] = '\0';
  (void)pthread_setname_np(pthread_self(), buf);
#endif
}

}  // namespace r4dx
