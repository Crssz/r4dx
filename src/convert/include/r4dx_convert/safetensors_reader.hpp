// r4dx_convert::SafetensorsReader -- memory-mapped reader for one .safetensors shard, plus
// ShardedModel which follows a model.safetensors.index.json across every shard and opens each
// shard's mapping lazily (so a --layers N run that only touches a handful of shards never maps
// the rest -- streaming per-tensor reads over a partially-downloaded checkpoint, per the task
// brief).
#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX  // windows.h's min/max macros shadow std::min/std::max otherwise
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"

namespace r4dx_convert {

#ifdef _WIN32
using FileHandle = HANDLE;
inline const FileHandle kInvalidFileHandle = INVALID_HANDLE_VALUE;
inline void CloseFileHandle(FileHandle h) {
  if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
}
#else
using FileHandle = int;
inline constexpr FileHandle kInvalidFileHandle = -1;
inline void CloseFileHandle(FileHandle h) {
  if (h >= 0) ::close(h);
}
#endif

// Byte width of one element for the dtypes this checkpoint format can carry. Returns 0 for an
// unrecognized dtype, which callers treat as "skip the element-count cross-check" rather than a
// hard error (an unknown-but-in-bounds tensor is not this reader's problem to reject).
inline uint64_t SafetensorsDtypeSize(const std::string& dtype) {
  if (dtype == "BF16" || dtype == "F16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
  return 0;
}

struct TensorMeta {
  std::string dtype;            // "BF16", "F32", ...
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // byte offsets into the shard's data region

  int64_t ElemCount() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

inline std::string WideToUtf8(const std::wstring& w) {
  if (w.empty()) return std::string();
#ifdef _WIN32
  int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0,
                                 nullptr, nullptr);
  std::string s(len, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr,
                       nullptr);
  return s;
#else
  std::string s;
  s.reserve(w.size());
  for (wchar_t wc : w) {
    uint32_t cp = static_cast<uint32_t>(wc);
    if (cp < 0x80u) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
      s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
      s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
      s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }
  return s;
#endif
}

inline std::wstring Utf8ToWide(const std::string& s) {
  if (s.empty()) return L"";
#ifdef _WIN32
  int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring w(len, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
  return w;
#else
  std::wstring w;
  w.reserve(s.size());
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    uint32_t cp = 0;
    uint8_t b = p[i];
    if (b < 0x80u) {
      cp = b;
      ++i;
    } else if ((b & 0xE0u) == 0xC0u && i + 1 < n) {
      cp = ((b & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
      i += 2;
    } else if ((b & 0xF0u) == 0xE0u && i + 2 < n) {
      cp = ((b & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu);
      i += 3;
    } else if ((b & 0xF8u) == 0xF0u && i + 3 < n) {
      cp = ((b & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) | ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
      i += 4;
    } else {
      cp = b;
      ++i;
    }
    w.push_back(static_cast<wchar_t>(cp));
  }
  return w;
#endif
}

inline std::filesystem::path Utf8ToPath(const std::string& s) {
#ifdef _WIN32
  return std::filesystem::path(Utf8ToWide(s));
#else
  return std::filesystem::path(s);
#endif
}

// One memory-mapped .safetensors file.
class SafetensorsReader {
 public:
  explicit SafetensorsReader(const std::wstring& path) : path_(path), path_display_(WideToUtf8(path)) {
    try {
      Open(path);
    } catch (...) {
      Release();  // a throwing constructor never runs the destructor
      throw;
    }
  }

  ~SafetensorsReader() { Release(); }

  SafetensorsReader(const SafetensorsReader&) = delete;
  SafetensorsReader& operator=(const SafetensorsReader&) = delete;

 private:
  void Release() {
#ifdef _WIN32
    if (view_) UnmapViewOfFile(view_);
    if (mapping_) CloseHandle(mapping_);
    if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    mapping_ = nullptr;
    file_ = INVALID_HANDLE_VALUE;
#else
    if (view_ && view_ != MAP_FAILED && file_size_ > 0) {
      ::munmap(const_cast<uint8_t*>(view_), static_cast<size_t>(file_size_));
    }
    if (file_ >= 0) ::close(file_);
    file_ = -1;
#endif
    view_ = nullptr;
    view_atomic_.store(nullptr, std::memory_order_relaxed);
  }

  void EnsureMapped() const {
    if (view_atomic_.load(std::memory_order_acquire) != nullptr) return;
    std::lock_guard<std::mutex> lk(map_mu_);
    if (view_atomic_.load(std::memory_order_relaxed) != nullptr) return;
#ifdef _WIN32
    mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping_) throw std::runtime_error("safetensors: CreateFileMappingW failed");
    view_ = static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
    if (!view_) throw std::runtime_error("safetensors: MapViewOfFile failed");
#else
    void* p = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, file_, 0);
    if (p == MAP_FAILED) throw std::runtime_error("safetensors: mmap failed for " + path_display_);
    view_ = static_cast<const uint8_t*>(p);
#endif
    view_atomic_.store(view_, std::memory_order_release);
  }

  void ValidateAndInsert(const std::string& key, TensorMeta m) {
    if (m.end < m.begin) {
      throw std::runtime_error("safetensors: tensor '" + key + "' in " + path_display_ +
                                " has data_offsets end < begin (" + std::to_string(m.end) + " < " +
                                std::to_string(m.begin) + ")");
    }
    if (m.end > file_size_ - data_start_) {
      throw std::runtime_error(
          "safetensors: tensor '" + key + "' in " + path_display_ + " needs bytes [" +
          std::to_string(data_start_ + m.begin) + "," + std::to_string(data_start_ + m.end) +
          ") but the file is only " + std::to_string(file_size_) +
          " bytes -- shard is truncated or still downloading");
    }
    for (int64_t d : m.shape) {
      if (d < 0) {
        throw std::runtime_error("safetensors: tensor '" + key + "' in " + path_display_ +
                                  " has a negative shape dimension");
      }
    }
    const uint64_t dsize = SafetensorsDtypeSize(m.dtype);
    if (dsize != 0) {
      const uint64_t expected = static_cast<uint64_t>(m.ElemCount()) * dsize;
      if (m.end - m.begin != expected) {
        throw std::runtime_error(
            "safetensors: tensor '" + key + "' in " + path_display_ + " has byte span " +
            std::to_string(m.end - m.begin) + " but shape*dtype implies " +
            std::to_string(expected) + " bytes (dtype " + m.dtype + ")");
      }
    }
    tensors_.emplace(key, std::move(m));
  }

  static void SkipWs(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }

  static bool ParsePlainString(const char*& p, const char* end, std::string_view& out) {
    if (p >= end || *p != '"') return false;
    ++p;
    const char* start = p;
    while (p < end) {
      const unsigned char c = static_cast<unsigned char>(*p);
      if (c == '"') {
        out = std::string_view(start, static_cast<size_t>(p - start));
        ++p;
        return true;
      }
      if (c == '\\' || c < 0x20) return false;
      ++p;
    }
    return false;
  }

  static bool SkipJsonString(const char*& p, const char* end) {
    if (p >= end || *p != '"') return false;
    ++p;
    while (p < end) {
      const char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        ++p;
      }
    }
    return false;
  }

  static bool SkipJsonValue(const char*& p, const char* end) {
    SkipWs(p, end);
    if (p >= end) return false;
    const char c = *p;
    if (c == '"') return SkipJsonString(p, end);
    if (c == '{' || c == '[') {
      int depth = 0;
      while (p < end) {
        const char ch = *p;
        if (ch == '"') {
          if (!SkipJsonString(p, end)) return false;
          continue;
        }
        if (ch == '{' || ch == '[') {
          ++depth;
        } else if (ch == '}' || ch == ']') {
          --depth;
          if (depth == 0) {
            ++p;
            return true;
          }
        }
        ++p;
      }
      return false;
    }
    while (p < end) {
      const char ch = *p;
      if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
      ++p;
    }
    return true;
  }

  static bool ParseU64(const char*& p, const char* end, uint64_t& out) {
    SkipWs(p, end);
    if (p >= end || *p < '0' || *p > '9') return false;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
      const uint64_t d = static_cast<uint64_t>(*p - '0');
      if (v > (UINT64_MAX - d) / 10) return false;
      v = v * 10 + d;
      ++p;
    }
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) return false;
    out = v;
    return true;
  }

  static bool ParseI64(const char*& p, const char* end, int64_t& out) {
    SkipWs(p, end);
    if (p >= end) return false;
    bool neg = false;
    if (*p == '-') {
      neg = true;
      ++p;
    }
    if (p >= end || *p < '0' || *p > '9') return false;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
      const uint64_t d = static_cast<uint64_t>(*p - '0');
      if (v > (UINT64_MAX - d) / 10) return false;
      v = v * 10 + d;
      ++p;
    }
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) return false;
    if (neg) {
      if (v > static_cast<uint64_t>(INT64_MAX) + 1) return false;
      out = v == static_cast<uint64_t>(INT64_MAX) + 1 ? INT64_MIN : -static_cast<int64_t>(v);
    } else {
      if (v > static_cast<uint64_t>(INT64_MAX)) return false;
      out = static_cast<int64_t>(v);
    }
    return true;
  }

  bool ParseHeaderFast() {
    tensors_.clear();
    metadata_json_.clear();
    tensors_.reserve(std::max<size_t>(64, header_json_.size() / 110));
    const char* p = header_json_.data();
    const char* const end = p + header_json_.size();
    SkipWs(p, end);
    if (p >= end || *p != '{') return false;
    ++p;
    SkipWs(p, end);
    if (p < end && *p == '}') {
      ++p;
      SkipWs(p, end);
      return p == end;
    }
    while (p < end) {
      std::string_view key;
      if (!ParsePlainString(p, end, key)) return false;
      SkipWs(p, end);
      if (p >= end || *p != ':') return false;
      ++p;
      SkipWs(p, end);
      if (key == "__metadata__") {
        const char* const val_start = p;
        if (!SkipJsonValue(p, end)) return false;
        metadata_json_.assign(val_start, static_cast<size_t>(p - val_start));
      } else {
        if (p >= end || *p != '{') return false;
        ++p;
        SkipWs(p, end);
        TensorMeta m;
        bool has_dtype = false, has_shape = false, has_offsets = false;
        if (p < end && *p == '}') return false;
        while (p < end) {
          std::string_view field;
          if (!ParsePlainString(p, end, field)) return false;
          SkipWs(p, end);
          if (p >= end || *p != ':') return false;
          ++p;
          SkipWs(p, end);
          if (field == "dtype") {
            std::string_view dt;
            if (!ParsePlainString(p, end, dt)) return false;
            m.dtype.assign(dt.data(), dt.size());
            has_dtype = true;
          } else if (field == "shape") {
            if (p >= end || *p != '[') return false;
            ++p;
            SkipWs(p, end);
            m.shape.clear();
            if (p < end && *p != ']') {
              while (p < end) {
                int64_t dim = 0;
                if (!ParseI64(p, end, dim)) return false;
                m.shape.push_back(dim);
                SkipWs(p, end);
                if (p < end && *p == ',') {
                  ++p;
                  continue;
                }
                break;
              }
            }
            if (p >= end || *p != ']') return false;
            ++p;
            has_shape = true;
          } else if (field == "data_offsets") {
            if (p >= end || *p != '[') return false;
            ++p;
            if (!ParseU64(p, end, m.begin)) return false;
            SkipWs(p, end);
            if (p >= end || *p != ',') return false;
            ++p;
            if (!ParseU64(p, end, m.end)) return false;
            SkipWs(p, end);
            if (p >= end || *p != ']') return false;
            ++p;
            has_offsets = true;
          } else {
            if (!SkipJsonValue(p, end)) return false;
          }
          SkipWs(p, end);
          if (p < end && *p == ',') {
            ++p;
            SkipWs(p, end);
            continue;
          }
          if (p < end && *p == '}') {
            ++p;
            break;
          }
          return false;
        }
        if (!has_dtype || !has_shape || !has_offsets) return false;
        ValidateAndInsert(std::string(key), std::move(m));
      }
      SkipWs(p, end);
      if (p < end && *p == ',') {
        ++p;
        SkipWs(p, end);
        continue;
      }
      if (p < end && *p == '}') {
        ++p;
        SkipWs(p, end);
        return p == end;
      }
      return false;
    }
    return false;
  }

  void ParseHeaderSlow() {
    tensors_.clear();
    metadata_json_.clear();
    nlohmann::json j = nlohmann::json::parse(header_json_);
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (it.key() == "__metadata__") {
        metadata_json_ = it.value().dump();
        continue;
      }
      TensorMeta m;
      m.dtype = it.value().at("dtype").get<std::string>();
      for (auto& d : it.value().at("shape")) m.shape.push_back(d.get<int64_t>());
      auto off = it.value().at("data_offsets");
      m.begin = off.at(0).get<uint64_t>();
      m.end = off.at(1).get<uint64_t>();
      ValidateAndInsert(it.key(), std::move(m));
    }
  }

  void Open(const std::wstring& path) {
#ifdef _WIN32
    file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("safetensors: cannot open shard (CreateFileW failed)");
    }
    LARGE_INTEGER sz{};
    GetFileSizeEx(file_, &sz);
    file_size_ = static_cast<uint64_t>(sz.QuadPart);
#else
    (void)path;
    file_ = ::open(path_display_.c_str(), O_RDONLY);
    if (file_ < 0) {
      throw std::runtime_error("safetensors: cannot open shard (" + path_display_ + ")");
    }
    struct stat st{};
    if (::fstat(file_, &st) != 0) {
      throw std::runtime_error("safetensors: fstat failed for " + path_display_);
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
#endif

    if (file_size_ < 8) throw std::runtime_error("safetensors: file too small for header");
    uint64_t header_len = 0;
    ReadAt(file_, 0, 8, &header_len);
    if (header_len > file_size_ - 8) throw std::runtime_error("safetensors: header length overruns file");

    header_json_.resize(static_cast<size_t>(header_len));
    if (header_len > 0) ReadAt(file_, 8, header_len, header_json_.data());
    data_start_ = 8 + header_len;
    if (!ParseHeaderFast()) ParseHeaderSlow();
  }

 public:
  static FileHandle OpenSequentialHandle(const std::wstring& path) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("safetensors: cannot open shard for sequential read (" + WideToUtf8(path) + ")");
    }
    return h;
#else
    const std::string p = WideToUtf8(path);
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("safetensors: cannot open shard for sequential read (" + p + ")");
    }
#ifdef POSIX_FADV_SEQUENTIAL
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    return fd;
#endif
  }

  static void ReadAt(FileHandle h, uint64_t file_offset, uint64_t bytes, void* dst) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
#ifdef _WIN32
    while (done < bytes) {
      const uint64_t rem = bytes - done;
      const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(rem, 64ull << 20));
      const uint64_t off = file_offset + done;
      OVERLAPPED ov{};
      ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFu);
      ov.OffsetHigh = static_cast<DWORD>(off >> 32);
      DWORD got = 0;
      if (!ReadFile(h, out + done, chunk, &got, &ov) || got != chunk) {
        throw std::runtime_error("safetensors: ReadFile failed or hit unexpected EOF at offset " +
                                 std::to_string(off));
      }
      done += got;
    }
#else
    while (done < bytes) {
      const uint64_t rem = bytes - done;
      const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, 64ull << 20));
      const uint64_t off = file_offset + done;
      const ssize_t got = ::pread(h, out + done, chunk, static_cast<off_t>(off));
      if (got < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("safetensors: pread failed at offset " + std::to_string(off) + ": " +
                                 std::strerror(errno));
      }
      if (got == 0) {
        throw std::runtime_error("safetensors: pread hit unexpected EOF at offset " + std::to_string(off));
      }
      done += static_cast<uint64_t>(got);
    }
#endif
  }

  void ReadRange(uint64_t file_offset, uint64_t bytes, void* dst) const {
    if (bytes == 0) return;
    std::lock_guard<std::mutex> lk(read_mu_);
    ReadAt(file_, file_offset, bytes, dst);
  }

  void ReadTensor(const std::string& name, void* dst) const {
    const auto& m = tensors_.at(name);
    ReadRange(data_start_ + m.begin, m.end - m.begin, dst);
  }

  bool Has(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorMeta& Meta(const std::string& name) const { return tensors_.at(name); }
  uint64_t ByteSpan(const std::string& name) const {
    const auto& m = tensors_.at(name);
    return m.end - m.begin;
  }
  const uint8_t* Data(const std::string& name) const {
    EnsureMapped();
    const auto& m = tensors_.at(name);
    return view_ + data_start_ + m.begin;
  }
  // The shard's path and a tensor's absolute byte offset in it (header included): what a loader
  // that reads the file itself (DirectStorage, docs/direct-storage.md) needs instead of Data().
  const std::wstring& Path() const { return path_; }
  uint64_t FileOffset(const std::string& name) const { return data_start_ + tensors_.at(name).begin; }
  // The JSON header's bytes exactly as in the file.
  const std::string& HeaderJson() const { return header_json_; }
  bool HasMetadata() const { return !metadata_json_.empty(); }
  const std::string& MetadataJson() const { return metadata_json_; }
  const std::unordered_map<std::string, TensorMeta>& Tensors() const { return tensors_; }
  // Every tensor name in the file (no particular order; __metadata__ excluded).
  std::vector<std::string> Names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& kv : tensors_) out.push_back(kv.first);
    return out;
  }

 private:
  std::wstring path_;
  std::string path_display_;
  FileHandle file_ = kInvalidFileHandle;
  mutable std::mutex map_mu_;
  mutable std::mutex read_mu_;
#ifdef _WIN32
  mutable HANDLE mapping_ = nullptr;
#endif
  mutable const uint8_t* view_ = nullptr;
  mutable std::atomic<const uint8_t*> view_atomic_{nullptr};
  uint64_t file_size_ = 0;
  uint64_t data_start_ = 0;
  std::string header_json_;
  std::string metadata_json_;
  std::unordered_map<std::string, TensorMeta> tensors_;
};

// Tensors layered over a checkpoint's own (awq_source.hpp's virtual dequantised linears). With none
// installed ShardedModel is exactly what it was. An overlay tensor is an ordinary read-only 2-D (or
// N-D) tensor to every user of ShardedModel; its bytes are produced on demand.
class TensorOverlay {
 public:
  virtual ~TensorOverlay() = default;
  virtual bool Provides(const std::string& name) const = 0;
  // Provides(name) only. Shape/dtype of the tensor as the rest of the converter sees it.
  virtual const TensorMeta& Meta(const std::string& name) const = 0;
  // Provides(name) only. The whole tensor's bytes in a buffer owned by the overlay: valid only until
  // the next Data()/DataRows() of an overlay tensor on the SAME thread, and private to the calling
  // thread (any number of threads may call concurrently). Copy it before asking for another.
  virtual const uint8_t* Data(const std::string& name) const = 0;
  // Provides(name) only, 2-D: the row-major bytes of rows [row0, row0 + nrows), same lifetime rule
  // as Data(); `scratch` is the caller's buffer to build them in.
  virtual const uint8_t* DataRows(const std::string& name, int64_t row0, int64_t nrows,
                                  std::vector<uint8_t>& scratch) const = 0;
  // AllNames(): drop the checkpoint names the overlay replaces, add the ones it provides.
  virtual void RewriteNames(std::vector<std::string>& names) const = 0;
};

// Follows model.safetensors.index.json across every shard it names, opening each shard's mapping
// the first time one of its tensors is requested. A directory with no index but a single
// model.safetensors opens that file instead (all tensors, mapped at construction).
class ShardedModel {
 public:
  explicit ShardedModel(const std::string& model_dir) : model_dir_(model_dir) {
    // Wide open on Windows, matching SafetensorsReader's CreateFileW (review finding, minor: narrow
    // ifstream/fopen and CreateFileW can resolve a non-ASCII path to different files under a
    // non-UTF-8 ANSI codepage).
    const std::filesystem::path dir_path =
#ifdef _WIN32
        std::filesystem::path(Utf8ToWide(model_dir));
#else
        std::filesystem::path(model_dir);
#endif
    const std::filesystem::path index_path = dir_path / "model.safetensors.index.json";
    std::ifstream f(index_path);
    if (!f) {
      // No index: a checkpoint small enough to be one file (Huihui Gemma 4 12B is a single 23.9 GB
      // model.safetensors) has no model.safetensors.index.json. Map every tensor of that file to it;
      // the reader stays open as the one shard.
      const std::string single = "model.safetensors";
      const std::filesystem::path single_fs = dir_path / single;
      std::error_code ec;
      if (!std::filesystem::exists(single_fs, ec)) {
        throw std::runtime_error("ShardedModel: neither model.safetensors.index.json nor model.safetensors "
                                 "found in " + model_dir);
      }
#ifdef _WIN32
      auto reader = std::make_unique<SafetensorsReader>(single_fs.wstring());  // a corrupt file throws its own error
#else
      auto reader = std::make_unique<SafetensorsReader>(Utf8ToWide(single_fs.string()));  // a corrupt file throws its own error
#endif
      for (const std::string& n : reader->Names()) name_to_shard_[n] = single;
      open_shards_.emplace(single, std::move(reader));
      return;
    }
    nlohmann::json j;
    f >> j;
    const auto& weight_map = j.at("weight_map");
    for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
      name_to_shard_[it.key()] = it.value().get<std::string>();
    }
  }

  // Installed once, before any worker thread reads (the overlay is read-only afterwards).
  void SetOverlay(std::shared_ptr<const TensorOverlay> overlay) { overlay_ = std::move(overlay); }

  bool Has(const std::string& name) const {
    return name_to_shard_.count(name) != 0 || (overlay_ && overlay_->Provides(name));
  }

  const TensorMeta& Meta(const std::string& name) {
    if (overlay_ && overlay_->Provides(name)) return overlay_->Meta(name);
    return Shard(name).Meta(name);
  }
  // Whole-tensor bytes; an overlay tensor's live only until this thread's next overlay read
  // (TensorOverlay::Data).
  const uint8_t* Data(const std::string& name) {
    if (overlay_ && overlay_->Provides(name)) return overlay_->Data(name);
    return Shard(name).Data(name);
  }
  // Rows [row0, row0 + nrows) of a 2-D tensor, row-major: straight out of the mapping for a
  // checkpoint tensor (scratch untouched), built into `scratch` for an overlay tensor. Safe from
  // several threads once the tensor's shard has been opened (a prior Meta() does that).
  const uint8_t* DataRows(const std::string& name, int64_t row0, int64_t nrows,
                          std::vector<uint8_t>& scratch) {
    if (overlay_ && overlay_->Provides(name)) return overlay_->DataRows(name, row0, nrows, scratch);
    const TensorMeta& m = Shard(name).Meta(name);
    if (m.shape.size() != 2 || row0 < 0 || nrows < 0 || row0 + nrows > m.shape[0])
      throw std::runtime_error("ShardedModel::DataRows: rows [" + std::to_string(row0) + ", " +
                               std::to_string(row0 + nrows) + ") are not inside the 2-D tensor " + name);
    const uint64_t row_bytes = static_cast<uint64_t>(m.shape[1]) * SafetensorsDtypeSize(m.dtype);
    return Shard(name).Data(name) + static_cast<uint64_t>(row0) * row_bytes;
  }
  // The checkpoint's own tensor, the overlay bypassed (what an overlay builds its tensors from).
  const TensorMeta& RawMeta(const std::string& name) { return Shard(name).Meta(name); }
  const uint8_t* RawData(const std::string& name) { return Shard(name).Data(name); }

  // Every top-level tensor name in the checkpoint (all shards), for enumeration/mapping checks; with
  // an overlay, the names the overlay replaces are replaced by the ones it provides.
  std::vector<std::string> AllNames() const {
    std::vector<std::string> names;
    names.reserve(name_to_shard_.size());
    for (auto& kv : name_to_shard_) names.push_back(kv.first);
    if (overlay_) overlay_->RewriteNames(names);
    return names;
  }

 private:
  SafetensorsReader& Shard(const std::string& tensor_name) {
    auto it = name_to_shard_.find(tensor_name);
    if (it == name_to_shard_.end())
      throw std::runtime_error("ShardedModel: tensor not in index: " + tensor_name);
    const std::string& shard_file = it->second;
    auto cached = open_shards_.find(shard_file);
    if (cached != open_shards_.end()) return *cached->second;
    const std::filesystem::path shard_path =
#ifdef _WIN32
        std::filesystem::path(Utf8ToWide(model_dir_)) / shard_file;
    auto reader = std::make_unique<SafetensorsReader>(shard_path.wstring());
#else
        std::filesystem::path(model_dir_) / shard_file;
    auto reader = std::make_unique<SafetensorsReader>(Utf8ToWide(shard_path.string()));
#endif
    auto& ref = *reader;
    open_shards_.emplace(shard_file, std::move(reader));
    return ref;
  }

  std::string model_dir_;
  std::unordered_map<std::string, std::string> name_to_shard_;
  std::unordered_map<std::string, std::unique_ptr<SafetensorsReader>> open_shards_;
  std::shared_ptr<const TensorOverlay> overlay_;
};

}  // namespace r4dx_convert
