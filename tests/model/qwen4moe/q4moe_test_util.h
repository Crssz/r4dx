// Shared self-contained helpers for test_gpu_q4moe.cpp and test_q4moe_e2e.cpp.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "r4dx/model/qwen4moe/ngram_sidecar.h"

namespace r4dx::test_q4moe {

inline void Check(int& failures, bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  } else {
    std::printf("PASS: %s\n", what.c_str());
  }
}

inline uint16_t ToBf(float f) {
  const uint32_t u = __builtin_bit_cast(uint32_t, f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline std::vector<uint16_t> RandBf16(size_t n, std::mt19937& rng, float sd = 0.05f) {
  std::normal_distribution<float> nd(0.0f, sd);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = ToBf(nd(rng));
  return out;
}

inline std::string HexLower(const std::array<uint8_t, 32>& d) {
  static const char* kHex = "0123456789abcdef";
  std::string s;
  for (uint8_t b : d) {
    s.push_back(kHex[b >> 4]);
    s.push_back(kHex[b & 15]);
  }
  return s;
}

struct SidecarInfo {
  std::filesystem::path path;
  std::string sha_hex;
  uint64_t rows = 0;
  std::vector<uint8_t> body;
};

inline SidecarInfo WriteTestSidecar256(const std::filesystem::path& path, uint64_t rows, int64_t eos_id) {
  using r4dx::model::qwen4moe::NgramSidecar;
  using r4dx::model::qwen4moe::NgramSidecarHeader;
  constexpr size_t kHeaderBytes = NgramSidecarHeader::kHeaderBytes;
  constexpr uint32_t kHeadDim = 128;
  constexpr uint32_t kRowBytes = kHeadDim * 2;
  std::vector<uint8_t> body(rows * kRowBytes);
  for (size_t i = 0; i < body.size(); ++i) body[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);

  std::vector<uint8_t> hdr(kHeaderBytes, 0);
  size_t off = 0;
  auto put = [&](const void* p, size_t n) {
    std::memcpy(hdr.data() + off, p, n);
    off += n;
  };
  auto put32 = [&](uint32_t v) { put(&v, 4); };
  auto put64 = [&](uint64_t v) { put(&v, 8); };
  auto puti64 = [&](int64_t v) { put(&v, 8); };

  put("R4DXNGRM", 8);
  put32(1);
  put64(rows);
  put32(kRowBytes);
  put32(16);
  put32(kHeadDim);
  put32(3);
  put32(8);
  puti64(eos_id);
  put64(1234);
  for (int i = 0; i < 3; ++i) puti64(101 + i * 2);
  const uint64_t per_head = rows / 16;
  for (int i = 0; i < 16; ++i) put64(static_cast<uint64_t>(i) * per_head);
  for (int i = 0; i < 16; ++i) put64(per_head);
  put64(rows);

  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    f.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
  }
  const NgramSidecar sc0 = NgramSidecar::Open(path);
  const std::array<uint8_t, 32> digest = sc0.ComputeBodySha256();
  {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(344);
    f.write(reinterpret_cast<const char*>(digest.data()), 32);
  }
  return {path, HexLower(digest), rows, std::move(body)};
}

}  // namespace r4dx::test_q4moe
