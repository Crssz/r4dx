#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4dx/core/dtype.hpp"
#include "r4dx_convert/gguf_reader.hpp"

using r4dx_convert::GgmlBlockSize;
using r4dx_convert::GgmlType;
using r4dx_convert::GgmlTypeSize;
using r4dx_convert::GgufReader;

namespace {

int g_checks = 0;

void Check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void CheckNear(float got, float exp, float tol, const std::string& msg) {
  ++g_checks;
  if (!std::isfinite(got) || std::fabs(got - exp) > tol) {
    std::cerr << "FAIL: " << msg << " (got " << got << ", expected " << exp << ")\n";
    std::exit(1);
  }
}

void AppendU32(std::vector<uint8_t>& buf, uint32_t v) {
  size_t o = buf.size();
  buf.resize(o + 4);
  std::memcpy(buf.data() + o, &v, 4);
}
void AppendU64(std::vector<uint8_t>& buf, uint64_t v) {
  size_t o = buf.size();
  buf.resize(o + 8);
  std::memcpy(buf.data() + o, &v, 8);
}
void AppendStr(std::vector<uint8_t>& buf, const std::string& s) {
  AppendU64(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

void TestMXFP4() {
  Check(GgmlBlockSize(GgmlType::kMXFP4) == 32, "MXFP4 block size");
  Check(GgmlTypeSize(GgmlType::kMXFP4) == 17, "MXFP4 type size");

  // e = 127 -> e8m0_to_fp32_half(127) = 0.5f, so kvalues_fp4 map directly to E2M1 floats!
  // {0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}
  uint8_t blk[17] = {};
  blk[0] = 127;
  for (int j = 0; j < 16; ++j) {
    const uint8_t lo = static_cast<uint8_t>(j);
    const uint8_t hi = static_cast<uint8_t>((j + 8) & 0xF);
    blk[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
  }
  float out[32] = {};
  GgufReader::DequantRawToF32(GgmlType::kMXFP4, blk, 32, out, "mxfp4");
  const float expected_e2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                   0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  for (int j = 0; j < 16; ++j) {
    CheckNear(out[j], expected_e2m1[j], 0.f, "MXFP4 lo[" + std::to_string(j) + "]");
    CheckNear(out[j + 16], expected_e2m1[(j + 8) & 0xF], 0.f, "MXFP4 hi[" + std::to_string(j) + "]");
  }

  // Test e = 129 -> scale = 2.0f; e = 0 -> subnormal 2^-128; e = 1 -> subnormal 2^-127.
  blk[0] = 129;
  GgufReader::DequantRawToF32(GgmlType::kMXFP4, blk, 32, out, "mxfp4_e129");
  CheckNear(out[7], 24.f, 0.f, "MXFP4 e=129 code 7 = 12*2=24");
  blk[0] = 0;
  GgufReader::DequantRawToF32(GgmlType::kMXFP4, blk, 32, out, "mxfp4_e0");
  Check(out[1] == std::ldexp(1.0f, -128), "MXFP4 e=0 subnormal");
  blk[0] = 1;
  GgufReader::DequantRawToF32(GgmlType::kMXFP4, blk, 32, out, "mxfp4_e1");
  Check(out[1] == std::ldexp(1.0f, -127), "MXFP4 e=1 subnormal");
}

void TestIQ2_XXS() {
  Check(GgmlBlockSize(GgmlType::kIQ2_XXS) == 256, "IQ2_XXS block size");
  Check(GgmlTypeSize(GgmlType::kIQ2_XXS) == 66, "IQ2_XXS type size");

  uint8_t blk[66] = {};
  const uint16_t d16 = r4dx::core::FloatToF16(1.0f);
  std::memcpy(blk, &d16, 2);
  // ib32 = 0: aux32[0] = grid indices (0, 1, 2, 3), aux32[1] = scale nibble 3 -> (0.5+3)*0.25 = 0.875,
  // sign idx for l=0 is 1 (ksigns_iq2xs[1] = 129 = bits 0 and 7), l=1..3 sign idx = 0.
  const uint32_t aux0 = 0x03020100u;
  const uint32_t aux1 = (3u << 28) | 1u;
  std::memcpy(blk + 2, &aux0, 4);
  std::memcpy(blk + 6, &aux1, 4);

  float out[256] = {};
  GgufReader::DequantRawToF32(GgmlType::kIQ2_XXS, blk, 256, out, "iq2_xxs");
  const float db = 1.0f * (0.5f + 3.0f) * 0.25f;
  // grid[0] = 0x0808080808080808, signs = 129 (negate j=0 and j=7)
  CheckNear(out[0], -db * 8.0f, 1e-6f, "IQ2_XXS [0]");
  CheckNear(out[1], db * 8.0f, 1e-6f, "IQ2_XXS [1]");
  CheckNear(out[7], -db * 8.0f, 1e-6f, "IQ2_XXS [7]");
  // grid[1] = 0x080808080808082b -> byte 0 = 0x2b (43), others = 8
  CheckNear(out[8], db * 43.0f, 1e-6f, "IQ2_XXS [8]");
  CheckNear(out[9], db * 8.0f, 1e-6f, "IQ2_XXS [9]");
}

void TestIQ2_XS() {
  Check(GgmlBlockSize(GgmlType::kIQ2_XS) == 256, "IQ2_XS block size");
  Check(GgmlTypeSize(GgmlType::kIQ2_XS) == 74, "IQ2_XS type size");

  uint8_t blk[74] = {};
  const uint16_t d16 = r4dx::core::FloatToF16(2.0f);
  std::memcpy(blk, &d16, 2);
  // ib32 = 0: l=0 -> grid=1, sign_idx=2 (ksigns[2]=130 -> bits 1 and 7); l=2 -> grid=511 (all 0x2b=43), sign_idx=0
  const uint16_t q0 = static_cast<uint16_t>(1u | (2u << 9));
  const uint16_t q2 = static_cast<uint16_t>(511u | (0u << 9));
  std::memcpy(blk + 2, &q0, 2);
  std::memcpy(blk + 2 + 4, &q2, 2);
  // scales[0]: lo=1 (db0 = 2*(0.5+1)*0.25 = 0.75), hi=3 (db1 = 2*(0.5+3)*0.25 = 1.75)
  blk[66] = static_cast<uint8_t>(1u | (3u << 4));

  float out[256] = {};
  GgufReader::DequantRawToF32(GgmlType::kIQ2_XS, blk, 256, out, "iq2_xs");
  CheckNear(out[0], 0.75f * 43.0f, 1e-6f, "IQ2_XS [0]");
  CheckNear(out[1], -0.75f * 8.0f, 1e-6f, "IQ2_XS [1]");
  CheckNear(out[7], -0.75f * 8.0f, 1e-6f, "IQ2_XS [7]");
  CheckNear(out[16], 1.75f * 43.0f, 1e-6f, "IQ2_XS [16]");
  CheckNear(out[23], 1.75f * 43.0f, 1e-6f, "IQ2_XS [23]");
}

void TestIQ3_XXS() {
  Check(GgmlBlockSize(GgmlType::kIQ3_XXS) == 256, "IQ3_XXS block size");
  Check(GgmlTypeSize(GgmlType::kIQ3_XXS) == 98, "IQ3_XXS type size");

  uint8_t blk[98] = {};
  const uint16_t d16 = r4dx::core::FloatToF16(1.0f);
  std::memcpy(blk, &d16, 2);
  // ib32 = 0, l=0: g1=grid[0]=0x04040404, g2=grid[1]=0x04040414 (byte 0 = 0x14 = 20)
  blk[2 + 0] = 0;
  blk[2 + 1] = 1;
  // aux32: scale nibble = 2 (db = (0.5+2)*0.5 = 1.25), sign_idx l=0 = 1 (bits 0 and 7)
  const uint32_t aux32 = (2u << 28) | 1u;
  std::memcpy(blk + 66, &aux32, 4);

  float out[256] = {};
  GgufReader::DequantRawToF32(GgmlType::kIQ3_XXS, blk, 256, out, "iq3_xxs");
  CheckNear(out[0], -1.25f * 4.0f, 1e-6f, "IQ3_XXS [0]");
  CheckNear(out[1], 1.25f * 4.0f, 1e-6f, "IQ3_XXS [1]");
  CheckNear(out[4], 1.25f * 20.0f, 1e-6f, "IQ3_XXS [4]");
  CheckNear(out[7], -1.25f * 4.0f, 1e-6f, "IQ3_XXS [7]");
}

void Test3DSliceInGguf() {
  // Build a minimal GGUF v3 containing a 3D MXFP4 tensor [K=32, N=2, E=2] -> 2 slices of 64 elems (34 bytes each).
  std::vector<uint8_t> file;
  file.insert(file.end(), {'G', 'G', 'U', 'F'});
  AppendU32(file, 3);
  AppendU64(file, 1);  // n_tensors
  AppendU64(file, 0);  // n_kv
  AppendStr(file, "exps");
  AppendU32(file, 3);
  AppendU64(file, 32);
  AppendU64(file, 2);
  AppendU64(file, 2);
  AppendU32(file, static_cast<uint32_t>(GgmlType::kMXFP4));
  AppendU64(file, 0);
  while (file.size() % 32 != 0) file.push_back(0);
  // Slice 0: e=127, all code 2 (val=1.0). Slice 1: e=129, all code 2 (val=4.0).
  for (int e_idx = 0; e_idx < 2; ++e_idx) {
    for (int blk = 0; blk < 2; ++blk) {
      file.push_back(static_cast<uint8_t>(e_idx == 0 ? 127 : 129));
      for (int j = 0; j < 16; ++j) file.push_back(0x22u);
    }
  }
  const std::string path = "/tmp/test_gguf_iq_dequant_3d.gguf";
  {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
  }
  {
    GgufReader r(r4dx_convert::Utf8ToWide(path));
    auto s0 = r.DequantSliceToF32("exps", 0, 64);
    auto s1 = r.DequantSliceToF32("exps", 1, 64);
    Check(s0.size() == 64 && s1.size() == 64, "3D slice sizes");
    CheckNear(s0[0], 1.0f, 0.f, "3D slice 0");
    CheckNear(s1[63], 4.0f, 0.f, "3D slice 1");
  }
  std::remove(path.c_str());
}

}  // namespace

int main() {
  TestMXFP4();
  TestIQ2_XXS();
  TestIQ2_XS();
  TestIQ3_XXS();
  Test3DSliceInGguf();
  std::cout << "test_gguf_iq_dequant: PASS (" << g_checks << " checks)\n";
  return 0;
}
