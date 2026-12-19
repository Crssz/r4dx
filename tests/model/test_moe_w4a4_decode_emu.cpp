// tests/model/test_moe_w4a4_decode_emu.cpp -- pure CPU (no HIP call, no device). Runs the w4a4
// decode kernel's SOURCE (src/model/qwen4moe/kernels/moe_trellis_decode_w4a4.hip, compiled as plain
// C++ with R4DX_W4A4_EMU through moe_w4a4_host_emu.h: one OS thread per GPU thread, a software iu4
// K=32 WMMA in the contract's fragment map) against:
//   * an exact fp64 reference of the contract formulas (the weight quantizer, the activation
//     quantizer mirrored in float, out = sum_g sw*sa*(acc_int + (8-zp)*qa_sum) in double);
//   * an fp32 mirror of the kernel's epilogue (the same fmaf chain, the same bf16 rounding), bit
//     for bit -- the contract's "CPU reference must match bit-for-bit" clause.
// The kernel reads pre-quantized A4/SA (one r4d_w4a4_quant_act launch per GEMM in production); the
// test builds them on the host with PackA4, a mirror of that producer's contract (symmetric [-8, 7]
// per (row, 128-K block), s = amax/8, 1.0 for an all-zero block).
// Row batching: M = 1 and M = 16 (one group), a two-group batch (3 + 13 rows), an M = 20 batch with
// a group crossing the 16-row A4 tile boundary, the skg > 1 ticket / workspace path, and the refusals.
#define R4DX_W4A4_EMU 1
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../../src/model/qwen4moe/kernels/moe_trellis_decode_w4a4.hip"

namespace {

bool g_ok = true;
int g_checks = 0;
void Check(bool cond, const char* what) {
  ++g_checks;
  if (!cond || std::getenv("W4A4_EMU_VERBOSE")) std::printf("%-96s %s\n", what, cond ? "ok" : "FAIL");
  g_ok = g_ok && cond;
}

// plan offsets (moe_trellis_grouped.h's kMoePlan* chain, mirrored: the emu path cannot include it)
constexpr int kPlanNGroups = 0;
constexpr int kPlanGrpExpert = 16 + 3 * 8192;  // PairExpert, PairToken, PosOfSrc, then Grp*
constexpr int kPlanGrpStart = kPlanGrpExpert + 8192;
constexpr int kPlanGrpCount = kPlanGrpStart + 8192;
constexpr int kPlanInts = kPlanGrpCount + 8192;

float Bf16ToF(uint16_t b) { return __builtin_bit_cast(float, (uint32_t)b << 16); }

// f32 -> f16 (round to nearest even); the test's scales / zoff are normal-range.
uint16_t F32ToF16(float f) {
  const uint32_t u = __builtin_bit_cast(uint32_t, f);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
  const uint32_t m = u & 0x7FFFFFu;
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    const uint32_t full = m | 0x800000u;
    const uint32_t shift = (uint32_t)(14 - e);
    const uint32_t hm = full >> shift;
    const uint32_t rem = full & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    return (uint16_t)(sign | (hm + (rem > half || (rem == half && (hm & 1u)))));
  }
  uint32_t hm = m >> 13;
  const uint32_t rem = m & 0x1FFFu;
  hm += (rem > 0x1000u || (rem == 0x1000u && (hm & 1u)));
  if (hm > 0x3FFu) return (uint16_t)(sign | ((uint32_t)(e + 1) << 10));  // mantissa carry
  return (uint16_t)(sign | ((uint32_t)e << 10) | hm);
}

struct Prob {
  int K = 0, N = 0;
  std::vector<uint8_t> qw;    // [N][K] 0..15 offset binary
  std::vector<float> sw;      // [N][K/128]
  std::vector<int8_t> zp;     // [N][K/128] 0..15
  std::vector<uint32_t> wq;   // [N*K/8]
  std::vector<uint32_t> wsz;  // [N*K/128]
  std::vector<float> svh;     // [N] the epilogue's output scale (w4a4 v2)
  std::vector<uint16_t> act;  // [M][K] bf16
  int M = 0;
};

// the contract's weight quantizer: per (col, group of 128), scale = (max-min)/15,
// zp = clamp(rint(-min/scale), 0, 15), q = clamp(rint(w/scale) + zp, 0, 15).
void QuantizeWeightsFrom(Prob& p, const std::vector<float>& w) {
  const int gpr = p.K / 128;
  p.qw.assign((size_t)p.N * p.K, 0);
  p.sw.assign((size_t)p.N * gpr, 0.f);
  p.zp.assign((size_t)p.N * gpr, 0);
  float wg[128];
  for (int c = 0; c < p.N; ++c)
    for (int g = 0; g < gpr; ++g) {
      float mn = 1e30f, mx = -1e30f;
      for (int j = 0; j < 128; ++j) {
        wg[j] = w[(size_t)c * p.K + g * 128 + j];
        mn = std::min(mn, wg[j]);
        mx = std::max(mx, wg[j]);
      }
      const float sc = std::max(mx - mn, 1e-12f) / 15.0f;
      const int z = std::max(0, std::min(15, (int)std::rint(-mn / sc)));
      p.sw[(size_t)c * gpr + g] = sc;
      p.zp[(size_t)c * gpr + g] = (int8_t)z;
      for (int j = 0; j < 128; ++j)
        p.qw[(size_t)c * p.K + g * 128 + j] = (uint8_t)std::max(0, std::min(15, (int)std::rint(wg[j] / sc) + z));
    }
}
void QuantizeWeights(Prob& p, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> w((size_t)p.N * p.K);
  for (size_t i = 0; i < w.size(); ++i) w[i] = nd(rng);
  QuantizeWeightsFrom(p, w);
}

// wq: per (tile t, K=32 block kb) lane-major v2i, word = ((t * (K/32) + kb) * 32 + lane) * 2 + reg;
// lane holds col t*16 + (lane & 15), k = 16 * (lane >> 4) + 8 * reg + n, nibble n at bits [4n+3:4n].
void PackWq(Prob& p) {
  const int nkb = p.K / 32;
  p.wq.assign((size_t)(p.N / 16) * nkb * 64, 0u);
  for (int t = 0; t < p.N / 16; ++t)
    for (int kb = 0; kb < nkb; ++kb)
      for (int lane = 0; lane < 32; ++lane) {
        const int col = t * 16 + (lane & 15);
        for (int reg = 0; reg < 2; ++reg) {
          uint32_t word = 0;
          for (int n = 0; n < 8; ++n) {
            const int k = kb * 32 + 16 * (lane >> 4) + 8 * reg + n;
            word |= (uint32_t)(p.qw[(size_t)col * p.K + k] ^ 8u) << (4 * n);
          }
          p.wq[(((size_t)t * nkb + kb) * 32 + lane) * 2 + reg] = word;
        }
      }
}

// wsz: (tile t, group g, row-in-tile r), dword = f16(scale) | (f16(zoff) << 16), zoff = zp - 8.
void PackWsz(Prob& p) {
  const int gpr = p.K / 128;
  p.wsz.assign((size_t)(p.N / 16) * gpr * 16, 0u);
  for (int t = 0; t < p.N / 16; ++t)
    for (int g = 0; g < gpr; ++g)
      for (int r = 0; r < 16; ++r) {
        const int col = t * 16 + r;
        const uint16_t sc = F32ToF16(p.sw[(size_t)col * gpr + g]);
        const uint16_t zo = F32ToF16((float)(p.zp[(size_t)col * gpr + g] - 8));
        p.wsz[((size_t)t * gpr + g) * 16 + r] = (uint32_t)sc | ((uint32_t)zo << 16);
      }
}

// the r4d_w4a4_quant_act producer, mirrored on host: per (row, 128-block) amax over the bf16 values,
// s = amax / 8 (1.0 for an all-zero block), q = clamp(rint(x/s), -8, 7); lane l's 8 codes
// (k = 8 l .. 8 l + 7 of the block) are one fragment word -- row tile r >> 4, K=32 block
// kb * 4 + (l >> 2), lane (r & 15) + 16 * ((l >> 1) & 1), reg l & 1. sa is [K/128][M], stride M.
void PackA4(const Prob& p, std::vector<uint32_t>& a4, std::vector<float>& sa) {
  const int nkb = p.K / 128, nkb32 = p.K / 32;
  const int tiles = (p.M + 15) / 16;
  a4.assign((size_t)tiles * nkb32 * 64, 0u);
  sa.assign((size_t)nkb * p.M, 0.f);
  for (int r = 0; r < p.M; ++r)
    for (int kb = 0; kb < nkb; ++kb) {
      float amax = 0.0f;
      for (int j = 0; j < 128; ++j)
        amax = std::max(amax, std::fabs(Bf16ToF(p.act[(size_t)r * p.K + kb * 128 + j])));
      const float s = amax > 0.0f ? amax * 0.125f : 1.0f;
      sa[(size_t)kb * p.M + r] = s;
      for (int l = 0; l < 16; ++l) {
        unsigned word = 0;
        for (int j = 0; j < 8; ++j) {
          const float x = Bf16ToF(p.act[(size_t)r * p.K + kb * 128 + 8 * l + j]);
          const int q = std::max(-8, std::min(7, (int)rintf(x / s)));
          word |= (unsigned)(q & 15) << (4 * j);
        }
        a4[(((size_t)(r >> 4) * nkb32 + (size_t)(kb * 4 + (l >> 2))) * 64) +
           ((size_t)((r & 15) + 16 * ((l >> 1) & 1)) * 2 + (size_t)(l & 1))] = word;
      }
    }
}

void MakeAct(Prob& p, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  p.act.resize((size_t)p.M * p.K);
  for (size_t i = 0; i < p.act.size(); ++i) p.act[i] = r4dx::model::qwen4moe::R4A4Bf16Rn(nd(rng));
}

// the epilogue's svh: non-trivial signs and magnitudes, so the finish is exercised.
void MakeSvh(Prob& p, uint32_t seed) {
  std::mt19937 rng(seed);
  p.svh.resize((size_t)p.N);
  for (int n = 0; n < p.N; ++n) p.svh[n] = (rng() & 1 ? -1.f : 1.f) * (0.5f + (rng() % 1000) / 1000.f);
}

// the activation quantizer (r4d_w4a4_quant_act's contract), mirrored in float: per (row, 128-block),
// amax over the bf16 values, s = amax / 8 (1.0 for an all-zero block, exactly the producer's rule),
// q = clamp(rint(x/s), -8, 7).
void ActQ(const Prob& p, int row, int blk, float& sa, int& qa_sum, int qa[128]) {
  float amax = 0.0f;
  for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(Bf16ToF(p.act[(size_t)row * p.K + blk * 128 + j])));
  sa = amax > 0.0f ? amax * 0.125f : 1.0f;
  qa_sum = 0;
  for (int j = 0; j < 128; ++j) {
    const float x = Bf16ToF(p.act[(size_t)row * p.K + blk * 128 + j]);
    const int q = sa > 0.0f ? std::max(-8, std::min(7, (int)rintf(x / sa))) : 0;
    qa[j] = q;
    qa_sum += q;
  }
}

// The 128-point FWHT of one tile's columns (the kernel's R4A4Fwht128, flat form: the same adds and
// subs in the same order).
void Fwht128Ref(float* v) {
  for (int lg = 0; lg < 7; ++lg) {
    const int h = 1 << lg;
    for (int i = 0; i < 128; i += h << 1)
      for (int j = 0; j < h; ++j) {
        const float a = v[i + j], b = v[i + j + h];
        v[i + j] = a + b;
        v[i + j + h] = a - b;
      }
  }
}
void Fwht128Ref(double* v) {
  for (int lg = 0; lg < 7; ++lg) {
    const int h = 1 << lg;
    for (int i = 0; i < 128; i += h << 1)
      for (int j = 0; j < h; ++j) {
        const double a = v[i + j], b = v[i + j + h];
        v[i + j] = a + b;
        v[i + j + h] = a - b;
      }
  }
}

// the exact fp64 reference of one (row, 128-col tile): per column sum_g sw*sa*(acc_int + (8-zp)*
// qa_sum), then the w4a4 v2 finish -- FWHT-128 over the tile's columns, then * svh. The scale goes
// through the kernel's f16 storage round trip (the kernel reads it that way; with the FWHT's
// cancellation the f16 error is what the tolerance has to absorb, so the reference models it).
void RefTileF64(const Prob& p, int row, int tile, double* out) {
  const int gpr = p.K / 128;
  int qa[128];
  for (int c = 0; c < 128; ++c) out[c] = 0.0;
  for (int g = 0; g < gpr; ++g) {
    float sa;
    int qa_sum;
    ActQ(p, row, g, sa, qa_sum, qa);
    for (int c = 0; c < 128; ++c) {
      const int col = tile * 128 + c;
      int64_t ai = 0;
      for (int j = 0; j < 128; ++j) ai += (int64_t)(p.qw[(size_t)col * p.K + g * 128 + j] - 8) * qa[j];
      const double sc = (double)r4dx::model::qwen4moe::R4A4F16ToFloat(F32ToF16(p.sw[(size_t)col * gpr + g]));
      out[c] += sc * (double)sa *
                ((double)ai + (double)(8 - p.zp[(size_t)col * gpr + g]) * (double)qa_sum);
    }
  }
  Fwht128Ref(out);
  for (int c = 0; c < 128; ++c) out[c] *= p.svh[tile * 128 + c];
}

// the fp32 mirror of the kernel's epilogue: the same fmaf chain per group, the same FWHT-128, * svh,
// then the bf16 rounding. With skg > 1 the kernel folds each K split's groups into its own fp32
// accumulator, writes it to the workspace, and the last split's workgroup sums the splits in order
// -- mirror that exactly.
void RefTileMirror(const Prob& p, int row, int tile, int skg, uint16_t* out) {
  const int gpr = p.K / 128;
  const int gbs = gpr / skg;  // groups per split (K % (128 * skg) == 0)
  int qa[128];
  float total[128] = {0.f};
  for (int s = 0; s < skg; ++s) {
    float fp[128] = {0.f};
    for (int g = s * gbs; g < (s + 1) * gbs; ++g) {
      float sa;
      int qa_sum;
      ActQ(p, row, g, sa, qa_sum, qa);
      for (int c = 0; c < 128; ++c) {
        const int col = tile * 128 + c;
        int ai = 0;
        for (int j = 0; j < 128; ++j) ai += (p.qw[(size_t)col * p.K + g * 128 + j] - 8) * qa[j];
        // the kernel reads the scale through its f16 storage: mirror the round trip
        const float sc = r4dx::model::qwen4moe::R4A4F16ToFloat(F32ToF16(p.sw[(size_t)col * gpr + g]));
        const float zoff = (float)(p.zp[(size_t)col * gpr + g] - 8);
        const float pp = sc * sa;
        fp[c] = fmaf(pp, (float)ai, fmaf(pp * -zoff, (float)qa_sum, fp[c]));
      }
    }
    for (int c = 0; c < 128; ++c) total[c] += fp[c];
  }
  Fwht128Ref(total);
  for (int c = 0; c < 128; ++c)
    out[c] = r4dx::model::qwen4moe::R4A4Bf16Rn(total[c] * p.svh[tile * 128 + c]);
}

// runs one configuration and returns the bf16 out rows; `groups` is (expert, start, count) triples.
// The kernel's A4/SA come from PackA4 (the production quant_act launch's host mirror).
std::vector<uint16_t> Run(const Prob& p, int skg, const std::vector<std::pair<int, std::pair<int, int>>>& groups) {
  std::vector<int32_t> plan(kPlanInts, 0);
  plan[kPlanNGroups] = (int32_t)groups.size();
  for (size_t i = 0; i < groups.size(); ++i) {
    plan[kPlanGrpExpert + i] = groups[i].first;
    plan[kPlanGrpStart + i] = groups[i].second.first;
    plan[kPlanGrpCount + i] = groups[i].second.second;
  }
  std::vector<uint32_t> a4;
  std::vector<float> sa;
  PackA4(p, a4, sa);
  const int max_groups = (int)groups.size();
  std::vector<float> ws((size_t)max_groups * skg * (p.N / 128) * 2048, 0.0f);
  std::vector<unsigned> tk((size_t)max_groups * (p.N / 128), 0u);
  std::vector<uint16_t> out((size_t)p.M * p.N, 0xABCDu);
  const hipError_t rc = r4dx::model::qwen4moe::r4d_moe_w4a4_decode(p.wq.data(), p.wsz.data(), p.svh.data(), a4.data(),
                                                                   sa.data(), plan.data(), out.data(), ws.data(),
                                                                   tk.data(), p.M, p.K, p.N, skg, nullptr);
  Check(rc == hipSuccess, "launch accepted");
  for (unsigned v : tk) Check(v == 0u, "tickets back to zero after the launch");
  return out;
}

// the scale of the sum's terms: sum_g |sw*sa| * (|acc_int| + |8-zp| * |qa_sum|) -- the fp64 check's
// tolerance is relative to this, so cancellation (a small sum of large terms) does not fail it.
double RefScale(const Prob& p, int row, int col) {
  const int gpr = p.K / 128;
  double s = 0.0;
  int qa[128];
  for (int g = 0; g < gpr; ++g) {
    float sa;
    int qa_sum;
    ActQ(p, row, g, sa, qa_sum, qa);
    int64_t ai = 0;
    for (int j = 0; j < 128; ++j) ai += (int64_t)(p.qw[(size_t)col * p.K + g * 128 + j] - 8) * qa[j];
    s += std::fabs((double)p.sw[(size_t)col * gpr + g] * (double)sa) *
         (std::fabs((double)ai) + std::fabs((double)(8 - p.zp[(size_t)col * gpr + g])) * std::fabs((double)qa_sum));
  }
  return s;
}

void CheckCase(const Prob& p, const std::vector<uint16_t>& out, int skg, const char* what) {
  bool bits = true, tol = true;
  std::vector<double> tile(p.N);
  std::vector<uint16_t> mtile(128);
  for (int r = 0; r < p.M && bits; ++r)
    for (int t = 0; t < p.N / 128; ++t) {
      RefTileF64(p, r, t, tile.data());
      RefTileMirror(p, r, t, skg, mtile.data());
      for (int c = 0; c < 128; ++c) {
        const uint16_t got = out[(size_t)r * p.N + t * 128 + c];
        if (got != mtile[c]) {
          bits = false;
          break;
        }
        const double ref = tile[c];
        const double gotv = Bf16ToF(got);
        if (std::fabs(gotv - ref) > 0.02 * std::fabs(ref) + 1e-3 * RefScale(p, r, t * 128 + c) + 1e-5)
          tol = false;
      }
    }
  Check(bits, what);
  Check(tol, std::string(what).append(" (fp64 tolerance)").c_str());
}

}  // namespace

int main() {
  // 1. M = 1, skg = 1: one group, one row.
  {
    Prob p;
    p.K = 256;
    p.N = 128;
    p.M = 1;
    QuantizeWeights(p, 11);
    PackWq(p);
    PackWsz(p);
    MakeAct(p, 101);
    MakeSvh(p, 1001);
    auto out = Run(p, 1, {{0, {0, 1}}});
    CheckCase(p, out, 1, "M=1 skg=1: kernel == fp32 mirror bit for bit, fp64 reference within tolerance");
  }
  // 2. M = 16, skg = 1: a full row tile, one all-zero activation block (the producer's s = 1 path).
  {
    Prob p;
    p.K = 256;
    p.N = 128;
    p.M = 16;
    QuantizeWeights(p, 22);
    PackWq(p);
    PackWsz(p);
    MakeAct(p, 202);
    MakeSvh(p, 1002);
    for (int j = 128; j < 256; ++j) p.act[(size_t)3 * p.K + j] = 0;
    auto out = Run(p, 1, {{0, {0, 16}}});
    CheckCase(p, out, 1, "M=16 skg=1 (+ all-zero act block): kernel == mirror, fp64 within tolerance");
  }
  // 3. M = 16 as two groups (3 + 13), skg = 2: the workspace / ticket path.
  {
    Prob p;
    p.K = 256;
    p.N = 128;
    p.M = 16;
    QuantizeWeights(p, 33);
    PackWq(p);
    PackWsz(p);
    MakeAct(p, 303);
    MakeSvh(p, 1003);
    auto out = Run(p, 2, {{0, {0, 3}}, {0, {3, 13}}});
    CheckCase(p, out, 2, "M=16 two groups (3+13) skg=2: kernel == mirror, fp64 within tolerance");
  }
  // 4. M = 16, skg = 4, N = 256: four splits and two N tiles.
  {
    Prob p;
    p.K = 512;
    p.N = 256;
    p.M = 16;
    QuantizeWeights(p, 44);
    PackWq(p);
    PackWsz(p);
    MakeAct(p, 404);
    MakeSvh(p, 1004);
    auto out = Run(p, 4, {{0, {0, 16}}});
    CheckCase(p, out, 4, "M=16 skg=4 N=256: kernel == mirror, fp64 within tolerance");
  }
  // 5. w4a4 v2 rotation: the fold Q' = diag(suh).(Q.H)/128 reproduces the trellis decode chain
  //    exactly, and the kernel (FWHT-128 + svh finish) runs the folded weight.
  {
    Prob p;
    p.K = 256;
    p.N = 128;
    p.M = 16;
    std::mt19937 rng(606);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> W((size_t)p.N * p.K), suh(p.K);
    for (size_t i = 0; i < W.size(); ++i) W[i] = nd(rng);
    for (int k = 0; k < p.K; ++k) suh[k] = (k & 1 ? -1.f : 1.f) * (0.5f + (k % 7) * 0.25f);
    // (the trellis prescale log2 does not enter the decode chain -- its input transform is the
    // hardcoded 1/sqrt(128) -- and cancels on prefill, so the fold carries neither; s = 3 is
    // exercised by the prefill test's rotated case.)
    auto fwht128 = [](double* v) {
      for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += h << 1)
          for (int j = 0; j < h; ++j) {
            const double a = v[i + j], b = v[i + j + h];
            v[i + j] = a + b;
            v[i + j + h] = a - b;
          }
    };
    std::vector<double> Qp((size_t)p.N * p.K);
    for (int n = 0; n < p.N; ++n)
      for (int g = 0; g < p.K / 128; ++g) {
        double v[128];
        for (int j = 0; j < 128; ++j) v[j] = W[(size_t)n * p.K + g * 128 + j];
        fwht128(v);
        for (int j = 0; j < 128; ++j) Qp[(size_t)n * p.K + g * 128 + j] = v[j] * suh[g * 128 + j] / 128.0;
      }
    // The trellis decode chain (fp64, exact x): C = svh * FWHT_N((x*suh) H W^T / sqrt128) / sqrt128
    // (input transform 1/sqrt128, out_scale 1/sqrt128). The fold side: C = svh * FWHT_N(x Qp^T).
    // Equal to the last bit of fp64 -- that IS the fold (the chain's 1/128 total, 2^s cancelling).
    MakeAct(p, 606);
    MakeSvh(p, 1005);
    const double inv = 1.0 / std::sqrt(128.0);
    double worst_fold = 0;
    for (int m = 0; m < p.M; ++m) {
      std::vector<double> t(p.N, 0.0), f(p.N, 0.0);
      for (int n = 0; n < p.N; ++n) {
        double acc = 0;
        for (int k = 0; k < p.K; ++k) {
          double u = 0;  // ((x*suh) H)[k], H block-diagonal over 128-K blocks
          for (int j = 0; j < p.K; ++j)
            if ((k >> 7) == (j >> 7))
              u += (((__builtin_popcount((unsigned)(k & 127) & (unsigned)(j & 127)) & 1) ? -1.0 : 1.0)) *
                   Bf16ToF(p.act[(size_t)m * p.K + j]) * suh[j];
          acc += u * W[(size_t)n * p.K + k];
        }
        t[n] = acc * inv;
        f[n] = 0;
        for (int k = 0; k < p.K; ++k) f[n] += Bf16ToF(p.act[(size_t)m * p.K + k]) * Qp[(size_t)n * p.K + k];
      }
      for (int g = 0; g < p.N / 128; ++g) {
        fwht128(t.data() + g * 128);
        fwht128(f.data() + g * 128);
        for (int j = 0; j < 128; ++j) {
          t[g * 128 + j] *= p.svh[g * 128 + j] * inv;
          f[g * 128 + j] *= p.svh[g * 128 + j];
        }
      }
      for (int n = 0; n < p.N; ++n)
        worst_fold = std::fmax(worst_fold, std::fabs(t[n] - f[n]) / (1.0 + std::fabs(f[n])));
    }
    Check(worst_fold < 1e-12, "w4a4 v2 fold: FWHT_N(x Q'^T)*svh == the trellis decode chain to fp64 (s = 3)");
    QuantizeWeightsFrom(p, std::vector<float>(Qp.begin(), Qp.end()));
    PackWq(p);
    PackWsz(p);
    auto out = Run(p, 1, {{0, {0, 16}}});
    CheckCase(p, out, 1, "w4a4 v2 rotated weight: kernel == mirror, fp64 within tolerance");
  }
  // 6. M = 20, skg = 1: a group crossing the 16-row A4 tile boundary (rows 14..19 read two row
  //    tiles), plus a partial last tile.
  {
    Prob p;
    p.K = 256;
    p.N = 128;
    p.M = 20;
    QuantizeWeights(p, 66);
    PackWq(p);
    PackWsz(p);
    MakeAct(p, 606);
    MakeSvh(p, 1006);
    auto out = Run(p, 1, {{0, {0, 14}}, {0, {14, 6}}});
    CheckCase(p, out, 1, "M=20 tile-crossing group: kernel == mirror, fp64 within tolerance");
  }
  // 7. refusals.
  {
    Prob p;
    p.K = 256;
    p.N = 128;
    p.M = 1;
    QuantizeWeights(p, 55);
    PackWq(p);
    PackWsz(p);
    MakeAct(p, 505);
    std::vector<uint32_t> a4;
    std::vector<float> sa;
    PackA4(p, a4, sa);
    std::vector<int32_t> plan(kPlanInts, 0);
    plan[kPlanNGroups] = 1;
    plan[kPlanGrpExpert] = 0;
    std::vector<float> ws(2048, 0.f);
    std::vector<unsigned> tk(1, 0u);
    std::vector<uint16_t> out(128, 0);
    const std::vector<float> svh1(128, 1.0f);
    Check(r4dx::model::qwen4moe::r4d_moe_w4a4_decode(p.wq.data(), p.wsz.data(), svh1.data(), a4.data(), sa.data(),
                                                     plan.data(), out.data(), ws.data(), tk.data(), 1, 256, 128, 3,
                                                     nullptr) == hipErrorInvalidValue,
          "skg=3 refused");
    Check(r4dx::model::qwen4moe::r4d_moe_w4a4_decode(p.wq.data(), p.wsz.data(), svh1.data(), a4.data(), sa.data(),
                                                     plan.data(), out.data(), ws.data(), tk.data(), 1, 256, 100, 1,
                                                     nullptr) == hipErrorInvalidValue,
          "N=100 refused");
    Check(r4dx::model::qwen4moe::r4d_moe_w4a4_decode(p.wq.data(), p.wsz.data(), svh1.data(), a4.data(), sa.data(),
                                                     plan.data(), out.data(), ws.data(), tk.data(), 0, 256, 128, 1,
                                                     nullptr) == hipSuccess,
          "M=0 is a no-op success");
  }
  std::printf("%d checks, %s\n", g_checks, g_ok ? "PASS" : "FAIL");
  return g_ok ? 0 : 1;
}