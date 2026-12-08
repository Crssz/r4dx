// QSA layer, stage 2: indexer scoring and exact top-k block selection with the `recent` tie rule (docs plan Q23).
// Contracts and rounding points: include/r4dx/model/qwen4moe/qsa_kernels.h.
//
// Selection algorithm (qsa_select kernel; one workgroup of 1024 threads per query row):
//   scores are fp32 and >= +0 (the accumulation starts from +0.0f, so no -0.0f), so their IEEE bit patterns order
//   like unsigned integers. Let nb = complete blocks, K = topk (< nb on this path). The result is the set of K
//   blocks that are the largest under the total order (score descending, block index descending).
//   1. Radix select the K-th largest score S: four passes over the 8-bit digits of the key, most significant
//      first. Pass j histograms the digit j of the scores whose higher digits equal the prefix found so far (LDS
//      atomics), then one thread scans the 256 bins from the top to find the digit that contains the K-th
//      largest (`krem` counts how many of the candidates still have to be taken from the matching bin). After
//      pass 3 the prefix is S, n_eq = number of blocks scoring exactly S, and `krem` = how many of those n_eq
//      are inside the top K (1 <= krem <= n_eq); every block scoring > S is inside.
//   2. Among the n_eq blocks that tie at S the most recent ones win, so the n_eq - krem OLDEST tied blocks are
//      dropped. A pass over the blocks in ascending index order (1024 per step) numbers the tied blocks
//      (ordinal = count of earlier tied blocks) and keeps a block iff score > S or (score == S and
//      ordinal >= n_eq - krem); the kept blocks are numbered by a second exclusive prefix count (wave ballot +
//      LDS wave totals), which makes the output ascending and deterministic.
//   3. Block b kept as the r-th gets tokens ratio*b .. ratio*b + ratio - 1 at output slot ratio*r; the
//      incomplete tail p + 1 - ratio*nb (<= 3) tokens follow. sel_count = ratio*K + tail.
// Cost: 4 histogram passes + 1 compaction pass over nb fp32 scores in L2 (nb <= 65536 at 262144 context).
#include <hip/hip_runtime.h>

#include <cstdlib>

#include "r4dx/model/qwen4moe/qsa_device.h"
#include "r4dx/model/qwen4moe/qsa_kernels.h"

namespace qsa = r4dx::model::qwen4moe::qsa;
using qsa::Bf16ToFloat;

namespace {

constexpr int kScoreThreads = 256;
constexpr int kSelThreads = 512;
constexpr int kSelWaves = kSelThreads / 32;
constexpr int kIndexDim = 128;
constexpr int kIndexHeads = 4;
constexpr float kSqrtIndexDim = 11.313708498984761f;  // sqrt(128) as an fp32 divisor (HF: / math.sqrt(128))

// thread = KEYS block keys (256-byte rows, 256 apart); RPT queries of consecutive rows share every key load, and the keys of a thread
// share every q read from LDS. Per (row, head, key) the accumulation order over the dims is unchanged.
template <int RPT, int KEYS>
__global__ __launch_bounds__(kScoreThreads) void ScoreKernel(Q4QsaScoreArgs a) {
  // [dim quad][RPT * 4 query-head slots][4 dims]: a wave reads one 16-byte slot per query head, all lanes the same
  __shared__ __attribute__((aligned(16))) float qlds[(kIndexDim / 4) * RPT * kIndexHeads * 4];
  const int r0 = blockIdx.y * RPT;
  int nb[RPT];
  int nb_max = 0;
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int r = r0 + i;
    nb[i] = 0;
    if (r < a.rows) {
      const int nbi = (a.positions[a.row0 + r] + 1) / a.ratio;
      nb[i] = nbi > a.topk ? nbi : 0;  // dense rows are not scored
    }
    nb_max = max(nb_max, nb[i]);
  }
  if (static_cast<int>(blockIdx.x) * kScoreThreads * KEYS >= nb_max) return;  // uniform over the workgroup

  for (int idx = threadIdx.x; idx < RPT * kIndexHeads * kIndexDim; idx += kScoreThreads) {
    const int i = idx / (kIndexHeads * kIndexDim);
    const int h = (idx / kIndexDim) % kIndexHeads;
    const int d = idx % kIndexDim;
    float v = 0.0f;
    if (r0 + i < a.rows) v = Bf16ToFloat(a.idx_q[(static_cast<int64_t>(a.row0 + r0 + i) * kIndexHeads + h) * kIndexDim + d]);
    qlds[((d >> 2) * RPT * kIndexHeads + i * kIndexHeads + h) * 4 + (d & 3)] = v;
  }
  __syncthreads();

  const int b0 = blockIdx.x * kScoreThreads * KEYS + threadIdx.x;
  float acc[KEYS][RPT][kIndexHeads];
  const uint4* key[KEYS];
#pragma unroll
  for (int k = 0; k < KEYS; ++k) {
    const int b = b0 + k * kScoreThreads;
    key[k] = reinterpret_cast<const uint4*>(a.block_keys + static_cast<int64_t>(b < nb_max ? b : 0) * kIndexDim);
#pragma unroll
    for (int i = 0; i < RPT; ++i)
#pragma unroll
      for (int h = 0; h < kIndexHeads; ++h) acc[k][i][h] = 0.0f;
  }

#pragma unroll 1
  for (int c = 0; c < kIndexDim / 8; ++c) {
    float kf[KEYS][8];
#pragma unroll
    for (int k = 0; k < KEYS; ++k) {
      const uint4 raw = key[k][c];
      const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        kf[k][2 * j] = __uint_as_float(w[j] << 16);
        kf[k][2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
      }
    }
#pragma unroll
    for (int qd = 0; qd < 2; ++qd) {
      const int dq = c * 2 + qd;
#pragma unroll
      for (int i = 0; i < RPT; ++i)
#pragma unroll
        for (int h = 0; h < kIndexHeads; ++h) {
          const float4 q = *reinterpret_cast<const float4*>(&qlds[(dq * RPT * kIndexHeads + i * kIndexHeads + h) * 4]);
#pragma unroll
          for (int k = 0; k < KEYS; ++k) {
            // bf16 x bf16 products are exact in fp32, so fma == (rounded mul, add): bit-identical to the unfused sequence
            acc[k][i][h] = __builtin_fmaf(kf[k][qd * 4 + 0], q.x, acc[k][i][h]);
            acc[k][i][h] = __builtin_fmaf(kf[k][qd * 4 + 1], q.y, acc[k][i][h]);
            acc[k][i][h] = __builtin_fmaf(kf[k][qd * 4 + 2], q.z, acc[k][i][h]);
            acc[k][i][h] = __builtin_fmaf(kf[k][qd * 4 + 3], q.w, acc[k][i][h]);
          }
        }
    }
  }
#pragma unroll
  for (int k = 0; k < KEYS; ++k) {
    const int b = b0 + k * kScoreThreads;
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      if (b < nb[i]) {
        float s = 0.0f;  // +0 start: relu results and their sum are never -0
#pragma unroll
        for (int h = 0; h < kIndexHeads; ++h) s += fmaxf(acc[k][i][h], 0.0f);
        a.scores[static_cast<int64_t>(r0 + i) * a.score_stride + b] = s / kSqrtIndexDim;
      }
    }
  }
}
// Default (R4DX_Q4_QSA_SCORE_WMMA=0 turns it off): ScoreKernel's scores from bf16 WMMA (16 blocks x 16 (row, head) columns per instruction, 8 K-steps
// of 16 dims). NOT bit-identical (WMMA's internal summation order differs from the sequential fma chain), so the top-k selection
// can differ at near-ties. Wave = NB * 4 consecutive rows x kWmmaScoreTiles tiles of 16 blocks; workgroup = 8 waves along blocks.
typedef short v8s_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));
constexpr int kWmmaScoreTiles = 4;
template <int NB>
__global__ __launch_bounds__(256) void ScoreWmmaKernel(Q4QsaScoreArgs a) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = lane & 15, kg = lane >> 4;
  const int r0 = blockIdx.y * NB * 4;
  int nb_max = 0;
  for (int i = 0; i < NB * 4; ++i) {
    const int r = r0 + i;
    if (r < a.rows) {
      const int nbi = (a.positions[a.row0 + r] + 1) / a.ratio;
      if (nbi > a.topk) nb_max = max(nb_max, nbi);
    }
  }
  const int tb0 = (blockIdx.x * 8 + wave) * kWmmaScoreTiles * 16;  // first block of this wave
  if (tb0 >= nb_max) return;
  // B fragments: column n = (row 4 f + n / 4 of the group, head n % 4); lane kg holds dims 16 s + 8 kg .. + 7
  v8s_t qf[NB][8];
#pragma unroll
  for (int f = 0; f < NB; ++f) {
    const int r = r0 + 4 * f + (n >> 2), h = n & 3;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      uint4 raw = make_uint4(0u, 0u, 0u, 0u);
      if (r < a.rows) {
        raw = *reinterpret_cast<const uint4*>(a.idx_q + (static_cast<int64_t>(a.row0 + r) * kIndexHeads + h) * kIndexDim + 16 * s + 8 * kg);
      }
      qf[f][s] = __builtin_bit_cast(v8s_t, raw);
    }
  }
  int nbr[NB];  // this lane's row's block count (0 = dense) for the h == 0 writer lanes
#pragma unroll
  for (int f = 0; f < NB; ++f) {
    const int r = r0 + 4 * f + (n >> 2);
    nbr[f] = 0;
    if (r < a.rows) {
      const int nbi = (a.positions[a.row0 + r] + 1) / a.ratio;
      nbr[f] = nbi > a.topk ? nbi : 0;
    }
  }
#pragma unroll 1
  for (int t = 0; t < kWmmaScoreTiles; ++t) {
    const int tb = tb0 + 16 * t;
    if (tb >= nb_max) break;
    const int b = tb + n;  // A row: block b
    const uint4* krow = reinterpret_cast<const uint4*>(a.block_keys + static_cast<int64_t>(b < nb_max ? b : 0) * kIndexDim + 8 * kg);
    v8s_t kf[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) kf[s] = __builtin_bit_cast(v8s_t, krow[2 * s]);
#pragma unroll
    for (int f = 0; f < NB; ++f) {
      v8f_t c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 8; ++s) c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf[s], qf[f][s], c);
      // c[e] = dot(block tb + 8 kg + e, column n); sum relu over the 4 heads (lanes 4 j .. 4 j + 3) in head order
      float out[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = fmaxf(c[e], 0.0f);
        const float v1 = __shfl_down(v, 1, 32), v2 = __shfl_down(v, 2, 32), v3 = __shfl_down(v, 3, 32);
        out[e] = (((0.0f + v) + v1) + v2) + v3;
      }
      if ((n & 3) == 0 && nbr[f] > 0) {
        float* dst = a.scores + static_cast<int64_t>(r0 + 4 * f + (n >> 2)) * a.score_stride;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int bb = tb + 8 * kg + e;
          if (bb < nbr[f]) dst[bb] = out[e] / kSqrtIndexDim;
        }
      }
    }
  }
}

bool ScoreWmma() {
  static const bool on = [] {
    const char* e = std::getenv("R4DX_Q4_QSA_SCORE_WMMA");
    return e == nullptr || e[0] != '0';
  }();
  return on;
}

// NREG > 0: the row's scores (at most NREG * 1024 of them) are read once into registers and every pass works from there; NREG == 0:
// every pass re-reads them from global memory (any row length). Same arithmetic either way.
template <int NREG>
__global__ __launch_bounds__(kSelThreads) void SelectKernel(Q4QsaSelectArgs a) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t wave_sel[kSelWaves];
  __shared__ uint32_t wave_tie[kSelWaves];
  __shared__ uint32_t s_digit, s_above;
  __shared__ uint32_t s_neq;

  const int r = blockIdx.x;
  const int row = a.row0 + r;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int p = a.positions[row];
  const int nb = (p + 1) / a.ratio;
  if (nb <= a.topk) {
    if (tid == 0) a.sel_count[row] = -1;  // dense row
    return;
  }
  const uint32_t* scores = reinterpret_cast<const uint32_t*>(a.scores) + static_cast<int64_t>(r) * a.score_stride;
  constexpr int kIt = NREG > 0 ? NREG : 1;
  uint32_t kreg[kIt];
  if constexpr (NREG > 0) {
#pragma unroll
    for (int i = 0; i < NREG; ++i) {
      const int b = tid + i * kSelThreads;
      kreg[i] = b < nb ? scores[b] : 0u;
    }
  }
  const int iters = NREG > 0 ? NREG : (nb + kSelThreads - 1) / kSelThreads;

  // ---- 1. radix select of the K-th largest key ----
  uint32_t prefix = 0, mask = 0;
  uint32_t krem = static_cast<uint32_t>(a.topk);
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < (NREG > 0 ? NREG : 1); ++i) {
      if constexpr (NREG > 0) {
        if (tid + i * kSelThreads < nb) {
          const uint32_t key = kreg[i];
          if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
      } else {
        for (int b = tid; b < nb; b += kSelThreads) {
          const uint32_t key = scores[b];
          if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
      }
    }
    __syncthreads();
    if (wave == 0) {
      // Parallel form of the serial top-down scan: lane l owns the 8 bins 255 - 8 l .. 248 - 8 l; the first lane whose inclusive count
      // reaches krem owns the digit (same digit / `above` as scanning the 256 bins one by one from the top).
      uint32_t h8[8], tot = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        h8[j] = hist[255 - 8 * lane - j];
        tot += h8[j];
      }
      uint32_t incl = tot;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up(incl, o, 32);
        if (lane >= o) incl += v;
      }
      const unsigned long long hit = __ballot(incl >= krem);
      if (lane == __ffsll(static_cast<long long>(hit)) - 1) {
        uint32_t running = incl - tot;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (running + h8[j] >= krem) {
            s_digit = static_cast<uint32_t>(255 - 8 * lane - j);
            s_above = running;
            if (pass == 3) s_neq = h8[j];
            break;
          }
          running += h8[j];
        }
      }
    }    __syncthreads();
    prefix |= s_digit << shift;
    mask |= 255u << shift;
    krem -= s_above;
    __syncthreads();  // everyone has read s_digit / s_above / hist before the next pass rewrites them
  }
  const uint32_t skip_ties = s_neq - krem;  // oldest tied blocks dropped

  // ---- 2. ascending compaction ----
  int32_t* out = a.sel_tokens + static_cast<int64_t>(row) * a.sel_stride;
  uint32_t sel_base = 0, tie_base = 0;
  const unsigned long long lane_lt = (1ull << lane) - 1ull;
  for (int it = 0; it < iters; ++it) {
    const int b0 = it * kSelThreads;
    const int b = b0 + tid;
    const bool in = b < nb;
    uint32_t key;
    if constexpr (NREG > 0) {
      key = kreg[it];  // 0 beyond nb; `in` gates it
    } else {
      key = in ? scores[b] : 0u;
    }
    const bool gt = in && key > prefix;
    const bool eq = in && key == prefix;
    const unsigned long long eq_mask = __ballot(eq);
    const uint32_t tie_in_wave = __popcll(eq_mask & lane_lt);
    // Selection needs the tie ordinal, which needs the earlier waves' tie counts first.
    if (lane == 0) wave_tie[wave] = __popcll(eq_mask);
    __syncthreads();
    uint32_t tie_before = tie_base, tie_total = 0;
    for (int w = 0; w < kSelWaves; ++w) {
      if (w < wave) tie_before += wave_tie[w];
      tie_total += wave_tie[w];
    }
    const bool keep = gt || (eq && (tie_before + tie_in_wave) >= skip_ties);
    const unsigned long long keep_mask = __ballot(keep);
    const uint32_t keep_in_wave = __popcll(keep_mask & lane_lt);
    if (lane == 0) wave_sel[wave] = __popcll(keep_mask);
    __syncthreads();
    uint32_t sel_before = sel_base, sel_total = 0;
    for (int w = 0; w < kSelWaves; ++w) {
      if (w < wave) sel_before += wave_sel[w];
      sel_total += wave_sel[w];
    }
    if (keep) {
      const int slot = static_cast<int>(sel_before + keep_in_wave) * a.ratio;
      for (int j = 0; j < a.ratio; ++j) out[slot + j] = b * a.ratio + j;
    }
    tie_base += tie_total;
    sel_base += sel_total;
    __syncthreads();  // wave_tie / wave_sel are rewritten by the next step
  }

  // ---- 3. the incomplete tail ----
  const int tail = p + 1 - nb * a.ratio;
  const int body = a.topk * a.ratio;
  if (tid < tail) out[body + tid] = nb * a.ratio + tid;
  if (tid == 0) a.sel_count[row] = body + tail;
}

// Histogram add, aggregated over the lanes of the wave that hit the same bin (the first radix passes see one or two bins
// for nearly every key: fp32 scores of one magnitude share their top bits). Up to two leader rounds of ballot-matched
// lanes add their count with one LDS atomic; the rest add one each.
__device__ __forceinline__ void HistAdd(uint32_t* hist, bool on, uint32_t bin, int lane) {
#pragma unroll
  for (int round = 0; round < 2; ++round) {
    const unsigned long long act = __ballot(on);
    if (act == 0ull) return;
    const int leader = __ffsll(static_cast<long long>(act)) - 1;
    const uint32_t lb = __shfl(bin, leader, 32);
    const unsigned long long m = __ballot(on && bin == lb);
    if (lane == leader) atomicAdd(&hist[lb], static_cast<uint32_t>(__popcll(m)));
    if (bin == lb) on = false;
  }
  if (on) atomicAdd(&hist[bin], 1u);
}

// Exclusive prefix sum of v over the block (kSelThreads), and the block total. `tmp` is kSelWaves uints of LDS.
__device__ __forceinline__ uint32_t BlockExScan(uint32_t v, uint32_t* tmp, uint32_t* total) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  uint32_t incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t u = __shfl_up(incl, o, 32);
    if (lane >= o) incl += u;
  }
  if (lane == 31) tmp[wave] = incl;
  __syncthreads();
  uint32_t before = 0, tot = 0;
#pragma unroll
  for (int w = 0; w < kSelWaves; ++w) {
    const uint32_t t = tmp[w];
    if (w < wave) before += t;
    tot += t;
  }
  __syncthreads();
  *total = tot;
  return before + incl - v;
}

// SelectKernel with thread t owning the CONTIGUOUS blocks t * NREG .. t * NREG + NREG - 1 (in registers), wave-aggregated
// histogram atomics, and the compaction as two block scans (ties, then keeps) instead of one barrier pair per 512 blocks.
// The selected set and its order are the algorithm's (unique) result, so the output is identical to SelectKernel's.
template <int NREG>
__global__ __launch_bounds__(kSelThreads) void SelectOwnKernel(Q4QsaSelectArgs a) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t tmp[kSelWaves];
  __shared__ uint32_t s_digit, s_above, s_neq;

  const int r = blockIdx.x;
  const int row = a.row0 + r;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int p = a.positions[row];
  const int nb = (p + 1) / a.ratio;
  if (nb <= a.topk) {
    if (tid == 0) a.sel_count[row] = -1;  // dense row
    return;
  }
  const uint32_t* scores = reinterpret_cast<const uint32_t*>(a.scores) + static_cast<int64_t>(r) * a.score_stride;
  const int b0 = tid * NREG;
  const int own = max(0, min(NREG, nb - b0));
  uint32_t kreg[NREG];
#pragma unroll
  for (int i = 0; i < NREG; ++i) kreg[i] = i < own ? scores[b0 + i] : 0u;

  // ---- 1. radix select of the K-th largest key (as SelectKernel) ----
  uint32_t prefix = 0, mask = 0;
  uint32_t krem = static_cast<uint32_t>(a.topk);
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NREG; ++i) {
      const uint32_t key = kreg[i];
      HistAdd(hist, i < own && (key & mask) == prefix, (key >> shift) & 255u, lane);
    }
    __syncthreads();
    if (wave == 0) {
      uint32_t h8[8], tot = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        h8[j] = hist[255 - 8 * lane - j];
        tot += h8[j];
      }
      uint32_t incl = tot;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up(incl, o, 32);
        if (lane >= o) incl += v;
      }
      const unsigned long long hit = __ballot(incl >= krem);
      if (lane == __ffsll(static_cast<long long>(hit)) - 1) {
        uint32_t running = incl - tot;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (running + h8[j] >= krem) {
            s_digit = static_cast<uint32_t>(255 - 8 * lane - j);
            s_above = running;
            if (pass == 3) s_neq = h8[j];
            break;
          }
          running += h8[j];
        }
      }
    }
    __syncthreads();
    prefix |= s_digit << shift;
    mask |= 255u << shift;
    krem -= s_above;
    __syncthreads();
  }
  const uint32_t skip_ties = s_neq - krem;  // oldest tied blocks dropped

  // ---- 2. ascending compaction: tie ordinals, then keep slots, each one block scan ----
  uint32_t neq = 0;
#pragma unroll
  for (int i = 0; i < NREG; ++i) neq += (i < own && kreg[i] == prefix) ? 1u : 0u;
  uint32_t total;
  uint32_t tie = BlockExScan(neq, tmp, &total);
  uint32_t nkeep = 0;
#pragma unroll
  for (int i = 0; i < NREG; ++i) {
    const bool eq = i < own && kreg[i] == prefix;
    nkeep += (i < own && (kreg[i] > prefix || (eq && tie >= skip_ties))) ? 1u : 0u;
    tie += eq ? 1u : 0u;
  }
  uint32_t slot = BlockExScan(nkeep, tmp, &total);
  int32_t* out = a.sel_tokens + static_cast<int64_t>(row) * a.sel_stride;
  tie -= neq;
#pragma unroll
  for (int i = 0; i < NREG; ++i) {
    const bool eq = i < own && kreg[i] == prefix;
    if (i < own && (kreg[i] > prefix || (eq && tie >= skip_ties))) {
      const int b = b0 + i;
      for (int j = 0; j < a.ratio; ++j) out[static_cast<int>(slot) * a.ratio + j] = b * a.ratio + j;
      ++slot;
    }
    tie += eq ? 1u : 0u;
  }

  // ---- 3. the incomplete tail ----
  const int tail = p + 1 - nb * a.ratio;
  const int body = a.topk * a.ratio;
  if (tid < tail) out[body + tid] = nb * a.ratio + tid;
  if (tid == 0) a.sel_count[row] = body + tail;
}

// ---- the select over many CUs for a few rows (decode / verify) ----------------------------------------------------------
// kCoopBlocks blocks a row, block c owning the contiguous blocks [c * chunk, c * chunk + chunk), chunk = NREG * kSelThreads,
// thread t of it [c * chunk + t * NREG, + NREG). Each radix pass: the block's LDS histogram is added into the row's global
// histogram, the row's blocks meet at a spin barrier, and every block reads the merged histogram and derives the same digit
// (SelectOwnKernel's scan). After pass 3 each block publishes (keys > S, keys == S) of its slice; one more barrier, and each
// block computes the tie ordinal and output slot of its first block from the earlier blocks' counts: the kept set and order are
// the algorithm's, identical to SelectKernel's. All rows * kCoopBlocks blocks must be resident (rows <= kCoopMaxRows), which
// they are on any GPU with >= 16 CUs. `coop`: kCoopWords zeroed uints a row, left zeroed by the last block of the row to exit.
constexpr int kCoopBlocks = 16;
constexpr int kCoopMaxRows = 4;
constexpr int kCoopHist = 0, kCoopCnt = 4 * 256, kCoopBar = kCoopCnt + 2 * kCoopBlocks, kCoopExit = kCoopBar + 1;
static_assert(kCoopExit + 1 <= Q4_QSA_COOP_WORDS, "coop scratch layout");

__device__ __forceinline__ void CoopBarrier(uint32_t* bar, uint32_t target) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(2);
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

template <int NREG>
__global__ __launch_bounds__(kSelThreads) void SelectCoopKernel(Q4QsaSelectArgs a) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_digit, s_above, s_neq;
  __shared__ uint32_t s_cnt[2 * kCoopBlocks];
  __shared__ uint32_t tmp[kSelWaves];

  const int r = blockIdx.y;
  const int c = blockIdx.x;
  const int row = a.row0 + r;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int p = a.positions[row];
  const int nb = (p + 1) / a.ratio;
  if (nb <= a.topk) {  // dense row: every block of the row returns here, none touches the scratch
    if (c == 0 && tid == 0) a.sel_count[row] = -1;
    return;
  }
  uint32_t* coop = a.coop + static_cast<int64_t>(r) * Q4_QSA_COOP_WORDS;
  const uint32_t* scores = reinterpret_cast<const uint32_t*>(a.scores) + static_cast<int64_t>(r) * a.score_stride;
  constexpr int kChunk = NREG * kSelThreads;
  const int b0 = c * kChunk + tid * NREG;
  const int own = max(0, min(NREG, nb - b0));
  uint32_t kreg[NREG];
#pragma unroll
  for (int i = 0; i < NREG; ++i) kreg[i] = i < own ? scores[b0 + i] : 0u;

  uint32_t prefix = 0, mask = 0;
  uint32_t krem = static_cast<uint32_t>(a.topk);
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NREG; ++i) {
      const uint32_t key = kreg[i];
      HistAdd(hist, i < own && (key & mask) == prefix, (key >> shift) & 255u, lane);
    }
    __syncthreads();
    uint32_t* gh = coop + kCoopHist + pass * 256;
    if (tid < 256 && hist[tid] != 0u) __hip_atomic_fetch_add(&gh[tid], hist[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    CoopBarrier(coop + kCoopBar, static_cast<uint32_t>((pass + 1) * kCoopBlocks));
    if (tid < 256) hist[tid] = __hip_atomic_load(&gh[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (wave == 0) {
      uint32_t h8[8], tot = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        h8[j] = hist[255 - 8 * lane - j];
        tot += h8[j];
      }
      uint32_t incl = tot;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up(incl, o, 32);
        if (lane >= o) incl += v;
      }
      const unsigned long long hit = __ballot(incl >= krem);
      if (lane == __ffsll(static_cast<long long>(hit)) - 1) {
        uint32_t running = incl - tot;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (running + h8[j] >= krem) {
            s_digit = static_cast<uint32_t>(255 - 8 * lane - j);
            s_above = running;
            if (pass == 3) s_neq = h8[j];
            break;
          }
          running += h8[j];
        }
      }
    }
    __syncthreads();
    prefix |= s_digit << shift;
    mask |= 255u << shift;
    krem -= s_above;
    __syncthreads();
  }
  const uint32_t skip_ties = s_neq - krem;  // oldest tied blocks dropped

  // ---- slice counts, published; each block's tie / slot base from the earlier slices ----
  uint32_t ngt = 0, neq = 0;
#pragma unroll
  for (int i = 0; i < NREG; ++i) {
    ngt += (i < own && kreg[i] > prefix) ? 1u : 0u;
    neq += (i < own && kreg[i] == prefix) ? 1u : 0u;
  }
  uint32_t tot_gt, tot_eq;
  (void)BlockExScan(ngt, tmp, &tot_gt);
  uint32_t tie = BlockExScan(neq, tmp, &tot_eq);
  if (tid == 0) {
    __hip_atomic_store(&coop[kCoopCnt + 2 * c], tot_gt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&coop[kCoopCnt + 2 * c + 1], tot_eq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  CoopBarrier(coop + kCoopBar, static_cast<uint32_t>(5 * kCoopBlocks));
  if (tid < 2 * kCoopBlocks) s_cnt[tid] = __hip_atomic_load(&coop[kCoopCnt + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __syncthreads();
  uint32_t tie_base = 0, slot_base = 0;
  for (int cc = 0; cc < c; ++cc) {
    const uint32_t g = s_cnt[2 * cc], e = s_cnt[2 * cc + 1];
    // kept ties of slice cc: ordinals tie_base .. tie_base + e - 1 that are >= skip_ties
    const uint32_t lo = tie_base > skip_ties ? tie_base : skip_ties, hi = tie_base + e;
    slot_base += g + (hi > lo ? hi - lo : 0u);
    tie_base += e;
  }
  // this thread's slot: kept blocks of the earlier threads of the slice (keys > S, plus ties at ordinal >= skip_ties)
  tie += tie_base;
  const uint32_t tlo = tie > skip_ties ? tie : skip_ties, thi = tie + neq;
  uint32_t nkeep = ngt + (thi > tlo ? thi - tlo : 0u);
  uint32_t dummy;
  uint32_t slot = slot_base + BlockExScan(nkeep, tmp, &dummy);
  int32_t* out = a.sel_tokens + static_cast<int64_t>(row) * a.sel_stride;
#pragma unroll
  for (int i = 0; i < NREG; ++i) {
    const bool eq = i < own && kreg[i] == prefix;
    if (i < own && (kreg[i] > prefix || (eq && tie >= skip_ties))) {
      const int b = b0 + i;
      for (int j = 0; j < a.ratio; ++j) out[static_cast<int>(slot) * a.ratio + j] = b * a.ratio + j;
      ++slot;
    }
    tie += eq ? 1u : 0u;
  }
  if (c == kCoopBlocks - 1) {
    const int tail = p + 1 - nb * a.ratio;
    const int body = a.topk * a.ratio;
    if (tid < tail) out[body + tid] = nb * a.ratio + tid;
    if (tid == 0) a.sel_count[row] = body + tail;
  }

  // ---- the last block of the row to exit zeroes the scratch for the next launch ----
  __syncthreads();
  __shared__ uint32_t s_last;
  if (tid == 0) s_last = __hip_atomic_fetch_add(&coop[kCoopExit], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == kCoopBlocks - 1;
  __syncthreads();
  if (s_last) {
    for (int i = tid; i <= kCoopExit; i += kSelThreads) __hip_atomic_store(&coop[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// R4DX_Q4_QSA_SEL_OLD=1: the strided SelectKernel for every length (A/B; the outputs are identical).
bool SelOld() {
  static const bool on = [] {
    const char* e = std::getenv("R4DX_Q4_QSA_SEL_OLD");
    return e != nullptr && e[0] == '1' && e[1] == 0;
  }();
  return on;
}
}  // namespace

extern "C" hipError_t r4dx_q4_qsa_scores(const Q4QsaScoreArgs* a, hipStream_t stream) {
  if (a->rows <= 0 || a->blocks_max <= 0) return hipSuccess;
  const unsigned rows = static_cast<unsigned>(a->rows);
  const unsigned nbk = static_cast<unsigned>(a->blocks_max);
  if (ScoreWmma() && a->rows >= 8) {
    constexpr unsigned per_wg = 8 * kWmmaScoreTiles * 16;
    hipLaunchKernelGGL(ScoreWmmaKernel<2>, dim3((nbk + per_wg - 1) / per_wg, (rows + 7) / 8), dim3(256), 0, stream, *a);
    return hipGetLastError();
  }
  if (a->rows >= 8) {
    hipLaunchKernelGGL((ScoreKernel<8, 2>), dim3((nbk + 2 * kScoreThreads - 1) / (2 * kScoreThreads), (rows + 7) / 8), dim3(kScoreThreads), 0,
                       stream, *a);
  } else if (a->rows >= 4) {
    hipLaunchKernelGGL((ScoreKernel<4, 1>), dim3((nbk + kScoreThreads - 1) / kScoreThreads, (rows + 3) / 4), dim3(kScoreThreads), 0, stream, *a);
  } else {
    hipLaunchKernelGGL((ScoreKernel<1, 1>), dim3((nbk + kScoreThreads - 1) / kScoreThreads, rows), dim3(kScoreThreads), 0, stream, *a);
  }  return hipGetLastError();
}

extern "C" hipError_t r4dx_q4_qsa_select(const Q4QsaSelectArgs* a, hipStream_t stream) {
  if (a->rows <= 0) return hipSuccess;
  if (a->ratio <= 0 || a->ratio > kSelThreads) return hipErrorInvalidValue;  // the tail (< ratio) is written one token per thread
  const dim3 g(static_cast<unsigned>(a->rows));
  const int need = (a->blocks_max + kSelThreads - 1) / kSelThreads;  // 0: unknown -> generic
  if (a->blocks_max > 0 && !SelOld() && a->coop != nullptr && a->rows <= kCoopMaxRows) {
    const int per = (a->blocks_max + kCoopBlocks * kSelThreads - 1) / (kCoopBlocks * kSelThreads);  // keys a thread
    const dim3 gc(kCoopBlocks, static_cast<unsigned>(a->rows));
    if (per <= 1) { hipLaunchKernelGGL(SelectCoopKernel<1>, gc, dim3(kSelThreads), 0, stream, *a); return hipGetLastError(); }
    if (per <= 2) { hipLaunchKernelGGL(SelectCoopKernel<2>, gc, dim3(kSelThreads), 0, stream, *a); return hipGetLastError(); }
    if (per <= 4) { hipLaunchKernelGGL(SelectCoopKernel<4>, gc, dim3(kSelThreads), 0, stream, *a); return hipGetLastError(); }
    if (per <= 8) { hipLaunchKernelGGL(SelectCoopKernel<8>, gc, dim3(kSelThreads), 0, stream, *a); return hipGetLastError(); }
    if (per <= 16) { hipLaunchKernelGGL(SelectCoopKernel<16>, gc, dim3(kSelThreads), 0, stream, *a); return hipGetLastError(); }
  }
  if (a->blocks_max > 0 && !SelOld()) {
    if (need <= 16) hipLaunchKernelGGL(SelectOwnKernel<16>, g, dim3(kSelThreads), 0, stream, *a);
    else if (need <= 32) hipLaunchKernelGGL(SelectOwnKernel<32>, g, dim3(kSelThreads), 0, stream, *a);
    else if (need <= 64) hipLaunchKernelGGL(SelectOwnKernel<64>, g, dim3(kSelThreads), 0, stream, *a);
    else if (need <= 128) hipLaunchKernelGGL(SelectOwnKernel<128>, g, dim3(kSelThreads), 0, stream, *a);
    else hipLaunchKernelGGL(SelectKernel<0>, g, dim3(kSelThreads), 0, stream, *a);
    return hipGetLastError();
  }
  if (a->blocks_max <= 0) hipLaunchKernelGGL(SelectKernel<0>, g, dim3(kSelThreads), 0, stream, *a);
  else if (need <= 16) hipLaunchKernelGGL(SelectKernel<16>, g, dim3(kSelThreads), 0, stream, *a);
  else if (need <= 32) hipLaunchKernelGGL(SelectKernel<32>, g, dim3(kSelThreads), 0, stream, *a);
  else if (need <= 64) hipLaunchKernelGGL(SelectKernel<64>, g, dim3(kSelThreads), 0, stream, *a);
  else hipLaunchKernelGGL(SelectKernel<0>, g, dim3(kSelThreads), 0, stream, *a);
  return hipGetLastError();
}
