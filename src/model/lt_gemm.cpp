// See lt_gemm.h. Started as the R4DX_LT experiment of b527374 (branch iq4r-probe-experiments).
#include "lt_gemm.h"

#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#include "kernels/model_kernels.h"
#include "quant_linear.h"
#include "r4dx/core/error.hpp"

namespace r4dx::model {
namespace {

void LtCheck(hipblasStatus_t st, const char* what) {
  if (st != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("hipBLASLt ") + what + " failed: " + std::to_string(static_cast<int>(st)));
  }
}

constexpr size_t kWorkspace = size_t{64} << 20;

struct Plan {
  bool ok = false;
  hipblasLtMatmulDesc_t desc{};
  hipblasLtMatrixLayout_t la{}, lb{}, lc{};
  hipblasLtMatmulAlgo_t algo{};
};

using Key = std::tuple<int64_t, int64_t, int64_t>;

struct Device {
  hipblasLtHandle_t handle{};
  void* ws = nullptr;
  hipStream_t own = nullptr;  // LtWarmup's first matmul runs here: a hipBLASLt kernel slows later decode on its queue
  std::map<Key, Plan> plans;         // exact (M, N, K)
  std::map<Key, Plan> bucket_plans;  // (bucket M, N, K), timed
  std::string arch;                   // gcnArchName, the cache file's device key
  std::map<Key, int> saved;           // (bucket M, N, K) -> hipBLASLt algorithm index, from the cache file
  std::map<int, hipblasLtMatmulAlgo_t> resolved;  // index -> algorithm, resolved at LtWarmup (getAlgosFromIndex is slow)
  std::map<const void*, uint16_t*> w_bf16;  // weight copies, live for the process
  // The copies are carved from slabs reserved by LtWarmup. After warmup (frozen) nothing allocates or syncs: a prefill step
  // under tensor parallelism runs inside collectives (docs/tp.md 6.3.7), where an implicit device sync deadlocks the ranks.
  std::vector<std::pair<char*, size_t>> slabs;  // (next free byte, bytes left)
  bool frozen = false;
};

// 256-byte aligned VRAM for a weight copy from a reserved slab; null when none has room (the weight keeps its own kernel).
uint16_t* SlabAlloc(Device& dv, size_t bytes) {
  bytes = (bytes + 255) & ~size_t{255};
  for (auto& s : dv.slabs) {
    if (s.second >= bytes) {
      uint16_t* out = reinterpret_cast<uint16_t*>(s.first);
      s.first += bytes;
      s.second -= bytes;
      return out;
    }
  }
  return nullptr;
}

std::mutex g_mu;
std::map<int, std::unique_ptr<Device>> g_dev;

// The timed algorithm choices persist in R4DX_LT_CACHE (default %LOCALAPPDATA%\r4dx\lt_algos.txt on
// Windows, $XDG_CACHE_HOME/r4dx/lt_algos.txt or $HOME/.cache/r4dx/lt_algos.txt on POSIX), one line
// per "arch hipblaslt_version bucketM N K index". A fixed choice keeps greedy output repeatable across
// runs (two algorithms round differently, and timing noise alone can flip the pick) and skips the timing syncs.
std::string CachePath() {
  if (const char* e = std::getenv("R4DX_LT_CACHE")) return e;
#ifdef _WIN32
  const char* la = std::getenv("LOCALAPPDATA");
  return la != nullptr ? std::string(la) + "\\r4dx\\lt_algos.txt" : std::string();
#else
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && *xdg != '\0') {
    return std::string(xdg) + "/r4dx/lt_algos.txt";
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
    return std::string(home) + "/.cache/r4dx/lt_algos.txt";
  }
  return std::string();
#endif
}

std::string LibTag() {
  int v = 0;
  hipblasLtHandle_t h{};
  if (hipblasLtCreate(&h) == HIPBLAS_STATUS_SUCCESS) {
    static_cast<void>(hipblasLtGetVersion(h, &v));
    hipblasLtDestroy(h);
  }
  return std::to_string(v);
}

void LoadCache(Device& dv) {
  const std::string path = CachePath();
  if (path.empty()) return;
  std::ifstream f(path);
  const std::string lib = LibTag();
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string arch, ver;
    long long m = 0, n = 0, k = 0;
    int idx = 0;
    if (is >> arch >> ver >> m >> n >> k >> idx && arch == dv.arch && ver == lib) dv.saved[std::make_tuple(m, n, k)] = idx;
  }
}

void SaveCache(const Device& dv, int64_t M, int64_t N, int64_t K, int idx) {
  const std::string path = CachePath();
  if (path.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
  std::ofstream f(path, std::ios::app);
  f << dv.arch << " " << LibTag() << " " << M << " " << N << " " << K << " " << idx << "\n";
}

Device& Dev() {
  int d = 0;
  R4DX_HIP_CHECK(hipGetDevice(&d));
  auto& p = g_dev[d];
  if (!p) {
    p = std::make_unique<Device>();
    LtCheck(hipblasLtCreate(&p->handle), "create");
    R4DX_HIP_CHECK(hipMalloc(&p->ws, kWorkspace));
    R4DX_HIP_CHECK(hipStreamCreateWithFlags(&p->own, hipStreamNonBlocking));
    hipDeviceProp_t prop{};
    R4DX_HIP_CHECK(hipGetDeviceProperties(&prop, d));
    p->arch = prop.gcnArchName;
    LoadCache(*p);
  }
  return *p;
}

// column-major view: D^T [N, M] = op_T(W: K x N, ld K) * X^T (K x M, ld K)
void MakeLayouts(Plan& p, int64_t M, int64_t N, int64_t K) {
  LtCheck(hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F), "desc");
  const hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
  LtCheck(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)), "transa");
  LtCheck(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)), "transb");
  LtCheck(hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16BF, K, N, K), "layout a");
  LtCheck(hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16BF, K, M, K), "layout b");
  LtCheck(hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16BF, N, M, N), "layout c");
}

int Heuristics(Device& dv, const Plan& p, hipblasLtMatmulHeuristicResult_t* res, int want) {
  hipblasLtMatmulPreference_t pref;
  LtCheck(hipblasLtMatmulPreferenceCreate(&pref), "pref");
  size_t wsb = kWorkspace;
  LtCheck(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)), "pref ws");
  int got = 0;
  const hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(dv.handle, p.desc, p.la, p.lb, p.lc, p.lc, pref, want, res, &got);
  hipblasLtMatmulPreferenceDestroy(pref);
  return hs == HIPBLAS_STATUS_SUCCESS ? got : 0;
}

bool Verbose() {
  static const bool v = std::getenv("R4DX_LT_VERBOSE") != nullptr;
  return v;
}

// The fastest of the heuristic's top 4, timed on scratch operands (contents irrelevant).
Plan MakePlanTimed(Device& dv, hipStream_t stream, int64_t M, int64_t N, int64_t K) {
  Plan p;
  MakeLayouts(p, M, N, K);
  if (auto si = dv.saved.find(std::make_tuple(M, N, K)); si != dv.saved.end()) {
    auto ri = dv.resolved.find(si->second);
    size_t wsz = 0;
    const float a1 = 1.f, b0 = 0.f;
    if (ri != dv.resolved.end() &&
        hipblaslt_ext::matmulIsAlgoSupported(dv.handle, p.desc, &a1, p.la, p.lb, &b0, p.lc, p.lc, ri->second, wsz) ==
            HIPBLAS_STATUS_SUCCESS &&
        wsz <= kWorkspace) {
      p.algo = ri->second;
      p.ok = true;
      return p;
    }
  }
  hipblasLtMatmulHeuristicResult_t res[4];
  const int got = Heuristics(dv, p, res, 4);
  if (got == 0) return p;
  if (dv.frozen) {  // a shape warmup did not see: the heuristic's first choice (deterministic, no sync)
    p.algo = res[0].algo;
    p.ok = true;
    return p;
  }
  void *x = nullptr, *w = nullptr, *y = nullptr;
  R4DX_HIP_CHECK(hipStreamSynchronize(stream));
  R4DX_HIP_CHECK(hipMalloc(&x, static_cast<size_t>(M * K * 2)));
  R4DX_HIP_CHECK(hipMalloc(&w, static_cast<size_t>(N * K * 2)));
  R4DX_HIP_CHECK(hipMalloc(&y, static_cast<size_t>(M * N * 2)));
  R4DX_HIP_CHECK(hipMemsetAsync(x, 0, static_cast<size_t>(M * K * 2), stream));
  R4DX_HIP_CHECK(hipMemsetAsync(w, 0, static_cast<size_t>(N * K * 2), stream));
  const float alpha = 1.f, beta = 0.f;
  hipEvent_t e0, e1;
  R4DX_HIP_CHECK(hipEventCreate(&e0));
  R4DX_HIP_CHECK(hipEventCreate(&e1));
  float best = 1e30f;
  for (int i = 0; i < got; ++i) {
    if (hipblasLtMatmul(dv.handle, p.desc, &alpha, w, p.la, x, p.lb, &beta, y, p.lc, y, p.lc, &res[i].algo, dv.ws,
                        kWorkspace, stream) != HIPBLAS_STATUS_SUCCESS) {
      continue;
    }
    R4DX_HIP_CHECK(hipEventRecord(e0, stream));
    for (int r = 0; r < 5; ++r) {
      static_cast<void>(hipblasLtMatmul(dv.handle, p.desc, &alpha, w, p.la, x, p.lb, &beta, y, p.lc, y, p.lc,
                                        &res[i].algo, dv.ws, kWorkspace, stream));
    }
    R4DX_HIP_CHECK(hipEventRecord(e1, stream));
    R4DX_HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.f;
    R4DX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    if (ms < best) {
      best = ms;
      p.algo = res[i].algo;
      p.ok = true;
    }
  }
  static_cast<void>(hipEventDestroy(e0));
  static_cast<void>(hipEventDestroy(e1));
  static_cast<void>(hipFree(x));
  static_cast<void>(hipFree(w));
  static_cast<void>(hipFree(y));
  if (p.ok) {
    const int idx = hipblaslt_ext::getIndexFromAlgo(p.algo);
    dv.saved[std::make_tuple(M, N, K)] = idx;
    SaveCache(dv, M, N, K, idx);
  }
  if (Verbose()) {
    std::fprintf(stderr, "[lt] timed M %lld N %lld K %lld: %s, %.1f TFLOP/s\n", static_cast<long long>(M),
                 static_cast<long long>(N), static_cast<long long>(K), p.ok ? "ok" : "none",
                 p.ok ? 2.0 * M * N * K * 5 / (best * 1e-3) / 1e12 : 0.0);
  }
  return p;
}

int64_t Bucket(int64_t M) {
  int64_t b = 256;
  while (b < M) b <<= 1;
  return b;
}

// Layouts for exactly M; the algorithm timed at the bucket's M, else the heuristic's first for this M.
Plan MakePlan(Device& dv, hipStream_t stream, int64_t M, int64_t N, int64_t K) {
  const int64_t bm = Bucket(M);
  auto bk = std::make_tuple(bm, N, K);
  auto bi = dv.bucket_plans.find(bk);
  if (bi == dv.bucket_plans.end()) bi = dv.bucket_plans.emplace(bk, MakePlanTimed(dv, stream, bm, N, K)).first;
  if (bm == M) return bi->second;
  Plan p;
  MakeLayouts(p, M, N, K);
  if (bi->second.ok) {
    hipblasLtMatmulAlgo_t a = bi->second.algo;
    size_t wsz = 0;
    const float alpha = 1.f, beta = 0.f;
    if (hipblaslt_ext::matmulIsAlgoSupported(dv.handle, p.desc, &alpha, p.la, p.lb, &beta, p.lc, p.lc, a, wsz) ==
            HIPBLAS_STATUS_SUCCESS &&
        wsz <= kWorkspace) {
      p.algo = a;
      p.ok = true;
      return p;
    }
  }
  hipblasLtMatmulHeuristicResult_t res[1];
  if (Heuristics(dv, p, res, 1) > 0) {
    p.algo = res[0].algo;
    p.ok = true;
  }
  return p;
}

}  // namespace

namespace {
// R4DX_LT: unset = on for the models that call LtWarmup (qwen4moe); 1 = every w8a16 / bf16 linear; 0 = off.
int LtEnv() {
  static const int v = [] {
    const char* e = std::getenv("R4DX_LT");
    return e == nullptr ? -1 : (e[0] == '0' ? 0 : 1);
  }();
  return v;
}
bool g_active = false;
int64_t g_default_min_rows = 256;
}  // namespace

void LtWarmup(hipStream_t stream, const std::vector<std::pair<int64_t, int64_t>>& shapes, size_t w8_bytes,
              int64_t max_rows, int64_t min_rows) {
  if (LtEnv() == 0) return;
  std::lock_guard<std::mutex> lk(g_mu);
  g_active = true;
  if (min_rows > 0 && min_rows < g_default_min_rows) g_default_min_rows = min_rows;
  Device& dv = Dev();
  // the first heuristic query and matmul load hipBLASLt's code objects (~0.35 s): pay that at model load
  static_cast<void>(stream);
  dv.frozen = false;
  if (!dv.saved.empty() && dv.resolved.empty()) {
    std::vector<int> idx;
    for (const auto& kv : dv.saved) idx.push_back(kv.second);
    std::vector<hipblasLtMatmulHeuristicResult_t> r;
    if (hipblaslt_ext::getAlgosFromIndex(dv.handle, idx, r) == HIPBLAS_STATUS_SUCCESS) {
      for (const auto& h : r) {
        hipblasLtMatmulAlgo_t a = h.algo;
        dv.resolved[hipblaslt_ext::getIndexFromAlgo(a)] = h.algo;
      }
    }
  }
  // one real launch (a cached plan skips the timing launches): loads the code objects now
  Plan p = MakePlanTimed(dv, dv.own, 256, 256, 256);
  if (p.ok) {
    void* buf = nullptr;
    R4DX_HIP_CHECK(hipMalloc(&buf, 3 * 256 * 256 * 2));
    R4DX_HIP_CHECK(hipMemsetAsync(buf, 0, 3 * 256 * 256 * 2, dv.own));
    char* b = static_cast<char*>(buf);
    const float alpha = 1.f, beta = 0.f;
    LtCheck(hipblasLtMatmul(dv.handle, p.desc, &alpha, b, p.la, b + 131072, p.lb, &beta, b + 262144, p.lc, b + 262144, p.lc,
                            &p.algo, dv.ws, kWorkspace, dv.own),
            "warmup matmul");
    R4DX_HIP_CHECK(hipStreamSynchronize(dv.own));
    static_cast<void>(hipFree(buf));
  }
  // the bf16 copies of this stage's w8a16 weights (made at first use, into this reservation)
  if (w8_bytes > 0) {
    void* s = nullptr;
    if (hipMalloc(&s, w8_bytes) == hipSuccess) {
      dv.slabs.emplace_back(static_cast<char*>(s), w8_bytes);
    } else {
      static_cast<void>(hipGetLastError());
      std::fprintf(stderr, "[lt] no VRAM for %.2f GiB of bf16 weight copies: the w8a16 kernels stay\n", w8_bytes / 1073741824.0);
    }
  }
  // every (bucket, N, K) prefill can ask for: timed once ever (then the cache file), never during a step
  for (const auto& [n, k] : shapes) {
    for (int64_t b = 256; b <= Bucket(max_rows); b <<= 1) {
      const auto key = std::make_tuple(b, n, k);
      if (dv.bucket_plans.find(key) == dv.bucket_plans.end()) dv.bucket_plans.emplace(key, MakePlanTimed(dv, dv.own, b, n, k));
    }
  }
  if (Verbose()) {
    int d = 0;
    static_cast<void>(hipGetDevice(&d));
    std::fprintf(stderr, "[lt] warmup device %d: %zu shapes, reserved %.3f GiB\n", d, shapes.size(), w8_bytes / 1073741824.0);
  }
  dv.frozen = true;
}

bool LtEnabled(int64_t M) {
  const bool on = LtEnv() == 1 || (LtEnv() == -1 && g_active);
  static const int64_t env_min_rows = [] {
    const char* e = std::getenv("R4DX_LT_MIN_ROWS");
    return e != nullptr ? std::atoll(e) : -1LL;
  }();
  const int64_t min_rows = env_min_rows >= 0 ? env_min_rows : g_default_min_rows;
  return on && M >= min_rows;
}

bool LtGemmBf16(hipStream_t stream, const uint16_t* x, const uint16_t* w, uint16_t* y, int64_t M, int64_t N, int64_t K) {
  std::lock_guard<std::mutex> lk(g_mu);
  Device& dv = Dev();
  const auto key = std::make_tuple(M, N, K);
  auto it = dv.plans.find(key);
  if (it == dv.plans.end()) it = dv.plans.emplace(key, MakePlan(dv, stream, M, N, K)).first;
  const Plan& p = it->second;
  if (!p.ok) return false;
  const float alpha = 1.f, beta = 0.f;
  LtCheck(hipblasLtMatmul(dv.handle, p.desc, &alpha, w, p.la, x, p.lb, &beta, y, p.lc, y, p.lc, &p.algo, dv.ws,
                          kWorkspace, stream),
          "matmul");
  return true;
}

const uint16_t* LtBf16FromW8(const QuantLinear& w, hipStream_t stream) {
  static const bool w8_on = [] {
    const char* e = std::getenv("R4DX_LT_W8");
    return !(e != nullptr && e[0] == '0');
  }();
  if (!w8_on) return nullptr;
  if (w.layout != Layout::kW8a16 || w.w8_wq.empty() || w.w8_ws.empty() || w.w8a16_group <= 0 || w.K % 32 != 0 ||
      w.N % 16 != 0) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_mu);
  Device& dv = Dev();
  const void* key = w.w8_wq.data();
  auto it = dv.w_bf16.find(key);
  if (it != dv.w_bf16.end()) return it->second;
  uint16_t* out = SlabAlloc(dv, static_cast<size_t>(w.N * w.K * 2));
  if (out == nullptr) {
    dv.w_bf16.emplace(key, nullptr);  // out of VRAM: this weight keeps the w8a16 kernel
    if (Verbose()) std::fprintf(stderr, "[lt] no VRAM for a bf16 copy of [%lld, %lld]\n", (long long)w.N, (long long)w.K);
    return nullptr;
  }
  r4dx_model_w8a16_dequant_bf16(reinterpret_cast<int64_t>(w.w8_wq.data()), reinterpret_cast<int64_t>(w.w8_ws.data()),
                                reinterpret_cast<int64_t>(out), w.N, w.K, w.w8a16_group,
                                reinterpret_cast<int64_t>(stream));
  dv.w_bf16.emplace(key, out);
  if (Verbose()) {
    static double tot[16] = {};
    int d = 0;
    static_cast<void>(hipGetDevice(&d));
    tot[d & 15] += w.N * w.K * 2.0;
    std::fprintf(stderr, "[lt] copy dev %d [%lld, %lld] total %.3f GiB\n", d, (long long)w.N, (long long)w.K, tot[d & 15] / 1073741824.0);
  }
  return out;
}

}  // namespace r4dx::model
