// tool_ngram_read_bench: times NgramReader batches of random rows on the sidecar alone (no GPU), batch by batch, to
// separate the drive's behaviour from the model's.
//
//   tool_ngram_read_bench [--sidecar PATH] [--rows-per-batch 16384] [--batches 40] [--qd 256] [--threads 4]
//                         [--inflight 2] [--seed 1] [--open-delay S]
//
// --inflight batches are kept submitted (prefill's look-ahead keeps 2). Prints each batch's latency and the rate.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "r4dx/model/qwen4moe/ngram_reader.h"
#include "r4dx/model/qwen4moe/ngram_sidecar.h"

using namespace r4dx::model::qwen4moe;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  std::string path = "E:\\models\\r4dx\\qwen4-35b-a3b-abliterated.r4dx-ngram";
  size_t per = 16384, batches = 40, qd = 256, threads = 4, inflight = 2;
  uint64_t seed = 1;
  double open_delay = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--sidecar") path = next();
    else if (k == "--rows-per-batch") per = std::stoull(next());
    else if (k == "--batches") batches = std::stoull(next());
    else if (k == "--qd") qd = std::stoull(next());
    else if (k == "--threads") threads = std::stoull(next());
    else if (k == "--inflight") inflight = std::stoull(next());
    else if (k == "--seed") seed = std::stoull(next());
    else if (k == "--open-delay") open_delay = std::stod(next());
    else throw std::runtime_error("unknown flag " + k);
  }
  try {
    const NgramSidecar sc = NgramSidecar::Open(path);
    NgramReader::Options o;
    o.queue_depth = qd;
    o.completion_threads = threads;
    NgramReader reader(sc, o);
    const uint64_t rows = sc.header().rows;
    const size_t rb = sc.header().row_bytes;
    std::printf("[ngram-bench] %s: %llu rows x %zu B, unbuffered %d, qd %zu, threads %zu, %zu rows/batch, %zu in flight\n",
                path.c_str(), static_cast<unsigned long long>(rows), rb, reader.unbuffered() ? 1 : 0, qd, threads, per,
                inflight);
    if (open_delay > 0) std::this_thread::sleep_for(std::chrono::duration<double>(open_delay));
    struct Pending {
      NgramReader::Handle h;
      Clock::time_point t;
    };
    std::vector<std::vector<int64_t>> ids(inflight, std::vector<int64_t>(per));
    std::vector<std::vector<uint8_t>> dst(inflight, std::vector<uint8_t>(per * rb));
    std::deque<Pending> q;
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const auto t_all = Clock::now();
    size_t submitted = 0;
    for (size_t done = 0; done < batches;) {
      while (q.size() < inflight && submitted < batches) {
        auto& v = ids[submitted % inflight];
        for (auto& id : v) {
          x ^= x << 13; x ^= x >> 7; x ^= x << 17;
          id = static_cast<int64_t>(x % rows);
        }
        q.push_back({reader.Submit(v.data(), per, dst[submitted % inflight].data()), Clock::now()});
        ++submitted;
      }
      const Pending p = q.front();
      q.pop_front();
      const NgramReader::Result r = reader.Wait(p.h);
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - p.t).count();
      const double t = std::chrono::duration<double>(Clock::now() - t_all).count();
      std::printf("batch %3zu  t %6.2f s  latency %7.1f ms  read %6.1f ms  sectors %zu  %.0f k sectors/s\n", done, t, ms,
                  r.elapsed_seconds * 1e3, r.sectors_read, r.sectors_read / r.elapsed_seconds / 1e3);
      ++done;
    }
    const double s = std::chrono::duration<double>(Clock::now() - t_all).count();
    std::printf("[ngram-bench] %zu rows in %.2f s = %.0f k rows/s\n", batches * per, s, batches * per / s / 1e3);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
