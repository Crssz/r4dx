// tool_q4moe_prefill_bench -- long-context prefill benchmark for a qwen4_moe container (default 131072 prompt tokens).
//
// Loads the model the way r4dx-cli does (LoadTextModel: --tp 1 = the two-stage layer split, --tp 2 = Qwen4MoeTpModel),
// then feeds the prompt as consecutive Prefill() calls of --segment tokens each (Prefill continues at PositionCount(), so
// this is ONE sequence; each call is still chunked into 256-row chunks inside the model). Every segment is timed on the host
// (Prefill returns only after the last row's logits are back, so the wall time covers the GPU work), which gives the
// prefill rate as a function of context depth -- where attention / QSA cost grows. TTFT = the sum of the segments.
// Then --decode greedy steps at the full context.
//
// No tokenizer: the prompt is deterministic pseudo-random token ids (--seed) in [--id-lo, --id-hi), which spreads the
// router over the experts like real text does; --tokens-json tiles real ids instead ({"segments":[{"token_ids":[...]}]}).
//
//   tool_q4moe_prefill_bench [--container PATH] [--tokens 131072] [--segment 4096] [--tp 1|2] [--decode 32]
//                            [--warmup 1] [--max-ctx N] [--seed 1] [--tokens-json PATH] [--json OUT]
//
// A/B the prefill MoE path with R4DX_Q4_PREFILL_HOST_MOE=1 (old host-routed experts).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "mtp_adaptive.hpp"
#include "nlohmann/json.hpp"
#include "text_model.h"

using r4dx::model::Layout;
using r4dx::model::ModelOptions;
using r4dx::model::TextModel;
using r4dx::model::TpOptions;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
  std::string container = "E:\\models\\r4dx\\qwen4-35b-a3b-abliterated-w4a16.r4dx";
  int64_t tokens = 131072;
  int64_t segment = 4096;
  int tp = 1;
  int64_t mtp = 0;
  int64_t decode = 32;
  int64_t warmup = 1;
  int64_t warmup_tokens = 512;
  double idle_before = 0;  // seconds of sleep between the warm-up and the measured prefill
  int tp_ar_nb_large = -1;    // -1 = TpOptions default
  int tp_submit_layers = -1;
  int tp_max_inflight = -1;
  int64_t max_ctx = 0;  // 0 = tokens + decode + 256, rounded up to 1024
  uint64_t seed = 1;
  int32_t id_lo = 1000;
  int32_t id_hi = 150000;
  std::string tokens_json;
  int64_t repeat = 0;  // --repeat N: after the decode, Reset and prefill the same prompt again (n-gram cache best case)
  std::string json_out;
  std::string dump_logits;     // float32 [segments][vocab]: the logits at the end of every segment
  std::string compare_logits;  // a --dump-logits file of the same prompt/segments: per-segment KL(base || this), top-1
};

[[noreturn]] void Usage(const std::string& why) {
  throw std::invalid_argument(why +
                              "\nusage: tool_q4moe_prefill_bench [--container PATH] [--tokens N] [--segment N] [--tp 1|2] "
                              "[--decode N] [--warmup 0|1] [--warmup-tokens N] [--max-ctx N] [--seed N] [--id-lo N] "
                              "[--id-hi N] [--tokens-json PATH] [--json OUT] [--tp-ar-nb-large N] "
                              "[--tp-submit-layers N] [--tp-max-inflight N] [--mtp N] [--dump-logits OUT] [--compare-logits BASE]");
}

Args ParseArgs(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    const auto next = [&]() -> std::string {
      if (i + 1 >= argc) Usage(k + " requires a value");
      return argv[++i];
    };
    if (k == "--container") a.container = next();
    else if (k == "--tokens") a.tokens = std::stoll(next());
    else if (k == "--segment") a.segment = std::stoll(next());
    else if (k == "--tp") a.tp = std::stoi(next());
    else if (k == "--mtp") a.mtp = std::stoll(next());
    else if (k == "--decode") a.decode = std::stoll(next());
    else if (k == "--warmup") a.warmup = std::stoll(next());
    else if (k == "--warmup-tokens") a.warmup_tokens = std::stoll(next());
    else if (k == "--idle-before") a.idle_before = std::stod(next());
    else if (k == "--tp-ar-nb-large") a.tp_ar_nb_large = std::stoi(next());
    else if (k == "--tp-submit-layers") a.tp_submit_layers = std::stoi(next());
    else if (k == "--tp-max-inflight") a.tp_max_inflight = std::stoi(next());
    else if (k == "--max-ctx") a.max_ctx = std::stoll(next());
    else if (k == "--seed") a.seed = std::stoull(next());
    else if (k == "--id-lo") a.id_lo = std::stoi(next());
    else if (k == "--id-hi") a.id_hi = std::stoi(next());
    else if (k == "--tokens-json") a.tokens_json = next();
    else if (k == "--repeat") a.repeat = std::stoll(next());
    else if (k == "--json") a.json_out = next();
    else if (k == "--dump-logits") a.dump_logits = next();
    else if (k == "--compare-logits") a.compare_logits = next();
    else if (k == "-h" || k == "--help") Usage("help");
    else Usage("unknown flag: " + k);
  }
  if (a.tokens < 1) Usage("--tokens must be >= 1");
  if (a.segment < 1) Usage("--segment must be >= 1");
  if (a.tp != 1 && a.tp != 2) Usage("--tp must be 1 or 2");
  if (a.mtp < 0) Usage("--mtp must be >= 0");
  if (a.decode < 0) Usage("--decode must be >= 0");
  if (a.id_lo < 0 || a.id_hi <= a.id_lo) Usage("need 0 <= --id-lo < --id-hi");
  if (a.max_ctx == 0) a.max_ctx = ((a.tokens + a.decode + 256 + 1023) / 1024) * 1024;
  if (a.max_ctx < a.tokens + a.decode) Usage("--max-ctx is smaller than --tokens + --decode");
  return a;
}

std::vector<int32_t> MakePrompt(const Args& a) {
  std::vector<int32_t> ids(static_cast<size_t>(a.tokens));
  if (!a.tokens_json.empty()) {
    std::ifstream f(a.tokens_json, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + a.tokens_json);
    const auto src = nlohmann::json::parse(f).at("segments").at(0).at("token_ids").get<std::vector<int32_t>>();
    if (src.empty()) throw std::runtime_error("no token ids in " + a.tokens_json);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = src[i % src.size()];
    return ids;
  }
  uint64_t s = a.seed * 0x9E3779B97F4A7C15ull + 1;  // xorshift64*
  const uint64_t span = static_cast<uint64_t>(a.id_hi - a.id_lo);
  for (auto& id : ids) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    id = a.id_lo + static_cast<int32_t>((s * 0x2545F4914F6CDD1Dull >> 33) % span);
  }
  return ids;
}

double Sec(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

void PrintVram(const TextModel& m) {
  for (const auto& v : m.Vram()) {
    std::printf("  VRAM rank %d dev %d: used %.2f / %.2f GiB (free %.2f), r4dx buffers %.2f GiB\n", v.rank, v.device,
                v.used_gib, v.total_gib, v.free_gib, v.buffers_gib);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = ParseArgs(argc, argv);
    const std::vector<int32_t> prompt = MakePrompt(a);

    ModelOptions opts;
    opts.container_path = a.container;
    const auto detected = r4dx::model::DetectDefaultLayout(a.container);
    opts.layout = detected ? r4dx::model::LayoutFromName(*detected) : Layout::kBf16;
    opts.max_ctx = a.max_ctx;
    opts.mtp_draft_k = a.mtp;
    TpOptions tp;
    tp.world = a.tp;
    if (a.tp_ar_nb_large >= 0) tp.ar_nb_large = a.tp_ar_nb_large;
    if (a.tp_submit_layers >= 0) tp.submit_layers = a.tp_submit_layers;
    if (a.tp_max_inflight >= 0) tp.max_inflight_units = a.tp_max_inflight;

    std::printf("[bench] container %s, layout %s, --tp %d, %lld tokens in segments of %lld, max_ctx %lld, %s\n",
                a.container.c_str(), detected ? detected->c_str() : "bf16", a.tp, static_cast<long long>(a.tokens),
                static_cast<long long>(a.segment), static_cast<long long>(a.max_ctx),
                a.tokens_json.empty() ? "random ids" : ("tiled " + a.tokens_json).c_str());
    std::fflush(stdout);
    const auto tl = Clock::now();
    std::unique_ptr<TextModel> m = r4dx::model::LoadTextModel(opts, tp);
    const double load_s = Sec(tl);
    std::printf("[bench] loaded in %.1f s\n", load_s);
    PrintVram(*m);

    if (a.warmup > 0) {  // first-touch allocations, kernel module loads, TP warm-up -- kept out of the numbers
      const auto tw = Clock::now();
      const int64_t wn = std::min(a.tokens, a.warmup_tokens);  // the prompt's tail: disjoint from the measured head, so the n-gram cache starts cold for it
      m->Prefill(std::vector<int32_t>(prompt.end() - wn, prompt.end()));
      if (a.mtp > 0) {
        (void)m->DecodeStepMtpGreedy(prompt[0], a.mtp);
      } else {
        m->DecodeStepGreedy(prompt[0]);
      }
      m->Reset();
      std::printf("[bench] warm-up %.2f s\n", Sec(tw));
    }
    if (a.idle_before > 0) {  // an idle gap like a server's between requests (NVMe power states, cache decay)
      std::printf("[bench] idle %.1f s\n", a.idle_before);
      std::this_thread::sleep_for(std::chrono::duration<double>(a.idle_before));
    }

    nlohmann::json segs = nlohmann::json::array();
    std::printf("\n| ctx start | ctx end | segment s | segment tok/s | cumulative s | cumulative tok/s |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|\n");
    double total_s = 0;
    std::vector<float> logits;
    std::vector<float> all_logits;  // every segment's last-position logits, for --dump-logits / --compare-logits
    for (int64_t p0 = 0; p0 < a.tokens; p0 += a.segment) {
      const int64_t p1 = std::min(a.tokens, p0 + a.segment);
      const std::vector<int32_t> seg(prompt.begin() + p0, prompt.begin() + p1);
      const auto t0 = Clock::now();
      logits = m->Prefill(seg);
      const double s = Sec(t0);
      all_logits.insert(all_logits.end(), logits.begin(), logits.end());
      total_s += s;
      const double rate = static_cast<double>(p1 - p0) / s, cum_rate = static_cast<double>(p1) / total_s;
      std::printf("| %lld | %lld | %.3f | %.1f | %.2f | %.1f |\n", static_cast<long long>(p0), static_cast<long long>(p1),
                  s, rate, total_s, cum_rate);
      std::fflush(stdout);
      segs.push_back({{"start", p0}, {"end", p1}, {"s", s}, {"tok_s", rate}, {"cum_s", total_s}});
    }
    if (m->PositionCount() != a.tokens) {
      throw std::runtime_error("PositionCount " + std::to_string(m->PositionCount()) + " != " + std::to_string(a.tokens));
    }
    const int32_t first = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::printf("\n[bench] TTFT (prefill %lld tok): %.2f s = %.1f tok/s; first token %d\n",
                static_cast<long long>(a.tokens), total_s, static_cast<double>(a.tokens) / total_s, first);
    // FNV-1a over the last logits' bytes: equal hashes = bit-identical prefill output (compare runs of one config)
    uint64_t hash = 1469598103934665603ull;
    for (const float v : logits) {
      uint32_t u;
      std::memcpy(&u, &v, 4);
      for (int i = 0; i < 4; ++i) hash = (hash ^ ((u >> (8 * i)) & 0xFF)) * 1099511628211ull;
    }
    std::printf("[bench] logits fnv1a %016llx\n", static_cast<unsigned long long>(hash));
    if (!a.dump_logits.empty()) {
      std::ofstream(a.dump_logits, std::ios::binary)
          .write(reinterpret_cast<const char*>(all_logits.data()), static_cast<std::streamsize>(all_logits.size() * 4));
      std::printf("[bench] wrote %zu segment logits to %s\n", all_logits.size() / logits.size(), a.dump_logits.c_str());
    }
    if (!a.compare_logits.empty()) {
      std::ifstream f(a.compare_logits, std::ios::binary | std::ios::ate);
      if (!f) throw std::runtime_error("cannot open " + a.compare_logits);
      const size_t bytes = static_cast<size_t>(f.tellg());
      if (bytes != all_logits.size() * 4) {
        throw std::runtime_error(a.compare_logits + " holds " + std::to_string(bytes) + " bytes, this run has " +
                                 std::to_string(all_logits.size() * 4) + " (same --tokens/--segment/--seed?)");
      }
      std::vector<float> base(all_logits.size());
      f.seekg(0);
      f.read(reinterpret_cast<char*>(base.data()), static_cast<std::streamsize>(bytes));
      const size_t V = logits.size(), nseg = all_logits.size() / V;
      double kl_max = 0, kl_sum = 0, diff_max = 0;
      size_t top1_same = 0;
      for (size_t sgi = 0; sgi < nseg; ++sgi) {
        const float* p = base.data() + sgi * V;
        const float* q = all_logits.data() + sgi * V;
        double mp = -1e30, mq = -1e30;
        for (size_t v = 0; v < V; ++v) { mp = std::max<double>(mp, p[v]); mq = std::max<double>(mq, q[v]); }
        double zp = 0, zq = 0;
        for (size_t v = 0; v < V; ++v) { zp += std::exp(p[v] - mp); zq += std::exp(q[v] - mq); }
        const double lzp = std::log(zp) + mp, lzq = std::log(zq) + mq;
        double kl = 0;
        for (size_t v = 0; v < V; ++v) {
          const double lp = p[v] - lzp, lq = q[v] - lzq;
          kl += std::exp(lp) * (lp - lq);
          diff_max = std::max(diff_max, std::fabs(static_cast<double>(p[v]) - q[v]));
        }
        kl_max = std::max(kl_max, kl);
        kl_sum += kl;
        if (std::max_element(p, p + V) - p == std::max_element(q, q + V) - q) ++top1_same;
      }
      std::printf("[bench] vs %s: %zu segments, KL mean %.3e max %.3e, top-1 same %zu/%zu, max |dlogit| %.4f\n",
                  a.compare_logits.c_str(), nseg, kl_sum / nseg, kl_max, top1_same, nseg, diff_max);
    }

    double decode_s = 0;
    int64_t decode_generated = 0;
    int64_t mtp_rounds = 0;
    if (a.decode > 0) {
      int32_t tok = first;
      std::string toks;
      const auto td = Clock::now();
      if (a.mtp > 0) {
        r4dx::model::MtpAdaptiveController adaptive(a.mtp);
        int64_t drafted_sum = 0;
        while (decode_generated < a.decode) {
          const int64_t k_step = adaptive.NextK();
          const std::vector<int32_t> round = m->DecodeStepMtpGreedy(tok, k_step);
          adaptive.RecordRound(k_step, static_cast<int64_t>(round.size()) - 1);
          drafted_sum += k_step;
          ++mtp_rounds;
          for (const int32_t t : round) {
            toks += " " + std::to_string(t);
            ++decode_generated;
          }
          tok = round.back();
        }
        decode_s = Sec(td);
        std::printf("[bench] decode (mtp=%lld, adaptive=%s, mean_k=%.2f) at ctx %lld: %lld tok in %lld rounds (%.2f tok/round), %.2f s = %.2f tok/s\n",
                    static_cast<long long>(a.mtp), adaptive.Enabled() ? "on" : "off",
                    mtp_rounds > 0 ? static_cast<double>(drafted_sum) / static_cast<double>(mtp_rounds) : 0.0,
                    static_cast<long long>(a.tokens),
                    static_cast<long long>(decode_generated), static_cast<long long>(mtp_rounds),
                    static_cast<double>(decode_generated) / static_cast<double>(mtp_rounds), decode_s,
                    static_cast<double>(decode_generated) / decode_s);
      } else {
        for (int64_t i = 0; i < a.decode; ++i) {
          tok = m->DecodeStepGreedy(tok);
          toks += " " + std::to_string(tok);
        }
        decode_generated = a.decode;
        decode_s = Sec(td);
        std::printf("[bench] decode at ctx %lld: %lld tok in %.2f s = %.2f tok/s\n", static_cast<long long>(a.tokens),
                    static_cast<long long>(a.decode), decode_s, static_cast<double>(a.decode) / decode_s);
      }
      std::printf("[bench] greedy tokens:%s\n", toks.c_str());
    }
    PrintVram(*m);
    for (int64_t rep = 0; rep < a.repeat; ++rep) {
      m->Reset();
      double rep_s = 0;
      std::vector<float> rl;
      for (int64_t p0 = 0; p0 < a.tokens; p0 += a.segment) {
        const std::vector<int32_t> seg(prompt.begin() + p0, prompt.begin() + std::min(a.tokens, p0 + a.segment));
        const auto t0 = Clock::now();
        rl = m->Prefill(seg);
        rep_s += Sec(t0);
      }
      uint64_t rh = 1469598103934665603ull;
      for (const float v : rl) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        for (int i = 0; i < 4; ++i) rh = (rh ^ ((u >> (8 * i)) & 0xFF)) * 1099511628211ull;
      }
      std::printf("[bench] repeat %lld TTFT (same prompt after Reset): %.2f s = %.1f tok/s, logits fnv1a %016llx\n",
                  static_cast<long long>(rep + 1), rep_s, static_cast<double>(a.tokens) / rep_s, static_cast<unsigned long long>(rh));
    }

    if (!a.json_out.empty()) {
      const char* host_moe = std::getenv("R4DX_Q4_PREFILL_HOST_MOE");
      nlohmann::json j = {{"container", a.container},
                          {"tp", a.tp},
                          {"tokens", a.tokens},
                          {"segment", a.segment},
                          {"tp_ar_nb_large", tp.ar_nb_large},
                          {"tp_submit_layers", tp.submit_layers},
                          {"tp_max_inflight", tp.max_inflight_units},
                          {"max_ctx", a.max_ctx},
                          {"prompt", a.tokens_json.empty() ? "random" : a.tokens_json},
                          {"prefill_host_moe", host_moe != nullptr ? host_moe : ""},
                          {"load_s", load_s},
                          {"ttft_s", total_s},
                          {"prefill_tok_s", static_cast<double>(a.tokens) / total_s},
                          {"first_token", first},
                          {"mtp", a.mtp},
                          {"mtp_rounds", mtp_rounds},
                          {"mtp_tok_per_round", mtp_rounds > 0 ? static_cast<double>(decode_generated) / mtp_rounds : 0.0},
                          {"decode_tokens", decode_generated},
                          {"decode_tok_s", decode_generated > 0 ? static_cast<double>(decode_generated) / decode_s : 0.0},
                          {"segments", segs}};
      std::ofstream(a.json_out) << j.dump(2) << "\n";
      std::printf("[bench] wrote %s\n", a.json_out.c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
