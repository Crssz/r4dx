// Qwen4MoeLocalTextModel / Qwen4MoeTpModel batched decode (docs/qwen4moe-batch.md): TextModel::BatchImport / DecodeBatch against the same
// model decoding each sequence alone. Real Qwen4-35B-A3B container (any layout the loader detects), 3 batch slots.
//
//   test_q4moe_batch_decode [--tp 1|2]       (default 1; --tp 2 = Qwen4MoeTpModel, --tp-mode real, both cards visible)
//   R4DX_Q4MOE_BATCH_CONTAINER               the container (default <models root>/r4dx/qwen4-35b-a3b-abliterated-w4a16.r4dx)
//
// Checked: (1) lockstep: three prompts (40 / 70 / 130 tokens) imported into slots 0..2 and decoded together == each decoded alone;
// (2) an irregular schedule over subsets / orders of the slots; (3) a greedy row batched with two sampled ones == DecodeStepSampled alone
// with the same seeds, one draw per sampled token; (4) the single-sequence state is untouched by an import and by batch steps;
// (5) slot reuse; (6) refusals (inactive / repeated / out-of-range slot, no rows, a sampled row without its rng, a prompt that fills the
// slot, a full slot).
//
// Chains are compared EXACTLY. The one thing that can legitimately differ is a GEMM tuning table picking another kernel for M = 3 than
// for M = 1 (docs/qwen4moe-batch.md); a mismatch prints the first diverging step and the alone run's top-2 logit gap there, so a near tie
// can be told from a real bug. Written, NOT run by its author: it has never met a GPU. Exit 0 pass, 1 fail, 77 skip (container / device).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "model.h"
#include "r4dx/kernels/sampler.hpp"
#include "r4dx/models_root.h"
#include "text_model.h"

using r4dx::model::BatchDecodeRow;
using r4dx::model::ModelOptions;
using r4dx::model::TextModel;
using r4dx::model::TpOptions;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                                 \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                                                 \
      std::fprintf(stderr, "\n");                                                        \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

std::vector<int32_t> MakePrompt(int n, int salt) {
  std::vector<int32_t> ids(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = 100 + (i * 37 + salt * 211 + (i / 5) * 13) % 5000;
  return ids;
}

int32_t Argmax(const std::vector<float>& v) { return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin()); }

double Top2Gap(const std::vector<float>& v) {
  float a = -1e30f, b = -1e30f;
  for (float x : v) {
    if (x > a) {
      b = a;
      a = x;
    } else if (x > b) {
      b = x;
    }
  }
  return static_cast<double>(a) - static_cast<double>(b);
}

struct SeqSpec {
  std::vector<int32_t> prompt;
  r4dx::kernels::SampleParams params;  // temperature <= 0: greedy
  uint64_t seed = 0;
};

bool Greedy(const SeqSpec& s) { return !(s.params.temperature > 0.0f); }

// The chain n tokens long a sequence gives decoded ALONE on the single-sequence state. gap_out: the top-2 logit gap before each token
// (greedy only; a step costs a full-logits DecodeStep then).
std::vector<int32_t> Alone(TextModel& m, const SeqSpec& s, int n, std::vector<double>* gap_out = nullptr) {
  m.Reset();
  const std::vector<float> logits = m.Prefill(s.prompt);
  std::mt19937_64 rng = r4dx::kernels::MakeRng(s.seed);
  int32_t tok = Greedy(s) ? Argmax(logits) : r4dx::kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()), s.params, rng);
  if (gap_out != nullptr) gap_out->push_back(Top2Gap(logits));
  std::vector<int32_t> out;
  for (int i = 0; i < n; ++i) {
    out.push_back(tok);
    if (i + 1 == n) break;
    if (Greedy(s) && gap_out != nullptr) {
      const std::vector<float> row = m.DecodeStep(tok);
      gap_out->push_back(Top2Gap(row));
      tok = Argmax(row);
    } else {
      tok = Greedy(s) ? m.DecodeStepGreedy(tok) : m.DecodeStepSampled(tok, s.params, rng);
    }
  }
  return out;
}

struct Live {
  int slot = 0;
  SeqSpec spec;
  std::mt19937_64 rng;
  std::vector<int32_t> chain;  // chain.back() is the next token to feed
};

Live Start(TextModel& m, int slot, const SeqSpec& spec) {
  Live l;
  l.slot = slot;
  l.spec = spec;
  l.rng = r4dx::kernels::MakeRng(spec.seed);
  m.Reset();
  const std::vector<float> logits = m.Prefill(spec.prompt);
  l.chain.push_back(Greedy(spec) ? Argmax(logits)
                                 : r4dx::kernels::Sample(logits.data(), static_cast<int64_t>(logits.size()), spec.params, l.rng));
  m.BatchImport(slot);
  return l;
}

void Step(TextModel& m, std::vector<Live>& all, const std::vector<int>& which) {
  std::vector<BatchDecodeRow> rows;
  for (int i : which) {
    Live& l = all[static_cast<size_t>(i)];
    BatchDecodeRow r;
    r.slot = l.slot;
    r.token = l.chain.back();
    r.params = l.spec.params;
    r.rng = Greedy(l.spec) ? nullptr : &l.rng;
    rows.push_back(r);
  }
  const std::vector<int32_t> next = m.DecodeBatch(rows);
  CHECK(next.size() == rows.size(), "DecodeBatch returned %zu tokens for %zu rows", next.size(), rows.size());
  for (size_t k = 0; k < which.size() && k < next.size(); ++k) all[static_cast<size_t>(which[k])].chain.push_back(next[k]);
}

void CompareChain(const char* tag, const char* what, int seq, const std::vector<int32_t>& got, const std::vector<int32_t>& want,
                  const std::vector<double>* gap = nullptr) {
  const size_t n = std::min(got.size(), want.size());
  for (size_t i = 0; i < n; ++i) {
    if (got[i] != want[i]) {
      std::fprintf(stderr, "[FAIL] %s %s: sequence %d diverges at token %zu (batched %d, alone %d)", tag, what, seq, i, got[i], want[i]);
      if (gap != nullptr && i > 0 && i - 1 < gap->size()) std::fprintf(stderr, "; alone run's top-2 logit gap there: %.4g", (*gap)[i - 1]);
      std::fprintf(stderr, "\n");
      ++g_failures;
      return;
    }
  }
  CHECK(got.size() == want.size(), "%s %s: sequence %d has %zu tokens, want %zu", tag, what, seq, got.size(), want.size());
}

void Run(TextModel& m, const char* tag) {
  constexpr int kSteps = 24;
  CHECK(m.BatchSlots() == 3 && m.BatchSlotCtx() == 512, "[%s] batch geometry %d x %lld", tag, m.BatchSlots(),
        static_cast<long long>(m.BatchSlotCtx()));
  const int lens[3] = {40, 70, 130};
  std::vector<SeqSpec> specs(3);
  for (int i = 0; i < 3; ++i) {
    specs[static_cast<size_t>(i)].prompt = MakePrompt(lens[i], i + 1);
    specs[static_cast<size_t>(i)].params.temperature = 0.0f;
  }
  std::vector<std::vector<int32_t>> want(3);
  std::vector<std::vector<double>> gaps(3);
  for (int i = 0; i < 3; ++i) want[static_cast<size_t>(i)] = Alone(m, specs[static_cast<size_t>(i)], kSteps, &gaps[static_cast<size_t>(i)]);

  // 1. lockstep
  {
    std::vector<Live> live;
    for (int i = 0; i < 3; ++i) live.push_back(Start(m, i, specs[static_cast<size_t>(i)]));
    for (int s = 0; s + 1 < kSteps; ++s) Step(m, live, {0, 1, 2});
    for (int i = 0; i < 3; ++i) CompareChain(tag, "lockstep", i, live[static_cast<size_t>(i)].chain, want[static_cast<size_t>(i)], &gaps[static_cast<size_t>(i)]);
    for (int i = 0; i < 3; ++i) m.BatchRelease(i);
  }

  // 2. irregular schedule
  {
    std::vector<Live> live;
    for (int i = 0; i < 3; ++i) live.push_back(Start(m, i, specs[static_cast<size_t>(i)]));
    const std::vector<std::vector<int>> schedule = {{2, 0}, {1}, {0, 1, 2}, {2}, {1, 0}, {0}, {2, 1, 0}, {1, 2}};
    for (int round = 0; round < 60; ++round) {
      std::vector<int> which;
      for (int i : schedule[static_cast<size_t>(round) % schedule.size()]) {
        if (static_cast<int>(live[static_cast<size_t>(i)].chain.size()) < kSteps) which.push_back(i);
      }
      if (!which.empty()) Step(m, live, which);
    }
    for (int i = 0; i < 3; ++i) {
      CompareChain(tag, "irregular", i, live[static_cast<size_t>(i)].chain, want[static_cast<size_t>(i)], &gaps[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < 3; ++i) m.BatchRelease(i);
  }

  // 3. a greedy row with two sampled ones
  {
    std::vector<SeqSpec> mix = specs;
    mix[1].params.temperature = 0.8f;
    mix[1].params.top_k = 40;
    mix[1].seed = 11;
    mix[2].params.temperature = 1.0f;
    mix[2].params.top_p = 0.9f;
    mix[2].seed = 12;
    std::vector<std::vector<int32_t>> mwant(3);
    for (int i = 0; i < 3; ++i) mwant[static_cast<size_t>(i)] = Alone(m, mix[static_cast<size_t>(i)], kSteps);
    std::vector<Live> live;
    for (int i = 0; i < 3; ++i) live.push_back(Start(m, i, mix[static_cast<size_t>(i)]));
    for (int s = 0; s + 1 < kSteps; ++s) Step(m, live, {0, 1, 2});
    for (int i = 0; i < 3; ++i) CompareChain(tag, "sampled mix", i, live[static_cast<size_t>(i)].chain, mwant[static_cast<size_t>(i)]);
    std::mt19937_64 solo1 = r4dx::kernels::MakeRng(11), solo2 = r4dx::kernels::MakeRng(12);
    for (int d = 0; d < kSteps; ++d) {
      (void)r4dx::kernels::DrawUniform01(solo1);
      (void)r4dx::kernels::DrawUniform01(solo2);
    }
    CHECK(live[1].rng == solo1 && live[2].rng == solo2, "[%s] a sampled row consumed a different number of draws than one per token", tag);
    for (int i = 0; i < 3; ++i) m.BatchRelease(i);
  }

  // 4. the single-sequence state is untouched by an import and by batch steps
  {
    std::vector<Live> v;
    v.push_back(Start(m, 1, specs[0]));
    CHECK(m.PositionCount() == lens[0], "[%s] an import moved the single-sequence state to %lld", tag, static_cast<long long>(m.PositionCount()));
    for (int s = 0; s < 5; ++s) Step(m, v, {0});
    CHECK(m.PositionCount() == lens[0], "[%s] batch steps moved the single-sequence state to %lld", tag, static_cast<long long>(m.PositionCount()));
    const int32_t next = m.DecodeStepGreedy(want[0][0]);
    CHECK(next == want[0][1], "[%s] the single-sequence state decoded %d after an import + batch steps, want %d", tag, next, want[0][1]);
    m.BatchRelease(1);
  }

  // 5. slot reuse
  {
    std::vector<Live> live;
    live.push_back(Start(m, 2, specs[2]));
    for (int s = 0; s < 6; ++s) Step(m, live, {0});
    m.BatchRelease(2);
    std::vector<Live> again;
    again.push_back(Start(m, 2, specs[0]));
    for (int s = 0; s + 1 < kSteps; ++s) Step(m, again, {0});
    CompareChain(tag, "slot reuse", 0, again[0].chain, want[0], &gaps[0]);
    m.BatchRelease(2);
  }

  // 6. refusals
  {
    // Under TP a refused step leaves the group kNeedsRecovery (docs/batch-decode.md 7.4): Reset() recovers it. Reset touches only the
    // single-sequence state, so live slots survive.
    const auto throws = [&](const std::vector<BatchDecodeRow>& rows) {
      try {
        (void)m.DecodeBatch(rows);
      } catch (const std::exception&) {
        m.Reset();
        return true;
      }
      return false;
    };
    BatchDecodeRow r;
    r.slot = 0;
    r.token = 5;
    r.params.temperature = 0.0f;
    CHECK(throws({r}), "[%s] a step on an inactive slot was accepted", tag);
    CHECK(throws({}), "[%s] a step with no rows was accepted", tag);
    std::vector<Live> live;
    live.push_back(Start(m, 0, specs[0]));
    CHECK(throws({r, r}), "[%s] a step naming one slot twice was accepted", tag);
    BatchDecodeRow bad = r;
    bad.slot = 3;
    CHECK(throws({bad}), "[%s] a step on a slot beyond the last was accepted", tag);
    BatchDecodeRow s = r;
    s.params.temperature = 0.7f;
    bool no_rng = false;
    try {
      (void)m.DecodeBatch({s});
    } catch (const std::invalid_argument&) {
      no_rng = true;
    } catch (const std::exception&) {
      no_rng = true;  // under TP the facade may wrap it
    }
    if (no_rng) m.Reset();
    CHECK(no_rng, "[%s] a sampled row without its rng was accepted", tag);
    m.BatchRelease(0);

    m.Reset();
    (void)m.Prefill(MakePrompt(512, 4));
    bool too_long = false;
    try {
      m.BatchImport(0);
    } catch (const std::exception&) {
      too_long = true;
      m.Reset();
    }
    CHECK(too_long, "[%s] a prompt that fills the whole slot was imported", tag);
    SeqSpec near_full;
    near_full.prompt = MakePrompt(511, 5);
    near_full.params.temperature = 0.0f;
    std::vector<Live> nf;
    nf.push_back(Start(m, 0, near_full));
    Step(m, nf, {0});  // position 511 -> 512: the slot is full
    BatchDecodeRow f;
    f.slot = 0;
    f.token = nf[0].chain.back();
    f.params.temperature = 0.0f;
    CHECK(throws({f}), "[%s] a step on a full slot was accepted", tag);
    m.BatchRelease(0);
  }

  if (g_failures == 0) std::fprintf(stderr, "[PASS] %s: batched chains == alone chains, state untouched, slot reuse, refusals\n", tag);
}

int RunTest(int argc, char** argv) {
  int tp_world = 1;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--tp") tp_world = std::atoi(argv[i + 1]);
  }
  if (tp_world != 1 && tp_world != 2) throw std::invalid_argument("--tp must be 1 or 2");
  const char* env = std::getenv("R4DX_Q4MOE_BATCH_CONTAINER");
  const std::string container =
      env != nullptr && env[0] != 0 ? env : r4dx::ModelsPath("r4dx/qwen4-35b-a3b-abliterated-w4a16.r4dx");
  if (!std::filesystem::exists(container)) {
    std::fprintf(stderr, "[SKIP] container %s not found\n", container.c_str());
    return 77;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < tp_world) {
    std::fprintf(stderr, "[SKIP] --tp %d needs %d visible device(s), found %d\n", tp_world, tp_world, devices);
    return 77;
  }
  ModelOptions o;
  o.container_path = container;
  const auto detected = r4dx::model::DetectDefaultLayout(container);
  o.layout = detected ? r4dx::model::LayoutFromName(*detected) : r4dx::model::Layout::kBf16;
  o.max_ctx = 4096;
  o.batch_slots = 3;
  o.batch_ctx = 512;
  TpOptions tp;
  if (tp_world == 2) {
    tp.world = 2;
    tp.mode = TpOptions::Mode::kReal;
  }
  std::unique_ptr<TextModel> m = r4dx::model::LoadTextModel(o, tp);
  Run(*m, tp_world == 2 ? "qwen4moe tp2" : "qwen4moe tp1");
  if (g_failures > 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return RunTest(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
    return 2;
  }
}
