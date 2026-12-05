// DFlash2 on the real Qwen4-35B-A3B container (docs/qwen4moe-dflash.md), in ONE process (the model loads once): for every prompt, a plain
// greedy run, then DFlash2 greedy runs over a sweep of draft length k and p_min, timed the same way, with the lossless check against the
// plain stream and the acceptance statistics.
//
//   tool_q4moe_dflash --model <qwen4 container.r4dx> --dflash <drafter.r4dx> [--tp 1|2]
//                     (--set <tokens.json>[:<prompt_len>] | --text "<prompt>" --tokenizer <dir>) ...
//                     [--gen N] [--k 3,5,7] [--pmin 0,0.3] [--reps 2] [--max-ctx 4096] [--name a,b,c]
//
// <tokens.json> is r4dx-cli's --dump-token-ids file ({"segments":[{"token_ids":[...]}]}); without :<prompt_len> every id is the prompt.
// --text tokenizes the string as plain text (no chat template, no special tokens).
//
// The hyper-connection tap the drafter reads is chosen by the environment variable R4DX_Q4_DFLASH_TAP = attn (default) | mix | mean | sum | s0
// (docs/qwen4moe-dflash.md); it is read by the model at load, so run the tool once per mode and compare the acceptance column.
//
// THE LOSSLESS CHECK. The plain run is the reference stream S. A DFlash2 verify window runs batched GEMMs (M = k + 1 rows) where plain
// decode runs M = 1 kernels, so the two can round differently and a token whose top two logits are within that noise may come out the
// other way. The tool therefore reports, per run, "identical: yes/no" and the FIRST divergence; at a divergence the plain decode logits
// of that position are replayed (plain DecodeStep) and the gap between S's token and DFlash2's is printed, so a near tie (a gap of a
// few hundredths) can be told from a real bug (a large gap, or a divergence at token 1-2). Exit code 1 if any run diverges by more than
// --tie-gap (default 0.5 logits).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "nlohmann/json.hpp"
#include "text_model.h"
#include "tokenizer.h"

using namespace r4dx::model;
using Clock = std::chrono::steady_clock;

namespace {

double MsSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct PromptSet {
  std::string name;
  std::vector<int32_t> prompt;
};

std::vector<std::string> Split(const std::string& s, char c) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, c)) {
    if (!tok.empty()) out.push_back(tok);
  }
  return out;
}

PromptSet LoadSet(const std::string& spec, const std::string& name) {
  std::string path = spec;
  size_t plen = 0;
  const size_t colon = spec.rfind(':');
  // "C:\x.json" has a colon at index 1: only a colon followed by digits only is a prompt length
  if (colon != std::string::npos && colon + 1 < spec.size() &&
      spec.find_first_not_of("0123456789", colon + 1) == std::string::npos) {
    path = spec.substr(0, colon);
    plen = static_cast<size_t>(std::stoll(spec.substr(colon + 1)));
  }
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  const nlohmann::json j = nlohmann::json::parse(f);
  const std::vector<int32_t> ids = j.at("segments").at(0).at("token_ids").get<std::vector<int32_t>>();
  if (plen == 0) plen = ids.size();
  if (plen == 0 || plen > ids.size()) throw std::runtime_error("prompt_len out of range for " + path);
  PromptSet p;
  p.name = name;
  p.prompt.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(plen));
  return p;
}

struct Run {
  std::vector<int32_t> tokens;  // gen tokens (the first is the prefill's)
  double prefill_ms = 0, decode_ms = 0;
  int64_t rounds = 0, drafted = 0, accepted = 0;
};

int32_t ArgMax(const std::vector<float>& v) { return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin()); }

Run PlainRun(TextModel& m, const PromptSet& p, int gen) {
  m.Reset();
  Run r;
  const auto t0 = Clock::now();
  const std::vector<float> lg = m.Prefill(p.prompt);
  r.prefill_ms = MsSince(t0);
  r.tokens.push_back(ArgMax(lg));
  const auto t1 = Clock::now();
  while (static_cast<int>(r.tokens.size()) < gen) r.tokens.push_back(m.DecodeStepGreedy(r.tokens.back()));
  r.decode_ms = MsSince(t1);
  return r;
}

Run DflashRun(TextModel& m, const PromptSet& p, int gen, int k, float p_min) {
  m.Reset();
  Run r;
  const auto t0 = Clock::now();
  const std::vector<float> lg = m.Prefill(p.prompt);
  r.prefill_ms = MsSince(t0);
  r.tokens.push_back(ArgMax(lg));
  const auto t1 = Clock::now();
  while (static_cast<int>(r.tokens.size()) < gen) {
    int64_t walk = 0;
    const std::vector<int32_t> round = m.DecodeStepDflashGreedy(r.tokens.back(), k, p_min, 0, &walk);
    ++r.rounds;
    r.drafted += walk;
    r.accepted += static_cast<int64_t>(round.size()) - 1;
    for (int32_t t : round) r.tokens.push_back(t);
  }
  r.decode_ms = MsSince(t1);
  r.tokens.resize(static_cast<size_t>(gen));
  return r;
}

}  // namespace

int main(int argc, char** argv) try {
  std::string model, dflash, names, tokenizer_dir;
  std::vector<std::string> sets, texts;
  int gen = 256, reps = 2, tp_world = 1;
  int64_t max_ctx = 4096;
  double tie_gap = 0.5;
  std::vector<int> ks = {3, 5, 7};
  std::vector<float> pmins = {0.0f};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--model") model = next();
    else if (a == "--dflash") dflash = next();
    else if (a == "--tp") tp_world = std::stoi(next());
    else if (a == "--set") sets.push_back(next());
    else if (a == "--text") texts.push_back(next());
    else if (a == "--tokenizer") tokenizer_dir = next();
    else if (a == "--name") names = next();
    else if (a == "--gen") gen = std::stoi(next());
    else if (a == "--reps") reps = std::stoi(next());
    else if (a == "--max-ctx") max_ctx = std::stoll(next());
    else if (a == "--tie-gap") tie_gap = std::stod(next());
    else if (a == "--k") {
      ks.clear();
      for (const std::string& s : Split(next(), ',')) ks.push_back(std::stoi(s));
    } else if (a == "--pmin" || a == "--dflash-p-min") {
      pmins.clear();
      for (const std::string& s : Split(next(), ',')) pmins.push_back(std::stof(s));
    } else {
      throw std::runtime_error("unknown argument " + a);
    }
  }
  if (model.empty() || dflash.empty() || (sets.empty() && texts.empty()) || ks.empty() || pmins.empty() ||
      (tp_world != 1 && tp_world != 2) || (!texts.empty() && tokenizer_dir.empty())) {
    std::fprintf(stderr,
                 "usage: tool_q4moe_dflash --model <c.r4dx> --dflash <d.r4dx> [--tp 1|2] (--set <tokens.json>[:<len>] ... | --text <s> ... --tokenizer <dir>)\n"
                 "       [--gen N] [--k 3,5,7] [--pmin 0,0.3] [--reps 2] [--max-ctx 4096] [--name a,b] [--tie-gap 0.5]\n"
                 "       env R4DX_Q4_DFLASH_TAP = mix|mean|sum|s0|attn\n");
    return 2;
  }
  const std::vector<std::string> nm = Split(names, ',');
  std::vector<PromptSet> prompts;
  for (const std::string& s : sets) prompts.push_back(LoadSet(s, prompts.size() < nm.size() ? nm[prompts.size()] : "p" + std::to_string(prompts.size())));
  if (!texts.empty()) {
    const r4dx::Tokenizer tok = r4dx::Tokenizer::from_directory(tokenizer_dir);
    for (const std::string& t : texts) {
      PromptSet p;
      p.name = prompts.size() < nm.size() ? nm[prompts.size()] : "t" + std::to_string(prompts.size());
      for (auto id : tok.encode(t)) p.prompt.push_back(static_cast<int32_t>(id));
      if (p.prompt.empty()) throw std::runtime_error("--text tokenized to nothing");
      prompts.push_back(std::move(p));
    }
  }

  ModelOptions o;
  o.container_path = model;
  const auto detected = DetectDefaultLayout(model);
  o.layout = detected ? LayoutFromName(*detected) : Layout::kBf16;
  o.max_ctx = max_ctx;
  o.dflash_container = dflash;
  o.dflash_draft_k = *std::max_element(ks.begin(), ks.end());
  TpOptions tp;
  tp.world = tp_world;
  const char* tap = std::getenv("R4DX_Q4_DFLASH_TAP");
  std::printf("[tool] --tp %d, k sweep max %lld, tap mode %s\n", tp_world, static_cast<long long>(o.dflash_draft_k), tap && *tap ? tap : "attn (default)");
  std::fflush(stdout);
  std::unique_ptr<TextModel> m = LoadTextModel(o, tp);
  if (!m->DflashEnabled()) throw std::runtime_error("the model loaded without a drafter");

  std::vector<std::string> rows;
  char buf[768];
  int fails = 0;
  for (const PromptSet& p : prompts) {
    std::printf("\n== %s: %zu prompt tokens, %d generated\n", p.name.c_str(), p.prompt.size(), gen);
    m->SetDflashInjectionEnabled(false);  // the plain run measures the model alone
    (void)PlainRun(*m, p, gen);           // warm-up
    Run ref;
    double plain_ms = 1e30;
    for (int r = 0; r < reps; ++r) {
      Run run = PlainRun(*m, p, gen);
      if (run.decode_ms < plain_ms) {
        plain_ms = run.decode_ms;
        ref = std::move(run);
      }
    }
    m->SetDflashInjectionEnabled(true);
    const double plain_tps = (gen - 1) * 1000.0 / plain_ms;
    std::printf("   plain: %.1f tok/s (%.2f ms/token), prefill %.0f ms\n", plain_tps, plain_ms / (gen - 1), ref.prefill_ms);
    std::snprintf(buf, sizeof(buf), "%s\tplain\t-\t%.1f\t1.00x\t1.00\t-\t-", p.name.c_str(), plain_tps);
    rows.push_back(buf);

    for (int k : ks) {
      for (float pm : pmins) {
        Run best;
        double best_ms = 1e30;
        for (int r = 0; r < reps; ++r) {
          Run run = DflashRun(*m, p, gen, k, pm);
          if (run.decode_ms < best_ms) {
            best_ms = run.decode_ms;
            best = std::move(run);
          }
        }
        size_t agree = 0;
        while (agree < best.tokens.size() && best.tokens[agree] == ref.tokens[agree]) ++agree;
        const bool identical = agree == best.tokens.size();
        std::string note = "identical: yes";
        if (!identical) {
          // replay plain decode up to the divergence and read the logits there
          m->SetDflashInjectionEnabled(false);
          m->Reset();
          std::vector<float> lg = m->Prefill(p.prompt);
          for (size_t i = 0; i < agree; ++i) lg = m->DecodeStep(ref.tokens[i]);
          m->SetDflashInjectionEnabled(true);
          const double want = lg[static_cast<size_t>(ref.tokens[agree])], got = lg[static_cast<size_t>(best.tokens[agree])];
          const double gap = want - got;
          const bool tie = gap <= tie_gap;
          std::snprintf(buf, sizeof(buf), "identical: NO, first divergence at generated token %zu: plain %d (logit %.3f) vs dflash %d (logit %.3f), gap %.3f -> %s",
                        agree, ref.tokens[agree], want, best.tokens[agree], got, gap, tie ? "near tie (verify-vs-decode rounding)" : "NOT EXPLAINED BY ROUNDING");
          note = buf;
          if (!tie) ++fails;
        }
        const double tps = (gen - 1) * 1000.0 / best_ms;
        const double per_round = static_cast<double>(best.tokens.size() - 1) / static_cast<double>(std::max<int64_t>(1, best.rounds));
        const double acc = best.drafted > 0 ? 100.0 * static_cast<double>(best.accepted) / static_cast<double>(best.drafted) : 0.0;
        std::printf("   k=%-2d p_min=%.2f: %.1f tok/s (%.2fx), %.2f tokens/round over %lld rounds (%.2f drafted/round), %.1f%% of drafts accepted; %s\n", k,
                    pm, tps, tps / plain_tps, per_round, static_cast<long long>(best.rounds),
                    static_cast<double>(best.drafted) / static_cast<double>(std::max<int64_t>(1, best.rounds)), acc, note.c_str());
        std::snprintf(buf, sizeof(buf), "%s\tdflash\t%d/%.2f\t%.1f\t%.2fx\t%.2f\t%.1f%%\t%s", p.name.c_str(), k, pm, tps, tps / plain_tps, per_round, acc,
                      identical ? "identical" : ("diverges@" + std::to_string(agree)).c_str());
        rows.push_back(buf);
      }
    }
  }
  std::printf("\nprompt\tmode\tk/p_min\ttok/s\tspeedup\ttok/round\taccepted\tstream vs plain\n");
  for (const std::string& r : rows) std::printf("%s\n", r.c_str());
  std::printf("\ntap mode %s; %d run(s) diverged by more than --tie-gap %.2f\n", tap && *tap ? tap : "mix", fails, tie_gap);
  return fails == 0 ? 0 : 1;
} catch (const std::exception& e) {
  std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
  return 2;
}
