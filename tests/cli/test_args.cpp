// tests/cli/test_args.cpp -- pure CPU unit test for r4dx::cli::ParseArgs (src/cli/cli_args.h).
// No HIP device needed (registered as a plain CTest COMMAND, not ENVIRONMENT-gated to a device).
#include <cstdio>
#include <cstring>
#include <vector>

#include "cli_args.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,    \
                   #cond);                                                       \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

std::vector<char*> ToArgv(std::vector<std::string>& storage) {
  std::vector<char*> argv;
  for (auto& s : storage) argv.push_back(s.data());
  return argv;
}

void TestMinimalPrompt() {
  std::vector<std::string> storage = {"r4dx-cli", "--model", "model.r4dx", "--layout", "w4a16",
                                       "--prompt", "hello"};
  auto argv = ToArgv(storage);
  const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  CHECK(a.model_path == "model.r4dx");
  CHECK(a.layout == "w4a16");
  CHECK(a.prompt == "hello");
  CHECK(!a.chat);
  CHECK(a.max_tokens == 128);
  CHECK(a.max_ctx == 262144);  // docs/r9700.md R13: raised from 131072, the model's real ceiling
  CHECK(!a.thinking);
}

void TestChatAndOptions() {
  std::vector<std::string> storage = {
      "r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--chat", "--system", "be terse",
      "--think", "on", "--max-tokens", "64", "--temperature", "0.7", "--top-k", "40", "--top-p",
      "0.9", "--min-p", "0.05", "--seed", "123", "--max-ctx", "4096", "--stats"};
  auto argv = ToArgv(storage);
  const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  CHECK(a.chat);
  CHECK(a.prompt.empty());
  CHECK(a.system_prompt == "be terse");
  CHECK(a.thinking == true);
  CHECK(a.max_tokens == 64);
  CHECK(a.temperature == 0.7f);
  CHECK(a.top_k == 40);
  CHECK(a.top_p == 0.9f);
  CHECK(a.min_p == 0.05f);
  CHECK(a.seed == 123u);
  CHECK(a.max_ctx == 4096);
  CHECK(a.stats);
}

void TestMissingModelThrows() {
  std::vector<std::string> storage = {"r4dx-cli", "--layout", "bf16", "--prompt", "hi"};
  auto argv = ToArgv(storage);
  bool threw = false;
  try {
    r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  } catch (const r4dx::cli::CliUsageError&) {
    threw = true;
  }
  CHECK(threw);
}

void TestPromptAndChatMutuallyExclusive() {
  std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                       "--prompt", "hi", "--chat"};
  auto argv = ToArgv(storage);
  bool threw = false;
  try {
    r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  } catch (const r4dx::cli::CliUsageError&) {
    threw = true;
  }
  CHECK(threw);
}

void TestNeitherPromptNorChatThrows() {
  std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16"};
  auto argv = ToArgv(storage);
  bool threw = false;
  try {
    r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  } catch (const r4dx::cli::CliUsageError&) {
    threw = true;
  }
  CHECK(threw);
}

void TestUnrecognizedFlagThrows() {
  std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                       "--prompt", "hi", "--bogus-flag"};
  auto argv = ToArgv(storage);
  bool threw = false;
  try {
    r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  } catch (const r4dx::cli::CliUsageError&) {
    threw = true;
  }
  CHECK(threw);
}

void TestMissingValueThrows() {
  std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                       "--prompt", "hi", "--max-tokens"};
  auto argv = ToArgv(storage);
  bool threw = false;
  try {
    r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  } catch (const r4dx::cli::CliUsageError&) {
    threw = true;
  }
  CHECK(threw);
}

// A value that fails to parse (std::stoll/stof/stoull throw std::invalid_argument/
// std::out_of_range, NOT CliUsageError) must still surface as CliUsageError -- ParseArgs's own
// doc comment promises this, and main() only catches CliUsageError (see cli_args.h's ParseNumber
// comment for the bug this guards against).
void TestUnparseableNumberThrowsCliUsageError() {
  const std::vector<std::vector<std::string>> cases = {
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--max-tokens",
       "abc"},
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--temperature",
       "hot"},
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--top-k", "many"},
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--max-tokens",
       "99999999999999999999"},  // out_of_range for int64_t
  };
  for (auto storage : cases) {
    auto argv = ToArgv(storage);
    bool threw_usage_error = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw_usage_error = true;
    } catch (...) {
      // Any other exception type (std::invalid_argument/std::out_of_range escaping uncaught) is
      // exactly the bug this test guards against -- leave threw_usage_error false so CHECK fails.
    }
    CHECK(threw_usage_error);
  }
}

void TestNonsensicalValuesThrow() {
  const std::vector<std::vector<std::string>> cases = {
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--max-tokens",
       "-1"},
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--top-p", "1.5"},
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--min-p", "-0.1"},
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--max-ctx", "0"},
      {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16", "--prompt", "hi", "--top-k", "-5"},
  };
  for (auto storage : cases) {
    auto argv = ToArgv(storage);
    bool threw = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw = true;
    }
    CHECK(threw);
  }
}

// --embed-device-resident (review finding, 2026-09-20): ModelOptions::embed_device_resident's own
// doc comment promised a CLI escape hatch ("set false to force host-only gather") that no flag
// actually implemented -- this checks the flag now exists, defaults to "on", and rejects anything
// other than "on"/"off".
void TestEmbedDeviceResidentFlag() {
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.embed_device_resident == "on");  // default
  }
  {
    std::vector<std::string> storage = {"r4dx-cli",  "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt",  "hi",      "--embed-device-resident", "off"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.embed_device_resident == "off");
  }
  {
    std::vector<std::string> storage = {"r4dx-cli",  "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt",  "hi",      "--embed-device-resident", "bogus"};
    auto argv = ToArgv(storage);
    bool threw = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw = true;
    }
    CHECK(threw);
  }
}

// --mtp-draft-head (docs/r9700.md R9, "reduced-vocab draft head"): defaults to "full" (flipped
// 2026-09-20, Milestone 5 B2 item 8; matched-K=3 real-hardware re-measurement, review fix pass:
// full 68.20/68.64 tok/s vs reduced 53.59/54.17 tok/s, byte-identical output, see
// src/cli/cli_args.h's own comment), accepts "reduced", rejects anything else -- mirrors
// TestMtpHeadLayoutFlag's shape for the sibling flag.
void TestMtpDraftHeadFlag() {
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.mtp_draft_head == "full");  // default
  }
  {
    std::vector<std::string> storage = {"r4dx-cli",  "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt",  "hi",      "--mtp", "3",
                                         "--mtp-draft-head", "reduced"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.mtp_draft_head == "reduced");
  }
  {
    std::vector<std::string> storage = {"r4dx-cli",  "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt",  "hi",      "--mtp-draft-head", "bogus"};
    auto argv = ToArgv(storage);
    bool threw = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw = true;
    }
    CHECK(threw);
  }
}

// --mtp upper bound (review finding, 2026-09-20): Model::VerifyWindow requires mtp+1 candidates
// to fit in a <=64-row chunk, so the real ceiling is 63 -- previously only `>= 0` was checked, so
// e.g. --mtp 64 was accepted by the parser and only failed much later, deep inside Model::Load,
// with an uninformative "bad allocation".
void TestMtpUpperBound() {
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi",      "--mtp", "63"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.mtp == 63);  // the ceiling itself must still be accepted
  }
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi",      "--mtp", "64"};
    auto argv = ToArgv(storage);
    bool threw = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw = true;
    }
    CHECK(threw);
  }
}

// --dflash/--dflash-k/--dflash-p-min/--dflash-n-min (docs/dflash2.md, stage S3 item 1): empty
// --dflash disables DFlash2 entirely (defaults untouched); --dflash with --mtp>0 is an error;
// --dflash-k is bounded to [1,7] (DFlash2's block is 8 wide: anchor + up to block_size-1 drafted).
void TestDflashFlags() {
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.dflash.empty());
    CHECK(a.dflash_k == 7);
    CHECK(a.dflash_p_min == 0.0f);
    CHECK(a.dflash_n_min == 0);
  }
  {
    std::vector<std::string> storage = {
        "r4dx-cli",     "--model",         "m.r4dx", "--layout", "w4a16",
        "--prompt",     "hi",              "--dflash", "draft.r4dx",
        "--dflash-k",   "5",               "--dflash-p-min", "0.3",
        "--dflash-n-min", "2"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.dflash == "draft.r4dx");
    CHECK(a.dflash_k == 5);
    CHECK(a.dflash_p_min > 0.29f && a.dflash_p_min < 0.31f);
    CHECK(a.dflash_n_min == 2);
  }
  {  // --dflash with --mtp > 0 is an error
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi",      "--dflash", "draft.r4dx",
                                         "--mtp",    "3"};
    auto argv = ToArgv(storage);
    bool threw = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw = true;
    }
    CHECK(threw);
  }
  {  // --dflash-k out of [1,15] is an error, but only when --dflash is actually given
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi",      "--dflash", "draft.r4dx",
                                         "--dflash-k", "16"};
    auto argv = ToArgv(storage);
    bool threw = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw = true;
    }
    CHECK(threw);
  }
  {  // --tp 2 --dflash-k: 7 is the ceiling (a TP verify window is at most 8 rows, N80); 8 is refused
    for (const char* k : {"7", "8"}) {
      std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                           "--prompt", "hi",      "--dflash", "draft.r4dx",
                                           "--dflash-k", k,       "--tp", "2"};
      auto argv = ToArgv(storage);
      bool threw = false;
      try {
        r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
      } catch (const r4dx::cli::CliUsageError&) {
        threw = true;
      }
      CHECK(threw == (std::string(k) == "8"));
    }
  }
  {  // --dflash-k 0 is also out of range with --dflash set
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi",      "--dflash", "draft.r4dx",
                                         "--dflash-k", "0"};
    auto argv = ToArgv(storage);
    bool threw = false;
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      threw = true;
    }
    CHECK(threw);
  }
}

// --vision / --image-max-pixels (docs/vision.md "Load policy" / "Large images").
void TestVisionFlags() {
  auto parse = [](std::vector<std::string> extra) {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi"};
    storage.insert(storage.end(), extra.begin(), extra.end());
    auto argv = ToArgv(storage);
    return r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  };
  auto rejects = [](std::vector<std::string> extra) {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "hi"};
    storage.insert(storage.end(), extra.begin(), extra.end());
    auto argv = ToArgv(storage);
    try {
      r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      return true;
    }
    return false;
  };

  {
    const auto a = parse({});
    CHECK(a.vision == "auto");                 // load iff the container has a tower
    CHECK(a.image_max_pixels == 1048576);      // 1024x1024, the measured default
  }
  CHECK(parse({"--vision", "on"}).vision == "on");
  CHECK(parse({"--vision", "off"}).vision == "off");
  CHECK(rejects({"--vision", "yes"}));
  CHECK(rejects({"--vision", ""}));

  // 0 means "the checkpoint's own ceiling", which is a legal, meaningful value -- not "unset".
  CHECK(parse({"--image-max-pixels", "0"}).image_max_pixels == 0);
  CHECK(parse({"--image-max-pixels", "4194304"}).image_max_pixels == 4194304);
  CHECK(rejects({"--image-max-pixels", "1023"}));  // below one merged token
  CHECK(rejects({"--image-max-pixels", "-1"}));
  CHECK(rejects({"--image-max-pixels", "lots"}));
}

// docs/vision.md stage 5 (user-facing wiring): --image is repeatable, unlike every other flag in
// this file, and attaches to whichever turn main.cpp's run_one_user_turn processes next -- see
// that file's own comment. Purely a parsing test (no container, no decode): main.cpp's own
// --image handling is exercised by tests/vision/tool_vision_chat and tools/server/smoke.ps1
// (server-side), since it needs a real vision-capable container.
void TestImageFlag() {
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt", "describe this"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.image_paths.empty());
  }
  {
    std::vector<std::string> storage = {"r4dx-cli",      "--model", "m.r4dx", "--layout", "bf16",
                                         "--prompt",      "describe these", "--image",
                                         "a.png",         "--image", "b.jpg"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.image_paths.size() == 2);
    CHECK(a.image_paths[0] == "a.png");
    CHECK(a.image_paths[1] == "b.jpg");
  }
}

// --tp and --tp-* (docs/tp.md 9.1): defaults are TP=1 and change nothing; every --tp-* flag needs
// --tp 2; the permanent rejection (--profile*) is a usage error, and the staged ones are gone (P4:
// real mode; P5: --mtp, --dflash, --vision on, --image).
bool TpThrows(std::vector<std::string> extra) {
  std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi"};
  storage.insert(storage.end(), extra.begin(), extra.end());
  auto argv = ToArgv(storage);
  try {
    r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  } catch (const r4dx::cli::CliUsageError&) {
    return true;
  }
  return false;
}

void TestTpFlags() {
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.tp == 1);
    CHECK(!a.tp_options_given);
    CHECK(a.tp_devices.empty());
  }
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model",   "m.r4dx", "--layout", "w4a16",
                                         "--prompt", "hi",        "--tp",   "2",        "--tp-mode",
                                         "emulate",  "--tp-devices", "0", "--tp-ar-timeout-ms", "700",
                                         "--tp-ar-nb", "8", "--tp-ar-nb-large", "16"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.tp == 2);
    CHECK(a.tp_mode == "emulate");
    CHECK(a.tp_devices.size() == 1 && a.tp_devices[0] == 0);
    CHECK(a.tp_ar_timeout_ms == 700);
    CHECK(a.tp_ar_nb == 8);
    CHECK(a.tp_ar_nb_large == 16);
  }
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout",  "w4a16", "--prompt",
                                         "hi",       "--tp",    "2",      "--tp-mode", "noop",  "--tp-rank",
                                         "1",        "--tp-devices", "1,0"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.tp_mode == "noop");
    CHECK(a.tp_rank == 1);
    CHECK(a.tp_devices.size() == 2 && a.tp_devices[0] == 1 && a.tp_devices[1] == 0);
  }
  CHECK(TpThrows({"--tp", "3"}));
  CHECK(TpThrows({"--tp-mode", "emulate"}));  // --tp-* without --tp 2
  CHECK(TpThrows({"--tp", "1", "--tp-ar-nb", "4"}));
  CHECK(!TpThrows({"--tp", "2"}));  // default --tp-mode real (docs/tp.md P4)
  CHECK(!TpThrows({"--tp", "2", "--tp-mode", "real", "--tp-devices", "1,0"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "bogus"}));
  {
    // Bounded submission (docs/tp.md Appendix B N57): -1 = not given (TpOptions' default).
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi", "--tp",
                                         "2"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.tp_mode == "real" && a.tp_submit_layers == -1 && a.tp_max_inflight == -1);
    std::vector<std::string> storage2 = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi",
                                          "--tp", "2", "--tp-submit-layers", "0", "--tp-max-inflight", "3"};
    auto argv2 = ToArgv(storage2);
    const auto b = r4dx::cli::ParseArgs(static_cast<int>(argv2.size()), argv2.data());
    CHECK(b.tp_submit_layers == 0 && b.tp_max_inflight == 3 && b.tp_options_given);
  }
  CHECK(TpThrows({"--tp", "1", "--tp-submit-layers", "4"}));
  CHECK(TpThrows({"--tp", "2", "--tp-submit-layers", "-1"}));
  CHECK(TpThrows({"--tp", "2", "--tp-submit-layers", "65"}));
  CHECK(TpThrows({"--tp", "2", "--tp-max-inflight", "-2"}));
  CHECK(TpThrows({"--tp", "2", "--tp-max-inflight", "65"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--tp-rank", "0"}));  // --tp-rank is noop-only
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "noop", "--tp-rank", "2"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--tp-ar-timeout-ms", "5"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--tp-ar-timeout-ms", "1501"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--tp-ar-nb", "0"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--tp-ar-nb-large", "65"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--tp-devices", "0,1,2"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--tp-devices", "x"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--profile"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--profile-prefill"}));
  // docs/tp.md P5 lifted the staged rejections: MTP, DFlash2 and vision run under --tp 2.
  CHECK(!TpThrows({"--tp", "2", "--mtp", "3"}));
  CHECK(!TpThrows({"--tp", "2", "--tp-mode", "emulate", "--mtp", "3"}));
  CHECK(!TpThrows({"--tp", "2", "--dflash", "d.r4dx", "--dflash-k", "7"}));
  CHECK(!TpThrows({"--tp", "2", "--tp-mode", "emulate", "--dflash", "d.r4dx"}));
  CHECK(!TpThrows({"--tp", "2", "--vision", "on"}));
  CHECK(!TpThrows({"--tp", "2", "--image", "a.png"}));
  CHECK(!TpThrows({"--tp", "2", "--tp-mode", "emulate", "--vision", "auto"}));
  // Gemma vision (+ DFlash) under TP: image rows are spliced on both ranks and injected into the drafter, no flag conflict.
  CHECK(!TpThrows({"--tp", "2", "--vision", "on", "--dflash", "d.r4dx", "--dflash-k", "7", "--image", "a.png"}));
  // ... while the rules that hold at --tp 1 still hold at --tp 2.
  CHECK(TpThrows({"--tp", "2", "--mtp", "3", "--dflash", "d.r4dx"}));
  CHECK(TpThrows({"--tp", "2", "--dflash", "d.r4dx", "--dflash-k", "8"}));
  // --mtp is capped at 7 under --tp 2 (verify windows stay <= 8 rows, docs/tp.md Appendix B N80);
  // --tp 1 keeps its 63.
  CHECK(!TpThrows({"--tp", "2", "--mtp", "7"}));
  CHECK(TpThrows({"--tp", "2", "--mtp", "8"}));
  CHECK(TpThrows({"--tp", "2", "--tp-mode", "emulate", "--mtp", "63"}));
  CHECK(!TpThrows({"--tp", "1", "--mtp", "63"}));
  CHECK(!TpThrows({"--tp", "1"}));
  // Pipeline-parallel prefill (docs/pp-prefill.md Phase 2): --pp 2 and its knobs; with --tp 2 it is the hybrid serving mode (below).
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.pp == -1 && a.pp_split == 0 && a.pp_min_rows == -1 && !a.pp_verify && a.pp_submit_layers == -1 &&
          a.pp_max_inflight == -1 && !a.pp_options_given);  // off / R4DX_PP unless asked for
    std::vector<std::string> storage2 = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi",
                                          "--pp", "2", "--pp-split", "35", "--pp-min-rows", "512", "--pp-verify",
                                          "--pp-submit-layers", "0", "--pp-max-inflight", "2"};
    auto argv2 = ToArgv(storage2);
    const auto b = r4dx::cli::ParseArgs(static_cast<int>(argv2.size()), argv2.data());
    CHECK(b.pp == 2 && b.pp_split == 35 && b.pp_min_rows == 512 && b.pp_verify && b.pp_submit_layers == 0 &&
          b.pp_max_inflight == 2 && b.pp_options_given);
    std::vector<std::string> storage3 = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi",
                                          "--pp", "2", "--pp-split", "auto"};
    auto argv3 = ToArgv(storage3);
    CHECK(r4dx::cli::ParseArgs(static_cast<int>(argv3.size()), argv3.data()).pp_split == 0);
    CHECK(a.pp_devices.empty() && b.pp_devices.empty());  // auto placement unless asked for
    // --pp-devices B,A (HIP ordinals: stage B = decode card, stage A).
    std::vector<std::string> storage4 = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi",
                                          "--pp", "2", "--pp-devices", "1,0"};
    auto argv4 = ToArgv(storage4);
    const auto c = r4dx::cli::ParseArgs(static_cast<int>(argv4.size()), argv4.data());
    CHECK(c.pp == 2 && c.pp_devices == std::vector<int>({1, 0}) && c.pp_options_given);
    std::vector<std::string> storage5 = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi",
                                          "--pp", "2", "--pp-devices", "auto"};
    auto argv5 = ToArgv(storage5);
    CHECK(r4dx::cli::ParseArgs(static_cast<int>(argv5.size()), argv5.data()).pp_devices.empty());
  }
  CHECK(TpThrows({"--pp-devices", "1,0"}));                          // needs --pp 2
  CHECK(TpThrows({"--pp", "2", "--pp-devices", "1"}));               // exactly two
  CHECK(TpThrows({"--pp", "2", "--pp-devices", "1,0,2"}));
  CHECK(TpThrows({"--pp", "2", "--pp-devices", "1,1"}));             // different cards
  CHECK(TpThrows({"--pp", "2", "--pp-devices", "1,x"}));
  CHECK(TpThrows({"--pp", "2", "--pp-devices", "-1,0"}));
  CHECK(!TpThrows({"--pp", "2", "--pp-devices", "0,1"}));
  CHECK(!TpThrows({"--pp", "2"}));
  CHECK(!TpThrows({"--pp", "1"}));
  CHECK(!TpThrows({"--pp", "2", "--dflash", "d.r4dx", "--dflash-k", "7", "--mtp", "0"}));
  CHECK(!TpThrows({"--pp", "2", "--vision", "on", "--image", "a.png"}));
  CHECK(TpThrows({"--pp", "3"}));
  CHECK(TpThrows({"--pp", "0"}));
  CHECK(TpThrows({"--pp-split", "33"}));                // knobs need --pp 2
  CHECK(TpThrows({"--pp", "1", "--pp-verify"}));
  // --tp 2 --pp 2 is the hybrid serving mode (docs/pp-tp2-hybrid.md): two real GPUs, the stages next to the ranks.
  CHECK(!TpThrows({"--pp", "2", "--tp", "2"}));
  CHECK(!TpThrows({"--pp", "2", "--tp", "2", "--pp-split", "30", "--pp-min-rows", "768", "--pp-devices", "1,0"}));
  CHECK(!TpThrows({"--pp", "2", "--tp", "2", "--hybrid", "off"}));
  CHECK(!TpThrows({"--pp", "2", "--tp", "2", "--hybrid", "on", "--hybrid-ctx", "65536", "--hybrid-reserve-gib", "2.5"}));
  CHECK(!TpThrows({"--pp", "2", "--tp", "2", "--hybrid-ctx", "auto"}));
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--tp-mode", "emulate"}));                    // the hybrid needs two real GPUs ...
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--tp-mode", "noop"}));
  CHECK(!TpThrows({"--pp", "2", "--tp", "2", "--tp-mode", "emulate", "--hybrid", "off"}));  // ... unless it is switched off
  // --pp-devices B,A must name the --tp-devices pair (rank 0 = the decode stage's card, rank 1 = the front stage's) or be refused
  CHECK(!TpThrows({"--pp", "2", "--tp", "2", "--tp-devices", "1,0", "--pp-devices", "1,0"}));
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--tp-devices", "1,0", "--pp-devices", "0,1"}));
  CHECK(!TpThrows({"--pp", "2", "--tp", "2", "--tp-devices", "1,0", "--pp-devices", "0,1", "--hybrid", "off"}));
  CHECK(TpThrows({"--hybrid", "off"}));                                                   // the hybrid flags need --tp 2 --pp 2
  CHECK(TpThrows({"--tp", "2", "--hybrid", "off"}));
  CHECK(TpThrows({"--pp", "2", "--hybrid", "off"}));
  CHECK(TpThrows({"--tp", "2", "--hybrid-ctx", "65536"}));
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--hybrid", "maybe"}));
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--hybrid-ctx", "0"}));
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--hybrid-ctx", "x"}));
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--hybrid-reserve-gib", "-1"}));
  CHECK(TpThrows({"--pp", "2", "--tp", "2", "--hybrid-reserve-gib", "99"}));
  {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi", "--pp", "2", "--tp", "2",
                                         "--hybrid", "off", "--hybrid-ctx", "65536", "--hybrid-reserve-gib", "2.5"};
    auto argv = ToArgv(storage);
    const auto a = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    CHECK(a.pp == 2 && a.tp == 2 && a.hybrid == 0 && a.hybrid_ctx == 65536 && a.hybrid_reserve_gib == 2.5 && a.hybrid_options_given);
    std::vector<std::string> storage2 = {"r4dx-cli", "--model", "m.r4dx", "--layout", "w4a16", "--prompt", "hi", "--pp", "2", "--tp", "2"};
    auto argv2 = ToArgv(storage2);
    const auto b = r4dx::cli::ParseArgs(static_cast<int>(argv2.size()), argv2.data());
    CHECK(b.hybrid == -1 && b.hybrid_ctx == 0 && b.hybrid_reserve_gib < 0 && !b.hybrid_options_given);  // R4DX_HYBRID / the built-ins unless asked for
  }
  CHECK(TpThrows({"--pp", "2", "--pp-split", "0"}));
  CHECK(TpThrows({"--pp", "2", "--pp-split", "x"}));
  CHECK(TpThrows({"--pp", "2", "--pp-min-rows", "0"}));
  CHECK(TpThrows({"--pp", "2", "--pp-submit-layers", "-1"}));
  CHECK(TpThrows({"--pp", "2", "--pp-submit-layers", "65"}));
  CHECK(TpThrows({"--pp", "2", "--pp-max-inflight", "65"}));
}

// --prompt-file (tools/prefill): loads the file verbatim into `prompt`; exclusive with --prompt and
// --chat; a missing or empty file is a usage error.
void TestPromptFile() {
  const std::string path = "test_args_prompt_file.tmp";
  const std::string body = "line one\nline two \xE0\xB8\x81\n";
  {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (f == nullptr) return;
    std::fwrite(body.data(), 1, body.size(), f);
    std::fclose(f);
  }
  auto parse = [](std::vector<std::string> extra, r4dx::cli::CliArgs* out) {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx"};
    storage.insert(storage.end(), extra.begin(), extra.end());
    auto argv = ToArgv(storage);
    try {
      *out = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      return false;
    }
    return true;
  };
  r4dx::cli::CliArgs a;
  CHECK(parse({"--prompt-file", path}, &a));
  CHECK(a.prompt == body);
  CHECK(!parse({"--prompt-file", path, "--prompt", "x"}, &a));
  CHECK(!parse({"--prompt-file", path, "--chat"}, &a));
  CHECK(!parse({"--prompt-file", "no_such_file_test_args.tmp"}, &a));
  std::remove(path.c_str());
}

void TestLayoutAutoAndNvfp4Flags() {
  auto parse = [](std::string layout) {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--layout", std::move(layout), "--prompt", "hi"};
    auto argv = ToArgv(storage);
    return r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
  };
  {
    const auto a = parse("auto");
    CHECK(a.layout == "auto" && a.layout_given);
  }
  {
    const auto a = parse("nvfp4");
    CHECK(a.layout == "nvfp4" && a.layout_given);
  }
  bool threw = false;
  try {
    (void)parse("bogus");
  } catch (const r4dx::cli::CliUsageError&) {
    threw = true;
  }
  CHECK(threw);
}

void TestAttnModeFlags() {
  auto parse = [](std::vector<std::string> extra, r4dx::cli::CliArgs* out) {
    std::vector<std::string> storage = {"r4dx-cli", "--model", "m.r4dx", "--prompt", "hi"};
    storage.insert(storage.end(), extra.begin(), extra.end());
    auto argv = ToArgv(storage);
    try {
      *out = r4dx::cli::ParseArgs(static_cast<int>(argv.size()), argv.data());
    } catch (const r4dx::cli::CliUsageError&) {
      return false;
    }
    return true;
  };
  r4dx::cli::CliArgs a;
  CHECK(parse({}, &a) && a.attn_fp8.empty() && a.attn_fused_combine.empty());
  for (const char* m : {"off", "prefill", "all"}) {
    CHECK(parse({"--attn-fp8", m, "--attn-fused-combine", m}, &a));
    CHECK(a.attn_fp8 == m && a.attn_fused_combine == m);
  }
  CHECK(!parse({"--attn-fp8", "invalid"}, &a));
  CHECK(!parse({"--attn-fused-combine", "on"}, &a));
  CHECK(!parse({"--attn-fp8"}, &a));
}

}  // namespace

int main() {
  TestPromptFile();
  TestLayoutAutoAndNvfp4Flags();
  TestMinimalPrompt();
  TestChatAndOptions();
  TestMissingModelThrows();
  TestPromptAndChatMutuallyExclusive();
  TestNeitherPromptNorChatThrows();
  TestUnrecognizedFlagThrows();
  TestMissingValueThrows();
  TestUnparseableNumberThrowsCliUsageError();
  TestNonsensicalValuesThrow();
  TestEmbedDeviceResidentFlag();
  TestMtpDraftHeadFlag();
  TestMtpUpperBound();
  TestDflashFlags();
  TestVisionFlags();
  TestImageFlag();
  TestTpFlags();
  TestAttnModeFlags();

  if (g_failures > 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::fprintf(stderr, "all cli arg-parsing checks passed\n");
  return 0;
}
