// tests/model/qwen4moe/test_q4moe_tp_shard.cpp -- CPU-only (ctest `test_q4moe_tp_shard`, HIP_VISIBLE_DEVICES=-1).
//
// The --tp 2 sharding contract of qwen4_moe (docs/qwen4moe-tp.md): Qwen4MoeConfig::Shard on the real Qwen4-35B-A3B
// config, tp::RuleFor's qwen4_moe table (the qwen3_5_moe one plus the replicated residual-stream tensors: hyper-
// connection mixers, PLE, the QSA indexer), and -- when a converted container exists -- that every tensor in it
// classifies and every rank's byte plan of a split w4a16 / bf16 tensor is legal, with the per-rank byte totals printed.
//
//   R4DX_Q4MOE_CONFIG     default E:\models\Qwen\Qwen4-35B-A3B\config.json (SKIP of the config part when absent)
//   R4DX_Q4MOE_CONTAINER  default <models root>\r4dx\qwen4-35b-a3b-abliterated-w4a16.r4dx (SKIP when absent)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "qwen4moe_config.h"
#include "r4dx/models_root.h"
#include "r4dx_convert/safetensors_reader.hpp"
#include "tp/tp_shard.h"

using nlohmann::json;
using r4dx::model::ModelConfig;
using r4dx::model::Qwen4MoeConfig;
namespace tp = r4dx::model::tp;

namespace {

int g_failures = 0;
int g_skipped = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

bool Throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

std::string Env(const char* k, const std::string& def) {
  const char* v = std::getenv(k);
  return v && *v ? v : def;
}

void TestConfigShard(const Qwen4MoeConfig& g) {
  const Qwen4MoeConfig r0 = Qwen4MoeConfig::Shard(g, 2, 0), r1 = Qwen4MoeConfig::Shard(g, 2, 1);
  Check(r0.num_attention_heads * 2 == g.num_attention_heads, "heads halve");
  Check(r0.num_key_value_heads * 2 == g.num_key_value_heads, "kv heads halve");
  Check(r0.linear_num_key_heads * 2 == g.linear_num_key_heads, "GDN key heads halve");
  Check(r0.linear_num_value_heads * 2 == g.linear_num_value_heads, "GDN value heads halve");
  Check(r0.moe_intermediate_size * 2 == g.moe_intermediate_size, "expert width halves");
  Check(r0.shared_expert_intermediate_size * 2 == g.shared_expert_intermediate_size, "shared width halves");
  Check(r0.hidden_size == g.hidden_size && r0.hc_count == g.hc_count && r0.hc_lowrank == g.hc_lowrank &&
            r0.indexer_n_heads == g.indexer_n_heads && r0.ple_embed_dim == g.ple_embed_dim &&
            r0.num_experts == g.num_experts,
        "the residual stream, HC, indexer, PLE and router stay whole");
  Check(r1.VocabShardBegin() == g.vocab_size / 2 && r1.VocabShardSize() == g.vocab_size / 2, "vocab shard of rank 1");
  Check(Qwen4MoeConfig::Shard(g, 1, 0).num_attention_heads == g.num_attention_heads, "world 1 is the identity");
  Check(Throws([&] { Qwen4MoeConfig::Shard(g, 3, 0); }), "world 3 refused");
  Check(Throws([&] { Qwen4MoeConfig::Shard(r0, 2, 0); }), "double sharding refused");
  Qwen4MoeConfig bad = g;
  bad.moe_intermediate_size = 384;  // rank 192: not a whole 128-block
  Check(Throws([&] { Qwen4MoeConfig::Shard(bad, 2, 0); }), "expert width 384 refused at world 2");
  std::printf("config: world 2 -> heads %lld/%lld, GDN %lld/%lld, experts %lld, shared %lld, vocab slice %lld\n",
              (long long)r0.num_attention_heads, (long long)r0.num_key_value_heads, (long long)r0.linear_num_key_heads,
              (long long)r0.linear_num_value_heads, (long long)r0.moe_intermediate_size,
              (long long)r0.shared_expert_intermediate_size, (long long)r0.VocabShardSize());
}

void TestRules(const Qwen4MoeConfig& g) {
  const ModelConfig m = g.ToModelConfig();
  int64_t gdn = -1, qsa = -1, ple = g.ple_layer_indices.empty() ? -1 : g.ple_layer_indices[0];
  for (int64_t i = 0; i < g.num_hidden_layers; ++i) {
    int64_t& first = g.IsQsaLayer(i) ? qsa : gdn;
    if (first < 0) first = i;
  }
  const std::string G = "text.layers." + std::to_string(gdn) + ".", A = "text.layers." + std::to_string(qsa) + ".";
  const auto split = [&](const std::string& b) { return tp::RuleFor(b, m).split; };
  for (const char* s : {"hc.attn.norm", "hc.attn.down", "hc.attn.up", "hc.attn.inject", "hc.mlp.norm", "hc.mlp.inject",
                        "moe.router", "moe.shared_gate", "gdn.norm_weight"})
    Check(split(G + s) == tp::Split::kReplicate, G + s + " replicates");
  for (const char* s : {"attn.indexer.qk", "attn.indexer.q_norm", "attn.indexer.k_norm", "attn.q_norm", "attn.k_norm"})
    Check(split(A + s) == tp::Split::kReplicate, A + s + " replicates");
  if (ple >= 0) {
    for (const char* s : {"ple.key_proj", "ple.value_proj", "ple.norm_key", "ple.norm_query", "ple.norm_conv", "ple.conv1d"})
      Check(split("text.layers." + std::to_string(ple) + "." + s) == tp::Split::kReplicate, std::string(s) + " replicates");
  }
  for (const char* s : {"text.hc_final.norm", "text.hc_final.down", "text.hc_final.up", "text.embed_tokens"})
    Check(split(s) == tp::Split::kReplicate, std::string(s) + " replicates");
  Check(split("lm_head") == tp::Split::kRows, "lm_head splits its vocab rows");
  for (const char* s : {"gdn.in_proj_qkv", "gdn.conv1d_weight", "gdn.in_proj_z", "gdn.in_proj_a", "gdn.in_proj_b", "gdn.A_log",
                        "gdn.dt_bias", "moe.shared.gate", "moe.shared.up", "moe.experts.0.gate_up", "moe.experts.255.gate_up"})
    Check(split(G + s) == tp::Split::kRows, G + s + " is column-parallel");
  for (const char* s : {"attn.qg", "attn.k", "attn.v", "attn.k_descale", "attn.v_descale"})
    Check(split(A + s) == tp::Split::kRows, A + s + " is column-parallel");
  for (const char* s : {"gdn.out_proj", "moe.shared.down", "moe.experts.7.down"})
    Check(split(G + s) == tp::Split::kCols, G + s + " is row-parallel");
  Check(split(A + "attn.o") == tp::Split::kCols, "attn.o is row-parallel");

  // The rank slices of the GDN projections are whole heads in HF order: rank 0 owns key heads [0, K/2) and the value
  // heads grouped under them, [0, V/2) (the overlay undoes llama.cpp's tiled V order, so this holds for --gguf-source).
  const std::vector<tp::Range> qkv0 = tp::RankRows(tp::RuleFor(G + "gdn.in_proj_qkv", m), 2, 0);
  Check(qkv0.size() == 3 && qkv0[0].begin == 0 && qkv0[0].count == g.KeyDim() / 2 && qkv0[1].begin == g.KeyDim() &&
            qkv0[2].begin == 2 * g.KeyDim() && qkv0[2].count == g.ValueDim() / 2,
        "gdn.in_proj_qkv rank 0 = q[0:K/2] | k[0:K/2] | v[0:V/2]");
  const tp::Range o1 = tp::RankCols(tp::RuleFor(A + "attn.o", m), 2, 1);
  Check(o1.begin == g.num_attention_heads * g.head_dim / 2, "attn.o rank 1 starts at the second half of the heads");

  // MTP (M3-A): replicated fusion/norm/hc_final tensors plus QSA + MoE layer 0; old/invalid MTP names refused.
  for (const char* s : {"mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_hidden", "mtp.fc_embedding", "mtp.fc_hidden",
                        "mtp.hc_final.norm", "mtp.hc_final.down", "mtp.hc_final.up"})
    Check(split(s) == tp::Split::kReplicate, std::string(s) + " replicates");
  const std::string M = "mtp.layers.0.";
  for (const char* s : {"hc.attn.norm", "hc.attn.down", "hc.attn.up", "hc.attn.inject", "hc.mlp.norm", "hc.mlp.inject",
                        "attn.q_norm", "attn.k_norm", "attn.indexer.qk", "attn.indexer.q_norm", "attn.indexer.k_norm",
                        "moe.router", "moe.shared_gate"})
    Check(split(M + s) == tp::Split::kReplicate, M + s + " replicates");
  for (const char* s : {"attn.qg", "attn.k", "attn.v", "attn.k_descale", "attn.v_descale", "moe.shared.gate",
                        "moe.shared.up", "moe.experts.0.gate_up"})
    Check(split(M + s) == tp::Split::kRows, M + s + " is column-parallel");
  for (const char* s : {"attn.o", "moe.shared.down", "moe.experts.0.down"})
    Check(split(M + s) == tp::Split::kCols, M + s + " is row-parallel");

  // Refusals: names this arch does not have, names on the wrong kind of layer, experts out of range.
  for (const std::string& b : {G + "input_layernorm", G + "mlp.gate_up", G + "attn.qg", A + "gdn.out_proj",
                               G + "moe.experts.256.down", G + "hc.attn.mix", std::string("mtp.fc"),
                               M + "gdn.out_proj", M + "ple.key_proj", std::string("mtp.layers.1.attn.o"),
                               std::string("text.final_norm"), std::string("rotation.signs"), G + "gdn.out_proj.w4a16.wq"})
    Check(Throws([&] { tp::RuleFor(b, m); }), b + " refused");
  std::printf("rules: GDN layer %lld, QSA layer %lld, PLE layer %lld checked\n", (long long)gdn, (long long)qsa,
              (long long)ple);
}

// The logical W[N, K] of a quantized linear (the container stores w4a16 wq / wsz flat).
bool LogicalNK(const std::string& base, const Qwen4MoeConfig& g, int64_t* N, int64_t* K) {
  const auto ends = [&](const char* s) {
    const size_t n = std::strlen(s);
    return base.size() >= n && base.compare(base.size() - n, n, s) == 0;
  };
  const int64_t H = g.hidden_size, q = g.num_attention_heads * g.head_dim, kv = g.num_key_value_heads * g.head_dim;
  if (ends(".gate_up")) *N = 2 * g.moe_intermediate_size, *K = H;
  else if (base.find(".moe.experts.") != std::string::npos && ends(".down")) *N = H, *K = g.moe_intermediate_size;
  else if (ends("gdn.in_proj_qkv")) *N = g.ConvDim(), *K = H;
  else if (ends("gdn.in_proj_z")) *N = g.ValueDim(), *K = H;
  else if (ends("gdn.out_proj")) *N = H, *K = g.ValueDim();
  else if (ends("attn.qg")) *N = 2 * q, *K = H;
  else if (ends("attn.k") || ends("attn.v")) *N = kv, *K = H;
  else if (ends("attn.o")) *N = H, *K = q;
  else if (base == "lm_head") *N = g.vocab_size, *K = H;
  else return false;
  return true;
}

std::string BaseOf(const std::string& name, std::string* tail) {
  for (const char* t : {".bf16.w", ".w4a16.wq", ".w4a16.wsz", ".trellis.w", ".trellis.suh", ".trellis.svh"}) {
    const size_t n = std::strlen(t);
    if (name.size() > n && name.compare(name.size() - n, n, t) == 0) {
      *tail = t;
      return name.substr(0, name.size() - n);
    }
  }
  const size_t p = name.find(".w4a16.wsz.g");
  if (p != std::string::npos) {
    *tail = name.substr(p);
    return name.substr(0, p);
  }
  tail->clear();
  return name;
}

void TestRealContainer() {
  const std::string path = Env("R4DX_Q4MOE_CONTAINER", r4dx::ModelsPath("r4dx/qwen4-35b-a3b-abliterated-w4a16.r4dx"));
  if (!std::filesystem::exists(std::filesystem::u8path(path))) {
    std::printf("SKIP: %s not found (real-container checks)\n", path.c_str());
    ++g_skipped;
    return;
  }
  r4dx_convert::SafetensorsReader reader(r4dx_convert::Utf8ToWide(path));
  const json header = json::parse(reader.HeaderJson());
  const Qwen4MoeConfig g = Qwen4MoeConfig::FromJson(header.at("__metadata__").at("model_config"));
  const ModelConfig m = g.ToModelConfig();
  Qwen4MoeConfig::Shard(g, 2, 0);
  const json& quant = header.at("__metadata__").value("quant", json::object());
  const int w4_group = quant.contains("w4a16") ? quant.at("w4a16").value("group", 0) : 0;

  std::map<std::string, int> by_split;
  int unclassified = 0, plans = 0;
  std::string first_bad;
  double rank_bytes[2] = {0, 0}, total = 0;
  for (const std::string& name : reader.Names()) {
    if (name == "__metadata__") continue;
    std::string tail;
    const std::string base = BaseOf(name, &tail);
    const auto& meta = reader.Meta(name);
    const double span = static_cast<double>(meta.end - meta.begin);
    total += span;
    tp::ShardRule rule;
    try {
      rule = tp::RuleFor(base, m);
    } catch (const std::exception& e) {
      ++unclassified;
      if (first_bad.empty()) first_bad = name + ": " + e.what();
      continue;
    }
    by_split[rule.split == tp::Split::kReplicate ? "replicate" : rule.split == tp::Split::kRows ? "rows" : rule.split == tp::Split::kCols ? "cols" : "rank0"]++;
    if (rule.split == tp::Split::kReplicate || rule.split == tp::Split::kRank0Only) {
      rank_bytes[0] += span;
      if (rule.split == tp::Split::kReplicate) rank_bytes[1] += span;
      continue;
    }
    // The physical plan of each split part; an illegal range throws. Unknown tails (descales, fp32 vectors) are 1-D
    // per-row vectors: kElem.
    tp::PartShape ps;
    if (tail == ".bf16.w" || (tail.empty() && meta.shape.size() == 2)) {
      ps.part = tp::Part::kBf16;
      ps.N = meta.shape[0];
      ps.K = meta.shape[1];
    } else if (tail == ".w4a16.wq" || tail.rfind(".w4a16.wsz", 0) == 0) {
      if (!LogicalNK(base, g, &ps.N, &ps.K)) {
        Check(false, name + ": no logical shape for a w4a16 linear");
        continue;
      }
      const bool wq = tail == ".w4a16.wq";
      ps.part = wq ? tp::Part::kW4Wq : tp::Part::kW4a16Wsz;
      ps.group = tail == ".w4a16.wsz" ? w4_group : wq ? 0 : std::stoi(tail.substr(std::strlen(".w4a16.wsz.g")));
      const double want = wq ? static_cast<double>(ps.N) * ps.K / 2 : static_cast<double>(ps.N) * (ps.K / ps.group) * 4;
      Check(want == span, name + ": byte count does not match [N, K]");
    } else {
      ps.part = tp::Part::kElem;
      ps.N = meta.shape.empty() ? 0 : meta.shape[0];
      int64_t per = 1;
      for (size_t d = 1; d < meta.shape.size(); ++d) per *= meta.shape[d];
      ps.row_bytes = ps.N == 0 ? 0 : static_cast<int64_t>(span) / ps.N;
      (void)per;
    }
    for (int rk = 0; rk < 2; ++rk) {
      try {
        size_t b = 0;
        const std::vector<tp::ByteRun> runs = rule.split == tp::Split::kRows
                                                  ? tp::PlanRows(ps, tp::RankRows(rule, 2, rk))
                                                  : tp::PlanCols(ps, tp::RankCols(rule, 2, rk));
        for (const tp::ByteRun& r : runs) b += r.bytes;
        rank_bytes[rk] += static_cast<double>(b);
        ++plans;
      } catch (const std::exception& e) {
        Check(false, "plan of " + name + " rank " + std::to_string(rk) + ": " + e.what());
        break;
      }
    }
  }
  Check(unclassified == 0, std::to_string(unclassified) + " tensor(s) unclassified, first: " + first_bad);
  std::printf("container: %zu names; replicate %d, rows %d, cols %d, rank0 %d; %d rank plans\n", reader.Names().size(),
              by_split["replicate"], by_split["rows"], by_split["cols"], by_split["rank0"], plans);
  std::printf("container bytes %.3f GiB; per rank %.3f / %.3f GiB (embed_tokens included: host-pinned at load)\n",
              total / (1 << 30), rank_bytes[0] / (1 << 30), rank_bytes[1] / (1 << 30));
}

}  // namespace

int main() {
  const std::string cfg_path = Env("R4DX_Q4MOE_CONFIG", "E:\\models\\Qwen\\Qwen4-35B-A3B\\config.json");
  try {
    if (std::filesystem::exists(std::filesystem::u8path(cfg_path))) {
      json j;
      std::ifstream(std::filesystem::u8path(cfg_path)) >> j;
      const Qwen4MoeConfig g = Qwen4MoeConfig::FromJson(j);
      TestConfigShard(g);
      TestRules(g);
    } else {
      std::printf("SKIP: %s not found (config + rule checks)\n", cfg_path.c_str());
      ++g_skipped;
    }
    TestRealContainer();
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("PASS (%d part(s) skipped)\n", g_skipped);
  return 0;
}
