#include "tp/tp_shard.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace r4dx::model::tp {

namespace {

[[noreturn]] void Fail(const std::string& what) {
  throw std::invalid_argument("r4dx::model::tp::" + what);
}

bool StartsWith(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

// True iff `base` still ends in an on-disk ".{layout}.{part}" tail (".w4a16.wq", ".bf16.w", ...).
// The retired "w4a8" / "mxfp4" tails stay recognised so a leftover suffix is refused by name.
bool HasLayoutSuffix(const std::string& base) {
  const size_t last = base.rfind('.');
  if (last == std::string::npos || last == 0) return false;
  const size_t prev = base.rfind('.', last - 1);
  const size_t begin = prev == std::string::npos ? 0 : prev + 1;
  const std::string layout = base.substr(begin, last - begin);
  return layout == "bf16" || layout == "w4a16" || layout == "w4a4" || layout == "w4a8" || layout == "mxfp4" ||
         layout == "trellis" || layout == "w8a16" || layout == "mxfp8";
}

ShardRule Replicate() { return ShardRule{}; }

ShardRule Rows(const std::vector<int64_t>& segment_rows) {
  ShardRule r;
  r.split = Split::kRows;
  int64_t begin = 0;
  for (int64_t rows : segment_rows) {
    r.segments.push_back({begin, rows});
    begin += rows;
  }
  return r;
}

ShardRule Cols(int64_t k_total) {
  ShardRule r;
  r.split = Split::kCols;
  r.k_total = k_total;
  return r;
}

// Which layer type a per-layer suffix belongs to (a GDN tensor on a full-attention layer means the
// name or the config is wrong, not something to shard).
enum class LayerKind { kAny, kGdn, kAttn };

// The per-layer table shared by `text.layers.{i}.` and `mtp.` (docs/tp.md 5.2), keyed by the suffix
// after that prefix. Every rule's segments are in on-disk row order (the converter's fusion order:
// in_proj_qkv = q | k | v, conv1d_weight the same channels, gate_up = gate | up, qg = per-head
// [q | gate] interleave, so a contiguous block of heads is a contiguous block of rows).
bool LookupLayerRule(const std::string& s, const ModelConfig& g, ShardRule* rule, LayerKind* kind) {
  const int64_t attn_out = g.num_attention_heads * g.head_dim;
  const int64_t kv_rows = g.num_key_value_heads * g.head_dim;
  *kind = LayerKind::kAny;
  if (s == "input_layernorm" || s == "post_attention_layernorm" ||
      s == "input_layernorm.rotated" || s == "post_attention_layernorm.rotated") {
    *rule = Replicate();
  } else if (s == "mlp.gate_up") {
    *rule = Rows({g.intermediate_size, g.intermediate_size});
  } else if (s == "mlp.down") {
    *rule = Cols(g.intermediate_size);
  } else if (s == "gdn.in_proj_qkv" || s == "gdn.conv1d_weight") {
    *kind = LayerKind::kGdn;
    *rule = Rows({g.KeyDim(), g.KeyDim(), g.ValueDim()});
  } else if (s == "gdn.in_proj_z") {
    *kind = LayerKind::kGdn;
    *rule = Rows({g.ValueDim()});
  } else if (s == "gdn.in_proj_a" || s == "gdn.in_proj_b" || s == "gdn.A_log" ||
             s == "gdn.dt_bias") {
    *kind = LayerKind::kGdn;
    *rule = Rows({g.linear_num_value_heads});
  } else if (s == "gdn.norm_weight") {
    *kind = LayerKind::kGdn;
    *rule = Replicate();
  } else if (s == "gdn.out_proj") {
    *kind = LayerKind::kGdn;
    *rule = Cols(g.ValueDim());
  } else if (s == "attn.qg") {
    *kind = LayerKind::kAttn;
    *rule = Rows({2 * attn_out});
  } else if (s == "attn.k" || s == "attn.v") {
    *kind = LayerKind::kAttn;
    *rule = Rows({kv_rows});
  } else if (s == "attn.k_descale" || s == "attn.v_descale") {
    *kind = LayerKind::kAttn;
    *rule = Rows({g.num_key_value_heads});
  } else if (s == "attn.o") {
    *kind = LayerKind::kAttn;
    *rule = Cols(attn_out);
  } else if (s == "attn.q_norm" || s == "attn.k_norm") {
    *kind = LayerKind::kAttn;
    *rule = Replicate();
  } else {
    return false;
  }
  return true;
}

// Gemma 4 (docs/gemma4-plan.md 3.2, 3.7, M1b-1): the per-layer table, keyed by the suffix after
// `text.layers.{i}.`. `g` is GemmaConfig::ToModelConfig() of the UNSHARDED config: num_attention_heads,
// num_key_value_heads / head_dim (the SLIDING geometry), global_head_dim (the full layers' width) and
// intermediate_size. The full layers have ONE kv head (k_eq_v, no v_proj): attn.k and its descale
// REPLICATE (every rank computes the same K = V), the heads of q split 8 / 8. Returns false for a name the
// table does not know; throws for attn.v on a full layer (the converter never writes one).
bool LookupGemmaLayerRule(const std::string& s, const ModelConfig& g, int64_t layer, ShardRule* rule) {
  const bool full = g.layer_types.at(static_cast<size_t>(layer)) == "full_attention";
  const int64_t hd = full ? g.global_head_dim : g.head_dim;
  const int64_t q_rows = g.num_attention_heads * hd;
  if (s == "input_layernorm" || s == "post_attention_layernorm" || s == "pre_feedforward_layernorm" ||
      s == "post_feedforward_layernorm" || s == "input_layernorm.rotated" ||
      s == "pre_feedforward_layernorm.rotated" || s == "layer_scalar" || s == "attn.q_norm" ||
      s == "attn.k_norm") {
    *rule = Replicate();
  } else if (s == "mlp.gate_up") {
    *rule = Rows({g.intermediate_size, g.intermediate_size});
  } else if (s == "mlp.down") {
    *rule = Cols(g.intermediate_size);
  } else if (s == "attn.q") {
    *rule = Rows({q_rows});
  } else if (s == "attn.k") {
    *rule = full ? Replicate() : Rows({g.num_key_value_heads * g.head_dim});
  } else if (s == "attn.v") {
    if (full) {
      Fail("RuleFor: 'attn.v' on a full-attention Gemma layer (k_eq_v: V is the raw k_proj output, there is no "
           "v_proj)");
    }
    *rule = Rows({g.num_key_value_heads * g.head_dim});
  } else if (s == "attn.k_descale" || s == "attn.v_descale") {
    *rule = full ? Replicate() : Rows({g.num_key_value_heads});
  } else if (s == "attn.o") {
    *rule = Cols(q_rows);
  } else {
    return false;
  }
  return true;
}

// LFM2 (docs/lfm2-plan.md 3.6, 4, task L1-4): the per-layer table, keyed by the suffix after `text.layers.{i}.`. `g` is
// Lfm2Config::ToModelConfig() of the UNSHARDED config. Everything splits INSIDE a layer; the residual, the norms,
// the router and expert_bias replicate:
//   attention      q / k / v column-parallel (heads, kv heads), out_proj row-parallel (K = heads * head_dim), q/k layernorm replicated;
//   ShortConv      conv.in_proj column-parallel in THREE segments (B, C, x: rank r takes channels [r*H/w, (r+1)*H/w) of each),
//                  conv.weight (the squeezed [H, 3] taps) rows split the same channels, conv.out_proj row-parallel (K = H);
//   dense FFN      mlp.gate_up (gate | up, two segments), mlp.down row-parallel (K = intermediate);
//   MoE            EVERY expert is TP-split (gate | up halves, down K = moe_intermediate); router + expert_bias replicated.
// Returns false for a name the table does not know; throws for a tensor on the wrong kind of layer (a conv tensor on an
// attention layer, a dense mlp on a MoE layer, an expert index out of range).
bool LookupLfm2LayerRule(const std::string& s, const ModelConfig& g, int64_t layer, ShardRule* rule) {
  const bool attn = g.layer_types.at(static_cast<size_t>(layer)) == "full_attention";
  const bool dense = layer < g.num_dense_layers;
  const int64_t H = g.hidden_size;
  const auto need_attn = [&](bool want) {
    if (attn != want) {
      Fail("RuleFor: '" + s + "' is a " + (want ? "attention" : "ShortConv") + " tensor on " +
           (attn ? "an attention" : "a ShortConv") + " layer (" + std::to_string(layer) + ")");
    }
  };
  const auto need_dense = [&](bool want) {
    if (dense != want) {
      Fail("RuleFor: '" + s + "' is a " + (want ? "dense-FFN" : "MoE") + " tensor on " + (dense ? "a dense" : "an MoE") +
           " layer (" + std::to_string(layer) + ")");
    }
  };
  if (s == "operator_norm" || s == "ffn_norm") {
    *rule = Replicate();
  } else if (s == "attn.q") {
    need_attn(true);
    *rule = Rows({g.num_attention_heads * g.head_dim});
  } else if (s == "attn.k" || s == "attn.v") {
    need_attn(true);
    *rule = Rows({g.num_key_value_heads * g.head_dim});
  } else if (s == "attn.o") {
    need_attn(true);
    *rule = Cols(g.num_attention_heads * g.head_dim);
  } else if (s == "attn.q_norm" || s == "attn.k_norm") {
    need_attn(true);
    *rule = Replicate();
  } else if (s == "conv.in_proj") {
    need_attn(false);
    *rule = Rows({H, H, H});
  } else if (s == "conv.weight") {
    need_attn(false);
    *rule = Rows({H});
  } else if (s == "conv.out_proj") {
    need_attn(false);
    *rule = Cols(H);
  } else if (s == "mlp.gate_up") {
    need_dense(true);
    *rule = Rows({g.intermediate_size, g.intermediate_size});
  } else if (s == "mlp.down") {
    need_dense(true);
    *rule = Cols(g.intermediate_size);
  } else if (s == "moe.router" || s == "moe.expert_bias") {
    need_dense(false);
    *rule = Replicate();
  } else if (StartsWith(s, "moe.experts.")) {
    need_dense(false);
    // moe.experts.{e}.gate_up | moe.experts.{e}.down
    const size_t p = sizeof("moe.experts.") - 1;
    size_t q = p;
    while (q < s.size() && q - p < 6 && s[q] >= '0' && s[q] <= '9') ++q;
    if (q == p || q >= s.size() || s[q] != '.') return false;
    const int64_t e = std::stoll(s.substr(p, q - p));
    if (e >= g.num_experts) {
      Fail("RuleFor: '" + s + "' names expert " + std::to_string(e) + " of a " + std::to_string(g.num_experts) +
           "-expert layer");
    }
    const std::string tail = s.substr(q + 1);
    if (tail == "gate_up") {
      *rule = Rows({g.moe_intermediate_size, g.moe_intermediate_size});
    } else if (tail == "down") {
      *rule = Cols(g.moe_intermediate_size);
    } else {
      return false;
    }
  } else {
    return false;
  }
  return true;
}

// Muse Glimmer 1.5 (docs/glimmer-plan.md 3.4): every layer is gated GQA attention + a SwiGLU MLP. q / k / v / gate
// column-parallel by head, o row-parallel, mlp gate|up two-segment column split, down row-parallel; the four sandwich
// norms replicated. The layer kind (sliding vs full) changes the kernel's window, not the sharding.
bool LookupGlimmerLayerRule(const std::string& s, const ModelConfig& g, ShardRule* rule) {
  if (s == "input_norm" || s == "post_attn_norm" || s == "pre_ffn_norm" || s == "post_ffn_norm") {
    *rule = Replicate();
  } else if (s == "attn.q" || s == "attn.gate") {
    *rule = Rows({g.num_attention_heads * g.head_dim});
  } else if (s == "attn.k" || s == "attn.v") {
    *rule = Rows({g.num_key_value_heads * g.head_dim});
  } else if (s == "attn.k_descale" || s == "attn.v_descale") {
    *rule = Rows({g.num_key_value_heads});  // fp8 KV: each rank keeps its own kv heads' scales
  } else if (s == "attn.o") {
    *rule = Cols(g.num_attention_heads * g.head_dim);
  } else if (s == "mlp.gate_up") {
    *rule = Rows({g.intermediate_size, g.intermediate_size});
  } else if (s == "mlp.down") {
    *rule = Cols(g.intermediate_size);
  } else {
    return false;
  }
  return true;
}

// Dense Llama (docs/nanbeige-plan.md 3.4): every layer is full attention + a SwiGLU MLP. q / k / v column-parallel by
// head, o row-parallel, gate|up two-segment column split, down row-parallel; the norms replicated.
bool LookupLlamaLayerRule(const std::string& s, const ModelConfig& g, ShardRule* rule) {
  if (s == "input_norm" || s == "post_attn_norm") {
    *rule = Replicate();
  } else if (s == "attn.q") {
    *rule = Rows({g.num_attention_heads * g.head_dim});
  } else if (s == "attn.k" || s == "attn.v") {
    *rule = Rows({g.num_key_value_heads * g.head_dim});
  } else if (s == "attn.k_descale" || s == "attn.v_descale") {
    *rule = Rows({g.num_key_value_heads});  // fp8 KV (N5-2): each rank keeps its own kv heads' scales
  } else if (s == "attn.o") {
    *rule = Cols(g.num_attention_heads * g.head_dim);
  } else if (s == "mlp.gate_up") {
    *rule = Rows({g.intermediate_size, g.intermediate_size});
  } else if (s == "mlp.down") {
    *rule = Cols(g.intermediate_size);
  } else {
    return false;
  }
  return true;
}

// qwen3_5_moe (Ornith-1.5-122B, docs/qwen35moe-tp-design.md 1.3, 2.2, 3): the per-layer table, keyed by the suffix after
// `text.layers.{i}.`. `g` is Qwen35MoeConfig::ToModelConfig() of the UNSHARDED config. The mixers are the dense Qwen3.5's
// (LookupLayerRule: GDN and gated attention); every layer's FFN is the MoE, never a dense mlp:
//   moe.router, moe.shared_gate                replicated (both ranks route on identical bits);
//   moe.shared.gate | up (bf16)                column-parallel, one segment of shared_expert_intermediate rows each;
//   moe.shared.down (bf16)                     row-parallel, K = shared_expert_intermediate;
//   moe.experts.{e}.gate_up                    EVERY expert TP-split: two segments (gate | up) of moe_intermediate rows;
//   moe.experts.{e}.down                       row-parallel, K = moe_intermediate.
// The quant2 `.rotated` norm tails are refused (this arch has no residual rotation). Returns false for a name the table
// does not know; throws for a tensor on the wrong kind of layer and an expert past num_experts.
bool LookupQwen35MoeLayerRule(const std::string& s, const ModelConfig& g, ShardRule* rule, LayerKind* kind) {
  *kind = LayerKind::kAny;
  if (StartsWith(s, "mlp.")) return false;
  if (s.size() > 8 && s.compare(s.size() - 8, 8, ".rotated") == 0) return false;
  if (s == "moe.router" || s == "moe.shared_gate") {
    *rule = Replicate();
  } else if (s == "moe.shared.gate" || s == "moe.shared.up") {
    *rule = Rows({g.shared_expert_intermediate_size});
  } else if (s == "moe.shared.down") {
    *rule = Cols(g.shared_expert_intermediate_size);
  } else if (StartsWith(s, "moe.experts.")) {
    // moe.experts.{e}.gate_up | moe.experts.{e}.down
    const size_t p = sizeof("moe.experts.") - 1;
    size_t q = p;
    while (q < s.size() && q - p < 6 && s[q] >= '0' && s[q] <= '9') ++q;
    if (q == p || q >= s.size() || s[q] != '.') return false;
    const int64_t e = std::stoll(s.substr(p, q - p));
    if (e >= g.num_experts) {
      Fail("RuleFor: '" + s + "' names expert " + std::to_string(e) + " of a " + std::to_string(g.num_experts) +
           "-expert layer");
    }
    const std::string tail = s.substr(q + 1);
    if (tail == "gate_up") {
      *rule = Rows({g.moe_intermediate_size, g.moe_intermediate_size});
    } else if (tail == "down") {
      *rule = Cols(g.moe_intermediate_size);
    } else {
      return false;
    }
  } else {
    return LookupLayerRule(s, g, rule, kind);
  }
  return true;
}

// qwen4_moe (Qwen4-35B-A3B, docs/qwen4moe-tp.md): qwen3_5_moe's table (GDN, gated attention, router, shared expert,
// TP-split experts) plus the tensors on the residual stream, which every rank holds whole and computes identically:
//   hc.{attn,mlp}.{norm,down,up,inject}        replicated (the 4-way hyper-connection mixers);
//   ple.*                                      replicated (the PLE layer reads and writes the stream);
//   attn.indexer.{qk,q_norm,k_norm}            replicated (both ranks select the same QSA blocks).
bool LookupQwen4MoeLayerRule(const std::string& s, const ModelConfig& g, ShardRule* rule, LayerKind* kind) {
  *kind = LayerKind::kAny;
  if (StartsWith(s, "hc.attn.") || StartsWith(s, "hc.mlp.")) {
    const std::string t = s.substr(s.find('.', 3) + 1);
    if (t != "norm" && t != "down" && t != "up" && t != "inject") return false;
    *rule = Replicate();
    return true;
  }
  if (s == "ple.key_proj" || s == "ple.value_proj" || s == "ple.norm_key" || s == "ple.norm_query" ||
      s == "ple.norm_conv" || s == "ple.conv1d") {
    *rule = Replicate();
    return true;
  }
  if (s == "attn.indexer.qk" || s == "attn.indexer.q_norm" || s == "attn.indexer.k_norm") {
    *kind = LayerKind::kAttn;
    *rule = Replicate();
    return true;
  }
  // No plain pre-norms on this arch: the HC norms replace them.
  if (s == "input_layernorm" || s == "post_attention_layernorm") return false;
  return LookupQwen35MoeLayerRule(s, g, rule, kind);
}

void CheckWorldRank(const char* fn, int world, int rank) {
  if (world < 1 || rank < 0 || rank >= world) {
    Fail(std::string(fn) + ": need world >= 1 and 0 <= rank < world, got world " +
         std::to_string(world) + ", rank " + std::to_string(rank));
  }
}

const char* PartName(Part p) {
  switch (p) {
    case Part::kBf16: return "bf16";
    case Part::kW4Wq: return "w4 wq";
    case Part::kW4a16Wsz: return "w4a16 wsz";
    case Part::kElem: return "elem";
    case Part::kTrellisW: return "trellis w";
    case Part::kW8Wq: return "w8 wq";
    case Part::kW8a16Ws: return "w8a16 ws";
    case Part::kMxfp8Ws: return "mxfp8 ws";
  }
  return "?";
}

// The trellis pair grid's granularity (docs/trellis-kernel.md 2.4): every Hadamard block.
constexpr int64_t kTrellisAlign = 128;

// Bytes of one (32-row tile pair, 16-K tile) block of the trellis pair grid.
int64_t TrellisBlockBytes(const PartShape& sh) { return 64 * static_cast<int64_t>(sh.rate); }

bool IsTilePart(Part p) {
  return p == Part::kW4Wq || p == Part::kW4a16Wsz || p == Part::kW8Wq || p == Part::kW8a16Ws || p == Part::kMxfp8Ws;
}

void RequireDiv(const char* fn, const PartShape& sh, const char* what, int64_t value,
                int64_t divisor) {
  if (divisor <= 0 || value % divisor != 0) {
    Fail(std::string(fn) + ": " + PartName(sh.part) + " " + what + " = " + std::to_string(value) +
         " is not a multiple of " + std::to_string(divisor));
  }
}

// The shape itself must be one the part can have at all (the packers' own RequireDivisible rules),
// otherwise the per-tile / per-group arithmetic below would silently truncate.
void CheckShape(const char* fn, const PartShape& sh) {
  if (sh.N <= 0) Fail(std::string(fn) + ": " + PartName(sh.part) + " needs N > 0");
  if (sh.part == Part::kElem) {
    if (sh.row_bytes <= 0) Fail(std::string(fn) + ": elem part needs row_bytes > 0");
    return;
  }
  if (sh.K <= 0) Fail(std::string(fn) + ": " + PartName(sh.part) + " needs K > 0");
  switch (sh.part) {
    case Part::kW4Wq:
      RequireDiv(fn, sh, "N", sh.N, 16);
      RequireDiv(fn, sh, "K", sh.K, 64);
      break;
    case Part::kW4a16Wsz:
      RequireDiv(fn, sh, "N", sh.N, 16);
      RequireDiv(fn, sh, "K", sh.K, sh.group);
      break;
    case Part::kW8Wq:
      RequireDiv(fn, sh, "N", sh.N, 16);
      RequireDiv(fn, sh, "K", sh.K, 32);
      break;
    case Part::kW8a16Ws:
      RequireDiv(fn, sh, "N", sh.N, 16);
      RequireDiv(fn, sh, "K", sh.K, sh.group);
      break;
    case Part::kMxfp8Ws:
      RequireDiv(fn, sh, "N", sh.N, 16);
      RequireDiv(fn, sh, "K", sh.K, 32);
      break;
    case Part::kTrellisW:
      RequireDiv(fn, sh, "N", sh.N, kTrellisAlign);
      RequireDiv(fn, sh, "K", sh.K, kTrellisAlign);
      if (sh.rate <= 0) Fail(std::string(fn) + ": trellis w needs rate > 0");
      break;
    default:
      break;
  }
}

void CheckRange(const char* fn, const PartShape& sh, const char* axis, Range r, int64_t extent) {
  if (r.begin < 0 || r.count < 0 || r.begin + r.count > extent) {
    Fail(std::string(fn) + ": " + PartName(sh.part) + " " + axis + " range [" +
         std::to_string(r.begin) + ", " + std::to_string(r.begin + r.count) +
         ") is outside [0, " + std::to_string(extent) + ")");
  }
}

void Append(std::vector<ByteRun>& runs, int64_t off, int64_t bytes) {
  if (bytes <= 0) return;
  const size_t o = static_cast<size_t>(off), b = static_cast<size_t>(bytes);
  if (!runs.empty() && runs.back().src_off + runs.back().bytes == o) {
    runs.back().bytes += b;
  } else {
    runs.push_back({o, b});
  }
}

}  // namespace

ShardRule RuleFor(const std::string& base, const ModelConfig& global) {
  if (global.tp_world != 1) {
    Fail("RuleFor: `global` must be the unsharded config (tp_world " +
         std::to_string(global.tp_world) + ")");
  }
  const auto unknown = [&]() {
    Fail("RuleFor: unknown tensor '" + base +
         "' -- pass the base name without its .{layout} suffix; a new tensor must be classified "
         "in src/model/tp/tp_shard.cpp (docs/tp.md 4.2), never replicated by default");
  };
  // Every path, the vision.* / dflash.* prefix rules included.
  if (HasLayoutSuffix(base)) unknown();

  static constexpr char kText[] = "text.layers.";
  if (StartsWith(base, kText)) {
    const size_t p = sizeof(kText) - 1;
    size_t q = p;
    while (q < base.size() && q - p < 9 && base[q] >= '0' && base[q] <= '9') ++q;
    if (q == p || q >= base.size() || base[q] != '.') unknown();
    const int64_t layer = std::stoll(base.substr(p, q - p));
    if (layer >= global.num_hidden_layers) {
      Fail("RuleFor: '" + base + "' names layer " + std::to_string(layer) + " of a " +
           std::to_string(global.num_hidden_layers) + "-layer model");
    }
    ShardRule rule;
    if (global.arch == Arch::kGemma4) {
      if (!LookupGemmaLayerRule(base.substr(q + 1), global, layer, &rule)) unknown();
      return rule;
    }
    if (global.arch == Arch::kLfm2Moe) {
      if (!LookupLfm2LayerRule(base.substr(q + 1), global, layer, &rule)) unknown();
      return rule;
    }
    if (global.arch == Arch::kLlama) {
      if (!LookupLlamaLayerRule(base.substr(q + 1), global, &rule)) unknown();
      return rule;
    }
    if (global.arch == Arch::kGlimmer) {
      if (!LookupGlimmerLayerRule(base.substr(q + 1), global, &rule)) unknown();
      return rule;
    }
    LayerKind kind;
    const std::string suffix = base.substr(q + 1);
    const bool known = global.arch == Arch::kQwen35Moe  ? LookupQwen35MoeLayerRule(suffix, global, &rule, &kind)
                       : global.arch == Arch::kQwen4Moe ? LookupQwen4MoeLayerRule(suffix, global, &rule, &kind)
                                                        : LookupLayerRule(suffix, global, &rule, &kind);
    if (!known) unknown();
    const bool gdn_layer = global.IsGdnLayer(layer);
    if ((kind == LayerKind::kGdn && !gdn_layer) || (kind == LayerKind::kAttn && gdn_layer)) {
      Fail("RuleFor: '" + base + "' is a " + (gdn_layer ? "full-attention" : "GDN") +
           " tensor on a " + (gdn_layer ? "GDN" : "full-attention") + " layer");
    }
    return rule;
  }

  // LFM2 has no MTP head and no quant2 rotation (docs/lfm2-plan.md 4): those names must never be classified by the
  // Qwen / Gemma tables below.
  if (global.arch == Arch::kLfm2Moe && (StartsWith(base, "mtp.") || StartsWith(base, "rotation."))) unknown();
  // qwen3_5_moe has no MTP head (ToModelConfig: mtp_num_hidden_layers 0) and no quant2 rotation either.
  if (global.arch == Arch::kQwen35Moe && (StartsWith(base, "mtp.") || StartsWith(base, "rotation."))) unknown();
  // qwen4_moe: optional MTP head (`--mtp on`, M3-A: one full-attention QSA + MoE layer plus replicated norms,
  // fc_embedding/fc_hidden, and hc_final); no quant2 rotation, no final_norm (the final hyper-connection mixer
  // replaces it), no dflash drafter.
  if (global.arch == Arch::kQwen4Moe) {
    if (StartsWith(base, "rotation.") || StartsWith(base, "dflash.") || base == "text.final_norm") unknown();
    if (base == "text.hc_final.norm" || base == "text.hc_final.down" || base == "text.hc_final.up") return Replicate();
    if (StartsWith(base, "mtp.")) {
      const std::string s = base.substr(4);
      if (s == "pre_fc_norm_embedding" || s == "pre_fc_norm_hidden" || s == "fc_embedding" || s == "fc_hidden" ||
          s == "hc_final.norm" || s == "hc_final.down" || s == "hc_final.up") {
        return Replicate();
      }
      if (StartsWith(s, "layers.0.")) {
        const std::string sub = s.substr(sizeof("layers.0.") - 1);
        if (StartsWith(sub, "ple.")) unknown();
        ShardRule rule;
        LayerKind kind;
        if (!LookupQwen4MoeLayerRule(sub, global, &rule, &kind) || kind == LayerKind::kGdn) unknown();
        return rule;
      }
      unknown();
    }
  }
  // Neither has the dense Llama; nor vision / dflash prefixes (no tower, no drafter yet). Glimmer is the same, plus
  // its audio prefix (no audio tower either).
  if (global.arch == Arch::kLlama && (StartsWith(base, "mtp.") || StartsWith(base, "rotation.") ||
                                      StartsWith(base, "vision.") || StartsWith(base, "dflash.")))
    unknown();
  if (global.arch == Arch::kGlimmer && (StartsWith(base, "mtp.") || StartsWith(base, "rotation.") ||
                                        StartsWith(base, "vision.") || StartsWith(base, "dflash.") ||
                                        StartsWith(base, "audio.")))
    unknown();

  if (StartsWith(base, "mtp.")) {
    // The MTP head is one full-attention decoder layer (sharded exactly like a body attention
    // layer + MLP) plus four replicated tensors and the optional replicated reduced-vocab head.
    const std::string s = base.substr(4);
    if (s == "fc" || s == "norm" || s == "pre_fc_norm_hidden" || s == "pre_fc_norm_embedding" ||
        s == "draft_head.lm_head" || s == "draft_head.vocab_ids") {
      return Replicate();
    }
    ShardRule rule;
    LayerKind kind;
    if (!LookupLayerRule(s, global, &rule, &kind) || kind == LayerKind::kGdn) unknown();
    return rule;
  }

  if (base == "lm_head") return Rows({global.vocab_size});
  if (base == "text.embed_tokens" || base == "text.final_norm") return Replicate();
  if (StartsWith(base, "vision.")) {
    ShardRule r;
    r.split = Split::kRank0Only;
    return r;
  }
  if (StartsWith(base, "dflash.")) return Replicate();  // replicated drafter (docs/tp.md 8.2)
  // quant2 rotation tensors (docs/quant2.md section 3.1, docs/container-format.md "Residual
  // rotation"). signs/mix5 define Q on the residual stream, which every rank holds in full, so they
  // replicate. Each q2ab Hadamard sign vector is indexed by the K column of the linear whose input it
  // rotates, so it splits exactly like that linear's K: one row segment of K single-element rows
  // gives rank r [r*K/world, K/world), the range RankCols gives the linear's Cols(K) rule.
  if (base == "rotation.signs" || base == "rotation.mix5" || base == "rotation.mix") return Replicate();
  if (base == "rotation.had_down_signs") return Rows({global.intermediate_size});  // mlp.down
  if (base == "rotation.had_o_signs") {
    return Rows({global.num_attention_heads * global.head_dim});  // attn.o
  }
  if (base == "rotation.had_gdn_out_signs") return Rows({global.ValueDim()});  // gdn.out_proj
  if (base == "rotation.had_o_full_signs") {
    // Gemma 4 option A (docs/gemma4-plan.md 4.4): the FULL-attention o_proj's K = heads * global_head_dim
    // (8192 on the 12B). A config that does not know global_head_dim (Qwen: 0) has no such tensor.
    if (global.global_head_dim <= 0) {
      Fail("RuleFor: 'rotation.had_o_full_signs' needs a Gemma config (global_head_dim is 0)");
    }
    return Rows({global.num_attention_heads * global.global_head_dim});  // attn.o on the full layers
  }
  unknown();
  return {};  // unreachable
}

std::vector<Range> RankRows(const ShardRule& r, int world, int rank) {
  CheckWorldRank("RankRows", world, rank);
  if (r.split != Split::kRows) Fail("RankRows: the rule is not a row (column-parallel) split");
  std::vector<Range> out;
  out.reserve(r.segments.size());
  for (const Segment& s : r.segments) {
    if (s.rows % world != 0) {
      Fail("RankRows: a segment of " + std::to_string(s.rows) + " rows does not split into " +
           std::to_string(world) + " equal parts");
    }
    const int64_t part = s.rows / world;
    out.push_back({s.begin + rank * part, part});
  }
  return out;
}

Range RankCols(const ShardRule& r, int world, int rank) {
  CheckWorldRank("RankCols", world, rank);
  if (r.split != Split::kCols) Fail("RankCols: the rule is not a column (row-parallel) split");
  if (r.k_total % world != 0) {
    Fail("RankCols: K = " + std::to_string(r.k_total) + " does not split into " +
         std::to_string(world) + " equal parts");
  }
  const int64_t part = r.k_total / world;
  return {rank * part, part};
}

std::vector<ByteRun> PlanRows(const PartShape& sh, const std::vector<Range>& rows) {
  CheckShape("PlanRows", sh);
  const int64_t N = sh.N, K = sh.K;
  std::vector<ByteRun> runs;
  for (const Range& r : rows) {
    CheckRange("PlanRows", sh, "row", r, N);
    if (IsTilePart(sh.part) && (r.begin % 16 != 0 || r.count % 16 != 0)) {
      Fail("PlanRows: " + std::string(PartName(sh.part)) + " row range [" +
           std::to_string(r.begin) + ", " + std::to_string(r.begin + r.count) +
           ") is not whole 16-row tiles");
    }
    if (sh.part == Part::kTrellisW &&
        (r.begin % kTrellisAlign != 0 || r.count % kTrellisAlign != 0)) {
      Fail("PlanRows: trellis w row range [" + std::to_string(r.begin) + ", " +
           std::to_string(r.begin + r.count) + ") is not whole 128-row blocks");
    }
    const int64_t a = r.begin, n = r.count;
    switch (sh.part) {
      case Part::kBf16:
        Append(runs, a * K * 2, n * K * 2);
        break;
      case Part::kW4Wq:  // tile-major, K/2 bytes per row: rows [a, a+n) are one byte range
        Append(runs, a * K / 2, n * K / 2);
        break;
      case Part::kW4a16Wsz:  // (t, g, r) dwords, K/g per row, tile-major
        Append(runs, a * (K / sh.group) * 4, n * (K / sh.group) * 4);
        break;
      case Part::kW8Wq:  // 16*K bytes per row tile: rows [a, a+n) are one byte range
        Append(runs, a * K, n * K);
        break;
      case Part::kW8a16Ws:  // 32 B per (tile, group): K/group * 2 bytes per row
        Append(runs, a * (K / sh.group) * 2, n * (K / sh.group) * 2);
        break;
      case Part::kMxfp8Ws:  // 16 B per (tile, 32-K group): K/32 bytes per row
        Append(runs, a * (K / 32), n * (K / 32));
        break;
      case Part::kElem:
        Append(runs, a * sh.row_bytes, n * sh.row_bytes);
        break;
      case Part::kTrellisW:  // pair rows [a/32, (a+n)/32), each (K/16) blocks: one byte range
        Append(runs, (a / 32) * (K / 16) * TrellisBlockBytes(sh),
               (n / 32) * (K / 16) * TrellisBlockBytes(sh));
        break;
    }
  }
  return runs;
}

std::vector<ByteRun> PlanCols(const PartShape& sh, Range cols) {
  CheckShape("PlanCols", sh);
  if (sh.part == Part::kElem) Fail("PlanCols: an elem part has no column axis");
  const int64_t N = sh.N, K = sh.K;
  CheckRange("PlanCols", sh, "column", cols, K);
  int64_t align = 1;
  switch (sh.part) {
    case Part::kW4Wq: align = 64; break;
    case Part::kW4a16Wsz: align = sh.group; break;
    case Part::kW8Wq: align = sh.group > 0 ? sh.group : 32; break;
    case Part::kW8a16Ws: align = sh.group; break;
    case Part::kMxfp8Ws: align = 32; break;
    case Part::kTrellisW: align = kTrellisAlign; break;
    default: break;
  }
  if (cols.begin % align != 0 || cols.count % align != 0) {
    Fail("PlanCols: " + std::string(PartName(sh.part)) + " column range [" +
         std::to_string(cols.begin) + ", " + std::to_string(cols.begin + cols.count) +
         ") is not a multiple of " + std::to_string(align));
  }
  const int64_t k0 = cols.begin, k = cols.count;
  std::vector<ByteRun> runs;
  switch (sh.part) {
    case Part::kBf16:
      for (int64_t n = 0; n < N; ++n) Append(runs, (n * K + k0) * 2, k * 2);
      break;
    case Part::kW4Wq:  // 512 B per (tile, 64-K block)
      for (int64_t t = 0; t < N / 16; ++t) {
        Append(runs, (t * (K / 64) + k0 / 64) * 512, (k / 64) * 512);
      }
      break;
    case Part::kW4a16Wsz: {  // 16 dwords per (tile, group)
      const int64_t g = sh.group;
      for (int64_t t = 0; t < N / 16; ++t) {
        Append(runs, (t * (K / g) + k0 / g) * 16 * 4, (k / g) * 16 * 4);
      }
      break;
    }
    case Part::kW8Wq:  // 512 B per (tile, 32-K block)
      for (int64_t t = 0; t < N / 16; ++t) {
        Append(runs, (t * (K / 32) + k0 / 32) * 512, (k / 32) * 512);
      }
      break;
    case Part::kW8a16Ws: {  // 32 B per (tile, group)
      const int64_t g = sh.group;
      for (int64_t t = 0; t < N / 16; ++t) {
        Append(runs, (t * (K / g) + k0 / g) * 32, (k / g) * 32);
      }
      break;
    }
    case Part::kMxfp8Ws:  // 16 B per (tile, 32-K group)
      for (int64_t t = 0; t < N / 16; ++t) {
        Append(runs, (t * (K / 32) + k0 / 32) * 16, (k / 32) * 16);
      }
      break;
    case Part::kTrellisW:  // per pair row, the k-tiles [k0/16, (k0+k)/16): N/32 runs
      for (int64_t pr = 0; pr < N / 32; ++pr) {
        Append(runs, (pr * (K / 16) + k0 / 16) * TrellisBlockBytes(sh),
               (k / 16) * TrellisBlockBytes(sh));
      }
      break;
    case Part::kElem:
      break;
  }
  return runs;
}

std::vector<uint8_t> Gather(const uint8_t* full, size_t full_bytes,
                            const std::vector<ByteRun>& runs) {
  size_t total = 0;
  for (const ByteRun& r : runs) {
    if (r.src_off > full_bytes || r.bytes > full_bytes - r.src_off) {
      throw std::out_of_range("r4dx::model::tp::Gather: run [" + std::to_string(r.src_off) + ", " +
                              std::to_string(r.src_off + r.bytes) + ") is past the " +
                              std::to_string(full_bytes) + "-byte tensor");
    }
    total += r.bytes;
  }
  std::vector<uint8_t> out(total);
  size_t o = 0;
  for (const ByteRun& r : runs) {
    std::memcpy(out.data() + o, full + r.src_off, r.bytes);
    o += r.bytes;
  }
  return out;
}

}  // namespace r4dx::model::tp
