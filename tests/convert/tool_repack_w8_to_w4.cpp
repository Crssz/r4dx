// tool_repack_w8_to_w4: repack a muse_glimmer w8a16 r4dx container into a w4a16 (group 64)
// container, copying embed_tokens, norms, and lm_head verbatim.
//
// Usage: tool_repack_w8_to_w4 <input.r4dx> <output.r4dx> [threads=32]

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"
#include "r4dx/core/dtype.hpp"
#include "r4dx_convert/container_writer.hpp"
#include "r4dx_convert/quant_int4.hpp"
#include "r4dx_convert/quant_int8.hpp"
#include "r4dx_convert/safetensors_reader.hpp"
#include "r4dx_convert/threadpool.hpp"

namespace {

bool EndsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool StartsWith(const std::string& s, const std::string& prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

struct BodyLinear {
  std::string base;
  int N = 0;
  int K = 0;
};

// Parallel version of r4dx_convert::DequantW8a16 (exact kernel-lane indexing from quant_int8.hpp).
void DequantW8a16Parallel(const uint8_t* wq, const uint16_t* ws, int N, int K, int group,
                          int nthreads, std::vector<float>& w) {
  using namespace r4dx_convert;
  RequireDivisible(N, 16, "N", "DequantW8a16Parallel");
  RequireDivisible(K, group, "K", "DequantW8a16Parallel");
  RequireDivisible(K, 32, "K", "DequantW8a16Parallel");
  const int ntiles = N / 16;
  const int kblocks = K / 32;
  const int gpr = K / group;
  w.resize(static_cast<size_t>(N) * K);

  ParallelFor(0, ntiles, nthreads, [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; ++t) {
      for (int kb = 0; kb < kblocks; ++kb) {
        for (int lane = 0; lane < 32; ++lane) {
          const int row = static_cast<int>(t) * 16 + (lane & 15);
          float* wrow = w.data() + static_cast<size_t>(row) * K;
          for (int j = 0; j < 4; ++j) {
            const size_t b0 = W8WqByteIndex(t, kblocks, kb, lane, j, 0);
            const uint32_t bval0 = wq[b0];
            const uint32_t bval1 = wq[b0 + 1];
            const uint32_t bval2 = wq[b0 + 2];
            const uint32_t bval3 = wq[b0 + 3];
            const int k_base = 32 * kb + 16 * (j >> 1) + 8 * (j & 1) + 4 * (lane >> 4);
            const uint16_t s16 =
                ws[(static_cast<size_t>(t) * gpr + (k_base / group)) * 16 + (lane & 15)];
            const float s_use = r4dx::core::F16ToFloat(s16) * kW8A16ScaleUnbias;
            wrow[k_base + 0] = static_cast<float>(static_cast<int>(bval0) - w8a16::kCodeOffset) * s_use;
            wrow[k_base + 1] = static_cast<float>(static_cast<int>(bval1) - w8a16::kCodeOffset) * s_use;
            wrow[k_base + 2] = static_cast<float>(static_cast<int>(bval2) - w8a16::kCodeOffset) * s_use;
            wrow[k_base + 3] = static_cast<float>(static_cast<int>(bval3) - w8a16::kCodeOffset) * s_use;
          }
        }
      }
    }
  });
}

bool ShapeForBodyProj(const std::string& base, int H, int I, int Q, int KV, int& N, int& K) {
  if (EndsWith(base, ".attn.q") || EndsWith(base, ".attn.gate")) {
    N = Q;
    K = H;
    return true;
  }
  if (EndsWith(base, ".attn.k") || EndsWith(base, ".attn.v")) {
    N = KV;
    K = H;
    return true;
  }
  if (EndsWith(base, ".attn.o")) {
    N = H;
    K = Q;
    return true;
  }
  if (EndsWith(base, ".mlp.gate_up")) {
    N = 2 * I;
    K = H;
    return true;
  }
  if (EndsWith(base, ".mlp.down")) {
    N = H;
    K = I;
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: " << argv[0]
                << " <input.r4dx> <output.r4dx> [threads=32] [--lm-head-w4] [--group 64|128]\n";
      return 2;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    int nthreads = 32;
    bool lm_head_w4 = false;
    int w4_group = 64;
    for (int i = 3; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--lm-head-w4") {
        lm_head_w4 = true;
      } else if (arg == "--group" && i + 1 < argc) {
        w4_group = std::stoi(argv[++i]);
      } else if (arg[0] != '-') {
        nthreads = std::max(1, std::stoi(arg));
      } else {
        throw std::runtime_error("Unknown argument: " + arg);
      }
    }
    if (w4_group != 64 && w4_group != 128) {
      throw std::runtime_error("--group must be 64 or 128, got " + std::to_string(w4_group));
    }
    const std::string wsz_tail = (w4_group == 64) ? ".w4a16.wsz" : (".w4a16.wsz.g" + std::to_string(w4_group));

    const auto t_start = std::chrono::steady_clock::now();
    std::cout << "Opening " << in_path << " (threads=" << nthreads << ")...\n";
    r4dx_convert::SafetensorsReader reader(r4dx_convert::Utf8ToWide(in_path));
    if (!reader.HasMetadata()) {
      throw std::runtime_error("Input container has no __metadata__");
    }

    nlohmann::json meta = nlohmann::json::parse(reader.MetadataJson());
    const int w8_group = meta.at("quant").at("w8a16").at("group").get<int>();
    const auto& tc = meta.at("model_config").at("text_config");
    const int H = tc.at("hidden_size").get<int>();
    const int I = tc.at("intermediate_size").get<int>();
    const int Q = tc.at("num_attention_heads").get<int>() * tc.at("head_dim").get<int>();
    const int KV = tc.at("num_key_value_heads").get<int>() * tc.at("head_dim").get<int>();
    const int V = tc.at("vocab_size").get<int>();
    std::cout << "text_config: H=" << H << " I=" << I << " Q=" << Q << " KV=" << KV << " V=" << V
              << " w8_group=" << w8_group << " -> w4_group=" << w4_group << "\n";

    std::vector<std::string> names = reader.Names();
    std::sort(names.begin(), names.end());

    std::vector<BodyLinear> body_linears;
    std::set<std::string> skip_names;
    std::vector<std::string> verbatim_names;

    const std::string kWqTail = ".w8a16.wq";
    const std::string kWsTail = ".w8a16.ws";

    for (const auto& name : names) {
      if (StartsWith(name, "text.layers.") && EndsWith(name, kWqTail)) {
        const std::string base = name.substr(0, name.size() - kWqTail.size());
        int N = 0, K = 0;
        if (!ShapeForBodyProj(base, H, I, Q, KV, N, K)) {
          throw std::runtime_error("Unknown body linear tensor name: " + name);
        }
        const std::string ws_name = base + kWsTail;
        if (!reader.Has(ws_name)) {
          throw std::runtime_error("Missing paired scale tensor: " + ws_name);
        }
        const uint64_t expected_wq = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
        const uint64_t expected_ws =
            static_cast<uint64_t>(N) * static_cast<uint64_t>(K / w8_group) * 2u;
        if (reader.ByteSpan(name) != expected_wq) {
          throw std::runtime_error("Size mismatch for " + name + ": got " +
                                   std::to_string(reader.ByteSpan(name)) + ", expected " +
                                   std::to_string(expected_wq));
        }
        if (reader.ByteSpan(ws_name) != expected_ws) {
          throw std::runtime_error("Size mismatch for " + ws_name + ": got " +
                                   std::to_string(reader.ByteSpan(ws_name)) + ", expected " +
                                   std::to_string(expected_ws));
        }
        body_linears.push_back(BodyLinear{base, N, K});
        skip_names.insert(name);
        skip_names.insert(ws_name);
      }
    }

    const bool dequant_lm_head = reader.Has("lm_head.w8a16.wq") &&
                                 reader.Has("lm_head.w8a16.ws") &&
                                 !reader.Has("lm_head.bf16.w");
    if (dequant_lm_head) {
      const uint64_t expected_wq = static_cast<uint64_t>(V) * static_cast<uint64_t>(H);
      const uint64_t expected_ws =
          static_cast<uint64_t>(V) * static_cast<uint64_t>(H / w8_group) * 2u;
      if (reader.ByteSpan("lm_head.w8a16.wq") != expected_wq) {
        throw std::runtime_error("Size mismatch for lm_head.w8a16.wq: got " +
                                 std::to_string(reader.ByteSpan("lm_head.w8a16.wq")) +
                                 ", expected " + std::to_string(expected_wq));
      }
      if (reader.ByteSpan("lm_head.w8a16.ws") != expected_ws) {
        throw std::runtime_error("Size mismatch for lm_head.w8a16.ws: got " +
                                 std::to_string(reader.ByteSpan("lm_head.w8a16.ws")) +
                                 ", expected " + std::to_string(expected_ws));
      }
      skip_names.insert("lm_head.w8a16.wq");
      skip_names.insert("lm_head.w8a16.ws");
    }

    for (const auto& name : names) {
      if (skip_names.count(name) == 0) {
        if (StartsWith(name, "text.layers.") && EndsWith(name, kWsTail)) {
          throw std::runtime_error("Unpaired w8a16 scale tensor: " + name);
        }
        verbatim_names.push_back(name);
      }
    }

    std::cout << "Planned: " << body_linears.size() << " body linears -> w4a16(g=" << w4_group
              << "), lm_head="
              << (dequant_lm_head ? (lm_head_w4 ? "w4a16 (from w8a16)" : "bf16 (from w8a16)")
                                  : "verbatim")
              << ", " << verbatim_names.size() << " verbatim tensors\n";

    r4dx_convert::ContainerWriter writer;
    for (const auto& b : body_linears) {
      const int64_t NK = static_cast<int64_t>(b.N) * static_cast<int64_t>(b.K);
      writer.Plan(b.base + ".w4a16.wq", {NK / 2}, static_cast<uint64_t>(NK / 2));
      writer.Plan(b.base + wsz_tail, {NK / w4_group, 4},
                  static_cast<uint64_t>(NK / w4_group) * 4u);
    }
    if (dequant_lm_head) {
      const int64_t VH = static_cast<int64_t>(V) * static_cast<int64_t>(H);
      if (lm_head_w4) {
        writer.Plan("lm_head.w4a16.wq", {VH / 2}, static_cast<uint64_t>(VH / 2));
        writer.Plan("lm_head" + wsz_tail, {VH / w4_group, 4},
                    static_cast<uint64_t>(VH / w4_group) * 4u);
      } else {
        writer.Plan("lm_head.bf16.w", {V, H, 2}, static_cast<uint64_t>(VH) * 2u);
      }
    }
    for (const auto& name : verbatim_names) {
      const auto& tm = reader.Meta(name);
      writer.Plan(name, tm.shape, reader.ByteSpan(name));
    }

    // Keep meta.quant.w4a16.group at 64 (the build default) and record per-tensor groups when g != 64.
    meta["quant"]["w4a16"]["group"] = 64;
    if (w4_group != 64) {
      nlohmann::json groups_map = nlohmann::json::object();
      for (const auto& b : body_linears) groups_map[b.base] = w4_group;
      if (dequant_lm_head && lm_head_w4) groups_map["lm_head"] = w4_group;
      meta["quant"]["w4a16"]["groups"] = std::move(groups_map);
    } else if (meta["quant"]["w4a16"].contains("groups")) {
      meta["quant"]["w4a16"].erase("groups");
    }
    meta["r4dx_convert_run"]["layouts"] = "w4a16";
    meta["r4dx_convert_run"]["repacked_from"] = in_path;
    meta["r4dx_convert_run"]["w4a16"] = {{"group", w4_group}};
    if (dequant_lm_head) {
      meta["r4dx_convert_run"]["lm_head"] = lm_head_w4 ? "w4a16" : "bf16";
    }

    std::cout << "Finalizing header for " << out_path << " ("
              << (writer.PlannedDataBytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB payload)...\n";
    writer.FinalizeHeader(out_path, meta);

    // Repack body linears one at a time.
    std::vector<float> w;
    std::vector<uint8_t> q;
    std::vector<float> scale;
    std::vector<uint8_t> zero;
    for (size_t i = 0; i < body_linears.size(); ++i) {
      const auto& b = body_linears[i];
      const uint8_t* wq8 = reader.Data(b.base + kWqTail);
      const uint16_t* ws8 = reinterpret_cast<const uint16_t*>(reader.Data(b.base + kWsTail));
      DequantW8a16Parallel(wq8, ws8, b.N, b.K, w8_group, nthreads, w);
      r4dx_convert::QuantizeInt4Asymmetric(w.data(), b.N, b.K, w4_group, nthreads, q, scale, zero);
      auto wq4 = r4dx_convert::PackW4Nibbles(q, b.N, b.K, nthreads);
      auto wsz4 = r4dx_convert::PackW4A16Scales(scale, zero, b.N, b.K, w4_group);
      writer.WriteTensor(b.base + ".w4a16.wq", wq4.data(), static_cast<uint64_t>(wq4.size()) * 4u);
      writer.WriteTensor(b.base + wsz_tail, wsz4.data(),
                         static_cast<uint64_t>(wsz4.size()) * 4u);

      if ((i + 1) % 50 == 0 || i + 1 == body_linears.size()) {
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "  [" << (i + 1) << "/" << body_linears.size() << "] " << b.base << " ("
                  << b.N << "x" << b.K << ") elapsed=" << elapsed << "s\n"
                  << std::flush;
      }
    }

    if (dequant_lm_head) {
      const uint8_t* wq8 = reader.Data("lm_head.w8a16.wq");
      const uint16_t* ws8 = reinterpret_cast<const uint16_t*>(reader.Data("lm_head.w8a16.ws"));
      DequantW8a16Parallel(wq8, ws8, V, H, w8_group, nthreads, w);
      if (lm_head_w4) {
        std::cout << "Repacking lm_head.w8a16 -> lm_head.w4a16 (" << V << "x" << H << ")...\n"
                  << std::flush;
        r4dx_convert::QuantizeInt4Asymmetric(w.data(), V, H, w4_group, nthreads, q, scale, zero);
        auto wq4 = r4dx_convert::PackW4Nibbles(q, V, H, nthreads);
        auto wsz4 = r4dx_convert::PackW4A16Scales(scale, zero, V, H, w4_group);
        writer.WriteTensorChunked("lm_head.w4a16.wq",
                                  reinterpret_cast<const uint8_t*>(wq4.data()),
                                  static_cast<uint64_t>(wq4.size()) * 4u);
        writer.WriteTensor("lm_head" + wsz_tail, wsz4.data(),
                           static_cast<uint64_t>(wsz4.size()) * 4u);
      } else {
        std::cout << "Dequantizing lm_head.w8a16 -> lm_head.bf16.w (" << V << "x" << H << ")...\n"
                  << std::flush;
        std::vector<uint16_t> bf16(static_cast<size_t>(V) * static_cast<size_t>(H));
        r4dx_convert::ParallelFor(0, V, nthreads, [&](int64_t r0, int64_t r1) {
          for (int64_t r = r0; r < r1; ++r) {
            const size_t base_idx = static_cast<size_t>(r) * static_cast<size_t>(H);
            for (int k = 0; k < H; ++k) {
              bf16[base_idx + k] = r4dx::core::FloatToBf16(w[base_idx + k]);
            }
          }
        });
        writer.WriteTensorChunked("lm_head.bf16.w", reinterpret_cast<const uint8_t*>(bf16.data()),
                                  static_cast<uint64_t>(bf16.size()) * 2u);
      }
    }

    // Copy verbatim tensors (embed_tokens, norms, etc.).
    std::cout << "Copying " << verbatim_names.size() << " verbatim tensors...\n" << std::flush;
    for (const auto& name : verbatim_names) {
      writer.WriteTensorChunked(name, reader.Data(name), reader.ByteSpan(name));
    }

    writer.Finish();
    writer.Sync();
    writer.Close();

    const double total_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "Done in " << total_s << "s -> " << out_path << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
