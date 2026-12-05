// Qwen4-35B vision path vs the HF goldens of tools/reference/qwen4moe/vision_golden_q4.py (docs/qwen4moe-vision.md).
//
// Fixtures (exit 77 = skip when missing):
//   R4DX_Q4_VISION_GOLDEN      default E:\models\r4dx\q4moe\vision\golden
//   R4DX_Q4_VISION_CONTAINER   default E:\models\r4dx\qwen4-35b-a3b-uncensored-mxfp8-head8-mtp-vision.r4dx (only vision.* is read)
//   R4DX_Q4_VISION_DEVICE      HIP device of the tower (default 1 when two are visible, else 0)
//
// Checks:
//   1. image preprocessing (stb decode + smart_resize + bicubic + patchify) is bit-exact to HF's pixel_values;
//   2. video: the frame indices HF sampled, the timestamps text, and PreprocessVideoFrames' pixel_values bit-exact to HF's
//      pixel_values_videos (frame pairs = HF's temporal patches); the ffmpeg decode path gives the same bytes;
//   3. BuildMropePositionIds with every video frame as an image span (grid 1, h, w) equals HF get_rope_index (+ delta);
//   4. the tower (Qwen35MoeVision over the container's vision.*) vs HF: the image, and the video encoded pair by pair
//      against HF's ONE (t, h, w) call -- rel-L2 within the bf16 band (0.12, docs/vision.md).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "image_decode.h"
#include "nlohmann/json.hpp"
#include "position_ids.h"
#include "preprocess.h"
#include "qwen35moe_vision.h"
#include "r4dx_convert/safetensors_reader.hpp"
#include "video.h"

namespace {

int g_fail = 0;
void Check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
std::string EnvOr(const char* n, const char* d) {
  const char* e = std::getenv(n);
  return e != nullptr && *e != '\0' ? e : d;
}
std::vector<uint8_t> ReadFile(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
float Bf(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
double RelL2(const uint16_t* a, const uint16_t* b, int64_t n) {
  double num = 0, den = 0;
  for (int64_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(Bf(a[i])) - Bf(b[i]);
    num += d * d;
    den += static_cast<double>(Bf(b[i])) * Bf(b[i]);
  }
  return std::sqrt(num / den);
}
int64_t FloatMismatch(const std::vector<float>& a, const float* b, int64_t n) {
  if (static_cast<int64_t>(a.size()) != n) return -1;
  int64_t bad = 0;
  for (int64_t i = 0; i < n; ++i) bad += std::memcmp(&a[static_cast<size_t>(i)], &b[i], 4) != 0;
  return bad;
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  using namespace r4dx;
  const fs::path dir = EnvOr("R4DX_Q4_VISION_GOLDEN", "E:\\models\\r4dx\\q4moe\\vision\\golden");
  const std::string container =
      EnvOr("R4DX_Q4_VISION_CONTAINER", "E:\\models\\r4dx\\qwen4-35b-a3b-uncensored-mxfp8-head8-mtp-vision.r4dx");
  if (!fs::exists(dir / "golden.safetensors") || !fs::exists(container)) {
    std::printf("SKIP: golden %s or container %s missing\n", dir.string().c_str(), container.c_str());
    return 77;
  }
  const r4dx_convert::SafetensorsReader g(r4dx_convert::Utf8ToWide((dir / "golden.safetensors").string()));
  const nlohmann::json gj = nlohmann::json::parse(ReadFile(dir / "golden.json"));
  const auto f32 = [&](const char* n) { return reinterpret_cast<const float*>(g.Data(n)); };
  const auto i64 = [&](const char* n) { return reinterpret_cast<const int64_t*>(g.Data(n)); };
  const auto bf = [&](const char* n) { return reinterpret_cast<const uint16_t*>(g.Data(n)); };
  const vision::ImageProcessorConfig icfg = vision::MakeImageProcessorConfig(0);
  const vision::VideoProcessorConfig vcfg;

  std::printf("1. image preprocessing\n");
  const std::vector<uint8_t> png = ReadFile(dir / "image.png");
  const vision::PreprocessedImages pi = vision::PreprocessImages({vision::DecodeImageBytes(png.data(), png.size())}, icfg);
  const int64_t* ig = i64("image_grid");
  Check(pi.grid_thw.at(0).t == ig[0] && pi.grid_thw.at(0).h == ig[1] && pi.grid_thw.at(0).w == ig[2], "image grid");
  Check(FloatMismatch(pi.pixel_values, f32("image_pixel_values"), g.Meta("image_pixel_values").ElemCount()) == 0,
        "image pixel_values bit-exact");

  std::printf("2. video\n");
  const double fps = gj.at("video_fps").get<double>();
  const int64_t total = gj.at("video_total_frames").get<int64_t>();
  const std::vector<int64_t> want_idx = gj.at("sampled_indices").get<std::vector<int64_t>>();
  Check(vision::SampleVideoFrameIndices(total, fps, vcfg) == want_idx, "sampled frame indices");
  const auto shape = gj.at("video_frame_shape").get<std::vector<int>>();  // H, W, 3
  const std::vector<uint8_t> raw = ReadFile(dir / "video_frames.u8");
  std::vector<vision::DecodedImage> frames;
  const size_t fb = static_cast<size_t>(shape[0]) * shape[1] * 3;
  for (size_t k = 0; k < want_idx.size(); ++k) {
    vision::DecodedImage d;
    d.height = shape[0];
    d.width = shape[1];
    d.rgb.assign(raw.begin() + static_cast<std::ptrdiff_t>(k * fb), raw.begin() + static_cast<std::ptrdiff_t>((k + 1) * fb));
    frames.push_back(std::move(d));
  }
  const vision::PreprocessedVideo pv = vision::PreprocessVideoFrames(frames, want_idx, fps, vcfg, icfg);
  const int64_t* vg = i64("video_grid");
  Check(pv.pairs == vg[0] && pv.pair_grid.h == vg[1] && pv.pair_grid.w == vg[2], "video grid (pairs, h, w)");
  const int64_t nvp = g.Meta("video_pixel_values").ElemCount();
  Check(FloatMismatch(pv.pixel_values, f32("video_pixel_values"), nvp) == 0, "video pixel_values bit-exact (frame pairs)");
  const auto want_ts = gj.at("timestamp_text").get<std::vector<std::string>>();
  bool ts_ok = want_ts.size() == pv.timestamps.size();
  for (size_t i = 0; ts_ok && i < want_ts.size(); ++i) ts_ok = vision::VideoTimestampText(pv.timestamps[i]) == want_ts[i];
  Check(ts_ok, "timestamp text (" + (want_ts.empty() ? std::string() : want_ts[0]) + " ...)");
  {
    const std::vector<uint8_t> mp4 = ReadFile(dir / "video.mp4");
    const vision::PreprocessedVideo pf = vision::DecodeAndPreprocessVideo(mp4.data(), mp4.size(), vcfg, icfg);
    Check(FloatMismatch(pf.pixel_values, f32("video_pixel_values"), nvp) == 0, "ffmpeg decode path: pixel_values bit-exact");
  }

  std::printf("3. mrope positions\n");
  {
    const int64_t n = g.Meta("rope_ids").ElemCount();
    const int64_t* mm = i64("rope_mm");
    std::vector<uint8_t> types(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) types[static_cast<size_t>(i)] = mm[i] == 0 ? vision::kMmTokenTypeText : vision::kMmTokenTypeImage;
    std::vector<vision::GridThw> grids = {{ig[0], ig[1], ig[2]}};
    for (int64_t p = 0; p < vg[0]; ++p) grids.push_back({1, vg[1], vg[2]});
    const vision::MropePositions mp = vision::BuildMropePositionIds(types, grids, 2);
    const int64_t* want = i64("rope_pos");
    bool ok = static_cast<int64_t>(mp.position_ids.size()) == 3 * n;
    for (int64_t i = 0; ok && i < 3 * n; ++i) ok = mp.position_ids[static_cast<size_t>(i)] == want[i];
    Check(ok, "position ids == HF get_rope_index (image + " + std::to_string(vg[0]) + " video frames)");
    Check(mp.mrope_position_delta == i64("rope_delta")[0], "delta " + std::to_string(mp.mrope_position_delta));
  }

  std::printf("4. tower vs HF\n");
  int visible = 0;
  if (hipGetDeviceCount(&visible) != hipSuccess || visible < 1) {
    std::printf("SKIP tower: no HIP device\n");
    return g_fail ? 1 : 0;
  }
  const int dev = std::atoi(EnvOr("R4DX_Q4_VISION_DEVICE", visible > 1 ? "1" : "0").c_str());
  auto tower = model::Qwen35MoeVision::Load(container, dev, 2048);
  {
    std::vector<uint16_t> rows;
    vision::VisionEncodeStats st;
    tower->Encode(pi.pixel_values.data(), pi.TotalPatches(), pi.grid_thw, &rows, &st);
    const int64_t n = g.Meta("image_rows").ElemCount();
    const double r = static_cast<int64_t>(rows.size()) == n ? RelL2(rows.data(), bf("image_rows"), n) : 9.0;
    std::printf("  image: %lld tokens, %.1f ms, rel-L2 %.4f\n", static_cast<long long>(st.merged_tokens), st.encode_ms, r);
    Check(r <= 0.12, "image rows rel-L2 <= 0.12");
  }
  {
    std::vector<uint16_t> rows;
    std::vector<vision::GridThw> grids(static_cast<size_t>(pv.pairs), pv.pair_grid);
    vision::VisionEncodeStats st;
    tower->Encode(pv.pixel_values.data(), pv.pairs * pv.pair_grid.PatchCount(), grids, &rows, &st);
    const int64_t n = g.Meta("video_rows").ElemCount();
    const double r = static_cast<int64_t>(rows.size()) == n ? RelL2(rows.data(), bf("video_rows"), n) : 9.0;
    std::printf("  video: %lld pairs, %lld tokens, %.1f ms, rel-L2 %.4f\n", static_cast<long long>(pv.pairs),
                static_cast<long long>(st.merged_tokens), st.encode_ms, r);
    Check(r <= 0.12, "video rows (pair by pair) vs HF one (t, h, w) call: rel-L2 <= 0.12");
  }
  std::printf(g_fail ? "FAILED (%d)\n" : "PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
