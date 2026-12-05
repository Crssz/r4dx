// src/vision/video.h -- host-side video input for the Qwen3-VL family (Qwen4-35B, docs/qwen4moe-vision.md): the
// transformers Qwen3VLVideoProcessor + the Qwen4 processor's prompt form, as frame PAIRS the image path already handles.
//
// HF (5.26) samples `fps` frames per second of the clip (num = int(total / video_fps * fps), clamped to
// [min_frames, min(max_frames, total)], indices = linspace(0, total - 1, num).round()), resizes every sampled frame to one
// smart_resize'd size (the budget is over ALL frames: t_bar * h * w <= max_pixels, factor 32; with cap_pixels_per_frame the
// per-frame share is min(max_video_tokens * 32 * 32, longest_edge / num), floored at 1.05 * shortest_edge), pads an odd
// count with the last frame, and patchifies (t, h, w) with t = num / 2. The model's get_rope_index then splits the video
// into t grids of (1, h, w), each its own <t seconds><|vision_start|> pads <|vision_end|> run, and the tower attends per
// temporal patch -- so frame pair p is exactly an image with grid (1, h, w) whose two temporal slots are frames 2p, 2p + 1.
// That is how r4dx feeds it: PreprocessedVideo::pairs are image-shaped pieces.
//
// Decoding is ffmpeg's (R4DX_FFMPEG / R4DX_FFPROBE, else ffmpeg / ffprobe on PATH): the container's bytes go to a temp
// file, ffprobe reads the frame count and rate, ffmpeg returns only the sampled frames as rgb24.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "image_decode.h"
#include "preprocess.h"

namespace r4dx::vision {

struct VideoProcessorConfig {
  double fps = 2.0;             // frames sampled per second of video
  int64_t min_frames = 4;
  int64_t max_frames = 768;
  int64_t min_pixels = 4096;      // size.shortest_edge (video_preprocessor_config.json)
  int64_t max_pixels = 25165824;  // size.longest_edge: the budget of ALL sampled frames together
  bool cap_pixels_per_frame = true;  // qwen-vl-utils' cap (HF's announced default); false = HF 5.26's uncapped default
  int64_t max_video_tokens = 768;    // per frame, with the cap
};

// The frame indices HF samples from a `total_frames` clip recorded at `video_fps`.
std::vector<int64_t> SampleVideoFrameIndices(int64_t total_frames, double video_fps, const VideoProcessorConfig& cfg);

// Qwen3-VL's video smart_resize (the TOTAL pixel budget over num_frames rounded up to even) -> (height, width).
void VideoSmartResize(int64_t num_frames, int64_t height, int64_t width, const VideoProcessorConfig& vcfg, int64_t factor,
                      int64_t* out_height, int64_t* out_width);

struct PreprocessedVideo {
  std::vector<float> pixel_values;   // [pairs * h * w, patch_dim]: pair p's rows are [p * h * w, (p + 1) * h * w)
  int64_t patch_dim = 0;
  GridThw pair_grid;                 // (1, h, w) for every pair
  int64_t pairs = 0;
  std::vector<double> timestamps;    // per pair, seconds: the mean of its two frames' idx / video_fps ("midpoint")
  std::vector<int64_t> frame_indices;
  double video_fps = 0;
  int64_t total_frames = 0;
};

// Frames already sampled (all the same size), their source indices and the clip's frame rate.
PreprocessedVideo PreprocessVideoFrames(const std::vector<DecodedImage>& frames, const std::vector<int64_t>& indices,
                                        double video_fps, const VideoProcessorConfig& vcfg, const ImageProcessorConfig& icfg);

// ffprobe + ffmpeg over an encoded video (mp4, webm, mkv, mov, ... whatever the local ffmpeg reads). Throws
// std::runtime_error with ffmpeg's reason.
PreprocessedVideo DecodeAndPreprocessVideo(const uint8_t* data, size_t size, const VideoProcessorConfig& vcfg,
                                           const ImageProcessorConfig& icfg);

// "<0.5 seconds>": the prompt text before a pair's <|vision_start|> (Qwen4VLProcessor.replace_video_token, "%.1f").
std::string VideoTimestampText(double seconds);

}  // namespace r4dx::vision