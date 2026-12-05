# Qwen4-35B vision: images and video (2026-12-05)

`qwen4_moe` (Qwen4-35B-A3B, the launcher model) takes images and videos through the OpenAI chat API, at `--tp 1` and
`--tp 2`, with plain decode, MTP and the DFlash2 drafter. Text-only behavior is bit-identical to before.

## Container

`r4dx-convert --vision on` now works for `qwen4_moe`: the 333 `model.visual.*` tensors are stored as `vision.*` bf16
(0.83 GiB), the same way as for `qwen3_5_moe`.

```
r4dx-convert --input E:\models\OpenUncensored\Qwen4-35B-A3B-Uncensored ^
  --output E:\models\r4dx\qwen4-35b-a3b-uncensored-mxfp8-head8-mtp-vision.r4dx ^
  --layouts mxfp8 --no-bf16 --lm-head mxfp8 --mtp on --vision on ^
  --ngram-sidecar E:\models\r4dx\qwen4-35b-a3b-uncensored.r4dx-ngram --threads 24
```

The result is 43394 tensors, 38.95 GB, and the conversion takes 238 s. `--vision auto` (the default) loads the tower
whenever the container has one, `--vision off` skips it, and `--vision on` refuses a container without one.

## Tower

The Qwen4 tower is Qwen3.5's (`src/vision`): depth 27, hidden 1152, patch 16, temporal patch 2, a 2×2 merger, out
hidden 2048, no deepstack. `Qwen35MoeVision` loads it unchanged, on the last stage's device. `R4DX_Q4_VISION_DEVICE`
moves it. Under `--tp 2`, only rank 0 loads the tower (HIP device 1). Its merged rows come back as host rows, and both
ranks splice them into their embedding chunk, which is a host gather.

## Text side: 3-axis M-RoPE in QSA

`rope_parameters` has `mrope_interleaved`, `mrope_section [11, 11, 10]`, and a rotary dim of 64 (32 pairs). As in HF
`Qwen4MoeTextRotaryEmbedding.recomposition_frequencies`, each rotation pair i takes one of three positions:
- the H position when `i % 3 == 1` and `i < 33`;
- the W position when `i % 3 == 2` and `i < 30`;
- the T position otherwise.

`qsa_device.h` `MropeAxisPos` / `RopeRowInPlace3` implement that rule. Text tokens have `t == h == w`, so the rule
reduces to the old 1-D rope bit for bit.

Where the positions come from:
- **Per row.** `Q4QsaPrepArgs::rope3` (int32 `[T][3]`) is uploaded right after `positions` in the same pinned/device
  buffer and copy. The stage always fills it: plain positions for text, explicit rows after an image. Graph pointers
  stay stable.
- **Compressed indexer keys.** HF ropes each block key at its group's first token ("Retain group-start M-RoPE"). The
  prep kernel records every cache slot's `(t, h, w)` in a per-layer `rope_table_` (`[max_ctx][3]` int32, 3 MB per QSA
  layer), and `BlockKeyKernel` reads slot `b * ratio`.
- **MTP.** `MtpPrimeKv` takes the primed rows' rope rows. `MtpDraft` ropes the drafts at position + delta.
- **DFlash2.** `DflashDraft::SetRopeDelta`, as for Ornith.

`Qwen4MoeModel` mirrors `Qwen35MoeModel`'s state machine:
- `PrefillMultimodal` builds the block's rows with `vision::BuildMropePositionIds` (HF `get_rope_index`) and splices the
  image rows into the embedding chunk (`SpliceImageRows`).
- After the block, every later token ropes at `index + delta` on all three axes. That covers decode, verify windows, and
  later turns.
- `mrope_active_` and `mrope_delta_` survive `SaveCheckpoint` / `RestoreCheckpoint`. `Reset` clears them.

## Video

HF's Qwen4 processor (`processing_qwen4.py`) with `Qwen3VLVideoProcessor`:
- **Frame sampling.** `num = int(total / video_fps * 2)`, clamped to `[4, min(768, total)]`. The frame indices are
  `linspace(0, total - 1, num).round()`.
- **Resize.** One smart_resize for all frames. The pixel budget (`longest_edge` 25165824) covers all frames together,
  with factor 32. With `cap_pixels_per_frame` (qwen-vl-utils' rule, which r4dx uses), each frame is capped at 768
  tokens. An odd frame count is padded with the last frame.
- **Prompt.** The template emits `<|vision_start|><|video_pad|><|vision_end|>`. The pad (only the pad) becomes, per frame
  pair, `<t seconds><|vision_start|>` + pads + `<|vision_end|>`. t is the midpoint of the pair's two `idx / fps`
  timestamps, printed with `%.1f`.
- **Positions and tower.** `get_rope_index` splits the video's grid into t grids of `(1, h, w)`, and the tower attends
  per temporal patch. So frame pair p is exactly an image with grid `(1, h, w)` whose two temporal slots hold frames 2p
  and 2p + 1.

That is how r4dx feeds a video. `src/vision/video.{h,cpp}`:
- decodes with ffmpeg, via `R4DX_FFMPEG` / `R4DX_FFPROBE`, else from PATH;
- writes the clip to a temp file;
- counts frames with `ffprobe -count_packets`;
- extracts only the sampled frames as rgb24 with `select=eq(n,…)` and `-noautorotate`;
- preprocesses with the image path's resampler and the frame-pair patchify (`PatchifyPairInto`).

The server sends one image-shaped span per pair, under the video placeholder id, after the pair's timestamp text.
`Qwen4MoeModel::PrefillMultimodal` accepts spans of either placeholder id.

Server request shape:

```json
{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}
```

`input_video` and `video` are also accepted. The payload must be a `data:video/*` URI of at most 256 MiB of base64.
Each video counts once against the per-request visual-part cap of 8.

## Validation

`test_q4moe_vision` compares against the goldens of `tools/reference/qwen4moe/vision_golden_q4.py` (HF 5.26 in
`D:\venvs\r4dx-qwen4-ref`):

| check | result |
|---|---|
| image pixel_values (stb + smart_resize + bicubic + patchify) | bit-exact |
| video frame indices, timestamp text | equal |
| video pixel_values, from given frames and through the ffmpeg path | bit-exact |
| position ids for image + 6 video frames (HF `get_rope_index`) | equal, delta -560 |
| tower, image (280 tokens) vs HF | rel-L2 0.071 (bf16 band 0.12) |
| tower, video pair by pair vs HF's one `(t, h, w)` call | rel-L2 0.064 |

There is no full bf16 HF model on this machine: the n-gram table alone is 41 GB. End to end was therefore checked through
the server, greedy, on synthetic inputs (`E:\models\r4dx\q4moe\vision\`):

**Image** (red circle, blue square, green triangle, the text "R4DX 2026"). The model names every shape with its color and
quadrant, and reads the text.

**Video** (a red ball crossing a white frame).
- Answer: "the red circle moves from left to right".
- 20 s clip, 4620 prompt tokens, the ball turns blue at 10 s. Answer: "At approximately 10 seconds into the video, the
  circle changes color from red to blue". This holds under TP2 (2048-row overlap chunks) and under TP1 (pipelined
  two-stage).

**Equivalences.**
- DFlash output is identical to plain decode on the image, video and text prompts.
- A second turn after an image gives the same answer through prefix reuse (text tail at index + delta) as through a fresh
  re-prefill.

**MTP acceptance** (`--tp 1 --mtp 3`): image 70.6%, video 53.6%, long video 65.7%, text 59.2%.

**Text regression check.**
- TP2 prefill logits fnv are unchanged: 8k `1a694a52899522e5`, 32k `b6fc6685468259f2`.
- 32k TTFT is 5.66 s.
- DFlash acceptance is unchanged on the 5-prompt set.
