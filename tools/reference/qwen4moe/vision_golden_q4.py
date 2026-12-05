"""HF goldens for the Qwen4-35B vision path (docs/qwen4moe-vision.md): tower, video preprocessing and mrope positions.

    $env:HIP_VISIBLE_DEVICES='1'
    D:\\venvs\\r4dx-qwen4-ref\\Scripts\\python.exe -I tools\\reference\\qwen4moe\\vision_golden_q4.py --out E:\\models\\r4dx\\q4moe\\vision\\golden

Writes into --out:
  image.png, video.mp4         the synthetic inputs (shapes + text; a red ball crossing a white frame left to right)
  video_frames.u8              the sampled frames HF's video processor saw, raw rgb24 [n, H, W, 3] (+ meta in golden.json)
  golden.safetensors           image_pixel_values / image_grid / image_rows (HF tower, bf16)
                               video_pixel_values / video_grid / video_rows (one HF tower call over the whole (t, h, w) video)
                               rope_ids / rope_mm / rope_pos / rope_delta (get_rope_index of a prompt with one image + one video)
  golden.json                  sampling indices, timestamps, fps, the expanded prompt text
The model's own processor needs tiktoken; the image / video processors come from transformers with the checkpoint's
preprocessor_config.json / video_preprocessor_config.json values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from common import ShardIndex, load_module_state  # noqa: E402

MODEL = Path(r"E:\models\OpenUncensored\Qwen4-35B-A3B-Uncensored")


def make_inputs(out: Path):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 448), (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.ellipse((40, 60, 240, 260), fill=(220, 30, 30))
    d.rectangle((330, 80, 560, 300), fill=(30, 60, 200))
    d.polygon([(120, 420), (220, 300), (320, 420)], fill=(40, 170, 60))
    d.text((360, 340), "R4DX 2026", fill=(0, 0, 0))
    img.save(out / "image.png")

    # 6 s at 10 fps, 320x192: a red ball moving left -> right, a green bar at the bottom
    frames = []
    for i in range(60):
        f = Image.new("RGB", (320, 192), (255, 255, 255))
        dd = ImageDraw.Draw(f)
        x = 20 + i * 4.5
        dd.ellipse((x - 18, 70, x + 18, 106), fill=(230, 20, 20))
        dd.rectangle((0, 170, 320, 192), fill=(20, 160, 40))
        frames.append(np.asarray(f))
    import subprocess

    raw = np.stack(frames).astype(np.uint8)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x192", "-r", "10",
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv444p", "-crf", "12", str(out / "video.mp4")],
                   input=raw.tobytes(), check=True)
    return img


def decode_video_like_r4dx(path: Path):
    """The frames r4dx's ffmpeg path decodes (rgb24, no autorotate): every frame, so HF samples from identical pixels."""
    import subprocess

    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                       "stream=width,height,avg_frame_rate,nb_read_packets", "-of", "json", str(path)],
                                      capture_output=True, check=True).stdout)["streams"][0]
    w, h = int(probe["width"]), int(probe["height"])
    num, den = probe["avg_frame_rate"].split("/")
    fps = float(num) / float(den)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-noautorotate", "-i", str(path), "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return frames, fps, int(probe["nb_read_packets"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", default=str(MODEL))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = Path(a.model_dir)

    from transformers import Qwen2VLImageProcessorFast
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    from transformers.video_utils import VideoMetadata
    import transformers.models.qwen4_moe.modeling_qwen4_moe as m
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    img = make_inputs(out)
    frames, fps, total = decode_video_like_r4dx(out / "video.mp4")

    ip = Qwen2VLImageProcessorFast.from_pretrained(str(model_dir))
    vp = Qwen3VLVideoProcessor.from_pretrained(str(model_dir))
    pix_i = ip(images=[img], return_tensors="pt")
    meta = VideoMetadata(total_num_frames=total, fps=fps, width=frames.shape[2], height=frames.shape[1],
                         duration=total / fps, video_backend="pyav")
    pix_v = vp(videos=[torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()], video_metadata=[meta], do_sample_frames=True,
               cap_pixels_per_frame=True, return_metadata=True, return_tensors="pt")
    vmeta = pix_v["video_metadata"][0]
    indices = [int(i) for i in vmeta.frames_indices]
    sampled = frames[indices]
    sampled.tofile(out / "video_frames.u8")
    ts_idx = indices + ([indices[-1]] if len(indices) % 2 else [])
    stamps = [(ts_idx[i] / fps + ts_idx[i + 1] / fps) / 2 for i in range(0, len(ts_idx), 2)]

    cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
    vc = cfg.vision_config
    vc._attn_implementation = "sdpa"
    dev = torch.device(a.device)
    tower = m.Qwen4MoeVisionModel(vc).to(device=dev, dtype=torch.bfloat16).eval()
    loaded, missing, err = load_module_state(tower, ShardIndex.load(model_dir), "model.visual.")
    if not loaded:
        raise RuntimeError(f"vision weights: missing {missing[:5]} {err}")
    with torch.no_grad():
        rows_i = tower(hidden_states=pix_i["pixel_values"].to(dev, torch.float32), grid_thw=pix_i["image_grid_thw"].to(dev)).pooler_output
        rows_v = tower(hidden_states=pix_v["pixel_values_videos"].to(dev, torch.float32),
                       grid_thw=pix_v["video_grid_thw"].to(dev)).pooler_output

    # get_rope_index over: text, image, text, video (per-frame timestamp form), text -- ids are dummies except the pads
    merge = vc.spatial_merge_size
    gi = pix_i["image_grid_thw"][0].tolist()
    gv = pix_v["video_grid_thw"][0].tolist()
    n_img = gi[0] * gi[1] * gi[2] // merge**2
    per_frame = gv[1] * gv[2] // merge**2
    ids, mm = [], []

    def text(n):
        ids.extend([100 + len(ids) % 50] * n)
        mm.extend([0] * n)

    text(7)
    ids.extend([cfg.image_token_id] * n_img)
    mm.extend([1] * n_img)
    text(5)
    for _ in range(gv[0]):
        text(4)  # "<t seconds>" + vision_start, as text
        ids.extend([cfg.video_token_id] * per_frame)
        mm.extend([2] * per_frame)
        text(1)
    text(9)
    shell = types_ns(config=cfg)
    pos, delta = m.Qwen4MoeModel.get_rope_index(shell, torch.tensor([ids]), torch.tensor([mm]), image_grid_thw=pix_i["image_grid_thw"],
                                                video_grid_thw=pix_v["video_grid_thw"].clone())

    from safetensors.torch import save_file

    save_file({
        "image_pixel_values": pix_i["pixel_values"].float().contiguous(),
        "image_grid": pix_i["image_grid_thw"].to(torch.int64).contiguous(),
        "image_rows": rows_i.to(torch.bfloat16).cpu().contiguous(),
        "video_pixel_values": pix_v["pixel_values_videos"].float().contiguous(),
        "video_grid": pix_v["video_grid_thw"].to(torch.int64).contiguous(),
        "video_rows": rows_v.to(torch.bfloat16).cpu().contiguous(),
        "rope_ids": torch.tensor(ids, dtype=torch.int64),
        "rope_mm": torch.tensor(mm, dtype=torch.int64),
        "rope_pos": pos[:, 0, :].to(torch.int64).contiguous(),
        "rope_delta": delta.reshape(1).to(torch.int64),
    }, str(out / "golden.safetensors"))
    (out / "golden.json").write_text(json.dumps({
        "video_fps": fps, "video_total_frames": total, "video_frame_shape": list(frames.shape[1:]),
        "sampled_indices": indices, "timestamps": stamps, "timestamp_text": [f"<{t:.1f} seconds>" for t in stamps],
        "image_grid": gi, "video_grid": gv, "image_token_id": cfg.image_token_id, "video_token_id": cfg.video_token_id,
        "cap_pixels_per_frame": True,
    }, indent=1))
    print("image grid", gi, "rows", tuple(rows_i.shape), "| video grid", gv, "rows", tuple(rows_v.shape), "| fps", fps, "total", total,
          "| indices", indices[:6], "... n", len(indices), "| delta", int(delta.reshape(-1)[0]))
    return 0


class types_ns:  # the bare `self` get_rope_index reads (self.config.vision_config.spatial_merge_size, self.get_vision_position_ids)
    def __init__(self, config):
        import transformers.models.qwen4_moe.modeling_qwen4_moe as m

        self.config = config
        self.get_vision_position_ids = lambda *a, **k: m.Qwen4MoeModel.get_vision_position_ids(self, *a, **k)


if __name__ == "__main__":
    raise SystemExit(main())
