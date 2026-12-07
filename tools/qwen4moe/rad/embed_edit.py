"""Embed a residual-writer edit (OpenUncensored's directional ablation) into a qwen4_moe container.

    python -I tools/qwen4moe/rad/embed_edit.py IN.r4dx EDIT.safetensors OUT.r4dx

EDIT.safetensors is the HF checkpoint's edit file: per edited tensor <name>.B [hidden, k] F32 and <name>.s [1] F32, the
edit being W' = W - s B B^T W on the output (hidden) dimension. r4dx applies it to block outputs at runtime
(docs/qwen4moe-edit.md), so the container's weights are copied byte for byte and only these tensors are added:

    edit.layers.<i>.mixer.basis    F32 [hidden, k]   the layer's GDN out_proj / QSA o_proj edit
    edit.layers.<i>.mixer.strength F32 [1]
    edit.layers.<i>.moe.basis      F32 [hidden, k]   routed + shared expert down_proj (must be one identical edit)
    edit.layers.<i>.moe.strength   F32 [1]

plus __metadata__.edit = {"version": 1, "source": ..., "layers": [...], "rank": k}. The header grows, so the whole data
region is rewritten (streamed) into OUT; IN is not modified. Never run while r4dx is loading a model from the same drive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

import numpy as np

PREFIX = "model.language_model.layers."
MIXER = ("linear_attn.out_proj.weight", "self_attn.o_proj.weight")
ROUTED = "mlp.experts.down_proj"
SHARED = "mlp.shared_expert.down_proj.weight"


def read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def load_edit(path: str, hidden: int, num_layers: int) -> tuple[dict[int, dict], int]:
    hdr, base = read_header(path)
    raw = {}
    with open(path, "rb") as f:
        for name, v in hdr.items():
            if name == "__metadata__":
                continue
            if v["dtype"] != "F32":
                raise SystemExit(f"{name}: dtype {v['dtype']}, expected F32")
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw[name] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(v["shape"]).copy()
    layers: dict[int, dict] = {}
    rank = 0
    for name, B in raw.items():
        if not name.endswith(".B"):
            continue
        stem = name[:-2]
        m = re.fullmatch(re.escape(PREFIX) + r"(\d+)\.(.+)", stem)
        if m is None:
            raise SystemExit(f"{stem}: not a text-layer tensor")
        li, writer = int(m.group(1)), m.group(2)
        if not 0 <= li < num_layers:
            raise SystemExit(f"{stem}: layer out of range")
        if B.ndim != 2 or B.shape[0] != hidden or not 1 <= B.shape[1] <= 4:
            raise SystemExit(f"{stem}: B shape {B.shape}, expected [{hidden}, k<=4]")
        if rank and B.shape[1] != rank:
            raise SystemExit(f"{stem}: rank {B.shape[1]} differs from {rank}")
        rank = B.shape[1]
        s = raw.get(stem + ".s")
        if s is None or s.size != 1:
            raise SystemExit(f"{stem}: missing scalar .s")
        L = layers.setdefault(li, {})
        if writer in MIXER:
            if "mixer" in L:
                raise SystemExit(f"{stem}: two mixer edits on layer {li}")
            L["mixer"] = (B, s.reshape(1))
        elif writer == ROUTED:
            L["routed"] = (B, s.reshape(1))
        elif writer == SHARED:
            L["shared"] = (B, s.reshape(1))
        else:
            raise SystemExit(f"{stem}: unsupported writer {writer!r}")
    for li, L in layers.items():
        if ("routed" in L) != ("shared" in L):
            raise SystemExit(f"layer {li}: routed and shared expert edits must both exist")
        if "routed" in L:
            (br, sr), (bs, ss) = L.pop("routed"), L.pop("shared")
            # the runtime edits the MoE output (routed sum + gated shared) once: exact only for one identical edit
            if not (np.array_equal(br, bs) and np.array_equal(sr, ss)):
                raise SystemExit(f"layer {li}: routed and shared expert edits differ")
            L["moe"] = (br, sr)
    if not layers:
        raise SystemExit("no edits found")
    return layers, rank


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("container")
    ap.add_argument("edit")
    ap.add_argument("out")
    ap.add_argument("--source", default="OpenUncensored/Qwen4-35B-A3B-Uncensored edit.safetensors")
    a = ap.parse_args()
    if os.path.abspath(a.out) == os.path.abspath(a.container):
        raise SystemExit("OUT must differ from IN")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")

    hdr, data_start = read_header(a.container)
    meta = hdr.get("__metadata__", {})
    if "edit" in meta or any(k.startswith("edit.") for k in hdr):
        raise SystemExit("the container already carries an edit")
    cfg = meta.get("model_config")
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    if not isinstance(cfg, dict):
        raise SystemExit("no __metadata__.model_config")
    cfg = cfg.get("text_config", cfg)
    if "hidden_size" not in cfg or "num_hidden_layers" not in cfg:
        raise SystemExit("__metadata__.model_config has no hidden_size / num_hidden_layers")
    hidden = int(cfg["hidden_size"])
    num_layers = int(cfg["num_hidden_layers"])
    layers, rank = load_edit(a.edit, hidden, num_layers)

    end = 0
    for k, v in hdr.items():
        if k != "__metadata__":
            end = max(end, v["data_offsets"][1])
    data_len = os.path.getsize(a.container) - data_start
    if data_len != end:
        raise SystemExit(f"data region is {data_len} bytes but the header ends at {end}")

    new: list[tuple[str, np.ndarray]] = []
    for li in sorted(layers):
        for block in ("mixer", "moe"):
            if block in layers[li]:
                B, s = layers[li][block]
                new.append((f"edit.layers.{li}.{block}.basis", np.ascontiguousarray(B, dtype="<f4")))
                new.append((f"edit.layers.{li}.{block}.strength", np.ascontiguousarray(s, dtype="<f4")))
    off = end
    for name, arr in new:
        hdr[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
        off += arr.nbytes
    with open(a.edit, "rb") as f:
        edit_sha = hashlib.sha256(f.read()).hexdigest()
    meta["edit"] = {"version": 1, "kind": "rank_output_projection", "formula": "y' = y - strength * B (B^T y)",
                    "source": a.source, "source_sha256": edit_sha, "rank": rank, "layers": sorted(layers),
                    "blocks": {str(li): sorted(layers[li]) for li in sorted(layers)}}
    hdr["__metadata__"] = meta
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)

    tmp = a.out + ".partial"
    t0 = time.time()
    chunk = 64 << 20
    with open(a.container, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(struct.pack("<Q", len(hj)))
        fo.write(hj)
        fi.seek(data_start)
        done = 0
        while done < data_len:
            buf = fi.read(min(chunk, data_len - done))
            if not buf:
                raise SystemExit("short read")
            fo.write(buf)
            done += len(buf)
            if (done // chunk) % 64 == 0:
                print(f"  {done / 2**30:.1f} / {data_len / 2**30:.1f} GiB, {time.time() - t0:.0f} s", flush=True)
        for _, arr in new:
            fo.write(arr.tobytes())
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(new)} edit tensors over {len(layers)} layers (rank {rank}), "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
