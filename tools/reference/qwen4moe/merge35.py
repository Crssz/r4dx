"""tools/reference/qwen4moe/merge35.py -- sum capture35.py's per-rank partials of a layer into the hessian_q4.py contract.

    python -I tools\\reference\\qwen4moe\\merge35.py --cap E:\\models\\r4dx\\q4abl\\cap --world 2 --layers 0..39 [--watch]

Per layer L, once every rank's <cap>/partial/L{ii}.r{r}.pt exists: H = (sum_r S_r) / (sum_r n_r) per expert, or the diagonal
fallback of hessian_q4.py when the routed rows are fewer than the input width; then <cap>/hessian/L{ii}/ gets the `.hess`
files, hessian.json (keys = the virtual per-expert names `...mlp.experts.{e}.{gate,up,down}_proj`), routing_counts.json,
L{ii}.probe.safetensors (the top-256 random-priority rows of the merged reservoirs) and DONE.json, and the partials are
deleted. CPU only. `--watch` polls until every listed layer is merged.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import hessian_capture as hc  # noqa: E402
from common import sha256_file  # noqa: E402
from hessian_q4 import FALLBACK_DAMP, FORMULA, PROBE_ROWS, atomic_json, expert_file, fallback_diag, layer_dir  # noqa: E402
from qwen4moe.arch import Qwen4MoeArch  # noqa: E402

MODEL_DIR = Path(r"E:\models\orcarouter\Qwen4-35B-A3B-abliterated")


def parse_layers(s: str) -> list[int]:
    if ".." in s:
        a, b = s.split("..")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def merge_layer(cap: Path, layer: int, world: int, arch: Qwen4MoeArch, model_dir: Path) -> dict:
    t0 = time.perf_counter()
    parts = [torch.load(cap / "partial" / f"L{layer:02d}.r{r}.pt", weights_only=False) for r in range(world)]
    S_gu = parts[0]["S_gu"]
    S_dn = parts[0]["S_dn"]
    for p in parts[1:]:
        S_gu += p["S_gu"]
        S_dn += p["S_dn"]
    n = sum(p["n"] for p in parts).numpy().astype(np.int64)
    t_in = sum(p["t_in"] for p in parts)
    pairs = sum(p["pairs"] for p in parts)
    sq_in = sum(p["sq_in"] for p in parts)
    sq_h = sum(p["sq_h"] for p in parts)
    E, H, I = S_gu.shape[0], S_gu.shape[1], S_dn.shape[1]
    if int(n.sum()) != pairs:
        raise RuntimeError(f"L{layer}: routed rows {int(n.sum())} != pairs {pairs}")

    out = layer_dir(cap, layer)
    out.mkdir(parents=True, exist_ok=True)
    fb_gu = fallback_diag((sq_in / t_in).float()).numpy()
    fb_dn = fallback_diag((sq_h / pairs).float()).numpy()
    files, keys, fallback = {}, {}, {"gate_up": [], "down": []}
    for e in range(E):
        for cls, S, k, fb, fb_rows in (("gu", S_gu, H, fb_gu, t_in), ("down", S_dn, I, fb_dn, pairs)):
            fname = expert_file(layer, e, cls)
            if n[e] < k:
                fallback["gate_up" if cls == "gu" else "down"].append(e)
                files[fname] = hc.write_hess_file(out / fname, fb, fb_rows)
            else:
                files[fname] = hc.write_hess_file(out / fname, (S[e] / float(n[e])).numpy(), int(n[e]))
            if cls == "gu":
                keys[arch.expert_base(layer, e, "gate_proj")] = fname
                keys[arch.expert_base(layer, e, "up_proj")] = fname
            else:
                keys[arch.expert_base(layer, e, "down_proj")] = fname
    bad = {f: s for f, s in files.items() if not (s["finite"] and s["min_diag"] > 0.0)}
    if bad:
        raise RuntimeError(f"L{layer}: non-finite or non-positive Hessian diagonals: {list(bad)[:4]}")

    # probe: the merged reservoir, top PROBE_ROWS keys per expert
    key = torch.cat([p["probe_key"] for p in parts], 1)
    xs = torch.cat([p["probe_x"] for p in parts], 1)
    P = min(PROBE_ROWS, key.shape[1])
    top = torch.topk(key, P, dim=1).indices
    probe_x = torch.gather(xs, 1, top[:, :, None].expand(-1, -1, xs.shape[2])).contiguous()
    probe_n = torch.tensor([min(int(v), P) for v in n], dtype=torch.int32)
    from safetensors.torch import save_file

    save_file({"x": probe_x, "n": probe_n}, str(out / f"L{layer:02d}.probe.safetensors"),
              metadata={"format": "r4dx-q4moe-probe", "layer": str(layer), "rows": str(P), "k": str(H)})
    share = {"gate_up": len(fallback["gate_up"]) / E, "down": len(fallback["down"]) / E}
    routing = {"layer": layer, "tokens": t_in, "top_k": arch.top_k, "pairs": pairs, "threshold": {"gate_up": H, "down": I},
               "tokens_routed": [int(v) for v in n], "fallback": fallback, "fallback_share": share,
               "experts_never_routed": [int(e) for e in np.flatnonzero(n == 0)], "min_routed": int(n.min()),
               "max_routed": int(n.max()), "median_routed": float(np.median(n)), "formula": FORMULA,
               "probe_rows": [int(v) for v in probe_n]}
    atomic_json(out / "routing_counts.json", routing)
    extra = {"tool": "tools/reference/qwen4moe/capture35.py + merge35.py", "arch": "qwen4_moe", "layer": layer,
             "model_dir": str(model_dir), "config_sha256": sha256_file(model_dir / "config.json"), "world": world,
             "semantics": "H = sum_t x_t x_t^T / rows over the tokens routed to the expert (bf16 HF reference, fused experts); "
                          "upper triangle stored; experts only (dense layers stay 8-bit)",
             "fallback": {"formula": FORMULA, "damp": FALLBACK_DAMP, "experts": fallback, "share": share},
             "accumulation": "fp32 addmm per (segment, expert) on each rank, ranks summed in fp32 on the CPU"}
    hc.write_manifest(out, files, keys, extra)
    done = {"layer": layer, "files": {f.name: sha256_file(f) for f in sorted(out.glob("*")) if f.name != "DONE.json"}}
    atomic_json(out / "DONE.json", done)
    for r in range(world):
        (cap / "partial" / f"L{layer:02d}.r{r}.pt").unlink()
    return {"layer": layer, "tokens": t_in, "fallback": {k: len(v) for k, v in fallback.items()},
            "min_routed": int(n.min()), "seconds": round(time.perf_counter() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap", type=Path, required=True)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--layers", default="0..39")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--poll", type=float, default=30.0)
    args = ap.parse_args()
    arch = Qwen4MoeArch.from_config(args.model_dir / "config.json")
    torch.set_num_threads(16)
    todo = parse_layers(args.layers)
    while True:
        left = []
        for L in todo:
            if (layer_dir(args.cap, L) / "DONE.json").exists():
                continue
            if all((args.cap / "partial" / f"L{L:02d}.r{r}.pt").exists() for r in range(args.world)):
                print(f"[merge35] {merge_layer(args.cap, L, args.world, arch, args.model_dir)}", flush=True)
            else:
                left.append(L)
        if not left or not args.watch:
            return 0 if not left else 3
        todo = left
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
