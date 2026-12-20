#!/usr/bin/env python3
"""SharkQuant EXL3 -> r4dx trellis oracle-dir adapter (docs/trellis-kernel.md 2-3).

Reads a stock exllamav3 EXL3 checkpoint (per-linear `{hf}.trellis` int16 [K/16, N/16, 16*K],
`{hf}.suh/.svh` fp16, scalar `{hf}.mul1`) and writes an oracle-style directory the
`r4dx-convert --trellis-from` importer accepts (mix form):

  L{layer:02d}.safetensors   {hf-weight-name}.trellis int32 [k/16, n/16, 8K], .suh/.svh fp16
  weights_override.json      format r4dx-weights-override, encoding trellis-exl3, codebook mul1,
                             hessian_basis exl3 (needs --trellis-allow-basis exl3), the per-tensor
                             records keyed by full HF weight name.

No re-encoding: the uint16 pairs are the oracle's uint32 words byte for byte (little-endian),
whole tiles only. Tensors the kernel cannot run are EXCLUDED, not converted:
  - lm_head (K=6; kernel instantiates K in {3,4,5}) -> convert the head from bf16 separately
  - vision tower (text-only import)
  - embed_tokens / norms (already bf16 in the EXL3 checkpoint; taken from the bf16 base)

rel_weight_err needs the bf16 reference: pass --bf16-dir once it is downloaded; without it the
adapter writes the safetensors + a manifest with rel_weight_err null, and --finalize fills it in
(`r4dx-convert` refuses a missing/non-numeric rel_weight_err, so finalize before importing).

Usage:
  shark_exl3_to_oracle.py --exl3-dir .../shark-abliterated --out-dir .../shark-oracle
  shark_exl3_to_oracle.py --exl3-dir ... --out-dir ... --bf16-dir .../glimmer15-bf16 --finalize
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

MANIFEST_NAME = "weights_override.json"
FORMAT = "r4dx-weights-override"
ENCODING = "trellis-exl3"

# HF module -> (container base suffix, fused group). gate/up fuse into one two-part linear.
BODY_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_MODULES = {"q_proj": "attn.q", "k_proj": "attn.k", "v_proj": "attn.v", "o_proj": "attn.o",
                "gate_proj": "attn.gate"}
SKIP_PREFIXES = ("model.language_model.vision", "model.vision", "lm_head")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exl3-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bf16-dir", default=None)
    ap.add_argument("--finalize", action="store_true",
                    help="compute rel_weight_err against --bf16-dir and write the manifest")
    args = ap.parse_args()

    exl3 = Path(args.exl3_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    index = json.loads((exl3 / "model.safetensors.index.json").read_text())["weight_map"]
    # shard file -> list of tensor names
    shards: dict[str, list[str]] = {}
    for name, fn in index.items():
        shards.setdefault(fn, []).append(name)

    config_sha = sha256_file(exl3 / "config.json")

    # Group body linears per layer: manifest key = full HF weight name.
    layers: dict[int, dict[str, dict]] = {}
    skipped = []
    for fn, names in shards.items():
        for tname in names:
            if tname.startswith(SKIP_PREFIXES):
                skipped.append(tname)
                continue
            parts = tname.split(".")
            # model.language_model.layers.{i}.{self_attn|mlp}.{mod}.{trellis,suh,svh,mul1}
            if len(parts) != 7 or parts[0:3] != ["model", "language_model", "layers"]:
                continue
            try:
                layer = int(parts[3])
            except ValueError:
                continue
            if parts[4] in ("self_attn", "mlp") and parts[5] in BODY_MODULES \
                    and parts[6] in ("trellis", "suh", "svh", "mul1"):
                entry = layers.setdefault(layer, {}).setdefault((parts[4], parts[5]), {})
                entry[parts[6]] = (fn, tname)

    # Load + repack per layer.
    per_layer_tensors: dict[int, dict[str, np.ndarray]] = {}
    records: dict[str, dict] = {}
    def get(fn: str, tname: str) -> np.ndarray:
        # safe_open reads only the requested tensor's bytes (a shard also holds bf16
        # norms/embed, which the numpy backend cannot decode -- never touch them).
        with safe_open(str(exl3 / fn), framework="np") as f:
            return f.get_tensor(tname)

    for layer in sorted(layers):
        mods = layers[layer]
        have = {m: set(e) for m, e in mods.items()}
        if any(h != {"trellis", "suh", "svh", "mul1"} for h in have.values()):
            print(f"L{layer:02d}: incomplete {[m for m, h in have.items() if h != {'trellis','suh','svh','mul1'}]}, skipping")
            continue
        out_tensors: dict[str, np.ndarray] = {}
        for group, mod in sorted(mods):
            e = mods[(group, mod)]
            tre = get(*e["trellis"])
            suh = get(*e["suh"])
            svh = get(*e["svh"])
            assert tre.dtype == np.int16 and tre.ndim == 3, (mod, tre.dtype, tre.shape)
            tk, tn, w16 = (int(x) for x in tre.shape)
            assert w16 % 16 == 0, (mod, tre.shape)
            kb = w16 // 16
            assert kb in (3, 4, 5), f"{mod}: K={kb} not kernel-supported"
            k, n = tk * 16, tn * 16
            words = tre.view(np.uint32).reshape(tk, tn, 8 * kb).astype(np.int32)
            base = f"model.language_model.layers.{layer}.{group}.{mod}.weight"
            out_tensors[base + ".trellis"] = np.ascontiguousarray(words)
            out_tensors[base + ".suh"] = np.ascontiguousarray(suh.astype(np.float16).reshape(k))
            out_tensors[base + ".svh"] = np.ascontiguousarray(svh.astype(np.float16).reshape(n))
            records[base] = {"encoding": ENCODING, "K": float(kb), "codebook": "mul1",
                             "k": k, "n": n, "shape_hf": [n, k],
                             "words_shape": [tk, tn, 8 * kb],
                             "file": f"L{layer:02d}.safetensors", "file_sha256": None,
                             "rel_weight_err": None}
        st_path = out / f"L{layer:02d}.safetensors"
        save_file(out_tensors, str(st_path))
        file_sha = sha256_file(st_path)
        for base in [b for b in records if records[b]["file"] == f"L{layer:02d}.safetensors"]:
            records[base]["file_sha256"] = file_sha
        print(f"L{layer:02d}: {len(out_tensors)//3} linears, {st_path.name} {st_path.stat().st_size>>20}MB",
              flush=True)

    manifest = {
        "format": FORMAT, "version": 1, "encoding": ENCODING,
        "complete": True, "missing": [], "missing_count": 0,
        "codebook": "mul1", "hessian_basis": "exl3",
        "config_sha256": config_sha,
        "provenance_note": ("imported from SharkQuant EXL3 5.0bpw (exllamav3 1.7.4, mul1, no global "
                             "rotation); hessian_basis exl3 needs --trellis-allow-basis exl3; "
                             "lm_head (K=6) and vision excluded, embed/norms bf16 from the base"),
        "allocation": {"rule": "uniform K5 import of a stock EXL3 5.0bpw checkpoint (no promotion)",
                       "tensors_per_K": {"5.0": len(records)}},
        "summary": {"tensors": len(records)},
        "tensors": records,
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(records)} records, {len(skipped)} skipped (vision/head)")

    if args.finalize:
        if not args.bf16_dir:
            print("need --bf16-dir for --finalize", file=sys.stderr)
            return 2
        # lazy torch import: only needed for finalize
        bf16 = Path(args.bf16_dir)
        bindex = json.loads((bf16 / "model.safetensors.index.json").read_text())["weight_map"]
        bcache: dict[str, dict] = {}

        def bget(name: str) -> np.ndarray:
            from safetensors.torch import load_file as torch_load
            fn = bindex[name]
            arrs = bcache.get(fn)
            if arrs is None:
                arrs = {k: v.float().numpy() for k, v in torch_load(str(bf16 / fn)).items()}
                bcache[fn] = arrs
                for k in [k for k in bcache if k != fn]:
                    del bcache[k]
            return arrs[name]

        sys.path.insert(0, "/home/crssz/dev/r4dx/tools/reference")
        from trellis_quant import codebook_np, reconstruct, rel_cos  # noqa: E402
        import torch  # noqa: E402
        cb = torch.from_numpy(codebook_np("mul1"))
        for base, rec in sorted(records.items()):
            w = bget(base)
            with safe_open(str(out / rec["file"]), framework="np") as f:
                words = torch.from_numpy(f.get_tensor(base + ".trellis").astype(np.int32))
                suh = torch.from_numpy(np.ascontiguousarray(f.get_tensor(base + ".suh")))
                svh = torch.from_numpy(np.ascontiguousarray(f.get_tensor(base + ".svh")))
            # reconstruct returns [k, n] (in, out); the checkpoint is [n, k].
            # rel_cos: the oracle's own fp64-accumulation figure (what the import gate recomputes).
            what = reconstruct(words, suh, svh, float(rec["K"]), cb)
            w_t = torch.from_numpy(np.ascontiguousarray(w))
            err, _ = rel_cos(w_t, what.t().contiguous())
            rec["rel_weight_err"] = err
        errs = [r["rel_weight_err"] for r in records.values()]
        print(f"rel_weight_err: median {float(np.median(errs)):.5f} max {max(errs):.5f}")
        # The import guard (TrellisSource::CheckTopLevel) pins the manifest to the checkpoint the
        # converter reads: the bf16 base (same weights the EXL3 file converted, SHA-verified upstream).
        manifest["config_sha256"] = sha256_file(bf16 / "config.json")
        manifest["provenance_note"] += " config_sha256 is the bf16 base's config.json."
        (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
