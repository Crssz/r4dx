"""tools/reference/qwen4moe/alloc35.py -- the 4.5 bpw routed-expert mix of Qwen4-35B-A3B (docs/qwen4moe-trellis425.md section 5).

    python -I tools\\reference\\qwen4moe\\alloc35.py --src E:\\models\\r4dx\\q4abl\\oracle-k4 --src E:\\models\\r4dx\\q4abl\\oracle-k5 \\
        --out-dir E:\\models\\r4dx\\q4abl\\mix45 [--target-bpw 4.5] [--pin 0,39]

Classes (layer, gu) and (layer, down), one KB per class. Every class starts at K4; the --pin layers start at K5; then classes are
promoted to K5 in order of output-referred loss reduction per byte (alloc_q4.class_stats: routing-weighted probe error of the
expert output) while the routed-expert trellis bits stay <= target-bpw * expert weights. Writes weights_override.json (experts
only: the dense projections, router, shared experts and MTP stay 8-bit in the converter), allocation.json and a short report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from alloc_q4 import MANIFEST_NAME, OVERRIDE_FORMAT, class_stats, load_source, write_json_atomic  # noqa: E402
from qwen4moe.arch import Qwen4MoeArch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-bpw", type=float, default=4.5)
    ap.add_argument("--pin", default="0,39", help="layers whose expert classes are K5 from the start")
    args = ap.parse_args()
    srcs = {s["_K"]: s for s in (load_source(Path(p)) for p in args.src)}
    if sorted(srcs) != [4.0, 5.0]:
        raise SystemExit(f"[alloc35] need one K4 and one K5 source, got {sorted(srcs)}")
    base = srcs[4.0]
    if srcs[5.0].get("config_sha256") != base.get("config_sha256"):
        raise SystemExit("[alloc35] the sources are of different checkpoints")
    arch = Qwen4MoeArch.from_config(Path(base["model_dir"]) / "config.json")
    stats = {K: {k: v for k, v in class_stats(s, "out").items() if k[1] != "p"} for K, s in srcs.items()}
    keys = sorted(stats[4.0])
    want = [(i, kd) for i in range(arch.n_layers) for kd in ("gu", "down")]
    missing = [k for k in want if k not in stats[4.0] or k not in stats[5.0]]
    if missing:
        raise SystemExit(f"[alloc35] classes missing from a source: {missing[:6]} ({len(missing)})")
    numel = sum(stats[4.0][k]["numel"] for k in keys)
    budget = args.target_bpw * numel
    # the budget counts trellis code bits (K per weight): the decision's "average K 4.5"; the fp32 sign vectors add ~0.08 bpw
    bits = {k: {K: K * stats[4.0][k]["numel"] for K in (4.0, 5.0)} for k in keys}
    pin = {int(x) for x in args.pin.split(",") if x}
    ks = {k: (5.0 if k[0] in pin else 4.0) for k in keys}
    used = sum(bits[k][ks[k]] for k in keys)
    if used > budget:
        raise SystemExit(f"[alloc35] the pinned start ({used / numel:.4f} bpw) is over the target")
    cand = sorted((k for k in keys if ks[k] == 4.0),
                  key=lambda k: -(stats[4.0][k]["loss"] - stats[5.0][k]["loss"]) / (bits[k][5.0] - bits[k][4.0]))
    log = []
    for k in cand:
        extra = bits[k][5.0] - bits[k][4.0]
        gain = stats[4.0][k]["loss"] - stats[5.0][k]["loss"]
        if gain <= 0 or used + extra > budget:
            continue
        ks[k] = 5.0
        used += extra
        log.append({"layer": k[0], "class": k[1], "gain": gain, "extra_bits": extra, "gain_per_bit": gain / extra})
    loss = sum(stats[ks[k]][k]["loss"] for k in keys)
    loss4 = sum(stats[4.0][k]["loss"] for k in keys)
    loss5 = sum(stats[5.0][k]["loss"] for k in keys)
    tensors, counts = {}, {"4": 0, "5": 0}
    for k in keys:
        src = srcs[ks[k]]
        for name in stats[ks[k]][k]["names"]:
            rec = dict(src["tensors"][name])
            f = Path(rec["file"])
            rec["file"] = str(f if f.is_absolute() else Path(src["_dir"]) / f)
            tensors[name] = rec
            counts[f"{ks[k]:g}"] += 1
    expected = {b + ".weight" for i in range(arch.n_layers) for b in arch.quantized_linears(i) if ".mlp.experts." in b}
    miss = sorted(expected - set(tensors))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bpw = used / numel
    class_K = {f"{i}.{kd}": ks[(i, kd)] for i, kd in keys}
    man = {"format": OVERRIDE_FORMAT, "version": 1, "encoding": "trellis-exl3", "complete": not miss, "missing": miss[:32],
           "missing_count": len(miss), "bpw_target": args.target_bpw, "K_uniform": None,
           **{k: base.get(k) for k in ("model_dir", "config_sha256", "hessian_basis", "codebook", "hessian_manifest_sha256", "recipe")},
           "allocation": {"rule": "tools/reference/qwen4moe/alloc35.py: (layer, gu|down) classes, K4 floor, pinned layers K5, promote to "
                                  "K5 by probe-loss reduction per bit under the routed-expert bpw target", "pin": sorted(pin),
                          "expert_bpw_trellis": bpw, "tensors_per_K": counts, "class_K": class_K,
                          "sources": {f"{K:g}": s["_path"] for K, s in srcs.items()}},
           "summary": {"n_tensors": len(tensors), "tensors_per_K": counts, "expert_bpw": bpw},
           "tensors": tensors, "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    write_json_atomic(out / MANIFEST_NAME, man)
    write_json_atomic(out / "allocation.json", {"class_K": class_K, "expert_bpw": bpw, "loss": loss, "loss_all_k4": loss4,
                                                "loss_all_k5": loss5, "promotions": log})
    k5 = [f"{i}.{kd}" for (i, kd) in keys if ks[(i, kd)] == 5.0]
    text = (f"# alloc35\n\nexpert average K {bpw:.4f} (target {args.target_bpw}); "
            f"probe loss {loss:.4g} vs all-K4 {loss4:.4g} / all-K5 {loss5:.4g} "
            f"({(loss4 - loss) / max(loss4 - loss5, 1e-30) * 100:.1f}% of the K4->K5 gain)\n\nK5 classes ({len(k5)}): {', '.join(k5)}\n")
    (out / "allocation_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[alloc35] {out / MANIFEST_NAME}: complete={man['complete']} tensors per K {counts}")
    return 0 if not miss else 2


if __name__ == "__main__":
    raise SystemExit(main())
