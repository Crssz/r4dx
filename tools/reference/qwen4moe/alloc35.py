"""tools/reference/qwen4moe/alloc35.py -- the 4.5 bpw routed-expert mix of Qwen4-35B-A3B (docs/qwen4moe-trellis425.md section 5).

    python -I tools\\reference\\qwen4moe\\alloc35.py --src E:\\models\\r4dx\\q4abl\\oracle-k4 --src E:\\models\\r4dx\\q4abl\\oracle-k5 \\
        --out-dir E:\\models\\r4dx\\q4abl\\mix45 [--target-bpw 4.5] [--pin 0,39]

Classes (layer, gu) and (layer, down), one KB per class, over the menu of K given by the --src dirs. Every class starts at
the lowest K; the --pin layers start at --pin-k (default the second-lowest); then classes move up one rung of the menu at a
time in order of output-referred loss reduction per byte (alloc_q4.class_stats: routing-weighted probe error of the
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
    ap.add_argument("--src", action="append", required=True, help="one oracle output per K (the menu)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-bpw", type=float, default=4.5)
    ap.add_argument("--pin", default="0,39", help="layers whose expert classes start at --pin-k")
    ap.add_argument("--pin-k", type=float, default=0.0, help="start K of the pinned layers (default: the second-lowest K)")
    args = ap.parse_args()
    srcs = {s["_K"]: s for s in (load_source(Path(p)) for p in args.src)}
    menu = sorted(srcs)
    if len(menu) < 2:
        raise SystemExit(f"[alloc35] need at least two K sources, got {menu}")
    base = srcs[menu[0]]
    if any(s.get("config_sha256") != base.get("config_sha256") for s in srcs.values()):
        raise SystemExit("[alloc35] the sources are of different checkpoints")
    arch = Qwen4MoeArch.from_config(Path(base["model_dir"]) / "config.json")
    stats = {K: {k: v for k, v in class_stats(s, "out").items() if k[1] != "p"} for K, s in srcs.items()}
    keys = sorted(stats[menu[0]])
    want = [(i, kd) for i in range(arch.n_layers) for kd in ("gu", "down")]
    missing = [k for k in want if any(k not in stats[K] for K in menu)]
    if missing:
        raise SystemExit(f"[alloc35] classes missing from a source: {missing[:6]} ({len(missing)})")
    numel = sum(stats[menu[0]][k]["numel"] for k in keys)
    budget = args.target_bpw * numel
    # the budget counts trellis code bits (K per weight): the decision's "average K"; the fp32 sign vectors add ~0.08 bpw
    bits = {k: {K: K * stats[menu[0]][k]["numel"] for K in menu} for k in keys}
    pin = {int(x) for x in args.pin.split(",") if x}
    pin_k = args.pin_k if args.pin_k else menu[1]
    if pin_k not in menu:
        raise SystemExit(f"[alloc35] --pin-k {pin_k} is not in the menu {menu}")
    ks = {k: (pin_k if k[0] in pin else menu[0]) for k in keys}
    used = sum(bits[k][ks[k]] for k in keys)
    if used > budget:
        raise SystemExit(f"[alloc35] the pinned start ({used / numel:.4f} bpw) is over the target")
    # greedy over single-rung upgrades (K -> next K of the menu), best probe-loss reduction per bit first
    log = []
    while True:
        best = None
        for k in keys:
            i = menu.index(ks[k])
            if i + 1 >= len(menu):
                continue
            nk = menu[i + 1]
            extra = bits[k][nk] - bits[k][ks[k]]
            gain = stats[ks[k]][k]["loss"] - stats[nk][k]["loss"]
            if gain <= 0 or used + extra > budget:
                continue
            if best is None or gain / extra > best[0]:
                best = (gain / extra, k, nk, extra, gain)
        if best is None:
            break
        _, k, nk, extra, gain = best
        log.append({"layer": k[0], "class": k[1], "from": ks[k], "to": nk, "gain": gain, "extra_bits": extra, "gain_per_bit": gain / extra})
        ks[k] = nk
        used += extra
    loss = sum(stats[ks[k]][k]["loss"] for k in keys)
    loss_lo = sum(stats[menu[0]][k]["loss"] for k in keys)
    loss_hi = sum(stats[menu[-1]][k]["loss"] for k in keys)
    tensors, counts = {}, {f"{K:g}": 0 for K in menu}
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
           "allocation": {"rule": "tools/reference/qwen4moe/alloc35.py: (layer, gu|down) classes, lowest-K floor, pinned layers at "
                                  "pin_k, single-rung upgrades by probe-loss reduction per bit under the routed-expert bpw target",
                          "menu": menu, "pin": sorted(pin), "pin_k": pin_k,
                          "expert_bpw_trellis": bpw, "tensors_per_K": counts, "class_K": class_K,
                          "sources": {f"{K:g}": s["_path"] for K, s in srcs.items()}},
           "summary": {"n_tensors": len(tensors), "tensors_per_K": counts, "expert_bpw": bpw},
           "tensors": tensors, "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    write_json_atomic(out / MANIFEST_NAME, man)
    write_json_atomic(out / "allocation.json", {"class_K": class_K, "expert_bpw": bpw, "loss": loss, "menu": menu,
                                                "loss_all_lo": loss_lo, "loss_all_hi": loss_hi, "promotions": log})
    lo, hi = f"K{menu[0]:g}", f"K{menu[-1]:g}"
    per = "\n".join(f"K{K:g} classes ({sum(1 for k in keys if ks[k] == K)}): "
                    f"{', '.join(f'{i}.{kd}' for (i, kd) in keys if ks[(i, kd)] == K)}" for K in menu[1:])
    text = (f"# alloc35\n\nexpert average K {bpw:.4f} (target {args.target_bpw}, menu {[f'K{K:g}' for K in menu]}); "
            f"probe loss {loss:.4g} vs all-{lo} {loss_lo:.4g} / all-{hi} {loss_hi:.4g} "
            f"({(loss_lo - loss) / max(loss_lo - loss_hi, 1e-30) * 100:.1f}% of the {lo}->{hi} gain)\n\n{per}\n")
    (out / "allocation_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[alloc35] {out / MANIFEST_NAME}: complete={man['complete']} tensors per K {counts}")
    return 0 if not miss else 2


if __name__ == "__main__":
    raise SystemExit(main())
