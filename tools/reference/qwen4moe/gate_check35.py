"""Adjusted trellis45 gate (docs/qwen4moe-trellis425.md section 5, 2026-12-09): the candidate and the 8-bit floor container
(same dense format, every routed expert MXFP8) are both scored against the fp32 reference; the gate is relative to the floor.

    chat KL  <= floor + 0.012      chat top-1 >= floor - 2 points      raw KL <= floor + 0.020

    python -I tools/reference/qwen4moe/gate_check35.py --test E:/models/r4dx/q4abl/gate/<container>-tp1 \
        --floor E:/models/r4dx/q4abl/gate/full-mx-stages      (both dirs hold kl32_chat.json / kl32_raw.json)
Exit 0 = PASS, 1 = FAIL, 2 = a report is missing. Writes <test>/gate35_verdict.json.
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--test", type=Path, required=True)
ap.add_argument("--floor", type=Path, required=True)
ap.add_argument("--kl-budget", type=float, default=0.012)
ap.add_argument("--top1-slack", type=float, default=2.0)
ap.add_argument("--raw-budget", type=float, default=0.020)
a = ap.parse_args()


def load(d: Path, name: str):
    p = d / name
    if not p.exists():
        print(f"[gate_check35] missing {p}")
        sys.exit(2)
    o = json.loads(p.read_text(encoding="utf-8"))["overall"]
    return o["mean_kl"], o["top1_agreement_pct"]


tc, tt = load(a.test, "kl32_chat.json")
fc, ft = load(a.floor, "kl32_chat.json")
tr, _ = load(a.test, "kl32_raw.json")
fr, _ = load(a.floor, "kl32_raw.json")
checks = {
    "chat_kl": {"value": tc, "limit": fc + a.kl_budget, "ok": tc <= fc + a.kl_budget},
    "chat_top1": {"value": tt, "limit": ft - a.top1_slack, "ok": tt >= ft - a.top1_slack},
    "raw_kl": {"value": tr, "limit": fr + a.raw_budget, "ok": tr <= fr + a.raw_budget},
}
ok = all(c["ok"] for c in checks.values())
for k, c in checks.items():
    cmp = ">=" if k == "chat_top1" else "<="
    print(f"[gate_check35] {k:9s} {c['value']:.4f} {cmp} {c['limit']:.4f}  {'PASS' if c['ok'] else 'FAIL'}")
print(f"[gate_check35] floor {a.floor.name}: chat KL {fc:.4f} top-1 {ft:.2f}%, raw KL {fr:.4f}")
print(f"[gate_check35] {'PASS' if ok else 'FAIL'}")
(a.test / "gate35_verdict.json").write_text(json.dumps({"pass": ok, "floor": str(a.floor), "checks": checks}, indent=1), "utf-8")
sys.exit(0 if ok else 1)
