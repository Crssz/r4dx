"""KL / top-1 of tail-only dumps (tool_teacher_forced_logprobs --tail-rows R: the last R rows of every segment, fed
through DecodeStep) against a full-row reference dump (kl_report's format: <seg>.logprobs.f16 [rows, V] + <seg>.meta.json).

Row j of a tail dump is reference row first_row + j. With --use-score-mask, only rows whose reference score_mask is 1
count (the chat corpus' assistant tokens). Prints one line per segment and the row-weighted total; --out writes JSON.

  python -I tools/reference/qwen4moe/tail_kl35.py --ref-dir REF --test-dir TEST [--use-score-mask] [--out x.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(d: Path, seg: str):
    meta = json.loads((d / f"{seg}.meta.json").read_text(encoding="utf-8"))
    lp = np.memmap(d / f"{seg}.logprobs.f16", dtype=np.float16, mode="r").reshape(meta["rows"], meta["V"])
    return meta, lp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--use-score-mask", action="store_true")
    ap.add_argument("--prefix", default="", help="only segments whose name starts with this")
    ap.add_argument("--exclude-prefix", default="", help="skip segments whose name starts with this")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tokens", type=Path, default=Path(__file__).resolve().parents[1] / "kl_corpus" / "chat_qwen4.json",
                    help="score_mask source when the reference dump carries none")
    a = ap.parse_args()
    masks = {}
    if a.tokens.exists():
        for s in json.loads(a.tokens.read_text(encoding="utf-8"))["segments"]:
            if "score_mask" in s:
                masks[s["name"]] = s["score_mask"]
    segs = sorted(p.name[: -len(".meta.json")] for p in a.test_dir.glob("*.meta.json"))
    segs = [s for s in segs if s.startswith(a.prefix) and not (a.exclude_prefix and s.startswith(a.exclude_prefix))]
    out, tot_kl, tot_top1, tot_n = {}, 0.0, 0, 0
    for seg in segs:
        if not (a.ref_dir / f"{seg}.meta.json").exists():
            continue
        tm, tl = load(a.test_dir, seg)
        rm, rl = load(a.ref_dir, seg)
        r0 = int(tm.get("first_row", 0))
        rf = int(rm.get("first_row", 0))  # a tail-only reference (another --tail-rows dump of the same rows)
        if rf and rf != r0:
            raise SystemExit(f"{seg}: tail reference starts at row {rf}, test at {r0}")
        mask = rm.get("score_mask") if a.use_score_mask else None
        if a.use_score_mask and mask is None:  # a tail-only reference has no score_mask: take it from the tokens file
            mask = masks.get(seg)
        kl_sum, top1, n = 0.0, 0, 0
        for j0 in range(0, tm["rows"], 32):
            j1 = min(tm["rows"], j0 + 32)
            rows = [j for j in range(j0, j1) if mask is None or mask[r0 + j + 1 if len(mask) == rm["T"] else r0 + j]]
            if not rows:
                continue
            t = tl[rows].astype(np.float64)
            r = rl[[r0 - rf + j for j in rows]].astype(np.float64)
            pr = np.exp(r)
            kl_sum += float(np.sum(pr * (r - t), axis=1).sum())
            top1 += int(np.sum(np.argmax(r, axis=1) == np.argmax(t, axis=1)))
            n += len(rows)
        if n == 0:
            continue
        out[seg] = {"rows": n, "mean_kl": kl_sum / n, "top1_pct": 100.0 * top1 / n}
        print(f"{seg:16s} rows {n:4d}  KL {kl_sum / n:.5f}  top-1 {100.0 * top1 / n:6.2f}%")
        tot_kl += kl_sum
        tot_top1 += top1
        tot_n += n
    if tot_n:
        overall = {"rows": tot_n, "mean_kl": tot_kl / tot_n, "top1_agreement_pct": 100.0 * tot_top1 / tot_n}
        print(f"{'ALL':16s} rows {tot_n:4d}  KL {overall['mean_kl']:.5f}  top-1 {overall['top1_agreement_pct']:6.2f}%")
        if a.out:
            a.out.write_text(json.dumps({"overall": overall, "segments": out}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
