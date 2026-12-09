"""tools/quant2/qwen4moe/oracle_queue.py -- one oracle worker per GPU over a shared (layer, K) job queue
(docs/qwen4moe-trellis425.md section 6).

    $env:HIP_VISIBLE_DEVICES='1'; python -I tools\\quant2\\qwen4moe\\oracle_queue.py --root E:\\models\\r4dx\\q4abl --tag gpu1
    $env:HIP_VISIBLE_DEVICES='0'; $env:R4DX_ALLOW_GPU0='1'; python -I ... --tag gpu0

Jobs = every (layer, K) of --layers x --Ks, layer-major. A worker claims a job with an exclusive lock file
(<root>/queue/L{ii}.K{k}.lock, holding its pid; a lock whose pid is gone is taken over), waits for the layer's
<root>/cap/hessian/L{ii}/DONE.json (merge35.py), then runs `oracle_q4.py quantize --classes experts` for it in a child
process (resumable per 32-expert chunk, so a crash costs at most one chunk) and writes L{ii}.K{k}.done. Exits when no job is
left. Expert classes only: the dense projections stay 8-bit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(r"E:\models\orcarouter\Qwen4-35B-A3B-abliterated")


def pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:
        return True


def claim(lock: Path) -> bool:
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip() or "0")
            except (OSError, ValueError):
                return False
            if pid and pid_alive(pid):
                return False
            lock.unlink(missing_ok=True)  # stale: its worker died
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--layers", default="0..39")
    ap.add_argument("--Ks", default="4,5")
    ap.add_argument("--tag", default="w")
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--cohort", type=int, default=32)
    args = ap.parse_args()
    a, b = (int(x) for x in args.layers.split(".."))
    Ks = [int(k) for k in args.Ks.split(",")]
    q = args.root / "queue"
    q.mkdir(parents=True, exist_ok=True)
    jobs = [(L, K) for L in range(a, b + 1) for K in Ks]
    failures: dict = {}
    while True:
        pending = [(L, K) for L, K in jobs if not (q / f"L{L:02d}.K{K}.done").exists()]
        if not pending:
            print(f"[oq {args.tag}] queue empty", flush=True)
            return 0
        ran = False
        for L, K in pending:
            if not (args.root / "cap" / "hessian" / f"L{L:02d}" / "DONE.json").exists():
                continue
            if failures.get((L, K), 0) >= 2:
                continue
            lock = q / f"L{L:02d}.K{K}.lock"
            if not claim(lock):
                continue
            ran = True
            t0 = time.perf_counter()
            cmd = [sys.executable, "-I", str(HERE / "oracle_q4.py"), "quantize", "--model-dir", str(args.model_dir),
                   "--classes", "experts", "--layer", str(L), "--K", str(K), "--out-dir", str(args.root / f"oracle-k{K}"),
                   "--hessian-root", str(args.root / "cap"), "--budget-seconds", "0", "--cohort", str(args.cohort)]
            print(f"[oq {args.tag}] L{L:02d} K{K} start", flush=True)
            with open(q / f"L{L:02d}.K{K}.log", "a", encoding="utf-8") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            if rc == 0:
                (q / f"L{L:02d}.K{K}.done").write_text(json.dumps({"tag": args.tag, "seconds": time.perf_counter() - t0}))
                print(f"[oq {args.tag}] L{L:02d} K{K} done in {time.perf_counter() - t0:.0f}s", flush=True)
            else:
                failures[(L, K)] = failures.get((L, K), 0) + 1
                print(f"[oq {args.tag}] L{L:02d} K{K} FAILED rc={rc} (see queue log)", flush=True)
            lock.unlink(missing_ok=True)
            break  # re-scan: lower layers first
        if not ran:
            if all(failures.get(j, 0) >= 2 for j in pending):
                print(f"[oq {args.tag}] only failed jobs left: {pending}", flush=True)
                return 1
            time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
