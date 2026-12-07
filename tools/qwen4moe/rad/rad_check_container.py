"""Check a container written by rad_to_r4dx.py against its .rad: decode sampled w8a16 / iqrmad / bf16 tensors
from the CONTAINER's bytes (independently of the packers' forward code) and compare with rad_reader.decode.

  python tools/qwen4moe/rad/rad_check_container.py X.rad X.r4dx --config config.json [--samples 40]
"""
import argparse
import json
import os
import random
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rad_reader import RadFile, decode, fwht_rows, mad_lut, bf16_to_f32  # noqa: E402
import rad_to_r4dx as R  # noqa: E402


class Container:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.base = 8 + n

    def raw(self, name):
        b, e = self.h[name]["data_offsets"]
        self.f.seek(self.base + b)
        return np.frombuffer(self.f.read(e - b), np.uint8)


def w8_dense(c, base, N, K, rotated):
    wq = c.raw(base + ".w8a16.wq").reshape(N // 16, K // 32, 2, 16, 2, 2, 4)  # t, kb, h, r, j1, j0, i
    q = wq.transpose(0, 3, 1, 4, 5, 2, 6).reshape(N, K).astype(np.int16) - 128
    s = c.raw(base + ".w8a16.ws").view(np.float16).reshape(N // 16, K // 128, 16).transpose(0, 2, 1).reshape(N, K // 128)
    w = q.astype(np.float32).reshape(N, K // 128, 128) * (s.astype(np.float32) / 4096.0)[:, :, None]
    w = w.reshape(N, K)
    return fwht_rows(w, 128) if rotated else w


LUT = mad_lut(R.IQR_L, R.MAD_A, R.MAD_B).astype(np.float32)


def iqrmad_dense(c, base, N, K):
    w = c.raw(base + ".iqrmad.codes").view(np.uint32).reshape(N // 128, K // 128, 16, 32, 4)  # run, kb, ch, l, q
    prev = np.roll(w, 1, axis=2)
    pair = (prev.astype(np.uint64) << np.uint64(32)) | w.astype(np.uint64)
    sh = (4 * (7 - np.arange(8, dtype=np.uint64))).reshape(1, 1, 1, 8, 1, 1)
    st = ((pair[:, :, :, None] >> sh) & np.uint64(0xFFFF)).astype(np.int64)        # run, kb, ch, i, l, q
    v = LUT[st].transpose(0, 2, 3, 1, 4, 5).reshape(N, K)
    rs = c.raw(base + ".iqrmad.rs").view(np.float32)
    cf = c.raw(base + ".iqrmad.cf").view(np.float32)
    v = v * rs[:, None] * np.repeat(cf, 128)[None, :]
    return fwht_rows(v, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rad")
    ap.add_argument("container")
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rad = RadFile(a.rad)
    tc = json.load(open(a.config))
    tc = tc.get("text_config", tc)
    recs = []

    class Rec(R.Converter):
        def add_w8(self, rad_name, base, row0=0, nrows=None, rotated=True):
            recs.append(("w8", rad_name, base, row0, nrows, rotated))
            super().add_w8(rad_name, base, row0, nrows, rotated)

        def add_iqrmad(self, rad_name, base):
            recs.append(("mad", rad_name, base, 0, None, True))
            super().add_iqrmad(rad_name, base)

        def add_bf16(self, rad_name, out, row0=0, nrows=None, shape=None):
            if out.endswith(".bf16.w"):
                recs.append(("bf16", rad_name, out, row0, nrows, False))
            super().add_bf16(rad_name, out, row0, nrows, shape)

    conv = Rec(rad, tc["num_hidden_layers"], True)
    conv.plan(tc)
    c = Container(a.container)
    names = {j.name for j in conv.jobs}
    missing = names ^ set(k for k in c.h if k != "__metadata__")
    if missing:
        raise SystemExit(f"container / plan tensor sets differ: {sorted(missing)[:10]}")

    rng = random.Random(a.seed)
    by_kind = {}
    for r in recs:
        by_kind.setdefault(r[0], []).append(r)
    pick = []
    for kind, lst in by_kind.items():
        pick += rng.sample(lst, min(len(lst), a.samples))
    worst = 0.0
    for kind, rad_name, base, row0, nrows, rotated in pick:
        ent = rad.by_name[rad_name]
        rows, K = ent.rows_cols
        n = rows - row0 if nrows is None else nrows
        ref = decode(rad, ent, row0, n).astype(np.float32)
        if kind == "w8":
            got = w8_dense(c, base, n, K, rotated)
        elif kind == "mad":
            got = iqrmad_dense(c, base, n, K)
        else:
            got = bf16_to_f32(c.raw(base).view(np.uint16)).reshape(n, K)
        err = float(np.abs(got - ref).max())
        scale = float(np.abs(ref).max()) or 1.0
        rel = err / scale
        worst = max(worst, rel)
        flag = "EXACT" if err == 0 else f"maxabs {err:.3g} rel {rel:.2e}"
        print(f"{kind:4s} {base:60s} [{n}, {K}] {flag}")
    print(f"checked {len(pick)} tensors ({', '.join(f'{k} {len(v)}' for k, v in by_kind.items())}); worst rel {worst:.2e}")
    if worst > 1e-5:
        raise SystemExit("FAIL")
    print("OK")


if __name__ == "__main__":
    main()
