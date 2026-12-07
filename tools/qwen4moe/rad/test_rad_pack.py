"""Round-trip checks of rad_to_r4dx's packers on real tensors of a .rad (CPU only).

    python tools/qwen4moe/rad/test_rad_pack.py FILE.rad

- w8a16: unpacking wq / ws by the kernel's documented byte order gives back the .rad codes and bf16 scales.
- iqrmad: unpacking the codes gives back the .rad codes, and decoding through the layout's state formula
  ((word(c-1) << 32 | word(c)) >> 4 (7 - i)) & 0xFFFF equals rad_reader's reference decode (bit-exact, fp32).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rad_reader import RadFile, bf16_to_f32, decode, fwht_rows, mad_lut, row_bytes  # noqa: E402
from rad_to_r4dx import iqrmad_pack, iqrmad_unpack_codes, pack_w8a16, unpack_u4  # noqa: E402


def unpack_w8a16(wq, ws, N, K):
    b = wq.reshape(N // 16, K // 32, 2, 16, 2, 2, 4).transpose(0, 3, 1, 4, 5, 2, 6)  # t,r,kb,j1,j0,h,i
    q = (b.reshape(N, K).astype(np.int16) - 128).astype(np.int8)
    s = ws.view(np.float16).reshape(N // 16, K // 128, 16).transpose(0, 2, 1).reshape(N, K // 128)
    return q, s.astype(np.float32) / 4096.0


def iqrmad_decode(packed, rs, cf, N, K):
    lut = mad_lut(16, 0xB5297B, 0x2545F491).astype(np.float32)
    w = packed.view(np.uint32).reshape(N // 128, K // 128, 16, 32, 4)
    prev = np.roll(w, 1, axis=2).astype(np.uint64)                               # word(c-1), word(-1) = word(15)
    cat = (prev << np.uint64(32)) | w.astype(np.uint64)
    out = np.empty((N // 128, K // 128, 16, 8, 32, 4), np.float32)
    for i in range(8):
        st = ((cat >> np.uint64(4 * (7 - i))) & np.uint64(0xFFFF)).astype(np.int64)
        out[:, :, :, i] = lut[st]
    v = out.transpose(0, 2, 3, 1, 4, 5).reshape(N, K)                             # run, chunk, i | kb, lane, q
    v = v * rs[:, None] * np.repeat(cf, 128)[None, :]
    return fwht_rows(v, 128)


def main():
    rad = RadFile(sys.argv[1])
    ok = True
    for name in ("blk.0.ssm_inz.weight", "blk.3.attn_output.weight", "output.weight", "blk.5.ffn_down_shexp.weight"):
        e = rad.by_name[name]
        N, K = e.rows_cols
        n = min(N, 4096)
        q = np.frombuffer(rad.plane_bytes(e, 0)[:n * K], np.int8).reshape(n, K)
        s = np.frombuffer(rad.plane_bytes(e, 1)[:n * K // 128 * 2], np.uint16).reshape(n, K // 128)
        wq, ws = pack_w8a16(q, s, name)
        q2, s2 = unpack_w8a16(wq, ws, n, K)
        good = np.array_equal(q, q2) and np.array_equal(bf16_to_f32(s), s2)
        ok &= good
        print(f"w8a16  {name:34s} rows {n:5d} K {K:5d} {'OK' if good else 'MISMATCH'}")
    for name in [x.name for x in rad.entries if "_exps." in x.name][:6]:
        e = rad.by_name[name]
        if rad.encoding(e).scheme != "trellis":
            print(f"iqrmad {name:34s} skipped ({rad.encoding(e).scheme})")
            continue
        N, K = e.rows_cols
        codes = unpack_u4(np.asarray(rad.plane_bytes(e, 0)).reshape(N, row_bytes("u4", K)), K)
        packed = iqrmad_pack(codes)
        good_codes = np.array_equal(iqrmad_unpack_codes(packed, N, K), codes)
        rs = np.frombuffer(rad.plane_bytes(e, 1), np.float32)
        cf = np.frombuffer(rad.plane_bytes(e, 4), np.float32)
        mine = iqrmad_decode(packed, rs, cf, N, K)
        ref = decode(rad, e)
        good_dec = np.array_equal(mine, ref)
        ok &= good_codes and good_dec
        print(f"iqrmad {name:34s} [{N}x{K}] codes {'OK' if good_codes else 'MISMATCH'} decode "
              f"{'EXACT' if good_dec else f'DIFF max {float(np.abs(mine - ref).max()):.3e}'}")
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
