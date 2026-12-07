"""Reader for Radiance .rad containers (format version 2) and reference decoders for the encodings the
StillDeadcode qwen4-35b-a3b-iqr-v4 files use.

Layout source: machddev/radiance-r9700-qwen4 (Apache-2.0) abi/rad_format.h, abi/rad_encoding.h, abi/rad_types.h;
the trellis decode is libquant/lq_grid.cpp grid_tcq_decode + tcq_lut_mad. Read-only, numpy memmap.

Decoders return float32 [rows, cols] of the LOGICAL weight (transform undone), for validation against a bf16
checkpoint. The r4dx converter (rad_to_r4dx.py) does not use them on the hot path: it relayouts the codes.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

RAD_MAGIC = 0x31444152
RAD_FORMAT_VER = 2

DT_NAME = {1: "f32", 2: "f16", 3: "bf16", 4: "fp8_e4m3", 5: "fp8_e5m2", 8: "i8", 9: "u8", 10: "i16", 11: "i32",
           12: "i64", 13: "u32", 14: "bool", 16: "i4", 17: "i2", 18: "fp4_e2m1", 19: "u4", 20: "u2", 21: "e8m0",
           22: "u1", 23: "i3", 24: "u3", 25: "i5", 26: "u5", 27: "i6", 28: "u6", 29: "i7", 30: "u7", 31: "u9",
           32: "u10", 33: "u11", 34: "u12", 35: "fp6_e2m3", 36: "fp6_e3m2", 37: "u16", 38: "i4r", 39: "i6r"}
DT_BITS = {"f32": 32, "f16": 16, "bf16": 16, "fp8_e4m3": 8, "fp8_e5m2": 8, "i8": 8, "u8": 8, "i16": 16, "i32": 32,
           "i64": 64, "u32": 32, "bool": 8, "i4": 4, "i2": 2, "fp4_e2m1": 4, "u4": 4, "u2": 2, "e8m0": 8, "u1": 1,
           "i3": 3, "u3": 3, "i5": 5, "u5": 5, "i6": 6, "u6": 6, "i7": 7, "u7": 7, "u9": 9, "u10": 10, "u11": 11,
           "u12": 12, "fp6_e2m3": 6, "fp6_e3m2": 6, "u16": 16, "i4r": 8, "i6r": 8}

_HDR = struct.Struct("<IIQ5Q16Q2Q6Q")
_KV = struct.Struct("<QII8s")
_ENTRY = struct.Struct("<3QII6q3iI3Q2Q")
_PLANE = struct.Struct("<QQ")
_ENCPLANE = struct.Struct("<24sII2q2q")
_ENC_HEAD = struct.Struct("<24s24sii")
_ENC_SIZE = _ENC_HEAD.size + 8 * _ENCPLANE.size


def _cstr(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode("utf-8", "replace")


@dataclass
class EncPlane:
    role: str
    dtype: str
    table: bool
    block: tuple
    extent: tuple


@dataclass
class Encoding:
    scheme: str
    transform: str
    planes: list

    def plane(self, role):
        for i, p in enumerate(self.planes):
            if p.role == role:
                return i, p
        return -1, None

    def describe(self) -> str:
        ps = []
        for p in self.planes:
            ps.append(f"{p.role}={p.dtype}" + (f"{{{p.extent[0]}x{p.extent[1]}}}" if p.table
                                               else f"[{p.block[0]}x{p.block[1]}]"))
            if p.table and p.role == "trellis":
                ps[-1] += f"(rows={p.block[0]},rb={p.block[1]})"
        return f"{self.scheme}:{','.join(ps)}" + (f"/{self.transform}" if self.transform else "")


@dataclass
class Entry:
    name: str
    quantizer: str
    options: str
    enc: int
    shape: tuple
    layer: int
    expert: int
    slot: int
    planes: list = field(default_factory=list)  # [(offset, bytes)]
    offset: int = 0
    nbytes: int = 0

    @property
    def rows_cols(self):
        if len(self.shape) == 1:
            return 1, self.shape[0]
        r = 1
        for d in self.shape[:-1]:
            r *= d
        return r, self.shape[-1]


def row_bytes(dtype: str, cols: int) -> int:
    return (cols * DT_BITS[dtype] + 7) // 8


def plane_dims(p: EncPlane, rows: int, cols: int):
    if p.table:
        return p.extent[0], p.extent[1]
    br = p.block[0] if p.block[0] > 0 else rows
    bc = p.block[1] if p.block[1] > 0 else cols
    return (rows + br - 1) // br, (cols + bc - 1) // bc


class RadFile:
    def __init__(self, path: str):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        h = _HDR.unpack(bytes(self.mm[:_HDR.size]))
        self.magic, self.version, self.file_bytes = h[0], h[1], h[2]
        if self.magic != RAD_MAGIC or self.version != RAD_FORMAT_VER:
            raise ValueError(f"{path}: not a .rad v{RAD_FORMAT_VER} (magic {self.magic:#x} version {self.version})")
        self._arch, self._model, self._quant, self._recipe, self._created = h[3:8]
        (self.str_off, self.str_bytes, self.meta_off, self.meta_count, self.dir_off, self.dir_count,
         self.plane_off, self.plane_count, self.enc_off, self.enc_count, self.vocab_off, self.vocab_bytes,
         self.prof_off, self.prof_count, self.data_off, self.data_bytes) = h[8:24]
        self.aux_vocab_off, self.aux_vocab_bytes = h[24:26]
        self.strs = bytes(self.mm[self.str_off:self.str_off + self.str_bytes])
        self.encodings = self._read_encodings()
        self.entries = self._read_entries()
        self.by_name = {e.name: e for e in self.entries}

    # ---- strings / meta
    def s(self, off: int) -> str:
        if off == 0:
            return ""
        end = self.strs.index(b"\0", off)
        return self.strs[off:end].decode("utf-8", "replace")

    @property
    def arch(self):
        return self.s(self._arch)

    @property
    def recipe(self):
        return self.s(self._recipe)

    @property
    def created_by(self):
        return self.s(self._created)

    @property
    def model_name(self):
        return self.s(self._model)

    def meta(self) -> dict:
        out = {}
        raw = bytes(self.mm[self.meta_off:self.meta_off + self.meta_count * _KV.size])
        for i in range(self.meta_count):
            k, t, _p, v = _KV.unpack_from(raw, i * _KV.size)
            key = self.s(k)
            if t == 2:
                out[key] = self.s(struct.unpack("<Q", v)[0])
            elif t in (4, 100):
                out[key] = struct.unpack("<d", v)[0]
            else:
                out[key] = struct.unpack("<q", v)[0]
        return out

    def _read_encodings(self):
        raw = bytes(self.mm[self.enc_off:self.enc_off + self.enc_count * _ENC_SIZE])
        encs = []
        for i in range(self.enc_count):
            base = i * _ENC_SIZE
            scheme, transform, n, _r = _ENC_HEAD.unpack_from(raw, base)
            planes = []
            for j in range(n):
                role, dt, kind, b0, b1, e0, e1 = _ENCPLANE.unpack_from(raw, base + _ENC_HEAD.size + j * _ENCPLANE.size)
                planes.append(EncPlane(_cstr(role), DT_NAME.get(dt, f"dt{dt}"), bool(kind), (b0, b1), (e0, e1)))
            encs.append(Encoding(_cstr(scheme), _cstr(transform), planes))
        return encs

    def _read_entries(self):
        raw = bytes(self.mm[self.dir_off:self.dir_off + self.dir_count * _ENTRY.size])
        praw = bytes(self.mm[self.plane_off:self.plane_off + self.plane_count * _PLANE.size])
        out = []
        for i in range(self.dir_count):
            v = _ENTRY.unpack_from(raw, i * _ENTRY.size)
            rank = v[4]
            e = Entry(self.s(v[0]), self.s(v[1]), self.s(v[2]), v[3], tuple(v[5:5 + rank]), v[11], v[12], v[13])
            n_planes, plane_first = v[14], v[15]
            e.offset, e.nbytes = v[16], v[17]
            e.planes = [_PLANE.unpack_from(praw, (plane_first + j) * _PLANE.size) for j in range(n_planes)]
            out.append(e)
        return out

    def encoding(self, e: Entry) -> Encoding:
        return self.encodings[e.enc]

    def plane_bytes(self, e: Entry, idx: int) -> np.ndarray:
        off, n = e.planes[idx]
        return self.mm[off:off + n]

    def plane_array(self, e: Entry, role: str):
        """The plane as a 2-D numpy array of its element dtype where that is a byte multiple, else raw rows."""
        enc = self.encoding(e)
        i, p = enc.plane(role)
        if p is None:
            return None, None
        rows, cols = e.rows_cols
        pr, pc = plane_dims(p, rows, cols)
        raw = self.plane_bytes(e, i)
        rb = row_bytes(p.dtype, pc)
        assert raw.size == pr * rb, (e.name, role, raw.size, pr, rb)
        npdt = {"f32": np.float32, "f16": np.float16, "i8": np.int8, "u8": np.uint8, "u32": np.uint32,
                "i32": np.int32, "bf16": np.uint16, "u16": np.uint16}.get(p.dtype)
        if npdt is not None:
            return np.frombuffer(raw, dtype=npdt).reshape(pr, pc), p
        return raw.reshape(pr, rb), p


# ---- element helpers --------------------------------------------------------------------------------------------

def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


_FP8_E4M3 = None


def fp8_e4m3_lut() -> np.ndarray:
    global _FP8_E4M3
    if _FP8_E4M3 is None:
        t = np.zeros(256, np.float32)
        for b in range(256):
            s = -1.0 if b & 0x80 else 1.0
            e = (b >> 3) & 0xF
            m = b & 7
            if e == 15 and m == 7:
                t[b] = np.nan
            elif e == 0:
                t[b] = s * (m / 8.0) * 2.0 ** -6
            else:
                t[b] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
        _FP8_E4M3 = t
    return _FP8_E4M3


FP4_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def unpack_bits(rows_u8: np.ndarray, bits: int, cols: int) -> np.ndarray:
    """[rows, row_bytes] packed lowest-bits-first -> [rows, cols] uint32 codes."""
    if bits == 8:
        return rows_u8[:, :cols].astype(np.uint32)
    if bits == 4:
        lo = rows_u8 & 0xF
        hi = rows_u8 >> 4
        out = np.empty((rows_u8.shape[0], rows_u8.shape[1] * 2), np.uint32)
        out[:, 0::2] = lo
        out[:, 1::2] = hi
        return out[:, :cols]
    if bits == 2:
        out = np.empty((rows_u8.shape[0], rows_u8.shape[1] * 4), np.uint32)
        for i in range(4):
            out[:, i::4] = (rows_u8 >> (2 * i)) & 3
        return out[:, :cols]
    # generic
    bitsarr = np.unpackbits(rows_u8, axis=1, bitorder="little")[:, :cols * bits].reshape(rows_u8.shape[0], cols, bits)
    w = (1 << np.arange(bits, dtype=np.uint32))
    return (bitsarr.astype(np.uint32) * w).sum(axis=2).astype(np.uint32)


def fwht_rows(x: np.ndarray, n: int) -> np.ndarray:
    """Unnormalised Sylvester Hadamard over each n-wide column group of each row (in place on a copy)."""
    r, c = x.shape
    y = x.reshape(r, c // n, n).astype(np.float32, copy=True)
    h = 1
    while h < n:
        y = y.reshape(r, c // n, n // (2 * h), 2, h)
        a = y[:, :, :, 0, :].copy()
        b = y[:, :, :, 1, :]
        y[:, :, :, 0, :] = a + b
        y[:, :, :, 1, :] = a - b
        h *= 2
    return y.reshape(r, c)


def mad_lut(L: int, a: int, b: int) -> np.ndarray:
    st = np.arange(1 << L, dtype=np.uint64)
    h = ((st & 0xFFFFFF) * (a & 0xFFFFFF) + b) & 0xFFFFFFFF
    h = h & 0x3F3F3F3F
    v = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)
    return (v.astype(np.int64) - 126).astype(np.int8)


# ---- decoders ---------------------------------------------------------------------------------------------------

def decode(rad: RadFile, e: Entry, row0: int = 0, nrows: int | None = None) -> np.ndarray:
    """Logical float32 rows [row0, row0 + nrows) of entry `e`."""
    enc = rad.encoding(e)
    rows, cols = e.rows_cols
    if nrows is None:
        nrows = rows - row0
    if enc.scheme == "plain":
        p = enc.planes[0]
        raw = rad.plane_bytes(e, 0)
        rb = row_bytes(p.dtype, cols)
        part = raw[row0 * rb:(row0 + nrows) * rb]
        if p.dtype == "bf16":
            return bf16_to_f32(np.frombuffer(part, np.uint16).reshape(nrows, cols))
        if p.dtype == "f32":
            return np.frombuffer(part, np.float32).reshape(nrows, cols).copy()
        if p.dtype == "f16":
            return np.frombuffer(part, np.float16).reshape(nrows, cols).astype(np.float32)
        raise NotImplementedError(f"plain {p.dtype}")
    if enc.scheme == "affine":
        return _decode_affine(rad, e, enc, row0, nrows)
    if enc.scheme == "trellis":
        return _decode_trellis(rad, e, enc, row0, nrows)
    raise NotImplementedError(f"{e.name}: scheme {enc.scheme}")


def _scale_rows(rad, e, enc, role, row0, nrows, cols):
    arr, p = rad.plane_array(e, role)
    if arr is None:
        return None
    br = p.block[0] if p.block[0] > 0 else e.rows_cols[0]
    bc = p.block[1] if p.block[1] > 0 else cols
    if p.dtype == "bf16":
        s = bf16_to_f32(arr)
    elif p.dtype == "fp8_e4m3":
        s = fp8_e4m3_lut()[arr]
    elif p.dtype == "e8m0":
        s = np.ldexp(np.float32(1.0), arr.astype(np.int32) - 127).astype(np.float32)
    else:
        s = arr.astype(np.float32)
    ridx = np.arange(row0, row0 + nrows) // br
    cidx = np.arange(cols) // bc
    return s[ridx][:, cidx]


def _decode_affine(rad, e, enc, row0, nrows):
    rows, cols = e.rows_cols
    ci, cp = enc.plane("codes")
    raw = rad.plane_bytes(e, ci)
    rb = row_bytes(cp.dtype, cols)
    part = np.asarray(raw[row0 * rb:(row0 + nrows) * rb]).reshape(nrows, rb)
    if cp.dtype == "fp8_e4m3":
        q = fp8_e4m3_lut()[part]
    elif cp.dtype == "fp4_e2m1":
        q = FP4_E2M1[unpack_bits(part, 4, cols)]
    elif cp.dtype == "i8":
        q = part.view(np.int8).astype(np.float32)
    elif cp.dtype.startswith("u"):
        q = unpack_bits(part, DT_BITS[cp.dtype], cols).astype(np.float32)
    elif cp.dtype.startswith("i"):
        b = DT_BITS[cp.dtype]
        u = unpack_bits(part, b, cols).astype(np.int32)
        q = np.where(u >= (1 << (b - 1)), u - (1 << b), u).astype(np.float32)
    else:
        raise NotImplementedError(cp.dtype)
    ti, tp = enc.plane("table")
    if tp is not None:
        tab, _ = rad.plane_array(e, "table")
        q = tab.reshape(-1).astype(np.float32)[q.astype(np.int64)]
    z = _scale_rows(rad, e, enc, "zero", row0, nrows, cols)
    if z is not None:
        q = q - z
    v = q * _scale_rows(rad, e, enc, "scale", row0, nrows, cols)
    k = 1
    while True:
        s = _scale_rows(rad, e, enc, f"scale.{k}", row0, nrows, cols)
        if s is None:
            break
        v = v * s
        k += 1
    if enc.plane("min")[1] is not None:
        raise NotImplementedError("min plane")
    return _untransform(enc, v)


def _untransform(enc, v):
    t = enc.transform
    if not t:
        return v
    if t.startswith("fwht"):
        return fwht_rows(v, int(t[4:]))
    raise NotImplementedError(t)


def trellis_params(rad, e, enc):
    """(bits, L, T rows a run, lut int8[2^L])"""
    _, cp = enc.plane("codes")
    bits = DT_BITS[cp.dtype]
    ti, tp = enc.plane("trellis")
    S, T, rb = tp.extent[0], tp.block[0], tp.block[1]
    assert rb == 1, f"{e.name}: tcq_rb {rb} not supported"
    L = S.bit_length() - 1
    lut, _ = rad.plane_array(e, "trellis")
    lut = lut.reshape(-1).view(np.int8)
    mi, mp = enc.plane("trellis.mad")
    if mp is not None:
        ab, _ = rad.plane_array(e, "trellis.mad")
        a, b = int(ab.reshape(-1)[0]), int(ab.reshape(-1)[1])
        assert np.array_equal(mad_lut(L, a, b), lut), f"{e.name}: stored trellis table != mad({a:#x},{b:#x})"
    return bits, L, T, lut


def _decode_trellis(rad, e, enc, row0, nrows):
    rows, cols = e.rows_cols
    bits, L, T, lut = trellis_params(rad, e, enc)
    assert row0 % T == 0
    c = (L + bits - 1) // bits
    mask = (1 << L) - 1
    ci, cp = enc.plane("codes")
    raw = rad.plane_bytes(e, ci)
    rb = row_bytes(cp.dtype, cols)
    sc = _scale_rows(rad, e, enc, "scale", row0, nrows, cols)
    if enc.plane("scale.1")[1] is not None:
        raise NotImplementedError("trellis scale.1")
    colf, _ = rad.plane_array(e, "scale.col")
    out = np.empty((nrows, cols), np.float32)
    for r0 in range(row0, row0 + nrows, T):
        r1 = min(r0 + T, rows)
        codes = unpack_bits(np.asarray(raw[r0 * rb:r1 * rb]).reshape(r1 - r0, rb), bits, cols)
        st = np.zeros(cols, np.uint32)
        for t in range(r1 - r0 - c, r1 - r0):
            st = ((st << bits) | codes[t]) & mask
        for r in range(r1 - r0):
            st = ((st << bits) | codes[r]) & mask
            out[r0 - row0 + r] = lut[st].astype(np.float32)
    out *= sc
    if colf is not None:
        out *= np.repeat(colf.reshape(-1), 128)[None, :cols]
    return _untransform(enc, out)
