"""Convert a StillDeadcode qwen4-35b-a3b IQR-V4 .rad (Radiance) into an r4dx qwen4_moe container + fp8 n-gram sidecar,
WITHOUT requantizing: every code is relaid out into the layout an r4dx kernel reads (docs/qwen4moe-iqr.md).

    python tools/qwen4moe/rad/rad_to_r4dx.py IN.rad OUT.r4dx --config CONFIG.json [--sidecar OUT.r4dx-ngram8]
           [--model-id ID] [--layers N] [--no-vision]

Layouts written:
  rotated i8 (trunk, shared expert, iq8r experts)   {base}.w8a16.wq / .w8a16.ws (group 128), base listed in
                                                    __metadata__.quant.rot128 (the loader rotates the activation)
  lm_head i8 (unrotated)                            lm_head.w8a16.wq / .ws
  trellis mad u4 experts (iq4r)                     {base}.iqrmad.codes / .rs / .cf  (layout: IqrMadPack below)
  bf16 (outlier experts, norms, HC, router, ...)    bare names, or {base}.bf16.w for linears
  n-gram table                                      sidecar v2 (fp8 e4m3 rows + one scale), not in the container

The container is a safetensors shell (docs/container-format.md): every tensor U8, bf16 as [..., 2], fp32 as [..., 4].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rad_reader import RadFile, bf16_to_f32, mad_lut, row_bytes, trellis_params  # noqa: E402

MAD_A, MAD_B = 0xB5297B, 0x2545F491
W8_GROUP = 128
W8_SCALE_LOG2_BIAS = 12
IQR_RUN = 128      # rows a trellis run (tcq_rows) -- the layout assumes it
IQR_KB = 128       # columns a unit
IQR_BITS = 4
IQR_L = 16


# ---- r4dx layouts -----------------------------------------------------------------------------------------------

def pack_w8a16(q: np.ndarray, s_bf16: np.ndarray, who: str):
    """q int8 [N, K] (-127..127), s_bf16 uint16 [N, K/128] -> (wq uint8 [N*K], ws uint8 [N*K/128*2]).
    Byte order: src/kernels/include/r4dx/kernels/w8a16_gemm.h. Raises if a scale is not exact in f16 * 2^12."""
    N, K = q.shape
    assert N % 16 == 0 and K % W8_GROUP == 0, (who, q.shape)
    if q.min() < -127:
        raise ValueError(f"{who}: code -128 present (w8a16 codes are symmetric -127..127)")
    b = (q.astype(np.int16) + 128).astype(np.uint8)
    # [t, r, kb, j1, j0, h, i] -> [t, kb, h, r, j1, j0, i]
    b = b.reshape(N // 16, 16, K // 32, 2, 2, 2, 4).transpose(0, 2, 5, 1, 3, 4, 6)
    wq = np.ascontiguousarray(b).reshape(-1)
    s = bf16_to_f32(s_bf16) * np.float32(2.0 ** W8_SCALE_LOG2_BIAS)
    s16 = s.astype(np.float16)
    if not np.array_equal(s16.astype(np.float32), s):
        bad = int(np.count_nonzero(s16.astype(np.float32) != s))
        raise ValueError(f"{who}: {bad} scales not exact as f16 * 2^{W8_SCALE_LOG2_BIAS} "
                         f"(min {float(np.abs(s).min()):.3g} max {float(np.abs(s).max()):.3g})")
    ws = np.ascontiguousarray(s16.reshape(N // 16, 16, K // W8_GROUP).transpose(0, 2, 1)).view(np.uint8).reshape(-1)
    return wq, ws


def iqrmad_pack(codes: np.ndarray):
    """u4 codes [N, K] (row-major, as stored) -> uint8 codes in the r4dx iqrmad layout.

    Units of 128 rows (one trellis run) x 128 columns, unit order [run][kb]; a unit is 8 KiB:
    u32 [chunk c 0..15][lane l 0..31][col q 0..3], the word of (c, l, q) holding rows 8c .. 8c+7 of column
    128*kb + 4l + q with row 8c in bits 28..31 and row 8c+7 in bits 0..3. The state of row 8c+i is then
    ((word(c-1) << 32 | word(c)) >> (4 * (7 - i))) & 0xFFFF, word(-1) = word(15) (tail-biting)."""
    N, K = codes.shape
    assert N % IQR_RUN == 0 and K % IQR_KB == 0, codes.shape
    c = codes.astype(np.uint32).reshape(N // IQR_RUN, 16, 8, K // IQR_KB, 32, 4)  # run, chunk, i, kb, lane, q
    sh = (4 * (7 - np.arange(8, dtype=np.uint32))).reshape(1, 1, 8, 1, 1, 1)
    w = (c << sh).sum(axis=2, dtype=np.uint64).astype(np.uint32)                 # run, chunk, kb, lane, q
    w = np.ascontiguousarray(w.transpose(0, 2, 1, 3, 4))                           # run, kb, chunk, lane, q
    return w.view(np.uint8).reshape(-1)


def iqrmad_unpack_codes(packed: np.ndarray, N: int, K: int) -> np.ndarray:
    w = packed.view(np.uint32).reshape(N // IQR_RUN, K // IQR_KB, 16, 32, 4).transpose(0, 2, 1, 3, 4)
    sh = (4 * (7 - np.arange(8, dtype=np.uint32))).reshape(1, 1, 8, 1, 1, 1)
    c = (w[:, :, None] >> sh) & 0xF                                              # run, chunk, i, kb, lane, q
    return c.reshape(N, K).astype(np.uint8)


def unpack_u4(rows_u8: np.ndarray, cols: int) -> np.ndarray:
    out = np.empty((rows_u8.shape[0], rows_u8.shape[1] * 2), np.uint8)
    out[:, 0::2] = rows_u8 & 0xF
    out[:, 1::2] = rows_u8 >> 4
    return out[:, :cols]


# ---- the plan ---------------------------------------------------------------------------------------------------

class Job:
    """One container tensor: name, byte size, shape for the header, and a producer of its bytes."""

    def __init__(self, name, nbytes, shape, make):
        self.name, self.nbytes, self.shape, self.make = name, nbytes, shape, make


class Converter:
    def __init__(self, rad: RadFile, layers: int, vision: bool):
        self.rad = rad
        self.layers = layers
        self.vision = vision
        self.jobs: list[Job] = []
        self.rot128: list[str] = []
        self.iqrmad: list[str] = []
        self.w8: list[str] = []
        self.bf16_experts: list[str] = []
        self.consumed: set[str] = set()

    # ---- primitive tensors
    def e(self, name):
        ent = self.rad.by_name.get(name)
        if ent is None:
            raise KeyError(f"{self.rad.path}: no tensor {name}")
        self.consumed.add(name)
        return ent

    def plain_u16(self, ent, row0=0, nrows=None):
        enc = self.rad.encoding(ent)
        assert enc.scheme == "plain" and enc.planes[0].dtype == "bf16", (ent.name, enc.describe())
        rows, cols = ent.rows_cols
        nrows = rows - row0 if nrows is None else nrows
        raw = self.rad.plane_bytes(ent, 0)
        return np.frombuffer(raw[row0 * cols * 2:(row0 + nrows) * cols * 2], np.uint16).reshape(nrows, cols)

    def add_bf16(self, rad_name, out, row0=0, nrows=None, shape=None):
        ent = self.e(rad_name)
        rows, cols = ent.rows_cols
        nrows = rows - row0 if nrows is None else nrows
        shp = list(shape) if shape is not None else ([nrows, cols] if len(ent.shape) > 1 else [cols])
        if shape is None and len(ent.shape) > 2 and row0 == 0 and nrows == rows:
            shp = list(ent.shape)
        self.jobs.append(Job(out, nrows * cols * 2, shp + [2],
                             lambda ent=ent, r0=row0, n=nrows: self.plain_u16(ent, r0, n).view(np.uint8).reshape(-1)))

    def add_f32_from_bf16(self, rad_name, out):
        ent = self.e(rad_name)
        rows, cols = ent.rows_cols
        n = rows * cols
        self.jobs.append(Job(out, n * 4, [n, 4],
                             lambda ent=ent: bf16_to_f32(self.plain_u16(ent).reshape(-1)).view(np.uint8)))

    def add_f32_const(self, out, values):
        v = np.asarray(values, np.float32)
        self.jobs.append(Job(out, v.size * 4, [v.size, 4], lambda v=v: v.view(np.uint8)))

    def i8_planes(self, ent, row0, nrows):
        enc = self.rad.encoding(ent)
        assert enc.scheme == "affine", (ent.name, enc.describe())
        ci, cp = enc.plane("codes")
        si, sp = enc.plane("scale")
        assert cp.dtype == "i8" and sp.dtype == "bf16" and sp.block == (1, 128) and len(enc.planes) == 2, enc.describe()
        rows, cols = ent.rows_cols
        q = np.frombuffer(self.rad.plane_bytes(ent, ci)[row0 * cols:(row0 + nrows) * cols], np.int8).reshape(nrows, cols)
        g = cols // 128
        s = np.frombuffer(self.rad.plane_bytes(ent, si)[row0 * g * 2:(row0 + nrows) * g * 2], np.uint16).reshape(nrows, g)
        return q, s, enc.transform

    def add_w8(self, rad_name, base, row0=0, nrows=None, rotated=True):
        ent = self.e(rad_name)
        rows, cols = ent.rows_cols
        nrows = rows - row0 if nrows is None else nrows
        tr = self.rad.encoding(ent).transform
        if rotated and tr != "fwht128":
            raise ValueError(f"{rad_name}: transform {tr!r}, expected fwht128")
        if not rotated and tr:
            raise ValueError(f"{rad_name}: transform {tr!r}, expected none")
        n = nrows * cols

        def make_wq(ent=ent, r0=row0, nr=nrows, base=base):
            q, s, _ = self.i8_planes(ent, r0, nr)
            wq, ws = pack_w8a16(q, s, base)
            self._ws_cache = (base, ws)
            return wq

        def make_ws(base=base):
            b, ws = self._ws_cache
            assert b == base
            return ws

        self.jobs.append(Job(base + ".w8a16.wq", n, [n], make_wq))
        self.jobs.append(Job(base + ".w8a16.ws", n // W8_GROUP * 2, [n // W8_GROUP, 2], make_ws))
        self.w8.append(base)
        if rotated:
            self.rot128.append(base)

    def add_iqrmad(self, rad_name, base):
        ent = self.e(rad_name)
        enc = self.rad.encoding(ent)
        N, K = ent.rows_cols
        bits, L, T, lut = trellis_params(self.rad, ent, enc)
        if (bits, L, T) != (IQR_BITS, IQR_L, IQR_RUN) or enc.transform != "fwht128":
            raise ValueError(f"{rad_name}: trellis bits {bits} L {L} run {T} {enc.transform}: not the iqrmad form")
        if not np.array_equal(lut, mad_lut(IQR_L, MAD_A, MAD_B)):
            raise ValueError(f"{rad_name}: trellis table is not mad(A={MAD_A:#x}, B={MAD_B:#x})")
        names = [p.role for p in enc.planes]
        if names != ["codes", "scale", "trellis", "trellis.mad", "scale.col"]:
            raise ValueError(f"{rad_name}: planes {names}")
        sp = enc.planes[1]
        if sp.dtype != "f32" or sp.block != (1, 0):
            raise ValueError(f"{rad_name}: scale {sp}")

        def make_codes(ent=ent):
            raw = np.asarray(self.rad.plane_bytes(ent, 0)).reshape(N, row_bytes("u4", K))
            return iqrmad_pack(unpack_u4(raw, K))

        self.jobs.append(Job(base + ".iqrmad.codes", N * K // 2, [N * K // 2], make_codes))
        self.jobs.append(Job(base + ".iqrmad.rs", N * 4, [N, 4],
                             lambda ent=ent: np.asarray(self.rad.plane_bytes(ent, 1)).copy()))
        self.jobs.append(Job(base + ".iqrmad.cf", K // 128 * 4, [K // 128, 4],
                             lambda ent=ent: np.asarray(self.rad.plane_bytes(ent, 4)).copy()))
        self.iqrmad.append(base)

    def add_expert(self, rad_name, base):
        ent = self.e(rad_name)
        enc = self.rad.encoding(ent)
        if enc.scheme == "plain":
            self.add_bf16(rad_name, base + ".bf16.w")
            self.bf16_experts.append(base)
        elif enc.scheme == "trellis":
            self.add_iqrmad(rad_name, base)
        else:
            self.add_w8(rad_name, base)

    # ---- the model
    def plan(self, cfg_text: dict):
        L = self.layers
        hid = cfg_text["hidden_size"]
        types = cfg_text["layer_types"]
        E = cfg_text["num_experts"]
        inter = cfg_text["moe_intermediate_size"]
        sh_inter = cfg_text["shared_expert_intermediate_size"]
        kvh = cfg_text["num_key_value_heads"]
        qkv_rows = 2 * cfg_text["linear_num_key_heads"] * cfg_text["linear_key_head_dim"] + \
            cfg_text["linear_num_value_heads"] * cfg_text["linear_value_head_dim"]
        nv = cfg_text["linear_num_value_heads"]
        ple_layers = {i - 1 for i in (cfg_text["ple_layer_ids"] if isinstance(cfg_text["ple_layer_ids"], list)
                                      else [cfg_text["ple_layer_ids"]])}

        self.add_bf16("token_embd.weight", "text.embed_tokens")
        for i in range(L):
            b, p = f"blk.{i}.", f"text.layers.{i}."
            for side, rs in (("attn", "attn"), ("mlp", "ffn")):
                for t in ("norm", "down", "up", "inject"):
                    self.add_bf16(f"{b}{rs}_hc_{t}.weight", f"{p}hc.{side}.{t}")
            if types[i] == "full_attention":
                self.add_w8(f"{b}attn_qg.weight", f"{p}attn.qg")
                self.add_w8(f"{b}attn_k.weight", f"{p}attn.k")
                self.add_w8(f"{b}attn_v.weight", f"{p}attn.v")
                self.add_w8(f"{b}attn_output.weight", f"{p}attn.o")
                self.add_bf16(f"{b}attn_q_norm.weight", f"{p}attn.q_norm")
                self.add_bf16(f"{b}attn_k_norm.weight", f"{p}attn.k_norm")
                self.add_f32_const(f"{p}attn.k_descale", [1.0] * kvh)
                self.add_f32_const(f"{p}attn.v_descale", [1.0] * kvh)
                self.add_bf16(f"{b}qsa_qk.weight", f"{p}attn.indexer.qk")
                self.add_bf16(f"{b}qsa_q_norm.weight", f"{p}attn.indexer.q_norm")
                self.add_bf16(f"{b}qsa_k_norm.weight", f"{p}attn.indexer.k_norm")
            else:
                inz = self.rad.by_name[f"{b}ssm_inz.weight"]
                assert inz.rows_cols[0] == qkv_rows + cfg_text["linear_num_value_heads"] * cfg_text["linear_value_head_dim"]
                self.add_w8(f"{b}ssm_inz.weight", f"{p}gdn.in_proj_qkv", 0, qkv_rows)
                self.add_w8(f"{b}ssm_inz.weight", f"{p}gdn.in_proj_z", qkv_rows, inz.rows_cols[0] - qkv_rows)
                self.add_bf16(f"{b}ssm_ab.weight", f"{p}gdn.in_proj_a", 0, nv)
                self.add_bf16(f"{b}ssm_ab.weight", f"{p}gdn.in_proj_b", nv, nv)
                self.add_bf16(f"{b}ssm_conv1d.weight", f"{p}gdn.conv1d_weight")
                self.add_f32_from_bf16(f"{b}ssm_a_log", f"{p}gdn.A_log")
                self.add_f32_from_bf16(f"{b}ssm_dt.bias", f"{p}gdn.dt_bias")
                self.add_bf16(f"{b}ssm_norm.weight", f"{p}gdn.norm_weight")
                self.add_w8(f"{b}ssm_out.weight", f"{p}gdn.out_proj")
            self.add_bf16(f"{b}ffn_gate_inp.weight", f"{p}moe.router")
            self.add_bf16(f"{b}ffn_gate_shexp.weight", f"{p}moe.shared_gate")
            self.add_w8(f"{b}ffn_gate_up_shexp.weight", f"{p}moe.shared.gate", 0, sh_inter)
            self.add_w8(f"{b}ffn_gate_up_shexp.weight", f"{p}moe.shared.up", sh_inter, sh_inter)
            self.add_w8(f"{b}ffn_down_shexp.weight", f"{p}moe.shared.down")
            for x in range(E):
                self.add_expert(f"{b}ffn_gate_up_exps.{x}.weight", f"{p}moe.experts.{x}.gate_up")
                self.add_expert(f"{b}ffn_down_exps.{x}.weight", f"{p}moe.experts.{x}.down")
            if i in ple_layers:
                for t, o in (("key", "key_proj"), ("value", "value_proj"), ("conv", "conv1d"),
                             ("norm_key", "norm_key"), ("norm_query", "norm_query"), ("norm_conv", "norm_conv")):
                    self.add_bf16(f"{b}ple_{t}.weight", f"{p}ple.{o}")
                for t in ("ple_mult", "ple_offsets", "ple_vocab_sizes", "ple_ngram.weight"):
                    self.consumed.add(f"{b}{t}")  # the sidecar's
        for t in ("norm", "down", "up"):
            self.add_bf16(f"output_hc_{t}.weight", f"text.hc_final.{t}")
        self.add_w8("output.weight", "lm_head", rotated=False)
        if self.vision:
            self.plan_vision()

    def plan_vision(self):
        for ent in self.rad.entries:
            n = ent.name
            if not n.startswith("v."):
                continue
            m = re.match(r"v\.blk\.(\d+)\.(\w+)\.(weight|bias)$", n)
            if m:
                part = {"qkv": "attn.qkv", "proj": "attn.proj", "fc1": "mlp.linear_fc1", "fc2": "mlp.linear_fc2",
                        "norm1": "norm1", "norm2": "norm2"}[m.group(2)]
                out = f"vision.blocks.{m.group(1)}.{part}.{m.group(3)}"
            else:
                out = {"v.merger.fc1.weight": "vision.merger.linear_fc1.weight",
                       "v.merger.fc1.bias": "vision.merger.linear_fc1.bias",
                       "v.merger.fc2.weight": "vision.merger.linear_fc2.weight",
                       "v.merger.fc2.bias": "vision.merger.linear_fc2.bias",
                       "v.merger.norm.weight": "vision.merger.norm.weight",
                       "v.merger.norm.bias": "vision.merger.norm.bias",
                       "v.patch.weight": "vision.patch_embed.proj.weight",
                       "v.patch.bias": "vision.patch_embed.proj.bias",
                       "v.pos.weight": "vision.pos_embed.weight"}[n]
            self.add_bf16(n, out, shape=list(ent.shape))


# ---- the n-gram sidecar (v2: fp8 rows) ----------------------------------------------------------------------------

NG_MAGIC = b"R4DXNGRM"
NG_HEADER_BYTES = 4096
NG_V2 = struct.Struct("<8sIQIIIIIqQ3q16Q16QQ32sIf")  # v1 fields, then u32 elem (1 = fp8 e4m3), f32 scale


def write_sidecar(rad: RadFile, out: str, layer: int, cfg_text: dict, eos: int, seed: int, log=print):
    b = f"blk.{layer}."
    ent = rad.by_name[b + "ple_ngram.weight"]
    enc = rad.encoding(ent)
    cp, sp = enc.planes[0], enc.planes[1]
    if not (enc.scheme == "affine" and cp.dtype == "fp8_e4m3" and sp.dtype == "bf16" and len(enc.planes) == 2
            and sp.block == (0, 0)):
        raise ValueError(f"ple_ngram: {enc.describe()}")
    scale = float(bf16_to_f32(np.frombuffer(rad.plane_bytes(ent, 1), np.uint16))[0])
    rows, cols = ent.rows_cols
    mult = np.frombuffer(rad.plane_bytes(rad.by_name[b + "ple_mult"], 0), np.int64)
    offs = np.frombuffer(rad.plane_bytes(rad.by_name[b + "ple_offsets"], 0), np.int64)
    voc = np.frombuffer(rad.plane_bytes(rad.by_name[b + "ple_vocab_sizes"], 0), np.int64)
    heads = len(offs)
    body = rad.plane_bytes(ent, 0)
    assert body.size == rows * cols
    tmp = out + ".partial"
    sha = hashlib.sha256()
    t0 = time.time()
    with open(tmp, "wb") as f:
        f.write(bytes(NG_HEADER_BYTES))
        step = 1 << 28
        for o in range(0, body.size, step):
            chunk = np.asarray(body[o:o + step]).tobytes()
            sha.update(chunk)
            f.write(chunk)
        hdr = NG_V2.pack(NG_MAGIC, 2, rows, cols, heads, cols, cfg_text["ngram_size"], cfg_text["heads_per_ngram"],
                         eos, seed, *[int(x) for x in mult], *[int(x) for x in offs], *[int(x) for x in voc], rows,
                         sha.digest(), 1, scale)
        f.seek(0)
        f.write(hdr + bytes(NG_HEADER_BYTES - len(hdr)))
    os.replace(tmp, out)
    log(f"sidecar {out}: {rows} rows x {cols} B fp8, scale {scale}, {time.time() - t0:.0f} s")
    return dict(path=os.path.abspath(out), sha256=sha.hexdigest(), rows=rows, row_bytes=cols, version=2,
                elem="fp8_e4m3", scale=scale, heads=heads, head_dim=cols, ngram_size=cfg_text["ngram_size"],
                heads_per_ngram=cfg_text["heads_per_ngram"], eos_token_id=eos, seed=seed,
                multipliers=[int(x) for x in mult], head_offsets=[int(x) for x in offs],
                head_primes=[int(x) for x in voc], padded_rows=rows)


# ---- main -------------------------------------------------------------------------------------------------------

def check_config(rad: RadFile, tc: dict):
    meta = rad.meta()
    for k in ("hidden_size", "num_hidden_layers", "num_experts", "moe_intermediate_size", "num_attention_heads",
              "num_key_value_heads", "head_dim", "vocab_size", "hc_count", "hc_lowrank", "linear_num_value_heads",
              "linear_num_key_heads", "shared_expert_intermediate_size", "num_experts_per_tok", "indexer_budget"):
        mv = meta.get(f"text_config.{k}")
        if mv is not None and int(mv) != int(tc[k]):
            raise ValueError(f"config {k} = {tc[k]} but the .rad says {mv}")
    lt = meta.get("text_config.layer_types", "").split()
    if lt and lt != tc["layer_types"]:
        raise ValueError("layer_types differ from the .rad's")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rad")
    ap.add_argument("out")
    ap.add_argument("--config", required=True, help="a qwen4_moe config.json (model_config of the container)")
    ap.add_argument("--sidecar", default=None, help="write the fp8 n-gram sidecar here (skip when it exists)")
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B (StillDeadcode IQR-V4)")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--seed", type=int, default=1234, help="n-gram hash seed recorded in the sidecar header")
    a = ap.parse_args()

    rad = RadFile(a.rad)
    cfg_raw = open(a.config, "rb").read()
    cfg = json.loads(cfg_raw)
    tc = cfg.get("text_config", cfg)
    check_config(rad, tc)
    L = a.layers or tc["num_hidden_layers"]
    conv = Converter(rad, L, not a.no_vision)
    conv.plan(tc)

    eos = tc["eos_token_id"] if isinstance(tc["eos_token_id"], int) else tc["eos_token_id"][0]
    ple_layer = (tc["ple_layer_ids"] if isinstance(tc["ple_layer_ids"], list) else [tc["ple_layer_ids"]])[0] - 1
    ngram = None
    if a.sidecar:
        if os.path.exists(a.sidecar):
            print(f"sidecar {a.sidecar} exists: reading its header")
            with open(a.sidecar, "rb") as f:
                v = NG_V2.unpack_from(f.read(NG_HEADER_BYTES))
            ngram = dict(path=os.path.abspath(a.sidecar), sha256=v[46].hex(),
                         rows=v[2], row_bytes=v[3], version=v[1], elem="fp8_e4m3", scale=v[48], heads=v[4],
                         head_dim=v[5], ngram_size=v[6], heads_per_ngram=v[7], eos_token_id=v[8], seed=v[9],
                         multipliers=list(v[10:13]), head_offsets=list(v[13:29]), head_primes=list(v[29:45]),
                         padded_rows=v[45])
        else:
            ngram = write_sidecar(rad, a.sidecar, ple_layer, tc, eos, a.seed)

    unconsumed = sorted({re.sub(r"\d+", "#", e.name) for e in rad.entries
                         if e.name not in conv.consumed and not e.name.startswith(("dflash.", "v."))
                         and not (a.layers and re.match(r"blk\.(\d+)\.", e.name)
                                  and int(re.match(r"blk\.(\d+)\.", e.name).group(1)) >= L)})
    if unconsumed:
        raise ValueError(f"unconsumed .rad tensors: {unconsumed}")

    meta = {
        "r4dx_format_version": "1",
        "model_arch": "qwen4_moe",
        "model_id": a.model_id,
        "config_sha256": hashlib.sha256(cfg_raw).hexdigest(),
        "produced_by": "tools/qwen4moe/rad/rad_to_r4dx.py",
        "model_config": cfg,
        "quant": {
            "w8a16": {"version": 1, "group": W8_GROUP, "scale": "f16", "scale_log2_bias": W8_SCALE_LOG2_BIAS,
                      "code": "int8_sym127_offset_binary_x80", "fragment_permutation": "wmma16x16x16_f16_b_lane16_k32block"},
            "rot128": {"version": 1, "transform": "fwht128_unnormalised_activation", "linears": conv.rot128},
            "iqrmad": {"version": 1, "bits": IQR_BITS, "state_bits": IQR_L, "run_rows": IQR_RUN, "a": MAD_A, "b": MAD_B,
                       "unit": "run128 x k128, u32[chunk16][lane32][col4], row 8c in bits 28..31",
                       "linears": len(conv.iqrmad)},
        },
        "iqr_source": {"rad": os.path.basename(a.rad), "created_by": rad.created_by,
                       "bf16_experts": conv.bf16_experts},
        "quant_summary": {
            "trunk + shared experts": "w8a16 rotated (quant.rot128)",
            "routed experts": "iqrmad (iq4r) or w8a16 rotated (iq8r); quant.iqr_source.bf16_experts are bf16",
            "lm_head": "w8a16 unrotated",
            "n-gram table": "not in this container: __metadata__.ngram_sidecar (v2, fp8 e4m3 rows)",
        },
        "ngram_sidecar": ngram,
    }
    if a.layers:
        meta["layers_present"] = L

    header = {"__metadata__": meta}
    off = 0
    for j in conv.jobs:
        header[j.name] = {"dtype": "U8", "shape": j.shape, "data_offsets": [off, off + j.nbytes]}
        off += j.nbytes
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    tmp = a.out + ".partial"
    t0 = time.time()
    done = 0
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for k, j in enumerate(conv.jobs):
            data = j.make()
            if data.nbytes != j.nbytes:
                raise RuntimeError(f"{j.name}: produced {data.nbytes} B, planned {j.nbytes}")
            f.write(memoryview(np.ascontiguousarray(data)))
            done += j.nbytes
            if k % 2000 == 0:
                print(f"  {k}/{len(conv.jobs)} tensors, {done / 2**30:.1f} / {off / 2**30:.1f} GiB, "
                      f"{time.time() - t0:.0f} s", flush=True)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(conv.jobs)} tensors, {off / 2**30:.2f} GiB; w8a16 {len(conv.w8)} "
          f"(rotated {len(conv.rot128)}), iqrmad {len(conv.iqrmad)}, bf16 experts {len(conv.bf16_experts)}; "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
