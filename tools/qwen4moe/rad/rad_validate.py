"""Decode .rad tensors and compare them with the stock bf16 checkpoint (Qwen/Qwen4-35B-A3B safetensors): checks
the name map, the fusions' row order and every decoder at once. Tensors whose shard is absent are skipped.

    python tools/qwen4moe/rad/rad_validate.py FILE.rad HF_DIR [--experts 4] [--only PATTERN]

Per tensor: rel = ||dec - ref|| / ||ref||, max abs diff, and "exact" when bit-identical as bf16. A wrong map or
order shows as rel ~ 1.4 (uncorrelated); a quantized tensor at its format's error (i8 ~ 1e-2, u4 trellis ~ 0.1).
"""
import argparse
import fnmatch
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rad_reader import RadFile, decode  # noqa: E402

LM = "model.language_model"


def hf_sources(name: str):
    """rad name -> list of (hf tensor, row slice or None, expert index or None). Rows of the sources are
    concatenated in order. None when unmapped."""
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    if not m:
        return {
            "output.weight": [("lm_head.weight", None, None)],
            "token_embd.weight": [(f"{LM}.embed_tokens.weight", None, None)],
            "output_hc_down.weight": [(f"{LM}.hyper_connection_mixer.input_mix_weight_down.weight", None, None)],
            "output_hc_up.weight": [(f"{LM}.hyper_connection_mixer.input_mix_weight_up.weight", None, None)],
            "output_hc_norm.weight": [(f"{LM}.hyper_connection_mixer.hc_norm.weight", None, None)],
        }.get(name)
    L, rest = m.group(1), m.group(2)
    p = f"{LM}.layers.{L}"
    em = re.match(r"ffn_(gate_up|down)_exps\.(\d+)\.weight$", rest)
    if em:
        kind, e = em.group(1), int(em.group(2))
        return [(f"{p}.mlp.experts.{kind}_proj", None, e)]
    table = {
        "attn_hc_down.weight": [f"{p}.attn_hyper_connection.input_mix_weight_down.weight"],
        "attn_hc_up.weight": [f"{p}.attn_hyper_connection.input_mix_weight_up.weight"],
        "attn_hc_inject.weight": [f"{p}.attn_hyper_connection.block_inject_weight.weight"],
        "attn_hc_norm.weight": [f"{p}.attn_hyper_connection.hc_norm.weight"],
        "ffn_hc_down.weight": [f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"],
        "ffn_hc_up.weight": [f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"],
        "ffn_hc_inject.weight": [f"{p}.mlp_hyper_connection.block_inject_weight.weight"],
        "ffn_hc_norm.weight": [f"{p}.mlp_hyper_connection.hc_norm.weight"],
        "ffn_gate_inp.weight": [f"{p}.mlp.gate.weight"],
        "ffn_gate_shexp.weight": [f"{p}.mlp.shared_expert_gate.weight"],
        "ffn_gate_up_shexp.weight": [f"{p}.mlp.shared_expert.gate_proj.weight", f"{p}.mlp.shared_expert.up_proj.weight"],
        "ffn_down_shexp.weight": [f"{p}.mlp.shared_expert.down_proj.weight"],
        "ssm_inz.weight": [f"{p}.linear_attn.in_proj_qkv.weight", f"{p}.linear_attn.in_proj_z.weight"],
        "ssm_ab.weight": [f"{p}.linear_attn.in_proj_a.weight", f"{p}.linear_attn.in_proj_b.weight"],
        "ssm_out.weight": [f"{p}.linear_attn.out_proj.weight"],
        "ssm_conv1d.weight": [f"{p}.linear_attn.conv1d.weight"],
        "ssm_a_log": [f"{p}.linear_attn.A_log"],
        "ssm_dt.bias": [f"{p}.linear_attn.dt_bias"],
        "ssm_norm.weight": [f"{p}.linear_attn.norm.weight"],
        "attn_qg.weight": [f"{p}.self_attn.q_proj.weight"],
        "attn_k.weight": [f"{p}.self_attn.k_proj.weight"],
        "attn_v.weight": [f"{p}.self_attn.v_proj.weight"],
        "attn_output.weight": [f"{p}.self_attn.o_proj.weight"],
        "attn_q_norm.weight": [f"{p}.self_attn.q_norm.weight"],
        "attn_k_norm.weight": [f"{p}.self_attn.k_norm.weight"],
        "qsa_qk.weight": [f"{p}.self_attn.indexer.index_qk_proj.weight"],
        "qsa_q_norm.weight": [f"{p}.self_attn.indexer.q_layernorm.weight"],
        "qsa_k_norm.weight": [f"{p}.self_attn.indexer.k_layernorm.weight"],
        "ple_key.weight": [f"{p}.ple.key_proj.weight"],
        "ple_value.weight": [f"{p}.ple.value_proj.weight"],
        "ple_conv.weight": [f"{p}.ple.conv1d.weight"],
        "ple_norm_conv.weight": [f"{p}.ple.norm_conv.weight"],
        "ple_norm_key.weight": [f"{p}.ple.norm_key.weight"],
        "ple_norm_query.weight": [f"{p}.ple.norm_query.weight"],
    }
    src = table.get(rest)
    return None if src is None else [(s, None, None) for s in src]


class Hf:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.headers = {}

    def has(self, name):
        f = self.map.get(name)
        return f is not None and os.path.exists(os.path.join(self.d, f))

    def _hdr(self, f):
        if f not in self.headers:
            path = os.path.join(self.d, f)
            with open(path, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                self.headers[f] = (json.loads(fh.read(n)), 8 + n, np.memmap(path, np.uint8, mode="r"))
        return self.headers[f]

    def get(self, name, expert=None):
        f = self.map[name]
        h, base, mm = self._hdr(f)
        t = h[name]
        a, b = t["data_offsets"]
        shape = t["shape"]
        dt = t["dtype"]
        raw = mm[base + a:base + b]
        if dt == "BF16":
            u = np.frombuffer(raw, np.uint16).reshape(shape)
            if expert is not None:
                u = u[expert]
            return (u.astype(np.uint32) << 16).view(np.float32)
        if dt == "F32":
            x = np.frombuffer(raw, np.float32).reshape(shape)
            return x[expert] if expert is not None else x
        raise NotImplementedError(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rad")
    ap.add_argument("hf")
    ap.add_argument("--experts", type=int, default=3, help="experts checked per expert tensor class and layer")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    rad = RadFile(a.rad)
    hf = Hf(a.hf)
    seen_exp = {}
    unmapped = []
    for e in rad.entries:
        if a.only and not fnmatch.fnmatch(e.name, a.only):
            continue
        src = hf_sources(e.name)
        if src is None:
            unmapped.append(e.name)
            continue
        if not all(hf.has(s) for s, _, _ in src):
            continue
        if src[0][2] is not None:
            key = re.sub(r"\.\d+\.weight$", "", e.name)
            seen_exp[key] = seen_exp.get(key, 0) + 1
            if seen_exp[key] > a.experts:
                continue
        refs = []
        for s, _, ex in src:
            r = hf.get(s, ex)
            refs.append(r.reshape(r.shape[0], -1) if r.ndim > 1 else r.reshape(1, -1))
        ref = np.concatenate(refs, axis=0) if len(refs) > 1 else refs[0]
        dec = decode(rad, e)
        if dec.size != ref.size:
            print(f"{e.name:42s} SHAPE dec {dec.shape} ref {ref.shape}")
            continue
        dec = dec.reshape(ref.shape)
        diff = dec - ref
        rel = float(np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-30))
        exact = np.array_equal(dec.view(np.uint32) >> 16, ref.view(np.uint32) >> 16) and rel == 0.0
        enc = rad.encoding(e)
        print(f"{e.name:42s} {enc.scheme:8s} rel {rel:.3e} maxabs {float(np.abs(diff).max()):.3e}"
              f"{'  EXACT' if exact else ''}", flush=True)
    if unmapped:
        pats = sorted({re.sub(r"\d+", "#", n) for n in unmapped})
        print("unmapped:", ", ".join(pats))


if __name__ == "__main__":
    main()
