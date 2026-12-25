#!/usr/bin/env python3
"""Generate a synthetic 4-block NemoChonk GGUF v3 checkpoint and exact fp32 golden logits.

Covers all 3 block patterns present in NemoChonk-Nano-95B-A7B-Preview:
  - Block 0: GDP + Dense tanh-clamped ReLU^2 FFN
  - Block 1: GDP only (no FFN)
  - Block 2: MQA + DSA Indexer + Shortcut Latent MoE
  - Block 3: GDP + Shortcut Latent MoE

Pure standard library + optional numpy (works with plain python3!).
Usage:
  python3 tools/convert_ref/make_tiny_nemochonk.py --out-dir /tmp/tiny_nemochonk
"""
import argparse
import json
import math
import os
import random
import struct


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_kv(f, key: str, vtype: int, val):
    write_str(f, key)
    f.write(struct.pack("<I", vtype))
    if vtype == 4:  # u32
        f.write(struct.pack("<I", val))
    elif vtype == 5:  # i32
        f.write(struct.pack("<i", val))
    elif vtype == 6:  # f32
        f.write(struct.pack("<f", val))
    elif vtype == 7:  # bool
        f.write(struct.pack("<B", 1 if val else 0))
    elif vtype == 8:  # string
        write_str(f, val)
    elif vtype == 9:  # array of i32
        elem_type, arr = val
        f.write(struct.pack("<IQ", elem_type, len(arr)))
        if elem_type == 5:
            f.write(struct.pack(f"<{len(arr)}i", *arr))
        else:
            raise ValueError(elem_type)
    else:
        raise ValueError(vtype)


def rand_vec(rng: random.Random, n: int, scale: float = 0.08):
    return [rng.gauss(0.0, scale) for _ in range(n)]


def ones_vec(n: int, val: float = 1.0):
    return [val] * n


def matvec(mat, x, rows, cols):
    out = [0.0] * rows
    for r in range(rows):
        base = r * cols
        s = 0.0
        for c in range(cols):
            s += mat[base + c] * x[c]
        out[r] = s
    return out


def rms_norm(x, w, eps):
    ms = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv * w[i] for i in range(len(x))]


def rms_norm_unit(x, eps):
    ms = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    return [v * inv for v in x]


def layer_norm(x, w, b, eps):
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [(x[i] - mean) * inv * w[i] + b[i] for i in range(len(x))]


def l2_norm(x, eps=1e-6):
    ss = sum(v * v for v in x)
    inv = 1.0 / math.sqrt(max(ss, eps * eps))
    return [v * inv for v in x]


def silu(x):
    return x / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def softplus(x):
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def relu_sqr_tanh_clamp(x, limit=16.0):
    y = limit * math.tanh(x / limit)
    return y * y if y > 0.0 else 0.0


def run_fp32_reference(cfg, tensors, token_ids):
    H = cfg["hidden"]
    S = cfg["num_streams"]
    eps = cfg["rms_norm_eps"]
    ln_eps = cfg["layer_norm_eps"]
    clamp = cfg["relu_clamp"]
    T = len(token_ids)

    # Recurrent states per GDP layer and KV/idx caches per attn layer
    conv_states = {}
    ssm_states = {}
    kv_cache = {}
    idx_k_cache = {}
    for i in range(cfg["layers"]):
        if cfg["head_count_kv"][i] == 0:
            ch = cfg["ssm_n_group"] * (cfg["ssm_d_state"] + cfg["ssm_householder_count"] * (cfg["ssm_d_state"] + cfg["ssm_d_inner"] // cfg["ssm_n_group"]))
            conv_states[i] = [0.0] * ((cfg["ssm_conv_kernel"] - 1) * ch)
            ssm_states[i] = [[0.0] * (cfg["ssm_d_state"] * (cfg["ssm_d_inner"] // cfg["ssm_n_group"])) for _ in range(cfg["ssm_n_group"])]
        else:
            kv_cache[i] = []
            idx_k_cache[i] = []

    def hc_read_norm(streams, w_read, norm_w):
        acc = [0.0] * H
        for s in range(S):
            ws = w_read[s]
            st = streams[s]
            for j in range(H):
                acc[j] += ws * st[j]
        return rms_norm(acc, norm_w, eps)

    def hc_write_mix(streams, mix, w_write, upd):
        new_s = [[0.0] * H for _ in range(S)]
        for s in range(S):
            for k in range(S):
                mk = mix[s * S + k]
                stk = streams[k]
                for j in range(H):
                    new_s[s][j] += mk * stk[j]
            ws = w_write[s]
            for j in range(H):
                new_s[s][j] += ws * upd[j]
        return new_s

    all_logits = []
    for pos, tok in enumerate(token_ids):
        emb = tensors["token_embd.weight"][tok * H : (tok + 1) * H]
        streams = [list(emb) for _ in range(S)]
        for i in range(cfg["layers"]):
            p = f"blk.{i}."
            cur = hc_read_norm(streams, tensors[p + "hc_attn_read.weight"], tensors[p + "attn_norm.weight"])
            has_moe = cfg["expert_feed_forward_length"][i] > 0
            shortcut = None
            if has_moe:
                shortcut = hc_read_norm(streams, tensors[p + "hc_moe_read.weight"], tensors[p + "ffn_pre_exp_norm.weight"])

            if cfg["head_count_kv"][i] == 0:
                gh = cfg["ssm_n_group"]
                gd = cfg["ssm_d_state"]
                gv = cfg["ssm_d_inner"] // gh
                gr = cfg["ssm_householder_count"]
                gk = cfg["ssm_conv_kernel"]
                q_dim = gh * gd
                k_dim = gr * q_dim
                v_dim = gr * gh * gv
                ch = q_dim + k_dim + v_dim
                q_p = matvec(tensors[p + "attn_q.weight"], cur, q_dim, H)
                k_p = matvec(tensors[p + "attn_k.weight"], cur, k_dim, H)
                v_p = matvec(tensors[p + "attn_v.weight"], cur, v_dim, H)
                qkv = q_p + k_p + v_p
                cw = tensors[p + "ssm_conv1d.weight"]
                cs = conv_states[i]
                mixed = [0.0] * ch
                for c in range(ch):
                    s = 0.0
                    for t_k in range(gk - 1):
                        s += cs[t_k * ch + c] * cw[c * gk + t_k]
                    s += qkv[c] * cw[c * gk + (gk - 1)]
                    mixed[c] = silu(s)
                # Shift conv state
                conv_states[i] = cs[ch:] + list(qkv)
                alpha_p = matvec(tensors[p + "ssm_alpha.weight"], cur, gh, H)
                beta_p = matvec(tensors[p + "ssm_beta.weight"], cur, gh * gr, H)
                ssm_a = tensors[p + "ssm_a.weight"]
                dt_b = tensors[p + "ssm_dt.bias"]
                gate_p = matvec(tensors[p + "attn_gate.weight"], cur, gh * gv, H)
                ssm_n = tensors[p + "ssm_norm.weight"]

                q_scale = 1.0 / math.sqrt(float(gd))
                out_vec = [0.0] * (gh * gv)
                for h in range(gh):
                    qh = l2_norm(mixed[h * gd : (h + 1) * gd], 1e-6)
                    qh = [v * q_scale for v in qh]
                    g_val = softplus(alpha_p[h] + dt_b[h]) * ssm_a[h]
                    if cfg["ssm_decay_min"] < 0.0:
                        g_val = max(cfg["ssm_decay_min"], min(0.0, g_val))
                    decay = math.exp(g_val)
                    st = ssm_states[i][h]
                    for step in range(gr):
                        if step == 0:
                            for idx in range(gd * gv):
                                st[idx] *= decay
                        k_off = q_dim + (step * gh + h) * gd
                        v_off = q_dim + k_dim + (step * gh + h) * gv
                        kh = l2_norm(mixed[k_off : k_off + gd], 1e-6)
                        vh = mixed[v_off : v_off + gv]
                        bh = sigmoid(beta_p[step * gh + h])
                        for j in range(gv):
                            pred = 0.0
                            for m in range(gd):
                                pred += st[m * gv + j] * kh[m]
                            delta = bh * (vh[j] - pred)
                            for m in range(gd):
                                st[m * gv + j] += kh[m] * delta
                    # Read after last step
                    head_out = [0.0] * gv
                    for j in range(gv):
                        s = 0.0
                        for m in range(gd):
                            s += st[m * gv + j] * qh[m]
                        head_out[j] = s * silu(gate_p[h * gv + j])
                    head_out = rms_norm_unit(head_out, eps)
                    for j in range(gv):
                        out_vec[h * gv + j] = head_out[j] * ssm_n[h * gv + j]
                attn_out = matvec(tensors[p + "attn_output.weight"], out_vec, H, gh * gv)
            else:
                nh = cfg["num_attention_heads"]
                hd = cfg["head_dim"]
                idim = cfg["indexer_head_dim"]
                ih = cfg["indexer_n_heads"]
                topk = cfg["indexer_top_k"]
                q = matvec(tensors[p + "attn_q.weight"], cur, nh * hd, H)
                k = matvec(tensors[p + "attn_k.weight"], cur, hd, H)
                v = matvec(tensors[p + "attn_v.weight"], cur, hd, H)
                kv_cache[i].append((k, v))

                ki = matvec(tensors[p + "indexer.attn_k.weight"], cur, idim, H)
                ki = layer_norm(ki, tensors[p + "indexer.k_norm.weight"], tensors[p + "indexer.k_norm_bias.weight"] if p + "indexer.k_norm_bias.weight" in tensors else tensors[p + "indexer.k_norm.bias"], ln_eps)
                idx_k_cache[i].append(ki)

                n_kv = len(kv_cache[i])
                if n_kv <= topk:
                    selected = list(range(n_kv))
                else:
                    xn = layer_norm(cur, tensors[p + "indexer.q_norm.weight"], tensors[p + "indexer.q_norm.bias"], ln_eps)
                    qi = matvec(tensors[p + "indexer.attn_q_b.weight"], xn, ih * idim, H)
                    wi = matvec(tensors[p + "indexer.proj.weight"], cur, ih, H)
                    wscale = 1.0 / math.sqrt(float(ih * idim))
                    wi = [w * wscale for w in wi]
                    scores = []
                    for j in range(n_kv):
                        kj = idx_k_cache[i][j]
                        sc = 0.0
                        for h_idx in range(ih):
                            dot = sum(qi[h_idx * idim + d] * kj[d] for d in range(idim))
                            if dot > 0.0:
                                sc += wi[h_idx] * dot
                        scores.append((sc, j))
                    # Top-k descending by score, ascending index on tie
                    scores.sort(key=lambda pair: (-pair[0], pair[1]))
                    selected = sorted(pair[1] for pair in scores[:topk])

                scale = 1.0 / math.sqrt(float(hd))
                mqa_out = [0.0] * (nh * hd)
                for h_idx in range(nh):
                    qh = q[h_idx * hd : (h_idx + 1) * hd]
                    logits_k = [sum(qh[d] * kv_cache[i][j][0][d] for d in range(hd)) * scale for j in selected]
                    mx = max(logits_k)
                    exps = [math.exp(lk - mx) for lk in logits_k]
                    inv_s = 1.0 / sum(exps)
                    for d in range(hd):
                        val = 0.0
                        for idx_pos, j in enumerate(selected):
                            val += exps[idx_pos] * inv_s * kv_cache[i][j][1][d]
                        mqa_out[h_idx * hd + d] = val
                attn_out = matvec(tensors[p + "attn_output.weight"], mqa_out, H, nh * hd)

            streams = hc_write_mix(streams, tensors[p + "hc_attn_mix.weight"], tensors[p + "hc_attn_write.weight"], attn_out)

            dff = cfg["feed_forward_length"][i]
            eff = cfg["expert_feed_forward_length"][i]
            if dff > 0 or eff > 0:
                cur_f = hc_read_norm(streams, tensors[p + "hc_ffn_read.weight"], tensors[p + "ffn_norm.weight"])
                if dff > 0:
                    up = matvec(tensors[p + "ffn_up.weight"], cur_f, dff, H)
                    act = [relu_sqr_tanh_clamp(v, clamp) for v in up]
                    ffn_out = matvec(tensors[p + "ffn_down.weight"], act, H, dff)
                else:
                    E = cfg["num_experts"]
                    K = cfg["num_experts_per_tok"]
                    L = cfg["moe_latent_size"]
                    r_logits = matvec(tensors[p + "ffn_gate_inp.weight"], shortcut, E, H)
                    bias = tensors[p + "exp_probs_b.bias"]
                    probs = [sigmoid(x) for x in r_logits]
                    sel_scores = [probs[e] + bias[e] for e in range(E)]
                    order = sorted(range(E), key=lambda e: (-sel_scores[e], e))[:K]
                    ws = [probs[e] for e in order]
                    if cfg["expert_weights_norm"]:
                        s_w = sum(ws)
                        if s_w > 0.0:
                            ws = [w / s_w for w in ws]
                    ws = [w * cfg["expert_weights_scale"] for w in ws]

                    latent = matvec(tensors[p + "ffn_latent_down.weight"], shortcut, L, H)
                    lat_acc = [0.0] * L
                    up_e_all = tensors[p + "ffn_up_exps.weight"]
                    dn_e_all = tensors[p + "ffn_down_exps.weight"]
                    for idx_k, e in enumerate(order):
                        eu = up_e_all[e * eff * L : (e + 1) * eff * L]
                        ed = dn_e_all[e * L * eff : (e + 1) * L * eff]
                        h_e = matvec(eu, latent, eff, L)
                        h_e = [relu_sqr_tanh_clamp(v, clamp) for v in h_e]
                        o_e = matvec(ed, h_e, L, eff)
                        we = ws[idx_k]
                        for j in range(L):
                            lat_acc[j] += we * o_e[j]
                    lat_acc = rms_norm(lat_acc, tensors[p + "ffn_routed_norm.weight"], eps)
                    routed_out = matvec(tensors[p + "ffn_latent_up.weight"], lat_acc, H, L)

                    sh_u = matvec(tensors[p + "ffn_up_shexp.weight"], cur_f, eff, H)
                    sh_a = [relu_sqr_tanh_clamp(v, clamp) for v in sh_u]
                    sh_out = matvec(tensors[p + "ffn_down_shexp.weight"], sh_a, H, eff)
                    ffn_out = [routed_out[j] + sh_out[j] for j in range(H)]
                streams = hc_write_mix(streams, tensors[p + "hc_ffn_mix.weight"], tensors[p + "hc_ffn_write.weight"], ffn_out)

        h_final = hc_read_norm(streams, tensors["hc_head_read.weight"], tensors["output_norm.weight"])
        logits = matvec(tensors["output.weight"], h_final, cfg["vocab_size"], H)
        all_logits.append(logits)
    return all_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rng = random.Random(42)
    cfg = {
        "hidden": 128,
        "layers": 4,
        "vocab_size": 128,
        "max_ctx": 1024,
        "rms_norm_eps": 1e-5,
        "layer_norm_eps": 1e-6,
        "num_streams": 3,
        "relu_clamp": 16.0,
        "num_attention_heads": 4,
        "head_dim": 64,
        "indexer_n_heads": 2,
        "indexer_head_dim": 32,
        "indexer_top_k": 4,
        "ssm_n_group": 4,
        "ssm_d_state": 16,
        "ssm_d_inner": 64,
        "ssm_conv_kernel": 4,
        "ssm_householder_count": 3,
        "ssm_decay_min": 0.0,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "moe_latent_size": 64,
        "expert_weights_scale": 3.16,
        "expert_weights_norm": True,
        "router_bias_space": "score",
        "head_count_kv": [0, 0, 1, 0],
        "feed_forward_length": [256, 0, 0, 0],
        "expert_feed_forward_length": [0, 0, 128, 128],
    }

    H = cfg["hidden"]
    S = cfg["num_streams"]
    V = cfg["vocab_size"]
    Q = cfg["num_attention_heads"] * cfg["head_dim"]
    KV = cfg["head_dim"]
    IQ = cfg["indexer_n_heads"] * cfg["indexer_head_dim"]
    ID = cfg["indexer_head_dim"]
    IH = cfg["indexer_n_heads"]
    GH = cfg["ssm_n_group"]
    GD = cfg["ssm_d_state"]
    GV = cfg["ssm_d_inner"]
    GR = cfg["ssm_householder_count"]
    GK = cfg["ssm_conv_kernel"]
    G_QD = GH * GD
    G_KD = GR * G_QD
    G_VD = GR * GV
    G_CH = G_QD + G_KD + G_VD
    E = cfg["num_experts"]
    L = cfg["moe_latent_size"]

    # Order: (name, ne_tuple, float_data)
    tensor_list = []
    tensor_map = {}

    def add(name, ne, data):
        assert len(data) == math.prod(ne), (name, len(data), ne)
        tensor_list.append((name, ne, data))
        tensor_map[name] = data

    def hc_mix_init():
        # Near-identity mixing matrix with small off-diagonal coupling
        m = [0.0] * (S * S)
        for r in range(S):
            for c in range(S):
                m[r * S + c] = 0.95 if r == c else rng.gauss(0.0, 0.05)
        return m

    add("token_embd.weight", (H, V), rand_vec(rng, H * V, 0.2))
    add("output_norm.weight", (H,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(H)])
    add("hc_head_read.weight", (S,), [0.4, 0.3, 0.3])
    add("output.weight", (H, V), rand_vec(rng, H * V, 0.1))

    for i in range(cfg["layers"]):
        p = f"blk.{i}."
        add(p + "attn_norm.weight", (H,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(H)])
        add(p + "hc_attn_read.weight", (S,), [0.5 + rng.gauss(0.0, 0.05) for _ in range(S)])
        add(p + "hc_attn_write.weight", (S,), [0.3 + rng.gauss(0.0, 0.05) for _ in range(S)])
        add(p + "hc_attn_mix.weight", (S, S), hc_mix_init())

        if cfg["head_count_kv"][i] == 0:
            add(p + "attn_q.weight", (H, G_QD), rand_vec(rng, H * G_QD))
            add(p + "attn_k.weight", (H, G_KD), rand_vec(rng, H * G_KD))
            add(p + "attn_v.weight", (H, G_VD), rand_vec(rng, H * G_VD))
            add(p + "attn_output.weight", (GV, H), rand_vec(rng, GV * H))
            add(p + "attn_gate.weight", (H, GV), rand_vec(rng, H * GV))
            add(p + "ssm_conv1d.weight", (GK, G_CH), rand_vec(rng, GK * G_CH, 0.2))
            add(p + "ssm_alpha.weight", (H, GH), rand_vec(rng, H * GH))
            add(p + "ssm_beta.weight", (H, GH * GR), rand_vec(rng, H * GH * GR))
            add(p + "ssm_a.weight", (GH,), [-0.2 - abs(rng.gauss(0.0, 0.2)) for _ in range(GH)])
            add(p + "ssm_dt.bias", (GH,), rand_vec(rng, GH, 0.3))
            add(p + "ssm_norm.weight", (GV,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(GV)])
        else:
            add(p + "attn_q.weight", (H, Q), rand_vec(rng, H * Q))
            add(p + "attn_k.weight", (H, KV), rand_vec(rng, H * KV))
            add(p + "attn_v.weight", (H, KV), rand_vec(rng, H * KV))
            add(p + "attn_output.weight", (Q, H), rand_vec(rng, Q * H))
            add(p + "indexer.q_norm.weight", (H,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(H)])
            add(p + "indexer.q_norm.bias", (H,), rand_vec(rng, H, 0.05))
            add(p + "indexer.k_norm.weight", (ID,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(ID)])
            add(p + "indexer.k_norm.bias", (ID,), rand_vec(rng, ID, 0.05))
            add(p + "indexer.attn_q_b.weight", (H, IQ), rand_vec(rng, H * IQ))
            add(p + "indexer.attn_k.weight", (H, ID), rand_vec(rng, H * ID))
            add(p + "indexer.proj.weight", (H, IH), rand_vec(rng, H * IH, 0.2))

        dff = cfg["feed_forward_length"][i]
        eff = cfg["expert_feed_forward_length"][i]
        if dff > 0 or eff > 0:
            add(p + "ffn_norm.weight", (H,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(H)])
            add(p + "hc_ffn_read.weight", (S,), [0.4 + rng.gauss(0.0, 0.05) for _ in range(S)])
            add(p + "hc_ffn_write.weight", (S,), [0.3 + rng.gauss(0.0, 0.05) for _ in range(S)])
            add(p + "hc_ffn_mix.weight", (S, S), hc_mix_init())
            if dff > 0:
                add(p + "ffn_up.weight", (H, dff), rand_vec(rng, H * dff))
                add(p + "ffn_down.weight", (dff, H), rand_vec(rng, dff * H))
            else:
                add(p + "hc_moe_read.weight", (S,), [0.3 + rng.gauss(0.0, 0.05) for _ in range(S)])
                add(p + "ffn_pre_exp_norm.weight", (H,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(H)])
                add(p + "ffn_gate_inp.weight", (H, E), rand_vec(rng, H * E, 0.15))
                add(p + "exp_probs_b.bias", (E,), rand_vec(rng, E, 0.1))
                add(p + "ffn_latent_down.weight", (H, L), rand_vec(rng, H * L))
                add(p + "ffn_latent_up.weight", (L, H), rand_vec(rng, L * H))
                add(p + "ffn_routed_norm.weight", (L,), [1.0 + rng.gauss(0.0, 0.05) for _ in range(L)])
                add(p + "ffn_up_shexp.weight", (H, eff), rand_vec(rng, H * eff))
                add(p + "ffn_down_shexp.weight", (eff, H), rand_vec(rng, eff * H))
                add(p + "ffn_up_exps.weight", (L, eff, E), rand_vec(rng, L * eff * E))
                add(p + "ffn_down_exps.weight", (eff, L, E), rand_vec(rng, eff * L * E))

    # Write GGUF v3 (all F32 for exact conversion check)
    kvs = [
        ("general.architecture", 8, "nemochonk"),
        ("general.alignment", 4, 32),
        ("nemochonk.block_count", 4, cfg["layers"]),
        ("nemochonk.context_length", 4, cfg["max_ctx"]),
        ("nemochonk.embedding_length", 4, cfg["hidden"]),
        ("nemochonk.feed_forward_length", 9, (5, cfg["feed_forward_length"])),
        ("nemochonk.attention.head_count", 4, cfg["num_attention_heads"]),
        ("nemochonk.attention.head_count_kv", 9, (5, cfg["head_count_kv"])),
        ("nemochonk.attention.key_length", 4, cfg["head_dim"]),
        ("nemochonk.attention.value_length", 4, cfg["head_dim"]),
        ("nemochonk.attention.layer_norm_rms_epsilon", 6, cfg["rms_norm_eps"]),
        ("nemochonk.attention.layer_norm_epsilon", 6, cfg["layer_norm_eps"]),
        ("nemochonk.attention.indexer.head_count", 4, cfg["indexer_n_heads"]),
        ("nemochonk.attention.indexer.key_length", 4, cfg["indexer_head_dim"]),
        ("nemochonk.attention.indexer.top_k", 4, cfg["indexer_top_k"]),
        ("nemochonk.ssm.conv_kernel", 4, cfg["ssm_conv_kernel"]),
        ("nemochonk.ssm.group_count", 4, cfg["ssm_n_group"]),
        ("nemochonk.ssm.state_size", 4, cfg["ssm_d_state"]),
        ("nemochonk.ssm.time_step_rank", 4, cfg["ssm_n_group"]),
        ("nemochonk.ssm.inner_size", 4, cfg["ssm_d_inner"]),
        ("nemochonk.hyper_connection.count", 4, cfg["num_streams"]),
        ("nemochonk.expert_count", 4, cfg["num_experts"]),
        ("nemochonk.expert_used_count", 4, cfg["num_experts_per_tok"]),
        ("nemochonk.expert_shared_count", 4, cfg["num_shared_experts"]),
        ("nemochonk.expert_feed_forward_length", 9, (5, cfg["expert_feed_forward_length"])),
        ("nemochonk.expert_weights_scale", 6, cfg["expert_weights_scale"]),
        ("nemochonk.expert_weights_norm", 7, cfg["expert_weights_norm"]),
        ("nemochonk.moe_latent_size", 4, cfg["moe_latent_size"]),
        ("nemochonk.router_bias_space", 8, cfg["router_bias_space"]),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.padding_token_id", 4, 11),
    ]

    gguf_path = os.path.join(args.out_dir, "tiny_nemochonk.gguf")
    with open(gguf_path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensor_list), len(kvs)))
        for k, vt, val in kvs:
            write_kv(f, k, vt, val)
        offset = 0
        for name, ne, data in tensor_list:
            write_str(f, name)
            f.write(struct.pack("<I", len(ne)))
            for d in ne:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", 0, offset))  # type 0 = F32
            nbytes = len(data) * 4
            offset += nbytes
        # Pad to alignment 32
        pos = f.tell()
        pad = (32 - (pos % 32)) % 32
        if pad:
            f.write(b"\x00" * pad)
        for name, ne, data in tensor_list:
            f.write(struct.pack(f"<{len(data)}f", *data))

    # 8 tokens: exercises both dense MQA (pos 0..3) and sparse DSA top_k=4 (pos 4..7)!
    tokens = [1, 5, 17, 42, 7, 13, 99, 23]
    logits = run_fp32_reference(cfg, tensor_map, tokens)
    golden = {
        "tokens": tokens,
        "logits": logits,
        "config": cfg,
    }
    golden_path = os.path.join(args.out_dir, "golden.json")
    with open(golden_path, "w") as f:
        json.dump(golden, f)
    print(f"Wrote {gguf_path} ({os.path.getsize(gguf_path)} bytes) and {golden_path}")


if __name__ == "__main__":
    main()
