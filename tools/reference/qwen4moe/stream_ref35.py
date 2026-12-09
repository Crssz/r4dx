"""tools/reference/qwen4moe/stream_ref35.py  (docs/qwen4moe-gsq-rco.md, G0)

Layer-major bf16 reference of Qwen4-35B-A3B (the OpenUncensored bf16 checkpoint), built from HF transformers 5.26's own
qwen4_moe modules. Its outputs are the golden logprobs and the calibration statistics of the GSQ+RCO track.

How a run works. The weights (69 GB of linears plus the 41 GB engram table) fit in neither VRAM nor RAM, so layers are
processed in order:
- layer i is built on the meta device, filled from the safetensors, run over EVERY segment, then dropped;
- the residual streams of all segments [T, 4 * 2048] bf16 live in host RAM between layers;
- the PLE layer's n-gram rows come from the r4dx sidecar (`ngram_rows.SidecarNGramRows`) instead of the 41 GB
  nn.Embedding.

Everything else is HF's code: decoder layer, GDN, QSA with its indexer, hyper-connections, router and experts loop.

Two kinds of segment:
- eval (kl_corpus/chat_qwen4.json + tokens_qwen4.json): the final logits are written as
  <out>/golden/<seg>.logprobs.f16 plus <seg>.meta.json, in kl_report.py's format. Row i = log p(next | ids[0..i]),
  computed as an fp32 log_softmax and stored as fp16.
- calib (gen_corpus.py samples.jsonl: self-generated text rendered with the chat template): each layer's input
  statistics are accumulated in fp32 and divided by the row count, so each H is a mean. They are written to
  <out>/hess/L{ii}.pt:
    H_gu  [E, 2048, 2048]  over the tokens routed to expert e (the input of gate_up_proj[e])
    H_dn  [E, 512, 512]    over silu(gate) * up of those tokens (the input of down_proj[e])
    n_gu  [E]              routed rows per expert
    H_in  [2048, 2048]     the attention input (GDN in_proj_qkv / in_proj_z, QSA q_proj share it)
    H_out [K, K]           the input of GDN out_proj / QSA o_proj
  and <out>/hess/head.pt holds H of lm_head's input (the mixer output).

The run can be resumed. Every --ckpt-every layers, the residuals are saved to <out>/state/ (resid.pt + state.json);
a re-run continues from there and skips layers whose L{ii}.pt already exists.

GPU (device 1 only, with the production server stopped):

    $env:HIP_VISIBLE_DEVICES='1'; D:\\venvs\\r4dx-qwen4-ref\\Scripts\\python.exe -I tools\\reference\\qwen4moe\\stream_ref35.py `
        --out E:\\models\\r4dx\\q4gsq\\ref --calib E:\\models\\r4dx\\q4gsq\\calib\\samples.jsonl

`--max-layers N` / `--max-calib-tokens N` / `--eval-only` are for smoke runs. A --max-layers run is NOT a golden.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from common import raw_safetensors_header, raw_safetensors_read, resolve_device, sha256_file  # noqa: E402
from qwen4moe.ngram_ids import NGramHash  # noqa: E402
from qwen4moe.ngram_rows import SidecarNGramRows  # noqa: E402

MODEL_DIR = Path(r"E:\models\OpenUncensored\Qwen4-35B-A3B-Uncensored")
SIDECAR = Path(r"E:\models\r4dx\qwen4-35b-a3b-uncensored.r4dx-ngram")
KL_DIR = Path(__file__).resolve().parents[1] / "kl_corpus"
LM = "model.language_model."
LOGPROB_CLAMP = -1e4


# ---------------------------------------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------------------------------------


class Ckpt:
    def __init__(self, model_dir: Path):
        self.dir = model_dir
        self.map: dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text("utf-8"))["weight_map"]
        self._hdr: dict[str, tuple[dict, int]] = {}

    def _file(self, name: str):
        f = self.map[name]
        if f not in self._hdr:
            self._hdr[f] = raw_safetensors_header(self.dir / f)
        return self.dir / f, self._hdr[f]

    def get(self, name: str) -> torch.Tensor:
        path, hdr = self._file(name)
        return raw_safetensors_read(path, name, hdr)

    def rows(self, name: str, row_ids: list[int]) -> torch.Tensor:
        path, (hdr, off) = self._file(name)
        ent = hdr[name]
        cols = ent["shape"][1]
        out = torch.empty((len(row_ids), cols), dtype=torch.bfloat16)
        buf = out.view(torch.uint8).reshape(len(row_ids), cols * 2).numpy()
        base = off + ent["data_offsets"][0]
        with open(path, "rb", buffering=0) as f:
            for k in np.argsort(np.asarray(row_ids), kind="stable"):
                f.seek(base + int(row_ids[k]) * cols * 2)
                if f.readinto(memoryview(buf[k])) != cols * 2:
                    raise EOFError(f"{name} row {row_ids[k]}")
        return out


def load_module(ck: Ckpt, module: nn.Module, prefix: str, device, skip=()) -> None:
    for name, p in list(module.named_parameters()) + list(module.named_buffers()):
        if any(name.startswith(s) for s in skip):
            continue
        t = ck.get(prefix + name)
        if tuple(t.shape) != tuple(p.shape):
            raise ValueError(f"{prefix + name}: checkpoint {tuple(t.shape)} vs module {tuple(p.shape)}")
        with torch.no_grad():
            p.copy_(t.to(device=device, dtype=p.dtype))
        p.requires_grad_(False)


# ---------------------------------------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------------------------------------


def eval_segments() -> list[dict]:
    segs = []
    chat = json.loads((KL_DIR / "chat_qwen4.json").read_text("utf-8"))
    for s in chat["segments"]:
        segs.append({"name": s["name"], "kind": "eval", "ids": [int(t) for t in s["token_ids"]],
                     "score_mask": s["score_mask"], "group": s["group"]})
    raw = json.loads((KL_DIR / "tokens_qwen4.json").read_text("utf-8"))
    for s in raw["segments"]:
        segs.append({"name": "raw_" + s["name"], "kind": "eval", "ids": [int(t) for t in s["token_ids"]],
                     "score_mask": None, "group": s["name"]})
    return segs


def calib_segments(path: Path, tok_dir: Path, max_tokens: int, seg_len: int, holdout_every: int = 20,
                   search_len: int = 1024, max_search: int = 12) -> tuple[list[dict], list[dict]]:
    """(calib, search). Every `holdout_every`-th sample in id order goes to the SEARCH set (G2's held-out scoring
    text, never in H), truncated to its first `search_len` tokens, at most `max_search` of them."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    segs, search, total = [], [], 0
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    lines = [r for r in lines if not r.get("rejected")]
    lines.sort(key=lambda r: r["id"])
    for n_line, r in enumerate(lines):
        if r["format"] == "raw":
            ids = tok.encode(r["text"], add_special_tokens=False)
        else:
            msgs = []
            for m in r["messages"]:
                m = dict(m)
                if m.get("reasoning_content") is not None:
                    m["reasoning_content"] = m["reasoning_content"]
                msgs.append(m)
            kw = {} if r.get("enable_thinking", True) else {"reasoning_effort": "off"}
            out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, **kw)
            ids = list(out if isinstance(out, list) else out["input_ids"])
        if holdout_every and n_line % holdout_every == holdout_every // 2:
            if len(search) < max_search and len(ids) >= 128:
                search.append({"name": "search_" + r["id"].replace("/", "_"), "kind": "search", "ids": ids[:search_len],
                               "group": r["category"]})
            continue
        if max_tokens and total >= max_tokens:
            continue
        for a in range(0, len(ids), seg_len):
            piece = ids[a:a + seg_len]
            if len(piece) < 64:
                continue
            segs.append({"name": f"{r['id'].replace('/', '_')}_{a // seg_len}", "kind": "calib", "ids": piece})
            total += len(piece)
    return segs, search


# ---------------------------------------------------------------------------------------------------------
# the reference
# ---------------------------------------------------------------------------------------------------------


class Ref:
    def __init__(self, args, device):
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

        self.args, self.device = args, device
        self.ck = Ckpt(args.model_dir)
        self.cfg_dict = json.loads((args.model_dir / "config.json").read_text("utf-8"))
        cfg = Qwen4MoeConfig(**{k: v for k, v in self.cfg_dict.items() if k != "quantization_config"})
        self.tc = cfg.text_config
        self.tc._attn_implementation = "sdpa"
        self.tc._experts_implementation = "eager"
        self.n_layers = self.tc.num_hidden_layers
        self.E = self.tc.num_experts
        self.hidden = self.tc.hidden_size
        self.hc = self.tc.hc_count
        self.inter = self.tc.moe_intermediate_size
        self.ngram_hash = NGramHash.from_config(self.cfg_dict, ple_layer_index=0)
        self.ngram = SidecarNGramRows(args.sidecar, self.ngram_hash)
        self._rotary = None
        self.collect = False      # accumulate H for the current segment
        self.H = None             # dict of fp32 accumulators on the device

    # -- pieces ------------------------------------------------------------------------------------------

    def embed(self, ids: list[int]) -> torch.Tensor:
        uniq = sorted(set(ids))
        rows = self.ck.rows(LM + "embed_tokens.weight", uniq)
        pos = {t: k for k, t in enumerate(uniq)}
        return rows[torch.tensor([pos[t] for t in ids])]

    def rotary(self):
        if self._rotary is None:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

            self._rotary = Qwen4MoeTextRotaryEmbedding(self.tc).to(self.device)
        return self._rotary

    def ngram_embedding(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_np = input_ids.reshape(-1).cpu().numpy()
        gids, _ = self.ngram_hash.ngram_ids(ids_np)
        rows = self.ngram.rows(gids)  # [T, heads, head_dim] bf16
        return rows.flatten(-2).unsqueeze(0).to(self.device, DT)

    def experts_forward(self, experts):
        ref = self

        def forward(hidden_states, top_k_index, top_k_weights):
            final = torch.zeros_like(hidden_states)
            with torch.no_grad():
                mask = F.one_hot(top_k_index, num_classes=experts.num_experts + 1).permute(2, 1, 0)
                hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
            for e_t in hit:
                e = int(e_t[0])
                if e == experts.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(mask[e])
                x = hidden_states[token_idx]
                gate, up = F.linear(x, experts.gate_up_proj[e]).chunk(2, dim=-1)
                z = experts.act_fn(gate) * up
                if ref.collect:
                    xf, zf = x.float(), z.float()
                    ref.H["H_gu"][e].addmm_(xf.T, xf)
                    ref.H["H_dn"][e].addmm_(zf.T, zf)
                    ref.H["n_gu"][e] += x.shape[0]
                y = F.linear(z, experts.down_proj[e]) * top_k_weights[token_idx, top_k_pos, None]
                final.index_add_(0, token_idx, y.to(final.dtype))
            return final

        return forward

    def build_layer(self, i: int) -> nn.Module:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

        old = torch.get_default_dtype()
        torch.set_default_dtype(DT)
        try:
            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(self.tc, i)
        finally:
            torch.set_default_dtype(old)
        skip = ()
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = None
            layer.ple.ple_embedding.forward = lambda input_ids, cache=None, **kw: self.ngram_embedding(input_ids)
            skip = ("ple.ple_embedding.ngram_embedding",)
        layer.to_empty(device=self.device)
        load_module(self.ck, layer, f"{LM}layers.{i}.", self.device, skip=skip)
        if layer.ple is not None:  # its buffers come from the checkpoint too; recompute nothing
            pass
        layer.mlp.experts.forward = self.experts_forward(layer.mlp.experts)
        layer.eval()
        # dense H hooks (calibration only)
        if layer.layer_type == "linear_attention":
            in_mod, out_mod = layer.linear_attn.in_proj_qkv, layer.linear_attn.out_proj
        else:
            in_mod, out_mod = layer.self_attn.q_proj, layer.self_attn.o_proj

        def hook(key):
            def pre(m, args):
                if self.collect:
                    x = args[0].reshape(-1, args[0].shape[-1]).float()
                    self.H[key].addmm_(x.T, x)
                    self.H["n_" + key] += x.shape[0]
            return pre

        in_mod.register_forward_pre_hook(hook("H_in"))
        out_mod.register_forward_pre_hook(hook("H_out"))
        layer._r4dx_out_k = out_mod.in_features
        return layer

    def new_H(self, out_k: int) -> dict:
        d = self.device
        return {"H_gu": torch.zeros(self.E, self.hidden, self.hidden, device=d),
                "H_dn": torch.zeros(self.E, self.inter, self.inter, device=d),
                "n_gu": torch.zeros(self.E, dtype=torch.float64, device=d),
                "H_in": torch.zeros(self.hidden, self.hidden, device=d), "n_H_in": torch.zeros((), dtype=torch.float64, device=d),
                "H_out": torch.zeros(out_k, out_k, device=d), "n_H_out": torch.zeros((), dtype=torch.float64, device=d)}

    def run_segment_layer(self, layer: nn.Module, ids: list[int], resid_cpu: torch.Tensor) -> torch.Tensor:
        from transformers.masking_utils import create_compression_mask

        x = resid_cpu.to(self.device, DT).unsqueeze(0)  # [1, T, hc*hidden]
        T = x.shape[1]
        emb_like = x[..., : self.hidden]
        pos = torch.arange(T, device=self.device).view(1, 1, -1).expand(3, 1, -1)
        pe = self.rotary()(emb_like, pos)
        cmask = create_compression_mask(config=self.tc, inputs_embeds=emb_like, attention_mask=None, cache=None)
        ple_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        y = layer(x, position_embeddings=pe, attention_mask=cmask, conv_mask=None, cache=None, ple_input_ids=ple_ids)
        return y[0].to("cpu", DT)


def save_H(H: dict, path: Path) -> dict:
    out, stats = {}, {}
    n = H["n_gu"].clamp_min(1).to(torch.float32)
    out["H_gu"] = (H["H_gu"] / n.view(-1, 1, 1)).cpu()
    out["H_dn"] = (H["H_dn"] / n.view(-1, 1, 1)).cpu()
    out["n_gu"] = H["n_gu"].cpu()
    for k in ("H_in", "H_out"):
        out[k] = (H[k] / max(float(H["n_" + k]), 1.0)).cpu()
        out["n_" + k] = float(H["n_" + k])
    tmp = path.with_suffix(".tmp")
    torch.save(out, tmp)
    os.replace(tmp, path)
    stats["experts_min_rows"] = int(H["n_gu"].min())
    stats["experts_median_rows"] = int(H["n_gu"].median())
    stats["experts_zero_rows"] = int((H["n_gu"] == 0).sum())
    return stats


# R4DX_REF_DTYPE=fp32: the whole forward in fp32 (the noise-floor control of the bf16 goldens)
DT = torch.float32 if os.environ.get("R4DX_REF_DTYPE", "bf16") == "fp32" else torch.bfloat16


def write_logprobs(ref: Ref, seg: dict, hidden: torch.Tensor, head_w: torch.Tensor, gold: Path, run_meta: dict) -> dict:
    ids = seg["ids"]
    T, V = len(ids), head_w.shape[0]
    bin_path = gold / f"{seg['name']}.logprobs.f16"
    nll, n_sc, worst = 0.0, 0, 0.0
    with open(bin_path, "wb") as f:
        for s in range(0, T - 1, 128):
            e = min(s + 128, T - 1)
            lg = F.linear(hidden[s:e].float(), head_w.float())
            lp = torch.log_softmax(lg, dim=-1).clamp_min(LOGPROB_CLAMP).to(torch.float16)
            worst = max(worst, torch.logsumexp(lp.float(), dim=-1).abs().max().item())
            tgt = torch.as_tensor(ids[s + 1:e + 1], device=lp.device)
            nll -= lp[torch.arange(e - s, device=lp.device), tgt].float().sum().item()
            n_sc += e - s
            f.write(np.ascontiguousarray(lp.cpu().numpy()).tobytes())
    expect = (T - 1) * V * 2
    if bin_path.stat().st_size != expect:
        raise RuntimeError(f"{bin_path}: {bin_path.stat().st_size} bytes, expected {expect}")
    from qwen4moe.ref import token_ids_sha256

    meta = {"T": T, "V": V, "dtype": "float16", "rows": T - 1, "source": "reference", "torch_dtype": str(DT).replace("torch.", ""),
            "sha256_of_token_ids_json": token_ids_sha256(ids), "segment": seg["name"], "group": seg.get("group"),
            "model_dir": str(ref.args.model_dir), "impl": "qwen4moe-35b-stream-hf526-sdpa",
            "logits_mode": "fp32", "logprob_clamp": LOGPROB_CLAMP,
            "row_semantics": "row i = log_softmax(logits at position i) = log p(next | token_ids[0..i]), fp32 then fp16",
            "max_abs_logsumexp_fp16": worst, "mean_nll_next_token": nll / max(n_sc, 1),
            "perplexity": math.exp(nll / max(n_sc, 1)), "score_mask": seg.get("score_mask"),
            "n_layers": ref.n_layers if not ref.args.max_layers else ref.args.max_layers,
            "debug_max_layers": ref.args.max_layers, "ngram": ref.ngram.describe(),
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(), **run_meta}
    (gold / f"{seg['name']}.meta.json").write_text(json.dumps(meta, indent=1), "utf-8")
    return meta


# ---------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--sidecar", type=Path, default=SIDECAR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", type=Path, default=None, help="gen_corpus.py samples.jsonl")
    ap.add_argument("--max-calib-tokens", type=int, default=0)
    ap.add_argument("--seg-len", type=int, default=4096)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--max-layers", type=int, default=None, help="smoke: first N layers only (NOT a golden)")
    ap.add_argument("--max-eval-segments", type=int, default=0, help="smoke: first N eval segments only")
    ap.add_argument("--ckpt-every", type=int, default=4)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    torch.set_grad_enabled(False)
    out = args.out
    (out / "golden").mkdir(parents=True, exist_ok=True)
    (out / "hess").mkdir(parents=True, exist_ok=True)
    (out / "state").mkdir(parents=True, exist_ok=True)
    ref = Ref(args, device)
    n_layers = args.max_layers or ref.n_layers

    segs = eval_segments()
    if args.max_eval_segments:
        segs = segs[: args.max_eval_segments]
    if args.calib and not args.eval_only:
        cal, search = calib_segments(args.calib, args.model_dir / "tokenizer-compat", args.max_calib_tokens, args.seg_len)
        segs += search + cal
    search_idx = [k for k, s in enumerate(segs) if s["kind"] == "search"]
    (out / "search").mkdir(parents=True, exist_ok=True)
    n_cal = sum(len(s["ids"]) for s in segs if s["kind"] == "calib")
    n_ev = sum(len(s["ids"]) for s in segs if s["kind"] == "eval")
    print(f"[stream35] {len(segs)} segments: eval {n_ev} tokens, calib {n_cal} tokens; {n_layers} layers on {device}",
          flush=True)
    (out / "segments.json").write_text(json.dumps([{k: v for k, v in s.items() if k != "score_mask"} for s in segs]), "utf-8")

    state_p = out / "state" / "state.json"
    start = 0
    if state_p.exists():
        st = json.loads(state_p.read_text("utf-8"))
        if st["n_segments"] != len(segs) or st["tokens"] != n_cal + n_ev:
            raise SystemExit("state/ does not match this run's segments; delete it to restart")
        start = st["layers_done"]
        resid = torch.load(out / "state" / "resid.pt")
        print(f"[stream35] resumed after layer {start - 1}", flush=True)
    else:
        resid = [ref.embed(s["ids"]).repeat(1, ref.hc) for s in segs]

    t_all = time.perf_counter()
    for i in range(start, n_layers):
        t0 = time.perf_counter()
        layer = ref.build_layer(i)
        hess_p = out / "hess" / f"L{i:02d}.pt"
        want_H = not args.eval_only and n_cal > 0 and not hess_p.exists()
        if want_H:
            ref.H = ref.new_H(layer._r4dx_out_k)
        if search_idx:  # G2 restarts a candidate's forward from layer i's input
            torch.save([resid[k] for k in search_idx], out / "search" / f"resid_L{i:02d}.pt")
        for k, s in enumerate(segs):
            ref.collect = want_H and s["kind"] == "calib"
            resid[k] = ref.run_segment_layer(layer, s["ids"], resid[k])
        ref.collect = False
        stats = {}
        if want_H:
            stats = save_H(ref.H, hess_p)
            ref.H = None
        del layer
        torch.cuda.empty_cache() if device.type == "cuda" else None
        print(f"[stream35] layer {i:2d} ({ref.tc.layer_types[i]}) {time.perf_counter() - t0:6.1f}s {stats}", flush=True)
        if (i + 1) % args.ckpt_every == 0 and i + 1 < n_layers:
            torch.save(resid, out / "state" / "resid.tmp")
            os.replace(out / "state" / "resid.tmp", out / "state" / "resid.pt")
            state_p.write_text(json.dumps({"layers_done": i + 1, "n_segments": len(segs), "tokens": n_cal + n_ev}), "utf-8")

    if search_idx:
        torch.save([resid[k] for k in search_idx], out / "search" / f"resid_L{n_layers:02d}.pt")
        (out / "search" / "segments.json").write_text(json.dumps([segs[k] for k in search_idx]), "utf-8")

    # mixer + head
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    old = torch.get_default_dtype()
    torch.set_default_dtype(DT)
    with torch.device("meta"):
        mixer = Qwen4MoeTextGatedResidual(ref.tc, use_combine=False)
    torch.set_default_dtype(old)
    mixer.to_empty(device=device)
    load_module(ref.ck, mixer, LM + "hyper_connection_mixer.", device)
    head_w = ref.ck.get("lm_head.weight").to(device)
    H_head = torch.zeros(ref.hidden, ref.hidden, device=device)
    n_head = 0
    run_meta = {"calib_tokens": n_cal, "transformers": __import__("transformers").__version__, "torch": torch.__version__}
    for k, s in enumerate(segs):
        h = mixer(resid[k].to(device, DT).unsqueeze(0))[0]
        if s["kind"] in ("eval", "search"):
            gdir = out / ("golden" if s["kind"] == "eval" else "search")
            m = write_logprobs(ref, s, h, head_w, gdir, run_meta)
            print(f"[stream35] {s['kind']} {s['name']:24s} T={m['T']:5d} ppl={m['perplexity']:.3f}", flush=True)
        elif not args.eval_only:
            hf = h.float()
            H_head.addmm_(hf.T, hf)
            n_head += hf.shape[0]
    if n_head:
        torch.save({"H": (H_head / n_head).cpu(), "n": n_head}, out / "hess" / "head.pt")
    (out / "run.json").write_text(json.dumps({
        "model_dir": str(args.model_dir), "config_sha256": sha256_file(args.model_dir / "config.json"),
        "sidecar": str(args.sidecar), "n_layers": n_layers, "debug_max_layers": args.max_layers,
        "eval_tokens": n_ev, "calib_tokens": n_cal, "seg_len": args.seg_len, "seconds": time.perf_counter() - t_all,
        **run_meta}, indent=1), "utf-8")
    print(f"[stream35] done in {time.perf_counter() - t_all:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
