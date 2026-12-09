"""tools/reference/qwen4moe/capture35.py  (docs/qwen4moe-trellis425.md section 6: data-parallel capture)

Expert Hessians and bf16 goldens of a Qwen4-35B-A3B bf16 checkpoint (fused experts), from ONE layer-major streamed pass per
rank: `--rank r --world 2` takes its share of the segments (greedy by tokens over eval + calib, the same split on both ranks),
so rank 0 on GPU 0 and rank 1 on GPU 1 run at the same time and share nothing but the disk. The residuals of different
segments never meet, so each rank's sums are exact partial sums of the full corpus.

The model is `stream_ref35.Ref` (HF transformers' own qwen4_moe decoder layer, the PLE n-gram rows from the r4dx sidecar).
Per layer, rank r writes <out>/partial/L{ii}.r{r}.pt with UNNORMALIZED fp32 sums:
    S_gu [E, H, H]  sum of x x^T over the tokens routed to expert e (the input of gate_up_proj[e]);
    S_dn [E, I, I]  sum of z z^T, z = silu(gate) * up (the input of down_proj[e]);
    n    [E]        routed rows per expert;
    sq_in [H] / t_in, sq_h [I] / pairs: the second moments of the fallback rule (hessian_q4.py FORMULA);
    probe_x [E, P, H] bf16, probe_key [E, P], probe_n [E]: a reservoir of routed rows per expert (random priority keys).
`merge35.py` adds the ranks of a layer and writes the hessian_q4.py contract (`.hess`, hessian.json, routing_counts.json,
L{ii}.probe.safetensors, DONE.json) that oracle_q4.py reads. Dense projections stay 8-bit (no dense Hessians).

The eval segments (kl_corpus chat_qwen4.json with score_mask + tokens_qwen4.json) ride along with no taps, and the final
mixer + lm_head writes their logprobs to <out>/golden in kl_report's format.

    $env:HIP_VISIBLE_DEVICES='0'; python -I tools\\reference\\qwen4moe\\capture35.py --rank 0 --world 2 --out E:\\models\\r4dx\\q4abl\\cap
    $env:HIP_VISIBLE_DEVICES='1'; python -I tools\\reference\\qwen4moe\\capture35.py --rank 1 --world 2 --out E:\\models\\r4dx\\q4abl\\cap

Resumable: residuals are saved every --ckpt-every layers to <out>/state.r{r}/; a re-run continues after the last saved layer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import stream_ref35 as sr  # noqa: E402
from common import resolve_device  # noqa: E402

MODEL_DIR = Path(r"E:\models\orcarouter\Qwen4-35B-A3B-abliterated")
SIDECAR = Path(r"D:\models\r4dx\qwen4-35b-a3b-abl.r4dx-ngram")
CALIB = Path(r"E:\models\r4dx\q4gsq\calib\samples.jsonl")


def split_segments(segs: list[dict], world: int) -> list[int]:
    """rank of every segment: longest first onto the rank with the fewest tokens (deterministic)."""
    load = [0] * world
    rank = [0] * len(segs)
    for k in sorted(range(len(segs)), key=lambda k: (-len(segs[k]["ids"]), k)):
        r = min(range(world), key=lambda r: (load[r], r))
        rank[k] = r
        load[r] += len(segs[k]["ids"])
    return rank


class CaptureRef(sr.Ref):
    def __init__(self, args, device, probe_rows: int, seed: int):
        super().__init__(args, device)
        self.P = probe_rows
        self.seed = seed
        self.acc = None

    def new_acc(self, layer: int) -> dict:
        d, E, H, I, P = self.device, self.E, self.hidden, self.inter, self.P
        g = torch.Generator(device=d)
        g.manual_seed(self.seed * 1000 + layer)
        return {"S_gu": torch.zeros(E, H, H, device=d), "S_dn": torch.zeros(E, I, I, device=d),
                "n": torch.zeros(E, dtype=torch.int64, device=d),
                "sq_in": torch.zeros(H, dtype=torch.float64, device=d), "t_in": 0,
                "sq_h": torch.zeros(I, dtype=torch.float64, device=d), "pairs": 0,
                "probe_x": torch.zeros(E, P, H, dtype=torch.bfloat16, device=d),
                "probe_key": torch.full((E, P), -1.0, device=d), "gen": g}

    def experts_forward(self, experts):
        ref = self

        def forward(hidden_states, top_k_index, top_k_weights):
            final = torch.zeros_like(hidden_states)
            a = ref.acc if ref.collect else None
            if a is not None:
                a["sq_in"] += hidden_states.double().pow(2).sum(0)
                a["t_in"] += int(hidden_states.shape[0])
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
                if a is not None:
                    xf, zf = x.float(), z.float()
                    a["S_gu"][e].addmm_(xf.T, xf)
                    a["S_dn"][e].addmm_(zf.T, zf)
                    a["n"][e] += x.shape[0]
                    a["sq_h"] += zf.double().pow(2).sum(0)
                    a["pairs"] += int(x.shape[0])
                    keys = torch.rand(x.shape[0], device=x.device, generator=a["gen"])
                    allk = torch.cat([a["probe_key"][e], keys])
                    allx = torch.cat([a["probe_x"][e], x.to(torch.bfloat16)])
                    top = torch.topk(allk, ref.P).indices
                    a["probe_key"][e] = allk[top]
                    a["probe_x"][e] = allx[top]
                y = F.linear(z, experts.down_proj[e]) * top_k_weights[token_idx, top_k_pos, None]
                final.index_add_(0, token_idx, y.to(final.dtype))
            return final

        return forward

    def new_H(self, out_k: int) -> dict:
        # the dense pre-hooks of stream_ref35 still fire; give them throwaway accumulators (dense stays 8-bit)
        d = self.device
        return {"H_in": torch.zeros(self.hidden, self.hidden, device=d), "n_H_in": torch.zeros((), dtype=torch.float64, device=d),
                "H_out": torch.zeros(out_k, out_k, device=d), "n_H_out": torch.zeros((), dtype=torch.float64, device=d)}


def save_partial(acc: dict, path: Path, rank: int, layer: int) -> dict:
    probe_n = (acc["probe_key"] >= 0).sum(1).to(torch.int32)
    doc = {"rank": rank, "layer": layer, "S_gu": acc["S_gu"].cpu(), "S_dn": acc["S_dn"].cpu(), "n": acc["n"].cpu(),
           "sq_in": acc["sq_in"].cpu(), "t_in": acc["t_in"], "sq_h": acc["sq_h"].cpu(), "pairs": acc["pairs"],
           "probe_x": acc["probe_x"].cpu(), "probe_key": acc["probe_key"].cpu(), "probe_n": probe_n.cpu()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(doc, tmp)
    os.replace(tmp, path)
    n = doc["n"]
    return {"tokens": doc["t_in"], "min_routed": int(n.min()), "median_routed": int(n.median()), "zero": int((n == 0).sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--sidecar", type=Path, default=SIDECAR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", type=Path, default=CALIB)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--max-calib-tokens", type=int, default=0)
    ap.add_argument("--seg-len", type=int, default=4096)
    ap.add_argument("--probe-rows", type=int, default=128, help="reservoir rows per expert per rank")
    ap.add_argument("--max-layers", type=int, default=None, help="smoke: first N layers only (NOT a golden)")
    ap.add_argument("--max-eval-segments", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=4)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    torch.set_grad_enabled(False)
    if device.type == "cuda":  # torch 2.15+rocm10.2: the flash / mem-efficient SDPA kernels have no gfx1201 image
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    out, r = args.out, args.rank
    tag = f"[cap35 r{r}]"
    (out / "golden").mkdir(parents=True, exist_ok=True)
    (out / "partial").mkdir(parents=True, exist_ok=True)
    state_dir = out / f"state.r{r}"
    state_dir.mkdir(parents=True, exist_ok=True)
    ref = CaptureRef(args, device, args.probe_rows, seed=r + 1)
    n_layers = args.max_layers or ref.n_layers

    segs = [] if args.no_eval else sr.eval_segments()
    if args.max_eval_segments:
        segs = segs[: args.max_eval_segments]
    cal, _ = sr.calib_segments(args.calib, args.model_dir / "tokenizer-compat", args.max_calib_tokens, args.seg_len,
                               max_search=0)
    segs += cal
    owner = split_segments(segs, args.world)
    if r == 0:
        (out / "segments.json").write_text(json.dumps(
            [{"name": s["name"], "kind": s["kind"], "tokens": len(s["ids"]), "rank": owner[k]} for k, s in enumerate(segs)]),
            "utf-8")
    segs = [s for k, s in enumerate(segs) if owner[k] == r]
    n_cal = sum(len(s["ids"]) for s in segs if s["kind"] == "calib")
    n_ev = sum(len(s["ids"]) for s in segs if s["kind"] == "eval")
    print(f"{tag} {len(segs)} segments: eval {n_ev} tokens, calib {n_cal} tokens; {n_layers} layers on {device}", flush=True)

    state_p = state_dir / "state.json"
    start = 0
    if state_p.exists():
        st = json.loads(state_p.read_text("utf-8"))
        if st["n_segments"] != len(segs) or st["tokens"] != n_cal + n_ev:
            raise SystemExit(f"{state_dir} does not match this run's segments; delete it to restart")
        start = st["layers_done"]
        resid = torch.load(state_dir / "resid.pt")
        print(f"{tag} resumed after layer {start - 1}", flush=True)
    else:
        resid = [ref.embed(s["ids"]).repeat(1, ref.hc) for s in segs]

    t_all = time.perf_counter()
    for i in range(start, n_layers):
        t0 = time.perf_counter()
        layer = ref.build_layer(i)
        part_p = out / "partial" / f"L{i:02d}.r{r}.pt"
        done_p = out / "hessian" / f"L{i:02d}" / "DONE.json"
        want = n_cal > 0 and not part_p.exists() and not done_p.exists()
        if want:
            ref.acc = ref.new_acc(i)
            ref.H = ref.new_H(layer._r4dx_out_k)
        for k, s in enumerate(segs):
            ref.collect = want and s["kind"] == "calib"
            resid[k] = ref.run_segment_layer(layer, s["ids"], resid[k])
        ref.collect = False
        stats = {}
        if want:
            stats = save_partial(ref.acc, part_p, r, i)
            ref.acc = ref.H = None
        del layer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{tag} layer {i:2d} ({ref.tc.layer_types[i]}) {time.perf_counter() - t0:6.1f}s {stats}", flush=True)
        if (i + 1) % args.ckpt_every == 0 and i + 1 < n_layers:
            torch.save(resid, state_dir / "resid.tmp")
            os.replace(state_dir / "resid.tmp", state_dir / "resid.pt")
            state_p.write_text(json.dumps({"layers_done": i + 1, "n_segments": len(segs), "tokens": n_cal + n_ev}), "utf-8")

    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        mixer = Qwen4MoeTextGatedResidual(ref.tc, use_combine=False)
    torch.set_default_dtype(old)
    mixer.to_empty(device=device)
    sr.load_module(ref.ck, mixer, sr.LM + "hyper_connection_mixer.", device)
    head_w = ref.ck.get("lm_head.weight").to(device)
    run_meta = {"calib_tokens_rank": n_cal, "rank": r, "world": args.world,
                "transformers": __import__("transformers").__version__, "torch": torch.__version__}
    for k, s in enumerate(segs):
        if s["kind"] != "eval":
            continue
        h = mixer(resid[k].to(device).unsqueeze(0))[0]
        m = sr.write_logprobs(ref, s, h, head_w, out / "golden", run_meta)
        print(f"{tag} eval {s['name']:24s} T={m['T']:5d} ppl={m['perplexity']:.3f}", flush=True)
    (out / f"run.r{r}.json").write_text(json.dumps({
        "model_dir": str(args.model_dir), "sidecar": str(args.sidecar), "n_layers": n_layers, "debug_max_layers": args.max_layers,
        "eval_tokens": n_ev, "calib_tokens": n_cal, "seg_len": args.seg_len, "seconds": time.perf_counter() - t_all,
        **run_meta}, indent=1), "utf-8")
    (state_dir / "resid.pt").unlink(missing_ok=True)
    print(f"{tag} done in {time.perf_counter() - t_all:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
