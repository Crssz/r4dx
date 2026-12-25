# Muse Glimmer 1.5-30B in r4dx

Status 2026-12-20: **text-only inference works end to end** on the language model: converter (bf16 / w4a16 / w8a16),
one-GPU and `--tp 2` serving, CLI + OpenAI-compatible server, recipient-channel thinking, `<atem:function_calls>`
tool calls, `reasoning_effort` levels. The design, task list and measured facts are [glimmer-plan.md](glimmer-plan.md).

## Architecture

`meta-models/Muse-Glimmer-1.5-30B` (Apache 2.0, knowledge cutoff 2026-02-28) is a dense 29.6 B multimodal causal LM;
r4dx serves its 27.8 B text trunk (`MuseGlimmerForConditionalGeneration`): 52 layers, hidden 6656, a repeating
3 sliding + 1 global rhythm (layer 3, 7, …, 51 are global; 13 global + 39 sliding layers), gated GQA attention
(32 q / 2 kv heads, head_dim 128, GQA 16, sliding window 2048), SwiGLU MLP (I = 19968), vocab 202048, untied head.

Per layer (HF `MuseGlimmerTextDecoderLayer`): centered (1 + w) input / post-attention / pre-FFN / post-FFN RMSNorms
(eps 1e-5 pre, 1e-8 post), weightless per-head QK RMSNorm with q x 3.87, rotate-half RoPE theta 500000 on sliding
layers only (global layers are NoPE), softmax at 3.87/sqrt(128) with a causal + sliding-window mask, `attn_out x
sigmoid(gate_proj(x))`, SwiGLU MLP. The embedding has a weightless RMSNorm, the final norm is plain (x * w), and the
logits are `20 * tanh(0.1961161 * x / 20)` (output_multiplier, softcapping 20). The 1.8 B ViT perception encoder is
NOT converted (text prompts only; image/video content parts are refused).

It is a seventh `TextModel` family (`Arch::kGlimmer`: `GlimmerModel`, `GlimmerTpModel`), a copy-adapt of the dense
Llama engine with the sandwich norms, the attention gate and the windowed NoPE-global attention; the other families
are untouched.

## Container

```powershell
r4dx-convert --input <Muse-Glimmer-1.5-30B dir> --output glimmer15-bf16.r4dx --layouts bf16
```

A bf16 container is ~59 GB (weights only); `--layouts w8a16 --no-bf16` is ~30 GB and `--layouts w4a16` smaller.
Every body linear (including the extra `attn.gate`) plus the head follows `--layouts` / `--lm-head`; the four
sandwich norms, the final norm and the embedding stay bf16. The header carries `model_arch: muse_glimmer`,
`norm_kind: centered` and the verbatim nested `config.json`. `--vision on`, `--mtp on`, `--rotate`, `--trellis-from`
and `--audio on` are refused; `--kv-calib` writes the per-layer fp8 descales (read back when present, v1 always
runs the bf16 KV path).

## Tokenizer directory

The dialect's default tokenizer directory is `<R4DX_MODELS_ROOT>\meta-models\Muse-Glimmer-1.5-30B-tok`, holding
`tokenizer.json`, `tokenizer_config.json`, `generation_config.json` and `chat_template.jinja`. Pass it explicitly
with `--tokenizer-dir` until the checkpoint is laid out that way.

## Running

```powershell
# one-shot (two GPUs for a bf16 container: ~30 GB per card; unset HIP_VISIBLE_DEVICES)
r4dx-cli --model glimmer15-bf16.r4dx --layout bf16 --tp 2 --max-ctx 32768 `
    --prompt "Write a haiku about GPUs." --max-tokens 128 --temperature 1.0 --top-p 0.95 --top-k 64

# server (OpenAI-compatible)
r4dx-server --model glimmer15-bf16.r4dx --layout bf16 --tp 2 --host 127.0.0.1 --port 8080
```

Defaults: `--max-ctx 32768` (an explicit value up to 131072 is allowed; native 1M needs the sliding ring, not yet
built). Sampling defaults come from `generation_config.json` (temperature 1.0, top_p 0.95, top_k 64); EOS is
`[<|end_of_text|>, <|eot|>]`. `reasoning_effort` low|medium|high|xhigh (default xhigh) maps to the template's
"Reasoning strength" (a client "high" arrives as xhigh unless `chat_template_kwargs.reasoning_effort` names it
exactly). Thinking cannot be suppressed through the template: the model always writes its `to=self` channel.
`--pp 2`, `--batch N` and MTP are refused for this arch. DFlash2 (`--dflash` + `--dflash-k`, k <= 7) is supported
at TP=1 and TP=2 (drafter replicated per rank).

## Accuracy and performance

- `glimmer_tiny_e2e` (GPU, runs here): layers 0 (sliding, window-crossing) and 3 (global NoPE) match an independent
  fp32 reference of the exact HF math to rel L2 ~0.005; TP=2-emulate prefill agrees in absolute RMS 3.4e-4 with
  exact greedy agreement; determinism, checkpoint/restore and the softcap bound hold.
- No KL gate against HF weights yet (needs the 60 GB checkpoint and torch/transformers on the build machine).
- DFlash2 (2026-12-20, one R9700, TP=1, w8a16 target + w4a16 drafter, k=7): 21.0 tok/s plain -> 57-63 tok/s,
  36-37% acceptance (3.5 tok/round); greedy token ids byte-identical to plain decode over 216 tokens.
  TP=2 (both R9700, server stopped): 22.6 tok/s plain -> 53.1 tok/s, 28% acceptance; DFlash output identical to
  TP=2 plain (extra tail tokens are the atomic round overshooting --max-tokens, as with MTP). TP=1 vs TP=2 plain
  diverge at token ~78: the accepted near-tie all-reduce reorder effect (same KL-gate allowance as other archs).
- Optimization (2026-12-20): decode is 85.6% GEMM (gate_up alone 48% at ~40% of peak bandwidth). Measured w8a16
  rows for the Glimmer geometries (`gemm_tuning_table_w8a16.inc`, --bit-identical: SK pinned, tiling only):
  gate_up/head move WV 4 -> 1; small linears stay on the fallback (decode is latency-bound, so the bench's
  throughput-optimal WV4/NPW4 picks lose in-model). Wall-neutral at short context; exactness green.
- Attention fast path (2026-12-20): new libr4d `h128-gqa16` kernels (plain `r4d_attn_paged_h128_gqa16.hip` for the
  NoPE globals, windowed `r4d_attn_paged_h128_gqa16w.hip` for the sliding layers) with `R4DX_GLIMMER_ATTN=ref`
  kill-switch; `test_attn_h128_gqa16` gates both against the reference (norm_rel ~2e-3). Effect is at long
  context: attention 46.7% -> 1.9% of a 4k-ctx decode step (short context: 21.1 plain / 60.4 DFlash, unchanged
  within noise). TP=2 fast == TP=2 ref except one near-tie flip at token 78 (last-bit noise + all-reduce reorder,
  same allowance as TP=1-vs-TP=2).
- Long contexts: the libr4d fast path covers decode and chunked prefill; the sliding ring (unlocking 1M context)
  and fp8 KV are future work (glimmer-plan.md 2.2).
- Prefill (2026-12-20): `EnableW8WidePrefill` at load opts Glimmer into one `r4dx_iqr_w8_gemm` launch per M-row
  chunk instead of one launch per 64-row slice (arch-local flag + `R4DX_W8_WIDE=0` escape hatch; other archs
  unaffected). TP1 411 -> 1223 tok/s, TP2 664 -> 1908 tok/s at 8k ctx. Numerics: same u-order/rounding class as
  the LT path (~1e-7); 200-token greedy runs agree 97.9% (first flip 63 tokens past prefill), within the
  TP1-vs-TP2 allowance. hipBLASLt stays off (needs an unshardable ~55 GB bf16 duplicate).
- Trellis import of a stock EXL3 checkpoint (2026-12-20): `tools/reference/shark_exl3_to_oracle.py` repacks
  SharkQuant's `Muse-Glimmer-1.5-30B-Abliterated-EXL3-5.0bpw` (mul1, no global rotation) into an oracle-style dir
  `r4dx-convert --trellis-from` accepts (mix form, `--trellis-allow-basis exl3`; K=6 head + vision excluded, head
  stays w4a16, norms/embed/head from Meta bf16). 416/416 tensors verify (worst |d|/rec 3e-8; rel_weight_err median
  0.040 vs bf16, incl. the ablation drift). TP1: 28.5 tok/s plain, 69.3 tok/s + DFlash (k=7, 33.3% accept, stock
  drafter holds on the abliterated target).
- Trellis TP2 (2026-12-20): the generic `ShardLoader::TrellisSlice` + existing kRows/kCols rules already
  cover dense trellis, so enabling it was removing the two refusal gates (container + model). First dense-trellis-TP
  arch (llama/lfm2 still refuse). TP1<->TP2 greedy bit-identical; DFlash verify agrees (round overrun only).
  Measured `tool_trellis_gemm_bench --group glimmer` rows (KB5, 15+15 into both tables; k/v rank keeps the
  fallback, too few waves): TP1 69.3 -> 74.0 tok/s, TP2 104.2 -> 106.0 tok/s + DFlash (red-black, k=7);
  prefill chunks 0.75-0.79x fallback.
- Int8 trellis prefill (2026-12-20): Glimmer wired into `R4DX_PREFILL_INT8` (super-chunk scopes in `RunChunk`,
  scale tables at load via `GlimmerContainer::BuildTrellisI8Scales`; `tool_int8_gemm_proto --group glimmer` rows,
  7+7 per table incl. coarse; TP1 k/v/down M=64 rows constrained to SKG=1/TAIL=0 so the M=256 plan exists).
  8k-ctx prefill TP1 1182 -> 2481 tok/s, TP2 -> 3233 tok/s (M256-f16 alone: 1707/2224). GEMMs run at ~85% of peak;
  ~4000 is out of reach on this stack (elementwise/attention floor ~15%). Accuracy: coarse flips greedy at 22
  tokens past prefill (handful/100; blk128 flips earlier) -- the documented int8 trade class, inside the
  TP-reorder allowance; decode stays f16 and DFlash numbers above already include it.
- Trellis KB4 tuning (2026-12-22): added `--kb 4` support to `tool_trellis_gemm_bench --group glimmer` and measured
  KB4 rows across all six trellis tables (15+15 in `gemm_tuning_table_trellis{,_tp2}.inc`, 7+7 each in
  `gemm_tuning_table_trellis_i8{,_tp2,c,c_tp2}.inc`; TP1 `mlp.down` M=64 constrained to `SKG=1` so the KB4 M=256 plan
  exists; TP2 `k/v` M=1 keeps the fallback, no legal tuning). TP1 `ptune`: M=32 31.65 -> 28.66 ms (0.906x), M=64
  52.81 -> 47.81 ms (0.905x); TP2 `ptune`: M=32 19.51 -> 16.40 ms (0.841x), M=64 32.41 -> 26.93 ms (0.831x). Int8
  prefill (`tool_int8_gemm_proto --group glimmer --kb 4`): 0 failing checks on all 7+7 shapes (TP2 layer-weighted:
  1.362x per-128, 1.604x coarse vs shipped f16 M=256 plan; TP1 `mlp.down` 1.399x / 1.725x, 183.5 TF/s coarse).
