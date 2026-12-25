# Muse Glimmer 1.5 support plan (r4dx)

Meta's Muse Glimmer 1.5-30B (released 2026-12-18, Apache 2.0): 52-layer gated-GQA dense text decoder + ViT-G/14
perception encoder. r4dx v1 serves the text trunk only, on AMD RDNA4 (gfx1201), TP=1 and TP=2.

## 1. Goals and non-goals

Serve the text model end to end (convert, CLI, server) with the exact HF math, reusing the dense-Llama stack shape.
v1 explicitly defers: the vision tower (text prompts only), the MTP head, `--pp 2`, `--batch N`, fp8 KV,
the trellis layout, a libr4d fast attention path (reference kernel only), the sliding ring (context capped below),
and long-context validation past 131072.

## 2. Architecture facts (all read from the checkpoint, 2026-12-20)

- config.json: top-level `model_type: muse_glimmer`, nested `text_config` (`model_type: muse_glimmer_text`, 52 layers,
  hidden 6656, 32 q / 2 kv heads, head_dim 128, intermediate 19968, vocab 202048, max_position_embeddings 1048576,
  sliding_window 2048, `layer_types` 3 sliding + 1 full with layer 51 global, `layer_rope_theta` 500000 / 0 (NoPE
  globals), rope_parameters default theta 500000, qk_scale_factor 3.87, output_multiplier 0.19611613513818404,
  final_logit_softcapping 20.0, post_norm_eps 1e-8, rms_norm_eps 1e-5, silu, no bias, untied head, bos 200000,
  eos [200001, 200008], pad 200018).
- Per-layer HF math (transformers `modeling_muse_glimmer.py`): centered (1+w) sandwich norms; weightless per-head QK
  RMSNorm, q x 3.87 (commutes with RoPE, so it is baked into the attention scale 3.87/sqrt(128)); rotate-half RoPE on
  sliding layers only; softmax causal + window (klow = max(0, qpos-W+1)); `attn_out x sigmoid(gate)`; SwiGLU MLP;
  plain final norm; untied head; `logits = 20*tanh(0.1961161*x/20)`. Greedy argmax is softcap-invariant (mult > 0,
  tanh strictly increasing), so the greedy path argmaxes the pre-softcap row.
- Weight names: `model.language_model.{embed_tokens,norm,layers[i].(input|post_attention|pre_feedforward|
  post_feedforward)_layernorm,self_attn.{q,k,v,o,gate}_proj,mlp.{gate,up,down}_proj}.weight` + `lm_head.weight`;
  809 vision tensors (`model.vision_tower.*`, `model.vision_projection.*`, `model.vision_adapter.*`) allow-listed.
- KV cost: 52 layers x 2 kv heads x 128 x 2 B x 2 (K+V) = 52 KiB/token bf16. v1 keeps a contiguous cache per layer:
  default ctx 32768, explicit up to 131072 (kMaxSupportedCtx), above that throws.
- Server surface: recipient channels (`to=self` thinking / `to=user` answer / `to=<tool>` calls), ATEM tool blocks
  (response_template: close `</atem:invoke>`, per-parameter `name="k"` spans, JSON values kept, other strings
  quoted), sampling temp 1.0 / top_p 0.95 / top_k 64, reasoning_effort low|medium|high|xhigh (default xhigh),
  generation prompt ends with bare `<|start|>assistant` (thinking never pre-opened, never suppressible).

## 3. Work items

- G1-1 config: `GlimmerConfig` (strict FromJson incl. the 3:1 rhythm and NoPE globals, Shard, ResolveMaxCtx,
  ToModelConfig) -- `src/model/glimmer_config.h`, test `test_glimmer_config.cpp`.
- G1-2 arch: `Arch::kGlimmer` (`muse_glimmer`), DetectArch spellings, `ResolveContainerMaxCtx` branch.
- G1-3 maker: `tools/convert_ref/make_tiny_glimmer.py` (hidden 512, 8/2 heads of 128, FFN/vocab 512, 4 layers,
  layer 3 global; TP=2-legal).
- G1-4 converter: `glimmer_layout.{hpp,cpp}` (HF names, 4 norms + gate, vision allow-list, nested text_config
  checks) + `main.cpp` branch (`muse_glimmer`/`centered` metadata, text-only refusals) -- test
  `test_glimmer_layout.cpp` (recording Kit + exe on the tiny ckpt: bf16/w8a16 sets, metadata, every refusal).
- G1-5 container: `glimmer_container_info.h` (table incl. gate, centered norms) + `glimmer_container.{h,cpp}`
  (load incl. gate, TP shards via the Glimmer table) -- test `test_glimmer_container.cpp` (metadata, tiny
  container, header corruptions, RuleFor table on the real geometry).
- G1-6 engine: `glimmer_attention_layer.hpp` (reference attention + window, weightless QK norm via a shared zero
  row, gate mul, NoPE globals) + `r4dx_model_widen_mult_softcap_bf16_to_f32` + `GlimmerModel` (centered norms,
  weightless embed norm, post-norm-before-add, monotone greedy, DFlash2 2026-12-20: feature capture, 8-row
  softcap verify, sample-and-match, TP merge) -- test `glimmer_tiny_e2e` §1 (fp32
  reference incl. window crossing) and §2 (determinism, greedy==argmax, checkpoint).
- G1-7 TP: `GlimmerConfig::Shard` + `LookupGlimmerLayerRule` (gate column like q) + `GlimmerTpModel` (DFlash2
  replicated per rank, top-k merged, k <= 7) + `LoadGlimmerTextModel` dispatch; batch/pp refused --
  test `glimmer_tiny_e2e` §3 (emulate agreement).
- G1-8 serving: `MakeGlimmerModelOptions` refusals (MTP/vision), CLI Reset path + dialect validation/usage,
  `ResolveContainerMaxCtx` (no CLI change: shared helper).
- G1-9 dialect: `DialectKind::kGlimmer` (channels, ATEM markers, EOS, sampling, effort, structured_parts),
  `GlimmerStreamParser` (typed channels, whole-tool-call events, degradation rules), `ParseGlimmerToolCalls`,
  engine structured branches + `CanonicalizeGlimmerMessages`, arch check -- test `test_glimmer_dialect.cpp`.
- G1-10 docs: this plan + `docs/glimmer.md` + README row.
- G1-11 validation: `glimmer_tiny_e2e` on-device (done 2026-12-20, 23/23) + `glimmer_dflash_e2e` (done 2026-12-20,
  6/6: greedy/sampled round == plain steps, injection toggle). KL gate vs HF-bf16 on the real checkpoint:
  open (needs weights + torch). Real-weights DFlash2 (done 2026-12-20, one R9700 TP=1, w8a16 target +
  w4a16 drafter k=7): 21.0 tok/s plain -> 57-63 tok/s (36-37% acceptance, 3.5 tok/round); greedy ids
  byte-identical over 216 tokens; thinking channel + user answer both coherent.

## 4. Follow-ups

Done (see `docs/glimmer.md`):
- libr4d `h128-gqa16` attention path (`4fba6a2`).
- trellis oracle + TP=2 rules + KB5 tuning (`f222041`) and int8 trellis prefill (`40a79c3`).

Not started:
Sliding ring + 1M context; fp8 KV; vision tower; MTP head; high-vs-xhigh effort mapping (a client "high" currently
renders xhigh unless the chat-template kwarg names it); `/v1/completions` raw channel framing; CLI live channel display.
