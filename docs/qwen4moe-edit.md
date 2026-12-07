# qwen4moe runtime edit: OpenUncensored on the IQR containers (2026-12-07)

OpenUncensored's Qwen4-35B-A3B-Uncensored is stock Qwen4-35B-A3B plus one directional-ablation edit, shipped as
`edit.safetensors` next to the weights: on layers 8-33, every residual writer (GDN `linear_attn.out_proj` or QSA
`self_attn.o_proj`, `shared_expert.down_proj`, routed `experts.down_proj`) became `W' = W - s B B^T W`, with one orthonormal
`B` [2048, 2] per layer (the same for every writer of the layer) and `s = 1.5`.

Since `W' x = (I - s B B^T) W x`, r4dx applies the edit to each edited sub-block's output instead of to its weights:
`y' = y - s B (B^T y)`, after the all-reduce (or the hybrid dual add) and before the hyper-connection inject. The MoE output is
edited once as a whole (routed sum + gated shared), which is exact because both writers carry the same edit (the loader
checks). A container quantized from the stock checkpoint (StillDeadcode's iq4r / iq8r, GPTQ-fitted on stock Hessians) then
runs the uncensored model with no re-quantization.

- The edit travels in the container, with no flag or environment variable. `tools/qwen4moe/rad/embed_edit.py IN.r4dx EDIT.safetensors OUT.r4dx`
  copies the container byte for byte and adds `edit.layers.<i>.{mixer,moe}.{basis,strength}` (F32) plus `__metadata__.edit`
  (version 1, source sha256, layers, rank). It validates the edit file first: one mixer writer per layer, routed and shared
  expert edits identical. A container without `__metadata__.edit` runs unedited, exactly as before. The log prints
  `embedded edit (...): 26 layers (8..33)`.
- Built 2026-12-07: `E:\models\r4dx\qwen4-35b-a3b-uncensored-iq4r.r4dx` (19.6 GiB) and `-uncensored-iq8r.r4dx` (34.9 GiB),
  from the stock IQR containers (kept). Each copy took ~20-40 s.
- Verified: teacher-forced log-probs and the probe's greedy text from the embedded containers are byte-identical to the
  first runtime-edit runs (which loaded the edit from a separate file), and the stock container's are byte-identical to
  before the change.
- Code: `src/model/qwen4moe_edit.{h,cpp}` (reads the embedded edit), `src/model/qwen4moe/kernels/rank_edit.hip` (`q4x_rank_edit_bf16`: one
  block per row, B^T y and the update in fp32, one bf16 rounding), `Impl::ApplyEdit` in `qwen4moe_stage.cpp` at every block
  output: main loop (mixer, MoE), `RunMlpSmall` (decode MoE, graph-captured), the GDN decode graph run, the AR-overlap path.
  MTP and complement (hybrid) layers carry no edit of their own.

## Results (TP2, teacher-forced, 4 x 1024 tokens: cpp, English, python, Thai; reference = FP8 uncensored container)

| run | KL mean | KL p99 | top-1 | refusal probe | decode tok/s |
|---|---|---|---|---|---|
| iq4r stock (no edit) | 0.0992 | 0.873 | 88.22% | refuses | 124.9 |
| iq4r + edit | 0.0573 | 0.532 | 90.13% | answers | 120.6 |
| iq8r + edit | 0.0437 | 0.398 | 91.30% | answers | 126.7 |

The edit removes 42% of iq4r's divergence from the uncensored model and flips the probe from refusing to answering, the same
answer shape as the FP8 container. The remaining KL is quantization: it orders iq8r < iq4r. It also includes the FP8
reference's own error and this corpus's Thai segment (KL 0.08-0.11 on every run), so it is not comparable to StillDeadcode's
published numbers (0.022 / 0.012 against true bf16 on their corpus). A like-for-like check needs a bf16 reference.

Decode cost: 52 small launches per token; iq4r probe 120.6 vs 124.9 tok/s without (single runs; fusing the edit into the
inject kernels would remove it). Raw: `E:\models\r4dx\q4moe\edit\` (kl\*.kl.json, *.probe.out).
