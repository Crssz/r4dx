# qwen4moe: Qwen4-35B-A3B-abliterated at 4.25 bpw, Hessian trellis

Goal: one r4dx container of `orcarouter/Qwen4-35B-A3B-abliterated` (bf16, 113.7 GB, stock Qwen4-35B-A3B architecture:
hidden 2048, 40 layers, 256 experts top-8, expert/shared intermediate 512, 1 MTP layer, vision tower) at **4.25 bpw**,
quantized against per-tensor Hessians (LDLQ). Branch `qwen4moe-trellis425`.

Source: `E:\models\orcarouter\Qwen4-35B-A3B-abliterated`. The abliteration projects a 3-dim refusal subspace out of every
residual-writing weight (attn/GDN out, expert + shared down, n-gram value proj, embedding, MTP); vision unchanged. Because
the edit is baked into the weights, no runtime edit (docs/qwen4moe-edit.md) is needed.

## 1. Format (recommended): trellis mix K4/K5

The 27B result (docs/trellis.md 14.1) is the precedent: `mix4.25m` (K4 + K5 on 16 of 64 layers, LDLQ, matched Hessian
basis) gave KL 0.00688 at 4.2545 bpw, and beat UD-Q4_K_XL (0.00706 at ~5.05 bpw). At equal bytes, trellis beats a
GPTQ int4 g128 build (also "4.25 bpw" when scales are counted) by a wide margin. r4dx already has grouped trellis MoE kernels
for this model (`moe_trellis_decode.hip`: `GroupedTrellisGemv*Q4Moe`, `*Q35`, `*Tp2`, `*Rows`), plus the trellis loader in
`qwen4moe_container*.cpp`.

bpw counting (ISTA's rule, as in docs/qwen4moe-gsq-rco.md): over the quantized linears of the 40 layers plus lm_head,
scales and sign vectors included. Not counted: token embedding, engram n-gram table (sidecar on disk), MTP, vision.

| Tensor | Format |
|---|---|
| routed experts gate+up, down (one K per layer and class) | trellis K4 or K5 (allocated) |
| GDN in_proj_qkv / in_proj_z / out_proj, QSA q / o | trellis K4 or K5 (allocated) |
| lm_head | trellis K5 or w8a16 (in the allocation) |
| router, shared-expert gate, QSA k/v, indexer, in_proj_ba, conv, norms | bf16 / f32, as today |
| hyper-connections, shared expert | w8a16 / MXFP8, as today |
| MTP layer | w4a16 (or trellis K4 if the loader takes it) |
| vision tower | as the -vision container (bf16 / w8) |
| embedding, n-gram table | bf16 embedding, sidecar rebuilt from this checkpoint |

Size estimate: experts 32.2 B params x 4.25 bits = 17.1 GB, dense + head ~1.1 GB, plus fixed tensors -> about 19-20 GB of
GPU weights. That fits TP1 on one R9700 (the old iq4r container was 19.6 GiB). TP2 also works.

Budget: the floor is K4 everywhere (~4.0045 bpw). Classes get promoted to K5 by loss reduction per byte until the average
reaches 4.25, which puts about a quarter of the counted weights at K5.

## 2. Phases

| | Phase | Where | Output |
|---|---|---|---|
| P0 | Port tooling to Qwen4-35B | CPU | see below; tiny e2e passes |
| P1 | bf16 goldens + calibration corpus | GPU dev 1 | eval logprobs, noise floor, tokens_calib.json (~1M tok) |
| P2 | Hessian capture, layer-major | GPU dev 1 | per layer H (dense taps, per expert gu 2048^2 + down 512^2) |
| P3 | Oracle K4 + K5, verify, delete H | GPU (both cards OK) | trellis bits per tensor + proxy / probe errors |
| P4 | Allocation to 4.25 bpw | CPU | mix manifest + allocation_report.md |
| P5 | Convert | CPU | `E:\models\r4dx\qwen4-35b-a3b-abl-trellis425.r4dx` + sidecar |
| P6 | Gates + bench | GPU | KL, smoke, refusal probe, decode / prefill |

### P0 port (CPU)

- `tools/quant2/qwen4moe/` (pipeline.ps1, corpus_q4.py, oracle_q4.py) and `tools/reference/qwen4moe/hessian_q4.py`,
  `alloc_q4.py` were written for Flash-Next (48 layers, 512 experts, hidden 2560, AWQ input). Retarget them to the bf16
  Qwen4-35B: 40 layers, 256 experts, 2048 / 512, bf16 safetensors input.
- Layer streaming: reuse `stream_ref35.py` (branch qwen4moe-gsq), which already streams this architecture, including HC
  4-way, PLE on layer 1, QSA, and the n-gram rows read from the bf16 table by mmap. Add the Hessian taps to it:
  GDN `in` / `out`, QSA `in` / `o`, per expert `gu` / `down`, and lm_head input.
- alloc_q4.py: the target becomes `--bpw 4.25` (ISTA counting) instead of `-CapGib`, and the menu becomes K4 / K5.
- Oracle venv: `E:\models\r4dx\huihui\venv-rocm10` is gone. Either rebuild a torch with MAGMA, or run the Cholesky on the
  CPU (2048^2 is cheap). The Viterbi encoder stays on the GPU (trellis_viterbi.hip).
- Runtime check: confirm that the 35B loader takes trellis for every class in section 1 at KB 4 and 5, at TP1 and TP2, and
  that grouped decode, rows, and prefill kernels exist for K5 at 2048 / 512. Build a tiny container through
  `--trellis-from`; it should be bit-exact against the reference dequant.

### P1 goldens and corpus

- Eval set: `tools/reference/kl_corpus/tokens_qwen4.json` (gsq branch; 12 chats + 4 raw segments, 9.2k tokens), plus the
  canon segments. Golden = bf16 layer-streamed teacher-forced pass of THIS checkpoint, plus the `_p1` noise floor run.
- Calibration (~1M tokens, disjoint from eval): the self-generated `E:\models\r4dx\q4gsq\calib\samples.jsonl` (~444k tokens,
  Qwen4 Uncensored output, kept for this), plus WikiText, repo code, and Thai. With top-8 of 256, an expert sees ~1/32 of the
  tokens on average, so 1M tokens gives ~31k routed rows per expert, far above the 2048 needed for full rank. Rare experts
  fall back to the diagonal Hessian (the Q16 rule in tools/quant2/qwen4moe/README.md).

### P2 / P3 cost

- H per layer is 256 x (2048^2 + 512^2) packed fp32 = ~2.3 GB, plus the dense taps. The layer-major driver deletes each
  layer's H after both oracles verify.
- Oracle: 32.2 B expert weights = 126 M 16x16 tiles per K, x~1.7 for LDLQ + scale search, at ~26k tiles/s = ~2.3 h per K
  per GPU. For K4 + K5: ~4.6 h on one card, ~2.3 h on two.
- Hessian capture: the bf16 layer stream over 1M tokens, a few hours on dev 1.
- Total: about half a day of GPU time, all resumable (exit 75 slices under tools\with_lock.ps1).

### P6 gates (proposed)

- Mean KL vs the bf16 golden <= 0.015 and top-1 >= 95% (27B mix4.25m: 0.0069 / 96.5%; MoE is usually somewhat worse).
- Greedy smoke at TP1 and TP2 is coherent. The refusal probe (`E:\models\r4dx\q4moe\` probe prompts) still answers, so the
  abliteration survived quantization.
- Decode and 32k prefill at TP1 / TP2 are recorded against the old iq4r numbers (TP1 ~105, TP2 ~130 tok/s).
- Then: MTP on, vision smoke, and the launcher switched to the new container.

## 3. Alternative (not recommended)

GPTQ / GSQ int4 g128 asym (exactly 4.25 bpw with scales; the gsq branch's `gsq.py` w4). It needs a g128 grouped w4a16 expert
path and gives worse quality per byte than trellis.

## 4. Status

- 2026-12-09: all old Qwen4 model files deleted. The download of the abliterated bf16 checkpoint has started
  (`E:\models\r4dx\q4moe\abl_download.log`).
