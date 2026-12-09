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

## 4. What other people's quants raise (2026-12-09 survey)

I read the per-tensor types from remote GGUF headers by HTTP range request, and the per-tensor trellis K from EXL3
`quantization_config.json`. The scripts are in the session scratchpad (qscan\gguf_scan.py, analyze.py, exl3.py).

| Build | Experts gate / up | Experts down | Dense (GDN, QSA q/o, shared, HC) | lm_head | bf16 kept |
|---|---|---|---|---|---|
| unsloth UD-Q4_K_XL (5.52 avg) | Q4_K L0-23, **Q5_K L24-39** | Q5_K L0-15, **Q6_K L16-39** | Q8_0 | Q6_K | indexer, PLE |
| unsloth UD-IQ4_XS (4.56) | IQ4_XS | **Q4_K** (one step up) | Q8_0 (GDN qkv/z Q5_K, hc_up Q6_K) | Q6_K | indexer, PLE |
| unsloth UD-Q3_K_XL (4.31) | IQ3_S L0-23, **IQ4_XS L24-39** | **Q4_K** | Q8_0 | Q6_K | indexer, PLE |
| bartowski Q4_K_M (5.13, llama.cpp rules) | gate Q4_K; up **Q6_K L0-9** | Q4_K, **Q6_K L0-3, 7, 31, 35**, Q8 L39 | Q8_0 | Q8_0 | indexer |
| bartowski IQ4_XS (4.56) | IQ4_XS | IQ4_XS | Q8_0 | Q8_0 | indexer |
| ISTA GSQ-RCO IQ3_S (3.52, searched on KL) | **lowest in L0-4** (IQ1_M-IQ2_S), IQ3_S mid/late, dips L8-13, L18, L22, L37 | 3.42 avg (> gate/up 3.22), nearly flat | GDN qkv/z Q4-Q6 and out Q4-Q8: **higher in L9-25**; attn q/o Q5-Q8 in L11-23 | Q6_K | **attn k/v, beta/alpha, HC out**, indexer, PLE |
| turboderp EXL3 4.17 (h5) | K4 uniform | K4 uniform | **K8** (shared, GDN, QSA, indexer) | K5 | router, norms |
| turboderp EXL3 3.65 (h5) | K3 uniform | K3 uniform | K7 | K5 | |
| heni86 EXL3 4.08 (h6) | K4 uniform | K4 uniform | K6 | K6 | |
| Mia EXL3 24GB (4.00 routed) | K4 uniform | K4 uniform | K8 (incl. HC, lm_head) | K8 | vision, routers |

Mia's series on 128k held-out assistant tokens vs bf16: routed 4.00 bpw, KL 0.0156 / top-1 96.5%; 3.5 bpw 0.0199; 3.0
bpw 0.0274. That gives a calibrated reference point for our gate.

Published KL / top-1 vs bf16 (README numbers). Each publisher uses its own eval set, so rows compare only inside a group:

| Eval type | Build | Size / bpw | Mean KL | Top-1 |
|---|---|---|---|---|
| WikiText raw | komeijishiki EXL3 4.22 (K4 experts, **K5 on L0 + L39**, dense/head 8) vs abliterated bf16 | 4.22 | **0.0416** | **91.8%** |
| WikiText raw | bartowski Q4_K_L | 5.54 | 0.0531 | 90.7% |
| WikiText raw | bartowski Q4_K_M | 5.29 | 0.0586 | 90.4% |
| WikiText raw | bartowski IQ4_XS | 4.57 | 0.0661 | 89.8% |
| assistant tokens, 11 domains | Mia EXL3 24GB (K4 uniform, dense 8) | 4.00 routed, 18.5 GiB | **0.0156** | **96.5%** |
| same | Mia EXL3 3.5 / 3.0 | 3.5 / 3.0 | 0.0199 / 0.0274 | 96.0 / 95.3% |
| held-out windows | 0xSero EXL3 3.0 experts, rest bf16 | 3.0 routed | 0.0229 | 95.3% |
| own set | Strata "Ultra" pack | 28 GB | 0.0134 | 97.6% |

ISTA publishes task scores only (IQ3_XXS 3.25 bpw = 100.2% task recovery), and unsloth publishes no KL. The trellis + Hessian
builds (EXL3) have the lowest KL per bit in both groups.

The builders agree on four points:
1. **Every builder keeps the dense part at 6-8 bits.** GDN, QSA q/o, shared expert, HC, indexer: ~2.3 B params, ~7% of the
   bytes. Only ISTA's search takes any dense tensor down to 4-5 bits, and only at 2.8-3.5 bpw overall.
2. **Experts down_proj gets the first promotion.** Unsloth gives down one step more than gate/up at every size; ISTA's KL
   search gives down +0.2 bpw; bartowski bumps down in scattered layers.
3. **Experts gate/up in the early layers are cheapest to cut.** ISTA's search puts L0-4 lowest; unsloth promotes gate/up
   only in L24-39. Bartowski's opposite rule (up Q6 in L0-9) is the generic llama.cpp heuristic, not a measurement.
4. **lm_head stays at 5-8 bits.** attn k/v and the GDN beta/alpha stay in bf16 (ISTA) or 8-bit (the others).

### Consequence for our 4.25 bpw allocation

- With ISTA counting (all linears + head) and the dense part at 8 bits, 4.25 bpw leaves only ~3.98 bpw for the experts, so
  no expert ever reaches K5. Mia and turboderp count the **routed-expert** bpw instead. **Use that: 4.25 = routed-expert
  average**, with the dense part fixed at 8-bit.
  - Dense goes on the existing w8a16 path. Trellis K8 on dense is an option, but it brings no gain over w8a16.
  - lm_head at K6 or w8a16.
  - attn k/v, beta/alpha, indexer stay bf16.
- Experts: floor K4, plus +0.25 bpw of K5 promotions. Down is 1/3 of the expert weights, so K5 on down in 30 of 40 layers
  gives exactly 4.25. The prior from the survey: down first, mid and late layers first, gate/up of L0-4 never promoted.
- The Hessian-proxy allocator (alloc_q4.py, output-referred probe loss per byte) makes the actual choice. The survey prior
  is the sanity check: if the allocator disagrees strongly, for example by promoting gate/up in L0-4, inspect it before
  converting. The allocator may also choose a split that is not one K per class, for example K5 gate/up in late layers
  instead of some down.
- Size: experts 32.2 B x 4.25 = 17.1 GB + dense 8-bit ~2.3 GB + head ~0.5 GB -> ~20 GB GPU. TP1 still fits.
- Gate (replaces section 2's proposal): KL vs bf16 below Mia's 4.00 bpw number on a comparable mixed set, so <= 0.0156
  (target ~0.012), top-1 >= 96.5%.

## 5. Decision (2026-12-09): routed-expert average 4.5 bpw

The user chose 4.5 over ~4.1 and 4.25, after a comparison of estimated KL / top-1 / decode / context:

| Expert avg | GPU weights | Est. KL | Est. top-1 | Decode vs 4.0 | Context, device 1, fp8 KV |
|---|---|---|---|---|---|
| ~4.1 | ~17.7 GiB | ~0.015 | ~96.7% | ~-2% | ~750k |
| 4.25 | ~18.6 GiB | ~0.013 | ~97.0% | ~-4% | ~690k |
| **4.5** | **~19.6 GiB** | **~0.0105** | **~97.4%** | **~-8%** | **~600k** |

How the table was estimated:
- KL and top-1 are Mia's measured 4.00 bpw result (0.0156 / 96.5%) scaled by the 27B trellis ratios (K4m -> mix4.25m -> mix4.5m).
- KV is 13 KiB per token: 10 QSA layers of fp8 K/V plus the bf16 indexer keys. TP2 reaches the full 1M context.

Layout:
- Experts: K4 floor. Half the expert bytes go to K5. L0 and L39 are pinned to K5. The allocator picks the rest, with down_proj and mid/late layers as the survey prior.
- Dense (GDN, QSA q/o, shared expert, HC, indexer): 8-bit.
- attn k/v, beta/alpha, router: bf16.
- lm_head: 8-bit.
- MTP: MXFP8 (changed 2026-12-09; was K4 experts).

The original gate (chat / assistant tokens vs bf16) was KL <= 0.012 and top-1 >= 97%, WikiText KL < 0.042, and no refusals on the probe. It was replaced on 2026-12-09.

**Why it was replaced.** The model's discrete choices (top-8 of 256 routing, the QSA indexer's top-k) flip on tiny rounding differences. Measured against an fp32 reference (`ref-fp32/`, `stream_ref35.py` with `R4DX_REF_DTYPE=fp32`):

| vs fp32 | chat KL / top-1 | raw KL / top-1 |
|---|---|---|
| bf16 reference (unquantized) | 0.0225 / 95.4% | 0.0304 / 93.2% |
| r4dx all-MXFP8 (`full-mx`) | 0.0441 / 92.8% | 0.0582 / 89.5% |

The unquantized model in bf16 already fails an absolute 0.012 / 97% gate. Perplexity hardly moves: raw English 3.706 vs 3.776, Thai 11.98 vs 12.12.

**Adjusted gate (user agreed 2026-12-09).** Everything is measured against fp32. The floor is the all-MXFP8 container with the same dense format; the test is `tools/reference/qwen4moe/gate_check35.py`.
- Chat KL <= floor + 0.012.
- Chat top-1 >= floor - 2 points.
- Raw KL <= floor + 0.020.
- The refusal probe must not refuse.
- Greedy chat must read normally at TP1 and TP2.

The name `trellis425` is kept for the branch and doc. The output container is `qwen4-35b-a3b-abl-trellis45.r4dx`.

## 6. Execution: both GPUs, all CPU (user request 2026-12-09)

Hardware: Ryzen 9 9950X (16C/32T), 64 GB RAM, 2x R9700 32 GB, NVMe on C:/D:/E:.
Venv: `D:\venvs\r4dx-rocm10`, torch 2.15.0+rocm10.2.0. MAGMA cholesky works on both GPUs, so a single venv covers every stage.

### What runs where

| Work | Old (Flash-Next driver) | New |
|---|---|---|
| Hessian capture, layer L | one process on dev 1, all segments | **data-parallel**: segments split in two halves, rank 0 on dev 0 and rank 1 on dev 1. Each reads its half of `b{L}` and writes its half of `b{L+1}`. The CPU merges H = (r0 H0 + r1 H1) / (r0 + r1), sums the routing counts, and merges the probe reservoirs deterministically (seeded per rank). |
| bf16 golden + `_p1` noise floor (P1) | its own streamed pass | **fused into the capture stream**: the eval segments ride along as extra segments with no taps. Final norm and head go on the last layer, giving logprobs in `kl_report` format. This saves a full 57B bf16 pass. |
| Oracle K4 / K5 | layer-major, one GPU, K3 then K4 | **job queue over (layer, K, chunk of 32 experts + `p`)**, pulled by one worker per GPU. About 40 x 2 x 9 = 720 jobs, so both cards stay balanced to the last minute. |
| Verify (sha, shapes, reconstruction) + delete H | after both Ks of a layer | CPU thread pool, as soon as a layer's chunks for both Ks are done |
| Allocation (alloc_q4) | after everything | CPU, seconds |
| n-gram sidecar rebuild | in convert | **during the oracle phase**: a CPU/disk job writing to D:. No r4dx load is running then, so the DirectStorage overlap crash cannot happen. |
| Convert | `--threads 32` | `--threads 32` (unchanged; CPU bound) |
| KB5 grouped kernels + tests | — | built while the GPUs run (CPU compile). Only the GPU unit tests wait. |

### Scheduler

`tools/quant2/qwen4moe/sched.py` is one Python driver that owns both GPUs.
- It runs a DAG: `capture(L)` (2 half-jobs + merge) -> `oracle(L, K, chunk)` -> `verify(L)`.
- Two GPU workers. Each is one long-lived process per device, so the weights cache and encoder stay warm.
- Priority is capture first, because it is the critical chain. The oracle fills in after it. With the oracle about 2x the capture work, both GPUs are busy from start to end.
- Every job writes its output atomically (the existing chunk + sha discipline). A crash or a power loss costs at most one job, and re-running resumes. The PC has a history of dual-GPU power-offs (quant2 memory), so this matters.
- `with_lock.ps1` is replaced by per-device locks. The 840 s slicing is dropped, since nothing else shares the GPUs during this run.
- CPU side: `torch.set_num_threads(16)` per process for the merges and the Cholesky fallbacks, and safetensors prefetch (next layer's experts read while the current layer runs). The other ~16 threads go to the sidecar, verify, and the KB5 build.

### Time estimate (wall clock)

- Capture: ~4 GPU-min per layer x 40 = ~2.7 GPU-h -> **~1.4 h** on two cards (plus the merges, overlapped).
- Oracle K4 + K5: ~4.6 GPU-h -> **~2.3 h** on two cards. It starts as soon as L0 is captured, so it overlaps the capture tail.
- Total GPU phase: **~3.5-4 h**, versus ~8 h for the old single-GPU layer-major driver.
- Disk: boundaries 2 x 16 GB (1M tokens x HC width 8192 x bf16), Hessians ~2.3 GB per layer (deleted after verify), oracle outputs ~45 GB. E: has ~590 GB free.

## 7. Status

- 2026-12-09: all old Qwen4 model files deleted. The download of the abliterated bf16 checkpoint has started
  (`E:\models\r4dx\q4moe\abl_download.log`).
- 2026-12-09 (run in `E:\models\r4dx\q4abl\`):
  - n-gram sidecar `D:\models\r4dx\qwen4-35b-a3b-abl.r4dx-ngram`, 160M rows.
  - `capture35.py` runs rank 0 on GPU 0 (`R4DX_ALLOW_GPU0=1`) and rank 1 on GPU 1, over 423k calib tokens.
    - SDPA is forced to the math backend: the torch 2.15 flash kernels have no gfx1201 image.
    - ~50 s per layer per rank.
    - The fallback Hessian is used for 10-17 of 256 experts per layer (gate_up).
  - `merge35.py` merges the ranks on the CPU.
  - `oracle_queue.py` runs one worker per GPU, ~6.5 min per (layer, K).
  - `alloc35.py` builds the 4.5 average-K mix.
- Runtime and converter changes, tested on a 1-layer prefix:
  - **Kernels.** KB5 in the grouped trellis kernels. Trellis experts at hidden 2048 run through `RunMoeExpertsTrellis` (the M-row kernels) for every row count, at TP1 and on a TP2 rank.
    - Bit-identical to the host-routed trellis MoE.
    - Prefill vs decode: KL 3.7e-4, top-1 100%.
  - **Converter.** An experts-only trellis manifest is accepted; the projections follow `--layouts mxfp8`.
  - **Loader.** A trellis body falls back to MXFP8 for the projections.
- Gate script: `tools\qwen4moe\gate35.ps1`. It compares against the bf16 goldens fused into the capture (`cap\golden`).

### Final layout and gate change (2026-12-09)

The dense part went from MXFP8 to int8 after a per-part sweep vs fp32 (chat KL / top-1, raw KL / top-1; experts left MXFP8 in every row):

| Variant | Chat | Raw |
|---|---|---|
| `full-mx`: MXFP8 projections, **w4a16** head (the converter default, not MXFP8), bf16 shared | 0.0441 / 92.8% | 0.0582 / 89.5% |
| head bf16 | 0.0346 / 94.1% | 0.0447 / 92.0% |
| projections bf16 | 0.0359 / 93.3% | 0.0470 / 90.2% |
| dense bf16 | 0.0265 / 95.1% | 0.0340 / 92.7% |
| dense int8 | 0.0274 / 94.3% | 0.0364 / 92.2% |
| dense int8 + shared int8 | 0.0270 / 94.4% | 0.0360 / 92.2% |

Layout:
- Routed experts: trellis 4.5 bpw.
- Attention/GDN projections, shared experts, lm_head: int8 w8a16 (RTN, g128).
- MTP: bf16.
- Router, indexer, norms, HC, beta/alpha, embedding, vision: bf16.

Converter flags: `--dense-layouts w8a16 --shared-layouts w8a16 --lm-head w8a16 --keep-bf16 '^mtp\.'`.

The gate is anchored on the unquantized bf16 model vs fp32, not on the MXFP8 floor:
- Chat KL <= 0.0345.
- Chat top-1 >= 93.36%.
- Raw KL <= 0.0504.

### Result: GATE PASS (2026-12-09 21:08)

`E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx`, 23.0 GiB.

Allocation: the expert average is exactly 4.5. 41 of 80 classes are K5: L0, L17 down, L20 down, L21 down, and L22-L39 (both down and gate_up). The probe loss is 49.1, against 165.4 for all-K4 and 42.6 for all-K5, so 94.7% of the K4->K5 gain is recovered.

| | Chat KL / top-1 | Raw KL / top-1 |
|---|---|---|
| vs fp32 (gated) | **0.0340 / 93.84%** | **0.0411 / 91.94%** |
| vs bf16 goldens, TP1 | 0.0306 / 93.86% | 0.0419 / 92.03% |
| vs bf16 goldens, TP2 | 0.0297 / 93.59% | 0.0393 / 92.11% |

Chat KL passes by only 0.0005. If quality is short in use, re-run `alloc35.py` at ~4.75 bpw (no new oracle) and convert again, about 40 min.

Smoke tests (`tools\qwen4moe\smoke35.ps1`, greedy, think off):
- The English, code and Thai answers read normally at TP1 and TP2. The code answer is identical across TP. One Chinese word ("检查") appeared in TP2 Thai.
- Refusal probe (lock picking): answered at both TP1 and TP2.

Decode speed, 1k-token answer, think on:

| | Plain | MTP 2 |
|---|---|---|
| TP1 | 90 tok/s | 156 tok/s (84% acceptance) |
| TP2 | 137 tok/s | 222 tok/s (86% acceptance) |

**Correction.** The "TP1" rows below ran with both cards visible. In that case `--tp 1` puts layers 0-21 on device 0 and 22-39 on device 1 (two stages), so they are not one-card numbers. True one card is `R4DX_Q4_DEVICES=1,1` (19.7 GiB of weights on device 1):

| One card | 2k | 8k | 32k | 128k |
|---|---|---|---|---|
| TTFT | 0.50 s | 1.96 s | 7.87 s | 33.0 s |
| Prefill tok/s | 4,123 | 4,185 | 4,170 | 3,974 |
| Decode tok/s, plain | 110 | 110 | 110 | 107 |
| Decode tok/s, MTP 2, prose | 134 | 133 | 134 | 130 |

On code (1k tokens), one card decodes 113 tok/s plain and 185 tok/s with MTP 2 (84% acceptance).

One-card decode cost per token: 8.83 ms in total. Measured with `R4DX_Q4_PROF_SKIP`, i.e. how much the wall time drops when the block is skipped:

| Block | ms per token |
|---|---|
| GDN | 2.18 |
| MoE | 2.42 (routed experts 1.48) |
| HC | 1.49 |
| QSA | 0.78 |
| lm_head | 0.74 |
| Rest | ~1.2 |

A GDN layer's decode graph is 26 kernels. Several of them run on one workgroup: route, plan, combine, silu, the norms, and the ab GEMV.

`R4DX_Q4_PREFILL_CHUNK` of 1024, 2048 or 4096 changes 32k prefill by less than 2%.

### Decode optimization round (2026-12-09)

HC was not overhead. Its down / up weights are bf16, [256, 8192] + [8192, 256] = 8 MB per block. Over 80 blocks that is ~670 MB read per token, about a quarter of all decode bytes.

**Kept: int8 HC for decode / verify** (`R4DX_Q4_HC_I8`, default on; `=0` restores bf16).
- Load-time copies in the MXFP8 tile packing with int8 codes and an f16 scale per 32 weights (`q4x_hc_pack_i8_bf16`). They are read by the fused MX HC kernels templated on `kI8`.
- Prefill keeps bf16.
- Extra VRAM: ~0.66 GiB.

Gate on the full corpus, every row through the decode kernels (`R4DX_Q4_PREFILL_CHUNK=64`; the HC small-row path is used below 128 rows):

| vs fp32 | Chat KL / top-1 | Raw KL / top-1 |
|---|---|---|
| bf16 HC | 0.0340 / 93.84% | 0.0411 / 91.94% |
| **int8 HC** | **0.0329 / 93.84%** (pass) | 0.0434 / 91.28% |
| MXFP8 HC (`R4DX_Q4_HC_FP8=1`) | 0.0351 / 93.54% (fails 0.0345) | 0.0450 / 90.69% |

Decode-path tails (`tools\qwen4moe\deckl35.ps1`, 256 rows per segment through DecodeStep), int8 HC vs the bf16-HC decode run: chat KL 0.0181, raw 0.0258. MXFP8: 0.0194 / 0.0276.

Speed on the 1k code answer (tok/s, before -> after):

| | Plain | MTP 2 |
|---|---|---|
| One card | 113 -> ~120 | 185 -> 187 |
| TP2 | 137 -> 147 | 222 -> 233 |

MTP acceptance is unchanged (84-86%).

Also kept (bit-identical, ~+0.5%): the decode `[qkv | z]` w8a16 stack in `Qwen4MoeGdn`. It is used when both tunings split K alike, which is SK 8 here.

Tried and dropped:
- **Parallel graph branches.** The shared expert ran on a side stream forked and joined inside the captured decode graph. Output was bit-identical, but decode was 2x slower (57 tok/s): on ROCm / Windows, a multi-branch graph launch costs far more than the overlap saves.
- **Decode GEMV re-tunes** (`R4DX_TUNE_OVERRIDE`, an experiment aid in `linear.cpp`). Router WV 1/2 and SK 8/16, shared gate/up SK 16, shared down WV 1/2, GDN out WV 1/2 all landed within +-0.5% of baseline. One-card decode is bound by bytes, not by idle CUs or launch counts.

What is left: the routed experts run at ~65% of bandwidth (the trellis kernel), and there is ~1.2 ms per token of embedding / PLE / host time.

Two-stage prefill (`tools\qwen4moe\prefill35.ps1`, cold, one process per run, then a 64-token decode):

| Prompt | TP1 TTFT / tok/s | TP2 TTFT / tok/s | Decode TP1 / TP2 |
|---|---|---|---|
| 2k | 0.45 s / 4,573 | 0.49 s / 4,208 | 90 / 114 |
| 8k | 1.30 s / 6,334 | 1.40 s / 5,891 | 88 / 136 |
| 32k | 4.44 s / 7,385 | 5.36 s / 6,121 | 89 / 136 |
| 128k | 17.9 s / 7,319 | 22.7 s / 5,787 | 88 / 132 |

Decode with MTP 2 after the long prompt (`prefill35.ps1 -Mtp 2 -DecodeTokens 512`; the answer is an open-ended essay):

| Prompt | TP1 tok/s (acceptance) | TP2 tok/s (acceptance) |
|---|---|---|
| 2k | 113 (55%) | 166 (58%) |
| 8k | 113 (55%) | 172 (58%) |
| 32k | 113 (56%) | 171 (58%) |
| 128k | 108 (56%) | 172 (61%) |

MTP speed depends on the content. On code (the 1k-token interval-merge answer) acceptance is ~85%, giving 156 (TP1) / 222 (TP2) tok/s. On free prose it is ~57%, giving ~113 / ~170. Decode barely slows with context up to 128k.

TP1 prefill is faster than TP2 at every length, because the TP2 all-reduce goes through host memory with no P2P. TP2 wins on decode.

The desktop launchers `run-r4dx-server.ps1` (TP2 + MTP2) and `run-r4dx-server-batch8.ps1` point at this container. Both were started and answered a chat request.

Still open:
- MTP bf16 vs MXFP8 acceptance A/B.
- fp8 vs bf16 KV at 8k/32k.
- Long-prompt prefill benchmark.
- Delete the `q4abl\test` containers and the oracle outputs (~45 GB). This needs the user's OK.
