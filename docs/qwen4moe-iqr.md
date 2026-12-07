# qwen4moe IQR: running StillDeadcode's Radiance IQR-V4 containers natively

Goal (user request, 2026-12-07): run https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4 in r4dx, rungs
**iq4r-v4** and **iq8r-v4**, natively: the weights stay as stored (no decode + requantize), r4dx gains the kernels
that read them. Scope: the text model, the vision tower and the DFlash2 drafter the files carry.

Format source: machddev/radiance-r9700-qwen4 (Apache-2.0), `abi/rad_format.h`, `abi/rad_encoding.h`,
`docs/IQR.md`, `libquant/lq_grid.cpp` (`grid_tcq_decode`, `tcq_lut_mad`).

## 1. What the files hold (tools/qwen4moe/rad/rad_inspect.py)

`.rad` v2, arch `qwen4exp`, from Qwen/Qwen4-35B-A3B (stock, not the OpenUncensored model). 21 685 entries.

| tensors | iq4r | iq8r |
|---|---|---|
| attn qg/k/v/output, ssm_inz (= [in_proj_qkv; in_proj_z]), ssm_out, shared gate_up (= [gate; up]) / down | i8, bf16 scale per (row, 128), fwht128 | same |
| routed experts gate_up [1024, 2048] / down [2048, 512] | `trellis`: u4 codes, L = 16 computed ("mad") states, runs of 128 rows, f32 scale a row, f32 factor a 128 of K (`scale.col`), fwht128 | i8 as the trunk |
| 32 "super-outlier" experts (4 each on layers 22 26 31 32 36 37 38 39) | bf16 | bf16 |
| lm_head (output.weight) | i8, bf16 scale per (row, 128), unrotated | same |
| token_embd, HC down/up/inject/norm, router, shared gate, ssm_ab (= [in_proj_a; in_proj_b]), conv1d, A_log, dt_bias, norms, indexer qk + norms, PLE key/value/conv/norms | bf16 (bit-identical to the checkpoint) | same |
| PLE n-gram table [160 003 584, 128] | fp8 e4m3 x one bf16 scale (0.005126953125), 19.07 GiB | same |
| vision tower (333 tensors) | bf16 | bf16 |
| DFlash2 drafter (RadixArk, 5 layers) | fp4 e2m1 / e8m0 per 32 linears, u2 + u8 zero + f16 scale per 128 draft head, bf16 selector (sel_pred / sel_succ / sel_proj) and conv | same |
| MTP block | **absent** (Radiance drafts with DFlash2) | absent |

Decoded against the stock bf16 shards present on disk (tools/qwen4moe/rad/rad_validate.py): every bf16 tensor is
bit-identical, every i8 tensor is at rel 0.6-0.8 % (the int8 grid's error) -- the name map, the fusions' row order
(no llama.cpp V-head reorder) and the fwht128 inverse are right.

### The encodings, exactly

- **affine i8 /fwht128**: w = (q * s) . H over each 128-column group, H the unnormalised Sylvester Hadamard
  (the 1/128 lives in s). For a GEMM: <w, x> = <q * s, x . H>, i.e. rotate the ACTIVATION by H per 128 block, never
  the weight.
- **trellis mad**: for column j, the state of row r is the last L = 16 bits of the column's code stream
  (row r's 4-bit code lowest; rows r-3 .. r), the stream tail-biting within each run of 128 rows (rows before the
  run's first come from the run's end). value = lut[state], lut[st] = bytesum(((st * A) + B) & 0x3F3F3F3F) - 126
  (A = 0xB5297B, B = 0x2545F491, low 24 bits of st and A). w_row = (value * s_row * colf[j / 128]) . H.

## 2. Plan

| step | what | gate |
|---|---|---|
| I0 | reader, inspector, CPU decoders, validation vs stock bf16 | done: all mapped tensors at their format's error |
| I1 | `tools/qwen4moe/rad/rad_to_r4dx.py`: .rad -> r4dx container, codes relaid out, never requantized | byte-level round trip: r4dx layout decoded == .rad decoded, every linear |
| I2 | loader: per-linear layouts (trunk w8a16, experts iqr-mad / w8a16, outlier experts bf16), `rot128` flag | Inspect + Load on both files, VRAM accounting |
| I3 | runtime: activation Hadamard before every rot128 linear; w8a16 GEMMs (existing); w8a16 grouped MoE (existing) | iq8r end to end: greedy coherent, logits vs CPU reference of the same weights |
| I4 | iqr-mad kernels: grouped MoE decode GEMV + prefill GEMM, CPU-reference tests | kernel tests bit-tight vs reference; iq4r end to end |
| I5 | fp8 n-gram sidecar (written by the converter from the .rad table, r4dx header + fp8 rows) | PLE output vs bf16-decoded table |
| I6 | DFlash2 drafter from the .rad (fp4 + u2 head) | lossless (target-verified) + acceptance vs r4dx's bf16 drafter |
| I7 | vision tower, TP2 | image smoke, TP2 bit-equal greedy vs TP1 where r4dx already is |

Correctness reference: no stock bf16 checkpoint is on disk (4 of 33 shards), so the end-to-end gate is r4dx's
native run against the same model with its IQR weights decoded to bf16 (a bf16 r4dx container written by
rad_to_r4dx.py --decode-bf16): KL between them measures only r4dx's kernels and the activation rounding, and greedy
output must be coherent.

## 3. Open points

- Outlier experts: the grouped kernels take one layout per (layer, class). The 32 bf16 experts run as a second,
  small grouped pass (their pairs masked out of the main one) rather than being requantized.
- Activation rotation precision: H . x in bf16 adds ~2^-9 relative rounding; measure KL with bf16 vs an f16 operand.
- No MTP: `--mtp` is refused for these containers; drafting is DFlash2 only.

## 4. Status (2026-12-07)

| step | state |
|---|---|
| I0-I2 | done; `rad_check_container.py` EXACT against the .rad for both containers |
| I3-I4 | done; `test_iqr_gemm` ALL OK (incl. TP2 rank shapes, K = 128 / 256); no KL run yet (no bf16 reference container) |
| I5 | done; sidecar v2 (fp8 e4m3 + scale), widened on the host through a 256-entry LUT |
| I6 | not ported; the RadixArk w4a16 DFlash2 drafter runs against these containers (lossless, 128-290 tok/s TP1) |
| I7 | TP2 done (`LoadIqrExpertClassSharded`: gate_up whole 128-row runs, down 128-column blocks + its cf slice); vision tower loads (tensors byte-identical to the -vision container), image request untested |

Greedy smoke (`tools/qwen4moe/rad/iqr_smoke.ps1`, 4 prompts, all coherent):

| model | tp | VRAM / rank | decode tok/s | short prefill tok/s |
|---|---|---|---|---|
| iq4r | 1 (device 1) | 17.9 GiB | ~105 | ~420 |
| iq4r | 2 | 10.5 GiB | ~130 | ~520 |
| iq8r | 2 | 18.1 GiB | ~130 | ~430 |

iq8r (34.9 GiB) is TP2-only on these cards.

### Prefill (2026-12-07)

First version prefilled at ~57% of the FP8 container's speed (TP2, 8k: iq4r 3430 tok/s, iq8r 3200, FP8 6000). Profile
(`R4DX_Q4_PREFILL_PROFILE=2`, phase skips `R4DX_Q4_PROF_SKIP=iqr_rot,iqr_main,iqr_bf16`) and fixes:

- iqrmad prefill: 16 rows per decoded 128 x 128 unit -> 64 (4 WMMA row tiles per decode).
- Tile lookup: a serial walk over all 256 expert offsets per block -> a block-parallel scan (it outweighed the GEMM at K = 256).
- bf16 outlier experts: lfm2's GEMV-style MoE prefill -> `r4dx_iqr_bf16_moe_prefill` (bf16 WMMA, exact products).
- iq8r experts: the generic w8a16 MoE prefill -> `r4dx_iqr_w8_moe_prefill` (B fragments straight from the w8a16 packing,
  bf16 WMMA over exact int8 codes, A unrounded, per-group scale fold).
- Trunk rot128 w8a16 linears at M > 64: one `r4dx_iqr_w8_gemm` launch instead of one w8a16 launch per 64 rows.
- gate_up rotation on the r token rows before the gather (8x fewer rows than the top-k pairs).

| TP2, prefill tok/s | 2k | 8k | 32k (TTFT) |
|---|---|---|---|
| FP8 (mxfp8 container) | 5714 | 6023 | 6006 (5.46 s) |
| iq4r | 6132 | 6237 | 6195 (5.30 s) |
| iq8r | 6745 | 6792 | 6725 (4.88 s) |
