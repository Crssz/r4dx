# qwen4moe: optimizations taken from the Radiance R9700 fork (2026-12-05)

Source: [machddev/radiance-r9700-qwen4](https://github.com/machddev/radiance-r9700-qwen4) (Apache-2.0), a fork of Radiance 2.5.0
tuned for Qwen4-35B-A3B on 2x R9700, TP2, under Linux with PCIe P2P. It reports 172 tok/s plain decode (no speculation),
319 tok/s with DFlash2 and 15.6k tok/s prefill. Its weights are rotated int8 (FWHT-128, group 128), with an int8 head.

This file records what was taken, what was measured here, and why the rest was not taken. Numbers are TP2 on the
FP8 container (`qwen4-35b-a3b-uncensored-mxfp8-head8-mtp.r4dx`), from `E:\models\r4dx\q4moe\radiance\`.

## Where the decode time goes (measured first)

`tool_q4moe_hc_decode_bench` runs `HyperConn::Prep` over 80 distinct weight sets: one decode token's worth. The weights total
640 MiB, so they cannot sit in the 64 MiB L3. Its timings come from HIP-graph replays measured on the wall clock. hipEvent
timings of many small kernels on this Windows stack are wrong, by about 10x too fast.

- Every rank reads all HC weights on every token, because HC is replicated: 2 blocks x 40 layers x 8 MiB bf16 = 640 MiB.
  - At 1 row this takes 1.9 ms per token, about 25% of a 7.8 ms TP2 step.
  - Per HC block, the kernels take: norm 3.2 us, down+inject 10.2 us, up+mix 9.8 us.
  - The graph node floor is 1.3 us per kernel. Net of the floor, both GEMVs run at about 480-495 GB/s. That is about 85% of
    the practical peak: a D2D copy reaches about 560 GB/s.
- The fused HC kernels launched one block row per activation row, so each verify row re-read the weights.
  - At 6 rows (a DFlash k=5 verify), one HC block took 37.5 us. At 16 rows it took 69.8 us.

## Taken

### 1. Multi-row fused HC kernels (lossless, default on)

The rows of a verify batch become the M dimension of the same WMMA chain, up to 16 per block. Each row runs the same
k order, the same split-K sum order and the same bf16 rounding points, so each row is bitwise its one-row result.
- `test_gpu_fuse_decode` compares the fused path against the unfused chain bit for bit at 1, 2, 6, 16 and 23 rows, on
  both shapes.
- Switch: `R4DX_Q4_HC_MULTIROW=0` restores the per-row kernels.

| rows | per-row | multi-row |
|---|---|---|
| 6 | 37.5 us per HC block | 24.5 us |
| 16 | 69.8 us | 25.4 us |

DFlash k=5 p_min=0.3, 512 tokens, TP2. Acceptance and output are identical in both runs:

| prompt | per-row | multi-row |
|---|---|---|
| code | 190.1 | 200.5 (+5.5%) |
| C++ | 186.1 | 196.2 (+5.4%) |
| math | 255.7 | 271.2 (+6.1%) |
| chat | 163.4 | 171.8 (+5.1%) |
| story | 145.9 | 153.3 (+5.1%) |

Plain decode is unchanged at about 127 tok/s.

### 2. MXFP8 HC weights (lossy, opt-in `R4DX_Q4_HC_FP8=1`)

This is Radiance's `RADIANCE_HC_QUANT_E4M3=1` idea. Radiance reports +12.9% MTP decode and mean KL 0.0114.
- **How it works:**
  - At load, the GPU quantizer (`r4dx_inkling2_quantize_pack_mxfp8_bf16`) makes MXFP8 copies of every layer's HC down and up
    weights: 330 MiB per rank. The bf16 weights stay.
  - The decode and verify rows (fewer than 128) read the MXFP8 copies, through two fused kernels in `hc_fused.hip`:
    `q4x_hc_prep_gemm1_rows_mxfp8` and `q4x_hc_prep_up_mix_rows_mxfp8`.
  - Prefill reads bf16 and is unchanged.
- **Kernel tuning:** `R4DX_Q4_HC_FP8_SK` sets the down GEMV's k split. The default, 8, was the best of 4, 8 and 16.
- **Microbench:** one HC block takes 14.5 us at 1 and 6 rows, against 23.8 us bf16. That is about 0.75 ms per token.
- **Accuracy:** on wikitext 8k at 64-token segments, KL against bf16 HC is 0.024 mean (max 0.34), with top-1 agreement on
  120/128 positions.
  - For scale, the 4-bit-to-FP8 head change measured KL 0.023 (116/128), and FP8 body against w4a16 measured 0.114.
- **Plain decode:** 127.3 -> 138.8 tok/s (+9.0%), on all five prompts.
- **DFlash:** code 226, C++ 205, math 295, chat 161, story 163 tok/s. The text changes slightly, so acceptance changes with
  it: chat fell from 2.63 to 2.34 tokens/round. Output is still identical to plain decode of the same model.

## Not taken, and why

- **Rotated-int8 body (i8a8, FWHT-128) with int8 WMMA prefill.** This is the main source of Radiance's 15.6k tok/s prefill.
  It needs a new quantization format, a converter and new GEMMs, which makes it a project of its own. Our FP8 prefill runs
  at about 3.9k tok/s at 32k, so this is the largest remaining gap.
- **n-gram (PLE) table in host RAM.** Radiance keeps the FP8 table, 19 GiB, in RAM (`ngram-placement: ram`). Ours is bf16,
  38 GB, read from NVMe.
  - The NVMe ceiling is about 94k random reads/s. At 16 rows per token, that caps prefill at about 5.9k tok/s.
  - FP8 prefill is GPU-bound below that cap, so RAM residency gains nothing today.
  - The bf16 table does not fit comfortably in this machine's 63.5 GB.
  - An FP8 sidecar would fit, if prefill ever approaches the cap.
- **P2P all-reduce work** (single-pass LDS coded AR, the lossy `wht6` wire, FlashOverlap). It needs PCIe P2P between the
  cards; this Windows setup has none.
- **AQL packet submission and lane chaining.** These are Linux ROCr internals; we run Windows HIP.
- **64-chunk two-stage QSA select.** Radiance gets +31-94% at 1M context. We cap at 262k, where this was not measured.
- **Adaptive DFlash2 block.** Radiance uses a short block when the context is 8192 or more, or when acceptance EMA drops
  below 1.2. Our `--dflash-p-min` already trims each round's drafts by confidence. Untested.
- **GPU OverDrive tuning** (-80 mV, 1385 MHz MCLK, 330 W). This is Linux sysfs; on Windows it would be a manual Adrenalin
  setting. Decode is memory-bound, so a higher memory clock would help directly.

## Follow-up: lossless FP8 tuning (2026-12-05)

Measured on TP2 with the FP8 container. Every change keeps the output bits.

### Where decode time goes

`R4DX_Q4_PROF_SKIP=<blocks>` is for profiling only, and its output is garbage. It skips the named blocks, so the drop in step
time is each block's cost in the real TP2 pipeline. The plain decode step was 7.79 ms.

| block | cost per step |
|---|---|
| HC | 1.52 ms |
| GDN | 1.44 ms |
| routed experts | 1.28 ms |
| router + shared expert | 0.94 ms |
| QSA | 0.91 ms |
| all-reduce | 0.37 ms |
| lm_head | 0.26 ms |
| everything else | about 1.0 ms |

- **lm_head:** the FP8 head GEMV already runs at bandwidth: about 640 GB/s in tool_mxfp8_gemm_bench, and the fallback tuning is
  within 1% of the best. There is nothing lossless to gain there.
- **Graph census** (`R4DX_Q4_GRAPH_STATS=1`): about 930 kernels per step per rank.

### Changes

- **MXFP8 MoE down at SK 1.** The rank's expert down has K = 256. At SK 8 each split is exactly one 32-K group, so the split
  sum is the same fma chain as SK 1, in the same order, and each group's product times its scale is exact. SK 1 skips the
  LDS split reduction. In `tool_mxfp8_moe_prefill_bench`:
  - prefill down, 1024-row chunk: 1628 -> 412 us
  - prefill down, 64-row segment: 841 -> 223 us
  - decode down, 48 pairs: 41.5 -> 27.5 us
  - prefill gate_up with MB 3 and NT 1: +9% (WV / MB / NPW / NT never change a row's bits)
- **Decode router and shared expert as one GEMV.** [router | shared gate | shared up] runs as a single bf16 GEMV at the router's
  SK. A row depends only on SK. `test_gpu_fuse_decode` FuseMoeCat checks it bit for bit. `R4DX_Q4_DEC_CAT=0` turns it off.

### Results

- **32k prefill TTFT:** 7.97 -> 6.20 s. The logits fnv is unchanged (b6fc6685468259f2).
- **Plain decode:** 127.4 -> about 134 tok/s.
- **DFlash k5:** code 211.4, C++ 201.2, math 282.5, chat 178.4, story 154.9 tok/s, with acceptance identical to the run before.

### Checked, nothing found

- **HC prefill up_mix: 8 waves per block.** 8 waves x 32 rows now share each LDS W tile (`HC_UM_WAVES`).
  - up_mix: 225 -> 175 us per 1024-row call. `test_gpu_hc_prefill` reports 0 differing elements.
  - In the model, hc.up at 8k fell from 211 to 172 ms, but TP2 prefill wall time did not move: the ranks are gated elsewhere.
- **HC prefill tiling, other knobs:** none gained.
  - Tried: Gemm1 MT, 1 tile per wave, UpMix RI, prefetching the epilogue loads (slower), and dropping the `Us` LDS spill.
  - `tool_q4moe_hc_prefill_bench` puts up_mix at 225 us and gemm1 at 101 us per 1024-row call, about 0.6 s of a 32k prefill.
  - After the up_mix change, about 0.5 s is left. TP2 wall time is bound by the cross-rank all-reduce, so the next prefill item is overlapping the all-reduce with compute.
- **NT 0 on the decode expert GEMVs:** it looked faster in the bench only because of L3 reuse. In the model it made no difference.
- **64-token segments:** they re-read about 330 MB of expert weights per layer, which is a bandwidth floor. Only larger chunks
  help.
## Follow-up 2: all-reduce overlap and GDN decode stacking (2026-12-05)

Both changes are lossless. Each one has an env var that turns it off.

### TP2 prefill: overlap the all-reduce with compute

`Qwen4MoeStage::RunLayersOverlap`: under `--tp 2` a prefill chunk is 2048 rows, run as two 1024-row halves. Each mixer and MoE block runs on half 0, then half 1. Half 0's all-reduce runs on its own stream (`ar_stream`) while the block runs on half 1. The next block's `Prep` of a half waits only for that half's all-reduce. Both ranks issue the all-reduces in the same order (h0, h1 per block). Bits do not change: the logits do not depend on the chunk size, and the halves are the 1024-row chunks of before.
- Eligible: TP, prefill, no capture/verify/only_layer, ≥ 1024 rows, grouped w4a16 MoE layers. Tap/PLE layers finish both halves first.
- The default chunk under `--tp 2` is now 2048 (`qwen4moe_model.cpp`). `R4DX_Q4_AR_OVERLAP=0` restores 1024 rows and the serial path.

| TP2 TTFT | off (1024 serial) | overlap 2048 | overlap 4096 |
|---|---|---|---|
| 8k | 1.55 s | 1.49-1.54 s | |
| 32k | 6.18-6.20 s | 5.55-5.62 s | 5.65 s |

Logits fnv: 8k 1a694a52899522e5, 32k b6fc6685468259f2. These are unchanged.

### Decode: stacked GDN input projections

The GDN layer used to run four input GEMVs per decode step. It now runs two:
- `[in_proj_qkv | in_proj_z]` (MXFP8) runs as one GEMV.
- `[in_proj_a | in_proj_b]` (bf16) runs as one GEMV.

This removes 60 launches per rank per step. MXFP8 row tiles are row-tile major, so stacking along N is a byte concatenation. A row's bits depend only on its split-K, and the stacked launch asserts the same SK. The container's qkv/z become `DeviceBuffer::View`s into the stack, so VRAM does not change (18.14 GiB at 8k). `R4DX_Q4_GDN_FUSE=0` turns this off.

| plain decode (TP2) | before | stacked |
|---|---|---|
| DFlash tool, 5 prompts | 134.3-134.6 tok/s | 137.2-138.3 tok/s |
| prefill bench, 4k ctx | 131.9 tok/s | 133.3-134.2 tok/s |

DFlash rounds and acceptance are identical on all 5 prompts, with output "identical". After both changes, DFlash runs at: code 212.8, C++ 209.1, math 287.2, chat 182.9 and story 155.6 tok/s.

### Tried, no gain (reverted)

- **SwiGLU fused into the MXFP8 expert down GEMV.** Each block recomputed the 256-wide `silu(g)*u` row: 40 fewer launches per rank, same bits, 137.4 vs 137.4 tok/s. The removed launch was not on the critical path. Fewer launches by itself is not the lever. Stacking GEMVs that are too small to fill the GPU is.
- `R4DX_Q4_GRAPH_STATS=1` now also prints the kernel names of the first two captured graphs. This is the census used to choose these targets.
## Files

- `src/model/qwen4moe/kernels/hc_fused.hip`: tile kernels (`SliceTile`, `HcPrep*TileKernel`) and MXFP8 kernels (`Mx*`).
- `src/model/qwen4moe/host/hc_conn.cpp`: the MXFP8 dispatch (`HyperConnWeights::down_mx` / `up_mx`).
- `src/model/qwen4moe_stage.cpp`: `R4DX_Q4_HC_FP8` load-time quantization (`make_hc`).
- `tests/model/qwen4moe/tool_q4moe_hc_decode_bench.cpp` and `test_gpu_fuse_decode.cpp`.
