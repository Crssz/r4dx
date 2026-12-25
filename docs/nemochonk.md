# NemoChonk-Nano-95B-A7B-Preview (`nemochonk`)

Support for `jikadafu/NemoChonk-Nano-95B-A7B-Preview-NSFW-Uncensored-GSQ-RCO` (target quant: `IQ3_XXS`, 40.57 GB GGUF v3; text-only, no vision tower, no MTP `nextn.*`, no DFlash drafter).

## Architecture

- 40 blocks total:
  - 32 **Gated DeltaProduct (GDP)** recurrent blocks (`ssm_n_group = 24`, `ssm_d_state = 128`, `ssm_d_inner = 1536`, `v_head_dim = 64`, `conv_kernel = 4`, `num_householder = 3`).
  - 8 **MQA + DSA Indexer** blocks (NoPE, `16` Q / `1` KV head of `256`, indexer `4` heads of `128`, `top_k = 2048`).
  - 4 dense tanh-clamped squared-ReLU FFN blocks (`12288`) and 28 **shortcut latent MoE** blocks (`512` routed experts, `top-10`, latent `768`, expert FFN `4096`, `1` shared expert, `NORMALIZED_SIGMOID` scale `3.16`, `router_bias_space = "score"`).
- 3-stream hyper-connection (wide residual) across every block and final readout.
- Vocab `262144` (Mistral Tekken `tekken-num3`), `max_position_embeddings = 1048576` (default `--max-ctx 32768`).
- Activation: smooth tanh-clamped ReLU² (`y = 16 * tanh(x / 16); relu(y)^2`).

## Conversion

`r4dx-convert` reads the GSQ-RCO GGUF directly (including `MXFP4`, `IQ3_XXS`, `IQ2_XS`, and `IQ2_XXS` dequantizers):

```bash
./build/linux-hip/src/convert/r4dx-convert \
  --gguf /path/to/NemoChonk-Nano-95B-A7B-Preview-NSFW-Uncensored-GSQ-RCO-IQ3_XXS.gguf \
  --out /path/to/nemochonk-nano.r4dx \
  --layout w8a16
```

Default `--layout w8a16` produces:
- Non-expert body & `lm_head`: `w8a16` (`g128`, with automatic `.bf16.w` fallback for unaligned small projections like `gdp.alpha` and `gdp.beta`).
- Routed experts: contiguous `[E, ...]` `w4a16` (`g64`, streamed per expert via `WriteTensorSlice`).

Extract the tokenizer directly from the GGUF:

```bash
python3 tools/convert_ref/extract_gguf_tokenizer.py \
  --gguf /path/to/NemoChonk-Nano-95B-A7B-Preview-NSFW-Uncensored-GSQ-RCO-IQ3_XXS.gguf \
  --out-dir /path/to/nemochonk-tok
```

## Run (1-GPU or 2-GPU Layer Split)

```bash
./build/linux-hip/src/cli/r4dx-cli \
  --model /path/to/nemochonk-nano.r4dx \
  --tokenizer-dir /path/to/nemochonk-tok \
  --dialect nemochonk \
  --tp 2 \
  --prompt "Explain Gated DeltaProduct in two sentences."
```

`--tp 2` uses balanced layer-split (`ChooseNemoChonkSplit`, ~20/20 blocks across 2× R9700 with a single 3-stream residual transfer per token at the split).

## Validation

- `test_gguf_iq_dequant`: exact bit-level checks for `MXFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS` and 3D slice dequantization.
- `test_nemochonk_config`: real 40-block geometry, limits, `Arch::kNemoChonk` detection, and invalid-config rejections.
- `test_nemochonk_gguf`: synthetic 4-block GGUF conversion in both `bf16` and hybrid `w8a16 + w4a16` layouts.
- `test_nemochonk_container`: full load and 2-stage layer-split load.
- `test_nemochonk_tiny_e2e`: on-device R9700 validation against `tools/convert_ref/make_tiny_nemochonk.py` fp32 reference (covering dense MQA, sparse DSA `n_kv > top_k`, GDP 3-step Householder, shortcut latent MoE, 3-stream HC, bit-exact checkpoint replay, bit-exact 2-stage layer split, and hybrid `w8a16 + w4a16`).
- `test_nemochonk_dialect`: dialect parsing, markers, EOS, and architecture cross-check.

## Performance & Optimizations

Measured on 2× AMD Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB VRAM each) with `nemochonk-nano-iq3xxs.r4dx` (52.85 GiB, hybrid `w8a16` + `w4a16 g64`), `--tp 2 --dialect nemochonk --max-ctx 4096 --temperature 0 --stats` (warm load `2.63–2.65 s`, VRAM `27.47 GiB` GPU 0 / `27.12 GiB` GPU 1):

| Prompt | Baseline Decode | Pass 1 Decode | Pass 2 Decode | Speedup vs Baseline | Baseline Prefill | Pass 1 Prefill | Pass 2 Prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| Math (`12 + 7 =`, 8 tok, 62 gen) | 13.88 tok/s | 41.78 tok/s | **50.57 tok/s** | **3.64×** | 72.74 tok/s | 87.58 tok/s | **107.10 tok/s** |
| Counting (`1..20`, 15 tok, 128 gen) | 13.41 tok/s | 41.89 tok/s | **49.71 tok/s** | **3.71×** | 162.50 tok/s | 160.79 tok/s | **162.22 tok/s** |
| Long prompt (1,335 tok, 32 gen) | 11.85 tok/s | 19.99 tok/s | **43.06 tok/s** | **3.63×** | 396.43 tok/s | 347.18 tok/s | **419.13 tok/s** |
| Sparse DSA (2,667 tok, `n_kv > 2048`, 32 gen) | — | — | **39.10 tok/s** | — | — | — | **445.06 tok/s** |

Implemented optimizations:

- **Pass 1:** warp-per-tile `w4a16` MoE dot product with 128-bit `uint4` loads (`W4DotTileWarp`), deterministic 2-pass `MoeDownW4Kernel`, 2-pass `RouterScoreKernel` + `RouterSelectTopKKernel`, warp-parallel `LinearBf16Kernel`, register-cached `GdpRecurrentKernel`, warp-shuffle `BlockSum`, `EnableW8WidePrefill()`, `prefill_chunk = 256`, GPU-side greedy argmax (`r4dx_argmax_bf16`).
- **Pass 2:**
  - `fp8 e4m3fn` KV cache with per-position fp32 scales (`r4dx_nc_append_kv_fp8`).
  - Warp-per-head online-softmax MQA attention with zero `__syncthreads()` in the KV loop and Split-KV (`split_kv = 8`) for `T == 1` decode (`r4dx_nc_mqa_attn_fp8`).
  - Parallel 2-pass DSA lightning indexer with bf16 `idx_k_cache` and exact 4-pass 8-bit radix top-k selection (`r4dx_nc_indexer_topk`).
  - Warp-parallel register-cached `RouterSelectTopKKernel` (`E <= 512`), fused `MoeReduceRmsNormKernel`, token-grouped `w4a16` prefill MoE (`T >= 8`) with tiled `[8][64]` shared memory, and fused `HcWriteMixReadNormKernel`.
  - Pinned host transfer/id/argmax buffers, secondary `aux_stream` (with dedicated 16 MiB `aux_arena`, rewound per layer) overlapping MoE shared expert with routed experts + `moe_latent_up`, and double-buffered 1-step-lagged 2-GPU pipeline prefill.
- **Pass 3 (sharded GDP, WMMA MoE, dense/sparse split HIP graph):**
  - Transposed sharded GDP state `[gh, v, 128]` with `lanes_per_col = 8`, `16` floats/lane, `96` blocks across 64 CUs, and zero `__syncthreads()` inside the token loop (`GdpPrepQKBetaDecayKernel` + `GdpRecurrentShardedKernel` + `GdpGateRmsNormKernel`).
  - `gfx1201` WMMA `16×16×16` `f16` `w4a16` MoE kernels (`MoeUpW4WmmaM1Kernel`, `MoeDownW4WmmaM1Kernel` with `SK=2`, and compact active-group `MoeBuildGroupPlanKernel` + `MoeUpW4WmmaGroupedKernel` / `MoeDownW4WmmaGroupedKernel` for `T >= 2` verify and prefill), storing `exp_act` in `f16`.
  - Dense/sparse split single-stream HIP graph capture (`decode_graph_dense` for `pos_ < top_k`, `decode_graph_sparse` for `pos_ >= top_k`; `allow_aux = false` inside capture to avoid cross-stream `hipGraphExec_t` stalls). Enabled by default (`R4DX_NC_GRAPH=1`).
  - Optional full `--layout w4a16` body+experts container (`51.44 GiB` vs `52.85 GiB` hybrid `w8a16 + w4a16`, ~`1.4 GiB` less VRAM total).

### Pass 3 Final Results (2× R9700, `--tp 2 --max-ctx 4096 --temperature 0`)

#### Plain Decode & Prefill (default split dense/sparse HIP graph)

| Prompt | `w8a16` Body Decode | `w8a16` Body Prefill | `w4a16` Body Decode | `w4a16` Body Prefill | Speedup vs Baseline Decode |
|---|---:|---:|---:|---:|---:|
| Math (`12 + 7 =`, 8 tok) | **65.49 tok/s** | 188.32 tok/s | **71.65 tok/s** | **207.19 tok/s** | **4.72× / 5.16×** |
| Counting (`1..20`, 15 tok, 128 gen) | **65.41 tok/s** | 308.93 tok/s | **70.51 tok/s** | **311.86 tok/s** | **4.88× / 5.26×** |
| Long prompt (1,335 tok, 32 gen) | **53.83 tok/s** | **2,553.76 tok/s** | **57.62 tok/s** | **2,283.97 tok/s** | **4.54× / 4.86×** |
| Sparse DSA (2,667 tok, 32 gen) | **47.30 tok/s** | **2,517.15 tok/s** | **49.75 tok/s** | **2,243.66 tok/s** | — |

VRAM (plain, `--max-ctx 4096`): `w8a16` body `27.47 GiB` GPU 0 / `27.11 GiB` GPU 1; `w4a16` body `26.74 GiB` GPU 0 / `26.39 GiB` GPU 1.

Runtime environment knobs:

- `R4DX_NC_GRAPH=0|1` (default `1`): dense/sparse split single-stream HIP graph capture for `DecodeStepGreedy` (opt out with `0`/`off`).
- `R4DX_NC_AUX_STREAM=0|1` (default `1`): secondary stream overlap for MoE shared/routed experts on eager/prefill/verify paths (disabled inside HIP graph capture).
- `R4DX_NC_DFLASH_TAP=next|head|mean|sum` (default `next`): hyper-connection readout weights used for DFlash2 `block_readout` target taps (`next` uses the following block's `hc_attn_read`, or `hc_head_read` on layer 39).

## DFlash2 Speculative Decoding

Supports `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`DFlash2DraftModel`, 921.7M params, `5` layers, `conv_kernel_size = 4`, `conv_group_size = 16`, `sliding_window = 4096` + 1 full/NoPE layer `[4]`, `block_size = 16`, `selector_rank = 256`, `selector_top_k = 32`, `target_layer_ids = [0, 10, 19, 29, 39]`, `tap_mode = "block_readout"`).

### Convert the drafter

```bash
./build/linux-hip/src/convert/r4dx-convert \
  --dflash-hf /path/to/NemoChonk-Nano-95B-A7B-DFlash2 \
  --out /path/to/nemochonk-nano-dflash2-w8a16.r4dx \
  --layout w8a16 --threads 8
```

(`--layout bf16` is `1.84 GB`, `--layout w8a16` is `1.07 GB`, `--layout w4a16` is `0.71 GB`.)

### Run with `--dflash`

```bash
./build/linux-hip/src/cli/r4dx-cli \
  --model /path/to/nemochonk-nano.r4dx \
  --tokenizer-dir /path/to/nemochonk-tok \
  --dialect nemochonk --tp 2 \
  --dflash /path/to/nemochonk-nano-dflash2-w8a16.r4dx \
  --dflash-k 7 \
  --prompt "Count from 1 to 20, separated by commas."
```

The drafter is loaded on the last stage (GPU 1 in `--tp 2`) next to `lm_head`, with host-resident selector codebooks and per-layer GDP `conv_state` / `ssm_state` verify-window rollback snapshots.

### Measured DFlash2 Results (2× R9700, `w8a16` drafter, `TAP=next`, `--dflash-k 7`, `--temperature 0`)

| Prompt | `w8a16` Target (Pass 3) | Acc (`w8a16`) | `w4a16` Target (Pass 3) | Acc (`w4a16`) | Total Speedup vs Baseline |
|---|---:|---:|---:|---:|---:|
| Math (`12 + 7 =`, 64 gen) | **94.31 tok/s** | 2.91 tok/rd (29.2%) | **102.79 tok/s** | 3.05 tok/rd (28.6%) | **6.79× / 7.41×** |
| Counting (`1..20`, 128 gen) | **98.15 tok/s** | 3.20 tok/rd (31.8%) | **103.78 tok/s** | 3.12 tok/rd (31.4%) | **7.32× / 7.74×** |
| Coding (Python LRU, 256 gen) | **71.48 tok/s** | 2.69 tok/rd (24.2%) | **83.83 tok/s** | 2.88 tok/rd (26.8%) | — |
| Long prompt (1,335 tok, 64 gen) | 31.00 tok/s | 2.21 tok/rd (17.2%) | 29.03 tok/s | 1.88 tok/rd (13.0%) | — |

*(With `--dflash-k 15` on `w8a16` target: counting `76.94 tok/s`, Python LRU `54.36 tok/s` — `k = 7` is the measured sweet spot.)*

VRAM with `--tp 2 --max-ctx 4096 --dflash ...w8a16.r4dx`: `w8a16` target `27.72 GiB` GPU 0 / `28.25 GiB` GPU 1; `w4a16` target `27.52 GiB` GPU 1 (`~4.34 GiB` free).

Tap-mode sweep on counting (`bf16` drafter, `--dflash-k 7`, pre-Pass 3): `next` **3.46 tok/rd** (48.55 tok/s) vs `head` 3.12 (44.36 tok/s), `mean` 3.05 (42.53 tok/s), `sum` 3.05 (44.83 tok/s).

### Pass 4 optimizations (2× R9700 `gfx1201`)

1. **Direct 2-GPU P2P transfer** (`hipMemcpyPeerAsync` + `hipStreamWaitEvent` with GPU-event `h2d_done_ev` backpressure): eliminates host-pinned bounce buffers and CPU `stream.Synchronize()` between stages in `RunChunk`, `Prefill`, `DecodeStepGreedy`, `VerifyWindow`, `ForwardAllLogits`, and `DflashEmbeddingProvider`.
2. **Split-KV for `T <= 16` verify windows** (`MqaAttnSplitFp8Kernel` `grid(n_heads, split_kv, T)` + `MqaSplitCombineKernel` `grid(n_heads, T)` with `split_kv = 4` for `2 <= T <= 16`).
3. **4-warp `DflashAttnLargeWindowKernel`** (128 threads/block with 2 KiB shared-memory partial merge, zero external scratch) for long-context DFlash2.
4. **Trimmed DFlash2 `DraftRound` `lm_head` + `topk`** to `active_rows = min(B, k + 1)` (halves draft `lm_head` and `topk` work at `k <= 7`).
5. **`ScopedW4a16WideRows(256)`** during `w4a16` body prefill (`T > 64`), closing the prefill gap vs `w8a16` body.

Measured Pass 4 results (`--tp 2 --max-ctx 4096 --temperature 0`, `R4DX_NC_DFLASH_TAP=next`, `w8a16` drafter, `--dflash-k 7`):

| Workload | `w8a16` Plain | `w4a16` Plain | `w8a16` DFlash2 | `w4a16` DFlash2 |
| --- | ---: | ---: | ---: | ---: |
| Math (`12 + 7 =`, 64 gen) | **67.77 tok/s** | **73.51 tok/s** | **97.05 tok/s** (2.82 tok/rd) | **105.82 tok/s** (2.91 tok/rd) |
| Counting (1–20, 128 gen) | **67.39 tok/s** | **73.45 tok/s** | **105.76 tok/s** (3.05 tok/rd) | **130.41 tok/s** (3.56 tok/rd) |
| Python LRU (256 gen) | — | — | **69.74 tok/s** (2.10 tok/rd, 33.2 rd/s) | **101.59 tok/s** (2.88 tok/rd) |
| Long 1.3K decode | **55.14 tok/s** | **60.06 tok/s** | **59.12 tok/s** (2.21 tok/rd) | **51.77 tok/s** (2.13 tok/rd) |
| Long 1.3K prefill | **2,494.46 tok/s** | **2,460.74 tok/s** | **2,526.99 tok/s** | **2,398.18 tok/s** |
| Long 2.6K sparse decode | **48.63 tok/s** | **51.99 tok/s** | — | — |
| Long 2.6K sparse prefill | **2,489.96 tok/s** | **2,509.07 tok/s** | — | — |

VRAM (Pass 4, `--tp 2 --max-ctx 4096`): `w4a16` plain `26.74` / `26.39 GiB` (DFlash2 `27.00` / `27.54 GiB`); `w8a16` plain `27.47` / `27.11 GiB` (DFlash2 `27.72` / `28.30 GiB`).

Remaining larger architectural opportunities (not yet implemented): native 3-bit (`IQ3_XXS`) expert storage & dequant kernel (`~47 GiB w4a16` -> `~32–36 GiB`), Tree-DFlash2 branching via `CandidateSelector`, and WMMA chunked WY-representation GDP prefill.

### Pass 5 architectural additions

1. **Native mixed-format GGUF expert storage & GPU dequant** (`--layout iq3xxs` in `r4dx-convert --gguf`):
   - Copies raw `IQ3_XXS` (98 B/256), `IQ2_XS` (74 B/256), `IQ2_XXS` (66 B/256), and `MXFP4` (17 B/32) expert tensors **losslessly** with zero requantization error (exact device constant tables generated in `src/kernels/src/iq_tables_device.inc`).
   - Conversion time: **15.99 s** (vs 138.72 s for `w4a16`, **8.7× faster**).
   - Container size: **37.35 GiB** (vs 51.44 GiB for `w4a16`, **14.1 GiB saved**).
   - VRAM (`--tp 2 --max-ctx 4096`): **18.11 GiB** GPU 0 / **20.93 GiB** GPU 1 (**13.75 / 10.93 GiB free** per R9700).
   - **Pass 6 (LDS LUTs + grouped `gfx1201` WMMA `16×16×16` `f16` native MoE kernels):**
     - `NativeLutSmem` caches the active format's LUT (`IQ3_XXS` 1 KiB, `IQ2_XS` 4 KiB, `IQ2_XXS` 2 KiB, `MXFP4` 64 B float) in LDS; `MXFP4` widened to 2 lanes/block; `MoeUpNativeM1Kernel` / `MoeDownNativeM1Kernel` cache activations in LDS with 8 warps/block (`T = 1`); `MoeUpNativeGroupedKernel` / `MoeDownNativeGroupedKernel` (`T >= 2`) reuse `MoeBuildGroupPlanKernel` and dequant 8-element IQ groups 1-to-1 straight into WMMA `f16` B-fragments.
     - Measured on 2× R9700 (`--tp 2 --max-ctx 4096 --temperature 0`, `w8a16` drafter, `k=7`, `TAP=next`):

| Workload | Native v1 (scalar) | Native v2 (LDS + WMMA) | Speedup |
| --- | ---: | ---: | ---: |
| Plain math (`12 + 7 =`, 64 gen) | 51.43 tok/s | **55.47 tok/s** | +7.9% |
| Plain counting (1–20, 128 gen) | 51.15 tok/s | **55.08 tok/s** | +7.7% |
| Plain 1.3K decode | 44.33 tok/s | **46.75 tok/s** | +5.5% |
| Plain 1.3K prefill | 199.24 tok/s | **1,852.79 tok/s** | **9.30×** |
| DFlash2 math (`k=7`) | 38.66 tok/s | **62.37 tok/s** (2.29 tok/rd) | **1.61×** |
| DFlash2 counting (`k=7`) | 40.43 tok/s | **89.49 tok/s** (3.28 tok/rd) | **2.21×** |
| DFlash2 Python LRU (256 gen) | — | **67.49 tok/s** (2.46 tok/rd) | — |
| DFlash2 1.3K decode (`k=7`) | — | **56.52 tok/s** (2.37 tok/rd) | prefill **1,841.97 tok/s** |
2. **WMMA chunked WY-representation GDP prefill** (`GdpChunkedWyWmmaKernel`, opt-in `R4DX_NC_GDP_WY=1`):
   - Implements chunk size `C = 16` Householder updates using `gfx1201` WMMA `16×16×16` `f16` (`K @ K^T`, `K @ S`, `K_scaled^T @ U`) with exact forward substitution for `(I + A)^{-1}`.
   - Verified coherent on `1.3K` and `2.6K` prefill, but measured **2,296.47 tok/s** (1.3K) / **2,247.00 tok/s** (2.6K) vs **2,460.74** / **2,509.07 tok/s** for the barrier-free register-only `GdpRecurrentShardedKernel`, so kept opt-in via `R4DX_NC_GDP_WY=1`.
3. **Tree-DFlash2 branching via `CandidateSelector`** (`opt-in R4DX_NC_DFLASH_TREE=1`, `R4DX_NC_DFLASH_TREE_NODES=12`):
   - Reuses `DflashDraft::DraftRound` + `CandidateSelector` bilinear scores in `SelectorTreeWalk` to propose a prefix tree (`<= 16` nodes, `parent[i] < i`, ancestor bitmask).
   - Tree-aware `GdpConcatConvSiluKernel` / `GdpRecurrentShardedKernel` (`tree_parent`), masked MQA (`tree_mask`), in-place KV compaction (`CommitVerifiedTree`), and compacted feature injection.
   - Measured on `w4a16` target (`w8a16` drafter, `k=7`, `nodes=12`):

| Workload | Chain DFlash2 | Tree-DFlash2 (`nodes=12`) | Notes |
| --- | ---: | ---: | --- |
| Math (`12 + 7 =`, 64 gen) | **105.82 tok/s** (2.91 tok/rd) | 82.97 tok/s (**3.20 tok/rd**) | Higher acceptance, 20 vs 22 rounds |
| Counting (1–20, 128 gen) | **130.41 tok/s** (3.56 tok/rd) | 94.76 tok/s (**3.56 tok/rd**) | Same rounds, higher 12-row verify cost |
| Python LRU (256 gen) | **101.59 tok/s** (2.88 tok/rd) | 83.11 tok/s (2.61 tok/rd) | Higher verify cost |
| Long 1.3K decode | 51.77 tok/s (2.13 tok/rd) | **68.59 tok/s** (**2.67 tok/rd**) | **+32.5% faster** (24 vs 30 rounds), prefill **2,561.54 tok/s** |
