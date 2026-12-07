# qwen4_moe hybrid: pipelined prefill + TP2 decode (design, 2026-12-07)

User decision (2026-12-07, after P0 of docs/qwen4moe-prefill-10k.md): "Hybrid": prefill as the two-stage pipeline
(iq8r 8.2k tok/s at 8k, 9.0k at 32k, no all-reduce), decode as TP2 (125 tok/s vs the pipeline's 88).

## 1. Why not the qwen35 hybrid as is (docs/pp-tp2-hybrid.md, H1)

H1 keeps two full weight sets per card: a TP rank (half of every layer) and a pipeline stage (all of half the layers), and
reshards the stage state into the TP layout after prefill. Per card that is TP + stage weights:

| container | TP rank | stage | sum | fits 31.9 GiB? |
|---|---|---|---|---|
| iq4r | 10.5 | 9.0 | 19.5 + state | yes |
| iq8r | 18.1 | 16.9 | 35.0 | **no** |
| FP8 (mxfp8) | ~18.5 | ~17.5 | ~36 | **no** |

## 2. The design: shared-shard stages

A stage's layer l in [a, b) is computed by the TWO TP shards of layer l on the same card, exactly as `--tp-mode emulate`
does (both ranks on one device, the "all-reduce" a local sum):

- the card's own TP rank r(d) is already resident: its layers [a, b) ARE the first shard (shared weights, shared state);
- a **complement** model holds rank r' = 1 - r(d)'s shards of layers [a, b) only (half a stage: iq8r ~8.5 GiB).

Per card: TP rank + complement = 1.5 TP ranks (iq8r ~27 GiB + state, iq4r ~15.5, FP8 ~28).

After the prompt is through both stages:

- own-rank state of [a, b) (GDN recurrent + conv state, QSA paged KV + index keys, PLE conv state) is already where TP decode
  reads it: zero copy;
- complement state of [a, b) is rank r' state in rank r' layout: copied byte for byte to the other card's TP rank
  (host-staged, no P2P). No reshard plan, no layout mapping: same objects, same shapes, by construction.

Bytes moved per hand-off = half of the per-sequence state (QSA KV is fp8 and only on the QSA layers; GDN state is fixed
size): ~0.1 GiB at 8k, ~1.4 GiB at 128k (estimate; H0 measures it). At ~20 GB/s host staging that is 5 ms / 70 ms.

Numerics: the stage computes each layer as the TP2 split does (same shard GEMMs, same split-K), only the sum of the two
partials happens locally in the emulate order instead of through the transport. TP2's all-reduce adds rank 0 + rank 1 in
a fixed order; emulate must use the same order, then hybrid prefill == TP2 prefill **bit for bit** (gate G1). If the
order cannot match, the gate falls back to KL <= the TP floor (as the qwen35 hybrid's G-H3).

## 3. Phases and gates

| phase | what | gate |
|---|---|---|
| H0 | state inventory per layer kind (GDN, QSA KV + `QsaSeqState`, PLE, batch slots excluded), byte sizes vs context, the emulate all-reduce order vs real | doc table; CPU only |
| H1 | `Qwen4MoeStage` runs a layer sub-range [a, b) of a TP rank's stage with a swappable comm (real transport / local pair sum) | TP2 prefill + decode unchanged (sha of 256 greedy tokens, 8k) |
| H2 | complement load: `LoadShard(rank r', layers [a, b))` on card d; VRAM budget check before load | iq8r loads on both cards, free VRAM >= KV need at --max-ctx |
| H3 | pipelined prefill over (own + complement) stages, chunk hand-off between cards (the existing qwen4moe pipeline hand-off) | G1: final hidden / logits of the prompt == TP2's, bit for bit (else KL gate) |
| H4 | state hand-off (complement -> other card), then TP2 decode | G2: 256 greedy tokens == TP2 at 8k / 32k / 128k |
| H5 | DFlash: the drafter's target-feature taps over the prompt from the stages | lossless verify; acceptance within 5% of TP2 |
| H6 | CLI / server `--hybrid on` for qwen4_moe, smoke, warm turns (next turn's prefill starts from TP state: both halves of [a, b) must be on card d again = the reverse copy), soak | TTFT <= 1.05x the P0 pipeline figures; decode >= 0.98x TP2 |

Warm turns (H6): after decode the TP state is split by rank; the next pipelined prefill on card d needs rank r' state of
[a, b) back in the complement: the reverse copy of H4 (same bytes). Prefix reuse (KV of the earlier turns) stays valid.

## 4. Expected

TTFT ~ the P0 pipeline (iq8r 1.00 s at 8k, 3.63 s at 32k) plus the emulate overhead (two half GEMMs instead of one full:
~5-10%) plus the hand-off (5-70 ms); decode = TP2 (125 tok/s, DFlash ~200-250). 10k prefill still needs the P2-P5 kernel
work of docs/qwen4moe-prefill-10k.md on top, now measured in this mode.

## 5. Risks

- The stage code assumes one comm per model; making it per-call (H1) touches the TP hot path: G1 of H1 guards it.
- VRAM on card 0 (desktop): iq8r ~27 GiB weights + KV; --max-ctx is capped by the budget check (H2).
- Two models' state objects on one card must not alias scratch (arenas are per stage: keep them separate).

## 6. H0 measurement (2026-12-07): the shared-shard stage is too slow

A stage of this design runs both TP shards of its layers on one card, the same work as `--tp 2 --tp-mode emulate --tp-devices
0,0`. Measured over all 40 layers on device 1, iq4r: **3616 / 3508 tok/s** at 8k / 32k, against **4316 / 4211** for TP1
on the same card: 0.84x. The two ranks each repeat the HC / norm work (~20% of a layer), and the local all-reduce adds to it.
Projected hybrid prefill = the pipeline's P0 figures x 0.84:

| | 8k | 32k | TP2 today |
|---|---|---|---|
| iq4r | ~5930 | ~6530 | 6213 / 6208 |
| iq8r | ~6860 | ~7540 | 6793 / 6734 |

That is +1% at 8k and +12% at 32k for a multi-week build: **not worth it as designed**. What remains:
- dual-resident H1 (full stage weights + TP rank, as on qwen35): pipeline prefill (iq8r 9.0k at 32k) with TP2 decode, but it
  fits only iq4r (19.5 GiB weights per card), not iq8r or FP8 (35-36 GiB);
- a single-thread dual-shard stage (both shards in one pass, the shared work done once): close to the pipeline's speed for all
  containers, but it is a rewrite of every TP-split op in the layer code.

## 7. Built: the dual-shard stage (2026-12-07, user's choice after section 6)

Not the emulate pair of section 2: one stage, one thread, both shards of a layer in one pass. The replicated work (HC prep /
inject, PLE, the tap) runs once; each split section (the mixer, the MoE block) runs once with this rank's shard and once with
the complement's, and the two partials are added with `r4dx_tp_add_bf16`, the all-reduce's own add. So every layer computes
the --tp 2 bits.

- `Qwen4MoeStageOptions::complement`: the other rank's shards of a contiguous range of the stage. These come from a second
  `LoadShard(rank 1 - r, [lo, hi))`, built by the same `build_layer` (no PLE).
- `Qwen4MoeChunk::dual`: run only that range, with `ReduceSplit` in place of `AllReduceBlock`. The range's first layer preps
  from h, not from the fused norm, which ran on the other GPU.
- `Export/ImportLayerState`: one layer's state as a host blob, rank-split part first (GDN recurrent + conv, QSA fp8 KV blocks),
  then the replicated part (QSA index keys / rope table, PLE conv).
- `Qwen4MoeModel::PrefillHybrid` (collective): rank 0 runs [0, k) plus the embedding / n-gram rows, rank 1 runs [k, L), with
  a two-slot pinned ring between them. The head is the ordinary collective one over the last row. Then each rank ships its
  complement state to the other rank's own layers. A warm call (pos > 0) first ships the other way. The n-gram leader skips
  share publish / consume waits during it, and the follower takes the leader's serial afterwards.
- `Qwen4MoeTpModel::Prefill` routes prompts of >= `R4DX_Q4_HYBRID_MIN` (1024) rows there when `R4DX_Q4_HYBRID=<k>|on`.
  The rank-thread heartbeats are bumped in its waits (the facade's 60 s progress watchdog).
- Refused for now: MTP, DFlash2 (spec window > 1), batch slots, images, capture.

Measured (`--tp 2`, `R4DX_Q4_PREFILL_CHUNK=1024`, greedy 64 tokens; the text is identical to --tp 2 in every run):

| container | split | 8k tok/s | 32k tok/s | 128k tok/s | TP2 8k / 32k / 128k | decode |
|---|---|---|---|---|---|---|
| iq4r | 20 | 6502 (+3%) | 7167 (+15%) | 6175 (+12%) | 6336 / 6208 / 5494 | = TP2 |
| iq8r | 22 | 6868 (+2%) | 7452 (+11%) | - | 6725 / 6739 / - | = TP2 |

- Chunk 2048 (the TP2 default) leaves 5 chunks at 8k, and the pipeline bubble eats the gain (iq4r 5672). Use 1024.
- iq8r at split 20 is SLOW (4836 at 32k). Device 0 drives the desktop, and something else holds ~4.5 GiB of it. At 27 GiB of
  ours, WDDM evicts buffers to system memory: every memory-bound phase on device 0 ran 2-5x slower (gdn.conv 162 vs 29 ms).
  Split 22 keeps device 0 at 26.1 GiB. Long contexts add KV on both sides, so iq8r hybrid has no room for large --max-ctx.
- The state hand-off is 24 ms at 8k, 52-83 ms at 32k and 224 ms at 128k (pageable blobs).
- Still duplicated in the complement pass: the router + MoE plan (~3%) and the QSA indexer (keys, scores, select: ~3%). Both
  are identical on the two shards and could be reused from the own pass.

Not done: warm turns (code path written, untested), DFlash2 under hybrid (the launcher's mode), a CLI flag, server smoke.

### 7.1 Reuse in the complement pass (2026-12-07)

The complement pass now reuses what the own pass computed from replicated weights:
- the QSA selection: RunQsa alternates own / complement piece by piece, and `QsaLayerCore::Forward(sel_from)` skips block
  keys, scores and select;
- the MoE routing: router top-k, shared-gate logit and the IQR expert sort.

The text is still identical to --tp 2. `R4DX_Q4_HYBRID_REUSE=0` recomputes both. Gain: iq8r stages -3% (32k, split 23:
7453 tok/s); iq4r within noise (6425 / 7228). The profile's estimate of 6% was inflated by its per-phase syncs.

Device 0 headroom moves with the desktop apps. At the time of this run, AMD Software held 6.6 GiB of VRAM and Edge 1.6 GiB.
iq8r at split 22 (26.1 GiB of ours on device 0) was fine in one run and 1.6x slower in the next; split 23 (25.7 GiB) held.
A split chosen from measured free VRAM at load would be more robust than a fixed one.

### 7.2 Full sweep, 4k–512k (2026-12-07)

`R4DX_Q4_PREFILL_CHUNK=1024`, split 20 (`iq4r`) / 23 (`iq8r`), `--tp 2`, `--max-tokens 256`, greedy. Raw rows in
`E:\models\r4dx\q4moe\iqr\pfdec\results.csv`. Prefill tok/s (TTFT s) against TP2:

| prompt | iq4r hybrid | iq4r TP2 | delta | iq8r hybrid | iq8r TP2 | delta | decode (iq4r / iq8r) |
|---|---|---|---|---|---|---|---|
| 4,102 | 5662 (0.72) | 6059 (0.68) | -7% | 6160 (0.67)\* | 6751 (0.61) | -9% | 117 / 126 |
| 16,398 | 6978 (2.35) | 6168 (2.66) | +13% | 7288 (2.25) | 6714 (2.44) | +9% | 124 / 122 |
| 32,781 | 7141 (4.59) | 6049 (5.42) | +18% | 7440 (4.41) | 6698 (4.89) | +11% | 123 / 116 |
| 65,619 | 7118 (9.22) | 5967 (11.0) | +19% | 7405 (8.86) | 6493 (10.1) | +14% | 122 / 123 |
| 131,225 | 6650 (19.7) | 5494 (23.9) | +21% | 4963 (26.4) **[VRAM]** | 5892 (22.3) | -16% | 116 / 117 |
| 265,012 | 5909 (44.9) | 4475 (59.2) | +32% | 3270 (81.0) **[VRAM]** | 4735 (56.0) | -31% | 104 / 106 |
| 535,012 | 4321 (124) | 2791 (192) | +55% | — **[VRAM]** | 2889 (185) | — | 73 / — |

- `iq4r` wins from 16k up by +13–55% (124 s vs 192 s TTFT at 512k). At 4k the pipeline fill/drain cost makes hybrid 7–9% slower
  than TP2, so the auto threshold should stay above 4k (e.g. 8192 rows).
- **[VRAM]** `iq8r` wins from 16k to 64k (+9–14%), then regresses at 128k (-16%) and 256k (-31%) as KV + complement weights
  overflow device 0's free VRAM into WDDM system memory (512k skipped).
- \*: `iq8r` 4k produced bit-identical text to TP2 and printed all `[stats]` lines, then faulted with `0xC0000005` inside
  `amdhip64_7.dll` (`__hipUnregisterFatBinary` from `ucrtbase.dll` `exit()`, same class as `docs/tp.md` N63). Inspection of
  `~Qwen4MoeTpModel` also found `hybrid_` (`PinnedBuffer` host allocations) being freed on the facade thread after
  `ranks_.clear()` instead of on `ranks_[0]->worker`; moved onto `ranks_[0]->worker` alongside `group_`.

### 7.3 Auto-split from free VRAM and TP2 fallback (2026-12-07)

- `R4DX_Q4_HYBRID=auto` (or `on`) selects the split boundary `k` automatically at load (`src/model/qwen4moe_hybrid_budget.h`,
  `ChooseHybridSplit`) from measured per-card free VRAM and falls back cleanly to plain TP2 whenever no `k` within the balance
  band (`max(k, L - k) <= ceil(0.65 * L)`) fits with a 1.5 GiB reserve per card (or when MTP, DFlash2, `spec_window > 1`, or
  `batch_slots > 0` are active).
- On Windows WDDM, `hipMemGetInfo` and DXGI `Budget` alone miss VRAM already held by desktop apps on device 0;
  `r4dx::core::QueryLocalVramBudget` (`src/core/direct_storage.cpp`) combines `IDXGIAdapter3::QueryVideoMemoryInfo` with
  PDH's per-LUID `\GPU Adapter Memory(...)\Dedicated Usage` counter so device 0's true free VRAM is seen at load.
- Default `R4DX_Q4_HYBRID_MIN` raised from `1024` to `8192` rows so short prompts (including 4k) stay on TP2 (`chunk_rows_ = 2048`),
  while prompts >= 8192 rows use `PrefillHybrid` with `hybrid_chunk_rows_ = 1024` automatically (no `R4DX_Q4_PREFILL_CHUNK` needed).
- Verified live: `iq4r` 4k falls back to TP2 (6214 tok/s); `iq4r` 16k picks `k = 20` and runs hybrid (7123 tok/s, est. 15.30/15.39 GiB
  vs actual 15.30/15.36 GiB); `iq8r` 256k detects insufficient VRAM (est. 31.16/28.74 GiB vs 30.82/28.24 GiB avail) and falls back
  to TP2 (`EXIT=0`). CPU unit test: `test_qwen4moe_hybrid_budget_cpu`.

### 7.4 DFlash2 under hybrid (H5, 2026-12-07)

- `PrefillHybrid` now supports `--dflash`: each rank taps its own layers in `[my_lo, my_hi)` for the last `min(total, tap_ring_)`
  rows, exchanges the peer's tapped layers inside the existing `kStatePosted` -> `kStateDone` barrier (`sh.tap_host`), and calls
  `InjectCaptured` identically on both ranks. Complement GDN state managers use the same `m.spec_window` so `ConvSeqStride()`
  matches the own rank's state layout byte for byte.
- Verified live on `iq4r` 16k (`R4DX_Q4_HYBRID=auto`, `--dflash qwen4-35b-a3b-dflash2-w4a16.r4dx --dflash-k 5 --dflash-p-min 0.3`,
  greedy 256 tokens): **7307 tok/s** prefill (2.24 s), **234 tok/s** decode (66.7% acceptance, 4.13 tok/round), `EXIT=0`,
  **bit-identical** output to TP2 plain.
