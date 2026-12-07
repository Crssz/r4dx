# qwen4_moe prefill to 10k tok/s -- plan (2026-12-07)

Goal: prefill >= 10,000 tok/s at TP2 on the two R9700s for prompts up to 32k, lossless first (bit-for-bit the same
weights and arithmetic class as today), for the IQR containers (iq4r, iq8r) and, where the change is generic, the FP8
container too. Long context (>= 128k) is a separate, smaller target (section 5).

## 1. Where we are (TP2, `r4dx-cli --stats`, greedy, 256 decode tokens; full sweep in section 6)

| prompt | FP8 | iq4r | iq8r | iq4r hybrid | iq8r hybrid |
|---|---|---|---|---|---|
| 4k | 6003 | 6059 | 6751 | 5662 | 6160 |
| 32k | 5913 | 6049 | 6698 | 7141 | 7440 |
| 128k | 5305 | 5494 | 5892 | 6650 | 4963 (VRAM) |
| 512k | 2687 | 2791 | 2889 | 4321 | — (VRAM) |

10k at 8k means cutting the iq8r prefill from 1.21 s to 0.82 s (-32%), iq4r -38%.

## 2. Where the time goes

`R4DX_Q4_PREFILL_PROFILE=2` (a device sync per phase: absolute times are ~2x the real ones, shares are what count),
8207-row prompt, rank 0 GPU time:

| bucket | phases | FP8 | iq4r | iq8r | iq8r @128k |
|---|---|---|---|---|---|
| hyper-connections | hc.inject, hc.up, hc.down, hc, hc.norm | 34% | 35% | 36% | 33% |
| QSA attention | attn, scores, select, prep, bkeys | 15% | 16% | 17% | 29% |
| routed experts | moe.gate_up, moe.down, silu | 16% | 18% | 14% | 12% |
| trunk linears | gdn.qkv/z/out, qsa.proj/o, moe.shared | 18% | 15% | 16% | 14% |
| MoE glue | router, plan, combine | 6% | 6% | 6% | 6% |
| GDN recurrence etc. | scan, conv, norm, kkt, ab, commit, misc | 8% | 8% | 8% | 6% |
| all-reduce, ple, submit | | 3% | 4% | 4% | 1% |

**Open question:** `hc.inject` alone is 18% (FP8, iq4r, iq8r alike). At prefill it is `q4x_hc_pf_inject`, an
element-wise residual update (~36 KB per row moved). At 8k x 80 calls that is ~24 GB, so ~45 ms at bandwidth, but it
measures ~200 ms real. In the TP2 overlap path (`R4DX_Q4_AR_OVERLAP`, default on) the `finish()` before it waits on
the all-reduce event, so the phase probably also absorbs all-reduce wait time. Step P0 separates the two.

## 3. Steps

Each step lands only if the greedy smoke is unchanged and `test_iqr_gemm` / the existing qwen4moe tests pass. P4 is
the only lossy step: it needs a KL gate.

| step | what | expected | risk |
|---|---|---|---|
| **P0** measure | (a) iq4r TP1 on device 1: `hc.inject` share without TP. (b) TP2 with `R4DX_Q4_AR_OVERLAP=0`. (c) `R4DX_Q4_PREFILL_CHUNK` 1024 / 2048 / 4096 / 8192. (d) two-stage layer pipeline over both GPUs instead of TP2 (`--tp 1`, both visible; iq8r needs your OK, since earlier it was "TP2 only"). Zero code. | decides P1's target; (c) maybe +5-10%; (d) unknown, possibly the biggest single win (no per-layer all-reduce, full-width GEMMs) | none |
| **P1** HC prefill | If P0 shows real compute: one kernel `inject + stats` (both read the 16 KB/row residual stream; today h is re-read by inject, stats, gemm1 and up_mix) and `gemm1 + up_mix` on LDS-resident rows. If P0 shows all-reduce wait: move the wait off the critical path (inject on the half not waiting, deeper split than 2 halves). | HC 35% -> ~15%: **-20%** | HC fusion was a decode no-go before (different shape) |
| **P2** MoE glue | silu-mul into the gate_up epilogue, the combine into the down epilogue (write `w * y` straight into the output row with atomics-free per-row ownership), router top-k + sort in one kernel. | **-4%** | low |
| **P3** trunk + QSA projections | 128-row tiles for the dense int8 GEMM (better weight reuse than 64), rotate once per shared input (gdn qkv + z, shared gate + up). | **-4%** | low |
| **P4** int8 activations (lossy, opt-in) | iq8r and the trunk already hold int8 weights: per-row int8 A with RDNA4's iu8 WMMA (2x the bf16 rate). Gate: KL vs today's output <= the kl_rung4 threshold on the reference prompts, greedy smoke equal on the 4 smoke prompts. | GEMMs 30% -> ~15%: **-12%** | accuracy; needs the gate |
| **P5** iq4r decode cost | iq4r spends ~1.4x iq8r on the experts (the trellis decode per unit). Cache decoded f16 units across a chunk's 64-row tiles of the same expert (one decode per expert per chunk instead of per tile). | iq4r experts -30% | LDS size |

Expected without P4: P1 + P2 + P3 ~ -28% -> iq8r ~9.4k, iq4r ~8.5k at 8k. With P4: iq8r ~10.5k, iq4r ~9.5k. P0 (d) may
change everything above (if the two-stage pipeline beats TP2, P1-P3 are re-profiled in that mode).

## 4. Order

P0 (half a day, no code) -> P1 -> P2 + P3 -> re-profile -> P4 only if still short of 10k and you approve a lossy
mode -> P5 for iq4r.

## 5. Long context (>= 128k)

At 128k the QSA share is 29% and growing (scores + select = the indexer: 15%); at 512k prefill is 2.8k tok/s. 10k is not
reachable there by GEMM work; the long-context track is the indexer (fp8 index keys, block-level pre-select) and is
planned separately after P0-P3.

## 6. Full sweep (2026-12-07, TP2, `--max-tokens 256`, DFlash2 = RadixArk w4a16 drafter k=5 p_min=0.3, MTP 2 = FP8 container's own head)

Prefill tok/s (TTFT s). Hybrid runs use `R4DX_Q4_PREFILL_CHUNK=1024`, split 20 (`iq4r`) / 23 (`iq8r`):

| prompt tokens | FP8 | iq4r | iq8r | iq4r hybrid | iq8r hybrid |
|---|---|---|---|---|---|
| 4,102 | 6003 (0.68) | 6059 (0.68) | 6751 (0.61) | 5662 (0.72) | 6160 (0.67)\* |
| 16,398 | 6032 (2.72) | 6168 (2.66) | 6714 (2.44) | 6978 (2.35) | 7288 (2.25) |
| 32,781 | 5913 (5.54) | 6049 (5.42) | 6698 (4.89) | 7141 (4.59) | 7440 (4.41) |
| 65,619 | 5645 (11.6) | 5967 (11.0) | 6493 (10.1) | 7118 (9.22) | 7405 (8.86) |
| 131,225 | 5305 (24.7) | 5494 (23.9) | 5892 (22.3) | 6650 (19.7) | 4963 (26.4) **[VRAM]** |
| 265,012 | 4367 (60.7) | 4475 (59.2) | 4735 (56.0) | 5909 (44.9) | 3270 (81.0) **[VRAM]** |
| 535,012 | 2687 (199) | 2791 (192) | 2889 (185) | 4321 (124) | — **[VRAM]** |

- **[VRAM]**: `iq8r hybrid` at 128k+ exceeds device 0's free VRAM (desktop apps resident); WDDM evicts buffers to system memory (512k skipped).
- \*: `iq8r hybrid` 4k printed identical text and full `[stats]`, then exited `-1073741819` (`0xC0000005` in `amdhip64_7.dll` `__hipUnregisterFatBinary` at process teardown; see `docs/qwen4moe-hybrid.md` 7.2).

Decode tok/s after the prompt:

| prompt tokens | FP8 plain | FP8 MTP 2 | FP8 DFlash2 | iq4r plain | iq4r hybrid | iq4r DFlash2 | iq8r plain | iq8r hybrid | iq8r DFlash2 |
|---|---|---|---|---|---|---|---|---|---|
| 4,102 | 133 | 203 | 252 | 127 | 117 | 250 | 127 | 126\* | 240 |
| 16,398 | 132 | 214 | 247 | 125 | 124 | 234 | 125 | 122 | 230 |
| 32,781 | 131 | 200 | 185 | 125 | 123 | 245 | 127 | 116 | 174 |
| 65,619 | 132 | 204 | 224 | 126 | 122 | 244 | 127 | 123 | 215 |
| 131,225 | 129 | 201 | 179 | 124 | 116 | 199 | 125 | 117 | 204 |
| 265,012 | 112 | 145 | 151 | 107 | 104 | 149 | 108 | 106 | 163 |
| 535,012 | 76 | 106 | 152 | 73 | 73 | 161 | 74 | — | 154 |

Speculative decode depends on content: the prompt ends with a code-writing request; the outputs differ by model, so
acceptance does too. Raw rows: `E:\models\r4dx\q4moe\iqr\pfdec\results.csv`.

## 7. P0 results (2026-12-07)

Prefill tok/s (decode tok/s), real runs without profiling:

| mode | iq4r 8k | iq4r 32k | iq8r 8k | iq8r 32k |
|---|---|---|---|---|
| TP2, chunk 2048 (default) | 6213 (124) | 6208 (124) | 6793 (126) | 6734 (126) |
| TP2, chunk 1024 | 5251 | 5129 | 5752 | 5716 |
| TP2, chunk 4096 | 6372 (124) | 6282 | **6866** (124) | 6834 |
| TP2, all-reduce overlap off | 5549 | 5425 | 5933 | 5953 |
| two-stage pipeline (`--tp 1`, both GPUs), chunk 1024 (default) | **7098** (88) | **7815** (87) | **8209** (88) | **9031** (87) |
| two-stage pipeline, chunk 2048 | 6337 | 7527 | 7344 | 8770 |
| two-stage pipeline, chunk 4096 | 5320 | 7088 | 6132 | 8217 |
| one GPU (device 1) | 4316 (100) | 4211 (99) | - | - |

Findings:
- `hc.inject`'s 18% under TP2 was the all-reduce wait. It is 2.9% at TP1 and 3-4% at TP2 with overlap off, where the
  all-reduce shows as its own phase: 12% (rank 0) / 25% (rank 1). Without P2P the all-reduce goes through host memory;
  overlap hides only part of it. The real HC compute share is ~15-18%, not 35%.
- The two-stage pipeline beats TP2 for prefill by 14-34% (no all-reduce, full-width GEMMs): iq8r already does 9.0k at 32k.
  But its decode is 87-88 tok/s against TP2's 124-126: one GPU works per token, the other waits.
- Pipeline stages are slightly unbalanced (profile: 1535 vs 1377 ms for layers 0-19 / 20-39), and QSA attention is 16-19% of
  each stage (no head split in this mode).

## 8. P1–P3 lossless kernel results (2026-12-07, hybrid mode `R4DX_Q4_HYBRID=auto`)

Every change below is bit-exact (`test_iqr_gemm` ALL OK; 256-token greedy outputs byte-identical to TP2):

- **P1 (HC prefill)**: `q4x_hc_pf_inject_stats` (`src/model/qwen4moe/kernels/hc_prefill.hip`) fuses `Inject` with the next block's
  `Stats` (`HyperConn::InjectAndStats` -> `PrepWithInv`), skipping the 16 KB/row residual re-read and launch for `hc.norm` between
  sub-blocks.
- **P2 (MoE glue)**:
  - `r4dx_iqr_silu_mul_rot128_bf16` (`src/kernels/src/iqr_gemm.hip`) fuses `silu(gate) * up` with the `down` input `rot128` and
    skips writing unrotated `act` on the 32 layers without bf16 outlier experts.
  - Separate `iqr_act_rot` buffer keeps `iqr_rot`, `iqr_xrot`, and `mx_xs` intact across the hybrid dual-shard complement pass,
    skipping the complement pass's `moe_sort`, `rot128`, and gathers.
  - Vectorized `CombineRowsVec8Kernel` (`src/model/qwen4moe/kernels/moe_w4a16_grouped.hip`, 8 bf16/thread, 1 block/row at H=2048).
- **P3 (trunk + QSA projections)**:
  - 128-row M tiles (`kTM = 128`, `kSub = 8`) in `r4dx_iqr_w8_gemm` for `M >= 128` (2x int8 weight + unpack reuse).
  - `PreRotatedActivationScope` (`src/model/linear.h`, `linear.cpp`, `qwen4moe_stage.cpp`) rotates `m.x` once per mixer block
    (shared across GDN `qkv`/`z` and QSA `qg`/`k`/`v`, own + complement) and once per MoE block (shared across `shared_gate_up`
    and routed `gate_up`).

Measured (`--tp 2`, `R4DX_Q4_HYBRID=auto`, `--max-tokens 256`, greedy, bit-identical to TP2):

| run | TP2 baseline | hybrid sweep (before P1–P3) | hybrid after P1–P3 | delta vs sweep / TP2 | decode |
|---|---|---|---|---|---|
| `iq4r` 16k (split 20) | 6168 (2.66 s) | 6978 (2.35 s) | **7374** (2.22 s) | +5.7% / +19.6% | 120 |
| `iq4r` 32k (split 20) | 6049 (5.42 s) | 7141 (4.59 s) | **7630** (4.30 s) | +6.8% / +26.1% | 126 |
| `iq8r` 32k (auto split 22) | 6698 (4.89 s) | 7440 (4.41 s) | **8131** (4.03 s) | +9.3% / +21.4% | 126 |

Next in the plan: **P5** (lossless `iq4r` trellis decoded-unit reuse across tiles) and/or **P4** (lossy opt-in int8 activations with
RDNA4 `iu8` WMMA, pending approval + KL gate).

## 9. P5 and P4 results (2026-12-07)

- **P5 (`iq4r` trellis decode)**:
  - **128-row / single-block-per-expert** (`grid(N/128, n_experts)`, `kTM = 128`): **regressed** (`iq4r` 32k dropped from 7630 to
    6919 tok/s, -9%) due to higher VGPR pressure (8 accumulator tiles) and hot-expert serialization across CUs; at chunk=1024 the
    average expert only has ~32 rows (< 64), so most experts already run in a single tile. Reverted.
  - **Coalesced register-carried `prev` decode** (kept in `src/kernels/src/iqr_gemm.hip`, keeping `kPfTM = 64` + `ResolveTile`):
    cuts trellis unit global loads from 16 to 9 per thread; bit-identical (`test_iqr_gemm` ALL OK), `iq4r` 32k hybrid **7651 tok/s**
    (4.28 s vs 4.30 s).
- **P4 (lossy per-(row, 128-K) int8 activations with RDNA4 `v_wmma_i32_16x16x16_iu8`, tested and reverted)**:
  - Implemented fused `rot128_i8` / `silu_mul_rot128_i8` + `iqrw8_i8_prefill_kernel` using `w ^ 0x80808080u` directly on the
    existing w8a16 packed weights (`rel_rms = 0.70%` vs bf16 in `TestDenseW8I8`, coherent greedy code output).
  - Measured at 32k hybrid: `iq8r` **8098 tok/s** vs lossless bf16 **8131 tok/s** (-0.4%); `iq4r` **7448 tok/s** vs **7651 tok/s**.
  - **Why**: at chunk=1024, routed experts average ~32 rows/expert (64 FLOP/byte) and dense 128-row tiles are ~256 FLOP/byte — both
    sit below RDNA4's bf16 ridge point (~312 FLOP/byte), so `iq8r` GEMMs are VRAM-bandwidth bound on weight reads rather than
    WMMA-compute bound, and the per-128 activation scale loads offset the faster `iu8` WMMA issue rate. Reverted to keep the
    runtime 100% lossless.
