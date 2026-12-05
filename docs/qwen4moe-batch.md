# qwen4moe batched decode (`r4dx-server --batch N`)

Status: written and compiled, NOT run on a GPU by its author (a no-GPU session). Nothing below is a measured claim.

Plain batched decode for the qwen4_moe architecture (Qwen4-35B-A3B): N slots, one forward per step over all active
slots, TP1 (including the 2-stage pipeline) and `--tp 2`. All logic lives in the `qwen4moe_*` files; no shared code
(`linear.*`, libr4d, `model.cpp`, Inkling2, `batch_plan.h`) was changed. `--batch` is refused together with `--mtp` or
`--dflash` (`CheckQwen4MoeFlags`, before any load).

## Flow

1. The prompt is prefilled into the single-sequence state as always (chunked prefill, vision, prompt checkpoint untouched).
2. `BatchImport(slot)` copies that state into slot `slot` (device-to-device, host sync-free except the position bookkeeping).
3. `DecodeBatch(rows)` feeds one token into each listed slot and returns each row's next token. Rows may be any subset in
   any order; a row's bits do not depend on the other rows (see "Exactness").
4. `BatchRelease(slot)` is host-only.

Position, M-RoPE offset and the slot table are `batch::SlotTable` (`src/model/batch_plan.h`, reused unchanged, max 16 slots).
Draw contract: a greedy row draws nothing, a sampled row draws exactly one uniform from its own rng, in row order.

## What is per-slot, and how each layer is batched

| State | Per slot | Batched step |
|---|---|---|
| GDN recurrent state + causal conv line (30 layers) | `GdnStateManager` per layer, `max_seqs = N`, window 1 | ONE libr4d `conv_update` + `recurrent_update` launch over all rows (cu / cache_idx / sidx arrays, `Qwen4MoeGdnCall::num_seqs`). Projections are M-row GEMMs. |
| QSA KV cache (10 layers, fp8 paged) | one `PagedKvCache` per slot per layer (`kv_slots`) | per-row loop: `QsaLayerCore::Forward` at T=1 on that slot's `QsaSeqState` (the lone-decode launch, so bit-identical to it). Projections / norms stay M-row. |
| QSA indexer / selection state | inside `QsaSeqState` | per-row loop with the KV |
| PLE conv state (bf16 `[hc*hidden, 9]` per PLE layer) | `ple_slots` | `PleLayer::ForwardRows`: M-row key/value projections, gate, norm; then the conv kernel per row on that slot's state |
| N-gram sidecar history (last 2 tokens) | `NgramIds::State` per slot (`Qwen4MoeModel`) | the slot's history is swapped in for the row's id lookup, then the single-sequence history is restored |
| 4-way hyper-connection residual stream | not state | M rows through the existing multi-row HC (`UseHcInjNorm` fused path for T <= 64) |
| Grouped MoE (256 experts, top-8) | not state | rows go through the existing multi-row plans (`GroupedMoePlanRows` / `Large`, `RunMoeGroupedW4a16`; MXFP8 decode GEMV up to 128 pairs; the trellis layout uses the host-routed `moe->Forward`) |
| LM head + argmax / summary | head buffers sized for N rows (`rows_head`, `head_rows_cap`) | one head GEMM over N rows, `ArgmaxRows` for greedy, `SummaryRows` for sampled |
| Single-sequence state (prefill state) | untouched by import and by batch steps | - |

HIP graphs and the TP prefill all-reduce overlap path are not used for a batch step (they are shape-specific to the
single-sequence decode).

### TP2

`Qwen4MoeTpModel::BatchImport / BatchRelease / DecodeBatch` are collective commands (`RunCollective`). Every rank holds its own
shard of every slot (GDN heads and KV heads split as in single-sequence TP decode). Per sampled row each rank gets its own copy of
the caller's rng; after the step `RequireAllEqual` checks the returned tokens and the per-row rng copies are compared (a
different draw count is a `TpDivergenceError`), then rank 0's rng is handed back. `--tp 2` caps `--batch` at 8 (server args).
The load-time warm-up runs per rank inside `TpWarmup`.

## Memory

Printed at load by every model that has slots:

    [r4dx::model::Qwen4MoeModel] batched decode: N slots x M tokens, X GiB

Per slot (all stages, per rank under TP; sharded dims divide by the world size):

    bytes/slot = 30 * (value_heads * value_dim * key_dim * 4  +  conv_dim * conv_kernel_state * 2)      GDN fp32 state + bf16 conv line
               + 10 * ( 2 * ceil(M/16) * 16 * kv_heads * head_dim * 1 )                                  fp8 K and V
               + QSA indexer state (QsaSeqState::Bytes, summed)  +  PLE conv states

`BatchBytes()` returns the exact total the code allocated; the print is that number. The GDN part is independent of M (about
value_heads * 128 * 128 * 4 bytes per GDN layer), the KV part is linear in M. Per-step scratch (the stage arena for N rows) comes on top
and is already inside the warmed arena; it is not counted in the print. Concrete GiB figures for the real container must be read
from the load log on a GPU run - none were measured.

## Exactness (what the test asserts, and what may legitimately differ)

Per-row kernels (norms, HC, PLE conv, QSA core at T=1, GDN conv/recurrent) give a row the same bits at any row count. The GEMMs
(projections, grouped MoE, head) are M-dependent: the tuning table can pick another kernel / split-K for M=3 than for M=1, which
changes bf16 rounding. So `chains alone == batched` is the intended result but is NOT guaranteed; the test prints the first diverging
token and the alone run's top-2 logit gap there so a near-tie is distinguishable from a bug. The test compares exactly.

## Warm-up

At the end of load (`Qwen4MoeLocalTextModel::Load`; under TP inside `TpWarmup` on every rank) `BatchWarmup` runs rows 1..N greedy
plus one sampled step on scratch slots, so kernels / plans / arenas for every row count are built before the first request, then
releases the slots. If `--batch-ctx` is too small to warm up on, it logs that and skips.

## Untested (everything on a GPU)

- All of it: no r4dx binary, GPU test, bench or server was run.
- greedy equality alone vs batched at M = 2..N (GEMM rounding, above), for every layout, TP1 pipeline split, and TP2.
- the trellis layout's batch path (host-routed MoE) - compiled, never run.
- memory figures; step latency / throughput gain (none measured; per-row QSA loop is expected to cost N small launches per attention layer).
- `--tp 2` with real transport under concurrent HTTP clients.
- vision requests while a batch is active (prefill of an image prompt uses the single-sequence state; M-RoPE offsets are carried
  per slot but never exercised with images).

## GPU validation commands (run by a person with the GPU)

Build (worktree or merged tree, preset win-hip):

    powershell -NoProfile -ExecutionPolicy Bypass -File tools\with_lock.ps1 -Name build -Run "cmake --build build\win-hip -j 6"

CPU tests (already run in the authoring session):

    build\win-hip\tests\server\test_server_args.exe
    build\win-hip\tests\server\test_dialect.exe
    build\win-hip\tests\server\test_batch_executor.exe

TP1 (device 1; `R4DX_Q4MOE_BATCH_CONTAINER` overrides the container, default `<models root>\r4dx\qwen4-35b-a3b-abliterated-w4a16.r4dx`):

    $env:HIP_VISIBLE_DEVICES = "1"
    build\win-hip\tests\model\qwen4moe\test_q4moe_batch_decode.exe

TP2 (both cards visible):

    Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    build\win-hip\tests\model\qwen4moe\test_q4moe_batch_decode.exe --tp 2

(or `ctest -R test_q4moe_batch_decode --output-on-failure` for exactly those two; exit 77 = skipped for a missing container / device.)

Server smoke - N concurrent requests, each greedy answer equal to a `--batch 0` server. Run the reference first, then the batched
server (never both at once on the same card):

    # reference
    build\win-hip\src\server\r4dx-server.exe --model <container> --port 8081 --batch 0 [--tp 2]
    # batched
    build\win-hip\src\server\r4dx-server.exe --model <container> --port 8082 --batch 4 --batch-ctx 4096 [--tp 2]

For each of 4 different prompts send `temperature 0, max_tokens 64` to the reference one at a time and record the text, then send
all 4 at the same instant to the batched server and compare each completion to its reference (identical text expected where the
GEMM rounding note above does not bite). Also check the batched server's log shows `batched decode: 4 slots x 4096 tokens, <X> GiB`
at load and that `--batch 4 --mtp 2` and `--batch 4 --dflash <x>` fail at startup with the message from `CheckQwen4MoeFlags`.
