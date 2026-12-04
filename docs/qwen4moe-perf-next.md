# qwen4moe performance: state and next work (handoff, 2026-12-04)

This is for whoever continues qwen4moe (Qwen4-35B-A3B, w4a16) performance work: a person or an agent. It says
where things stand on `main` (merge `41a143e`), how to measure, which rules keep results trustworthy, and which
tasks are next, in priority order. `docs/qwen4moe.md` is stale: it still describes Flash-Next. Trust this file
and the code.

## 1. Where things stand

Hardware: two R9700 (gfx1201, 32 GB each). Device 0 also drives the desktop.

Artifacts:
- Container: `E:\models\r4dx\qwen4-35b-a3b-abliterated-w4a16.r4dx`. It has no MTP head.
- MTP container: `...-w4a16-mtp.r4dx`.
- Sidecar: `E:\models\r4dx\qwen4-35b-a3b-abliterated.r4dx-ngram`.
- Tokenizer: `E:\models\Qwen\Qwen4-35B-A3B\tokenizer-compat`.

Server launcher: the Desktop `run-r4dx-server.ps1` runs TP2 with `--mtp 2`, `--max-ctx 262144`, on port 8080.

### Prefill (TTFT), default build, bit-exact vs the 1d511c1 baseline

Measured with `tool_q4moe_prefill_bench` on random-id prompts.

| prompt | TP1 (2-stage pipeline) | TP2 |
|---|---|---|
| 32k | 3.89 s (8.4k tok/s) | 5.76 s (5.7k tok/s) |
| 128k | ~17.7-18.1 s (~7.4k tok/s) | 26.2 s (5.0k tok/s) |
| 128k with `R4DX_Q4_QSA_WMMA=1` | 17.0 s | 24.4 s |

The day started at 98.9 s for 128k on TP1.

Profile at 128k TP1, per stage (about 16.5 s GPU):

| phase | share | time |
|---|---|---|
| qsa.attn | 26-28% | ~4.3 s |
| moe.gate_up | 11% | |
| hc.up | 8% | |
| qsa.scores | 7% | |
| moe.down | 7% | |
| gdn.qkv | 4.5% | |
| moe.shared | 4% | |
| qsa.select | 3.6% | |
| everything else | small | |

### Decode

- Bench, plain, no MTP:
  - TP1: 97 tok/s at 32k context, 90 at 128k.
  - TP2: 130 at 32k, 118 at 128k.
- Server, TP2, short context, 600-800 generated tokens:

| `--mtp` | technical, temp 0 | technical, temp 0.7 | prose, temp 0.7 | prose, temp 1.0 |
|---|---|---|---|---|
| 0 | 143 | 138 | 133 | 123 |
| 1 | 177 | 171 | **150** | **137** |
| 2 | **206** | **184** | 143 | 133 |
| 3 | 184 | 169 | 132 | 116 |

Prose accepts far fewer drafts: 1.5-1.7 tokens per round, against 2.1-2.3 on technical text.

Decode is not bandwidth bound. A token reads about 1.7 GB of active weights, split over two GPUs; at about
640 GB/s per card that would allow several hundred tok/s. The 130-140 tok/s plain decode is overhead:
- kernel launches,
- host syncs,
- per-layer all-reduces over PCIe (TP2).

## 2. Rules (they protect the numbers)

1. **Locks.** Every GPU process goes through `tools\with_lock.ps1 -Name gpu -Run "<cmdline>"`, and every build
   through `-Name build`. This covers benches, tests, the server, and anything that reads the sidecar.
   - Never overlap a model load with bulk disk I/O on E:. DirectStorage has crashed the machine.
   - Check `Get-Process r4dx-server` before a GPU run. A running server holds the GPUs.
   - If `-Run` quoting is awkward, put the command line in a `.cmd` file and run that.
2. **Accuracy gate.** Run the bench against the stored baseline logits:

   ```
   tool_q4moe_prefill_bench --tokens 32768 --segment 4096 --decode 16 \
     --compare-logits E:\models\r4dx\q4moe\bench\baseline_1d511c1\logits32k_tp1.f32
   ```

   For TP2, add `--tp 2` and use `logits32k_tp2.f32`.
   - Bit-exact default paths must give KL 0, top-1 8/8, and the same `fnv1a` as the baseline:
     - TP1 `9a31f65a7d5fc758` and TP2 `2760ffadd5f1598b` at `--segment 32768`;
     - 128k: TP1 `0440906463aaf556` and TP2 `24b47eb0c54ad6a2` at `--segment 16384`.
   - Anything not bit-exact goes behind an opt-in env var, with its KL reported.
   - This random-id gate is hypersensitive. A 1.2e-4 relative perturbation already gives KL about 1e-2, and TP1
     against TP2 is 1.2e-2. Making a non-exact path the default needs a real-text KL check: see task P1.
3. **Shared code.** `src/model/linear.*` and `third_party/libr4d/*` serve every model. Gate qwen4moe-only
   behaviour behind its own scope, as `ScopedW4a16WideRows` is gated, so other models launch exactly as before.
   Build all targets (`cmake --build build/win-hip`) before merging.
4. **Timing hygiene.**
   - Run each config at least twice and report both.
   - Device 0 is shared with the desktop: video playback in a browser uses its video engine.
   - The 128k TP1 run has an unexplained intermittent stall to about 42 s; see P2. A single slow run is not a
     regression.
5. **PowerShell gotchas.**
   - Variable names are case-insensitive: `$T`/`$t` and `$R`/`$r` collide. This silently broke a whole bench batch.
   - `Set-Location` does not change the process working directory that `cmd /c` inherits.
   - Use absolute paths and distinct variable names.
6. **Git.** Commit on a branch, keep `R4DX_*` A/B switches for every new path, and do not push without asking the
   user.

## 3. Tools and switches

### Tools

- `tests/model/qwen4moe/tool_q4moe_prefill_bench`: segmented prefill TTFT, decode tok/s, logits hash, greedy tokens.
  Flags:
  - `--tp`, `--tokens`, `--segment`, `--decode`, `--warmup-tokens`
  - `--json`, `--dump-logits`, `--compare-logits`
  - `--tokens-json`, `--repeat`, `--idle-before`
  - `--tp-ar-nb-large`, `--tp-submit-layers`, `--tp-max-inflight`
- `tool_ngram_read_bench`: the sidecar reader alone, no GPU.
- `tool_q4moe_gemm_sweep`: w4a16 tile sweep.
- `test_gpu_hc_prefill --bench`: per-kernel HC timing.
- Unit tests: `test_gpu_hc_prefill`, `test_gpu_w4a16_wide`, `test_gpu_qsa_wmma`.
- n-gram tests: `test_ngram_reader` and `test_ngram_ids`. Set `R4DX_NGRAM_SIDECAR` to the sidecar path; the
  fixtures are in `E:\models\r4dx\q4moe-fixtures`.

### Profilers

- `R4DX_Q4_PREFILL_PROFILE=1`: per-phase GPU ms per stage, printed on Reset or exit. `=2` syncs at every mark,
  which gives exact attribution but a slower run.
- `R4DX_Q4_PROFILE=1`: mean decode-step timings, including per-stage stream time.

### Prefill switches (defaults in brackets)

- `R4DX_Q4_PREFILL_CHUNK` [1024]: chunk rows. 4096 is allowed but slower.
- `R4DX_Q4_PREFILL_PIPELINE` [1]: TP1 two-stage overlap.
- `R4DX_Q4_PREFILL_RAMP` [off]: smaller first and last chunks.
- `R4DX_Q4_QSA_WMMA` [0]: WMMA attention, not bit-exact.
- Legacy A/B switches: `R4DX_Q4_HC_LEGACY` [0] and `R4DX_Q4_GDN_LEGACY` [0]. `R4DX_Q4_GDN_LEGACY` also turns
  off the wide w4a16 launches for QSA and the MoE.
- `R4DX_Q4_MOE_CAT` [0]: concatenated router/shared GEMM. Not bit-exact; gains 0.7%.
- `R4DX_Q4_PREFILL_HOST_MOE` [0].

### n-gram switches

- `R4DX_Q4_NGRAM_QD` [256] and `R4DX_Q4_NGRAM_THREADS` [4].
- `R4DX_Q4_NGRAM_PREFETCH` [1].
- `R4DX_Q4_NGRAM_SHARE` [1]: TP2 ranks share one reader.
- `R4DX_Q4_NGRAM_CACHE_MB` [0]: host-RAM row cache.

### Results

Everything is under `E:\models\r4dx\q4moe\bench\`:
- `baseline_1d511c1\`: the reference. Never overwrite it.
- `final_c1df223\`: current numbers.
- `hc*\`, `gdn*\`, `qsa*\` and `sys*\`: per-track results.

## 4. Next work, in order

### D. Decode, the main open track

**D0. Profile one decode step before changing anything.**
- With `R4DX_Q4_PROFILE=1`, compare wall time per step against the per-stage GPU stream time.
- Separate three things:
  - kernel time;
  - launch gaps (stream time minus kernel time; use the HIP/rocprof trace, or hipEvents around each layer);
  - all-reduce waits (TP2: 2 per layer x 40 layers; the isolated small all-reduce is about 12 us, so 80 of
    them is about 1 ms per step, about 13% of a 7.5 ms step).
- Also profile one MTP verify round (k=2), because verify rows take a different path.
- Write the breakdown down before choosing D1-D4.

**D1. Graph capture.** `CaptureDecodeGraph` exists in `qwen4moe_stage.cpp`.
- Find out which paths actually replay a graph: TP1, TP2, MTP verify.
- Under TP2 the all-reduce or the submit bounder probably prevents capture. If so, capture the per-rank segments
  between all-reduces, or make the all-reduce graph-capturable, as the inkling2 / Ornith TP work did; see
  `docs/inkling2-speed-plan.md` and the q35moe TP notes.
- Goal: close the launch gaps.

**D2. Decode all-reduce.**
- One row of bf16 per all-reduce is latency bound.
- Options:
  - fuse the two per-layer all-reduces where the math allows;
  - a lower-latency one-row path (peer-mapped writes, fewer handshakes);
  - overlap the all-reduce with the next independent kernel.
- Must stay bit-exact. The fp8 all-reduce failed the gate at prefill.

**D3. Kernel fusion in the decode layer.** Fuse norms, HC elementwise work, and the MoE combine into
neighbouring kernels. Read the D0 numbers first.

**D4. Adaptive MTP draft length.**
- `--mtp 2` wins on technical text and `--mtp 1` on prose; see the table in section 1.
- Pick k per request from the running acceptance rate. For example, drop to k=1 below about 45% acceptance and
  raise to 2-3 above about 60%.
- Lossless by construction. Measure on both prompt types and at temp 0, 0.7 and 1.0.

**D5. TP1 decode with MTP.** Untuned: sweep `--mtp 1..4` on TP1 (cap 15) so users who pick TP1 for its prefill
know the best k.

### P. Prefill, remaining

**P1. Real-text KL check for `R4DX_Q4_QSA_WMMA`.** The user deferred this; ask before doing it.
- The WMMA attention kernel differs from the scalar one by about 1e-4 relative: p is split hi/lo, fp32 softmax.
- It gives -1 to -2 s at 128k.
- Build a gate on real text, e.g. `tools/reference/kl_corpus/tokens_q35moe_long.json`, tiled, through
  `--tokens-json`, plus `--dump-logits` from the scalar path.
- If KL on real text sits at the bf16 noise floor, make WMMA the default.

**P2. Intermittent 128k TP1 stall.**
- About 1 in 3 non-profiled 128k TP1 runs take about 42 s instead of 18 s. It was seen twice in a row on the
  second run of a pair.
- It did not reproduce with `R4DX_Q4_PREFILL_PROFILE=1`.
- Suspects:
  - the stage-1 worker thread (`std::async` in `PrefillPipelined`) vs the n-gram completion threads;
  - pinned-memory or handoff contention;
  - device-0 display or video-engine activity;
  - Windows power or clock states.
- Log per-segment times (the bench table does) and per-chunk stage wall times, without the full profiler, to
  find which chunk stalls.

**P3. QSA attention.** It is still about 26% of the stage at 128k, even with WMMA. Ideas:
- two waves per (query, kv head);
- better KV locality for the selected blocks;
- fusing the combine.

**P4. HC up+mix epilogue.**
- About 4 of its 7.3 ms per 32k rows is epilogue math: 4 sigmoids, 3 bf16 roundings, and the norm recompute.
- A bit-exact sigmoid lookup over bf16 inputs is untried.
- Also untried: fusing the stats pass into the previous inject.

**P5. w4a16 prefill GEMM.**
- Projections run at about 100-110 TF/s; f16 peak is about 207.
- A new LDS-tiled kernel must keep the same K-group and split-K sum order to stay bit-exact.

**P6. QSA scoring and select.** Scoring is L2/key-traffic bound; try 16 rows x 2 keys. Select is barrier-latency
bound.

### H. Housekeeping

- Rewrite `docs/qwen4moe.md`: it is stale and still describes Flash-Next.
- `main` is 33 commits ahead of `origin/main` and not pushed. Ask the user before pushing.
- A real-prompt prefill benchmark would make the TTFT numbers more representative than random ids.
