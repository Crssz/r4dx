# r4dx

A from-scratch C++/HIP inference engine for **Qwen3.8-27B** on AMD RDNA4 (Radeon AI PRO R9700,
gfx1201) under Windows. It has its own weight container, model graph, tokenizer, CLI and an
OpenAI-compatible server. No PyTorch, vLLM or ggml at runtime.

> **Experimental.** This is a personal research project, developed and tested on one machine
> (Windows 11, two R9700 cards, ROCm SDK at `C:\opt\rocm`). Expect hard-coded paths, formats and
> flags that change without notice, and no support or stability guarantees. Quantized containers are
> tied to the binary that reads them. Sustained load on both GPUs has caused Windows display resets
> and, once, a suspected power-supply shutdown on this machine, so watch your PSU headroom.

## Features

- **Hybrid model support:** 64 layers = 48 Gated DeltaNet + 16 full-attention layers, MTP head and
  vision tower.
- **Trellis quantization (QTIP/EXL3-style):** about 4.5 bits per weight (mixed 4/5-bit), rounded with
  LDLQ against per-layer Hessians and a random Hadamard rotation, decoded inside a native RDNA4
  WMMA GEMM. The 4-bit group layout w4a16 (group 32 or 64) serves the LM head, the MTP head and the
  DFlash2 drafter.
- **KV cache:** fp8 e4m3, paged in 16-token blocks, up to the model's native 262144-token context.
- **Speculative decoding:** MTP and DFlash2 (block-diffusion drafter), lossless in distribution.
- **Prefill:** 256-row chunks (the M = 256 trellis GEMM; kill switch `R4DX_PREFILL_CHUNK=0`) with two
  lossy-but-validated speedups ON BY DEFAULT: an int8 x int8 GEMM for the full 256-row chunks, at TP = 1 and TP = 2, with
  one scale per activation row and per weight column (greedy text unchanged on the canon prompts and at 8k, 32k, 64k,
  KL(f16 || int8) 0.0013 on the canon corpus; kill switches `R4DX_PREFILL_INT8=0`, `R4DX_PREFILL_INT8_SCALES=blk128`
  (finer per-128 scales), `R4DX_PREFILL_INT8_TP2=0` (f16 at TP = 2) and `R4DX_PREFILL_INT8_FUSEDQ=0` (separate
  quantizer launch); docs/int8-prefill.md) and split-KV attention from 2048 tokens of
  context, exact-wide below (kill switch `R4DX_PREFILL_SPLITKV=exact`, which is the lossless exact-wide
  launch; `=0` the plain dense launch; `R4DX_PREFILL_SPLITKV_MIN` moves the depth; docs/prefill.md). Prefill is
  no longer bit-identical to the 64-row f16 path: set `R4DX_PREFILL_INT8=0 R4DX_PREFILL_SPLITKV=exact` to get
  the old bytes back. A 64-row Model, tails shorter than 256 rows, images and quant2 containers keep the f16 GEMM.
- **Tensor parallel across two GPUs (`--tp 2`):** all-reduce through pinned host memory, since the
  cards have no peer-to-peer path.
- **Pipeline-parallel prefill (`--pp 2`, off by default):** layers split across the two cards for long
  prompts, about 1.7-1.8x faster cold prefill and byte-identical to the single-card prefill; decode stays
  on the headless card (docs/pp-prefill.md).
- **Hybrid two-GPU mode (`--tp 2 --pp 2`, off by default):** the prompt goes through the `--pp 2` pipeline,
  its state is resharded once into the TP layout, and decode runs as `--tp 2`: `--pp 2`'s prefill speed with
  `--tp 2`'s decode speed (docs/pp-tp2-hybrid.md).
- **Qwen3.8-Flash-Next (`qwen4_moe`, experimental, text only):** a third architecture (GDN + sparse attention,
  512-expert MoE, hyper-connections, per-layer n-gram embeddings) served on two cards by splitting the layers.
  Quantized to ~3.3 bits/weight (mixed KB 3 and 4 trellis). Decode with the on-GPU grouped MoE kernel measured
  **50.3 tok/s at a 243-token prompt and 57.5 tok/s at a 2k-token prompt**; a re-run on 2026-10-11 gave 44.1 tok/s at
  243 tokens and 48.8 tok/s at 8210 tokens (the old 8k/32k rows of 16.9 and 17.9 tok/s predate that kernel; 32k is
  not re-measured, and run-to-run spread is about 10%). Prefill
  is 231 tok/s at 243 tokens, 370 at 2k and about 440-450 at 8k-32k (docs/qwen4moe.md; speeds are recorded, not
  gated). Needs a 95.4 GiB n-gram sidecar on NVMe; no `--tp`, `--pp`, MTP, DFlash or images. The KL gate
  (mean KL 0.0578, top-1 89.4% on the canon corpus) is not met and awaits a decision (docs/qwen4moe-plan.md).
- **Server:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming, tools,
  images) and `POST /v1/completions`. One request at a time, with prefix reuse across turns.
- **Batched decode (`--batch N`, off by default, unvalidated on a GPU):** up to N requests decoded in one forward
  pass per token, with `--tp 2` and the hybrid mode; serialized prefill, no speculation. Written without a GPU:
  only its host-side parts have been run (docs/batch-decode.md).

## Performance

Huihui Qwen3.8-27B, trellis mix4.5m container (about 17 GiB), AMD Radeon AI PRO R9700, greedy decoding,
ROCm 10.1.0. Measured 2026-10-08 on an idle machine unless noted.

### Modes

Time to first token (TTFT) is a cold prefill of the whole prompt.

| Mode | Flags | TTFT 8k | TTFT 32k | TTFT 128k | Decode |
|---|---|---|---|---|---|
| One GPU | (default) | 3.15 s | 14.0 s | 80.6 s | 37.4 tok/s |
| Pipeline prefill | `--pp 2` | 1.77 s | 7.77 s | 44.2 s | 36.3 tok/s |
| Tensor parallel | `--tp 2` | 2.89 s | 12.1 s | – | 59.8 tok/s |
| **Hybrid** | `--tp 2 --pp 2` | **1.77 s** | **7.78 s** | **44.0 s** | **59.8 tok/s** |

### A typical request: 8k-token prompt, 512-token answer

| Mode | Plain | With DFlash2 (`--dflash`, k = 7) |
|---|---|---|
| `--pp 2` | 15.9 s | 9.2 s |
| `--tp 2` | 11.4 s | 7.9 s |
| **Hybrid** | **10.4 s** | **7.2 s** |

Which mode to use:
- **Hybrid** for long prompts with real answers (chat, coding agents, document Q&A).
- **`--pp 2`** when VRAM is tight or the desktop card should stay free while it generates.
- **`--tp 2`** when prompts are short (under about 1024 tokens).

### One GPU in detail

| | |
|---|---|
| Accuracy vs bf16 (teacher-forced) | mean KL 0.00788, top-1 agreement 95.70 % |
| Decode, plain | 37.4 tok/s |
| Decode, DFlash2 `k=7` | 123 tok/s |
| Prefill, short prompts | about 1130 tok/s |
| TTFT 8k / 32k / 64k | 3.15 s / 14.0 s / 31.9 s |

### Prefill settings (one GPU, TTFT)

| Setting | 8k | 32k | 64k |
|---|---|---|---|
| Default: int8 GEMM, coarse scales, split-KV attention | 3.15 s | 14.0 s | 31.9 s |
| Per-128 int8 scales (`R4DX_PREFILL_INT8_SCALES=blk128`) | 3.63 s | 16.0 s | 36.0 s |
| Kill switches: f16 GEMM, exact attention (`R4DX_PREFILL_INT8=0 R4DX_PREFILL_SPLITKV=exact`) | 4.66 s | 22.7 s | 56.5 s |

### Notes

- **Exactness.**
  - `--pp 2` gives byte-identical output to one GPU.
  - `--tp 2` and the hybrid decode across both cards, so they are not bit-identical to one GPU.
  - KL against one GPU is 0.0014–0.0023 for `--tp 2` and 0.0005–0.0006 for the hybrid.
  - The int8 prefill is not bit-identical to the f16 path: mean KL 0.0013 on the canon corpus. Greedy text at 8k, 32k and 64k is unchanged ([docs/int8-prefill.md](docs/int8-prefill.md)).
- **DFlash2 speed.** The speedup depends on the prompt, from about 3 to 6 accepted tokens per round. `--tp 2` reached 162 tok/s on the four standard prompts (2026-09-30), and `--mtp 3` 116 tok/s. Over six mixed prompts the hybrid averaged 3.10 tokens per round against 3.25 for `--tp 2`, because the two generate different text.
- **VRAM.** The hybrid keeps two copies of each card's share of the model. At a 128k context, 11.7 GiB stays free on the desktop card and 9.0 GiB on the decode card. `--pp 2` uses 12.6 GiB on the desktop card.
- **Hybrid thresholds.** Prompts under 1024 tokens, and calls past the stage-KV cap, use the `--tp 2` prefill.
- **Details and raw logs:**
  - [docs/pp-tp2-hybrid.md](docs/pp-tp2-hybrid.md) (hybrid)
  - [docs/pp-prefill.md](docs/pp-prefill.md) (`--pp 2`)
  - [docs/tp.md](docs/tp.md) (`--tp 2`)
  - [docs/perf.md](docs/perf.md) and [docs/prefill.md](docs/prefill.md) (methodology)
  - [docs/huihui.md](docs/huihui.md) (accuracy)

### Other models

| Model | Container | Modes | State |
|---|---|---|---|
| Qwen3.8-27B (Huihui) | trellis mix4.5m, about 17 GiB | one GPU, `--pp 2`, `--tp 2`, hybrid, MTP / DFlash2 | default, tables above |
| LFM2.5-24B-A2B (`lfm2_moe`, 2.45 B active) | bf16, 48.5 GB | `--tp 2` only (about 25.8 GiB per card), about 60 tok/s decode; KL gate PASS vs HF-bf16 (ALL 0.00993 vs 0.01248, top-1 96.83 %) | bf16 works; **trellis hybrid on one card** (`--layout trellis`, 18.89 GB: K5 experts, bf16 non-expert and layers 2-5 experts; KL gate PASS, ALL +.0055 over bf16, **72.7 tok/s** decode); **w8a16 on one card or two** (`--layout w8a16`, 24.9 GB; KL gate PASS, ALL +.0033 over bf16, **171.2 tok/s** decode at TP=1; `--tp 2` about 12.2 GiB buffers per card, gate PASS ALL +.0025, **208.9 tok/s** decode, prefill 2x; [docs/w8a16.md](docs/w8a16.md)); device-indexed grouped MoE decode (L4-2) on bf16 and w8a16; always thinks, Pythonic tool calls ([docs/lfm2.md](docs/lfm2.md)) |
| Nanbeige4.3-33B (`llama`, dense, 33.1 B) | w8a16 g128, 34.8 GB | `--tp 2` only (about 17.3 GiB weights per card), about 30 tok/s decode; DFlash2 drafter 1.05-2x ([docs/nanbeige-dflash.md](docs/nanbeige-dflash.md)) | works end to end (CLI, server, thinking, Chinese, XML tool calls); KL gate vs an fp32 CPU truth in [docs/nanbeige.md](docs/nanbeige.md) |
| Inkling-2-Mini(-Uncensored) (`inkling2_loop`, looped MoE, 26 B / about 3.4 B active) | mxfp8 + native NVFP4 experts (`--layout` auto-detected, or `--layout nvfp4` / `mxfp8`), 16.6 GiB (or full mxfp8, 27.4 GB) | one GPU (32K prefill **5,044 tok/s**, 21.20 GiB VRAM) or `--tp 2` (12.0–14.0 GiB VRAM per card at 4K–128K; up to **6,978 tok/s** prefill, **102.7 / 105.1 tok/s** plain decode, **106.4** sampled / **166.2–178.0 tok/s** greedy with DSpark) | CLI + server (thinking parts, JSON tool calls, `reasoning_effort`), 23-layer Vision Tower (TP=1/TP=2 + server), bundled DSpark drafter (`--dflash auto`), HIP decode & draft graphs, optional FP8 full-attention KV cache, and opt-in FP8 WMMA prefill (`R4DX_INK_FP8_PREFILL=1`, up to 4096-row chunks, pipelined `SK=1` NVFP4 MoE, parallel `moe.sort`, 8 MiB / 32-block FP8 TP=2 all-reduce); KL gate PASS at TP=1 ([docs/inkling2.md](docs/inkling2.md), [docs/inkling2-speed-plan.md](docs/inkling2-speed-plan.md)) |
| Hy-MT3-30B-A3B (`hy_v3`, MoE) | GGUF converter -> `.r4dx` | one GPU (131k ctx, **204.5 tok/s** decode, **4,047 tok/s** prefill on 1x R9700) | GGUF converter, custom tokenizer split, dialect, and optimized gfx1201 inference (CLI + server) |
| Muse Glimmer 1.5-30B (`muse_glimmer`, dense, 29.6 B text) | bf16 (~59 GB), w8a16 (~30 GB), w4a16 | one GPU (w8a16/w4a16) or `--tp 2` (bf16, ~30 GiB weights per card); reference attention, no MTP/DFlash | text only (vision deferred): CLI + server (recipient-channel thinking, ATEM tool calls, `reasoning_effort`), default `--max-ctx 32768` (up to 131072); tiny-e2e vs fp32 reference passes, KL gate vs HF pending ([docs/glimmer.md](docs/glimmer.md)) |
| NemoChonk-Nano-95B-A7B-Preview (`nemochonk`, MoE, 95.2 B / ~6.7 B active) | GGUF `IQ3_XXS` converter -> `.r4dx` (`w8a16` body + `w4a16` g64 experts, or `bf16`) | one GPU or 2-GPU layer-split (`--tp 2`, ~26.4 GiB/card); no MTP/DFlash | text only (no vision/MTP in GGUF): GDP + MQA/DSA + shortcut latent MoE + 3-stream HC, `tekken-num3` tokenizer extractor, `[THINK]`/`[TOOL_CALLS]` dialect; tiny-e2e passes on gfx1201 ([docs/nemochonk.md](docs/nemochonk.md)) |

#### Inkling-2-Mini prefill & decode (NVFP4, dual R9700)

Measured with `inkling2-mini-nvfp4.r4dx` (`--dialect inkling2 --tp 2 --tp-devices 1,0`; `--layout` is auto-detected, or pass `--layout nvfp4` / `mxfp8`), `R4DX_INK_FP8_PREFILL=1`, `R4DX_INK_PREFILL_CHUNK=4096` (enables FP8 WMMA attention/GEMM, fused norm/act FP8 quant, pipelined `SK=1` NVFP4 MoE, 64-CU `moe.sort`, and FP8 TP=2 all-reduce via `R4DX_INK_TP_FP8_AR`, defaulting to `R4DX_INK_FP8_PREFILL`):

| Prompt | Tokens | TP=2 Prefill | TTFT | VRAM / card |
|---|---|---|---|---|
| 4K | 4,038 | **6,912 tok/s** | 0.58 s | 12.00 GiB |
| 8K | 8,065 | **6,978 tok/s** | 1.16 s | 12.07 GiB |
| 16K | 16,376 | **6,173 tok/s** | 2.65 s | 12.20 GiB |
| 32K | 32,262 | **6,583 tok/s** | 4.90 s | 12.47 GiB |
| 64K | 64,509 | **6,155 tok/s** | 10.48 s | 13.00 GiB |
| 128K | 127,947 | **5,458 tok/s** | 23.44 s | 14.00 GiB |

- **TP=1 32K prefill:** `5,043.6 tok/s` (`6.40 s`, `21.20 GiB` VRAM).
- **TP=2 decode (1 request):** `102.7 tok/s` plain / `106.4 tok/s` with DSpark (`--temperature 0.7 --top-k 20 --think on`, `43–44 ms` TTFT); `105.1 tok/s` plain / `166.2–178.0 tok/s` with DSpark on greedy decode.

## Requirements

- Windows 11, the AMD HIP SDK (default location `C:\opt\rocm`) and an RDNA4 GPU (gfx1201). It is
  tested on 32 GB cards; the 27B container alone takes about 17 GiB, plus KV cache that scales with
  `--max-ctx`.
- CMake, Ninja and clang-cl. The exact toolchain, flags and known gotchas are in
  [docs/build-windows.md](docs/build-windows.md).
- A Qwen3.8-27B-family checkpoint. Weights are not distributed here. The default container was made from
  the community `Huihui-Qwen3.8-27B-abliterated` variant, which has its refusal behaviour removed; the
  engine itself works with any checkpoint of the same architecture.

## Build

```powershell
git clone <repo-url> r4dx
cd r4dx
.\build.ps1
```

This configures and builds the `win-hip` preset. Run the tests with `.\tests\run_tests.ps1`
(GPU tests use the device set in `HIP_VISIBLE_DEVICES`; several need converted containers and skip
without them).

## Usage

Convert a checkpoint into a container (trellis recipe, see [docs/quant2.md](docs/quant2.md) and
`tools/quant2/trellis_convert.ps1`), then run it:

```powershell
$env:HIP_VISIBLE_DEVICES = '1'

# one-shot generation
.\build\win-hip\src\cli\r4dx-cli.exe --model <container.r4dx> --layout trellis `
    --prompt "Write a haiku about GPUs." --max-tokens 128 --temperature 0 --stats

# OpenAI-compatible server with DFlash2 speculative decoding
.\build\win-hip\src\server\r4dx-server.exe --model <container.r4dx> --layout trellis `
    --dflash <drafter.r4dx> --dflash-k 7 --host 127.0.0.1 --port 8080
```

Useful flags: `--think on|off`, `--mtp K`, `--max-ctx N`, `--tokenizer-dir <dir>` (needs
`tokenizer.json`, `chat_template.jinja` and `generation_config.json`), `--image <path>` and
`--tp 2` or `--pp 2` (unset `HIP_VISIBLE_DEVICES` so both cards are visible; `--pp-devices B,A` picks
the decode and the prefill card by HIP ordinal, default decode on physical device 1) and, for the server only,
`--request-log <path>` (off by default: one JSON line of token counts and timings per request,
docs/server.md "Request log"; add `--request-log-tokens` to also record prompt and completion token ids
for offline speculation studies, `tools/ngram/README.md`). `--help` lists everything. The full
reference for the converter, CLI, server and tensor parallelism is in [docs/usage.md](docs/usage.md)
and [docs/server.md](docs/server.md).

## Repository layout

```
src/core/       device, stream, buffer and all-reduce plumbing
src/kernels/    r4dx-owned HIP kernels (norms, rope, sampling, tensor-parallel, ...)
src/model/      layer graph and forward pass
src/tokenizer/  tokenizer and chat template
src/convert/    checkpoint -> container converter
src/vision/     vision tower
src/server/     OpenAI-compatible server (r4dx-server)
src/cli/        command-line generator (r4dx-cli)
third_party/    libr4d GPU kernels and vendored header-only libraries
tests/          unit, integration and GPU tests
tools/          quantization, validation, benchmarking and reference scripts
docs/           design notes and measurements
```

## Documentation

| Topic | Page |
|---|---|
| Architecture and module map | [docs/architecture.md](docs/architecture.md) |
| Container format | [docs/container-format.md](docs/container-format.md) |
| Building on Windows | [docs/build-windows.md](docs/build-windows.md) |
| Weights SSD to VRAM (DirectStorage) | [docs/direct-storage.md](docs/direct-storage.md) |
| Trellis quantization and kernel | [docs/quant2.md](docs/quant2.md), [docs/trellis-kernel.md](docs/trellis-kernel.md) |
| Default model and baselines | [docs/huihui.md](docs/huihui.md) |
| LFM2.5-24B-A2B (MoE, bf16 TP=2, trellis hybrid and w8a16 one card) | [docs/lfm2.md](docs/lfm2.md), [docs/w8a16.md](docs/w8a16.md), [docs/lfm2-plan.md](docs/lfm2-plan.md), [docs/lfm2-semantics.md](docs/lfm2-semantics.md) |
| Speculative decoding | [docs/mtp.md](docs/mtp.md), [docs/dflash2.md](docs/dflash2.md), [docs/sampling.md](docs/sampling.md) |
| Server and vision | [docs/server.md](docs/server.md), [docs/vision.md](docs/vision.md) |
| Tensor parallelism | [docs/tp.md](docs/tp.md) |
| Qwen3.8-Flash-Next (`qwen4_moe`, experimental) | [docs/qwen4moe.md](docs/qwen4moe.md), [docs/qwen4moe-plan.md](docs/qwen4moe-plan.md) |
| Nanbeige4.3-33B (dense Llama, w8a16 TP=2) | [docs/nanbeige.md](docs/nanbeige.md), [docs/nanbeige-plan.md](docs/nanbeige-plan.md), [docs/nanbeige-dflash.md](docs/nanbeige-dflash.md) |
| Inkling-2-Mini (`inkling2_loop`, mxfp8/nvfp4, vision, DSpark, TP=1 / TP=2) | [docs/inkling2.md](docs/inkling2.md), [docs/inkling2-plan.md](docs/inkling2-plan.md), [docs/inkling2-speed-plan.md](docs/inkling2-speed-plan.md) |
| Muse Glimmer 1.5-30B (dense gated GQA, text only, TP=1 / TP=2) | [docs/glimmer.md](docs/glimmer.md), [docs/glimmer-plan.md](docs/glimmer-plan.md) |
| Performance and validation | [docs/perf.md](docs/perf.md), [docs/prefill.md](docs/prefill.md), [docs/validation.md](docs/validation.md) |
| Pipeline-parallel 2-GPU prefill (`--pp 2`, validated) | [docs/pp-prefill.md](docs/pp-prefill.md) |
| Hybrid 2-GPU mode (`--tp 2 --pp 2`: PP prefill + TP decode) | [docs/pp-tp2-hybrid.md](docs/pp-tp2-hybrid.md) |
| Batched decode (`--batch N`, with `--tp 2` and the hybrid mode; not yet run on a GPU) | [docs/batch-decode.md](docs/batch-decode.md) |
| Hardware notes | [docs/r9700.md](docs/r9700.md) |
| Detailed usage and history | [docs/usage.md](docs/usage.md), [docs/status.md](docs/status.md) |

## License and credits

r4dx is released under the [MIT License](LICENSE).

The GPU kernels in `third_party/libr4d` (vendored as plain sources) come from
[libr4d](https://codeberg.org/StillDeadcode/libr4d) by StillDeadcode and contributors. That project does
not state a licence, so its code is used here for experimentation, credited to its authors and removed
on request; see [NOTICE](NOTICE). The trellis GEMM and other additions built on top of it are part of r4dx.
Vendored header-only libraries (nlohmann/json, cpp-httplib, minja, stb_image) keep their own licences;
versions are listed in `third_party/VERSIONS.md`.
