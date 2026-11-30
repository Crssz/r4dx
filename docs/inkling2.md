# Inkling-2-Mini on r4dx

`thinkingmachines/Inkling-2-Mini` and its abliterated variant `OpenUncensored/Inkling-2-Mini-Uncensored` (Apache-2.0;
same architecture, tensors and config) run as the `inkling2_loop` arch: a looped 128-expert MoE with 24 stored layers,
layers 6-17 run three times per token (48 layer visits), no RoPE (K/V short convolutions plus a learned relative bias),
per-token attention sinks, block attention residuals and cross-pass message gates. Design, semantics and every decision:
[inkling2-plan.md](inkling2-plan.md). Current support includes native NVFP4 expert storage (`16.6 GiB` all-in-one `.r4dx`
container), the 23-layer Vision Tower (TP=1/TP=2 + server), bundled DSpark speculative decoding (`--dflash auto` or
`mtp.safetensors`), optional FP8 full-attention KV cache (`R4DX_INK_KV_FP8=1`), opt-in decode FP32 TP all-reduce
(`R4DX_INK_TP_FP32_AR=1`), and opt-in FP8 WMMA prefill (`R4DX_INK_FP8_PREFILL=1`, chunks up to `4096`).

## Convert

The checkpoint stores the routed experts pre-quantized (NVFP4 in layers 0-19, MXFP8 in layers 20-23; everything else
bf16). `--layout` is auto-detected from the container header (so it can be omitted, or passed explicitly as
`--layout auto`, `--layout mxfp8`, or `--layout nvfp4` for native NVFP4 expert containers):
- **Native NVFP4 expert container (`16.6 GiB` all-in-one `.r4dx`)**: layers 0-19 are stored directly as native NVFP4
  experts (`27.4 GB -> 16.6 GiB`), layers 20-23 as MXFP8, and the container can optionally bundle the vision tower and
  DSpark drafter (`--dflash auto`).
- **Full-MXFP8 container (`27.4 GB`)**: OCP e4m3fn codes + one E8M0 scale per 32 along K, run as W8A16; MXFP8 experts
  are copied bit-exact, NVFP4 experts are dequantized in f32 and re-encoded (relative error at most 2^-4 per weight),
  and bf16 linears and `lm_head` are encoded the same way. The embedding stays bf16.

```powershell
build\win-hip\src\convert\r4dx-convert.exe --input E:\models\OpenUncensored\Inkling-2-Mini-Uncensored --output E:\models\r4dx\inkling2\inkling2-mini-uncensored-mxfp8.r4dx --layouts mxfp8 --no-bf16
```

78 s, 27,371,116,202 bytes (13078 tensors; 822 checkpoint tensors consumed, the 422 `model.visual.*` tensors skipped and
logged). `--keep-bf16 <regex>` keeps chosen linears bf16; `--layouts bf16` writes an all-bf16 container (52 GB, TP=2 only).
`--plan-only` audits the name mapping without reading tensor data.

## Run

```powershell
$env:HIP_VISIBLE_DEVICES='1'; build\win-hip\src\cli\r4dx-cli.exe --model E:\models\r4dx\inkling2\inkling2-mini-uncensored-mxfp8.r4dx --layout mxfp8 --tokenizer-dir E:\models\OpenUncensored\Inkling-2-Mini-Uncensored --dialect inkling2 --max-ctx 8192 --prompt "Explain why the sky is blue in two sentences."
```

```powershell
build\win-hip\src\server\r4dx-server.exe --model E:\models\r4dx\inkling2\inkling2-mini-uncensored-mxfp8.r4dx --layout mxfp8 --tp 2 --tokenizer-dir E:\models\OpenUncensored\Inkling-2-Mini-Uncensored --dialect inkling2 --port 8091
```

```powershell
# NVFP4 + FP8 prefill + DSpark on dual R9700 (--layout auto-detected, or pass --layout nvfp4 / mxfp8)
$env:R4DX_INK_PREFILL_CHUNK='4096'; $env:R4DX_INK_FP8_PREFILL='1'
build\win-hip\src\cli\r4dx-cli.exe --model E:\models\r4dx\inkling2\inkling2-mini-nvfp4.r4dx --tokenizer-dir E:\models\thinkingmachines\Inkling-2-Mini --dialect inkling2 --tp 2 --tp-devices 1,0 --dflash auto --max-ctx 131072 --prompt "Explain why the sky is blue in two sentences."
```

- **Memory.**
  - Full-MXFP8 container (27.4 GB): TP=1 measured **31.45 GiB at `--max-ctx 8192`**; `--tp 2` uses 15.66 GiB of buffers per
    card at 131072 (22.9 GiB used per card including the runtime).
  - Native NVFP4 container (16.6 GiB): TP=1 fits `--max-ctx 36864` (32K prompt) in **21.20 GiB** VRAM; `--tp 2` uses
    **12.00–14.00 GiB** VRAM per card across 4K–128K context (`10.82–12.62 GiB` process buffers). With `R4DX_INK_KV_FP8=1`,
    1M context + DSpark fits in **21.1 GiB**/card.
- **Key env flags.** `R4DX_INK_FP8_PREFILL=1` (master switch enabling `R4DX_INK_ATTN_FP8_WMMA`, `R4DX_INK_GEMM_FP8`, and
  `R4DX_INK_TP_FP8_AR`), `R4DX_INK_PREFILL_CHUNK=4096` (up to `4096`-row prefill chunks), `R4DX_INK_KV_FP8=1` (FP8 full-attention
  KV cache), `R4DX_INK_TP_FP32_AR=1` (opt-in decode FP32 TP all-reduce), `R4DX_INK_TP_AR_NB_LARGE` (default `32` blocks / 8 MiB
  in real `--tp 2`).
- **Context.** Default `--max-ctx` 131072, explicit values up to 1048576 (bf16 KV is 32 KiB/token: 8 full-attention
  visits; the 40 sliding visits keep 1536-position rings).
- **Dialect `inkling2`** (auto-detected): the model answers in typed parts after its own `<|message_model|>` header (the
  template has no generation prompt): `<|content_thinking|>` -> `reasoning_content`, `<|content_text|>` -> `content`,
  `<|content_invoke_tool_json|>{"name":..,"args":{..}}` -> `tool_calls`; stop on `<|content_model_end_sampling|>`.
  `reasoning_effort` accepts the template's names (none/minimal/low/medium/high/xhigh/max) or a number in [0, 0.99]
  (default 0.9); `enable_thinking: false` means effort 0. The server's `--think` flag is ignored for this dialect (thinking
  is on unless a request turns it off). Sampling default temperature 1.0 (generation_config).
- **Prefix cache.** The prompt checkpoint holds back the final `<|end_message|>` (one token), so both a following turn and
  an identical repeated prompt reuse the cache.
- **Do not overlap a model load with another bulk disk job** (for example the HF reference reading the checkpoint): a
  DirectStorage load under that load hard-crashed the machine on 2026-11-22; use `R4DX_DIRECT_STORAGE=0` if they must overlap.

## Validation (2026-11-22)

Teacher-forced KL against an **fp32 CPU truth** (lane D's layer-streamed walker over the HF `Inkling2Loop*` modules,
bit-equal to HF on a tiny checkpoint), with stock HF bf16 as the noise term; corpus `tools/reference/kl_corpus/chat_inkling2.json`
(12 conversations, 4756 scored assistant tokens). Rule (`kl_report.py --gate inkling2-fp32`, epsilon 0.005): per group
`KL <= 1.5 x KL(truth||HF-bf16) + 0.005` and `top-1 >= HF-bf16 top-1 - 1 pt`.

| group | HF-bf16 noise KL / top-1 | limit KL / top-1 | **r4dx TP=1** KL / top-1 | r4dx TP=2 KL / top-1 |
|---|---|---|---|---|
| code | 0.00205 / 99.02 % | 0.00807 / 98.02 % | 0.00392 / 98.10 % PASS | 0.00412 / 98.24 % PASS |
| english | 0.00291 / 97.35 % | 0.00937 / 96.35 % | 0.00633 / 97.07 % PASS | 0.00720 / 96.93 % PASS |
| thai | 0.00283 / 98.35 % | 0.00924 / 97.35 % | 0.00634 / 97.42 % PASS | 0.00621 / **96.77 % FAIL** |
| tool | 0.00213 / 99.21 % | 0.00820 / 98.21 % | 0.00740 / 98.22 % PASS | **0.00834 FAIL** / 98.22 % |
| **chat-ALL** | 0.00255 / 98.34 % | 0.00882 / 97.34 % | **0.00573 / 97.60 % PASS** | 0.00611 / 97.41 % PASS |

**TP=1 passes every group; TP=2 misses thai top-1 by 0.58 pt and tool KL by 0.00014.** The likely cause is the TP
all-reduce, which exists only in bf16 (`AllReduceSumBf16Rows`): each rank's partial sum is rounded to bf16 before the sum,
an extra rounding TP=1 does not have, and this model's routing is fragile late in the loop (even HF bf16 keeps the same
8 experts as the truth for only about 60 % of tokens at visits 30-39). An fp32 all-reduce is the follow-up.

Reported, not gated (raw text, TP=1): cpp 0.01056, english 0.00800, python 0.00580, thai 0.01035 (raw-ALL 0.00868 vs a
1.5 x noise + eps line of 0.01136); the 6144-token long segment 0.00972 (line 0.01313).

Other checks: GPU unit tests (`ctest -L inkling2_gpu`: mxfp8 GEMM bit-exactness incl. every e4m3 code and the TP shapes,
every Inkling kernel vs the CPU spec, attention with bias + sink + sliding ring), the tiny end-to-end test against HF at TP=1
and TP=2 (both GPUs, no TDR), CLI greedy at TP=1 and TP=2, and `tools\server\smoke.ps1 -Dialect inkling2 -Tp 2`: **65 PASS,
0 FAIL**. CPU tests: converter (mxfp8 format, expert codec vs HF dequant, layout + audit), tokenizer (301 encode goldens,
320k fuzz cases 0 mismatches), chat template (60 render + 15 raise cases byte-identical to HF), dialect/parser/engine,
config/visit table, and a CPU copy of the model graph equal to HF fp32 on the tiny checkpoint (mean KL 6.4e-12).

Artifacts: `E:\models\r4dx\inkling2\kl\{fp32\truth, fp32\bf16, r4dx-mxfp8, r4dx-mxfp8-tp2}` (gate.json in each test dir).

## Speed

Optimization stages and full baseline history are tracked in [inkling2-speed-plan.md](inkling2-speed-plan.md).

- **Milestone 1 baseline (unoptimized MXFP8, 2026-11-22):** TP=1 decode `23.6 tok/s`, TP=2 decode `20.0 tok/s`, 25-token prefill `218 / 264 tok/s`.
- **Current NVFP4 + FP8 prefill (dual R9700, `R4DX_INK_FP8_PREFILL=1`, `R4DX_INK_PREFILL_CHUNK=4096`):**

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

## Not done

- HF-vs-r4dx `greedy_smoke.py --compare`: the HF reference is recorded (`E:\models\r4dx\inkling2\greedy\hf_greedy.json`, 4
  prompts x 64 tokens); `greedy_smoke.py --compare` has not been run yet.
- **Teacher-forced KL re-gate on NVFP4 / FP8 prefill / `>8192` positions.** 16K–128K TP=2 prefill runs and 32K greedy
  continuation are verified end-to-end, while the full teacher-forced KL sweep (covering `log_scaling_n_floor` 8192 on
  full-attention layers) has not been re-run on the NVFP4 + FP8 prefill path beyond 6144 tokens.
- Multi-request `--batch` decode (unsupported for `inkling2_loop`).
- Variable loop passes (`is_varloop`, the TML-d24-varloop-research checkpoint): skipped by decision; r4dx refuses such a
  config.
