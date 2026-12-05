# qwen4_moe + DFlash2 (Qwen4-35B-A3B-Dflash2)

Status: implemented and validated on GPU (2026-12-05): lossless vs plain greedy on TP1 and TP2; results below.

## Drafter

`E:\models\RadixArk\Qwen4-35B-A3B-Dflash2` (HF native, `DFlash2DraftModel`, `is_causal=true`): hidden 2048, 5 layers,
16 q / 2 kv heads, head_dim 128, ffn 6144, block 8, mask token 248077, sliding window 2048, vocab 248320,
`target_layer_ids [19,23,27,31,35]`.

Convert (CPU only):

    r4dx-convert --dflash-hf E:\models\RadixArk\Qwen4-35B-A3B-Dflash2 --out E:\models\r4dx\qwen4-35b-a3b-dflash2-w4a16.r4dx --layout w4a16 --threads 8
    r4dx-convert --dflash-hf E:\models\RadixArk\Qwen4-35B-A3B-Dflash2 --out E:\models\r4dx\qwen4-35b-a3b-dflash2-bf16.r4dx --layout bf16 --threads 8

`target_layers` in the container are layer INPUT indices (HF ids + 1): `[20,24,28,32,36]`.

`is_causal=true` means causal attention inside the 8-row draft block. The container records it as
`__metadata__.dflash2.attention.block_causal = true` (written only when true, so existing containers are byte-identical);
the runtime reads only `block_causal`, never `causal` (the GGUF path defaults `causal` to true when absent).

## Target side

* The residual stream is 4 hyper-connection streams x 2048. The drafter's fc wants ONE 2048 vector per tap, and the
  reduction used in training is not public. `R4DX_Q4_DFLASH_TAP` selects it (logged once at load):
  * `mix`: the final hyper-connection mixer (`text.hc_final`) applied to the 4 streams entering the tapped layer.
  * `mean`: elementwise mean of the streams. `sum`: elementwise sum. `s0`: stream 0 only.
  * `attn` (default, best measured): the tapped layer's own `hc_attn` Prep output.
  Choose the mode empirically by acceptance rate (`tool_q4moe_dflash`, sweep below).
* Rows are reduced on the stage that owns the tapped layer, copied D2H into a pinned ring (sliding_window rows), gathered into
  `[rows, 5*2048]` and injected into the drafter (`DflashDraft::InjectFeatures`). Prefill taps only the last 2048 positions.
* The GDN-run super-graph breaks at tapped layers (independent of whether capture is on, so cached graphs stay valid).
* A round = DraftRound, verify through the MTP verify machinery (`RunChunk(verify=true)`, `CommitVerified`), greedy accept,
  inject the committed rows. DFlash and `--mtp` are exclusive.
* TP2: every rank runs the drafter redundantly; the lm_head top-16 is merged across ranks inside DraftRound. Host codebooks are
  shared. TP1: the model's two-stage pipeline, device order as for plain decode.

## Validation (2026-12-05, target qwen4-35b-a3b-abliterated-w4a16, drafter w4a16)

Every run below: output identical to plain greedy decode (`tool_q4moe_dflash`, 0 divergences).

Tap sweep, TP2, raw-text prompts, k=7, tokens/round on two prompts: attn 2.51/2.89, mix 2.30/2.62, mean = sum 1.97/2.48
(the encoder's RMS norm makes them scale-equivalent), s0 1.80/1.99. `attn` is the default.

Chat template + thinking on (prompts from `r4dx-cli --think on --dump-token-ids`), 512 generated tokens, TP2, plain ~145 tok/s:

| prompt | k=4 p_min=0.3 | k=5 p_min=0.3 | k=7 p_min=0.3 |
|---|---|---|---|
| code (Python + pytest) | 248 tok/s, 1.71x, 3.12 tok/round | 254, 1.74x, 3.32 | 253, 1.74x, 3.55 |
| C++ hash map | 224, 1.54x, 2.81 | 227, 1.56x, 2.95 | 227, 1.56x, 3.12 |
| math word problem | 323, 2.22x, 4.12 | 346, 2.38x, 4.65 | 380, 2.62x, 5.49 |
| chat (productivity) | 193, 1.32x, 2.35 | 194, 1.34x, 2.48 | 188, 1.30x, 2.50 |
| story | 170, 1.17x, 2.05 | 165, 1.14x, 2.09 | 160, 1.10x, 2.10 |

p_min 0.3 is never worse than 0 at k >= 4. TP1 (device-1 pinned, plain ~120 tok/s), k=4 p_min=0.3, 256 tokens: 1.33x-2.25x,
all identical. Compare MTP on TP2 (server, temp 0): `--mtp 2` ~206 tok/s, adaptive 163-214. DFlash k=5 p_min=0.3 is ahead on
code/math and level on prose. Raw files: `E:\models\r4dx\q4moe\dflash\`.
## Sampled decode (temperature > 0)

`DecodeStepDflashSampled` is sample-and-match, the same as `DecodeStepMtpSampled`. Each verify row is sampled with one uniform draw, and the
round continues while the sample equals the draft. That is one draw per emitted token, so a fixed seed emits the plain sampled sequence.
Verified with r4dx-cli `--tp 2 --temperature 0.7 --top-p 0.95 --top-k 20 --seed 1234` (300 tokens): the text is identical with and without
`--dflash`, and decode is 294 vs 133 tok/s. TP2 checks the rng state on both ranks after every round.

Server smoke (TP2, `--dflash-k 5 --dflash-p-min 0.3`, 600-token answers):
- chat: 215 tok/s at temp 0, 220 at 0.7, 218 at 1.0;
- greedy repeat byte-identical;
- SSE stream with [DONE];
- tool call and tool round trip;
- multi-turn prefix reuse.

Compared with `--mtp 2`: 206 tok/s at temp 0, 184 at 0.7.
