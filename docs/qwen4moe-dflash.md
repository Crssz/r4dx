# qwen4_moe + DFlash2 (Qwen4-35B-A3B-Dflash2)

Status: implemented, NOT yet run on a GPU. Everything below the "Validation" heading is the plan for the first run.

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
  * `mix` (default): the final hyper-connection mixer (`text.hc_final`) applied to the 4 streams entering the tapped layer.
  * `mean`: elementwise mean of the streams. `sum`: elementwise sum. `s0`: stream 0 only.
  * `attn`: the tapped layer's own `hc_attn` Prep output.
  Choose the mode empirically by acceptance rate (`tool_q4moe_dflash`, sweep below).
* Rows are reduced on the stage that owns the tapped layer, copied D2H into a pinned ring (sliding_window rows), gathered into
  `[rows, 5*2048]` and injected into the drafter (`DflashDraft::InjectFeatures`). Prefill taps only the last 2048 positions.
* The GDN-run super-graph breaks at tapped layers (independent of whether capture is on, so cached graphs stay valid).
* A round = DraftRound, verify through the MTP verify machinery (`RunChunk(verify=true)`, `CommitVerified`), greedy accept,
  inject the committed rows. DFlash and `--mtp` are exclusive.
* TP2: every rank runs the drafter redundantly; the lm_head top-16 is merged across ranks inside DraftRound. Host codebooks are
  shared. TP1: the model's two-stage pipeline, device order as for plain decode.

## Validation (GPU, to be run by the main session)

See the commands in the hand-off; `tool_q4moe_dflash` prints per run: `identical: yes/no` + first divergence (with the plain
decode logit gap), tokens/round, acceptance % and tok/s for plain and DFlash. Divergence at a near tie (gap well under 0.5 logit) is
verify-vs-decode rounding, not a bug; a divergence at token 1-2 or a large gap is a bug.
