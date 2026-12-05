# qwen4_moe with an MXFP8 body

An FP8 build of a qwen4_moe checkpoint (Qwen4-35B-A3B): the routed experts and the attention / GDN projections in
MXFP8 (OCP e4m3 weights, one E8M0 scale per 32 K, bf16 activations), everything else as in the w4a16 container.

## Converting

```
r4dx-convert --input <bf16 HF dir> --output <out>.r4dx --layouts mxfp8 --no-bf16 --mtp on --ngram-sidecar <sidecar> --threads 24
```

- `--layouts mxfp8` was inkling2_loop-only; qwen4_moe now takes it too. The quantizer is the generic
  `EmitLinearLayouts` mxfp8 encoder (quant_mxfp8.hpp), so no new format.
- The lm_head follows `--lm-head` as before (the default `4bit+bf16` with `--no-bf16` gives a w4a16 head, the same head
  as the w4a16 container).
- Router, shared expert, hyper-connection, PLE and indexer weights stay bf16, as in every qwen4_moe container.
- Qwen4-35B-A3B: 37.8 GB (the w4a16 + MTP container is 21.7 GB). It does not fit one 32 GB card: TP2 only.

## Loading

- `LoadExpertClass` (TP1) and `LoadExpertClassSharded` (TP2) take `Layout::kMxfp8`: all E experts of a class back to
  back in `ExpertClassStorage::mx_wq` / `mx_ws`, per-expert `QuantLinear` views, and `[E]` device pointer tables
  `mx_wq_ptrs` / `mx_ws_ptrs`. TP2 slices with `tp::Part::kW8Wq` (group 32) and `tp::Part::kMxfp8Ws`: whole 16-row
  tiles for gate_up (gate and up halves each split), whole 32-K groups for down.
- Dense mxfp8 linears load through the shared `LoadQuantLinearWithFallback` / `ShardLoader::Linear` and run through
  `ApplyLinear`'s mxfp8 branch (no qwen4-specific code).
- `MakeMeta` and the TP loader set `meta.mxfp8` (`CheckMxfp8Choice`).

## Running

`Qwen4MoeMoeRefs::mxfp8_ptrs` carries the pointer tables. A layer with MXFP8 experts sets `grouped_w4a16` and
`grouped_mx`, so it takes the grouped path's router, shared expert, chunking and combine unchanged; only the expert
GEMMs differ (`Qwen4MoeStage::Impl::RunMoeExpertsMxfp8`):

- up to 128 (token, expert) pairs (decode, MTP / DFlash verify windows): `r4dx_gemm_mxfp8_moe_decode` for gate_up
  and down (one GEMV per pair, expert indexed on the device, no sort, HIP-graph capturable);
- a prefill chunk: `r4dx_inkling2_moe_sort` + `r4dx_inkling2_moe_gather_bf16`, then `r4dx_gemm_mxfp8_moe_prefill_mb`
  (each expert's weights read once per row tile), the expert outputs in sorted order, `pos_of_pair` into the combine;
- `q4x_moe_silu_mul_bf16` between the two (bf16, HF's rounding), `GroupedW4a16CombineRows` after.

The kernels are the Inkling2 ones (mxfp8_gemm.h, inkling2_kernels.h).
