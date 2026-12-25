// The tuning table of the int8 x int8 prefill GEMM (R4DX_PREFILL_INT8, docs/int8-prefill.md "Production path"):
// per (N, K, KB) the (skw, skg) of r4d_gemm_trellis_nt_i8 -- skw K slices resident per workgroup, skg K groups
// across the grid -- that linear class runs at M = 256. linear.cpp includes this file inside its own namespace and
// PlanTrellisI8 reads it; tests/model/test_prefill_int8_cpu.cpp checks every row against the kernel's own
// legality rule (r4d_gemm_trellis_nt_i8_check) and that every model class has one at both rates.
//
// Rows from tests/kernels/tool_int8_gemm_proto.exe --emit-rows on the production kernel source, 2026-10-07, ROCm
// 10.1.0, HIP device 1 (R9700 gfx1201), against the retuned f16 table of 89587f0 (E:\models\r4dx\int8prefill\all.log,
// rows.inc): median of 11 rounds x batch 6, cold weights, random trellis words, Gaussian A, the time in us in the
// comment. The rule is "best median, then the smallest skg within 1%". Any row is legal whatever its speed: the
// choice moves the time and (through the fp32 rescale order) the last bits, nothing else.
// A (class, KB) without a row runs the f16 kernel, with a one-line notice per shape.
//
// {N, K, KB, skw, skg}
const TrellisI8Row kTrellisI8Table[] = {
    {34816, 5120, 4, 2, 1},   // mlp.gate_up KB4 620.9 us
    {34816, 5120, 5, 2, 1},   // mlp.gate_up KB5 653.5 us
    {5120, 17408, 4, 2, 2},   // mlp.down KB4 310.7 us
    {5120, 17408, 5, 4, 1},   // mlp.down KB5 330.4 us
    {10240, 5120, 4, 4, 1},   // gdn.in_proj_qkv KB4 195.7 us
    {10240, 5120, 5, 4, 1},   // gdn.in_proj_qkv KB5 210.5 us
    {6144, 5120, 4, 4, 1},    // gdn.in_proj_z KB4 125.5 us
    {6144, 5120, 5, 4, 2},    // gdn.in_proj_z KB5 131.5 us
    {5120, 6144, 4, 4, 2},    // gdn.out_proj / attn.o KB4 122.9 us
    {5120, 6144, 5, 4, 1},    // gdn.out_proj / attn.o KB5 129.4 us
    {12288, 5120, 4, 4, 1},   // attn.qg KB4 234.7 us
    {12288, 5120, 5, 4, 1},   // attn.qg KB5 248.5 us
    {1024, 5120, 4, 4, 1},    // attn.k / attn.v KB4 30.1 us
    {1024, 5120, 5, 4, 1},    // attn.k / attn.v KB5 27.9 us
    {4096, 6656, 5, 4, 1},  // q KB5 107.4 us
    {256, 6656, 5, 2, 2},  // k KB5 25.8 us
    {256, 6656, 5, 2, 2},  // v KB5 25.7 us
    {6656, 4096, 5, 4, 1},  // o KB5 113.1 us
    {4096, 6656, 5, 4, 1},  // attn_gate KB5 110.3 us
    {39936, 6656, 5, 2, 1},  // gate_up KB5 995.1 us
    {6656, 19968, 5, 2, 2},  // down KB5 479.1 us
    {4096, 6656, 4, 4, 1},  // q KB4 111.9 us
    {256, 6656, 4, 2, 2},  // k KB4 23.8 us
    {256, 6656, 4, 2, 2},  // v KB4 24.0 us
    {6656, 4096, 4, 4, 1},  // o KB4 108.6 us
    {4096, 6656, 4, 4, 1},  // attn_gate KB4 107.8 us
    {39936, 6656, 4, 2, 1},  // gate_up KB4 968.6 us
    {6656, 19968, 4, 2, 2},  // down KB4 455.5 us
};
