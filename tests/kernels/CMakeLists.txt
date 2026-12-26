set(R4DX_KERNEL_TESTS
  test_rmsnorm
  test_residual_add
  test_silu_mul
  test_rope
  test_kv_write
  test_sampler
  test_attn_decode
  # prefill M1: split-KV prefill attention -- splits<=1 bit-identical to the plain launch, split
  # outputs at the unsplit kernel's own error against a CPU fp32 reference, deterministic.
  test_attn_prefill_splitkv
  test_gdn_chunk_scan
  # r4d_gdn_chunk_scan_stable_*: the span-safe GDN chunk scan (qwen4_moe's) against the exact recurrence at gate spans up to the thousands,
  # next to the shipped scan (whose error beyond a span of ~176 is reported, not bounded).
  test_gdn_chunk_scan_stable
  test_kernel_bandwidth
  test_fused_quant
  test_embedding_gather
  test_gather_i32
  # DFlash2 drafter device pieces (docs/dflash2.md "Kernels", Milestone 5 S1). Every one of these
  # ends with a fixture-A comparison and so declares SKIP_RETURN_CODE 77 below.
  test_rope_neox
  test_topk16
  test_dflash_attn
  test_dflash_conv
  test_rmsnorm_plain
  # Milestone 6 S1 -- sampling (docs/sampling.md). test_topk_lse is the only GPU test of the three;
  # the other two are pure CPU (header-only sampler/summary-sampler) and are registered here simply
  # because that is where the sampler's own tests already live (test_sampler).
  test_topk_lse
  test_sampler_canonical
  test_summary_sampler
  # Milestone 8 stage 3 -- the vision tower's own device primitives (docs/vision.md). CPU-reference
  # only (no golden data, no container), so it is an ordinary always-on GPU test with no
  # SKIP_RETURN_CODE; the golden comparison for these same kernels is tests/vision/test_vision_tower.
  test_vision_kernels
  # Milestone 8 stage 4 -- the 3-axis multimodal mrope (docs/vision.md "Text-side splicing").
  # CPU-reference only, always on. Its last case checks a rejected section vector, hence the
  # /EHc- entry below (see that comment for why extern "C" throws are otherwise uncatchable).
  test_rope_mrope3
  # quant2 Q2a/Q2b rotation kernels (docs/quant2.md sections 3-4): r4dx_rotate_residual_bf16,
  # r4dx_hadamard_inplace_bf16, r4dx_silu_mul_hadamard_bf16 and src/model/attention's
  # r4dx_model_attn_gate_mul_hadamard_bf16, each against rotation_ref.hpp's fp64 reference.
  # CPU-reference only, always on; both check precondition throws, hence the /EHc- entry below.
  test_rotate_residual
  test_attn_gate_mul_hadamard
  # Trellis weights, milestone M1 (docs/trellis-kernel.md 4.2-4.5, 6): libr4d's trellis decode,
  # r4d_trellis_reconstruct_f16 and the raw r4d_gemm_trellis_nt_m64 bit-exact against the CPU
  # decode (trellis_ref.hpp) and the goldens tools/reference/trellis_golden.py writes into
  # golden/trellis/. The golden part runs last and returns 77 when that directory is absent (after
  # every CPU-reference check has passed); it checks precondition throws, hence /EHc- below.
  test_trellis_decode
  # Trellis weights, milestone M2 (docs/trellis-kernel.md 4.3-4.5, 4.8, 6): the input transform
  # r4dx_trellis_input_bf16 bit-exact against trellis_ref.hpp's fp32 emulation (and libr4d's wave
  # FWHT against FwhtLds), and the whole linear -- transform, r4d_gemm_trellis_nt_m64 and its
  # FWHT/svh/bf16 epilogue -- against fp64, with row identity for every trellis tuning row,
  # determinism, the ticket reset and the precondition throws. Same golden/77 and /EHc- conventions
  # as test_trellis_decode.
  test_trellis_input
  test_trellis_gemm
  # The M = 256 trellis GEMM (docs/trellis-m256.md, R4DX_PREFILL_CHUNK=256): one launch against four of
  # the shipped M = 64 kernel, byte for byte, on synthetic data, for every class the model wires to it at
  # both rates (plus run-to-run, ticket reset, a negative control and the refusal messages). Skips (77)
  # only without a HIP device; needs no golden data.
  test_trellis_m256
  # The int8 x int8 prefill GEMM (R4DX_PREFILL_INT8, docs/int8-prefill.md "Production path"): libr4d's
  # r4d_gemm_trellis_nt_i8 on every linear class of the model (TP = 1 and the TP = 2 rank shapes) at both rates -- the
  # producers (weight scale table, int8 weights, activation quantizer) bit for bit against the CPU rules, every legal
  # (skw, skg) against the exact integer reference, a byte-exact one-hot check of the whole chain, two parts vs two
  # single-part launches, repeats and tickets, an f16 / int8 / f16 interleave on one linear, row independence, the
  # refusals. Skips (77) only without a HIP device; needs no golden data. Written, NOT run by its author.
  test_trellis_i8_gemm
  # R4DX_PREFILL_INT8_FUSEDQ (docs/int8-prefill.md "The fused quantizer"): the transform and the two fused producers that
  # write A8 + SA directly (r4dx_trellis_input_i8, r4dx_silu_mul_trellis_i8, r4dx_attn_gate_mul_trellis_i8) against the
  # chain they replace (f16 producer + libr4d's separate quantizer), byte for byte, nout 1..3, K up to 17408, nothing
  # written outside the outputs, the preconditions. Skips (77) only without a HIP device. Written, NOT run by its author.
  test_trellis_input_i8
  # R4DX_FAKEQ_ACT's kernel (docs/int8-prefill.md): r4dx_fake_quant_act_f16 bit for bit against
  # src/model/fake_quant_act.h's fp32 reference, every mode, one and two parts, K up to 17408. Skips (77)
  # only without a HIP device; needs no golden data.
  test_fake_quant_act
  # R4DX_FAKEQ_W's kernels (docs/int8-prefill.md): libr4d's `_wq` trellis GEMMs (decoded weights rounded to
  # int8 before the WMMA) and the scale-table builder against src/model/fake_quant_w.h's CPU reference --
  # table, one-hot rows of the rounded Q' through every instantiation, the M = 256 kernel against four
  # 64-row launches, the whole linear. Skips (77) only without a HIP device; needs no golden data.
  test_fake_quant_w
  # The dense small-M w4a4 decode GEMM (r4d_gemm_w4a4_decode, wired into ApplyLinear for m < 128):
  # against the exact fp64 contract chain on converter-packed weights (FoldW4a4Rotation with svh = 1
  # or a non-trivial svh), every element within 2 bf16 ulp, plus the refusals. Skips (77) only
  # without a HIP device; needs no golden data.
  test_gemm_w4a4_decode_gpu
  # Gemma 4 device pieces (docs/gemma4-plan.md 3.4 / 3.5, task M1-15; the GPU step is M1-16:
  #   ctest -R "rope_proportional|rmsnorm_noscale|gelu_mul|postnorm|softcap|embed_scaled").
  # CPU references live in gemma_ref.hpp; always-on GPU tests, no golden data.
  test_rope_proportional
  test_rmsnorm_noscale
  test_gelu_mul
  test_gemma_postnorm
  test_embed_scaled
  test_widen_softcap
  # fp32-residual variants (GemmaModel R4DX_GEMMA_RESID=fp32): GPU tests written, NOT yet run.
  test_gemma_resid_f32
  test_rotate_residual_f32
  # decode-t1 (docs/perf.md "Decode step: bit-exact launch and host-edge cuts"): each new kernel path
  # against the code it replaced, bit for bit -- the multi-workgroup argmax against the one-workgroup
  # kernel (ties, NaN, -inf, boundaries, bf16, the rows entry point), gdn.in_proj_a + in_proj_b as one
  # N = 2H GEMM against two N = H, and the one-launch attention pre-core chain against split_qg + qk_norm +
  # rope + kv_write. GPU tests written, NOT yet run (CPU-only build session): `ctest -R
  # "argmax_multi|gdn_ab_merge|attn_precore"`. test_argmax_multi returns 77 under R4DX_DECODE_LEGACY=argmax.
  test_argmax_multi
  test_gdn_ab_merge
  test_attn_precore
  # LFM2 repetition penalty (docs/lfm2-plan.md 5.4): r4dx_apply_repetition_penalty_f32 bit for bit against the
  # host rule (rep_penalty.hpp); GPU test written, NOT run by its author: `ctest -R rep_penalty` (runs the pure-CPU
  # twin test_rep_penalty_cpu too).
  test_rep_penalty
)

foreach(t ${R4DX_KERNEL_TESTS})
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE r4dx_core r4dx_kernels r4d_core)
  add_test(NAME ${t} COMMAND ${t})
  # The project rule is HIP device 1 ONLY (2x R9700, device 0 forbidden outright). Every test
  # calls hipSetDevice(0) assuming HIP_VISIBLE_DEVICES=1 has remapped physical device 1 to local
  # index 0; that remap previously depended entirely on tests/run_tests.ps1 exporting the
  # variable before invoking ctest, so a bare `ctest --preset win-hip` (or running a test binary
  # directly) silently ran the whole GPU suite on physical device 0. Setting it here makes the
  # test's own environment correct regardless of how ctest was invoked.
  set_tests_properties(${t} PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
endforeach()

# test_kernel_bandwidth's golden (tests/kernels/golden/kernel_bandwidth_golden.bin) is gitignored
# (review finding, 2026-09-20 -- a regenerable ~19 MB capture, not a committed fixture); the test
# itself SKIPs (return 77) when it's absent, same convention tests/model's golden-data tests use.
set_tests_properties(test_kernel_bandwidth PROPERTIES SKIP_RETURN_CODE 77)

# The five DFlash2 kernel tests each run their CPU-reference checks unconditionally and then
# compare against tools/reference/golden_out/dflash2/fixture_a, which is gitignored and
# regenerable (docs/dflash2.md section 9 -- `python tools/reference/dflash2_ref.py --gen-fixtures
# all --seed 0`). When it is absent they return 77 (CTest SKIPPED) AFTER the CPU-reference part
# has passed, and 1 if that part failed -- so a skip never hides a real regression.
set_tests_properties(test_rope_neox test_topk16 test_dflash_attn test_dflash_conv
                     test_rmsnorm_plain PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(test_argmax_multi PROPERTIES SKIP_RETURN_CODE 77)
# test_attn_precore compares against r4dx_model_attn_split_qg_bf16, which lives in r4dx_model_attention.
target_link_libraries(test_attn_precore PRIVATE r4dx_model_attention)
set_tests_properties(test_trellis_decode test_trellis_input test_trellis_gemm test_trellis_m256 test_trellis_i8_gemm test_trellis_input_i8 test_fake_quant_act test_fake_quant_w test_gemm_w4a4_decode_gpu PROPERTIES SKIP_RETURN_CODE 77)
# test_gemm_w4a4_decode_gpu builds its weights with the converter's header-only packers
# (src/convert/include/r4dx_convert/quant_w4a4.hpp); no converter library needed.
target_include_directories(test_gemm_w4a4_decode_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src/convert/include")

# `/EHc-` -- required for the precondition checks in test_dflash_attn.cpp and test_dflash_conv.cpp
# to be able to CATCH anything at all.
#
# The whole project compiles with CMake's Windows default `/EHsc`, whose `c` means "assume every
# extern \"C\" function is nothrow". Every kernel entry point in src/kernels is `extern "C"` and
# several of them (13 throw sites as of Milestone 5, plus R4DX_HIP_CHECK) report a violated
# precondition or a failed HIP call by throwing std::runtime_error. Under `/EHsc` the CALLER emits
# no unwind edge for those calls, so a throw that really does happen unwinds into a frame marked
# nothrow and the process is killed immediately -- exit code 0xC0000409, no message, and neither
# `catch (const std::exception&)` nor `catch (...)` ever runs. Verified on this toolchain: the
# kernels object itself emits the correct MSVC EH ABI (_CxxThrowException / __CxxFrameHandler3),
# so the defect is purely the caller-side nothrow assumption.
#
# `/EHc-` turns that assumption off for these test targets only, which is the narrowest change
# that makes the preconditions testable. NOTE that this does NOT fix the same exposure in
# r4dx-cli / r4dx-server / src/model, which still call the identical entry points under `/EHsc`
# and would still be killed rather than unwound by a HIP error raised inside src/kernels -- see
# docs/dflash2.md's "Kernels" subsection, which records this as an open project-wide question
# rather than something a kernel stage should decide unilaterally.
# test_fused_quant.cpp checks that the rmsnorm / residual_rmsnorm / silu_mul host entries throw on
# an epilogue value they do not know (docs/trellis-kernel.md 5.3).
if(MSVC)
  set_source_files_properties(test_dflash_attn.cpp test_dflash_conv.cpp test_topk_lse.cpp
                              test_rope_mrope3.cpp test_rotate_residual.cpp
                              test_attn_gate_mul_hadamard.cpp test_trellis_decode.cpp
                              test_trellis_input.cpp test_trellis_gemm.cpp test_fused_quant.cpp
                              test_trellis_m256.cpp test_trellis_i8_gemm.cpp test_trellis_input_i8.cpp test_fake_quant_act.cpp test_fake_quant_w.cpp test_rope_proportional.cpp
                              test_gemma_postnorm.cpp test_gemma_resid_f32.cpp test_rotate_residual_f32.cpp
                              test_rep_penalty.cpp
                              PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# test_attn_gate_mul_hadamard's kernel lives in r4dx_model_attention (src/model/attention), not
# r4dx_kernels; so does r4dx_model_attn_gate_mul_bf16, test_trellis_input's v1 producer for the
# fused gate-mul (M5).
target_link_libraries(test_attn_gate_mul_hadamard PRIVATE r4dx_model_attention)
target_link_libraries(test_trellis_input PRIVATE r4dx_model_attention)
# test_trellis_m256 asks src/model/linear.cpp for the shipped M = 64 row (PickTuning) and the plan
# ApplyLinear runs the M = 256 kernel with (PlanTrellisM256).
target_link_libraries(test_trellis_m256 PRIVATE r4dx_model_linear)
# test_trellis_i8_gemm: PlanTrellisI8 (the plan ApplyLinear runs the int8 GEMM with) and PlanTrellisM256 (its f16 neighbour in
# the interleave check) come from src/model/linear.cpp; the CPU references are int8_gemm_proto_ref.h and trellis_ref.hpp.
target_link_libraries(test_trellis_i8_gemm PRIVATE r4dx_model_linear)
# test_fake_quant_act uses src/model/fake_quant_act.h (header-only) as its reference.
target_include_directories(test_fake_quant_act PRIVATE "${CMAKE_SOURCE_DIR}/src/model")
# test_fake_quant_w: the CPU reference (src/model/fake_quant_w.h) and, like test_trellis_m256, the shipped M = 64
# row (PickTuning) and the M = 256 plan (PlanTrellisM256) from r4dx_model_linear; trellis_ref.hpp is this directory's.
target_include_directories(test_fake_quant_w PRIVATE "${CMAKE_SOURCE_DIR}/src/model")
target_link_libraries(test_fake_quant_w PRIVATE r4dx_model_linear)

# Gemma 4 stage-0 reference attention (docs/gemma4-plan.md 3.3, task M1-17; GPU step M1-18:
# `ctest -R attn_ref_gemma`). The kernel lives in r4dx_model_attention (src/model/attention/src/
# attn_ref.hip); the test also uses its SlidingKvCache / SlidingRingGeometry headers.
add_executable(test_attn_ref_gemma test_attn_ref_gemma.cpp)
target_link_libraries(test_attn_ref_gemma PRIVATE r4dx_model_attention r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_attn_ref_gemma COMMAND test_attn_ref_gemma)
set_tests_properties(test_attn_ref_gemma PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")

# libr4d's head_dim 64 / gqa 4 bf16-KV attention (docs/lfm2-plan.md 3.4, task L4-1; `ctest -R attn_h64_gqa4`): decode,
# prefill and split-KV prefill against the stage-0 reference kernel above on the same bf16 cache, plus the entry
# points' negative return codes.
add_executable(test_attn_h64_gqa4 test_attn_h64_gqa4.cpp)
target_link_libraries(test_attn_h64_gqa4 PRIVATE r4dx_model_attention r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_attn_h64_gqa4 COMMAND test_attn_h64_gqa4)
set_tests_properties(test_attn_h64_gqa4 PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
# libr4d's head_dim 256 / gqa 16 fp8-KV attention (docs/qwen35moe-plan.md M3, the Qwen3.5 MoE family; `ctest -R attn_h256_gqa16`):
# decode, prefill and split-KV prefill against the stage-0 reference kernel on the same fp8 cache, the core wrappers' gqa
# dispatch and the entry points' negative return codes.
add_executable(test_attn_h256_gqa16 test_attn_h256_gqa16.cpp)
target_link_libraries(test_attn_h256_gqa16 PRIVATE r4dx_model_attention r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_attn_h256_gqa16 COMMAND test_attn_h256_gqa16)
set_tests_properties(test_attn_h256_gqa16 PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
# libr4d's head_dim 128 / gqa 7 bf16-KV attention (docs/nanbeige-plan.md 3.3, task N5-1; `ctest -R attn_h128_gqa7`): decode,
# prefill and split-KV prefill against the stage-0 reference kernel on the same bf16 cache, at TP=1 (56 / 8 heads) and a TP=2
# rank's shapes (28 / 4), plus the entry points' negative return codes.
add_executable(test_attn_h128_gqa7 test_attn_h128_gqa7.cpp)
target_link_libraries(test_attn_h128_gqa7 PRIVATE r4dx_model_attention r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_attn_h128_gqa7 COMMAND test_attn_h128_gqa7)
set_tests_properties(test_attn_h128_gqa7 PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
# libr4d's head_dim 128 / gqa 16 bf16-KV attention, plain + sliding-window (docs/glimmer.md optimization; `ctest -R
# attn_h128_gqa16`): the Glimmer geometry (32 q / 2 kv heads, scale 3.87/sqrt(128)) against the stage-0 reference
# kernel: decode q_len 1..4, prefill tails, split-KV counts, windowed decode/prefill at the real window 2048 and
# small windows, plus the entry points' negative return codes.
add_executable(test_attn_h128_gqa16 test_attn_h128_gqa16.cpp)
target_link_libraries(test_attn_h128_gqa16 PRIVATE r4dx_model_attention r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_attn_h128_gqa16 COMMAND test_attn_h128_gqa16)
set_tests_properties(test_attn_h128_gqa16 PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
# tool_attn_h64_bench: the same kernels vs the reference kernel, time and KV GB/s at 2k / 8k / 32k / 128k (not a ctest):
# $env:HIP_VISIBLE_DEVICES='1'; build\win-hip\tests\kernels\tool_attn_h64_bench.exe
add_executable(tool_attn_h64_bench tool_attn_h64_bench.cpp)
target_link_libraries(tool_attn_h64_bench PRIVATE r4dx_model_attention r4dx_core r4dx_kernels r4d_core)

# libr4d's sliding-window attention (docs/gemma4-plan.md 3.3, task M1-32; the GPU step is
# `ctest -R "attn_.*gqa2"`): r4d_attn_{prefill,decode}_h256_gqa2_fp8kv against the stage-0 reference
# kernel above, on the same fp8 ring bytes (gemma_attn_fixture.hpp). Window 1024 on the 1536-token
# ring past its wrap, verify windows, small windows, klimit_ext, refusals.
foreach(t test_attn_prefill_gqa2 test_attn_decode_gqa2)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE r4dx_model_attention r4dx_core r4dx_kernels r4d_core)
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
endforeach()

# Pure CPU (no HIP call, no kernel library): the sliding-window / ring arithmetic of
# third_party/libr4d/r4d_attn_window.h and SlidingRingGeometry against brute force and a simulated
# ring (task M1-17; M1-32's kernels call the same header). Plain add_test(): they always run.
add_executable(test_attn_window_math test_attn_window_math.cpp)
target_include_directories(test_attn_window_math PRIVATE "${CMAKE_SOURCE_DIR}/third_party/libr4d")
add_test(NAME test_attn_window_math COMMAND test_attn_window_math)
add_executable(test_ring_math test_ring_math.cpp)
target_include_directories(test_ring_math PRIVATE "${CMAKE_SOURCE_DIR}/third_party/libr4d"
                           "${CMAKE_SOURCE_DIR}/src/model/attention/include")
add_test(NAME test_ring_math COMMAND test_ring_math)
# The verify-window lifecycle on the sliding ring (docs/gemma4-plan.md D-6): rejected rows need no rollback. CPU-only.
add_executable(test_ring_verify_rollback test_ring_verify_rollback.cpp)
target_include_directories(test_ring_verify_rollback PRIVATE "${CMAKE_SOURCE_DIR}/third_party/libr4d"
                           "${CMAKE_SOURCE_DIR}/src/model/attention/include")
add_test(NAME test_ring_verify_rollback COMMAND test_ring_verify_rollback)

# test_widen_softcap: r4dx_model_widen_softcap_bf16_to_f32 lives in r4dx_model_kernels (model_kernels.hip).
target_include_directories(test_widen_softcap PRIVATE "${CMAKE_SOURCE_DIR}/src/model")
target_link_libraries(test_widen_softcap PRIVATE r4dx_model_kernels)

# test_rope_proportional_cpu: pure CPU (no HIP call, no kernel library) -- pins gemma_ref.hpp's HF
# rope construction against the kernel's pair loop (the geometry r4dx_rope_proportional_bf16 runs).
add_executable(test_rope_proportional_cpu test_rope_proportional_cpu.cpp)
add_test(NAME test_rope_proportional_cpu COMMAND test_rope_proportional_cpu)

# test_rotation_ref_cpu: pure CPU (no HIP call, no kernel library) -- pins rotation_ref.hpp, the
# fp64 reference the two tests above compare against, to the rotation contract's definitions
# (dense Sylvester FWHT, the closed-form rows of Q, norms/inverses, TP K-slicing).
add_executable(test_rotation_ref_cpu test_rotation_ref_cpu.cpp)
add_test(NAME test_rotation_ref_cpu COMMAND test_rotation_ref_cpu)

# test_argmax_order_cpu: pure CPU -- the order algebra behind decode-t1's multi-workgroup argmax
# (argmax_ref.hpp): any partition / combine order gives the one-workgroup kernel's answer, ties, NaN,
# -inf and signed zeros included. Always runs.
add_executable(test_argmax_order_cpu test_argmax_order_cpu.cpp)
target_include_directories(test_argmax_order_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/include")
add_test(NAME test_argmax_order_cpu COMMAND test_argmax_order_cpu)
# test_int8_gemm_proto_cpu: pure CPU (no HIP call) -- the int8 x int8 prefill GEMM prototype's layouts,
# quantizers and software-WMMA emulation of the kernel's fragment chain (docs/int8-gemm-proto.md). The device
# bench is tool_int8_gemm_proto (tests/kernels/build_int8_gemm_proto.ps1, hipcc, no CMake target).
add_executable(test_int8_gemm_proto_cpu test_int8_gemm_proto_cpu.cpp)
# trellis_ref.hpp's dtype.hpp wants the HIP headers (host-only use: nothing links amdhip64, nothing runs on a device).
target_include_directories(test_int8_gemm_proto_cpu PRIVATE "${R4D_ROCM_ROOT}/include" "${CMAKE_SOURCE_DIR}/third_party/libr4d")
target_compile_definitions(test_int8_gemm_proto_cpu PRIVATE __HIP_PLATFORM_AMD__)
add_test(NAME test_int8_gemm_proto_cpu COMMAND test_int8_gemm_proto_cpu)
# test_int8_gemm_proto_emu: pure CPU too -- the prototype's kernel SOURCE compiled as plain C++ (I8G_EMU, i8g_host_emu.h:
# one OS thread per GPU thread, barriers, a software iu8 WMMA, a stub trellis decode) and run against exact references.
add_executable(test_int8_gemm_proto_emu test_int8_gemm_proto_emu.cpp)
# the kernel source is libr4d's (r4d_trellis_i8.h, r4d_trellis_i8_layout.h): the production unit's own
target_include_directories(test_int8_gemm_proto_emu PRIVATE "${CMAKE_SOURCE_DIR}/third_party/libr4d" "${CMAKE_CURRENT_SOURCE_DIR}")   # (i8g_host_emu.h is this directory's)
add_test(NAME test_int8_gemm_proto_emu COMMAND test_int8_gemm_proto_emu)
# _Float16 arithmetic on the host: hardware conversions (F16C) instead of compiler-rt's, and the device source's
# `#pragma unroll` loops that contain barriers cannot unroll on the CPU (harmless)
if(MSVC)
  target_compile_options(test_int8_gemm_proto_emu PRIVATE /clang:-mf16c /clang:-mavx2 /clang:-mfma /clang:-Wno-pass-failed /D_CRT_SECURE_NO_WARNINGS)
  # ... and compiler-rt's half <-> double helpers (__truncdfhf2: the f16 fma of the quantizer is done in double on x86)
  file(GLOB R4DX_CLANG_RT_BUILTINS "${R4D_ROCM_ROOT}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
  if(R4DX_CLANG_RT_BUILTINS)
    list(GET R4DX_CLANG_RT_BUILTINS 0 R4DX_CLANG_RT_BUILTINS_0)
    target_link_libraries(test_int8_gemm_proto_emu PRIVATE "${R4DX_CLANG_RT_BUILTINS_0}")
  endif()
else()
  target_compile_options(test_int8_gemm_proto_emu PRIVATE -mf16c -mavx2 -mfma -Wno-pass-failed)
endif()
set_tests_properties(test_int8_gemm_proto_emu PROPERTIES TIMEOUT 1200)

# test_gemm_w4a4_emu: pure CPU too -- the w4a4 prefill GEMM's kernel SOURCE (libr4d's
# r4d_gemm_w4a4_nt_m256.hip, the production unit's own file) compiled as plain C++ (W4A4_EMU,
# w4a4_host_emu.h: one OS thread per GPU thread, barriers, a software iu4 WMMA of the contract's fragment
# map) and run against exact references: the fragment-map bijections, the kernel's fp32 epilogue chain
# mirrored byte for byte, and an exact fp64 reference of the w4a4 contract formulas.
add_executable(test_gemm_w4a4_emu test_gemm_w4a4_emu.cpp)
target_include_directories(test_gemm_w4a4_emu PRIVATE "${CMAKE_SOURCE_DIR}/third_party/libr4d" "${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME test_gemm_w4a4_emu COMMAND test_gemm_w4a4_emu)
if(MSVC)
  target_compile_options(test_gemm_w4a4_emu PRIVATE /clang:-mf16c /clang:-mavx2 /clang:-mfma /clang:-ffp-contract=off
                                  /clang:-Wno-pass-failed /D_CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(test_gemm_w4a4_emu PRIVATE -mf16c -mavx2 -mfma -ffp-contract=off -Wno-pass-failed)
endif()
set_tests_properties(test_gemm_w4a4_emu PROPERTIES TIMEOUT 1200)

# test_gemma_resid_f32_cpu: pure CPU -- the fp32-residual contract (post-norm/add/layer_scalar in fp32, exact embed scale,
# rotated-stream round trip) against the fp64 references in gemma_ref.hpp / rotation_ref.hpp.
add_executable(test_gemma_resid_f32_cpu test_gemma_resid_f32_cpu.cpp)
add_test(NAME test_gemma_resid_f32_cpu COMMAND test_gemma_resid_f32_cpu)

# tool_sampler_bench: Milestone 6 S1 item 4 -- r4dx_topk_lse_f32's kernel time (hip events) and the
# host cost of SampleFromSummary vs the full-vocab SampleCanonical/SampleLegacy per token. Prints
# numbers for docs/sampling.md and asserts no pass/fail contract, so it follows tests/model's
# "built but deliberately never add_test()'d" tool convention (tool_hseed_drift et al) and never
# affects the ctest count. Run manually:
#   $env:HIP_VISIBLE_DEVICES='1'; build\win-hip\tests\kernels\tool_sampler_bench.exe
add_executable(tool_sampler_bench tool_sampler_bench.cpp)
target_link_libraries(tool_sampler_bench PRIVATE r4dx_core r4dx_kernels r4d_core)

# tool_attn_prefill_bench: prefill M0 (tools/prefill) -- the production prefill attention call at
# context depth D, today's 64-row chunk against bigger chunks and an emulated split-KV partial pass.
# Built, never add_test()'d, same convention as tool_sampler_bench.
add_executable(tool_attn_prefill_bench tool_attn_prefill_bench.cpp)
target_link_libraries(tool_attn_prefill_bench PRIVATE r4dx_core r4d_core)

# tool_attn_prefill_precision: prefill M1 diagnosis -- plain, exact-wide and split-KV prefill
# attention against an fp64 CPU reference (docs/prefill.md "M1 results"). Built, never add_test()'d.
add_executable(tool_attn_prefill_precision tool_attn_prefill_precision.cpp)
target_link_libraries(tool_attn_prefill_precision PRIVATE r4dx_core r4dx_kernels r4d_core)

# tool_trellis_gemm_bench: trellis milestone M1's measurements (docs/trellis-kernel.md 4.6, 6
# "Benches"): the 336-GEMM decode-step replay against production w4a16, op rates and WMMA/VALU/
# memory overlap, the split-group tail and the M = 64 prefill shape; and M2's full-linear replay
# (--modes full: input transforms + GEMMs with the epilogue against q2ab's casts, Hadamards and
# rotations, KB 4 or the 4.5 bpw mix, the joint M = 1 / M = 8 tuning pick whose --inc-out wrote
# src/model/gemm_tuning_table_trellis.inc, the trellis rows linear.cpp's PickTuning reads); writes
# JSON to --out. Built,
# never add_test()'d (the real runs are scheduled GPU time):
#   $env:HIP_VISIBLE_DEVICES='1'; build\win-hip\tests\kernels\tool_trellis_gemm_bench.exe --out x.json
# Its device side (fills, the clock probe, the op-rate and pipe loops) is a hipcc object of its own,
# built exactly like src/kernels' objects and including libr4d's r4d_trellis_dq.h, so the pipe loops
# run the GEMM's own decode. It links r4dx_model_linear for PickTuning, production's w4a16 dispatch,
# and r4dx_model_attention for the attention gate-mul pair it times (q2ab's Hadamard form against the
# plain one v1 runs), and catches the raw GEMM's rejections of illegal tunings, hence /EHc-.
set(R4DX_TQ_BENCH_SRC "${CMAKE_CURRENT_SOURCE_DIR}/tool_trellis_gemm_bench_kernels.hip")
set(R4DX_TQ_BENCH_OBJ "${CMAKE_CURRENT_BINARY_DIR}/objs/tool_trellis_gemm_bench_kernels${R4D_OBJ_EXT}")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/objs")
set(R4DX_TQ_BENCH_FLAGS
  -O3 -std=c++17 --offload-arch=${R4D_GFX_ARCH}
  -Wno-unused-result -ffp-contract=off
  --rocm-path=${R4D_ROCM_ROOT}
  -DNDEBUG
  ${R4D_HIPCC_PLATFORM_FLAGS}
  -I "${CMAKE_SOURCE_DIR}/third_party/libr4d"
  # clock_probe_device.h: the clock probe and timer stamp, shared with r4dx's in-model probe.
  -I "${CMAKE_SOURCE_DIR}/src/model/kernels"
)
if(EXISTS "${R4D_DEVICE_LIB_PATH}")
  list(APPEND R4DX_TQ_BENCH_FLAGS --rocm-device-lib-path=${R4D_DEVICE_LIB_PATH})
endif()
add_custom_command(
  OUTPUT "${R4DX_TQ_BENCH_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "PATH=${R4D_ROCM_BIN}${R4D_PATH_SEP}${R4D_ROCM_LLVM_BIN}${R4D_PATH_SEP}$ENV{PATH}"
          "${R4D_HIPCC}" ${R4DX_TQ_BENCH_FLAGS} -c "${R4DX_TQ_BENCH_SRC}"
          -o "${R4DX_TQ_BENCH_OBJ}"
  DEPENDS "${R4DX_TQ_BENCH_SRC}" "${CMAKE_SOURCE_DIR}/third_party/libr4d/r4d_trellis_dq.h"
          "${CMAKE_SOURCE_DIR}/third_party/libr4d/r4d_gdn_wmma.h"
          "${CMAKE_SOURCE_DIR}/src/model/kernels/clock_probe_device.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) tool_trellis_gemm_bench_kernels${R4D_OBJ_EXT}"
  VERBATIM
)
set_source_files_properties("${R4DX_TQ_BENCH_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_executable(tool_trellis_gemm_bench tool_trellis_gemm_bench.cpp "${R4DX_TQ_BENCH_OBJ}")
target_include_directories(tool_trellis_gemm_bench BEFORE PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(tool_trellis_gemm_bench PRIVATE r4dx_model_linear r4dx_model_attention r4dx_core
                      r4dx_kernels r4d_core)
if(MSVC)
  set_source_files_properties(tool_trellis_gemm_bench.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# ---- tensor-parallel all-reduce, phase P3 (docs/tp.md 6.3, 10.1) ---------------------------------
# All four link r4dx_tp (src/model/tp: TpGroup, HostMailboxComm) and share tp_ar_harness.h. They call
# the r4dx_tp_* extern "C" entry points, which throw, hence /EHc- (see the comment above).
#
# test_tp_allreduce_cpu_peer: ONE GPU (device 1, like every test here) against a CPU thread acting
# as rank 1 through a real pinned mailbox -- always on.
add_executable(test_tp_allreduce_cpu_peer test_tp_allreduce_cpu_peer.cpp)
target_link_libraries(test_tp_allreduce_cpu_peer PRIVATE r4dx_tp r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_tp_allreduce_cpu_peer COMMAND test_tp_allreduce_cpu_peer)
set_tests_properties(test_tp_allreduce_cpu_peer PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")

# test_tp_allreduce_2gpu: BOTH GPUs, LABEL tp2gpu, and opt-in (docs/tp.md 10.1 "Two-GPU tests are
# opt-in, not just labelled"). Deliberately NO HIP_VISIBLE_DEVICES property: a per-test value would
# be the only way it could ever see two devices, and under the win-hip test preset
# (HIP_VISIBLE_DEVICES=1) it must see one. The binary itself exits 77 (SKIP) unless R4DX_TP2GPU=1
# and two devices are visible; tests\run_tests.ps1 -TwoGpu is what sets that up, and the default
# run_tests.ps1 path excludes the label (-LE tp2gpu).
add_executable(test_tp_allreduce_2gpu test_tp_allreduce_2gpu.cpp)
target_link_libraries(test_tp_allreduce_2gpu PRIVATE r4dx_tp r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_tp_allreduce_2gpu COMMAND test_tp_allreduce_2gpu)
set_tests_properties(test_tp_allreduce_2gpu PROPERTIES LABELS tp2gpu SKIP_RETURN_CODE 77)

# tool_tp_ar_stress (G5: `--count 10000000 --pattern decode`) and tool_tp_ar_latency (G5's decode-
# pattern L at 10 / 80 / 640 KiB): built, never add_test()'d -- two-GPU gate tools, run by hand with
# HIP_VISIBLE_DEVICES unset and the production server stopped (docs/tp.md 11, P3).
# tool_tp_submit_probe (docs/tp.md Appendix B N56): ONE device, a few ms of GPU work -- when does
# the runtime submit an enqueued kernel, and what forces it? The evidence behind the TP submission
# bounding (N57). Same built-only convention.
foreach(t tool_tp_ar_stress tool_tp_ar_latency tool_tp_submit_probe)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE r4dx_tp r4dx_core r4dx_kernels r4d_core)
endforeach()
if(MSVC)
  set_source_files_properties(test_tp_allreduce_cpu_peer.cpp test_tp_allreduce_2gpu.cpp tool_tp_ar_stress.cpp
                              tool_tp_ar_latency.cpp tool_tp_submit_probe.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# test_fused_quant (docs/r9700.md R2/P2) additionally needs r4dx_model_kernels for
# r4dx_model_cast_bf16_to_f16 (the "old" w4a16 cast path it byte-diffs the new fused f16 epilogue
# against) and src/model/kernels/model_kernels.h's declaration.
target_include_directories(test_fused_quant PRIVATE "${CMAKE_SOURCE_DIR}/src/model")
target_link_libraries(test_fused_quant PRIVATE r4dx_model_kernels)

# ---- LFM2 kernels (docs/lfm2-plan.md 3.3 / 3.5, tasks L1-6 / L1-7) ------------------------------------
# GPU step (ctest runs the CPU reference test too, which is harmless):
#   $env:HIP_VISIBLE_DEVICES='1'; ctest --test-dir build\win-hip -R lfm2_ --output-on-failure
# test_lfm2_shortconv / _router / _moe test src/kernels' lfm2_kernels.hip against lfm2_ref.hpp;
# test_lfm2_rope_norm64 pins the EXISTING rope / rmsnorm kernels at head_dim 64. All four are GPU tests
# (WRITTEN, NOT YET RUN), built with /EHc- because they check precondition throws out of extern "C" entry points.
foreach(t test_lfm2_shortconv test_lfm2_router test_lfm2_moe test_lfm2_rope_norm64)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE r4dx_core r4dx_kernels r4d_core)
  if(MSVC)
    set_source_files_properties(${t}.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
  endif()
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
endforeach()
target_include_directories(test_lfm2_rope_norm64 PRIVATE "${CMAKE_SOURCE_DIR}/src/model")
target_link_libraries(test_lfm2_rope_norm64 PRIVATE r4dx_model_kernels)
# test_lfm2_ref_cpu: pure CPU (no HIP call, no kernel library) -- lfm2_ref.hpp against hand cases and naive
# implementations (whole-sequence causal conv1d, stable sort, HF rope / rmsnorm). Always runs.
add_executable(test_lfm2_ref_cpu test_lfm2_ref_cpu.cpp)
add_test(NAME test_lfm2_ref_cpu COMMAND test_lfm2_ref_cpu)

# test_rep_penalty_cpu: pure CPU (header-only rep_penalty.hpp + sampler.hpp, no HIP call). Always runs.
add_executable(test_rep_penalty_cpu test_rep_penalty_cpu.cpp)
target_include_directories(test_rep_penalty_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/include")
add_test(NAME test_rep_penalty_cpu COMMAND test_rep_penalty_cpu)

# ---- W8A16 GEMM (docs/w8a16.md 7.2) --------------------------------------------------------------------------
# test_w8a16_ref_cpu: pure CPU (header-only w8a16_ref.hpp, no HIP call). Always runs.
add_executable(test_w8a16_ref_cpu test_w8a16_ref_cpu.cpp)
add_test(NAME test_w8a16_ref_cpu COMMAND test_w8a16_ref_cpu)
# w8a16_ref.hpp static_asserts its local format constants against lane W1's r4dx_convert/w8a16_format.hpp
# whenever that header is on this path (header-only, no library link).
target_include_directories(test_w8a16_ref_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/convert/include")
# test_w8a16_gemm: GPU (WRITTEN, NOT YET RUN by its author), r4dx_gemm_w8a16_nt_m64 against w8a16_ref.hpp at the
# real LFM2 shapes. /EHc- because it checks precondition throws out of the extern "C" entry point.
#   ctest --test-dir build\win-hip -R "^test_w8a16_gemm$" --output-on-failure
add_executable(test_w8a16_gemm test_w8a16_gemm.cpp)
target_link_libraries(test_w8a16_gemm PRIVATE r4dx_core r4dx_kernels r4d_core)
target_include_directories(test_w8a16_gemm PRIVATE "${CMAKE_SOURCE_DIR}/src/convert/include")
if(MSVC)
  set_source_files_properties(test_w8a16_gemm.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()
add_test(NAME test_w8a16_gemm COMMAND test_w8a16_gemm)
set_tests_properties(test_w8a16_gemm PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
# test_iqr_gemm: GPU, the IQR rot128 / iqrmad kernels (docs/qwen4moe-iqr.md) against CPU references.
#   ctest --test-dir build\win-hip -R "^test_iqr_gemm$" --output-on-failure
add_executable(test_iqr_gemm test_iqr_gemm.cpp)
target_link_libraries(test_iqr_gemm PRIVATE r4dx_core r4dx_kernels r4d_core)
add_test(NAME test_iqr_gemm COMMAND test_iqr_gemm)
set_tests_properties(test_iqr_gemm PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
# tool_w8a16_gemm_bench: GPU bench (not a ctest), w8a16 vs r4d_gemm_bf16_nt_m64 / r4d_gemm_w4a16_nt_m64 over a
# pooled working set, geometry sweep, writes gemm_tuning_table_w8a16.inc rows with --inc-out:
#   $env:HIP_VISIBLE_DEVICES='1'; build\win-hip\tests\kernels\tool_w8a16_gemm_bench.exe --inc-out x.inc
add_executable(tool_w8a16_gemm_bench tool_w8a16_gemm_bench.cpp)
target_link_libraries(tool_w8a16_gemm_bench PRIVATE r4dx_core r4dx_kernels r4d_core)
# /EHc-: the sweep skips illegal geometries by catching the launchers' throws.
if(MSVC)
  set_source_files_properties(tool_w8a16_gemm_bench.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

add_executable(test_w4a8_gemm test_w4a8_gemm.cpp)
target_link_libraries(test_w4a8_gemm PRIVATE r4dx_core r4dx_kernels r4dx_model_attention r4d_core)
target_include_directories(test_w4a8_gemm PRIVATE "${CMAKE_SOURCE_DIR}/src/convert/include")
if(MSVC)
  set_source_files_properties(test_w4a8_gemm.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()
add_test(NAME test_w4a8_gemm COMMAND test_w4a8_gemm)
set_tests_properties(test_w4a8_gemm PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")

add_executable(tool_w4a8_gemm_bench tool_w4a8_gemm_bench.cpp)
target_link_libraries(tool_w4a8_gemm_bench PRIVATE r4dx_core r4dx_kernels r4dx_model_kernels r4d_core)
target_include_directories(tool_w4a8_gemm_bench PRIVATE "${CMAKE_SOURCE_DIR}/src/convert/include"
                                                         "${CMAKE_SOURCE_DIR}/src/model")
if(MSVC)
  set_source_files_properties(tool_w4a8_gemm_bench.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# ---- Inkling2 (docs/inkling2-plan.md 4.1, 5) ------------------------------------------------------------------------
# test_mxfp8_ref_cpu: pure CPU, tests/kernels/mxfp8_ref.hpp (the kernel-exact reference of r4dx_gemm_mxfp8_nt) against the
# fixed on-disk codec r4dx_convert/mxfp8_format.hpp. test_inkling2_ref_cpu: pure CPU, r4dx/kernels/inkling2_ref.hpp against
# the HF-module goldens (tests/kernels/fixtures/inkling2/inkling2_ref_golden.bin, 77 when absent). Both always run.
add_executable(test_mxfp8_ref_cpu test_mxfp8_ref_cpu.cpp)
target_include_directories(test_mxfp8_ref_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/convert/include")
add_test(NAME test_mxfp8_ref_cpu COMMAND test_mxfp8_ref_cpu)
add_executable(test_inkling2_ref_cpu test_inkling2_ref_cpu.cpp)
target_include_directories(test_inkling2_ref_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/include")
add_test(NAME test_inkling2_ref_cpu COMMAND test_inkling2_ref_cpu)
set_tests_properties(test_inkling2_ref_cpu PROPERTIES SKIP_RETURN_CODE 77)
# GPU (WRITTEN, NOT YET RUN by their authors): test_mxfp8_gemm (r4dx_gemm_mxfp8_nt vs mxfp8_ref.hpp) and
# test_inkling2_kernels (every inkling2_kernels.h entry point vs inkling2_ref.hpp, chunk boundaries T = 1..600, the
# bias + sink + window attention). HIP_VISIBLE_DEVICES=1 like every kernel test (device 0 is never used); label
# inkling2_gpu so `ctest -L inkling2_gpu` selects exactly these, `-LE inkling2_gpu` skips them:
#   $env:HIP_VISIBLE_DEVICES='1'; ctest --test-dir build\win-hip -L inkling2_gpu --output-on-failure
foreach(t test_mxfp8_gemm test_inkling2_kernels)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE r4dx_core r4dx_kernels r4d_core)
  target_include_directories(${t} PRIVATE "${CMAKE_SOURCE_DIR}/src/convert/include")
  if(MSVC)
    set_source_files_properties(${t}.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
  endif()
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" LABELS inkling2_gpu)
endforeach()
add_executable(tool_mxfp8_gemm_bench tool_mxfp8_gemm_bench.cpp)
target_link_libraries(tool_mxfp8_gemm_bench PRIVATE r4dx_core r4dx_kernels r4d_core)
if(MSVC)
  set_source_files_properties(tool_mxfp8_gemm_bench.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()
add_executable(tool_mxfp8_moe_prefill_bench tool_mxfp8_moe_prefill_bench.cpp)
target_link_libraries(tool_mxfp8_moe_prefill_bench PRIVATE r4dx_core r4dx_kernels r4d_core)
if(MSVC)
  set_source_files_properties(tool_mxfp8_moe_prefill_bench.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()
