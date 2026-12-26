# r4dx-convert unit tests (task item 5): quantizer round-trip error bounds on random data, and
# packer byte-exactness against fixtures generated from the Python references
# (tools/convert_ref/gen_fixtures.py -> tests/convert/fixtures/). Both link r4dx_convert directly
# -- everything under src/convert/include is header-only, so no separate static library exists to
# link instead.

add_executable(convert_quantize_roundtrip test_quantize_roundtrip.cpp)
target_link_libraries(convert_quantize_roundtrip PRIVATE r4dx_convert)
add_test(NAME convert_quantize_roundtrip COMMAND convert_quantize_roundtrip)

add_executable(convert_pack_bytes test_pack_bytes.cpp)
target_link_libraries(convert_pack_bytes PRIVATE r4dx_convert)
target_compile_definitions(convert_pack_bytes PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME convert_pack_bytes COMMAND convert_pack_bytes)

# Review finding (major): test_pack_bytes.cpp only gates the packer against fixtures produced by
# the same author's Python references (a shared permutation bug would pass silently), and the only
# check against the real kernels' actual indexing was a manual, non-CTest GPU script. This test
# decodes the packed bytes by the kernels' own literal indexing (re-derived from the .hip sources,
# not by inverting the packer) -- CPU-only, always runs.
# --quant search (src/convert/include/r4dx_convert/quant_search.hpp): never worse than RTN on any
# group, a large win on an outlier-dominated group once an imatrix de-weights the outlier channel,
# and bit-exact agreement with tools/convert_ref/w4_ref.py's search on the shared
# random fixture. Needs the fixtures directory for the last part.
add_executable(convert_quant_search test_quant_search.cpp)
target_link_libraries(convert_quant_search PRIVATE r4dx_convert)
target_compile_definitions(convert_quant_search PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME convert_quant_search COMMAND convert_quant_search)

# --ldlq (docs/quant2.md section 2.2, gate G1): dense_linalg.hpp's GEMM / Cholesky / triangular
# inverse against double references (bit-identical across thread counts and the AVX-512 / scalar
# paths), FactorHessian's damping and retry, H = I reproducing the no-refit group search byte for
# byte, a proxy-loss win of at least 20% over search+diag(H) on correlated inputs for all three
# layouts, thread-count-independent output bytes, HessianStore on fixtures/hess_small (written by
# tools/reference/hessian_capture.py --write-fixture), and the packers accepting LDLQ output. CPU-only.
add_executable(convert_quant_ldlq test_quant_ldlq.cpp)
target_link_libraries(convert_quant_ldlq PRIVATE r4dx_convert)
target_compile_definitions(convert_quant_ldlq PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME convert_quant_ldlq COMMAND convert_quant_ldlq)

# --rotate (docs/quant2.md sections 3-4, rotation.hpp): splitmix64 generation of rotation.signs /
# mix5 / had_*_signs, Q and Hb against their closed forms (every entry of the production 5120 Q),
# orthogonality and round trips, fold exactness on a random miniature layer (in-projection with the
# norm folded, out-projection, and the q2ab down / o / gdn_out K side), the Hessian change of basis
# against a direct capture on the folded input plus the tr(W H W^T) invariance, HessianStore's
# transform hook and cache key on fixtures/hess_small, and the imatrix diagonal model. CPU-only.
# Gemma 4 converter branch (src/convert/gemma_layout.{hpp,cpp}, docs/gemma4-plan.md M1-6): the layout over
# the real 677-tensor Huihui header (tools/reference/gemma/tensor_names.json) through a recording kit, and
# -- when r4dx-convert is built -- the exe on a tiny synthetic single-file gemma4_unified checkpoint: the
# exact tensor set / shapes / bytes, per-layer descale, vision/audio passthrough, --layers, --rotate
# q2ab/q2a, and every refusal (the coverage audit names an unconsumed tensor). CPU-only; writes a few MB
# under %TEMP% and removes them.
add_executable(convert_gemma_layout test_gemma_layout.cpp)
target_link_libraries(convert_gemma_layout PRIVATE r4dx_convert_gemma)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_gemma_layout PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_gemma_layout r4dx-convert)
endif()
add_test(NAME convert_gemma_layout COMMAND convert_gemma_layout)

# --trellis-from / --kv-calib on gemma4_unified, plain and rotated (docs/gemma4-plan.md M1-28 prerequisites;
# trellis_import.hpp's rotation fingerprint and folded reconstruction check, r4dx-convert --rotation-out):
# generated tiny checkpoint + synthetic oracle directories, all in C++ (no Python, no fixture, no GPU).
# Needs r4dx-convert (SKIPs, exit 77, without it). ~20 MB under %TEMP%, removed.
add_executable(convert_gemma_trellis test_gemma_trellis.cpp)
target_link_libraries(convert_gemma_trellis PRIVATE r4dx_convert)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_gemma_trellis PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_gemma_trellis r4dx-convert)
endif()
add_test(NAME convert_gemma_trellis COMMAND convert_gemma_trellis)
# Keeps its converted containers under the build tree for test_gemma_container (M1-31, rotated trellis Inspect).
set_tests_properties(convert_gemma_trellis PROPERTIES SKIP_RETURN_CODE 77 FIXTURES_SETUP gemma_trellis_containers
  ENVIRONMENT "R4DX_GEMMA_TRELLIS_KEEP=${CMAKE_BINARY_DIR}/gemma_trellis_keep")

# LFM2 converter branch (src/convert/lfm2_layout.{hpp,cpp}, docs/lfm2-plan.md L1-2): the layout over the real-geometry
# 7610-tensor header (and the real checkpoint's header bytes when present) through a recording kit, and -- when
# r4dx-convert is built -- the exe on a tiny synthetic lfm2_moe checkpoint (per-expert tensors, F32 expert_bias, flat
# config, single-file and sharded): exact tensor set / shapes / bytes, w4a16, --layers, every refusal. CPU-only;
# writes a few MB under %TEMP% and removes them.
add_executable(convert_lfm2_layout test_lfm2_layout.cpp)
target_link_libraries(convert_lfm2_layout PRIVATE r4dx_convert_lfm2)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_lfm2_layout PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_lfm2_layout r4dx-convert)
endif()
add_test(NAME convert_lfm2_layout COMMAND convert_lfm2_layout)

# mxfp8 (docs/inkling2-plan.md 4.1): the e4m3 / E8M0 codec, RNE ties, saturation, scale edges, the packers' byte layout, the
# raw-copy rule for checkpoint MXFP8 groups, LayoutSetId / plan plumbing. CPU only, no data files.
add_executable(convert_mxfp8_format test_mxfp8_format.cpp)
target_link_libraries(convert_mxfp8_format PRIVATE r4dx_convert)
add_test(NAME convert_mxfp8_format COMMAND convert_mxfp8_format)

# inkling2 expert decoding (src/convert/include/r4dx_convert/inkling2_expert_codec.hpp): NVFP4 / MXFP8 -> f32 and the w13
# gate/up de-interleave against goldens from transformers' Inkling2LoopDequantizeExperts + Interleave
# (tools/convert_ref/make_inkling2_expert_golden.py -> tests/convert/data/inkling2_expert_golden.json). CPU only.
add_executable(convert_inkling2_expert_codec test_inkling2_expert_codec.cpp)
target_link_libraries(convert_inkling2_expert_codec PRIVATE r4dx_convert)
target_compile_definitions(convert_inkling2_expert_codec PRIVATE R4DX_CONVERT_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_test(NAME convert_inkling2_expert_codec COMMAND convert_inkling2_expert_codec)

# inkling2_loop converter branch (src/convert/inkling2_layout.{hpp,cpp}): the layout over the REAL 1244-tensor header
# (tests/convert/data/inkling2_real_header.tsv + the real config.json) through a recording kit, and -- when r4dx-convert is
# built -- the exe on the tiny synthetic checkpoint (tests/convert/data/inkling2_tiny, tools/convert_ref/make_tiny_inkling2.py):
# exact tensor set / shapes / bytes, the bit-exact MXFP8 expert copy, NVFP4 -> mxfp8, bf16, --keep-bf16, the coverage audit,
# every refusal. CPU-only; writes a few MB under %TEMP% and removes them.
add_executable(convert_inkling2_layout test_inkling2_layout.cpp)
target_link_libraries(convert_inkling2_layout PRIVATE r4dx_convert_inkling2)
target_compile_definitions(convert_inkling2_layout PRIVATE R4DX_CONVERT_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
if(TARGET r4dx-convert)
  target_compile_definitions(convert_inkling2_layout PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_inkling2_layout r4dx-convert)
endif()
add_test(NAME convert_inkling2_layout COMMAND convert_inkling2_layout)

# Llama converter branch (src/convert/llama_layout.{hpp,cpp}, docs/nanbeige-plan.md N1-4): the layout over the
# real-geometry 471-tensor header (and the real Nanbeige4.3-33B header bytes when present) through a recording kit,
# and -- when r4dx-convert is built -- the exe on a tiny synthetic llama checkpoint (flat config without layer_types,
# untied head, single-file and sharded): exact tensor set / shapes / bytes, w8a16 bytes, w4a16, --layers, every
# refusal. CPU-only; writes a few tens of MB under %TEMP% and removes them.
add_executable(convert_llama_layout test_llama_layout.cpp)
target_link_libraries(convert_llama_layout PRIVATE r4dx_convert_llama)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_llama_layout PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_llama_layout r4dx-convert)
endif()
add_test(NAME convert_llama_layout COMMAND convert_llama_layout)

# Glimmer converter branch (src/convert/glimmer_layout.{hpp,cpp}, docs/glimmer-plan.md G1-4): the layout over the
# tiny 4-layer geometry through a recording Kit, and -- when r4dx-convert is built -- the exe on a tiny synthetic
# glimmer checkpoint (nested text_config, 3:1 rhythm, gate + 4 norms): exact tensor set / shapes, w8a16, --layers,
# the header metadata, every refusal. CPU-only.
add_executable(convert_glimmer_layout test_glimmer_layout.cpp)
target_link_libraries(convert_glimmer_layout PRIVATE r4dx_convert_glimmer)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_glimmer_layout PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_glimmer_layout r4dx-convert)
endif()
add_test(NAME convert_glimmer_layout COMMAND convert_glimmer_layout)

# --trellis-from on lfm2_moe (docs/lfm2-plan.md L3-2): tiny per-expert checkpoint + synthetic oracle directories, all in C++
# (no Python, no GPU). SKIPs (77) without r4dx-convert.
add_executable(convert_lfm2_trellis test_lfm2_trellis.cpp)
target_link_libraries(convert_lfm2_trellis PRIVATE r4dx_convert)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_lfm2_trellis PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_lfm2_trellis r4dx-convert)
endif()
add_test(NAME convert_lfm2_trellis COMMAND convert_lfm2_trellis)
set_tests_properties(convert_lfm2_trellis PROPERTIES SKIP_RETURN_CODE 77)

add_executable(convert_rotation test_rotation.cpp)
target_link_libraries(convert_rotation PRIVATE r4dx_convert)
target_compile_definitions(convert_rotation PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME convert_rotation COMMAND convert_rotation)

# The weightless rms Hessian path for rotated in-projections (docs/quant2.md 3.2; rotation.hpp's
# TransformHessianRmsQ, hessian.json "rms_keys"): Q^T H Q against the dense closed-form Q at the
# miniature and production sizes, a dead norm channel ((1 + w) == 0: the division path refuses, the
# rms path matches a direct capture on rms(x) Q), HessianStore's rms_keys parsing and refusals, and
# -- when r4dx-convert is built -- the exe on a synthetic 2-layer checkpoint: unrotated output
# byte-identical to the pre-rms build (pinned digest) whether or not rms_keys exist, q2ab refused
# during planning without them, and with them the recorded ldlq_rms_linears and w4a16 bytes equal to
# fold -> Q^T H_rms Q -> LDLQ. CPU-only; writes ~250 MB under %TEMP% and removes it.
add_executable(convert_rms_hessian test_rms_hessian.cpp)
target_link_libraries(convert_rms_hessian PRIVATE r4dx_convert)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_rms_hessian PRIVATE
    R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_rms_hessian r4dx-convert)
endif()
add_test(NAME convert_rms_hessian COMMAND convert_rms_hessian)

# --record-reuse-guard / --reuse-tensors-from (docs/quant2.md 5.2; reuse_guard.hpp): the library
# pieces (file hashing, the guard diff, ContainerWriter's chunked write and header patch) and -- when
# r4dx-convert is built -- the exe on a synthetic 2-shard checkpoint: a reuse run with one group rule
# from a no-rule baseline is byte-identical to the full run with that rule (header modulo
# reused_from), the reverse too, with the Q3 sweep's recipe and with --rotate q2ab --ldlq; so is a
# reuse whose --keep-bf16 differs (a keep added, removed, together with a rule, and on the rotated
# LDLQ fixture); every guard field (real flags, input files, checkpoint files, the binary, and each
# recorded leaf mutated in a copy of the baseline) and every inconsistent baseline is refused before
# an output exists.
# CPU-only; writes ~450 MB under %TEMP% and removes it.
add_executable(convert_reuse test_reuse.cpp)
target_link_libraries(convert_reuse PRIVATE r4dx_convert)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_reuse PRIVATE
    R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_reuse r4dx-convert)
endif()
add_test(NAME convert_reuse COMMAND convert_reuse)

# --trellis-from (docs/trellis-kernel.md sections 2-3 and 6; trellis_import.hpp): the pair grid, the
# mul1 codebook and ring tables, the trellis LayoutSet -- always; then, on the synthetic 2-layer
# checkpoint and oracle directories tools/reference/trellis_import_golden.py writes into
# tools/reference/golden_out/trellis_import (gitignored): the decode and the regrid against the
# Python references byte for byte and -- when r4dx-convert is built -- the exe in both manifest
# forms, its metadata and reconstruction check, the non-trellis tensors against a plain conversion,
# and every refusal. Exits 77 (SKIPPED) without the fixture. Keeps the two converted containers in trellis_import/ of this build directory
# (tiny_k4.r4dx, tiny_mix.r4dx) for the runtime's tests: a test that loads them declares
# FIXTURES_REQUIRED trellis_tiny. Reads src/model/model_config.h (header-only) to check them against
# the runtime's own config parse and TP = 2 rules. CPU-only; ~60 MB under %TEMP%, removed.
add_executable(convert_trellis_import test_trellis_import.cpp)
target_link_libraries(convert_trellis_import PRIVATE r4dx_convert)
target_include_directories(convert_trellis_import PRIVATE ${CMAKE_SOURCE_DIR}/src/model)
target_compile_definitions(convert_trellis_import PRIVATE
  R4DX_TRELLIS_TINY_DIR="${CMAKE_CURRENT_BINARY_DIR}/trellis_import")
if(TARGET r4dx-convert)
  target_compile_definitions(convert_trellis_import PRIVATE
    R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_trellis_import r4dx-convert)
endif()
add_test(NAME convert_trellis_import COMMAND convert_trellis_import)
set_tests_properties(convert_trellis_import PROPERTIES SKIP_RETURN_CODE 77
  FIXTURES_SETUP trellis_tiny)

add_executable(convert_kernel_decode test_kernel_decode.cpp)
target_link_libraries(convert_kernel_decode PRIVATE r4dx_convert)
add_test(NAME convert_kernel_decode COMMAND convert_kernel_decode)

# --kv-calib (task item 2): r4dx_convert::ResolveKvDescale's amax/448.0 convention, missing-layer/
# missing-key/wrong-length fallback-to-1.0 warning paths, and the calib_applicable=false silent path.
add_executable(convert_kv_calib test_kv_calib.cpp)
target_link_libraries(convert_kv_calib PRIVATE r4dx_convert)
add_test(NAME convert_kv_calib COMMAND convert_kv_calib)

# ShardedModel single-file fallback (docs/gemma4-plan.md M1-3): no index + one model.safetensors opens
# it; the index still wins; neither throws. Writes its own tiny safetensors into a temp dir. CPU-only.
add_executable(convert_sharded_single_file test_sharded_single_file.cpp)
target_link_libraries(convert_sharded_single_file PRIVATE r4dx_convert)
add_test(NAME convert_sharded_single_file COMMAND convert_sharded_single_file)

# SafetensorsReader hardening (safetensors_reader.hpp): a header length / data_offsets end near 2^64 and a negative shape
# dimension are refused with runtime_error (no wrap-around, no read off the mapping), and a throwing open releases its
# handles. Writes tiny hand-built shards into a temp dir. CPU-only.
add_executable(convert_safetensors_reader test_safetensors_reader.cpp)
target_link_libraries(convert_safetensors_reader PRIVATE r4dx_convert)
add_test(NAME convert_safetensors_reader COMMAND convert_safetensors_reader)

# bf16 linear-weight layout (task item 2: --layouts bf16 for all linear weights): plain row-major
# on-disk bytes, no WMMA-fragment permutation, plan/emit byte-size agreement.
add_executable(convert_bf16_layout test_bf16_layout.cpp)
target_link_libraries(convert_bf16_layout PRIVATE r4dx_convert)
add_test(NAME convert_bf16_layout COMMAND convert_bf16_layout)

# --keep-bf16 (Milestone 11, docs/validation.md "Milestone 11 / sensitivity"): regex selection over
# container base names, "matched nothing is a warning not an error", the byte accounting against
# what ContainerWriter really plans, and that a kept linear emits ONLY <base>.bf16.w. CPU-only.
add_executable(convert_keep_bf16 test_keep_bf16.cpp)
target_link_libraries(convert_keep_bf16 PRIVATE r4dx_convert)
add_test(NAME convert_keep_bf16 COMMAND convert_keep_bf16)

# --w4a16-group-rule (docs/quant2.md section 5, Q3; w4a16_groups.hpp): rule parsing and first-match
# selection over real base names, planning checks (K % g, K % 64, N % 16, the bf16-companion guard),
# byte accounting at mixed groups (LinearLayoutBytes, --keep-bf16's extra bytes), the renamed
# `.w4a16.wsz.g<g>` tensor and its bytes, LDLQ at g32/g64 through EmitLinearLayouts, and -- when
# r4dx-convert is built -- the exe's --selftest: byte-identical to pre-Q3 without rules, the
# __metadata__ map and run record with them, and the refusals. CPU-only (the exe only asks r4d_core
# which groups it instantiates).
add_executable(convert_w4a16_groups test_w4a16_groups.cpp)
target_link_libraries(convert_w4a16_groups PRIVATE r4dx_convert)
target_compile_definitions(convert_w4a16_groups PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
if(TARGET r4dx-convert)
  target_compile_definitions(convert_w4a16_groups PRIVATE
    R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_w4a16_groups r4dx-convert)
endif()
add_test(NAME convert_w4a16_groups COMMAND convert_w4a16_groups)

# w4a4 (quant_w4a4.hpp): the asymmetric per-(row,128) grid, the iu4 K=32 fragment
# nibble map (stored nibble = q ^ 8), the wsz f16(scale)|f16(zp-8)<<16 encoding in (t,g,r)
# order, layout-set ids, byte accounting, emission, LDLQ at group 128, the refusals, and -- when
# r4dx-convert is built -- the exe's --selftest --layouts w4a4 on the fixture. CPU-only.
add_executable(convert_w4a4 test_w4a4.cpp)
target_link_libraries(convert_w4a4 PRIVATE r4dx_convert)
target_compile_definitions(convert_w4a4 PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
if(TARGET r4dx-convert)
  target_compile_definitions(convert_w4a4 PRIVATE
    R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_w4a4 r4dx-convert)
endif()
add_test(NAME convert_w4a4 COMMAND convert_w4a4)

# w8a16 (docs/w8a16.md; quant_int8.hpp, linear_layouts.hpp): the symmetric-int8 quantizer and the
# kernel-order packer byte-exact against tools/convert_ref/w8_ref.py fixtures (G 64 / 128), the RTN
# error bounds on Gaussian / dead / tiny-amax rows, the CPU reference dequant (DequantW8a16).
add_executable(convert_quant_int8 test_quant_int8.cpp)
target_link_libraries(convert_quant_int8 PRIVATE r4dx_convert)
target_compile_definitions(convert_quant_int8 PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME convert_quant_int8 COMMAND convert_quant_int8)

# w8a16 layout plumbing: PlanLinearLayouts / LinearLayoutBytes / LayoutSetId, the shape refusals, keep-bf16
# accounting and -- when r4dx-convert is built -- the exe's --selftest --layouts w8a16 (bytes, metadata
# block, refusals). CPU-only.
add_executable(convert_w8a16_layout test_w8a16_layout.cpp)
target_link_libraries(convert_w8a16_layout PRIVATE r4dx_convert)
target_compile_definitions(convert_w8a16_layout PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
if(TARGET r4dx-convert)
  target_compile_definitions(convert_w8a16_layout PRIVATE
    R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_w8a16_layout r4dx-convert)
endif()
add_test(NAME convert_w8a16_layout COMMAND convert_w8a16_layout)

# DFlash2 task A1 item 1: minimal GGUF v3 reader (metadata KV of every type incl. arrays/strings,
# tensor directory, F32/F16/BF16/Q8_0 dequant) against tests/convert/fixtures/tiny.gguf (generated
# by tools/convert_ref/make_tiny_gguf.py, no gguf-py dependency either side).
add_executable(convert_gguf_reader test_gguf_reader.cpp)
target_link_libraries(convert_gguf_reader PRIVATE r4dx_convert)
target_compile_definitions(convert_gguf_reader PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME convert_gguf_reader COMMAND convert_gguf_reader)

# DFlash2 task A1 item 6: DFlash2 draft container metadata + tensor directory round-trip on the
# 2-layer/64-dim/512-vocab miniature GGUF (tests/convert/fixtures/dflash_mini.gguf), plus the
# linear-weight orientation test.
add_executable(convert_dflash_container test_dflash_container.cpp)
target_link_libraries(convert_dflash_container PRIVATE r4dx_convert)
target_compile_definitions(convert_dflash_container PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
add_test(NAME convert_dflash_container COMMAND convert_dflash_container)

# --dflash-hf (docs/gemma4-plan.md D-3): HF DFlash v1 -> dflash2 container with the synthesized identity conv and zero selector,
# on a generated tiny z-lab-shaped checkpoint: tensor mapping, metadata (offset, softcap, embed scale), both layouts, refusals. CPU-only.
add_executable(convert_dflash_hf test_dflash_hf.cpp)
target_link_libraries(convert_dflash_hf PRIVATE r4dx_convert)
add_test(NAME convert_dflash_hf COMMAND convert_dflash_hf)

# qwen4_moe converter branch (docs/qwen4moe-plan.md 4.11 item 3, task M1-2). All CPU-only.
#  convert_qwen4moe_layout: src/convert/qwen4moe_layout.cpp over the real 48-layer / 512-expert geometry through a
#    recording kit (names, roles, coverage audit, per-(layer, class) KB rule, n-gram sidecar header), no weights.
#  convert_qwen4moe_awq: the virtual AWQ source (src/convert/awq_source.cpp): DequantRows vs an independent model,
#    the ShardedModel overlay (threads), refusals, and bit-equality with tools/reference/qwen4moe/awq_dequant.py on
#    the fixtures tools/reference/qwen4moe/convert_fixtures.py writes (awq-mini, real-spot; SKIP lines without them).
#  convert_qwen4moe_fixtures: r4dx-convert on the awq-mini fixture and on E:/models/r4dx/tiny-q4moe (bf16, w4a16 and the
#    trellis oracles convert_fixtures.py tiny-trellis writes): tensor names / shapes / dtypes against the plan and
#    bf16 contents against the HF tensors; exits 77 (SKIPPED) without the fixtures.
add_executable(convert_qwen4moe_layout test_convert_qwen4moe_layout.cpp)
target_link_libraries(convert_qwen4moe_layout PRIVATE r4dx_convert_qwen4moe)
add_test(NAME convert_qwen4moe_layout COMMAND convert_qwen4moe_layout)

add_executable(convert_qwen4moe_awq test_convert_qwen4moe_awq.cpp)
target_link_libraries(convert_qwen4moe_awq PRIVATE r4dx_convert_qwen4moe)
add_test(NAME convert_qwen4moe_awq COMMAND convert_qwen4moe_awq)

add_executable(convert_qwen4moe_fixtures test_convert_qwen4moe_fixtures.cpp)
target_link_libraries(convert_qwen4moe_fixtures PRIVATE r4dx_convert_qwen4moe)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_qwen4moe_fixtures PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_qwen4moe_fixtures r4dx-convert)
endif()
add_test(NAME convert_qwen4moe_fixtures COMMAND convert_qwen4moe_fixtures)
set_tests_properties(convert_qwen4moe_fixtures PROPERTIES SKIP_RETURN_CODE 77)

# convert_qwen4moe_gguf: the GGUF source (--gguf-source) against the HF bf16 tensors on disk (skips 77 without them).
add_executable(convert_qwen4moe_gguf test_convert_qwen4moe_gguf.cpp)
target_link_libraries(convert_qwen4moe_gguf PRIVATE r4dx_convert_qwen4moe)
add_test(NAME convert_qwen4moe_gguf COMMAND convert_qwen4moe_gguf)
set_tests_properties(convert_qwen4moe_gguf PROPERTIES SKIP_RETURN_CODE 77)

add_executable(convert_qwen4moe test_convert_qwen4moe.cpp)
target_link_libraries(convert_qwen4moe PRIVATE r4dx_convert_qwen4moe)
if(TARGET r4dx-convert)
  target_compile_definitions(convert_qwen4moe PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(convert_qwen4moe r4dx-convert)
endif()
add_test(NAME convert_qwen4moe COMMAND convert_qwen4moe)

add_executable(test_gguf_iq_dequant test_gguf_iq_dequant.cpp)
target_link_libraries(test_gguf_iq_dequant PRIVATE r4dx_convert)
add_test(NAME test_gguf_iq_dequant COMMAND test_gguf_iq_dequant)

add_executable(test_nemochonk_gguf test_nemochonk_gguf.cpp)
target_link_libraries(test_nemochonk_gguf PRIVATE r4dx_convert)
if(TARGET r4dx-convert)
  target_compile_definitions(test_nemochonk_gguf PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_nemochonk_gguf r4dx-convert)
endif()
add_test(NAME test_nemochonk_gguf COMMAND test_nemochonk_gguf)
set_tests_properties(test_nemochonk_gguf PROPERTIES SKIP_RETURN_CODE 77)

add_executable(tool_repack_w8_to_w4 tool_repack_w8_to_w4.cpp)
target_link_libraries(tool_repack_w8_to_w4 PRIVATE r4dx_convert)
