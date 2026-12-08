# tests/model/qwen4moe: one executable + one ctest per file, registered explicitly below (like the other tests/ CMake files).
#   q4moe_add_test(<name> KERNELS)  links r4dx_model_qwen4moe_kernels only (kernels, host helpers; no Container/Model)
#   q4moe_add_test(<name> MODEL)    links r4dx_model (Container / Model / TextModel of the arch)
#   GPU                             adds the label q4moe_gpu
#   SINGLE_DEVICE                   runs on device 1 (HIP_VISIBLE_DEVICES=1; the test may still pick devices itself)
#   TWO_DEVICES                     removes HIP_VISIBLE_DEVICES from the test's environment: both cards visible
# Every test gets the label q4moe and SKIP_RETURN_CODE 77 (a missing fixture / device is a SKIP, never a PASS).
# Fixtures are found through env vars the test documents; tests never download.

function(q4moe_add_test name kind)
  cmake_parse_arguments(ARG "GPU;SINGLE_DEVICE;TWO_DEVICES" "" "" ${ARGN})
  add_executable(${name} "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp")
  if(kind STREQUAL "MODEL")
    target_link_libraries(${name} PRIVATE r4dx_model r4dx_model_qwen4moe_kernels r4dx_core r4d_core)
  else()
    target_link_libraries(${name} PRIVATE r4dx_model_qwen4moe_kernels r4dx_core r4d_core)
  endif()
  target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../kernels")
  add_test(NAME ${name} COMMAND ${name})
  set(labels q4moe)
  if(ARG_GPU)
    list(APPEND labels q4moe_gpu)
  endif()
  set_tests_properties(${name} PROPERTIES LABELS "${labels}" SKIP_RETURN_CODE 77)
  if(ARG_SINGLE_DEVICE)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
  elseif(ARG_TWO_DEVICES)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT_MODIFICATION "HIP_VISIBLE_DEVICES=unset:")
  endif()
endfunction()

# CPU-only: the n-gram sidecar reader.
# test_q4moe_tp_shard (docs/qwen4moe-tp.md P0): Qwen4MoeConfig::Shard, tp::RuleFor's qwen4_moe table, and every tensor of
# the converted container classified with legal rank byte plans. CPU only (a missing config / container is a SKIP).
add_executable(test_q4moe_tp_shard test_q4moe_tp_shard.cpp)
target_link_libraries(test_q4moe_tp_shard PRIVATE r4dx_tp_shard r4dx_convert r4dx_core)
add_test(NAME test_q4moe_tp_shard COMMAND test_q4moe_tp_shard)
set_tests_properties(test_q4moe_tp_shard PROPERTIES LABELS "q4moe" ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")

q4moe_add_test(test_ngram_ids KERNELS)
q4moe_add_test(test_ngram_reader KERNELS)

# Kernel tests on fixtures / random data (single device).
q4moe_add_test(test_gpu_gdn_sigmoid KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_fuse_decode KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_hc KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_moe_block KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_moe_route KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_ple KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_qsa KERNELS GPU SINGLE_DEVICE)
# test_gpu_qsa checks exact equality with the fp32 reference (selected sets, ties included): pin the scalar attention and
# scoring kernels, which are no longer the default (R4DX_Q4_QSA_WMMA / R4DX_Q4_QSA_SCORE_WMMA default to 1).
set_tests_properties(test_gpu_qsa PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1;R4DX_Q4_QSA_WMMA=0;R4DX_Q4_QSA_SCORE_WMMA=0")
q4moe_add_test(test_gpu_trellis_kb3 KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_w4a16_k640 KERNELS GPU SINGLE_DEVICE)

# Model tests (single device).
q4moe_add_test(test_model_q4moe_gdn MODEL GPU SINGLE_DEVICE)
q4moe_add_test(test_model_q4moe_layers MODEL GPU SINGLE_DEVICE)
q4moe_add_test(test_model_q4moe_loader MODEL GPU SINGLE_DEVICE)
q4moe_add_test(test_model_q4moe_moe_grouped MODEL GPU SINGLE_DEVICE)
q4moe_add_test(test_model_q4moe_state MODEL GPU SINGLE_DEVICE)
q4moe_add_test(test_model_q4moe_textmodel MODEL GPU SINGLE_DEVICE)
q4moe_add_test(test_model_q4moe_tiny MODEL GPU SINGLE_DEVICE)

# The two-card split: stage 0 / stage 1 on ordinals 0 / 1, so both cards must be visible (with one it exits 77).
q4moe_add_test(test_model_q4moe_split MODEL GPU TWO_DEVICES)
q4moe_add_test(test_q4moe_grouped_synth MODEL GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_q4moe MODEL GPU SINGLE_DEVICE)
target_sources(test_gpu_q4moe PRIVATE test_q4moe_e2e.cpp)

# TP=1 vs TP=2 layer-by-layer capture and logit parity tool (not a ctest: runs full container on GPU).
add_executable(tool_q4moe_tp_parity tool_q4moe_tp_parity.cpp)
target_include_directories(tool_q4moe_tp_parity PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(tool_q4moe_tp_parity PRIVATE r4dx_model r4dx_model_qwen4moe_kernels r4dx_core r4d_core)

# Long-context (default 128k) prefill benchmark: per-segment prefill rate vs context depth, TTFT, decode at full context.
add_executable(tool_q4moe_prefill_bench tool_q4moe_prefill_bench.cpp)
target_include_directories(tool_q4moe_prefill_bench PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(tool_q4moe_prefill_bench PRIVATE r4dx_model r4dx_core r4d_core)

# NgramReader on the sidecar alone (no GPU): per-batch latency of random-row reads.
add_executable(tool_ngram_read_bench tool_ngram_read_bench.cpp)
target_link_libraries(tool_ngram_read_bench PRIVATE r4dx_model_qwen4moe_kernels r4dx_core r4d_core)
q4moe_add_test(test_gpu_hc_prefill KERNELS GPU SINGLE_DEVICE)

add_executable(tool_q4moe_gemm_sweep tool_q4moe_gemm_sweep.cpp)
target_include_directories(tool_q4moe_gemm_sweep PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(tool_q4moe_gemm_sweep PRIVATE r4dx_model r4dx_core r4d_core)

# Decode-size HyperConn::Prep, bf16 vs MXFP8 down / up weights, over 80 distinct weight sets (not a ctest).
add_executable(tool_q4moe_hc_decode_bench tool_q4moe_hc_decode_bench.cpp)
target_include_directories(tool_q4moe_hc_decode_bench PRIVATE ${CMAKE_SOURCE_DIR}/src/convert/include)
target_link_libraries(tool_q4moe_hc_decode_bench PRIVATE r4dx_model r4dx_model_qwen4moe_kernels r4dx_core r4d_core)
add_executable(tool_q4moe_hc_prefill_bench tool_q4moe_hc_prefill_bench.cpp)
target_link_libraries(tool_q4moe_hc_prefill_bench PRIVATE r4dx_model_qwen4moe_kernels r4dx_core r4d_core)

q4moe_add_test(test_gpu_w4a16_wide MODEL GPU SINGLE_DEVICE)

q4moe_add_test(test_gpu_qsa_wmma KERNELS GPU SINGLE_DEVICE)
q4moe_add_test(test_gpu_qsa_select KERNELS GPU SINGLE_DEVICE)

# DFlash2 on the real Qwen4-35B-A3B container (docs/qwen4moe-dflash.md): plain vs DFlash2 greedy, lossless check, acceptance sweep over
# k / p_min (not a ctest: needs the real containers and the GPU(s); the tap mode comes from R4DX_Q4_DFLASH_TAP).
add_executable(tool_q4moe_dflash tool_q4moe_dflash.cpp)
target_include_directories(tool_q4moe_dflash PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(tool_q4moe_dflash PRIVATE r4dx_model r4dx_tokenizer r4dx_core r4d_core)

# Qwen4-35B vision vs HF goldens (tools/reference/qwen4moe/vision_golden_q4.py): preprocessing, video, mrope ids, tower.
add_executable(test_q4moe_vision test_q4moe_vision.cpp)
target_include_directories(test_q4moe_vision PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(test_q4moe_vision PRIVATE r4dx_model r4dx_core r4d_core)


# Batched decode (docs/qwen4moe-batch.md): TextModel::BatchImport / DecodeBatch vs each sequence alone, real container, 3 slots.
# `test_q4moe_batch_decode` = TP1 (device 1); the _tp2 variant runs Qwen4MoeTpModel on both cards. Written, NOT run by its author.
q4moe_add_test(test_q4moe_batch_decode MODEL GPU SINGLE_DEVICE)
add_test(NAME test_q4moe_batch_decode_tp2 COMMAND test_q4moe_batch_decode --tp 2)
set_tests_properties(test_q4moe_batch_decode_tp2 PROPERTIES LABELS "q4moe;q4moe_gpu" SKIP_RETURN_CODE 77 TIMEOUT 3600
                     ENVIRONMENT_MODIFICATION "HIP_VISIBLE_DEVICES=unset:")
set_tests_properties(test_q4moe_batch_decode PROPERTIES TIMEOUT 3600)
