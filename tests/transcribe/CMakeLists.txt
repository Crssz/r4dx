# tests/transcribe/: CPU-only host tests + gfx1201 MOSS HIP kernel tests.

# 1. Host tests (mel frontend, chunker, parser/stitcher, exporters, CLI args, WAV round-trip)
add_executable(test_transcribe_host test_transcribe_host.cpp)
target_include_directories(test_transcribe_host PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(test_transcribe_host PRIVATE r4dx_transcribe_host)
add_test(NAME test_transcribe_host COMMAND test_transcribe_host)

# 2. GPU kernel tests (WMMA BF16 GEMM, im2col, Whisper attn, causal GQA, LM head, freq penalty)
add_executable(test_moss_kernels test_moss_kernels.cpp)
target_include_directories(test_moss_kernels PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(test_moss_kernels PRIVATE r4dx_transcribe_gpu)
add_test(NAME test_moss_kernels COMMAND test_moss_kernels)
set_tests_properties(test_moss_kernels PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")
