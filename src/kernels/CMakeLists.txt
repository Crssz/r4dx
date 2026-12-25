# src/kernels: r4dx-owned HIP kernels (rmsnorm, residual add, rope, silu_mul, fp8 activation
# quant, kv cache paging writes -- docs/architecture.md "Own kernels"; the tensor-parallel
# all-reduce -- docs/tp.md 6.3.1, the second hipcc object below; the quant2 residual rotation --
# docs/quant2.md sections 3-4, the third; the trellis input transform -- docs/trellis-kernel.md
# 4.8, the fourth), plus the host-only
# embedding-gather and CPU-sampler headers (no device code, so no hipcc step for those).
#
# The kernels themselves are real __global__ device code, so -- like third_party/libr4d's
# r4d_core -- they cannot go through CMake's HIP language (it fights clang-cl on this toolchain;
# see docs/build-windows.md) and instead go through hipcc.exe via add_custom_command, the same
# recipe third_party/CMakeLists.txt uses, reusing the R4D_ROCM_ROOT / R4D_GFX_ARCH cache
# variables it defines (both CACHE, so already set by the time this subdirectory runs -- the root
# CMakeLists.txt add_subdirectory(third_party)'s before add_subdirectory(src/kernels)).

set(R4DX_HIPCC "${R4D_HIPCC}")
set(R4DX_ROCM_BIN "${R4D_ROCM_BIN}")
set(R4DX_ROCM_LLVM_BIN "${R4D_ROCM_LLVM_BIN}")
set(R4DX_DEVICE_LIB_PATH "${R4D_DEVICE_LIB_PATH}")

if(NOT EXISTS "${R4DX_HIPCC}")
  message(FATAL_ERROR "hipcc not found at ${R4DX_HIPCC}; set -DR4D_ROCM_ROOT=<path to ROCm SDK>")
endif()

set(R4DX_KERNELS_FLAGS
  -O3 -std=c++17 --offload-arch=${R4D_GFX_ARCH}
  -Wno-unused-result -ffp-contract=off
  --rocm-path=${R4D_ROCM_ROOT}
  -DNDEBUG
  ${R4D_HIPCC_PLATFORM_FLAGS}
  -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
  -I "${CMAKE_CURRENT_SOURCE_DIR}/../core/include"
  # third_party/libr4d/r4d.h: r4dx_dflash_conv_bf16 is a thin address-arithmetic wrapper over
  # r4d_dflash_conv_t2_g16_bf16 (docs/dflash2.md "Kernels"), so this TU needs that declaration.
  -I "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d"
)
if(EXISTS "${R4DX_DEVICE_LIB_PATH}")
  list(APPEND R4DX_KERNELS_FLAGS --rocm-device-lib-path=${R4DX_DEVICE_LIB_PATH})
endif()

set(R4DX_KERNELS_OBJ_DIR "${CMAKE_CURRENT_BINARY_DIR}/objs")
file(MAKE_DIRECTORY "${R4DX_KERNELS_OBJ_DIR}")
set(R4DX_KERNELS_HIPCC_PATH "${R4DX_ROCM_BIN}${R4D_PATH_SEP}${R4DX_ROCM_LLVM_BIN}${R4D_PATH_SEP}$ENV{PATH}")

set(R4DX_KERNELS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/r4dx_kernels.hip")
set(R4DX_KERNELS_OBJ "${R4DX_KERNELS_OBJ_DIR}/r4dx_kernels${R4D_OBJ_EXT}")

add_custom_command(
  OUTPUT "${R4DX_KERNELS_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_KERNELS_SRC}" -o "${R4DX_KERNELS_OBJ}"
  DEPENDS "${R4DX_KERNELS_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/hadamard_device.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/dtype.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/decode_legacy.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) r4dx_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_KERNELS_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# ---- quant2 residual rotation (docs/quant2.md section 3-4) ---------------------------------------
# rotate_residual.hip: Q / Q^T on the residual stream and the in-place blockwise Hadamard
# (include/r4dx/kernels/rotate_residual.h). Same flags as r4dx_kernels.hip; shares
# hadamard_device.h's butterfly with it (r4dx_silu_mul_hadamard_bf16) and with
# src/model/attention's attn_kernels.hip.
set(R4DX_ROTATE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/rotate_residual.hip")
set(R4DX_ROTATE_OBJ "${R4DX_KERNELS_OBJ_DIR}/rotate_residual${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_ROTATE_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_ROTATE_SRC}" -o "${R4DX_ROTATE_OBJ}"
  DEPENDS "${R4DX_ROTATE_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/rotate_residual.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/hadamard_device.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
  COMMENT "hipcc (${R4D_GFX_ARCH}) rotate_residual.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_ROTATE_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# ---- trellis input transform (docs/trellis-kernel.md 4.8) ----------------------------------------
# trellis_transform.hip: r4dx_trellis_input_bf16 (x * suh -> FWHT-128 -> f16, the A of libr4d's
# r4d_gemm_trellis_nt_m64), its fused producers (M5: r4dx_silu_mul_trellis_bf16,
# r4dx_attn_gate_mul_trellis_bf16) and its FWHT diagnostic (declared in kernels.h). Same flags as
# r4dx_kernels.hip (WGP mode; -ffp-contract=off keeps x * suh a separate rounding ahead of the first
# butterfly). The butterfly is libr4d's r4d_fwht128.h (found through the libr4d -I above), shared
# with the GEMM's output transform; hadamard_device.h's FwhtLds is the diagnostic's other side.
set(R4DX_TRELLIS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/trellis_transform.hip")
set(R4DX_TRELLIS_OBJ "${R4DX_KERNELS_OBJ_DIR}/trellis_transform${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_TRELLIS_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_TRELLIS_SRC}" -o "${R4DX_TRELLIS_OBJ}"
  DEPENDS "${R4DX_TRELLIS_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/lfm2_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/gemma_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/gemma_device.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/hadamard_device.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/dtype.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_fwht128.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_gdn_wmma.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_trellis_dq.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_trellis_i8_fused.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_trellis_i8_layout.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) trellis_transform.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_TRELLIS_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# ---- Gemma 4 device pieces (docs/gemma4-plan.md 3.4 / 3.5, task M1-15) ----------------------------
# gemma_kernels.hip: proportional rope, weightless rmsnorm, GeGLU (+ wide), the scaled embedding
# gather and the fused sandwich post-norm + residual (include/r4dx/kernels/gemma_kernels.h). Same
# flags as r4dx_kernels.hip. (The GeGLU trellis producer lives in trellis_transform.hip, beside its
# silu twin.)
set(R4DX_GEMMA_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/gemma_kernels.hip")
set(R4DX_GEMMA_OBJ "${R4DX_KERNELS_OBJ_DIR}/gemma_kernels${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_GEMMA_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_GEMMA_SRC}" -o "${R4DX_GEMMA_OBJ}"
  DEPENDS "${R4DX_GEMMA_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/gemma_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/gemma_device.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
  COMMENT "hipcc (${R4D_GFX_ARCH}) gemma_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_GEMMA_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# ---- LFM2 device pieces (docs/lfm2-plan.md 3.3 / 3.5, task L1-6) ---------------------------------------
# lfm2_kernels.hip: fused ShortConv + state update, the fp32 sigmoid router, the MoE counting sort /
# gather and the fixed-order fp32 combine (include/r4dx/kernels/lfm2_kernels.h). Same flags as
# r4dx_kernels.hip. Attached to r4dx_kernels with target_sources() below the add_library.
set(R4DX_LFM2_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/lfm2_kernels.hip")
set(R4DX_LFM2_OBJ "${R4DX_KERNELS_OBJ_DIR}/lfm2_kernels${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_LFM2_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_LFM2_SRC}" -o "${R4DX_LFM2_OBJ}"
  DEPENDS "${R4DX_LFM2_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/lfm2_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_gdn_wmma.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) lfm2_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_LFM2_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
# ---- second hipcc object: the tensor-parallel all-reduce (docs/tp.md 6.3.1) ----------------------
# r4dx_tp_kernels.hip is a port of tools/tp_bench's flag(drain 3, acq 0) kernel. It is built with
# EXACTLY r4dx_kernels.hip's flags -- WGP mode, never -mcumode: the drain-3 correctness argument
# rests on the WGP barrier lowering (tools/tp_bench/README.md "drain 3 note").
set(R4DX_TP_KERNELS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/r4dx_tp_kernels.hip")
set(R4DX_TP_KERNELS_OBJ "${R4DX_KERNELS_OBJ_DIR}/r4dx_tp_kernels${R4D_OBJ_EXT}")
set(R4DX_TP_KERNELS_DEPS
  "${R4DX_TP_KERNELS_SRC}"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/tp_kernels.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
)
add_custom_command(
  OUTPUT "${R4DX_TP_KERNELS_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_TP_KERNELS_SRC}" -o "${R4DX_TP_KERNELS_OBJ}"
  DEPENDS ${R4DX_TP_KERNELS_DEPS}
  COMMENT "hipcc (${R4D_GFX_ARCH}) r4dx_tp_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_TP_KERNELS_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# ISA check (docs/tp.md 6.3.5): the same flags plus --cuda-device-only -S, then check_tp_isa.cmake
# fails the build unless the all-reduce kernel is in WGP mode and its flag release store is
# preceded by `global_wb scope:SCOPE_SYS` (after the barrier that follows the push). Built by
# default, and r4dx_kernels depends on it, so nothing links a kernel whose codegen broke the
# protocol's argument.
# The check reads a SEPARATE -S compile, not the linked object: it proves anything only while both
# commands expand exactly ${R4DX_KERNELS_FLAGS}. Never add a device-affecting flag (-mcumode,
# -Xarch_device ..., -mllvm ..., -O*) to only one of the two r4dx_tp_kernels commands; change
# R4DX_KERNELS_FLAGS instead (docs/tp.md Appendix B N43).
set(R4DX_TP_KERNELS_ISA "${R4DX_KERNELS_OBJ_DIR}/r4dx_tp_kernels-${R4D_GFX_ARCH}.s")
set(R4DX_TP_KERNELS_ISA_STAMP "${R4DX_KERNELS_OBJ_DIR}/r4dx_tp_kernels_isa.ok")
string(JOIN " " R4DX_KERNELS_FLAGS_STR ${R4DX_KERNELS_FLAGS})
add_custom_command(
  OUTPUT "${R4DX_TP_KERNELS_ISA}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} --cuda-device-only -S -Wno-unused-command-line-argument
          "${R4DX_TP_KERNELS_SRC}" -o "${R4DX_TP_KERNELS_ISA}"
  DEPENDS ${R4DX_TP_KERNELS_DEPS}
  COMMENT "hipcc -S (${R4D_GFX_ARCH}) r4dx_tp_kernels ISA"
  VERBATIM
)
add_custom_command(
  OUTPUT "${R4DX_TP_KERNELS_ISA_STAMP}"
  COMMAND "${CMAKE_COMMAND}" "-DISA=${R4DX_TP_KERNELS_ISA}" "-DFLAGS=${R4DX_KERNELS_FLAGS_STR}"
          "-DSTAMP=${R4DX_TP_KERNELS_ISA_STAMP}" -P "${CMAKE_CURRENT_SOURCE_DIR}/check_tp_isa.cmake"
  DEPENDS "${R4DX_TP_KERNELS_ISA}" "${CMAKE_CURRENT_SOURCE_DIR}/check_tp_isa.cmake"
  COMMENT "check_tp_isa: r4dx_tp_ar_flag_bf16_kernel codegen"
  VERBATIM
)
add_custom_target(r4dx_tp_kernels_isa ALL DEPENDS "${R4DX_TP_KERNELS_ISA_STAMP}")

add_library(r4dx_kernels STATIC "${R4DX_KERNELS_OBJ}" "${R4DX_TP_KERNELS_OBJ}" "${R4DX_ROTATE_OBJ}"
            "${R4DX_TRELLIS_OBJ}" "${R4DX_GEMMA_OBJ}")
target_sources(r4dx_kernels PRIVATE "${R4DX_LFM2_OBJ}")
set_target_properties(r4dx_kernels PROPERTIES LINKER_LANGUAGE CXX)
add_dependencies(r4dx_kernels r4dx_tp_kernels_isa)
target_include_directories(r4dx_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# r4d_core: r4dx_dflash_conv_bf16 calls r4d_dflash_conv_t2_g16_bf16 (see the -I above). PUBLIC so
# every consumer of r4dx_kernels resolves it without having to know about that dependency edge.
target_link_libraries(r4dx_kernels PUBLIC r4dx_hip_runtime r4d_core)

# ---- repetition penalty on device logits (docs/lfm2-plan.md 5.4) ---------------------------------------
# rep_penalty.hip: r4dx_apply_repetition_penalty_f32 (include/r4dx/kernels/rep_penalty.h). Own hipcc object,
# r4dx_kernels.hip's flags, attached with target_sources so this block does not touch the add_library line.
set(R4DX_REP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/rep_penalty.hip")
set(R4DX_REP_OBJ "${R4DX_KERNELS_OBJ_DIR}/rep_penalty${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_REP_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_REP_SRC}" -o "${R4DX_REP_OBJ}"
  DEPENDS "${R4DX_REP_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/rep_penalty.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
  COMMENT "hipcc (${R4D_GFX_ARCH}) rep_penalty.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_REP_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(r4dx_kernels PRIVATE "${R4DX_REP_OBJ}")

# ---- W8A16 weight-only GEMM (docs/w8a16.md 4) -----------------------------------------------------------
# w8a16_gemm.hip: r4dx_gemm_w8a16_nt_m64 (include/r4dx/kernels/w8a16_gemm.h). Own hipcc object, r4dx_kernels.hip's
# flags (-ffp-contract=off), attached with target_sources; uses libr4d's r4d_gdn_wmma.h through the -I above.
# libr4d itself is untouched.
set(R4DX_W8A16_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/w8a16_gemm.hip")
set(R4DX_W8A16_OBJ "${R4DX_KERNELS_OBJ_DIR}/w8a16_gemm${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_W8A16_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_W8A16_SRC}" -o "${R4DX_W8A16_OBJ}"
  DEPENDS "${R4DX_W8A16_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/w8a16_gemm.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_gdn_wmma.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) w8a16_gemm.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_W8A16_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(r4dx_kernels PRIVATE "${R4DX_W8A16_OBJ}")
# ---- IQR weights (docs/qwen4moe-iqr.md) --------------------------------------------------------------------------
# iqr_gemm.hip: the rot128 activation transform and the computed-trellis (iqrmad) expert GEMV / grouped GEMM
# (include/r4dx/kernels/iqr_gemm.h). Own hipcc object, r4dx_kernels.hip's flags.
set(R4DX_IQR_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/iqr_gemm.hip")
set(R4DX_IQR_OBJ "${R4DX_KERNELS_OBJ_DIR}/iqr_gemm${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_IQR_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_IQR_SRC}" -o "${R4DX_IQR_OBJ}"
  DEPENDS "${R4DX_IQR_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/iqr_gemm.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_gdn_wmma.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) iqr_gemm.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_IQR_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(r4dx_kernels PRIVATE "${R4DX_IQR_OBJ}")
# ---- Inkling2 (docs/inkling2-plan.md 4.1, 5) ------------------------------------------------------------------------
# mxfp8_gemm.hip: r4dx_gemm_mxfp8_nt (include/r4dx/kernels/mxfp8_gemm.h), a copy-adapt of w8a16_gemm.hip for e4m3 weights
# with E8M0 per-32 scales. inkling2_kernels.hip: the Inkling2 device pieces and the bias + sink reference attention
# (include/r4dx/kernels/inkling2_kernels.h; spec: include/r4dx/kernels/inkling2_ref.hpp). Own hipcc objects,
# r4dx_kernels.hip's flags, attached with target_sources (the add_library line is untouched).
set(R4DX_MXFP8_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/mxfp8_gemm.hip")
set(R4DX_MXFP8_OBJ "${R4DX_KERNELS_OBJ_DIR}/mxfp8_gemm${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_MXFP8_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_MXFP8_SRC}" -o "${R4DX_MXFP8_OBJ}"
  DEPENDS "${R4DX_MXFP8_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/mxfp8_gemm.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_gdn_wmma.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) mxfp8_gemm.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_MXFP8_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(r4dx_kernels PRIVATE "${R4DX_MXFP8_OBJ}")

set(R4DX_INKLING2_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2_kernels.hip")
set(R4DX_INKLING2_OBJ "${R4DX_KERNELS_OBJ_DIR}/inkling2_kernels${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_INKLING2_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_INKLING2_SRC}" -o "${R4DX_INKLING2_OBJ}"
  DEPENDS "${R4DX_INKLING2_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/inkling2_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/dtype.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_attn_window.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) inkling2_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_INKLING2_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(r4dx_kernels PRIVATE "${R4DX_INKLING2_OBJ}")

set(R4DX_HYV3_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/hy_v3_kernels.hip")
set(R4DX_HYV3_OBJ "${R4DX_KERNELS_OBJ_DIR}/hy_v3_kernels${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_HYV3_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_HYV3_SRC}" -o "${R4DX_HYV3_OBJ}"
  DEPENDS "${R4DX_HYV3_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/hy_v3_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/dtype.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/libr4d/r4d_gdn_wmma.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) hy_v3_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_HYV3_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(r4dx_kernels PRIVATE "${R4DX_HYV3_OBJ}")

set(R4DX_NEMOCHONK_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk_kernels.hip")
set(R4DX_NEMOCHONK_OBJ "${R4DX_KERNELS_OBJ_DIR}/nemochonk_kernels${R4D_OBJ_EXT}")
add_custom_command(
  OUTPUT "${R4DX_NEMOCHONK_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_KERNELS_HIPCC_PATH}"
          "${R4DX_HIPCC}" ${R4DX_KERNELS_FLAGS} -c "${R4DX_NEMOCHONK_SRC}" -o "${R4DX_NEMOCHONK_OBJ}"
  DEPENDS "${R4DX_NEMOCHONK_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/r4dx/kernels/nemochonk_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/error.hpp"
  COMMENT "hipcc (${R4D_GFX_ARCH}) nemochonk_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_NEMOCHONK_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
target_sources(r4dx_kernels PRIVATE "${R4DX_NEMOCHONK_OBJ}")
