# src/transcribe: Native C++/HIP transcription & speaker-diarization CLI for
# jaykwok/MOSS-Transcribe-Diarize-JA-NSFW (Whisper-Medium + VQAdaptor + Qwen3-0.6B).

# 1. Pure CPU host library (mel frontend, chunker, ffmpeg/WAV audio I/O, parser/exporters, CLI args)
add_library(r4dx_transcribe_host STATIC
  mel.cpp
  chunker.cpp
  audio_io.cpp
  transcript.cpp
  cli_args.cpp
  utf8_path.cpp
)
target_include_directories(r4dx_transcribe_host
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_SOURCE_DIR}/third_party
)
target_link_libraries(r4dx_transcribe_host PUBLIC
  r4dx_audio
  r4dx_tokenizer
)

# 2. MOSS HIP kernels compiled by hipcc.exe (same flags as src/kernels/CMakeLists.txt)
set(R4D_ROCM_ROOT "C:/opt/rocm" CACHE PATH "ROCm SDK root")
set(R4D_GFX_ARCH "gfx1201" CACHE STRING "HIP offload arch")

set(MOSS_HIPCC "${R4D_ROCM_ROOT}/bin/hipcc.exe")
set(MOSS_ROCM_BIN "${R4D_ROCM_ROOT}/bin")
set(MOSS_ROCM_LLVM_BIN "${R4D_ROCM_ROOT}/lib/llvm/bin")
set(MOSS_DEVICE_LIB_PATH "${R4D_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")

set(MOSS_KERNELS_FLAGS
  -O3 -std=c++17 --offload-arch=${R4D_GFX_ARCH}
  -Wno-unused-result -ffp-contract=off
  --rocm-path=${R4D_ROCM_ROOT}
  -DNDEBUG
  -D_DLL -D_MT -Xclang --dependent-lib=msvcrt
  -I "${CMAKE_CURRENT_SOURCE_DIR}"
  -I "${CMAKE_SOURCE_DIR}/src/core/include"
  -I "${CMAKE_SOURCE_DIR}/third_party/libr4d"
)
if(EXISTS "${MOSS_DEVICE_LIB_PATH}")
  list(APPEND MOSS_KERNELS_FLAGS --rocm-device-lib-path=${MOSS_DEVICE_LIB_PATH})
endif()

set(MOSS_KERNELS_OBJ_DIR "${CMAKE_CURRENT_BINARY_DIR}/objs")
file(MAKE_DIRECTORY "${MOSS_KERNELS_OBJ_DIR}")
set(MOSS_HIPCC_PATH "${MOSS_ROCM_BIN};${MOSS_ROCM_LLVM_BIN};$ENV{PATH}")
set(MOSS_KERNELS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/moss_kernels.hip")
set(MOSS_KERNELS_OBJ "${MOSS_KERNELS_OBJ_DIR}/moss_kernels.obj")

add_custom_command(
  OUTPUT "${MOSS_KERNELS_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${MOSS_HIPCC_PATH}"
          "${MOSS_HIPCC}" ${MOSS_KERNELS_FLAGS} -c "${MOSS_KERNELS_SRC}" -o "${MOSS_KERNELS_OBJ}"
  DEPENDS "${MOSS_KERNELS_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/moss_kernels.h"
          "${CMAKE_SOURCE_DIR}/src/core/include/r4dx/core/dtype.hpp"
          "${CMAKE_SOURCE_DIR}/third_party/libr4d/r4d_common.h"
          "${CMAKE_SOURCE_DIR}/third_party/libr4d/r4d_dt16.h"
          "${CMAKE_SOURCE_DIR}/third_party/libr4d/r4d_gdn_wmma.h"
  COMMENT "hipcc (${R4D_GFX_ARCH}) moss_kernels.obj"
  VERBATIM
)
set_source_files_properties("${MOSS_KERNELS_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# 3. GPU model runner library
# NOTE: ${CMAKE_SOURCE_DIR}/third_party must precede target_link_libraries so vendored nlohmann
# v3.11.3 wins over ROCm's bundled v3.12.0 (see src/cli/CMakeLists.txt).
add_library(r4dx_transcribe_gpu STATIC
  moss_model.cpp
  "${MOSS_KERNELS_OBJ}"
)
target_include_directories(r4dx_transcribe_gpu
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_SOURCE_DIR}/third_party
)
target_link_libraries(r4dx_transcribe_gpu PUBLIC
  r4dx_transcribe_host
  r4dx_convert
  r4dx_core
  r4dx_kernels
  r4d_core
  r4dx_hip_runtime
)

# 4. Executable: r4dx-transcribe
add_executable(r4dx-transcribe main.cpp)
target_include_directories(r4dx-transcribe PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(r4dx-transcribe PRIVATE r4dx_transcribe_gpu shell32)
