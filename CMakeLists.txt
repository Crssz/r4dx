cmake_minimum_required(VERSION 3.28)

# NEW CMP0091 lets CMAKE_MSVC_RUNTIME_LIBRARY below actually select the CRT (must be set before
# project()). On Windows, r4dx targets the dynamic CRT (/MD, msvcrt.dll family) to match the
# -D_DLL -D_MT --dependent-lib=msvcrt flags third_party/CMakeLists.txt passes to hipcc for r4d_core.
cmake_policy(SET CMP0091 NEW)

project(r4dx CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

if(NOT WIN32)
  find_package(Threads REQUIRED)
  link_libraries(Threads::Threads)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Models root: where model checkpoints, containers and corpora live. One configurable root for the whole
# tree (C++: src/core/include/r4dx/models_root.h, same env var and default). Used below for the tests'
# tokenizer-dir cache variables and compile definitions.
if(NOT DEFINED R4DX_MODELS_ROOT)
  if(DEFINED ENV{R4DX_MODELS_ROOT} AND NOT "$ENV{R4DX_MODELS_ROOT}" STREQUAL "")
    set(R4DX_MODELS_ROOT "$ENV{R4DX_MODELS_ROOT}")
  elseif(WIN32)
    set(R4DX_MODELS_ROOT "E:/models")
  elseif(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
    set(R4DX_MODELS_ROOT "$ENV{HOME}/models")
  else()
    set(R4DX_MODELS_ROOT "/models")
  endif()
endif()
file(TO_CMAKE_PATH "${R4DX_MODELS_ROOT}" R4DX_MODELS_ROOT)
string(REGEX REPLACE "/+$" "" R4DX_MODELS_ROOT "${R4DX_MODELS_ROOT}")

# r4dx/models_root.h (ModelsRoot()/ModelsPath()) is used by src/ and tests/ alike.
include_directories(${CMAKE_SOURCE_DIR}/src/core/include)

option(R4DX_BUILD_TESTS "Build tests" ON)
option(R4DX_BUILD_SERVER "Build the OpenAI-compatible chat server" ON)
option(R4DX_BUILD_CONVERT "Build the HF -> r4dx weight converter" ON)
option(R4DX_BUILD_TRANSCRIBE "Build the MOSS-Transcribe-Diarize CLI (r4dx-transcribe)" ON)

# ---- w4a16 group size ----------------------------------------------------------------------------
#
# K per (scale, zero) pair in the w4a16 layout is 64 by default, a compile-time constant that has to be
# the same in two places:
#   * the kernel  -- R4D_GEMM_W4_GROUP in third_party/libr4d/r4d_gemm_w4a16_nt_m64.hip, whose _group()
#                    export the converter asserts against at startup;
#   * the packer  -- kW4A16Group in src/convert/include/r4dx_convert/quant_int4.hpp, which decides the
#                    .w4a16.wsz stride.
# A container also records the value it was packed with in __metadata__.quant.w4a16.group, and
# Container::Load (src/model/container.cpp) refuses a container whose group differs from the kernel
# this binary was built with -- a silent mismatch is garbage GEMMs, not an error. The lm_head and any
# per-tensor group rule use group 32 or 64 through r4d_gemm_w4a16_nt_m64_g (docs/quant2.md section 5).
# Bits per weight is 4 + 32/group: 4.5 at 64, 5 at 32.

# CXX-only project: the r4d_core static library is produced by driving hipcc.exe directly through
# add_custom_command (see third_party/CMakeLists.txt) rather than enabling CMake's HIP language,
# which fights clang-cl on this toolchain. Everything above r4d_core is plain MSVC/clang-cl C++
# that links the resulting .obj/.lib the same way it would link any other static library.
# ---- ROCm / HIP toolchain configuration (Windows & Linux) ----------------------------------------
if(WIN32)
  set(_r4d_rocm_default "C:/opt/rocm")
  set(_r4d_hipcc_name "hipcc.exe")
  set(R4D_OBJ_EXT ".obj")
  set(R4D_PATH_SEP ";")
  set(R4D_HIPCC_PLATFORM_FLAGS -D_DLL -D_MT -Xclang --dependent-lib=msvcrt)
else()
  if(EXISTS "/opt/rocm/bin/hipcc")
    set(_r4d_rocm_default "/opt/rocm")
  elseif(EXISTS "/usr/bin/hipcc")
    set(_r4d_rocm_default "/usr")
  else()
    set(_r4d_rocm_default "/opt/rocm")
  endif()
  set(_r4d_hipcc_name "hipcc")
  set(R4D_OBJ_EXT ".o")
  set(R4D_PATH_SEP ":")
  set(R4D_HIPCC_PLATFORM_FLAGS -fPIC)
endif()

set(R4D_ROCM_ROOT "${_r4d_rocm_default}" CACHE PATH "ROCm SDK root (hipcc under bin/, headers under include/hip)")
set(R4D_GFX_ARCH "gfx1201" CACHE STRING "HIP offload arch")

set(R4D_HIPCC "${R4D_ROCM_ROOT}/bin/${_r4d_hipcc_name}")
set(R4D_ROCM_BIN "${R4D_ROCM_ROOT}/bin")
set(R4D_ROCM_LLVM_BIN "${R4D_ROCM_ROOT}/lib/llvm/bin")
if(EXISTS "${R4D_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
  set(R4D_DEVICE_LIB_PATH "${R4D_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
elseif(EXISTS "${R4D_ROCM_ROOT}/amdgcn/bitcode")
  set(R4D_DEVICE_LIB_PATH "${R4D_ROCM_ROOT}/amdgcn/bitcode")
else()
  set(R4D_DEVICE_LIB_PATH "")
endif()

if(WIN32)
  set(R4D_HIP_LIB "${R4D_ROCM_ROOT}/lib/amdhip64.lib")
  set(R4D_HIPBLASLT_LIB "${R4D_ROCM_ROOT}/lib/libhipblaslt.dll.a")
else()
  find_library(R4D_HIP_LIB NAMES amdhip64 HINTS "${R4D_ROCM_ROOT}/lib" "${R4D_ROCM_ROOT}/lib64" "/opt/rocm/lib" "/usr/lib")
  if(NOT R4D_HIP_LIB)
    set(R4D_HIP_LIB amdhip64)
  endif()
  find_library(R4D_HIPBLASLT_LIB NAMES hipblaslt HINTS "${R4D_ROCM_ROOT}/lib" "${R4D_ROCM_ROOT}/lib64" "/opt/rocm/lib" "/usr/lib")
  if(NOT R4D_HIPBLASLT_LIB)
    set(R4D_HIPBLASLT_LIB hipblaslt)
  endif()
endif()

add_subdirectory(third_party)   # -> r4d_core, r4dx_hip_runtime
add_subdirectory(src/core)
add_subdirectory(src/kernels)
add_subdirectory(src/tokenizer)
# src/convert and src/vision precede src/model: r4dx_convert is the header-only SafetensorsReader
# both the container loader and the vision weight loader read through, and r4dx_model links
# r4dx_vision_tower (Container owns the loaded vision.* weights -- docs/vision.md "Load policy").
add_subdirectory(src/convert)
add_subdirectory(src/vision)
add_subdirectory(src/audio)
add_subdirectory(src/model)
add_subdirectory(src/server)
add_subdirectory(src/cli)
if(R4DX_BUILD_TRANSCRIBE)
  add_subdirectory(src/transcribe)
endif()

if(R4DX_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
