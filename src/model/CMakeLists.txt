# src/model: the layer graph (docs/architecture.md) -- container loader, linear apply, GDN layer,
# MLP, final norm + lm_head, embedding gather+upload. Owned by this component: every file directly
# under src/model/ and src/model/kernels/. src/model/attention/** (the full-attention layer) is a
# different agent's; guarded below so this target's configure/build never blocks on it existing.

# ---- src/model/kernels/model_kernels.hip: two tiny device kernels (bf16->f16 cast, bf16->fp32
# widen) this component needs and neither r4d.h nor src/kernels provides -- see
# src/model/kernels/model_kernels.h. Built by hipcc directly, the same recipe
# src/kernels/CMakeLists.txt uses (CMake's HIP language fights clang-cl on this toolchain --
# docs/build-windows.md); R4D_ROCM_ROOT/R4D_GFX_ARCH are already-set CACHE variables by the time
# this subdirectory runs (root CMakeLists.txt adds third_party before src/model).
set(R4DX_MODEL_HIPCC "${R4D_HIPCC}")
set(R4DX_MODEL_ROCM_BIN "${R4D_ROCM_BIN}")
set(R4DX_MODEL_ROCM_LLVM_BIN "${R4D_ROCM_LLVM_BIN}")
set(R4DX_MODEL_DEVICE_LIB_PATH "${R4D_DEVICE_LIB_PATH}")

if(NOT EXISTS "${R4DX_MODEL_HIPCC}")
  message(FATAL_ERROR "hipcc not found at ${R4DX_MODEL_HIPCC}; set -DR4D_ROCM_ROOT=<path to ROCm SDK>")
endif()

set(R4DX_MODEL_KERNELS_FLAGS
  -O3 -std=c++17 --offload-arch=${R4D_GFX_ARCH}
  -Wno-unused-result -ffp-contract=off
  --rocm-path=${R4D_ROCM_ROOT}
  -DNDEBUG
  ${R4D_HIPCC_PLATFORM_FLAGS}
  -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
  -I "${CMAKE_CURRENT_SOURCE_DIR}/../core/include"
)
if(EXISTS "${R4DX_MODEL_DEVICE_LIB_PATH}")
  list(APPEND R4DX_MODEL_KERNELS_FLAGS --rocm-device-lib-path=${R4DX_MODEL_DEVICE_LIB_PATH})
endif()

set(R4DX_MODEL_KERNELS_OBJ_DIR "${CMAKE_CURRENT_BINARY_DIR}/objs")
file(MAKE_DIRECTORY "${R4DX_MODEL_KERNELS_OBJ_DIR}")
set(R4DX_MODEL_KERNELS_HIPCC_PATH "${R4DX_MODEL_ROCM_BIN}${R4D_PATH_SEP}${R4DX_MODEL_ROCM_LLVM_BIN}${R4D_PATH_SEP}$ENV{PATH}")

set(R4DX_MODEL_KERNELS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/model_kernels.hip")
set(R4DX_MODEL_KERNELS_OBJ "${R4DX_MODEL_KERNELS_OBJ_DIR}/model_kernels${R4D_OBJ_EXT}")

add_custom_command(
  OUTPUT "${R4DX_MODEL_KERNELS_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E env "PATH=${R4DX_MODEL_KERNELS_HIPCC_PATH}"
          "${R4DX_MODEL_HIPCC}" ${R4DX_MODEL_KERNELS_FLAGS} -c "${R4DX_MODEL_KERNELS_SRC}" -o "${R4DX_MODEL_KERNELS_OBJ}"
  DEPENDS "${R4DX_MODEL_KERNELS_SRC}"
          "${CMAKE_CURRENT_SOURCE_DIR}/kernels/model_kernels.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/kernels/clock_probe_device.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/../core/include/r4dx/core/dtype.hpp"
  COMMENT "hipcc (${R4D_GFX_ARCH}) model_kernels.obj"
  VERBATIM
)
set_source_files_properties("${R4DX_MODEL_KERNELS_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

add_library(r4dx_model_kernels STATIC "${R4DX_MODEL_KERNELS_OBJ}")
set_target_properties(r4dx_model_kernels PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(r4dx_model_kernels PUBLIC r4dx_hip_runtime)

# ---- r4dx_model_linear: Layout/QuantLinear (quant_linear.h/.cpp) + ApplyLinear (linear.h/.cpp) --
# Split out (decode-perf pass, 2026-09-19) so r4dx_model_attention (AttentionLayer's qg/o linears,
# see attention/CMakeLists.txt) can dispatch through the SAME ApplyLinear GDN/MLP/lm_head already
# use, without linking the rest of r4dx_model (Container/GdnLayer/Mlp/Model) -- that would create a
# link cycle, since r4dx_model itself links r4dx_model_attention (below).
add_library(r4dx_model_linear STATIC
  quant_linear.cpp
  linear.cpp
  lt_gemm.cpp  # hipBLASLt bf16 GEMM for wide w8a16 / bf16 linears (prefill)
  # R4DX_CLOCK_PROBE / R4DX_PROFILE_LINEARS (debug_probe.h): here because ApplyLinear and
  # profile_span.h's ProfiledCall (every layer's linears) call into it.
  debug_probe.cpp
)
target_include_directories(r4dx_model_linear PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(r4dx_model_linear PUBLIC
  r4dx_core
  r4dx_kernels
  r4d_core
  r4dx_hip_runtime
  r4dx_model_kernels
  # w8a16 (docs/w8a16.md 6.1): quant_linear.h's w8a16_meta.h reads the format constants of
  # r4dx_convert/w8a16_format.hpp (header-only INTERFACE target, also brings nlohmann/json).
  r4dx_convert
  "${R4D_HIPBLASLT_LIB}"  # lt_gemm.cpp; hipblaslt shared library
)

# ---- r4dx_tp_shard: tensor-parallel sharding rules and byte plans (docs/tp.md 5.2) ---------------
# CPU-only on purpose (no HIP include, no HIP call): tests/model/test_tp_shard.cpp and
# test_tp_config.cpp run it against the converter's real packers without a device. Needs only
# model_config.h (this directory) and nlohmann/json (third_party).
add_library(r4dx_tp_shard STATIC tp/tp_shard.cpp)
target_include_directories(r4dx_tp_shard PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
                                                ${CMAKE_SOURCE_DIR}/third_party)

# ---- r4dx_model_arch: DetectArch (arch.h) -- which model family a container holds ---------------
# CPU-only like r4dx_tp_shard: it reads the safetensors-shell header and nothing else. LoadTextModel
# (tp_model.cpp) calls it first; model_config.h carries the result as ModelConfig::arch. M1-1.
add_library(r4dx_model_arch STATIC arch.cpp)
target_include_directories(r4dx_model_arch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
                                                  ${CMAKE_SOURCE_DIR}/third_party)

# ---- r4dx_tp: the TpComm implementations (docs/tp.md 6.1, Appendix A) ----------------------------
# NoopComm (tp/tp_comm_noop.cpp, docs/tp.md 6.4); P3: TpGroup (tp/tp_group.cpp -- the pinned host
# mailbox, seq base, recovery) and HostMailboxComm (tp/tp_comm_host_mailbox.cpp -- the two-GPU
# all-reduce of docs/tp.md 6.3); P2b: EmulatedComm (tp/tp_comm_emulated.cpp -- both ranks on one
# device, docs/tp.md 6.5); P4: SubmitBounder (tp/tp_submit.cpp -- bounded GPU submission under TP,
# docs/tp.md Appendix B N57). The interface itself is header-only in src/core
# (r4dx/core/tp_comm.hpp) so the header-only AttentionLayer can call through it.
add_library(r4dx_tp STATIC tp/tp_comm_noop.cpp tp/tp_group.cpp tp/tp_comm_host_mailbox.cpp
                           tp/tp_comm_emulated.cpp tp/tp_submit.cpp)
target_include_directories(r4dx_tp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(r4dx_tp PUBLIC r4dx_core r4dx_kernels)
# /EHc-: the r4dx_tp_* entry points are extern "C" but report bad arguments and HIP errors by
# throwing (src/kernels/include/r4dx/kernels/tp_kernels.h). Under the default /EHsc a caller assumes
# extern "C" never throws and such a throw kills the process instead of reaching TpModel's
# rank-error path (see tests/kernels/CMakeLists.txt's /EHc- comment).
if(MSVC)
  set_source_files_properties(tp/tp_group.cpp tp/tp_comm_host_mailbox.cpp tp/tp_comm_emulated.cpp
                              PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# ---- r4dx_model: the layer graph itself -------------------------------------------------------
set(R4DX_MODEL_SOURCES
  async_uploader.cpp
  container.cpp
  # M1-19: helpers shared by Container::Load and GemmaContainer::Load (moved verbatim out of container.cpp).
  container_load_util.cpp
  # Gemma 4 (docs/gemma4-plan.md M1-19/M1-20): loader, GeGLU MLP, engine, TP=1 TextModel + the LoadGemmaTextModel dispatch.
  gemma_container.cpp
  gemma_vision_embedder.cpp
  gemma_mlp.cpp
  gemma_model.cpp
  gemma_local_text_model.cpp
  # M1b-1: the tensor-parallel (--tp 2) Gemma TextModel (rank threads + TpComm, docs/tp.md 2.1-2.9 specialised to GemmaModel).
  gemma_tp_model.cpp
  # LFM2 (docs/lfm2-plan.md L1-1 / L1-3 / L1-8 / L1-10): the container loader, the sublayers (ShortConv, dense SwiGLU,
  # staged MoE), the engine, the TP=1 TextModel + the LoadLfm2TextModel dispatch, and the TP=2 facade.
  lfm2_local_text_model.cpp
  lfm2_container.cpp
  lfm2_layers.cpp
  lfm2_model.cpp
  lfm2_tp_model.cpp
  # Dense Llama (docs/nanbeige-plan.md N1-5..N1-8): the container loader, the engine, the TP=1 TextModel + the
  # LoadLlamaTextModel dispatch, and the TP=2 facade.
  llama_container.cpp
  llama_model.cpp
  # Muse Glimmer 1.5 (docs/glimmer-plan.md G1-5..G1-8): the container loader, the gated-GQA engine, the TP=1 TextModel
  # + the LoadGlimmerTextModel dispatch, and the TP=2 facade.
  glimmer_container.cpp
  glimmer_vision_tower.cpp
  glimmer_model.cpp
  glimmer_local_text_model.cpp
  glimmer_tp_model.cpp
  hy_v3_container.cpp
  hy_v3_model.cpp
  hy_v3_local_text_model.cpp
  nemochonk_container.cpp
  nemochonk_model.cpp
  nemochonk_local_text_model.cpp
  llama_local_text_model.cpp
  llama_tp_model.cpp
  # inkling2_loop (docs/inkling2-plan.md 5): the container loader (TP=1 and the rank shard), the engine (48-visit table),
  # the TP=1 TextModel + the LoadInkling2TextModel dispatch, and the TP=2 facade.
  inkling2_container.cpp
  inkling2_dspark.cpp
  inkling2_vision_tower.cpp
  inkling2_model.cpp
  inkling2_local_text_model.cpp
  inkling2_tp_model.cpp
  gdn_layer.cpp
  mlp.cpp
  final_lm_head.cpp
  mtp_head.cpp
  dflash_draft.cpp
  model.cpp
  # docs/pp-prefill.md: the PP-emulate composition of RunChunk's three phases (two layer ranges, the carry
  # copied through host staging) -- Model member functions, split out of model.cpp.
  pp_stage.cpp
  # The real two-GPU pipeline's Model side (Phase 2): the stage A / stage B chunk compositions and the state hand-off.
  pp_stage_real.cpp
  # The thread-agnostic stage runners (docs/pp-tp2-hybrid.md 7): what PpModel's orchestration of one pipelined call is made of.
  pp_stage_runner.cpp
  # Hybrid mode P2 (docs/pp-tp2-hybrid.md 3, 4, 6): the reshard executor, the DFlash tail and the live-state test hooks -- Model member code.
  hybrid_model.cpp
  # The PpModel facade (--pp 2): stage A's rank thread + the decode Model, one TextModel.
  pp_model.cpp
  # docs/tp.md 2.8: the TextModel surface src/cli and src/server call -- LocalTextModel (TP=1, a
  # one-line forward per method onto Model) and TpModel (the tensor-parallel facade, 2.2-2.9).
  local_text_model.cpp
  tp_model.cpp
  # The hybrid serving mode inside TpModel (docs/pp-tp2-hybrid.md, P3 step 2): the stage Models next to the ranks, the pipelined prefill
  # command, the reshard over the pinned host ring, the dispatch -- TpModel members, split out of tp_model.cpp.
  tp_model_hybrid.cpp
  # qwen4_moe (docs/qwen4moe-plan.md 4.11, M1-3): the layer-range weight loader (a separate type from Container).
  qwen4moe_container.cpp
  qwen4moe_container_tp.cpp
  # qwen4_moe runtime (docs/qwen4moe-plan.md 4.11, M1-16..18): the GDN mixer, the per-device stage (kernel side: it must not see
  # qwen4moe_weights.h), the two-stage model (container side) and the TextModel wrapper + LoadQwen4MoeTextModel.
  qwen4moe_gdn.cpp
  qwen4moe_stage.cpp
  qwen4moe_edit.cpp
  qwen4moe_model.cpp
  qwen4moe_tp_model.cpp
  qwen4moe_local_text_model.cpp
  # qwen3_5_moe (Ornith-1.5-122B, docs/qwen35moe-plan.md M3): the layer-range weight loader.
  qwen35moe_container.cpp
  # --tp 2 (docs/qwen35moe-tp-design.md): the sharded loader, kept out of the TP=1 file.
  qwen35moe_container_tp.cpp
  qwen35moe_tp_model.cpp
  # ... and its per-device stage (kernel side: it must not see qwen4moe_weights.h), the two-stage model (container side) and
  # the TextModel wrapper + LoadQwen35MoeTextModel.
  qwen35moe_stage.cpp
  qwen35moe_grouped_decode.cpp
  qwen35moe_prefill_moe.cpp
  qwen35moe_model.cpp
  qwen35moe_model_pp.cpp
  qwen35moe_vision.cpp
  qwen35moe_local_text_model.cpp
)
# r4dx_model_tptest: the SAME sources compiled with R4DX_TP_TESTING, which adds the tensor-parallel
# test hooks (Model::DflashDebugLastTop16 and friends, docs/tp.md 10.1 "P5 additions") -- linked only
# by tests/model/test_tp_emulation and test_tp_real_vs_emulation, so the production binaries never
# carry them. The define is PUBLIC: every TU that sees model.h in such a test must agree on it.
foreach(lib r4dx_model r4dx_model_tptest)
  add_library(${lib} STATIC ${R4DX_MODEL_SOURCES})
  target_include_directories(${lib} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${lib} PUBLIC
    r4dx_model_linear
    r4dx_core
    r4dx_kernels
    r4d_core
    r4dx_hip_runtime
    r4dx_model_kernels
    r4dx_convert   # header-only: SafetensorsReader (container.cpp) + nlohmann/json (model_config.h)
    # The vision tower (docs/vision.md): Container owns the loaded vision.* weights and Model owns
    # the VisionTower built on them, so the dependency edge runs src/model -> src/vision, never back.
    # Gemma 4 audio (docs/gemma4-audio.md): the CPU embedder + container weight reader GemmaLocalTextModel uses.
    r4dx_audio
    r4dx_vision_tower
    # Tensor parallel (docs/tp.md): the sharded Container::Load path plans every rank slice with
    # r4dx_tp_shard; Model reaches its communicator through r4dx_tp.
    r4dx_tp_shard
    r4dx_tp
    r4dx_model_arch
  )
endforeach()
target_compile_definitions(r4dx_model_tptest PUBLIC R4DX_TP_TESTING=1)

# src/model/attention/** is another agent's -- guard so this configure never blocks on it existing
# yet, per the task's own instruction.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/attention/CMakeLists.txt")
  add_subdirectory(attention)
  if(TARGET r4dx_model_attention)
    target_link_libraries(r4dx_model PUBLIC r4dx_model_attention)
    target_link_libraries(r4dx_model_tptest PUBLIC r4dx_model_attention)
  endif()
endif()

# src/model/qwen4moe: kernels + host helpers of the qwen4_moe arch (docs/qwen4moe-plan.md). Linked into
# r4dx_model (never the other way round); the arch's Container/Model files are listed in r4dx_model above.
add_subdirectory(qwen4moe)
target_link_libraries(r4dx_model PUBLIC r4dx_model_qwen4moe_kernels)
target_link_libraries(r4dx_model_tptest PUBLIC r4dx_model_qwen4moe_kernels)
