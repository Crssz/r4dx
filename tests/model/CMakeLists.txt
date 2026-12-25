# tests/model/: golden tests for the model-core component (container loader, linear apply, GDN
# layer, MLP, final norm + lm_head -- src/model/** except src/model/attention/**). Both tests need
# real data not vendored into the repo (a bf16-layout r4dx test container, and
# tools/reference/golden_out/*.safetensors); each checks for its own files at runtime and exits 77
# (CTest SKIPPED, not FAILED) if either is missing, the same convention
# tests/tokenizer/CMakeLists.txt's tokenizer_golden test uses.
set(R4DX_MODEL_TESTS
  test_gdn_layer
  test_final_lm_head
  test_forward_smoke
  test_mtp
  test_dflash_feature_capture
  test_dflash_draft
  test_dflash_e2e
  test_teacher_forced_logprobs
  # Model::SaveCheckpoint/RestoreCheckpoint (docs/server.md "Prefix cache"): a restore then a prefill
  # is bit-identical to never having generated in between -- plain decode, multi-token speculative
  # rounds, TpModel in emulate mode. Device 1, SKIP 77 without the 4-layer MTP container.
  test_prompt_checkpoint
  # Tensor-parallel P2a (docs/tp.md 10.1): the sharded Container::Load of both ranks, every layout,
  # read back against the file's bytes. Device 1, SKIP 77 without the 4-layer container.
  test_tp_loader
  # Tensor-parallel P2b (docs/tp.md 10.1): TpModel in --tp-mode emulate (both ranks on device 1)
  # against the TP=1 Model -- numerics, greedy/sampled merges, VerifyWindow, fault recovery; P5: the
  # MTP and DFlash2 rounds (the H6/H7 merges through the R4DX_TP_TESTING hooks) and the state they
  # commit, tiny-temperature speculative rounds, and vision on the real container (rank 0's encode,
  # host rows spliced on both ranks) against TP=1.
  test_tp_emulation
  # Trellis milestone M4 (docs/trellis-kernel.md 5.1-5.3, 6): the loader and ApplyLinear on
  # tests/convert's tiny trellis containers against the CPU references of tests/kernels/
  # trellis_ref.hpp, the pre-transformed path, row identity, the ticket reset and every loader
  # refusal of 2.5 at TP=1 and TP=2. Device 1, SKIP 77 without the tiny containers.
  test_trellis_linear
  # The 256-row prefill chunk (docs/prefill.md) against the 64-row one, bit for bit: last-row logits,
  # greedy / MTP / DFlash tokens, the digest of every piece of per-sequence state, the tail lengths of the
  # chunk grid and prefix-reuse suffixes; on the 4-layer container (bf16, w4a16) and the real trellis
  # container. Device 1, SKIP 77 without the containers. Links the R4DX_TP_TESTING library variant for
  # Model::DebugStateDigest. It pins the f16 / exact-attention paths (prefill_int8 = 0 in every Load, and
  # R4DX_PREFILL_SPLITKV=exact unless the environment sets it: split-KV and int8 prefill are the lossy defaults since
  # 2026-10-07); test_prefill_chunk_identity_defaults below runs the 4-layer part with the split-KV default.
  test_prefill_chunk_identity
  # R4DX_PREFILL_INT8 (docs/int8-prefill.md "Production path") against the f16 path on the real trellis container loaded
  # four times (off, on with per-128 scales pinned, on with coarse scales pinned, the defaults = int8 on since 2026-10-07 and coarse scales
  # since 2026-10-08; the defaults must equal the pinned coarse load): T < 256 byte-identical on and off, T >= 256 deterministic with the
  # int8 chunk counts the chunk grid predicts, the state digest differing from f16 (negative control), the last row's
  # logits close, a text-only PrefillMultimodal == Prefill in its live state and int8 chunk count (KV digests excluded there:
  # Reset() leaves stale pages that the digest covers); the 4-layer containers refuse the switch. Device 1, SKIP 77 without the containers. Links the
  # R4DX_TP_TESTING library variant for Model::DebugStateDigest. Written, NOT run by its author.
  test_prefill_int8
  # R4DX_PREFILL_INT8_TP2 (docs/int8-prefill.md "Tensor parallel"): TpModel (emulate, both ranks on device 1) on the real trellis
  # container with the TP switch off (R4DX_PREFILL_INT8_TP2=0, the kill switch) and on (per-128 scales pinned), then the defaults (TP = 2 int8
  # on, coarse scales). Empty TP = 2 tuning tables: the switch refuses int8, both ranks stay f16 and every observable
  # equals the off run's. Rows present: int8 chunk counts per rank, no-super-chunk scenarios identical, determinism, KL bounds, and
  # TP = 2 int8 against TP = 1 int8 (two more loads). Device 1, SKIP 77 without the container. Written, NOT run by its author.
  test_prefill_int8_tp2
  # The GDN sequence ops of a 256-row super-chunk run once (the default) against the old 64-row sub-slices
  # (R4DX_GDN_SLICE=64), and r4d_gdn_conv_prep2 (the default; R4DX_GDN_CONV=1 opts out) against r4d_gdn_conv_prep, byte for
  # byte (docs/trellis-m256.md "GDN sequence ops"): part A synthetic at the real shape (fresh and has_init
  # calls, 256 / 320 / 200 / 17 / 2 / 64 rows, a random initial state), part B GdnLayer::Forward on the
  # 4-layer container's layer 0. Device 1; 77 without a device, or without the container after part A.
  test_gdn_seq256_identity
  # Write-once GDN state (docs/gdn-write-once.md), kernel level: r4d_gdn_recurrent_update_wo_* + the replay
  # against the legacy window-slot kernel, bit for bit -- outputs, the replayed state of every n, scripted and
  # random (T, n) chains, plain steps with and without a pending prefix, TP=1 / TP=2 rank shapes, the VS > 1
  # no-norm path, refusals. Device 1; 77 without a device. Written, NOT run by its author (CPU-only session).
  test_gdn_write_once
  # Write-once GDN state, model level: two Models (and two TpModels in emulate mode) with ModelOptions::gdn_write_once
  # 0 and 1 driven through the same scripts -- verify + commit n for many (T, n), plain steps, extends, checkpoint
  # Save / Restore, Reset, real MTP rounds, a bare double verify, a refused over-commit; logits, tokens and the
  # live GDN state / conv / KV digests bitwise equal after every event, with and without a digest between events.
  # Links the R4DX_TP_TESTING variant. Device 1, SKIP 77 without the 4-layer container. Written, NOT run by its author.
  test_gdn_write_once_model
  # Pipeline-parallel prefill, Phase 1 (docs/pp-prefill.md, gate G1b): the PP-EMULATE mode -- every prompt-prefill
  # chunk as stage A = layers [0, k) and stage B = [k, N) on ONE device, the carry (residual stream, fused-norm
  # pair, DFlash columns, KV rows) through pinned host memory with the device-side destinations poisoned --
  # against the monolithic prefill, bit for bit: logits, tokens, the digest of all state, the DFlash capture;
  # test_prefill_chunk_identity's shape list, plain / --mtp 3 / --dflash / image rows, the arena poison
  # controls and the four negative controls (each must fail the comparison). 4-layer container (bf16, w4a16) and
  # the real trellis container. Device 1, SKIP 77 without the containers. Links the R4DX_TP_TESTING library
  # variant for Model::DebugStateDigest. Written, NOT run by its author (GPU).
  test_pp_emulate_identity
  # Pipeline-parallel prefill, Phase 2 (docs/pp-prefill.md, gate G2a): the REAL two-GPU pipeline (PpModel: stage A on the desktop
  # card, stage B the decode Model) against the monolithic prefill on the same Model, bit for bit -- test_pp_emulate_identity's
  # shape list plus warm turns (the sync-back), speculative rounds, a checkpoint restore, the pipelining threshold, image rows;
  # the live state of both stages compared after every hand-off; two negative controls. NEEDS BOTH GPUs and
  # both cards visible (HIP_VISIBLE_DEVICES=0,1, set below); SKIP 77 otherwise or without the containers. Written, NOT run by its author (GPU).
  test_pp_real_identity
  # Hybrid mode P0 (docs/pp-tp2-hybrid.md 9): stage-only Models (ModelOptions::stage_only) next to a full Model on ONE card -- the
  # hole-prefix back stage, the front stage with a norm-only split layer and no heads, the borrowed embedding mirror and shared host
  # copy, StageSetSyncState on both roles, TpAdoptPrefill, the stage-KV check. Device 1, SKIP 77 without the 4-layer container.
  # Written, NOT run by its author (CPU-only session). test_stage_load_cpu below is the policy half.
  test_stage_load
  # Hybrid mode P2 part 1 (docs/pp-tp2-hybrid.md 3, 4, 9): the reshard executor (Model::ReshardExport / ReshardImport / ReshardCopyLocal driven by
  # the copy ops of ScatterPlan / GatherPlan) and the live-state hooks (DebugLiveStateDigest, DebugExport / ImportLiveState, DebugExport /
  # ImportFullState) on the 4-layer container, ONE device: a TP=1 Model plays both stages, a TpModel in emulate mode the ranks. Scatter through the
  # host hop and device-to-device, the import path, decode from both (G-H2 lite), the warm gather, nine negative controls and the guards, the
  # speculative-window collapse (window slots and write-once). Links the R4DX_TP_TESTING variant. Device 1, SKIP 77 without the container.
  # Written, NOT run by its author (CPU-only session).
  test_reshard_exec
  # Hybrid mode P2 part 1, the DFlash tail (docs/pp-tp2-hybrid.md 6, 9 Gate C): a) two production drafters (~4 GiB, no target): a tail-fed ring ==
  # a fully fed one under the TP-thread tuning flag (cold, warm, image run, short call; 4 negative controls); b) the stage-side capture
  # (StageArmDflashTail) on the 4-layer container, plain / warm / PP-emulate; c) Model::TpInjectDflashTail end to end on the production target +
  # drafter as one TP=1 Model (~17 GiB). R4DX_TEST_ONLY=a|b|c picks a part. Links the R4DX_TP_TESTING variant. Device 1; SKIP 77 when nothing exists.
  # Written, NOT run by its author (CPU-only session).
  test_dflash_tail
  # Hybrid mode P2 part 2, the ONE-DEVICE identity harness (docs/pp-tp2-hybrid.md 4, 9 "P2", section 13): a TP=1 reference Model, the two stage Models
  # (hole-prefix, stage_only, shared embedding + borrowed mirror, driven on two threads through a StageChannel without the KV payload) and a TpModel in
  # emulate mode on ONE device. G-H1: the hybrid path (warm gather, stage prefill, reshard, TpAdoptPrefill) leaves each rank with exactly ReshardRef(TP=1
  # state) -- DebugLiveStateDigest, byte for byte -- for row counts 1..2125, prefix-reuse shapes, warm turns (plain / --mtp 3, incl. the MTP seed and
  # block rules), checkpoint save/restore and image rows; G-H2: 16 greedy tokens (plain, --mtp 3) from the hybrid ranks == from ranks loaded with the
  # reference image. Configs: 4-layer container (bf16, bf16 + write-once GDN, w4a16) and the real container with 16 layers (k = 8). Negative controls NC1-3,
  # 5-10, 12 on the hybrid path, Gate C (NC4, NC11: DFlash tail, drafters only, ~4 GiB). Gate B (full depth, separate processes): --gate-b-dump <dir> then
  # --gate-b <dir>. ~20 GiB resident for the real container. Device 1, SKIP 77 without the containers. Links the R4DX_TP_TESTING variant.
  # Written, NOT run by its author (CPU-only session).
  test_hybrid_emulate_identity
  # Hybrid mode P3 step 2, the TWO-GPU gate (docs/pp-tp2-hybrid.md 15): a real TpModel (two rank threads on two cards) with the hybrid engaged (a stage
  # Model next to each rank, the pinned host ring between the cards) against a TP=1 reference on the headless card. G-H1 (logits byte-equal to TP=1,
  # each rank's live-state digest == ReshardRef) for cold / prefix-reuse / warm (plain, --mtp 3) / checkpoint shapes, G-H2 (16 greedy tokens from the
  # hybrid ranks == from ranks loaded with the reference image), the dispatch fallbacks (below min rows, over S) and recovery from an injected
  # failure on either card in each phase. 4-layer container (k = 2) and the real container with 16 layers (k = 8). HIP_VISIBLE_DEVICES=0,1.
  # Links the R4DX_TP_TESTING variant. Written, NOT run by its author (CPU-only session).
  test_tp_hybrid_identity
  # Hybrid mode P3 step 3, the FULL-DEPTH two-GPU gate (docs/pp-tp2-hybrid.md 16): the real TpModel with the hybrid engaged on the production trellis
  # container at all 64 layers (--mtp 3, and --dflash 7 when the drafter exists) against a TP=1 reference that lives in EARLIER / LATER phases of the
  # exe (it does not fit next to the ranks + stages): phase ref (cold 1024 / 2125 / 8145 rows -> digest records + state files), phase hybrid (the same
  # calls through the pipeline, G-H1 at once; warm turns -- TP=2 decode, a TP prefill, a checkpoint restore -- record their gathered pre-call state),
  # phase verify (the reference from each recorded pre-call state). G-H2 greedy tokens (plain, --mtp 3, --dflash 7) against ranks loaded with the
  # reference image, the dispatch fallbacks (below min rows, n_total > S) and four negative controls (wrong rank mapping, stale MTP seed, stale mirror,
  # skipped DFlash tail). Options: --phase all|ref|hybrid|verify --dir D --max-ctx N --hybrid-ctx N --keep. HIP_VISIBLE_DEVICES=0,1. Links the
  # R4DX_TP_TESTING variant. Written, NOT run by its author (CPU-only session).
  test_hybrid_real_identity
  # Batched decode (docs/batch-decode.md): Model::BatchImport / DecodeBatch against the same sequences decoded alone -- lockstep, an irregular
  # schedule over subsets of the slots, a greedy row batched with sampled ones (one draw per token), slot reuse, the single-sequence state
  # untouched, the refusals. 4-layer container, bf16 and w4a16. Device 1, SKIP 77 without it. Written, NOT run by its author (CPU-only session).
  test_batch_decode
  # The same through TextModel under tensor parallelism (--rig emulate: TpModel, both ranks on one device) and in the hybrid mode (--rig hybrid:
  # every prefill runs the PP-2 pipeline, is resharded into the ranks, imported into a slot and decoded as TP=2; two cards). Written, NOT run.
  test_batch_decode_tp
)

foreach(t ${R4DX_MODEL_TESTS})
  add_executable(${t} ${t}.cpp)
  # The tensor-parallel tests link the R4DX_TP_TESTING variant of r4dx_model (its test hooks,
  # src/model/CMakeLists.txt); every other test links the production library.
  if(t STREQUAL "test_tp_emulation" OR t STREQUAL "test_prefill_chunk_identity" OR t STREQUAL "test_prefill_int8" OR
     t STREQUAL "test_gdn_write_once_model" OR t STREQUAL "test_pp_emulate_identity" OR t STREQUAL "test_pp_real_identity" OR
     t STREQUAL "test_reshard_exec" OR t STREQUAL "test_dflash_tail" OR t STREQUAL "test_hybrid_emulate_identity" OR
     t STREQUAL "test_tp_hybrid_identity" OR t STREQUAL "test_hybrid_real_identity")
    target_link_libraries(${t} PRIVATE r4dx_model_tptest r4dx_convert r4dx_core r4d_core)
  else()
    target_link_libraries(${t} PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
  endif()
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES
    ENVIRONMENT "HIP_VISIBLE_DEVICES=1"
    SKIP_RETURN_CODE 77
  )
endforeach()
# The real pipeline needs both cards visible: "0,1" is the natural order (the same as unset; this ROCm does not reorder), which
# overrides the loop's HIP_VISIBLE_DEVICES=1. PpModel then puts stage B (decode) on ordinal 1 = physical device 1 (the
# headless card, pci 07) and stage A on ordinal 0 (the desktop card) -- docs/pp-prefill.md 1.2.
set_tests_properties(test_pp_real_identity PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=0,1")
# four rigs (three on the 4-layer container, one with 16 real layers) and ~60 scenarios: well past CTest's default 1500 s on a cold kernel cache
set_tests_properties(test_hybrid_emulate_identity PROPERTIES TIMEOUT 5400)
# The two-GPU hybrid: both cards visible (rank 0 = ordinal 1 = the headless card, which also holds the TP=1 reference; rank 1 = ordinal 0 = the desktop card)
set_tests_properties(test_tp_hybrid_identity PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=0,1" TIMEOUT 5400)
# The full-depth gate: both cards visible ("0,1" is the natural order, the same as unset), three model loads of ~1-3 minutes each plus ~40 scenarios
set_tests_properties(test_hybrid_real_identity PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=0,1" TIMEOUT 7200)
# test_batch_decode_tp: the loop above registered it as `test_batch_decode_tp` (the emulate rig, the default); add the hybrid rig, both cards visible.
set_tests_properties(test_batch_decode_tp PROPERTIES TIMEOUT 1800)
add_test(NAME test_batch_decode_tp_hybrid COMMAND test_batch_decode_tp --rig hybrid)
set_tests_properties(test_batch_decode_tp_hybrid PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=0,1" SKIP_RETURN_CODE 77 TIMEOUT 3600)

# The 64-row == 256-row chunk identity again with the DEFAULT prompt-prefill attention (split-KV from 2048 tokens of
# context, exact-wide below): the 4-layer part, whose 8145-token scenario crosses the engage depth. The split law is a
# function of (context depth, 64-row slice), so the two chunk sizes should still leave the same bits; written, not run
# by its author (CPU-only session). test_prefill_chunk_identity itself pins R4DX_PREFILL_SPLITKV=exact (the f16 paths).
add_test(NAME test_prefill_chunk_identity_defaults COMMAND test_prefill_chunk_identity)
set_tests_properties(test_prefill_chunk_identity_defaults PROPERTIES
  ENVIRONMENT "HIP_VISIBLE_DEVICES=1;R4DX_PREFILL_SPLITKV=split;R4DX_TEST_ONLY=l4/"
  SKIP_RETURN_CODE 77)

# Trellis (docs/trellis-kernel.md 6): test_trellis_linear and test_tp_loader's trellis cases load
# the tiny containers convert_trellis_import (tests/convert) keeps in its build directory -- the
# fixture trellis_tiny, so ctest runs that test first -- and read tests/kernels/trellis_ref.hpp's
# CPU references (an include dir, as test_dflash_draft below; no tests/kernels target is linked).
foreach(t test_trellis_linear test_tp_loader)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)
  target_compile_definitions(${t} PRIVATE
    R4DX_TRELLIS_TINY_DIR="${CMAKE_BINARY_DIR}/tests/convert/trellis_import")
  set_tests_properties(${t} PROPERTIES FIXTURES_REQUIRED trellis_tiny)
endforeach()

# test_dflash_draft (Milestone 5 stage S2, docs/dflash2.md "Implementation") reads the same
# tools/reference/golden_out/dflash2/fixture_{a,b,c} .npy arrays the five S1 kernel tests do, so it
# reuses their reader (tests/kernels/npy_fixture.hpp) rather than duplicating it -- an include dir
# is the whole coupling; no tests/kernels target is linked, and nothing in that directory changes.
# It also SKIPs (77) when the fixtures or the DFlash2 draft container are absent, exactly like those
# tests; the foreach() above already sets SKIP_RETURN_CODE for every R4DX_MODEL_TESTS entry.
target_include_directories(test_dflash_draft PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)

# test_mtp's CheckChatMultiTurnMidRoundStop (docs/status.md Known-gaps: "no automated
# multi-turn-with-a-forced-mid-round-stop regression test") drives the exact production
# r4dx::server::PrefixState (src/server/prefix_state.h) -- header-only, no HIP/r4dx::model
# dependency of its own, same reasoning tests/server/test_prefix_state.cpp relies on -- so it is
# safe to include directly from this HIP-linked test binary without linking r4dx_server itself.
target_include_directories(test_mtp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/server)

# test_dflash_e2e (Milestone 5 stage S3 item 3): the --dflash variant of test_mtp's own
# CheckChatMultiTurnMidRoundStop above -- same PrefixState dependency, same reasoning.
target_include_directories(test_dflash_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/server)

# tool_hseed_drift: one-off diagnostic for docs/mtp.md's "Acceptance gap investigation" (h_seed
# drift vs a bf16 reference, per layout) -- built here (same libs, same SKIP-if-missing-container
# convention as the tests above) but deliberately NOT registered via add_test: it prints numbers for
# a human/doc to read, it does not assert a pass/fail contract, so it must never affect the 35/35
# ctest count. Run manually: build\win-hip\tests\model\tool_hseed_drift.exe (HIP_VISIBLE_DEVICES=1).
add_executable(tool_hseed_drift tool_hseed_drift.cpp)
target_link_libraries(tool_hseed_drift PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)

# tool_vocab_calib: one-off diagnostic for docs/r9700.md R9's "reduced-vocab draft head" -- chooses
# and measures coverage for the MTP draft head's vocabulary subset against a real calibration
# corpus (<R4DX_MODELS_ROOT>/wikitext-2-raw) run through the real 64-layer container. Same "built but never
# add_test()'d" convention as tool_hseed_drift above (prints numbers + writes a JSON file for a
# human/converter run to consume, no pass/fail contract). Needs r4dx_tokenizer for the real BPE
# tokenizer, unlike tool_hseed_drift.
add_executable(tool_vocab_calib tool_vocab_calib.cpp)
target_link_libraries(tool_vocab_calib PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core r4dx_tokenizer)

# tool_dflash_probe: Milestone 5 stage S2 items 4 and 5 (docs/dflash2.md "Implementation") -- the
# REAL-input anchor check (dump the target's captured features for a tokenized prompt, draft, and
# hand the Python reference the same inputs) plus the isolated DraftRound/InjectFeatures cost.
# Needs the full 27B container, a DFlash2 draft container AND the tokenizer, and prints numbers for
# a human/doc rather than asserting a contract -- so the same "built, never add_test()'d"
# convention as tool_hseed_drift/tool_vocab_calib above.
add_executable(tool_dflash_probe tool_dflash_probe.cpp)
target_link_libraries(tool_dflash_probe PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core r4dx_tokenizer)

# tool_sampled_bench: Milestone 6 stage S2 item 4 (docs/sampling.md section 10) -- ms per PLAIN
# SAMPLED decode token through the pre-S2 full-vocab path vs the device-row-summary path, on the
# real container. Same "built, never add_test()'d" convention as the three tools above (it prints
# numbers for a human and for docs/sampling.md; it asserts no contract), and the same
# SKIP-if-container-missing exit 77.
add_executable(tool_sampled_bench tool_sampled_bench.cpp)
target_link_libraries(tool_sampled_bench PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)

# tool_teacher_forced_logprobs: the r4dx half of Rung 4 (docs/validation.md "Rung 4 tooling") --
# a teacher-forced per-position next-token log-prob dump for a fixed token sequence, in the shared
# on-disk format the HF-transformers reference half writes too. Needs the real container and a
# tokens.json that are not vendored into the repo, and produces artifacts rather than asserting a
# contract, so it follows the same "built, never add_test()'d" convention as tool_hseed_drift /
# tool_vocab_calib / tool_dflash_probe / tool_sampled_bench above. The contract IS asserted, on the
# 4-layer container, by test_teacher_forced_logprobs in R4DX_MODEL_TESTS above -- both drive the
# same pass (tests/model/teacher_forced.h), so the tool's numbers are the ones ctest checks.
# test_tf_truncate: CPU-only (no GPU/container) check that --max-tokens' truncation + sha256 agree with
# kl_report.py's raw truncation.
add_executable(test_tf_truncate test_tf_truncate.cpp)
target_link_libraries(test_tf_truncate PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
add_test(NAME test_tf_truncate COMMAND test_tf_truncate)
# test_moe_w4a4_decode_emu: pure CPU (no HIP call, no device, no container) -- the w4a4 decode kernel's
# SOURCE (src/model/qwen4moe/kernels/moe_trellis_decode_w4a4.hip) compiled as plain C++ (R4DX_W4A4_EMU,
# moe_w4a4_host_emu.h: one OS thread per GPU thread, a software iu4 K=32 WMMA in the contract's fragment
# map) against the contract's exact fp64 reference and the fp32 epilogue mirror, bit for bit; the M = 1
# and M = 16 row-batching cases, a two-group batch and the skg > 1 ticket path. The include dir is the
# whole coupling: the shim header lives here, the kernel source is included by relative path.
add_executable(test_moe_w4a4_decode_emu test_moe_w4a4_decode_emu.cpp)
target_include_directories(test_moe_w4a4_decode_emu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME test_moe_w4a4_decode_emu COMMAND test_moe_w4a4_decode_emu)
add_executable(tool_teacher_forced_logprobs tool_teacher_forced_logprobs.cpp)
target_link_libraries(tool_teacher_forced_logprobs PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)

# tool_tp_step_bench: tensor-parallel P2a gate G3 (docs/tp.md 11) -- ms/token of ONE rank's shard
# with a no-op all-reduce (tp::MakeNoopComm) vs the TP=1 Model, same tool, same protocol. Prints
# numbers for the gate script, asserts nothing: built, never add_test()'d, like the tools above.
# Renders the standard prompt through the real chat template, so it links r4dx_tokenizer -- and,
# like r4dx-cli (src/cli/CMakeLists.txt), puts third_party ahead of the transitive ROCm include
# path so chat_template.h's nlohmann/json.hpp is the vendored v3.11.3 r4dx_tokenizer was built with.
add_executable(tool_tp_step_bench tool_tp_step_bench.cpp)
target_include_directories(tool_tp_step_bench PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(tool_tp_step_bench PRIVATE r4dx_model r4dx_tokenizer r4dx_convert r4dx_core
                                                 r4d_core)

# tool_tp_soak: tensor-parallel P4 gate G8 (docs/tp.md 10.5) -- one real TpModel for --minutes of
# random prefill/decode iterations with a fixed canary; wrapped by tools/tp/soak.ps1 (pre-flight,
# TDR check). Takes both GPUs for as long as it runs: built, never add_test()'d.
add_executable(tool_tp_soak tool_tp_soak.cpp)
target_link_libraries(tool_tp_soak PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)

# test_tp_real_vs_emulation: tensor-parallel P4 (docs/tp.md 10.1) -- emulate vs real, byte for byte,
# plus real-GPU fault recovery. BOTH GPUs, LABEL tp2gpu, opt-in exactly like
# tests/kernels/test_tp_allreduce_2gpu: deliberately NO HIP_VISIBLE_DEVICES property (under the
# win-hip test preset it sees one device and skips), SKIP 77 unless R4DX_TP2GPU=1 and two devices are
# visible. tests\run_tests.ps1 -TwoGpu runs it; the default run excludes the label.
add_executable(test_tp_real_vs_emulation test_tp_real_vs_emulation.cpp)
target_link_libraries(test_tp_real_vs_emulation PRIVATE r4dx_model_tptest r4dx_convert r4dx_core r4d_core)
add_test(NAME test_tp_real_vs_emulation COMMAND test_tp_real_vs_emulation)
set_tests_properties(test_tp_real_vs_emulation PROPERTIES LABELS tp2gpu SKIP_RETURN_CODE 77)

# test_mtp_round: pure CPU unit test for src/model/mtp_round.hpp (ProcessMtpRound) -- no HIP
# device, model container, or GDN/KV state needed (header-only std::vector<int32_t> arithmetic),
# same "plain add_test(), no ENVIRONMENT/SKIP_RETURN_CODE" pattern tests/server's HIP-free tests
# use. Kept out of R4DX_MODEL_TESTS above so it never gets SKIPPED on a machine without a real
# container -- it should always run.
add_executable(test_mtp_round test_mtp_round.cpp)
target_include_directories(test_mtp_round PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_mtp_round COMMAND test_mtp_round)
# test_prefill_chunk: pure CPU unit test for src/model/prefill_chunk.h (docs/trellis-m256.md): the
# R4DX_PREFILL_CHUNK parser and the decision table for 256-row prefill super-chunks, including the
# fallback for --tp 2, --mtp, --dflash and the other cases the wide path does not serve. No HIP.
add_executable(test_prefill_chunk test_prefill_chunk.cpp)
target_include_directories(test_prefill_chunk PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_prefill_chunk COMMAND test_prefill_chunk)
# test_decode_legacy: pure CPU unit test for the decode-t1 host contracts (docs/perf.md): the
# R4DX_DECODE_LEGACY parser (src/core/include/r4dx/core/decode_legacy.hpp) and the one-copy step
# metadata layout (src/model/step_meta.h). Header-only, no HIP; always runs.
add_executable(test_decode_legacy test_decode_legacy.cpp)
target_include_directories(test_decode_legacy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../src/core/include)
add_test(NAME test_decode_legacy COMMAND test_decode_legacy)

# test_gdn_write_once_cpu: pure CPU unit test for src/model/gdn_write_once.h (docs/gdn-write-once.md): the
# R4DX_GDN_WRITE_ONCE parser and decision, the slot / ring / log arithmetic against libr4d's own log size, and an
# fp32 emulation of the kernel's arithmetic that runs scripted rounds through the window-slot path and the
# write-once path (real GdnPendingBook) and requires bitwise equal outputs and logical state after every event,
# the double-VerifyWindow bug pinned, an fma negative control. HIP_VISIBLE_DEVICES=-1: no device is touched.
add_executable(test_gdn_write_once_cpu test_gdn_write_once_cpu.cpp)
target_include_directories(test_gdn_write_once_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
target_link_libraries(test_gdn_write_once_cpu PRIVATE r4dx_core r4d_core)
add_test(NAME test_gdn_write_once_cpu COMMAND test_gdn_write_once_cpu)
set_tests_properties(test_gdn_write_once_cpu PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")

# test_prefill_int8_cpu: pure CPU unit test for src/model/prefill_int8.h (R4DX_PREFILL_INT8's parser and decision table) and
# the planning side of src/model/linear.cpp (PlanTrellisI8, its tuning table gemm_tuning_table_trellis_i8.inc checked
# against the kernel's own legality rule, ScopedTrellisI8); docs/int8-prefill.md "Production path". Also the TP = 2 rank
# shapes of "Tensor parallel", derived from r4dx_tp_shard's real sharding rules. No HIP call;
# HIP_VISIBLE_DEVICES=-1 hides every device from the runtime that linking r4dx_model_linear loads.
add_executable(test_prefill_int8_cpu test_prefill_int8_cpu.cpp)
target_link_libraries(test_prefill_int8_cpu PRIVATE r4dx_model_linear r4dx_tp_shard)
add_test(NAME test_prefill_int8_cpu COMMAND test_prefill_int8_cpu)
set_tests_properties(test_prefill_int8_cpu PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
# /EHc-: see tests/kernels/CMakeLists.txt (an extern "C" throw is otherwise uncatchable).
if(MSVC)
  set_source_files_properties(test_prefill_int8_cpu.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# test_fake_quant_act_cpu: pure CPU unit test for src/model/fake_quant_act.h (docs/int8-prefill.md): the
# R4DX_FAKEQ_ACT parser and the fp32 reference of the int8 round trip, by hand values. No HIP.
add_executable(test_fake_quant_act_cpu test_fake_quant_act_cpu.cpp)
target_include_directories(test_fake_quant_act_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_fake_quant_act_cpu COMMAND test_fake_quant_act_cpu)

# test_pp_plan_cpu: pure CPU unit test for src/model/pp_plan.h (docs/pp-prefill.md): the KV blocks a chunk touches,
# the R4DX_PP_EMULATE parser, the two-stage pipeline simulation, the stage / hop bench CSVs and the projection with
# its go rule. No HIP call, no container; always runs.
add_executable(test_pp_plan_cpu test_pp_plan_cpu.cpp)
target_include_directories(test_pp_plan_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_pp_plan_cpu COMMAND test_pp_plan_cpu)

# test_pp_channel_cpu / test_pp_sync_cpu: pure CPU unit tests of the real pipeline's runtime (docs/pp-prefill.md
# Phase 2): the stage hand-over ring (src/model/pp_channel.h -- FIFO, back-pressure, poison, bounded waits, a
# million-item two-thread stress run, the slot payload arithmetic) and the stale-state rules of the stage-A mirror
# (src/model/pp_sync.h -- a random walk against an abstract model of both devices, the switches, the device order).
# No HIP call, no container; always run.
add_executable(test_pp_channel_cpu test_pp_channel_cpu.cpp)
target_include_directories(test_pp_channel_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_pp_channel_cpu COMMAND test_pp_channel_cpu)
add_executable(test_pp_sync_cpu test_pp_sync_cpu.cpp)
target_include_directories(test_pp_sync_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_pp_sync_cpu COMMAND test_pp_sync_cpu)
# test_pp_runner_cpu: src/model/pp_stage_buffers.h, the buffer half of the thread-agnostic stage runners (pp_stage_runner.h; docs/pp-tp2-hybrid.md
# 7): the slot / KV-sync sizing incl. the hybrid's carry_kv = false slot, the allocate-on-the-owning-thread protocol with an injected allocator,
# and a fake two-stage call whose stages swap threads. No HIP call, no container; always runs.
add_executable(test_pp_runner_cpu test_pp_runner_cpu.cpp)
target_include_directories(test_pp_runner_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_pp_runner_cpu COMMAND test_pp_runner_cpu)

# Hybrid serving mode (docs/pp-tp2-hybrid.md, P0/P1 CPU): pure CPU unit tests of the PP-2 prefill + TP-2 decode mode's host-side
# policy. test_hybrid_sync_cpu: src/model/hybrid_sync.h, the TP-master mirror tracker (the TP shards are the truth, both stages
# mirror them: kv_valid_to / gdn_pos per stage, the stage-B MTP seed, the MTP primed-block rule) against an abstract model of
# every holder under a random walk, with an oracle and nine negative controls. test_reshard_plan_cpu: src/model/reshard_plan.h,
# the state mapping DERIVED from tp::RuleFor / RankRows (checked against every head / channel rule of the weight loader), the copy
# ranges and sizes per direction (the design's crossing-size table), the ring chunking, and ReshardRef / GatherRef against a host
# executor of the plan's strided copies. test_hybrid_budget_cpu: src/model/hybrid_budget.h, the stage-KV capacity S and the
# min-rows model against the design's tables. test_tp_tuning_scope: Tp2TuningScope / CheckTp2TuningScope (the thread-local GEMM
# tuning flag as a per-Model scope). No HIP call (HIP_VISIBLE_DEVICES=-1 hides the devices from the runtime linking
# r4dx_model_linear loads), no container; always run.
add_executable(test_hybrid_sync_cpu test_hybrid_sync_cpu.cpp)
target_include_directories(test_hybrid_sync_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_hybrid_sync_cpu COMMAND test_hybrid_sync_cpu)
add_executable(test_hybrid_budget_cpu test_hybrid_budget_cpu.cpp)
target_include_directories(test_hybrid_budget_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_hybrid_budget_cpu COMMAND test_hybrid_budget_cpu)
add_executable(test_qwen4moe_hybrid_budget_cpu test_qwen4moe_hybrid_budget_cpu.cpp)
target_include_directories(test_qwen4moe_hybrid_budget_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_qwen4moe_hybrid_budget_cpu COMMAND test_qwen4moe_hybrid_budget_cpu)
# test_batch_plan_cpu: src/model/batch_plan.h (docs/batch-decode.md): the batch slot table, one DecodeBatch step's metadata layout
# (KV slot mapping, GDN cu / cache_idx / sidx, mrope columns), the step validation and the memory figures. No HIP call; always runs.
add_executable(test_batch_plan_cpu test_batch_plan_cpu.cpp)
target_include_directories(test_batch_plan_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_batch_plan_cpu COMMAND test_batch_plan_cpu)
add_executable(test_reshard_plan_cpu test_reshard_plan_cpu.cpp)
target_link_libraries(test_reshard_plan_cpu PRIVATE r4dx_tp_shard)
add_test(NAME test_reshard_plan_cpu COMMAND test_reshard_plan_cpu)
# test_stage_load_cpu: src/model/stage_load.h (layer kinds of a stage-only load, the request validation, the resident-range check),
# embed_mirror_lease.h (the borrowed embedding mirror and its destruction-order rule) and stage_sync.h (the MTP seed rule of
# StageSetSyncState / TpAdoptPrefill), with negative controls. The device half is test_stage_load (GPU).
add_executable(test_stage_load_cpu test_stage_load_cpu.cpp)
target_include_directories(test_stage_load_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_stage_load_cpu COMMAND test_stage_load_cpu)
add_executable(test_tp_tuning_scope test_tp_tuning_scope.cpp)
target_link_libraries(test_tp_tuning_scope PRIVATE r4dx_model_linear)
add_test(NAME test_tp_tuning_scope COMMAND test_tp_tuning_scope)
set_tests_properties(test_tp_tuning_scope PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
# Hybrid mode P2 (docs/pp-tp2-hybrid.md 3, 4, 6, 9), the HIP-free half. test_live_digest_cpu: src/model/live_digest.h + live_state.h, the
# canonical digest of the LIVE state (every live KV byte moves it, no dead one does; a device-shaped holder with garbage past the rows,
# stale window slots and long conv lines digests like its host image, full and per rank) and the checksummed dump file the one-device
# gates hand a TP=1 reference state across processes. test_reshard_exec_cpu: src/model/reshard_exec.h, the executor's address
# arithmetic (RectOf, row slices, ring batches) over the real 27B plans and run as a host executor against ReshardRef, with stage B's
# longer conv lines. test_dflash_tail_cpu: src/model/dflash_tail_plan.h, the tail start on the call's 64-row grid, the capture
# bookkeeping and a simulated drafter ring (a tail-fed ring == a fully fed one). Negative controls in each; no HIP call, always run.
add_executable(test_live_digest_cpu test_live_digest_cpu.cpp)
target_link_libraries(test_live_digest_cpu PRIVATE r4dx_tp_shard)
add_test(NAME test_live_digest_cpu COMMAND test_live_digest_cpu)
add_executable(test_reshard_exec_cpu test_reshard_exec_cpu.cpp)
target_link_libraries(test_reshard_exec_cpu PRIVATE r4dx_tp_shard)
add_test(NAME test_reshard_exec_cpu COMMAND test_reshard_exec_cpu)
add_executable(test_dflash_tail_cpu test_dflash_tail_cpu.cpp)
target_include_directories(test_dflash_tail_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_dflash_tail_cpu COMMAND test_dflash_tail_cpu)
# Hybrid mode P3 step 2 (docs/pp-tp2-hybrid.md 7, 15), the HIP-free half of TpModel's hybrid. test_hybrid_dispatch_cpu:
# src/model/hybrid_dispatch.h -- the kill-switch parse, the per-card stage-KV capacity S against the design's figures, the DFlash tail plan,
# and the dispatch rule of Prefill / PrefillMultimodal with every fallback (below min rows, over S, gather budget, DFlash frontier),
# walked against an oracle through the real TpMasterTracker. test_hybrid_ring_cpu: src/model/hybrid_ring.h -- the pinned ring's
# publish / consume handshake, the host gates and the per-card lockstep loop, with two threads playing the cards (no deadlock, no slot
# refilled early, a failure frees the peer at once). No HIP call; always run.
add_executable(test_hybrid_dispatch_cpu test_hybrid_dispatch_cpu.cpp)
target_include_directories(test_hybrid_dispatch_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_hybrid_dispatch_cpu COMMAND test_hybrid_dispatch_cpu)
add_executable(test_hybrid_ring_cpu test_hybrid_ring_cpu.cpp)
target_include_directories(test_hybrid_ring_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_hybrid_ring_cpu COMMAND test_hybrid_ring_cpu)

# tool_pp_project: the CPU half of pipeline-parallel prefill Phase 0 (docs/pp-prefill.md section 8) -- the projected
# TTFT at 8k / 32k / 64k and the go rule from the two cards' stage benches and the hop bench. Built, never
# add_test()'d (it consumes measurements; tools/.../pp_phase0.ps1 runs it).
add_executable(tool_pp_project tool_pp_project.cpp)
target_include_directories(tool_pp_project PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)

# tool_pp_stage_bench / tool_pp_hop_bench: the GPU halves of Phase 0 -- per-stage cost of a cold prefill on one card
# (the PP-emulate mode, Model::PpChunkTimes: layer ranges, the host hop, DFlash injection / MTP priming), and the
# D2H / H2D bandwidth of the stage-boundary hop between the two cards. Built, never add_test()'d (they print / write
# numbers); the Phase 0 script runs them.
add_executable(tool_pp_stage_bench tool_pp_stage_bench.cpp)
target_link_libraries(tool_pp_stage_bench PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
add_executable(tool_pp_hop_bench tool_pp_hop_bench.cpp)
target_link_libraries(tool_pp_hop_bench PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)

# tool_pp_soak: the pipeline-parallel-prefill soak (docs/pp-prefill.md Phase 2, gate G2c) -- one PpModel, random prompts of
# 2k-32k tokens, each generation run monolithically on the decode Model and pipelined, tokens compared; JSON log;
# tools/pp/soak.ps1 wraps it in the TDR watch. Built, never add_test()'d (both GPUs, minutes to an hour).
add_executable(tool_pp_soak tool_pp_soak.cpp)
target_link_libraries(tool_pp_soak PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)

# test_pick_tuning: every tuning PickTuning hands out for a shape src/model/gemm_tuning_table.inc
# covers must be launchable at THIS build's kernel groups -- the table is swept at one w4a16 group
# (linear.cpp's ResolveTuning skips the rows that are not launchable at another). Host-only (no HIP call, no container), so it always runs; HIP_VISIBLE_DEVICES=1 only
# because linking r4dx_model loads the HIP runtime, which must never see device 0.
add_executable(test_pick_tuning test_pick_tuning.cpp)
target_include_directories(test_pick_tuning PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
target_link_libraries(test_pick_tuning PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
add_test(NAME test_pick_tuning COMMAND test_pick_tuning)
set_tests_properties(test_pick_tuning PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1")

# test_trellis_gemma_plan (docs/gemma4-plan.md 3.7, M1-29): host-only legality of every Gemma 4 12B trellis
# linear shape (TP = 1 and a TP = 2 rank, KB 4 and 5): the 64-row tuning is legal, PlanTrellisM256 says ok
# and agrees with libr4d's own M = 256 check. No HIP call; HIP_VISIBLE_DEVICES=-1 hides every device from
# the runtime that linking r4dx_model_linear loads.
add_executable(test_trellis_gemma_plan test_trellis_gemma_plan.cpp)
target_link_libraries(test_trellis_gemma_plan PRIVATE r4dx_model_linear)
add_test(NAME test_trellis_gemma_plan COMMAND test_trellis_gemma_plan)
set_tests_properties(test_trellis_gemma_plan PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
# /EHc-: see tests/kernels/CMakeLists.txt (an extern "C" throw is otherwise uncatchable).
if(MSVC)
  set_source_files_properties(test_trellis_gemma_plan.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# test_trellis_bench_shapes: host-only check of the Gemma shape table tool_trellis_gemm_bench's
# `--group gemma` tunes (tests/kernels/trellis_bench_shapes.hpp) against the plan / tune_gemm.py shapes.
add_executable(test_trellis_bench_shapes test_trellis_bench_shapes.cpp)
target_link_libraries(test_trellis_bench_shapes PRIVATE r4dx_model_linear)
add_test(NAME test_trellis_bench_shapes COMMAND test_trellis_bench_shapes)
set_tests_properties(test_trellis_bench_shapes PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
if(MSVC)
  set_source_files_properties(test_trellis_bench_shapes.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()

# Tensor-parallel P1 (docs/tp.md 10.1): four CPU-only tests of the TP building blocks under
# src/model/tp/ -- no HIP call, no device, no container -- so, like test_mtp_round above, plain
# add_test() with no ENVIRONMENT / SKIP_RETURN_CODE: they always run.
#   test_tp_config      ModelConfig::Shard (model_config.h)
#   test_tp_shard       RuleFor/RankRows/PlanRows/PlanCols/Gather against the converter's packers
#   test_tp_vocab_merge the vocab-split merges (tp_vocab.h) against full-row CPU references
#   test_tp_rank_worker the facade/rank hand-off and progress watchdog (tp_rank_worker.h)
# (the fifth P1 test, test_tp_host_exchange, lives in tests/core with the header it tests).
add_executable(test_tp_config test_tp_config.cpp)
target_link_libraries(test_tp_config PRIVATE r4dx_tp_shard)
add_test(NAME test_tp_config COMMAND test_tp_config)

# test_gemma_config (docs/gemma4-plan.md M1-1): GemmaConfig::FromJson on the real Huihui text_config
# (5:1 pattern asserted, every refusal), GemmaConfig::Shard rules, ModelConfig::arch, DetectArch on
# synthetic safetensors-shell headers. CPU-only, header + arch.cpp only.
add_executable(test_gemma_config test_gemma_config.cpp)
target_link_libraries(test_gemma_config PRIVATE r4dx_model_arch)
add_test(NAME test_gemma_config COMMAND test_gemma_config)

# test_qwen4moe_config (docs/qwen4moe-plan.md M1-1): Qwen4MoeConfig::FromJson on the real
# Swift-1.5-Qwen3.8-Flash-Next config (layer pattern, PLE ids, derived QSA / n-gram helpers, every refusal), and
# DetectArch / ArchName for all three arches. CPU-only, header + arch.cpp only.
add_executable(test_qwen4moe_config test_qwen4moe_config.cpp)
target_link_libraries(test_qwen4moe_config PRIVATE r4dx_model_arch)
add_test(NAME test_qwen4moe_config COMMAND test_qwen4moe_config)

# test_qwen35moe_config (docs/qwen35moe-plan.md M1): Qwen35MoeConfig::FromJson on the Ornith-1.5-122B config
# (layer pattern, MoE geometry, every refusal) and DetectArch for qwen3_5_moe. CPU-only.
add_executable(test_qwen35moe_config test_qwen35moe_config.cpp)
target_link_libraries(test_qwen35moe_config PRIVATE r4dx_model_arch)
add_test(NAME test_qwen35moe_config COMMAND test_qwen35moe_config)

# test_gemma_container (docs/gemma4-plan.md M1-19): GemmaContainer::Inspect (the CPU half of the Gemma loader --
# `__metadata__` + the tensor directory, no HIP call) on a tiny 6-layer fixture converted by the real r4dx-convert
# (when built), the real Huihui bf16.r4dx header (SKIP when absent), and option-A rotation metadata. CPU only:
# HIP_VISIBLE_DEVICES is set EMPTY, so the process cannot see a GPU at all (linking r4dx_model loads the runtime).
add_executable(test_gemma_container test_gemma_container.cpp)
target_link_libraries(test_gemma_container PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_gemma_container PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_gemma_container r4dx-convert)
endif()
add_test(NAME test_gemma_container COMMAND test_gemma_container)
if(TARGET convert_gemma_trellis)
  # part (d): the rotated trellis containers convert_gemma_trellis leaves behind (SKIP when absent).
  set_tests_properties(test_gemma_container PROPERTIES ENVIRONMENT
    "HIP_VISIBLE_DEVICES=;R4DX_GEMMA_TRELLIS_KEEP=${CMAKE_BINARY_DIR}/gemma_trellis_keep" FIXTURES_REQUIRED gemma_trellis_containers)
else()
  set_tests_properties(test_gemma_container PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=")
endif()

# test_gemma_forward_smoke (docs/gemma4-plan.md M1-20 / M1-22 smoke): the whole Gemma 4 stack on the real bf16.r4dx
# against the M0-8 reference log-probs (full_logits_gemma.py's .logprobs.f16) over the first tokens of the first KL
# segment -- KL / top-1 per KV mode, DecodeStepGreedy vs argmax(DecodeStep), a sampled step, Reset. GPU test (device 1);
# SKIP 77 while the M0-8 outputs (R4DX_GEMMA_KL_REF_DIR) or the container are missing. ctest -R gemma_forward.
# tool_gemma_rot_probe: per-layer rel L2 of a rotated Gemma container vs the unrotated one on the same layer input
# (debugging tool, not a test; GPU, one device).
add_executable(tool_gemma_rot_probe tool_gemma_rot_probe.cpp)
target_link_libraries(tool_gemma_rot_probe PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)

add_executable(test_gemma_forward_smoke test_gemma_forward_smoke.cpp)
target_link_libraries(test_gemma_forward_smoke PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
target_compile_definitions(test_gemma_forward_smoke PRIVATE R4DX_SOURCE_DIR_STR="${CMAKE_SOURCE_DIR}")
add_test(NAME gemma_forward_smoke COMMAND test_gemma_forward_smoke)
set_tests_properties(gemma_forward_smoke PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)

# test_gemma_audio (docs/gemma4-audio.md M3-2): the audio splice (GemmaModel::PrefillAudio) on a container converted with
# --audio on -- finite non-flat logits for a synthetic clip, the audio changes the output, a 30 s / 750-token clip, a
# prefill split inside the span agrees with the one-call one. GPU test (device 1); SKIP 77 while the container is missing
# (R4DX_GEMMA_AUDIO_CONTAINER). The CPU half is tests/audio. ctest -R gemma_audio.
add_executable(test_gemma_audio test_gemma_audio.cpp)
target_link_libraries(test_gemma_audio PRIVATE r4dx_model r4dx_audio r4dx_convert r4dx_core r4d_core)
add_test(NAME gemma_audio COMMAND test_gemma_audio)
set_tests_properties(gemma_audio PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
# test_gemma_vision_gpu (docs/gemma4-plan.md M2-3): the Gemma 4 vision path on an UNROTATED bf16 container converted with
# `r4dx-convert --vision on` (R4DX_GEMMA_VISION_CONTAINER) against tools/reference/gemma/vision_golden_gemma.py's golden
# (R4DX_GEMMA_VISION_GOLDEN): the embedder, layers 0 / 5 with an image block, and the multimodal prefill. NOT RUN by its
# author (GPU). SKIP 77 while the container or the golden is missing. ctest -R gemma_vision_gpu.
add_executable(test_gemma_vision_gpu test_gemma_vision_gpu.cpp)
target_link_libraries(test_gemma_vision_gpu PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
target_compile_definitions(test_gemma_vision_gpu PRIVATE R4DX_SOURCE_DIR_STR="${CMAKE_SOURCE_DIR}")
add_test(NAME gemma_vision_gpu COMMAND test_gemma_vision_gpu)
set_tests_properties(gemma_vision_gpu PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)

# test_gemma_rot_trellis (docs/gemma4-plan.md M1-31): GemmaModel on the rotated trellis containers convert_gemma_trellis
# keeps (R4DX_GEMMA_TRELLIS_KEEP), against the same checkpoint unrotated bf16 (converted here by r4dx-convert): the
# loader accepts the pair, default KV is bf16, logits track the reference, fp8 KV is finite. GPU test (device 1); NOT RUN
# by its author. SKIP 77 while the kept containers are missing. ctest -R gemma_rot_trellis.
add_executable(test_gemma_rot_trellis test_gemma_rot_trellis.cpp)
target_link_libraries(test_gemma_rot_trellis PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_gemma_rot_trellis PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_gemma_rot_trellis r4dx-convert)
endif()
add_test(NAME gemma_rot_trellis COMMAND test_gemma_rot_trellis)
set_tests_properties(gemma_rot_trellis PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "HIP_VISIBLE_DEVICES=1;R4DX_GEMMA_TRELLIS_KEEP=${CMAKE_BINARY_DIR}/gemma_trellis_keep")
if(TARGET convert_gemma_trellis)
  set_tests_properties(gemma_rot_trellis PROPERTIES FIXTURES_REQUIRED gemma_trellis_containers)
endif()
add_executable(test_tp_shard test_tp_shard.cpp)
target_link_libraries(test_tp_shard PRIVATE r4dx_tp_shard r4dx_convert)
add_test(NAME test_tp_shard COMMAND test_tp_shard)

# LFM2 (docs/lfm2-plan.md L1-1 / L1-3 / L1-4), all CPU, no HIP call, no weights:
#   test_lfm2_config     Lfm2Config::FromJson on the real LFM2.5-24B-A2B config (pattern, every refusal), Lfm2Config::Shard at TP=2,
#                        DetectArch / ResolveContainerMaxCtx for lfm2_moe and the Qwen / Gemma answers unchanged
#   test_lfm2_tp_shard   tp::RuleFor's lfm2_moe table over all 40 layers x 64 experts vs Lfm2Config::Shard, the byte plans, the TP=2 algebra
#   test_lfm2_container  the CPU half of the Lfm2Container loader (lfm2_container_info.h) on a tiny container converted by r4dx-convert
#                        (when built), header edits, and the real lfm2-l6.r4dx header (SKIP when absent)
# test_llama_config (docs/nanbeige-plan.md N1-1 / N1-2): LlamaConfig::FromJson on the Nanbeige4.3-33B config (every
# refusal, both rope spellings), LlamaConfig::Shard at TP=2, DetectArch / ResolveContainerMaxCtx for llama. CPU-only.
add_executable(test_llama_config test_llama_config.cpp)
target_link_libraries(test_llama_config PRIVATE r4dx_model_arch)
add_test(NAME test_llama_config COMMAND test_llama_config)
# test_llama_container (docs/nanbeige-plan.md N1-5): the CPU half of the LlamaContainer loader (llama_container_info.h)
# on tiny bf16 / w8a16 containers converted by r4dx-convert (when built), header edits, tp::RuleFor's Llama table and
# the TP=2 byte plans on the real geometry, and the real Nanbeige w8a16 header (SKIP when absent). CPU-only.
add_executable(test_llama_container test_llama_container.cpp)
target_link_libraries(test_llama_container PRIVATE r4dx_tp_shard r4dx_convert r4dx_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_llama_container PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_llama_container r4dx-convert)
endif()
add_test(NAME test_llama_container COMMAND test_llama_container)
# test_glimmer_config (docs/glimmer-plan.md G1-1 / G1-2): GlimmerConfig::FromJson on the Muse-Glimmer-1.5-30B
# text_config (every field, the rhythm, the NoPE globals, every refusal), GlimmerConfig::Shard at TP=2 on the real
# geometry, ToModelConfig, DetectArch for muse_glimmer. CPU-only.
add_executable(test_glimmer_config test_glimmer_config.cpp)
target_link_libraries(test_glimmer_config PRIVATE r4dx_model_arch)
add_test(NAME test_glimmer_config COMMAND test_glimmer_config)
# test_glimmer_container (docs/glimmer-plan.md G1-5): the CPU half of the GlimmerContainer loader
# (glimmer_container_info.h) on synthetic metadata, on a tiny bf16 container converted by r4dx-convert (when built),
# header corruptions, and tp::RuleFor's Glimmer table on the real geometry. CPU-only.
add_executable(test_glimmer_container test_glimmer_container.cpp)
target_link_libraries(test_glimmer_container PRIVATE r4dx_tp_shard r4dx_convert r4dx_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_glimmer_container PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_glimmer_container r4dx-convert)
endif()
add_test(NAME test_glimmer_container COMMAND test_glimmer_container)

add_executable(test_lfm2_config test_lfm2_config.cpp)
target_link_libraries(test_lfm2_config PRIVATE r4dx_model_arch)
add_test(NAME test_lfm2_config COMMAND test_lfm2_config)
add_executable(test_lfm2_tp_shard test_lfm2_tp_shard.cpp)
target_link_libraries(test_lfm2_tp_shard PRIVATE r4dx_tp_shard)
add_test(NAME test_lfm2_tp_shard COMMAND test_lfm2_tp_shard)
add_executable(test_lfm2_container test_lfm2_container.cpp)
target_link_libraries(test_lfm2_container PRIVATE r4dx_tp_shard r4dx_convert r4dx_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_lfm2_container PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_lfm2_container r4dx-convert)
endif()
add_test(NAME test_lfm2_container COMMAND test_lfm2_container)

# LFM2 model GPU tests (docs/lfm2-plan.md L1-8 / L1-9 / L1-10), ONE device, SKIP 77 without their data. NOT run by their author.
#   lfm2_layer_golden   test_lfm2_layers.cpp: Lfm2Model's layers 0 / 2 / 3, the FFN alone, the ShortConv state carry, q/k norm +
#                       rope, embed / final norm / tied head on the real lfm2-l6.r4dx vs layer_golden_lfm2.py's goldens
#                       (R4DX_LFM2_GOLDEN_DIR, R4DX_LFM2_L6_CONTAINER)
#   lfm2_tiny_e2e       test_lfm2_tiny_e2e.cpp: the whole stack on the tiny fixture (R4DX_LFM2_TINY_DIR) vs Lfm2Reference logits at
#                       TP=1 and TP=2 (--tp-mode emulate), determinism, checkpoint / restore, greedy / sampled
# ctest -R "lfm2_layer|lfm2_tiny"
add_executable(test_lfm2_layers test_lfm2_layers.cpp)
target_link_libraries(test_lfm2_layers PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
target_compile_definitions(test_lfm2_layers PRIVATE R4DX_LFM2_GOLDEN_DIR="${CMAKE_SOURCE_DIR}/tools/reference/golden_out/lfm2")
add_test(NAME lfm2_layer_golden COMMAND test_lfm2_layers)
set_tests_properties(lfm2_layer_golden PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
#   llama_tiny_e2e      test_llama_tiny_e2e.cpp (docs/nanbeige-plan.md N1-11): the dense Llama stack on its tiny fixture
#                       (R4DX_LLAMA_TINY_DIR) vs stock-HF logits, bf16 and w8a16, TP=1 / TP=2 emulate (real with
#                       R4DX_LLAMA_TINY_TP_REAL=1), determinism, checkpoint / restore, greedy / sampled, a layer's debug taps
add_executable(test_llama_tiny_e2e test_llama_tiny_e2e.cpp)
target_link_libraries(test_llama_tiny_e2e PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
add_test(NAME llama_tiny_e2e COMMAND test_llama_tiny_e2e)
set_tests_properties(llama_tiny_e2e PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
#   glimmer_tiny_e2e    test_glimmer_tiny_e2e.cpp (docs/glimmer-plan.md G1-9 / G1-11): the Muse Glimmer 1.5 stack on a
#                       tiny synthetic checkpoint converted in-test by r4dx-convert (no Python, no HF goldens): layers 0
#                       (sliding) and 3 (global) vs an fp32 CPU reference of the exact HF math, LoadTextModel TP=1
#                       determinism / greedy / checkpoint, TP=2 emulate agreement. GPU test, one device.
add_executable(test_glimmer_tiny_e2e test_glimmer_tiny_e2e.cpp)
target_link_libraries(test_glimmer_tiny_e2e PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_glimmer_tiny_e2e PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_glimmer_tiny_e2e r4dx-convert)
endif()
add_test(NAME glimmer_tiny_e2e COMMAND test_glimmer_tiny_e2e)
set_tests_properties(glimmer_tiny_e2e PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
#   glimmer_dflash_e2e  test_glimmer_dflash_e2e.cpp (docs/glimmer-plan.md G1-11): Muse Glimmer 1.5 + its speculative
#                       drafter, on tiny synthetic fixtures converted in-test by r4dx-convert (no Python, no HF
#                       goldens): a tiny DFlash2DraftModel HF dir converts via --dflash-hf, the DFlash round (greedy and
#                       sampled) emits exactly what the same number of plain steps would, the injection toggle throws /
#                       recovers. GPU test, one device.
add_executable(test_glimmer_dflash_e2e test_glimmer_dflash_e2e.cpp)
target_link_libraries(test_glimmer_dflash_e2e PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_glimmer_dflash_e2e PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_glimmer_dflash_e2e r4dx-convert)
endif()
add_test(NAME glimmer_dflash_e2e COMMAND test_glimmer_dflash_e2e)
set_tests_properties(glimmer_dflash_e2e PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
add_executable(test_lfm2_tiny_e2e test_lfm2_tiny_e2e.cpp)
target_link_libraries(test_lfm2_tiny_e2e PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
add_test(NAME lfm2_tiny_e2e COMMAND test_lfm2_tiny_e2e)
set_tests_properties(lfm2_tiny_e2e PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
#   lfm2_tiny_trellis   test_lfm2_tiny_trellis.cpp (L3-8): the tiny fixture as a TRELLIS container (R4DX_LFM2_TINY_TRELLIS_DIR,
#                       tools/reference/lfm2/tiny_trellis_golden.py) at TP=1 vs the dequantized fp32 truth, per-slot vs sorted
#                       MoE on trellis experts, determinism, checkpoint / restore, the TP=2 / --layout bf16 refusals
add_executable(test_lfm2_tiny_trellis test_lfm2_tiny_trellis.cpp)
target_link_libraries(test_lfm2_tiny_trellis PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
add_test(NAME lfm2_tiny_trellis COMMAND test_lfm2_tiny_trellis)
set_tests_properties(lfm2_tiny_trellis PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
#   lfm2_trellis_shapes test_lfm2_trellis_shapes.cpp (L3-8): ApplyLinear on synthetic trellis linears of the REAL LFM2 shapes
#                       (K 2048 / 1536 / 11776, the two-part gate_ups) at KB 4 / 5 vs tests/kernels/trellis_ref.hpp, row identity
add_executable(test_lfm2_trellis_shapes test_lfm2_trellis_shapes.cpp)
target_link_libraries(test_lfm2_trellis_shapes PRIVATE r4dx_model r4dx_core r4d_core)
target_include_directories(test_lfm2_trellis_shapes PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)
add_test(NAME lfm2_trellis_shapes COMMAND test_lfm2_trellis_shapes)
set_tests_properties(lfm2_trellis_shapes PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)

# ---- W8A16 (docs/w8a16.md 7.1 / 7.3, lane W3) ------------------------------------------------------------------------
# CPU (no HIP call; HIP_VISIBLE_DEVICES=-1 hides every device from the runtime linking r4dx_model_linear loads):
#   model_w8a16_meta     w8a16_meta.h's strict quant.w8a16 parse, the 6.3 refusals without a device (rule 1, the v1 TP rule,
#                        rule 2 against the kernel exports, rule 3 sizes), Layout::kW8a16 = 5, and the tiny w8a16 container's
#                        header / tensor spans (R4DX_LFM2_TINY_W8A16_DIR; that section SKIPs when absent)
#   model_w8a16_tuning   PickTuning(kW8a16) legal for every LFM2 TP=1 / TP=2-rank shape, M = 2..16 on the M = 1 row, the 4.5 fallback
# GPU (one device; NOT RUN by their author; SKIP 77 without their data):
#   model_w8a16_linear   ApplyLinear on w8a16 linears of the real LFM2 shapes vs DequantW8a16 (M up to 256: the 64-row chunking), row
#                        identity, determinism; the loader path on the tiny container and the per-linear bf16 fallback
#   lfm2_tiny_w8a16      the tiny lfm2_moe checkpoint as a w8a16 container end to end (feed, determinism, checkpoint, per-slot ==
#                        sorted, refusals on doctored copies, a mixed bf16 + w8a16-experts container converted at test time)
add_executable(test_w8a16_meta test_w8a16_meta.cpp)
target_link_libraries(test_w8a16_meta PRIVATE r4dx_model_linear r4dx_tp_shard r4dx_convert r4dx_core)
add_test(NAME model_w8a16_meta COMMAND test_w8a16_meta)
set_tests_properties(model_w8a16_meta PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
add_executable(test_w8a16_tuning test_w8a16_tuning.cpp)
target_link_libraries(test_w8a16_tuning PRIVATE r4dx_model_linear)
add_test(NAME model_w8a16_tuning COMMAND test_w8a16_tuning)
set_tests_properties(model_w8a16_tuning PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1")
# /EHc-: PickTuning's refusals are C++ throws, but the illegal-shape rows also reach the extern "C" kernel exports' module.
if(MSVC)
  set_source_files_properties(test_w8a16_meta.cpp test_w8a16_tuning.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()
add_executable(test_w8a16_linear test_w8a16_linear.cpp)
target_link_libraries(test_w8a16_linear PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
add_test(NAME model_w8a16_linear COMMAND test_w8a16_linear)
set_tests_properties(model_w8a16_linear PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
if(MSVC)
  set_source_files_properties(test_w8a16_linear.cpp PROPERTIES COMPILE_OPTIONS "/EHc-")
endif()
add_executable(test_lfm2_tiny_w8a16 test_lfm2_tiny_w8a16.cpp)
target_link_libraries(test_lfm2_tiny_w8a16 PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_lfm2_tiny_w8a16 PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_lfm2_tiny_w8a16 r4dx-convert)
endif()
add_test(NAME lfm2_tiny_w8a16 COMMAND test_lfm2_tiny_w8a16)
set_tests_properties(lfm2_tiny_w8a16 PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)

# test_gemma_tp_shard (docs/gemma4-plan.md M1b-1): the Gemma 4 TP=2 sharding contract on the real 12B config -- tp::RuleFor's
# Gemma table vs GemmaConfig::Shard, the byte plans (bf16 / w4a16 / trellis) partition every linear, and a tiny-model
# algebra check that the sharded forward equals the unsharded one. CPU only, no HIP, no container.
add_executable(test_gemma_tp_shard test_gemma_tp_shard.cpp)
target_link_libraries(test_gemma_tp_shard PRIVATE r4dx_tp_shard)
add_test(NAME test_gemma_tp_shard COMMAND test_gemma_tp_shard)

# test_gemma_dflash_tp (docs/gemma4-plan.md, docs/tp.md Gemma section): Gemma DFlash under --tp 2. BOTH GPUs, LABEL tp2gpu, opt-in
# like test_tp_real_vs_emulation (SKIP 77 unless R4DX_TP2GPU=1 and two devices are visible). Never run while another job owns a GPU.
add_executable(test_gemma_dflash_tp test_gemma_dflash_tp.cpp)
target_link_libraries(test_gemma_dflash_tp PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
target_compile_definitions(test_gemma_dflash_tp PRIVATE R4DX_SOURCE_DIR_STR="${CMAKE_SOURCE_DIR}")
add_test(NAME test_gemma_dflash_tp COMMAND test_gemma_dflash_tp)
set_tests_properties(test_gemma_dflash_tp PROPERTIES LABELS tp2gpu SKIP_RETURN_CODE 77)

# test_gemma_vision_tp (docs/gemma4-plan.md, docs/tp.md Gemma section): Gemma vision + audio under --tp 2 vs TP=1. BOTH GPUs, LABEL
# tp2gpu, opt-in (SKIP 77 unless R4DX_TP2GPU=1 and two devices are visible). Written, not run by its author.
add_executable(test_gemma_vision_tp test_gemma_vision_tp.cpp)
target_link_libraries(test_gemma_vision_tp PRIVATE r4dx_model r4dx_audio r4dx_convert r4dx_core r4d_core)
add_test(NAME test_gemma_vision_tp COMMAND test_gemma_vision_tp)
set_tests_properties(test_gemma_vision_tp PROPERTIES LABELS tp2gpu SKIP_RETURN_CODE 77)

# test_rotation_meta: quant2's `__metadata__.rotation` parse (src/model/rotation_meta.h, header-only
# and HIP-free) and the TP slicing of the rotation.* tensors (docs/quant2.md section 3.1). CPU-only
# like the TP tests above; r4dx_tp_shard supplies src/model + third_party on the include path.
add_executable(test_rotation_meta test_rotation_meta.cpp)
target_link_libraries(test_rotation_meta PRIVATE r4dx_tp_shard)
add_test(NAME test_rotation_meta COMMAND test_rotation_meta)

# test_w4a16_group_meta: quant2 Q3's `__metadata__.quant.w4a16.groups` parse and scale-tensor names
# (src/model/w4a16_group_meta.h, header-only and HIP-free), read back from r4dx-convert's own
# W4a16GroupRules, and each group's TP=2 wsz slices (docs/quant2.md section 5.1). CPU-only, like
# test_rotation_meta; r4dx_convert supplies the converter headers and its kW4A16Group.
add_executable(test_w4a16_group_meta test_w4a16_group_meta.cpp)
target_link_libraries(test_w4a16_group_meta PRIVATE r4dx_tp_shard r4dx_convert)
add_test(NAME test_w4a16_group_meta COMMAND test_w4a16_group_meta)

# tp_vocab.h includes the HIP-free r4dx/kernels/summary_sampler.hpp; an include dir is the whole
# coupling (linking r4dx_kernels would drag in its hipcc object for nothing).
add_executable(test_tp_vocab_merge test_tp_vocab_merge.cpp)
target_include_directories(test_tp_vocab_merge PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model
                                                       ${CMAKE_SOURCE_DIR}/src/kernels/include)
add_test(NAME test_tp_vocab_merge COMMAND test_tp_vocab_merge)

add_executable(test_tp_rank_worker test_tp_rank_worker.cpp)
target_include_directories(test_tp_rank_worker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model)
add_test(NAME test_tp_rank_worker COMMAND test_tp_rank_worker)

# test_dflash_draft_weights: task A1 item 3's CPU-only DflashDraftWeights loader stub
# (src/model/dflash_draft_weights.h -- metadata + tensor directory, no device upload). Links only
# r4dx_convert (header-only: SafetensorsReader, GgufReader, dflash2_container writer helpers used
# to build the test's own tiny fixture container) + r4dx_core (bf16 conversions) -- deliberately
# NOT r4dx_model, and it makes no HIP *call*, so it keeps the "always runs, no
# ENVIRONMENT/SKIP_RETURN_CODE" pattern of test_mtp_round above. (r4dx_core does INTERFACE-link
# r4d_core/r4dx_hip_runtime, and since Milestone 11 this test needs that: dflash_draft_weights.h
# calls r4d_gemm_w4a16_nt_m64_group() through quant_linear.h's CheckW4a16Group, which is a host
# function -- no device required.)
add_executable(test_dflash_draft_weights test_dflash_draft_weights.cpp)
target_include_directories(test_dflash_draft_weights PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model
                                                             ${CMAKE_SOURCE_DIR}/src/kernels/include)
target_link_libraries(test_dflash_draft_weights PRIVATE r4dx_convert r4dx_core)
target_compile_definitions(test_dflash_draft_weights PRIVATE
  R4DX_CONVERT_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../convert/fixtures")
add_test(NAME test_dflash_draft_weights COMMAND test_dflash_draft_weights)

# test_dflash_hf_weights (docs/gemma4-plan.md D-3 / D-5): the loader reads a `r4dx-convert --dflash-hf` container --
# block 16, 6 target layers, softcap / embed_scale / variant, per-layer pattern -- and defaults when they are absent. CPU-only.
add_executable(test_dflash_hf_weights test_dflash_hf_weights.cpp)
target_include_directories(test_dflash_hf_weights PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/model
                                                          ${CMAKE_SOURCE_DIR}/src/kernels/include)
target_link_libraries(test_dflash_hf_weights PRIVATE r4dx_convert r4dx_core)
add_test(NAME test_dflash_hf_weights COMMAND test_dflash_hf_weights)

# test_keep_bf16 (Milestone 11, docs/validation.md "Milestone 11 / sensitivity"): converts a real
# 4-layer container with `r4dx-convert --keep-bf16 <regex>` and checks that exactly the matched
# linears load as bf16 while the rest load as w4a16, and that the mixed-layout model generates. Not
# in R4DX_MODEL_TESTS above because it needs the r4dx-convert TARGET (it runs the binary), which
# R4DX_BUILD_CONVERT can switch off; otherwise it follows the same conventions (device 1, SKIP 77
# when the HF checkpoint this machine may not have is absent).
if(TARGET r4dx-convert)
  add_executable(test_keep_bf16 test_keep_bf16.cpp)
  target_link_libraries(test_keep_bf16 PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
  target_compile_definitions(test_keep_bf16 PRIVATE
    R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_keep_bf16 r4dx-convert)
  add_test(NAME test_keep_bf16 COMMAND test_keep_bf16)
  set_tests_properties(test_keep_bf16 PROPERTIES
    ENVIRONMENT "HIP_VISIBLE_DEVICES=1"
    SKIP_RETURN_CODE 77
  )
endif()

# tests/model/attention/: golden test for r4dx::model::attention::AttentionLayer, created
# standalone by that component before this file existed -- see its own CMakeLists.txt header note.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/attention/CMakeLists.txt")
  add_subdirectory(attention)
endif()

# tests/model/qwen4moe/: glob-registered tests of the qwen4_moe arch (docs/qwen4moe-plan.md).
add_subdirectory(qwen4moe)
add_subdirectory(qwen35moe)

# ---- inkling2_loop (docs/inkling2-plan.md 5) ------------------------------------------------------------------------
#   test_inkling2_config   CPU: Inkling2Config on the real and tiny config.json, the 48-visit table and its cache slots,
#                          Shard(2, r), ResolveMaxCtx / ResolveContainerMaxCtx, DetectArch for inkling2_loop. Always runs.
#   test_inkling2_mxfp8    CPU: mxfp8_meta.h's refusals, Layout::kMxfp8, the TP=2 byte plans of mxfp8 linears (gathered
#                          == the converter's packers on the slice) for inkling2's shard rules. Always runs.
#   inkling2_tiny_e2e      GPU (WRITTEN, NOT YET RUN): the tiny checkpoint converted bf16 + mxfp8 (by this build's
#                          r4dx-convert, at test time) vs HF fp32 logits, TP=1 and TP=2 emulate; device 1, label
#                          inkling2_gpu, SKIP 77 without the fixture's inputs.
#   inkling2_tiny_e2e_tp2  the same binary with --tp2-real: TP=2 over both GPUs (tp2gpu: tests\run_tests.ps1 -TwoGpu).
add_executable(test_inkling2_config test_inkling2_config.cpp)
target_link_libraries(test_inkling2_config PRIVATE r4dx_model_arch)
add_test(NAME test_inkling2_config COMMAND test_inkling2_config)

add_executable(test_nemochonk_config test_nemochonk_config.cpp)
target_link_libraries(test_nemochonk_config PRIVATE r4dx_model_arch)
add_test(NAME test_nemochonk_config COMMAND test_nemochonk_config)

add_executable(test_nemochonk_container test_nemochonk_container.cpp)
target_link_libraries(test_nemochonk_container PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_nemochonk_container PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_nemochonk_container r4dx-convert)
endif()
add_test(NAME test_nemochonk_container COMMAND test_nemochonk_container)
set_tests_properties(test_nemochonk_container PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)

add_executable(test_nemochonk_tiny_e2e test_nemochonk_tiny_e2e.cpp)
target_link_libraries(test_nemochonk_tiny_e2e PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_nemochonk_tiny_e2e PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_nemochonk_tiny_e2e r4dx-convert)
endif()
add_test(NAME test_nemochonk_tiny_e2e COMMAND test_nemochonk_tiny_e2e)
set_tests_properties(test_nemochonk_tiny_e2e PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77)
add_executable(test_inkling2_mxfp8 test_inkling2_mxfp8.cpp)
target_link_libraries(test_inkling2_mxfp8 PRIVATE r4dx_model_linear r4dx_tp_shard r4dx_convert r4dx_core)
add_test(NAME test_inkling2_mxfp8 COMMAND test_inkling2_mxfp8)
add_executable(test_inkling2_tiny_e2e test_inkling2_tiny_e2e.cpp)
target_link_libraries(test_inkling2_tiny_e2e PRIVATE r4dx_model r4dx_convert r4dx_core r4d_core)
if(TARGET r4dx-convert)
  target_compile_definitions(test_inkling2_tiny_e2e PRIVATE R4DX_CONVERT_EXE="$<TARGET_FILE:r4dx-convert>")
  add_dependencies(test_inkling2_tiny_e2e r4dx-convert)
endif()
add_test(NAME inkling2_tiny_e2e COMMAND test_inkling2_tiny_e2e)
set_tests_properties(inkling2_tiny_e2e PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=1" SKIP_RETURN_CODE 77 LABELS inkling2_gpu)
add_test(NAME inkling2_tiny_e2e_tp2 COMMAND test_inkling2_tiny_e2e --tp2-real)
set_tests_properties(inkling2_tiny_e2e_tp2 PROPERTIES SKIP_RETURN_CODE 77 LABELS tp2gpu)
#   test_inkling2_cpu_graph  CPU: the Inkling2Model graph (visit table, block-state pool, pass restarts, messages, conv / KV
#                          per slot, chunked prefill) on the CPU with inkling2_ref.hpp, on the tiny bf16 container
#                          (%TEMP%\r4dx_inkling2_tiny_e2e, R4DX_INKLING2_TINY_DIR) vs HF fp32 logits. SKIP 77 without it.
add_executable(test_inkling2_cpu_graph test_inkling2_cpu_graph.cpp)
target_link_libraries(test_inkling2_cpu_graph PRIVATE r4dx_model_arch r4dx_convert)
target_include_directories(test_inkling2_cpu_graph PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/include")
add_test(NAME test_inkling2_cpu_graph COMMAND test_inkling2_cpu_graph)
set_tests_properties(test_inkling2_cpu_graph PROPERTIES SKIP_RETURN_CODE 77)
