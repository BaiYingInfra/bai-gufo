# The shared qwen4exp engine. Built only when a model extension links it.

# HIP-free parts: continuation layout and disk-cache identity, bench YaRN,
# the TP=2 weight partition and RDMA GID selection.
add_library(bainova_qwen_qwen4exp_engine_host STATIC EXCLUDE_FROM_ALL
  bench_yarn.cpp
  continuation_identity.cpp
  continuation_layout.cpp
  distributed/rdma_gid.cpp
  distributed/tp_partition.cpp
  weight_source.cpp)
set_target_properties(bainova_qwen_qwen4exp_engine_host PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(bainova_qwen_qwen4exp_engine_host PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(bainova_qwen_qwen4exp_engine_host PUBLIC
  bainova_core
  bainova_qwen_qwen4exp_model
  bainova_qwen_text)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

set(QWEN4EXP_ENGINE_HIP_SOURCES
  rocm/dflash2.hip
  rocm/draft_head.hip.cpp
  rocm/kernels.hip.cpp
  rocm/kernels_attention.hip.cpp
  rocm/kernels_gdn.hip.cpp
  rocm/kernels_gemm.hip.cpp
  rocm/kernels_small_gemm.hip.cpp
  rocm/kernels_moe.hip.cpp
  rocm/w8a8_wave64.hip)
add_library(bainova_qwen_qwen4exp_engine STATIC EXCLUDE_FROM_ALL
  continuation_adapter.cpp
  dflash2.cpp
  drivers.cpp
  engine.cpp
  engine_lora.cpp
  rocm/batch.cpp
  rocm/blaslt.cpp
  rocm/device_model.cpp
  rocm/executor.cpp
  rocm/executor_layers.cpp
  rocm/executor_passes.cpp
  rocm/stages.cpp
  runner.cpp
  ${QWEN4EXP_ENGINE_HIP_SOURCES})
set_source_files_properties(${QWEN4EXP_ENGINE_HIP_SOURCES}
  TARGET_DIRECTORY bainova_qwen_qwen4exp_engine
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(rocm/w8a8_wave64.hip
  TARGET_DIRECTORY bainova_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
# The draft head quantizer keeps ggml's IEEE single-precision rounding.
set_source_files_properties(rocm/draft_head.hip.cpp
  TARGET_DIRECTORY bainova_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS
  "${BAINOVA_CLANG_OPTION}-fno-fast-math;${BAINOVA_CLANG_OPTION}-ffp-contract=off")
set_target_properties(bainova_qwen_qwen4exp_engine PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(bainova_qwen_qwen4exp_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2>
  $<$<COMPILE_LANGUAGE:HIP>:${BAINOVA_CLANG_OPTION}-O3;${BAINOVA_CLANG_OPTION}-ffast-math;${BAINOVA_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_include_directories(bainova_qwen_qwen4exp_engine SYSTEM PUBLIC
  ${HIPCUB_INCLUDE_DIR}
  ${ROCPRIM_INCLUDE_DIR}
  ${ROCWMMA_INCLUDE_DIR})
target_include_directories(bainova_qwen_qwen4exp_engine PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(bainova_qwen_qwen4exp_engine PUBLIC
  bainova_platform
  bainova_qwen_qwen4exp_engine_host
  bainova_qwen_qwen4exp_kernels
  bainova_qwen_qwen4exp_mmq
  bainova_qwen_qwen4exp_model
  bainova_qwen_kernels
  bainova_qwen_vision
  bainova_qwen_text
  bainova_qwen_draft_vocab
  bainova_qwen_hip_common
  bainova_cache_hip
  bainova_compare
  hip::host
  roc::hipblas
  roc::hipblaslt)
