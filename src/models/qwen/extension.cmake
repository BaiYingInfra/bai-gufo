# Qwen3.8-27B model extension.

bainova_extension_target(
  NAME bainova_qwen
  SOURCES
    continuation_layout.cpp
    oracles.cpp
    state.cpp
    weights.cpp
    ssm.cpp
    forward.cpp
    modules/attention.cpp
    modules/embed.cpp
    modules/ffn.cpp
    modules/norm.cpp
    modules/quant_gemm.cpp
    modules/residual.cpp
    modules/rope.cpp
    modules/ssm.cpp
    modules/unembed.cpp
    generator.cpp
    mtp_reference.cpp
    dflash_weights.cpp
    probe.cpp
    continuation_identity.cpp
    extension.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
    bainova_qwen_config
    bainova_qwen_control_tokens
    bainova_qwen_hip_common
    bainova_qwen_text
)

if(TARGET bainova_qwen)
  target_include_directories(bainova_qwen PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()

bainova_extension_target(
  NAME bainova_qwen_hip
  SOURCES
    continuation_adapter.cpp
    hip/arena.cpp
    hip/batched_decode.cpp
    hip/decode.cpp
    hip/decode_step.cpp
    hip/executor.cpp
    hip/lora.cpp
    hip/model_loader.cpp
    hip/prefill.cpp
    hip/prefill_chunk.cpp
    hip/prompt_hidden_buffer.cpp
    hip/qwen_speculative_verifier.cpp
    hip/ssm_replay.cpp
    hip/mtp/model.cpp
    hip/mtp/executor.cpp
    hip/mtp/backend.cpp
    hip/dflash/model.cpp
    hip/dflash/executor.cpp
    hip/dflash/batch.cpp
    hip/dflash/backend.cpp
    runner.cpp
    drivers.cpp
    provider.cpp
  LINK_LIBRARIES
    bainova_qwen
    bainova_cache_hip
    bainova::qwen_family
    bainova_compare
    hip::host
)

if(TARGET bainova_qwen_hip)
  bainova_extension_hip_sources(bainova_qwen_hip
    SOURCES
      hip/attention.hip
  )
  target_compile_definitions(bainova_qwen_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(bainova_qwen_hip SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
  target_include_directories(bainova_qwen_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()

if(TARGET bainova_qwen_hip)
  add_library(bainova_qwen27b INTERFACE)
  target_link_libraries(bainova_qwen27b INTERFACE bainova_qwen_hip)
elseif(TARGET bainova_qwen)
  add_library(bainova_qwen27b INTERFACE)
  target_link_libraries(bainova_qwen27b INTERFACE bainova_qwen)
endif()

set(BAINOVA_QWEN_LIBRARIES
  bainova_qwen27b
  bainova_qwen_config
  bainova_qwen_control_tokens
  bainova_qwen_draft_vocab
  bainova_qwen_hip_common
  bainova_qwen_text
  bainova_qwen_vision
  CACHE INTERNAL "Qwen libraries a test or tool links")

if (ENGINE_ENABLE_HIP AND BAINOVA_BUILD_TOOLS)
  add_executable(qwen27b_continuation_probe EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/qwen27b/continuation_probe.cpp)
  target_link_libraries(qwen27b_continuation_probe PRIVATE ${BAINOVA_QWEN_LIBRARIES})
  add_executable(qwen27b_verify_sweep EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qwen27b/verify_sweep/sweep.hip)
  target_link_libraries(qwen27b_verify_sweep PRIVATE ${BAINOVA_QWEN_LIBRARIES} hip::device)
endif()
