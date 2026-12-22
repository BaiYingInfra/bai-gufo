# Qwen3-Reranker-0.6B model extension.

# Host-only: configuration, probe, prompt template and tokenization. No HIP, so
# diagnostics, probes and the prompt tests work on machines without a GPU.
bainova_extension_target(
  NAME bainova_qwen3_reranker
  SOURCES
    config.cpp
    probe.cpp
    prompt.cpp
    extension.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
    bainova::qwen_family
)
if(TARGET bainova_qwen3_reranker)
  target_include_directories(bainova_qwen3_reranker PUBLIC ${PROJECT_SOURCE_DIR})
endif()

# The engine, runner and provider registration.
bainova_extension_target(
  NAME bainova_qwen3_reranker_hip
  SOURCES
    engine.cpp
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    bainova_qwen3_reranker
    bainova_core
    bainova_ext_hip
    hip::host
)
if(TARGET bainova_qwen3_reranker_hip)
  bainova_extension_hip_sources(bainova_qwen3_reranker_hip SOURCES hip/kernels.hip)
endif()

bainova_extension_target(
  NAME qwen3_reranker_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES bainova_qwen3_reranker
)
bainova_extension_target(
  NAME qwen3_reranker_prompt_test
  SOURCES tests/prompt_test.cpp
  LINK_LIBRARIES bainova_qwen3_reranker bainova_test_source_path
)

# GPU test of the accuracy and exactness guarantees (CTest with the model in
# BAINOVA_QWEN3_RERANKER_MODEL), and the margin dumper behind the byte gate and the
# timings.
bainova_extension_target(
  NAME qwen3_reranker_engine_test
  SOURCES tests/engine_test.cpp
  LINK_LIBRARIES bainova_qwen3_reranker_hip bainova_test_source_path
)
bainova_extension_target(
  NAME qwen3_reranker_bench
  SOURCES tests/bench/bench.cpp
  LINK_LIBRARIES bainova_qwen3_reranker_hip
)

foreach(test IN ITEMS qwen3_reranker_prompt_test qwen3_reranker_engine_test)
  if(TARGET ${test})
    target_compile_definitions(${test} PRIVATE
      QWEN3_RERANKER_GOLDENS_DIR="${BAINOVA_EXTENSION_BUILD_ROOT}/tests/goldens")
  endif()
endforeach()

if(TARGET qwen3_reranker_probe_test)
  add_test(NAME qwen3_reranker.probe COMMAND qwen3_reranker_probe_test)
  set_tests_properties(qwen3_reranker.probe PROPERTIES LABELS qwen3-reranker)
endif()
if(TARGET qwen3_reranker_prompt_test)
  # Render checks without a model; with BAINOVA_QWEN3_RERANKER_MODEL (Devlab's
  # qwen3-reranker-gpu run) also every golden pair's token ids.
  add_test(NAME qwen3_reranker.prompt COMMAND qwen3_reranker_prompt_test)
  set_tests_properties(qwen3_reranker.prompt PROPERTIES
    LABELS "qwen3-reranker;qwen3-reranker-gpu")
endif()
if(TARGET qwen3_reranker_engine_test)
  add_test(NAME qwen3_reranker.engine COMMAND qwen3_reranker_engine_test --full)
  set_tests_properties(qwen3_reranker.engine PROPERTIES
    LABELS "gpu;hip;rdna35;qwen3-reranker-gpu;quality;external-model"
    RESOURCE_LOCK qwen3_reranker_model
    SKIP_RETURN_CODE 77)
endif()
