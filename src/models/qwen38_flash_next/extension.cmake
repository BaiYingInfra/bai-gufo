# Qwen3.8-Flash-Next model extension: the shared qwen4exp engine
# (src/families/qwen/qwen4exp_engine) bound to this model's ModelTraits
# (traits.cpp) and operator table (kernels/rocm/model_ops.hip.cpp).

bainova_extension_target(
  NAME bainova_qwen38_flash_next
  SOURCES
    probe.cpp
    traits.cpp
    extension.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
    bainova_qwen_qwen4exp_model
    bainova_qwen_qwen4exp_engine_host
    Threads::Threads
)

if(TARGET bainova_qwen38_flash_next)
  target_include_directories(bainova_qwen38_flash_next PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()
# Extensions that list qwen38_flash_next in `depends` link these: the host
# library (probes, traits) and, in HIP builds, the runtime.
# Dependents should include only the experimental public headers under
# include/bainova/ext/families/qwen/ (SURFACE, from bainova_ext_runtime).
# TODO: export a narrower include set than ${PROJECT_SOURCE_DIR}. An export
# is an ALIAS of the implementation target, whose PUBLIC root the in-tree tests
# rely on, so narrowing needs a separate interface target; until then
# dependents also see private Bainova headers through these exports.
bainova_extension_export(TARGET bainova_qwen38_flash_next NAME qwen38_flash_next)

bainova_extension_target(
  NAME bainova_qwen38_flash_next_hip
  SOURCES
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    bainova_qwen38_flash_next
    bainova_qwen_qwen4exp_engine
    bainova_qwen_qwen4exp_kernels
    hip::host
)

if(TARGET bainova_qwen38_flash_next_hip)
  bainova_extension_hip_sources(bainova_qwen38_flash_next_hip
    SOURCES
      kernels/rocm/model_ops.hip.cpp
  )
  # The family kernels instantiated in model_ops.hip.cpp compile with the
  # engine's options (src/families/qwen/qwen4exp_engine/CMakeLists.txt).
  target_compile_options(bainova_qwen38_flash_next_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:${BAINOVA_CLANG_OPTION}-O3;${BAINOVA_CLANG_OPTION}-ffast-math;${BAINOVA_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(bainova_qwen38_flash_next_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()
bainova_extension_export(TARGET bainova_qwen38_flash_next_hip NAME qwen38_flash_next_hip)
