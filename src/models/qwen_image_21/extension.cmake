# Qwen-Image-2.1 extension.

bainova_extension_target(
  NAME bainova_qwen_image_21
  SOURCES
    image.cpp
    weights.cpp
    tokenizer.cpp
    lora.cpp
    extension.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
    bainova_qwen_text
    ICU::i18n
)

if(TARGET bainova_qwen_image_21)
  target_include_directories(bainova_qwen_image_21 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()

bainova_extension_target(
  NAME bainova_qwen_image_21_hip
  SOURCES
    provider.cpp
  LINK_LIBRARIES
    bainova_qwen_image_21
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET bainova_qwen_image_21_hip)
  bainova_extension_hip_sources(bainova_qwen_image_21_hip
    SOURCES
      hip/kernels.hip
      hip/attention.hip
      hip/dense.hip
      hip/convolution.hip
      hip/pipeline.cpp
      hip/blas.cpp
      hip/memory.cpp
  )
  target_compile_definitions(bainova_qwen_image_21_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_compile_options(bainova_qwen_image_21_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${BAINOVA_CLANG_OPTION}-O3;${BAINOVA_CLANG_OPTION}-ffp-contract=off>)
  set_source_files_properties(${BAINOVA_EXTENSION_BUILD_ROOT}/hip/attention.hip PROPERTIES
    COMPILE_OPTIONS
    "-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
  target_include_directories(bainova_qwen_image_21_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
    ${BAINOVA_EXTENSION_BUILD_ROOT}/hip
  )
endif()
