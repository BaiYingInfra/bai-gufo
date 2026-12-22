# Qwen3-ASR 1.7B extension.

bainova_extension_target(
  NAME bainova_qwen3_asr
  SOURCES
    audio.cpp
    bpe.cpp
    config.cpp
    live_text.cpp
    loader.cpp
    prompt.cpp
    tensor.cpp
    tokenizer.cpp
    extension.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
    ICU::uc
    Threads::Threads
)

if(TARGET bainova_qwen3_asr)
  target_include_directories(bainova_qwen3_asr PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()

bainova_extension_target(
  NAME bainova_qwen3_asr_hip
  SOURCES
    hip/transcription_runtime.cpp
    npu/runtime.cpp
    npu/split_q8.cpp
    provider.cpp
  LINK_LIBRARIES
    bainova_qwen3_asr
    bainova_qwen_npu
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET bainova_qwen3_asr_hip)
  bainova_extension_hip_sources(bainova_qwen3_asr_hip
    SOURCES
      hip/audio_encoder_runtime.cpp
      hip/audio_ops.hip
      hip/convolution.hip
      hip/blas.cpp
      hip/text_decoder_runtime.cpp
      hip/text_ops.hip
  )
  target_compile_definitions(bainova_qwen3_asr_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(bainova_qwen3_asr_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
    ${BAINOVA_EXTENSION_BUILD_ROOT}/hip
  )
endif()

# The CPU share of decode-step products (npu/split_q8.cpp) needs AVX2.
if(TARGET bainova_qwen3_asr_hip)
  if(MSVC)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/npu/split_q8.cpp TARGET_DIRECTORY bainova_qwen3_asr_hip
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/npu/split_q8.cpp TARGET_DIRECTORY bainova_qwen3_asr_hip
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-O3")
  endif()
endif()
