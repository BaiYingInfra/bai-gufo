# Qwen3-TTS 12Hz 1.7B extension.

bainova_extension_target(
  NAME bainova_qwen3_tts
  SOURCES
    audio.cpp
    config.cpp
    loader.cpp
    prompt.cpp
    speaker_features.cpp
    sampling.cpp
    tensor.cpp
    tokenizer.cpp
    extension.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
    bainova_qwen_control_tokens
    ICU::uc
    Threads::Threads
)

if(TARGET bainova_qwen3_tts)
  target_include_directories(bainova_qwen3_tts PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()

bainova_extension_target(
  NAME bainova_qwen3_tts_hip
  SOURCES
    hip/encoder_support.cpp
    hip/speaker_encoder_runtime.cpp
    hip/speech_encoder_runtime.cpp
    hip/speech_decoder_runtime.cpp
    hip/synthesis_runtime.cpp
    hip/talker_runtime.cpp
    npu/predictor_cpu.cpp
    npu/speaker_encoder_npu.cpp
    npu/speech_decoder_npu.cpp
    npu/speech_encoder_npu.cpp
    npu/talker_npu.cpp
    provider.cpp
  LINK_LIBRARIES
    bainova_qwen3_tts
    bainova_qwen_kernels
    bainova_qwen_npu
    hip::host
    roc::hipblas
    roc::rocblas
)

if(TARGET bainova_qwen3_tts_hip)
  bainova_extension_hip_sources(bainova_qwen3_tts_hip
    SOURCES
      hip/encoder_ops.hip
      hip/speech_decoder_ops.hip
      hip/talker_ops.hip
  )
  target_compile_definitions(bainova_qwen3_tts_hip PUBLIC ENGINE_ENABLE_HIP=1)
  # The NPU runtimes' CPU operators: AVX2 + FMA, as src/platform/npu/host_ops.
  set_source_files_properties(
    ${CMAKE_CURRENT_LIST_DIR}/npu/speaker_encoder_npu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/npu/speech_decoder_npu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/npu/speech_encoder_npu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/npu/talker_npu.cpp
    TARGET_DIRECTORY bainova_qwen3_tts_hip
    PROPERTIES COMPILE_OPTIONS
      "$<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2;-mfma;-O3>")
  # AVX-512, checked at run time; x86-64 Linux only (a stub elsewhere).
  if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/npu/predictor_cpu.cpp
      TARGET_DIRECTORY bainova_qwen3_tts_hip
      PROPERTIES COMPILE_OPTIONS
        "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-O3")
  endif()
  target_include_directories(bainova_qwen3_tts_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
    ${BAINOVA_EXTENSION_BUILD_ROOT}/hip
  )
endif()
