# MiniMax H3 FL2VA model extension.

bainova_extension_target(
  NAME bainova_minimax_h3
  SOURCES
    audio_vae.cpp
    conditioning.cpp
    denoiser.cpp
    dit.cpp
    generation.cpp
    image_processor.cpp
    json.cpp
    media.cpp
    prompt_encoder.cpp
    runtime.cpp
    sampling.cpp
    tokenizer.cpp
    video_vae.cpp
    video_vae_encoder.cpp
    extension.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
)

if(TARGET bainova_minimax_h3)
  target_include_directories(bainova_minimax_h3 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
endif()

bainova_extension_target(
  NAME bainova_minimax_h3_hip
  SOURCES
    runtime_hip.cpp
    provider.cpp
  LINK_LIBRARIES
    bainova_minimax_h3
    hip::host
    roc::hipblaslt
    roc::rocblas
)

if(TARGET bainova_minimax_h3_hip)
  set_property(SOURCE dit.hip APPEND PROPERTY COMPILE_OPTIONS -O2)
  bainova_extension_hip_sources(bainova_minimax_h3_hip
    SOURCES
      audio_vae.hip
      denoiser.hip
      dit.hip
      dense.hip
      prompt_encoder.hip
      sampling.hip
      video_vae.hip
      video_vae_encoder.hip
      vision_tower.hip
      attention.hip
  )
  target_compile_definitions(bainova_minimax_h3_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(bainova_minimax_h3_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${BAINOVA_EXTENSION_BUILD_ROOT}
  )
  target_include_directories(bainova_minimax_h3_hip SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
endif()

# Install model-owned assets only when this extension is selected.
install(FILES "${BAINOVA_EXTENSION_BUILD_ROOT}/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
  DESTINATION share/bainova/models/minimax_h3)
