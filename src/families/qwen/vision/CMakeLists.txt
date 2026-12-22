# Qwen vision stack: encoder, device-side image input, image prompt expansion
# and the image cache. The prompt/cache translation units are CPU work (they
# only shape placeholders and cache identity), so they build without HIP; the
# encoder and device input need the backend.
add_library(bainova_qwen_vision STATIC
  image_cache.cpp
  prompt.cpp)
target_include_directories(bainova_qwen_vision PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(bainova_qwen_vision PUBLIC
  bainova_core
  bainova_qwen_hip_common
  bainova_qwen_text
  bainova_qwen_control_tokens)

if (ENGINE_ENABLE_HIP)
  target_sources(bainova_qwen_vision PRIVATE
    encoder.hip
    device_input.hip)
  target_include_directories(bainova_qwen_vision SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
  # encoder.hip reaches the shared GEMM launcher, which only exists with HIP;
  # the manifest declares the dependency because the include graph does.
  target_link_libraries(bainova_qwen_vision PUBLIC bainova_qwen_kernels)
endif()
