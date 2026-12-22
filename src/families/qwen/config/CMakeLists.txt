# CPU-only Qwen GGUF configuration extraction. It links nothing but bainova_core's
# GGUF/config surface, so an ENGINE_ENABLE_HIP=OFF build compiles and tests it;
# that build is the gate proving config users never pull HIP.
add_library(bainova_qwen_config STATIC qwen_config.cpp)
target_include_directories(bainova_qwen_config PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(bainova_qwen_config PUBLIC bainova_core)
