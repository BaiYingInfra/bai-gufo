# Qwen3 dense-stack runtimes on the NPU: one fused decode token per dispatch
# (Qwen3Decoder) and whole-prompt prefill (Qwen3Prefill), over the generic NPU
# runtime in src/platform/npu. Their IRON designs are kernels/qwen3dec and
# kernels/qwen3pre, compiled by cmake/BainovaNpuDesigns.cmake like the generic ones.
add_library(bainova_qwen_npu STATIC qwen3_decoder.cpp qwen3_prefill.cpp)
target_include_directories(bainova_qwen_npu PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(bainova_qwen_npu PUBLIC cxx_std_20)
target_link_libraries(bainova_qwen_npu PUBLIC bainova_npu)
