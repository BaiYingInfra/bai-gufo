# Header-only HIP kernels of the qwen4exp models, templated on Geometry, and
# their per-launch operator table. A model's HIP unit instantiates them at its
# own geometry (DefaultOps<G>). ENGINE_ENABLE_HIP only.
add_library(bainova_qwen_qwen4exp_kernels INTERFACE)
target_include_directories(bainova_qwen_qwen4exp_kernels INTERFACE
  ${PROJECT_SOURCE_DIR})
target_link_libraries(bainova_qwen_qwen4exp_kernels INTERFACE
  bainova_qwen_qwen4exp_model)
