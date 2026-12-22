# Kernel benchmark support: statistics and the JSON report shared by the
# bainova-kernel-bench tool (kernel_bench_main.cpp, declared with the other tools
# in the top-level CMakeLists.txt) and kernel_bench_test.
add_library(bainova_kernel_bench_support STATIC kernel_bench.cpp)
target_include_directories(bainova_kernel_bench_support PUBLIC ${PROJECT_SOURCE_DIR})
