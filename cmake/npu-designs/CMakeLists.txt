# The in-tree NPU designs alone, without the rest of Bainova:
# .devops/nix/npu-designs.nix builds this as its own derivation, so CI caches
# the compiled designs until one of them changes, and the Bainova package
# installs them with BAINOVA_NPU_PREBUILT_DESIGNS.
cmake_minimum_required(VERSION 3.25)
project(bainova_npu_designs NONE)

set(BAINOVA_NPU_DESIGNS_REQUIRED ON CACHE BOOL "" FORCE)
include(${CMAKE_CURRENT_SOURCE_DIR}/../BainovaNpuDesigns.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../BainovaNpuDesignList.cmake)
