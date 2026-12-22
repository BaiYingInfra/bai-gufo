# The NPU runtime on XRT (found at the top level). Only xrt_backend.cpp
# includes XRT; npu.hpp names no XRT type, and xrt.cpp reaches XRT through
# the backend's C interface (xrt_backend.hpp).
# Which NPUs are present: sysfs on Linux, XRT's enumeration on Windows.
add_library(bainova_npu STATIC common.cpp xrt.cpp q8_gemm.cpp bfp_gemm.cpp host_ops.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/probe.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/probe_windows.cpp>")
target_include_directories(bainova_npu PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(bainova_npu PUBLIC cxx_std_20)
target_link_libraries(bainova_npu PUBLIC bainova_platform)
if(WIN32)
  # Use the xrt_coreutil.dll the NPU driver installs in System32; a copy
  # beside bainova.exe cannot find the driver's device shim. Delay-loaded, so
  # Bainova starts without the driver (xrt_load.hpp).
  target_sources(bainova_npu PRIVATE xrt_backend.cpp)
  target_link_libraries(bainova_npu PRIVATE XRT::xrt_coreutil)
  target_link_options(bainova_npu INTERFACE "/DELAYLOAD:xrt_coreutil.dll")
  target_link_libraries(bainova_npu PUBLIC delayimp)
elseif(BAINOVA_ENABLE_NPU)
  # A module loaded on first NPU use (probe.cpp), so Bainova neither needs XRT
  # to start nor searches XRT's library directory for its other libraries.
  # It exports only its C entry point: Bainova exports its own C++ symbols to
  # extension modules, and none of this module's code may bind to them.
  add_library(bainova_npu_xrt MODULE xrt_backend.cpp)
  target_include_directories(bainova_npu_xrt PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_features(bainova_npu_xrt PRIVATE cxx_std_20)
  target_link_libraries(bainova_npu_xrt PRIVATE XRT::xrt_coreutil)
  target_link_options(bainova_npu_xrt PRIVATE "LINKER:--no-undefined")
  set_target_properties(bainova_npu_xrt PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  install(TARGETS bainova_npu_xrt LIBRARY DESTINATION lib/bainova)
  add_dependencies(bainova_npu bainova_npu_xrt)
  target_compile_definitions(bainova_npu PRIVATE
    "BAINOVA_NPU_XRT_BUILD_MODULE=\"$<TARGET_FILE:bainova_npu_xrt>\"")
endif()
# Host operators: AVX2 + FMA (every Strix Halo and development x86 CPU).
if(MSVC)
  set_source_files_properties(host_ops.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties(host_ops.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-O3")
endif()
if (BUILD_TESTING)
  target_compile_definitions(bainova_npu PRIVATE "BAINOVA_NPU_BUILD_DESIGNS=\"${BAINOVA_NPU_DESIGN_ROOT}\"")
endif()
