# MiniCPM5-15B-A2.5B (minicpm5_moe) text-generation extension.

gufo_extension_target(
  NAME gufo_minicpm5_moe
  SOURCES
    config.cpp
    probe.cpp
    chat.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_text
)

if(TARGET gufo_minicpm5_moe)
  target_include_directories(gufo_minicpm5_moe PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_minicpm5_moe_hip
  SOURCES
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_minicpm5_moe
    gufo_qwen_hip_common
    gufo_qwen_kernels
    gufo_qwen_text
    gufo_core
    hip::host
)

if(TARGET gufo_minicpm5_moe_hip)
  gufo_extension_hip_sources(gufo_minicpm5_moe_hip
    SOURCES
      model.hip.cpp
  )
  target_compile_options(gufo_minicpm5_moe_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>)
  target_include_directories(gufo_minicpm5_moe_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
