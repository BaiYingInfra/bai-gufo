# Loom model packages (https://huggingface.co/loom-fun) as Bainova text models,
# on the package's own Loom kernels through libloom_text_embed, which the
# runner loads when the first package opens (loom_api.hpp).

bainova_extension_target(
  NAME bainova_loom
  SOURCES
    loom_runner.cpp
    loom_chat.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
    bainova_core
    bainova_cache
    bainova_platform
)

if(TARGET bainova_loom)
  target_include_directories(bainova_loom PRIVATE
    ${BAINOVA_EXTENSION_BUILD_ROOT}
    ${BAINOVA_EXTENSION_BUILD_ROOT}/embed
  )
  include(${BAINOVA_EXTENSION_BUILD_ROOT}/runtime.cmake)
  add_dependencies(bainova_loom bainova_loom_runtime)
  if(BUILD_TESTING)
    target_compile_definitions(bainova_loom PRIVATE
      "BAINOVA_LOOM_BUILD_LIBRARY=\"${BAINOVA_LOOM_LIBRARY}\"")
  endif()

  install(FILES "${BAINOVA_EXTENSION_BUILD_ROOT}/LICENSE"
    DESTINATION share/licenses/bainova/extensions/loom)
endif()
