# Shared by the application and standalone contract fixtures.
find_program(BAINOVA_CCACHE_PROGRAM NAMES ccache)
if (BAINOVA_CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER "${BAINOVA_CCACHE_PROGRAM}")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${BAINOVA_CCACHE_PROGRAM}")
  # Newer CMake gives clang-cl gcc-style depfiles (-clang:-MD), which ccache
  # rejects as unsupported; /showIncludes is cacheable.
  if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(BAINOVA_CCACHE_CLANG_CL ON)
    foreach(lang C CXX)
      set(CMAKE_DEPFILE_FLAGS_${lang} "/showIncludes")
      set(CMAKE_${lang}_DEPFILE_FORMAT msvc)
    endforeach()
  endif()
  message(STATUS "bainova: compiling C and CXX through ${BAINOVA_CCACHE_PROGRAM}")
else()
  message(STATUS "bainova: ccache not found, compiling without a launcher")
endif()
