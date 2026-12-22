# The Loom runtime the loom extension loads: libloom_text_embed
# (loom_text_embed.dll on Windows), Loom's text model layer behind the C API in
# embed/. It drives AMD GPUs through Loom's own driver and needs no ROCm.
#
# A `loom-text-embed` pkg-config module is used when one is found (the Nix
# build provides it, .devops/nix/hrx/loom-runtime.nix). Otherwise the library
# is built here from the hrx-system release that loom-fun packages target;
# HRX's configure step downloads its own pinned dependencies.
#
# Sets BAINOVA_LOOM_LIBRARY (the library as built) and the target
# bainova_loom_runtime, and installs the library where the runner looks for it:
# beside bainova.exe on Windows, <prefix>/lib/bainova elsewhere.

include_guard(GLOBAL)

# hrx-system v0.3.0 (hrx-loom 0.3.0). Keep in step with
# LOOM_TEXT_EMBED_HRX_LOOM in embed/loom_text_embed.h and
# .devops/nix/hrx/loom-runtime.nix.
set(BAINOVA_LOOM_HRX_VERSION 0.3.0)
set(BAINOVA_LOOM_HRX_REVISION e2c41a720363911c04606ce0f4417e2d55630352)
set(BAINOVA_LOOM_HRX_SHA256 3b02486d07d32d03901f41915605a21840211db4e93b040dfa55283d68d27fd8)
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/embed/loom_text_embed.h" _bainova_loom_sdk
  REGEX "^#define LOOM_TEXT_EMBED_HRX_LOOM ")
if(NOT _bainova_loom_sdk STREQUAL "#define LOOM_TEXT_EMBED_HRX_LOOM \"${BAINOVA_LOOM_HRX_VERSION}\"")
  message(FATAL_ERROR "loom: embed/loom_text_embed.h names another Loom SDK than hrx-system ${BAINOVA_LOOM_HRX_VERSION}")
endif()

if(WIN32)
  set(_bainova_loom_name loom_text_embed.dll)
  set(_bainova_loom_destination bin)
else()
  set(_bainova_loom_name libloom_text_embed.so)
  set(_bainova_loom_destination lib/bainova)
endif()

find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
  pkg_check_modules(BAINOVA_LOOM_PC QUIET loom-text-embed)
endif()

if(BAINOVA_LOOM_PC_FOUND)
  find_file(BAINOVA_LOOM_LIBRARY ${_bainova_loom_name}
    HINTS ${BAINOVA_LOOM_PC_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
  add_custom_target(bainova_loom_runtime)
  message(STATUS "loom: Loom runtime from pkg-config: ${BAINOVA_LOOM_LIBRARY}")
else()
  if(CMAKE_VERSION VERSION_LESS 3.26 OR (WIN32 AND CMAKE_VERSION VERSION_LESS 4.2))
    message(FATAL_ERROR
      "loom: building the Loom runtime needs CMake 3.26 or newer (4.2 on Windows). "
      "Upgrade CMake, provide a loom-text-embed pkg-config module, or leave the "
      "extension out with -DBAINOVA_EXTENSIONS=<list>.")
  endif()
  find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
  include(ExternalProject)
  # Short paths: HRX's deepest build outputs need about 170 characters.
  set(_bainova_loom_root "${CMAKE_BINARY_DIR}/loom")
  set(BAINOVA_LOOM_LIBRARY "${_bainova_loom_root}/b/${_bainova_loom_name}")
  set(_bainova_loom_args
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
    # Loom's static libraries link into the shared embedding library.
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DIREE_ENABLE_POSITION_INDEPENDENT_CODE=ON
    -DIREE_BUILD_TESTS=OFF
    -DIREE_ENABLE_WERROR_FLAG=OFF
    -DLIBHRX_BUILD=OFF
    -DIREE_HAL_DRIVER_AMD_XDNA=OFF
    -DLOOM_TARGET_ALL_AMD_GPU=ON
    # Packages may ship C++ program sources (input format 'cxx').
    -DLOOM_IMPORT_CXX=ON
    -DIREE_CMAKE_TRY_FILE=${CMAKE_CURRENT_LIST_DIR}/embed/loom_text_embed.cmake)
  if(WIN32)
    list(APPEND _bainova_loom_args
      -DCMAKE_PROJECT_INCLUDE=${CMAKE_CURRENT_LIST_DIR}/embed/loom_msvc_stl.cmake)
  endif()
  if(CMAKE_C_COMPILER_LAUNCHER)
    list(APPEND _bainova_loom_args
      -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
      -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER})
  endif()
  if (DEFINED ENV{BAINOVA_LOOM_CMAKE_ARGS})
    separate_arguments(_bainova_loom_env_args NATIVE_COMMAND "$ENV{BAINOVA_LOOM_CMAKE_ARGS}")
    list(APPEND _bainova_loom_args ${_bainova_loom_env_args})
  endif()
  ExternalProject_Add(bainova_loom_runtime
    URL https://github.com/ROCm/hrx-system/archive/${BAINOVA_LOOM_HRX_REVISION}.tar.gz
    URL_HASH SHA256=${BAINOVA_LOOM_HRX_SHA256}
    DOWNLOAD_EXTRACT_TIMESTAMP OFF
    PREFIX "${_bainova_loom_root}"
    SOURCE_DIR "${_bainova_loom_root}/s"
    BINARY_DIR "${_bainova_loom_root}/b"
    CMAKE_GENERATOR Ninja
    CMAKE_ARGS ${_bainova_loom_args}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target loom_text_embed
    BUILD_BYPRODUCTS "${BAINOVA_LOOM_LIBRARY}"
    INSTALL_COMMAND ""
    USES_TERMINAL_CONFIGURE ON
    USES_TERMINAL_BUILD ON)
  # Another hrx-system revision starts from an empty build tree: outputs of
  # the previous one would otherwise pass as up to date, or stay behind.
  ExternalProject_Add_Step(bainova_loom_runtime fresh-build-tree
    COMMAND ${CMAKE_COMMAND} -E rm -rf <BINARY_DIR>
    COMMAND ${CMAKE_COMMAND} -E make_directory <BINARY_DIR>
    COMMENT "Emptying the build tree of 'bainova_loom_runtime'"
    DEPENDEES download
    DEPENDERS configure)
  # The embedding library's sources are this extension's: rebuild on change.
  ExternalProject_Add_StepDependencies(bainova_loom_runtime build
    ${CMAKE_CURRENT_LIST_DIR}/embed/loom_text_embed.c
    ${CMAKE_CURRENT_LIST_DIR}/embed/loom_text_embed.h)
  ExternalProject_Add_StepDependencies(bainova_loom_runtime configure
    ${CMAKE_CURRENT_LIST_DIR}/embed/loom_text_embed.cmake
    ${CMAKE_CURRENT_LIST_DIR}/embed/loom_msvc_stl.cmake)
  message(STATUS "loom: building the Loom runtime from hrx-system ${BAINOVA_LOOM_HRX_REVISION}")
endif()

if(WIN32)
  # Windows finds the library beside bainova.exe, also in the build tree.
  add_custom_command(TARGET bainova_loom_runtime POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${BAINOVA_LOOM_LIBRARY}" "${CMAKE_BINARY_DIR}"
    VERBATIM)
endif()
install(FILES "${BAINOVA_LOOM_LIBRARY}" DESTINATION ${_bainova_loom_destination})
if(BAINOVA_LOOM_PC_FOUND)
  set(_bainova_loom_license "${BAINOVA_LOOM_PC_PREFIX}/share/licenses/loom-runtime/LICENSE")
else()
  set(_bainova_loom_license "${_bainova_loom_root}/s/LICENSE")
endif()
install(FILES "${_bainova_loom_license}" OPTIONAL
  DESTINATION share/licenses/bainova/third-party RENAME LICENSE.hrx-system)
