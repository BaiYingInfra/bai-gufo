# The bainova executable as the host of extension modules: modules resolve the
# public extension services from it, never from a copy of their own.
include_guard(GLOBAL)

# Bainova's static libraries behind the module-linkable exports: the Qwen family
# library and the enabled bainova:: exports of the in-tree extensions built into
# the executable, with the bainova_* libraries they link, transitively, up to the
# libraries in `stop` (already kept whole). Two assumptions make the code a
# module reaches through those headers resolve from the executable:
#  - every library in that closure is a bainova_* or manifest target, kept whole
#    here; any other non-imported static or object library fails configure,
#    since its objects could be missing or unexported;
#  - the code is in the bainova namespace, which the Linux dynamic list exports.
#    Exported headers are the SURFACE closure, which the extension API check
#    audits; extern "C" or global-namespace symbols there are not exported.
function(_bainova_host_export_libraries out)
  set(stop ${ARGN})
  set(queue)
  if(TARGET bainova_qwen_family)
    list(APPEND queue "bainova_qwen_family|bainova::qwen_family")
  endif()
  _bainova_module_host_extensions(hosts)
  foreach(name IN LISTS hosts)
    _bainova_enabled_exports(exports "${name}")
    foreach(export IN LISTS exports)
      get_property(exported GLOBAL PROPERTY "BAINOVA_EXT_EXPORT_${export}_TARGET")
      list(APPEND queue "${exported}|bainova::${export}")
    endforeach()
  endforeach()
  set(visited)
  set(libraries)
  while(queue)
    list(POP_FRONT queue entry)
    string(REGEX MATCH "^([^|]+)\\|(.*)$" ignored "${entry}")
    set(current "${CMAKE_MATCH_1}")
    set(root "${CMAKE_MATCH_2}")
    if(NOT TARGET "${current}")
      continue()
    endif()
    get_target_property(aliased "${current}" ALIASED_TARGET)
    if(aliased)
      set(current "${aliased}")
    endif()
    get_target_property(imported "${current}" IMPORTED)
    if(imported OR current IN_LIST visited OR current IN_LIST stop)
      continue()
    endif()
    list(APPEND visited "${current}")
    get_target_property(type "${current}" TYPE)
    get_property(manifest_target GLOBAL PROPERTY "BAINOVA_EXT_TARGET_${current}_OWNER" SET)
    if(NOT current MATCHES "^bainova_" AND NOT manifest_target)
      if(type MATCHES "^(STATIC_LIBRARY|OBJECT_LIBRARY)$")
        message(FATAL_ERROR "${root} links ${current}, a ${type} outside Bainova's bainova_* and manifest libraries; "
          "the bainova executable cannot keep and export its code for loadable modules")
      endif()
      continue()
    endif()
    set(items)
    if(type STREQUAL STATIC_LIBRARY)
      list(APPEND libraries "${current}")
      get_target_property(values "${current}" LINK_LIBRARIES)
      if(values)
        list(APPEND items ${values})
      endif()
    endif()
    get_target_property(values "${current}" INTERFACE_LINK_LIBRARIES)
    if(values)
      list(APPEND items ${values})
    endif()
    _bainova_link_names(items ${items})
    foreach(item IN LISTS items)
      list(APPEND queue "${item}|${root}")
    endforeach()
  endwhile()
  set(${out} "${libraries}" PARENT_SCOPE)
endfunction()

function(bainova_extension_host target)
  # Keep every object of the libraries behind the public extension surface,
  # including ones no built-in extension uses.
  set(libraries bainova_ext_runtime bainova_logging bainova_json bainova_safetensors bainova_platform
    bainova_npu bainova_core bainova_cache)
  if(ENGINE_ENABLE_HIP)
    list(APPEND libraries bainova_cache_hip bainova_hip_host)
  endif()
  # Modules link the Qwen family and built-in extensions' exports compile-only
  # (bainova_extension_target), so their objects stay here too. Not on Windows
  # yet: modules there cannot link them.
  if(NOT WIN32)
    _bainova_host_export_libraries(exported ${libraries})
    if(exported)
      # Linked normally as well, so their own dependencies are on the link line.
      target_link_libraries(${target} PRIVATE ${exported})
      list(APPEND libraries ${exported})
    endif()
  endif()
  set(archives)
  foreach(library IN LISTS libraries)
    list(APPEND archives "$<TARGET_FILE:${library}>")
  endforeach()
  add_dependencies(${target} ${libraries})
  if(WIN32)
    # Windows resolves a DLL's imports through the executable's import
    # library. Export Bainova's own symbols from the host archives (MSVC names
    # carry their namespace as `@bainova@@`), data with DATA, through a .def file.
    set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
    get_filename_component(compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(BAINOVA_LLVM_NM NAMES llvm-nm HINTS "${compiler_dir}" REQUIRED)
    set(definition "${CMAKE_CURRENT_BINARY_DIR}/${target}-exports.def")
    string(JOIN "|" archive_list ${archives})
    add_custom_command(OUTPUT "${definition}"
      COMMAND "${CMAKE_COMMAND}" "-DNM=${BAINOVA_LLVM_NM}" "-DOUTPUT=${definition}"
        "-DARCHIVES=${archive_list}"
        -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/BainovaWindowsExports.cmake"
      DEPENDS ${libraries} "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/BainovaWindowsExports.cmake"
      COMMENT "Exporting Bainova symbols for extension modules"
      VERBATIM)
    add_custom_target(${target}_exports DEPENDS "${definition}")
    add_dependencies(${target} ${target}_exports)
    target_link_options(${target} PRIVATE "LINKER:/DEF:${definition}")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${definition}")
    foreach(archive IN LISTS archives)
      target_link_options(${target} PRIVATE "LINKER:/WHOLEARCHIVE:${archive}")
    endforeach()
    return()
  endif()
  # Export Bainova's own C++ symbols, with the typeinfo, vtables and guards that
  # keep classes and inline statics unified, but no vendored or third-party
  # code. Mangled-name globs: quoted demangled patterns match only literally.
  set(list "${CMAKE_CURRENT_BINARY_DIR}/${target}-exports.list")
  set(patterns
    _ZN4bainova* _ZNK4bainova* _ZNR4bainova* _ZNO4bainova* _ZNKR4bainova* _ZNKO4bainova*
    _ZTIN4bainova* _ZTSN4bainova* _ZTVN4bainova* _ZTTN4bainova* _ZTCN4bainova*
    _ZGVN4bainova* _ZGVZN4bainova* _ZGVZNK4bainova* _ZZN4bainova* _ZZNK4bainova*
    _ZTh*N4bainova* _ZTv*N4bainova* _ZTHN4bainova* _ZTWN4bainova*)
  list(JOIN patterns ";\n  " lines)
  file(WRITE "${list}" "{\n  ${lines};\n};\n")
  target_link_options(${target} PRIVATE "LINKER:--dynamic-list=${list}")
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${list}")
  target_link_options(${target} PRIVATE "LINKER:--whole-archive" ${archives}
    "LINKER:--no-whole-archive")
endfunction()
