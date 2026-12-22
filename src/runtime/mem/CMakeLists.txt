# Demand-mapped state memory. Like bainova_cache and bainova_sched, the ledger and
# its host policy build without serving, model or HIP code (tests/runtime/mem checks
# that boundary). The page pool and regions are its HIP backend,
# bainova_mem_hip, in src/runtime/hip/state_*.
add_library(bainova_mem STATIC account.cpp ledger.cpp lendable.cpp
  remap_barrier.cpp shared_rows.cpp state_declaration.cpp)
target_include_directories(bainova_mem PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(bainova_mem PUBLIC bainova_platform)
if (BUILD_TESTING)
  target_compile_options(bainova_mem PRIVATE -UNDEBUG)
endif()
