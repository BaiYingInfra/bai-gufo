# Scheduling policy for text serving. Like bainova_cache, it builds without
# serving, model or HIP code; tests/runtime/sched checks that boundary.
add_library(bainova_sched STATIC policy.cpp)
target_include_directories(bainova_sched PUBLIC ${PROJECT_SOURCE_DIR})
if (BUILD_TESTING)
  target_compile_options(bainova_sched PRIVATE -UNDEBUG)
endif()
