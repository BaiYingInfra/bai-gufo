bainova_extension_target(
  NAME bainova_template_model
  SOURCES
    src/template_model.cpp
  LINK_LIBRARIES
    bainova_ext_runtime
)

# Source extensions own installation of their additional data and notices.
install(FILES "${BAINOVA_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/bainova/extensions/template_model)
