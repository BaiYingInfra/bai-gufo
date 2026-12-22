# A standalone extension that `bainova extension install` builds as a module in
# the module CLI test.
bainova_extension_target(NAME module_fixture_registration SOURCES registration.cpp
  LINK_LIBRARIES bainova_ext_runtime)
bainova_extension_target(NAME module_fixture_provider SOURCES provider.cpp
  LINK_LIBRARIES bainova_ext_runtime bainova_ext_core)
