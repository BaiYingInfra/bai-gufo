# Extensions built as loadable modules

Experimental contracts for building an extension as a module that an installed
`bainova` executable loads at runtime, instead of linking it in.

Public CMake (`cmake/BainovaExtension.cmake`, `cmake/BainovaExtensionDiscovery.cmake`,
`cmake/BainovaExtensionSdk.cmake`):
- `BAINOVA_EXTENSION_MODULES`: selected extensions built as
  `extension-modules/bainova-ext-<name>.so`. Their non-test libraries are
  position-independent and take only the usage requirements of
  `bainova_ext_runtime`, `bainova_ext_core`, `bainova_ext_cache` and `bainova_ext_hip`;
  the host services resolve from the loading executable. Test targets keep
  linking every implementation they list. Linux only; standalone extensions
  only (no extension dependencies, not `kind: library`).
- `bainova_extension_modules(EXTENSIONS ...)` creates the module targets.
  A module exports `bainova_ext_module_build_id_v1`, `bainova_ext_module_manifest_v1`
  and `bainova_ext_module_register_v1`.
- `bainova_extension_build_id(<out>)`: the build identity a module must match to
  load, from the audited `SURFACE` headers, API version, toolchain, ROCm (HIP
  builds) and global compile flags. `BAINOVA_SURFACE_SOURCE_ROOT` locates the
  non-`include/` surface headers.
- `bainova_target_extensions(<target> LOAD_MODULES ...)`: the generated registry
  skips a built-in extension that an installed module replaces, and registers
  installed modules after the built-in extensions.
- `bainova_extension_sdk(<target>)` stages the extension SDK (`<build>/sdk`) and
  installs it into `BAINOVA_SDK_INSTALL_DIR` (default `lib/bainova/sdk`). The SDK
  is a standalone CMake project configured with `-C <sdk>/profile.cmake`; it
  defines header-only `bainova_ext_*` link contracts, with OpenSSL headers on
  `bainova_ext_runtime` for `sha256.hpp`.
- External extension validation accepts `$<COMPILE_ONLY:...>` link items.

Platform leaves in the surface (`src/core/platform/`):
- `fs.hpp`: `UserDataDirectory()`.
- `os_info.hpp`: `StdinIsTerminal()`, `ExecutablePath()`.
- `process.hpp`: `RunInherited()`, `FindExecutable()`.

Compatibility: additive. Extensions that are not listed in
`BAINOVA_EXTENSION_MODULES` build and register as before.
