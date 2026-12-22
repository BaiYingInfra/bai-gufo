// The NPUs of this machine, from the kernel's amdxdna accel nodes, and the
// XRT module (libbainova_npu_xrt.so), loaded on first NPU use. Bainova itself does
// not link XRT: it starts without XRT, and XRT's library directory, which
// AMD's packages fill with their own copies of common libraries, never
// becomes a search path for Bainova's other libraries.

#include <filesystem>
#include <string>
#include <vector>

#include "src/platform/npu/npu.hpp"
#include "src/platform/npu/xrt_load.hpp"
#include "src/platform/os/library.hpp"
#include "src/platform/os/module.hpp"
#include "src/platform/os/os_info.hpp"

namespace bainova::npu {
namespace {

constexpr const char* kModule = "libbainova_npu_xrt.so";

const BainovaNpuXrt* Bind(void* module) {
  auto* entry = reinterpret_cast<const BainovaNpuXrt* (*)()>(
      platform::ModuleSymbol(module, BAINOVA_NPU_XRT_SYMBOL));
  const BainovaNpuXrt* api = entry ? entry() : nullptr;
  if (!api || api->version != BAINOVA_NPU_XRT_VERSION)
    throw Error(std::string(kModule) + " is from another Bainova build");
  return api;
}

// <prefix>/lib/bainova beside the executable's bin, then the build tree that
// compiled Bainova, then the loader's search path (the portable artifact runs
// Bainova through a bundled ELF loader whose --library-path holds the module).
// A module that is present but fails to load usually lacks XRT itself.
const BainovaNpuXrt* Load() {
  std::vector<std::filesystem::path> candidates;
  try {
    const auto exe = platform::ExecutablePath();
    candidates.push_back(exe.parent_path().parent_path() / "lib" / "bainova" /
                         kModule);
  } catch (const std::exception&) {
  }
#ifdef BAINOVA_NPU_XRT_BUILD_MODULE
  candidates.emplace_back(BAINOVA_NPU_XRT_BUILD_MODULE);
#endif
  for (const auto& path : candidates) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec))
      continue;
    try {
      return Bind(platform::LoadModule(path));
    } catch (const platform::LibraryError& e) {
      throw Error(std::string("XRT is not usable: ") + e.what());
    }
  }
  try {
    return Bind(platform::LoadModule(kModule));
  } catch (const platform::LibraryError& e) {
    throw Error(std::string("XRT is not usable: ") + e.what());
  }
}

}  // namespace

const BainovaNpuXrt& Xrt() {
  // Thread-safe; a load that throws is retried on the next call.
  static const BainovaNpuXrt* const loaded = Load();
  return *loaded;
}

std::vector<DeviceInfo> ProbeDevices() {
  return ProbeDevices("/sys");
}

}  // namespace bainova::npu
