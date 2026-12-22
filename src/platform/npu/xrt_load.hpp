// The XRT backend (xrt_backend.hpp). Linux loads Bainova's XRT module on first
// use; Windows binds the delay-loaded xrt_coreutil.dll, the copy the AMD NPU
// driver installs in System32 next to its device shim. Either way Bainova starts
// on machines without XRT.
#pragma once

#include "src/platform/npu/xrt_backend.hpp"

namespace bainova::npu {

/// The backend, loaded once. Throws Error saying why XRT is unavailable.
[[nodiscard]] const BainovaNpuXrt& Xrt();

}  // namespace bainova::npu
