#include "src/runtime/hip/copy_engine.hpp"

namespace bainova::hip {

// HIP on Windows exposes no HSA runtime: restores copy on HIP streams.
CopyEngine* DeviceCopyEngine() noexcept {
  return nullptr;
}

}  // namespace bainova::hip
