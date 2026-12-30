#ifndef GUFO_MODELS_MINICPM5_MOE_PROBE_HPP_
#define GUFO_MODELS_MINICPM5_MOE_PROBE_HPP_

#include <string_view>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::minicpm5 {

/// Cheap, GPU-free structural check: the architecture, metadata geometry and
/// the tensor names/types the engine binds.
[[nodiscard]] bool ProbeMinicpm5Gguf(const core::GgufReader& reader);

/// File-path probe used when a model directory is inspected before loading.
[[nodiscard]] bool ProbeMinicpm5(std::string_view model_root);

}  // namespace gufo::models::minicpm5

#endif  // GUFO_MODELS_MINICPM5_MOE_PROBE_HPP_