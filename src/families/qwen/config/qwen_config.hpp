#ifndef BAINOVA_FAMILIES_QWEN_CONFIG_QWEN_CONFIG_HPP_
#define BAINOVA_FAMILIES_QWEN_CONFIG_QWEN_CONFIG_HPP_

#include <optional>
#include <string>

#include "src/runtime/model/model_config.hpp"

namespace bainova::core {
class GgufReader;
}  // namespace bainova::core

namespace bainova::models::qwen {

/// Extracts and validates the Qwen architectural configuration a GGUF file
/// records under its architecture prefix (`qwen35.block_count`, `ssm.*`, ...).
///
/// CPU-only by construction: it reads GGUF metadata through the core reader and
/// reaches no HIP, so the chat template's shape check, weight binding, the MTP
/// reference and the `prompt` command resolve shapes in a HIP-less build.
/// `error_msg`, when supplied, receives the rejection reason. Returns no value
/// when the file is not a text-only Qwen configuration.
[[nodiscard]] std::optional<core::ModelConfig> ExtractQwenConfig(
    const core::GgufReader& reader, std::string* error_msg = nullptr);

}  // namespace bainova::models::qwen

#endif  // BAINOVA_FAMILIES_QWEN_CONFIG_QWEN_CONFIG_HPP_
