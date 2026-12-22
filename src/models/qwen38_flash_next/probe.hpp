#pragma once

#include <optional>
#include <string_view>

#include "bainova/ext/gguf_reader.hpp"
#include "bainova/ext/text.hpp"

namespace bainova::models::qwen38_flash_next {

[[nodiscard]] bool ProbeFlashNext(std::string_view model_root);
[[nodiscard]] bool ProbeFlashNextGguf(const core::GgufReader& reader);
/// The runner descriptor and the provider probe both use these defaults.
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
FlashNextSamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
FlashNextSamplingDefaults(const core::GgufReader& reader);

}  // namespace bainova::models::qwen38_flash_next
