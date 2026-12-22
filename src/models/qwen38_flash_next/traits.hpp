#ifndef BAINOVA_MODELS_QWEN38_FLASH_NEXT_TRAITS_HPP_
#define BAINOVA_MODELS_QWEN38_FLASH_NEXT_TRAITS_HPP_

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace bainova::models::qwen38_flash_next {

/// Qwen3.8-Flash-Next's ModelTraits: what this model changes from the qwen4exp
/// family defaults.
[[nodiscard]] const qwen4exp::ModelTraits& Traits() noexcept;

}  // namespace bainova::models::qwen38_flash_next

#endif  // BAINOVA_MODELS_QWEN38_FLASH_NEXT_TRAITS_HPP_
