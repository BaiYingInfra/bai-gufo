#ifndef BAINOVA_MODELS_QWEN4_35B_A3B_TRAITS_HPP_
#define BAINOVA_MODELS_QWEN4_35B_A3B_TRAITS_HPP_

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace bainova::models::qwen4_35b_a3b {

/// Qwen4-35B-A3B's ModelTraits: what this model changes from the qwen4exp
/// family defaults.
[[nodiscard]] const qwen4exp::ModelTraits& Traits() noexcept;

}  // namespace bainova::models::qwen4_35b_a3b

#endif  // BAINOVA_MODELS_QWEN4_35B_A3B_TRAITS_HPP_
