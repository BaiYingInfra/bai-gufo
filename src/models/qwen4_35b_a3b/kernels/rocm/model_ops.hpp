#ifndef BAINOVA_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_
#define BAINOVA_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"

namespace bainova::models::qwen4_35b_a3b::rocm {

/// Qwen4-35B-A3B's operator table: the qwen4exp defaults at its geometry, with
/// any entry this model replaces (model_ops.hip.cpp).
[[nodiscard]] const qwen4exp::rocm::Qwen4expOps& Ops() noexcept;

}  // namespace bainova::models::qwen4_35b_a3b::rocm

#endif  // BAINOVA_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_
