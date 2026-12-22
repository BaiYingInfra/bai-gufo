#ifndef BAINOVA_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_MODEL_OPS_HPP_
#define BAINOVA_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_MODEL_OPS_HPP_

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"

namespace bainova::models::qwen38_flash_next::rocm {

/// Qwen3.8-Flash-Next's operator table: the qwen4exp defaults at its geometry,
/// with any entry this model replaces (model_ops.hip.cpp).
[[nodiscard]] const qwen4exp::rocm::Qwen4expOps& Ops() noexcept;

}  // namespace bainova::models::qwen38_flash_next::rocm

#endif  // BAINOVA_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_MODEL_OPS_HPP_
