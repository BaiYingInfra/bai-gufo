#ifndef BAINOVA_FAMILIES_QWEN_QWEN4EXP_KERNELS_QWEN4EXP_DEFAULT_OPS_HIP_HPP_
#define BAINOVA_FAMILIES_QWEN_QWEN4EXP_KERNELS_QWEN4EXP_DEFAULT_OPS_HIP_HPP_

// The family's default operator table at a model's Geometry. Include it from
// the one HIP translation unit of a model that defines its Ops(): that unit
// instantiates the family kernels for the model's geometry only.

#include "src/families/qwen/qwen4exp_kernels/hc_mix_fused.hip.hpp"
#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace bainova::models::qwen4exp::rocm {

template<Geometry G>
constexpr Qwen4expOps DefaultOps() noexcept {
  return {
      .hc_mix_q8_fused = &HcMixQ8Fused<G>,
      .hc_mix_q8_fused_state_bytes = &HcMixQ8FusedStateBytes,
  };
}

}  // namespace bainova::models::qwen4exp::rocm

#endif  // BAINOVA_FAMILIES_QWEN_QWEN4EXP_KERNELS_QWEN4EXP_DEFAULT_OPS_HIP_HPP_
