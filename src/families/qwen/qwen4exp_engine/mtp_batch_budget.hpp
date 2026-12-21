#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_BATCH_BUDGET_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_BATCH_BUDGET_HPP_

#include <algorithm>
#include <span>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"

namespace gufo::models::qwen4exp {

// MoeBatch shares Q8_0 gate/up weights across two eight-row chunks. Keep
// four to eight greedy chains in one such launch, including their anchors.
// Limit the search before Choose so its probes and timing feedback use the
// actual budget. A lookup can still replace the neural draft with a copy.
inline void LimitQ8BatchDrafts(const Geometry& geometry,
                               std::span<const rocm::DeviceLayer> layers,
                               std::span<MtpBatchController::Row> rows) {
  if (rows.size() < 4 || rows.size() > 8 ||
      geometry != kQwen4_35B_A3BGeometry || layers.size() != geometry.layers)
    return;
  for (const auto& layer : layers) {
    const auto& gate = layer.ffn_gate_exps;
    const auto& up = layer.ffn_up_exps;
    if (gate.type != core::GgmlType::kQ8_0 || up.type != gate.type ||
        gate.format_state || up.format_state ||
        gate.rows != geometry.expert_ff || up.rows != gate.rows ||
        gate.cols != geometry.hidden || up.cols != gate.cols ||
        gate.experts != geometry.experts || up.experts != gate.experts)
      return;
  }
  constexpr unsigned kVerificationRows = 16;
  const auto drafts =
      kVerificationRows / static_cast<unsigned>(rows.size()) - 1;
  for (auto& row : rows)
    row.budget = std::min(row.budget, drafts);
}

}  // namespace gufo::models::qwen4exp

#endif
