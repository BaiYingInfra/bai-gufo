#pragma once

#include <memory>
#include <string>

#include "bainova/ext/text.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace bainova::core {
struct ModelConfig;
}

namespace bainova::hip {
class QwenGpuModel;
class QwenDFlashGpuModel;
}  // namespace bainova::hip

namespace bainova::speculative {
struct SpeculativeOptions;
}  // namespace bainova::speculative

namespace bainova::models::qwen {

#if defined(ENGINE_ENABLE_HIP)
/// Widest fully fitting verifier, or the widest shared fit. The claim uses the
/// ordinary replay ring.
std::optional<std::uint32_t> FitVerifierRows(
    const core::ModelConfig&, std::size_t sessions,
    const ext::TextRunnerResourceClaim& ordinary);

std::shared_ptr<ext::TextModelRunner> CreateQwenTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

std::shared_ptr<ext::TextModelRunner> CreateQwenTextRunner(
    std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
    std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model,
    const speculative::SpeculativeOptions& speculative_options,
    speculative::DFlashDraftPolicy dflash_policy,
    std::string artifact_fingerprint, std::string draft_artifact_fingerprint);
#endif

}  // namespace bainova::models::qwen
