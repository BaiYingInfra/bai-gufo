#ifndef GUFO_MODELS_MINICPM5_MOE_CONFIG_HPP_
#define GUFO_MODELS_MINICPM5_MOE_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::minicpm5 {

/// The MiniCPM5-15B-A2.5B shape this engine implements. The GGUF keys are
/// read from the file; the validation below only accepts the geometry the
/// kernels are written for.
struct Config {
  static constexpr std::uint32_t kHeadDim = 128;
  static constexpr std::uint32_t kNumHeads = 32;
  static constexpr std::uint32_t kNumKvHeads = 2;
  static constexpr std::uint32_t kHidden = 2048;
  static constexpr std::uint32_t kIntermediate = 8192;
  static constexpr std::uint32_t kExperts = 160;
  static constexpr std::uint32_t kExpertsUsed = 16;
  static constexpr std::uint32_t kSharedExperts = 1;
  static constexpr std::uint32_t kExpertIntermediate = 512;
  static constexpr std::uint32_t kLayers = 28;
  static constexpr std::uint32_t kDenseLead = 1;

  std::uint32_t n_layers{kLayers};
  std::uint32_t n_embd{kHidden};
  std::uint32_t n_ff{kIntermediate};
  std::uint32_t n_head{kNumHeads};
  std::uint32_t n_head_kv{kNumKvHeads};
  std::uint32_t head_dim{kHeadDim};
  std::uint32_t rotary_dim{kHeadDim};
  std::uint32_t n_ctx{524288};
  float rope_theta{5000000.0F};
  float rms_eps{1e-6F};
  std::uint32_t n_vocab{130560};
  std::uint32_t n_expert{kExperts};
  std::uint32_t n_expert_used{kExpertsUsed};
  std::uint32_t n_expert_shared{kSharedExperts};
  std::uint32_t n_ff_exp{kExpertIntermediate};
  std::uint32_t n_dense_lead{kDenseLead};
  bool expert_weights_norm{true};
  float expert_weights_scale{3.66F};
  std::uint32_t expert_gating_func{2};
  std::uint32_t bos_id{0};
  std::uint32_t eos_id{1};
  std::uint32_t im_end_id{130073};
};

/// Reads and validates the `minicpm5_moe.*` metadata, returning nullopt and an
/// explanation when the file is another shape than the kernels implement.
[[nodiscard]] std::optional<Config> ParseConfig(
    const core::GgufReader& reader, std::string* error = nullptr);

}  // namespace gufo::models::minicpm5

#endif  // GUFO_MODELS_MINICPM5_MOE_CONFIG_HPP_
