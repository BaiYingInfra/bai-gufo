#include "src/models/minicpm5_moe/config.hpp"

#include <string>
#include <string_view>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::models::minicpm5 {
namespace {

constexpr std::string_view kArchitecture = "minicpm5_moe";

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

std::uint32_t RequiredU32(const core::GgufReader& reader, std::string_view key,
                          std::string* error) {
  const auto value = reader.GetMetadataUint32(key);
  if (!value) {
    Fail(error, "minicpm5_moe metadata is missing '" + std::string(key) + "'");
    return 0;
  }
  return *value;
}

}  // namespace

std::optional<Config> ParseConfig(const core::GgufReader& reader,
                                  std::string* error) {
  const auto architecture = reader.GetMetadataString("general.architecture");
  if (!architecture || *architecture != kArchitecture) {
    Fail(error, "GGUF architecture is not minicpm5_moe");
    return std::nullopt;
  }

  Config config;
  std::string parse_error;
  const std::string p = "minicpm5_moe.";
  config.n_layers = RequiredU32(reader, p + "block_count", &parse_error);
  config.n_embd = RequiredU32(reader, p + "embedding_length", &parse_error);
  config.n_ff = RequiredU32(reader, p + "feed_forward_length", &parse_error);
  config.n_head = RequiredU32(reader, p + "attention.head_count", &parse_error);
  config.n_head_kv = RequiredU32(reader, p + "attention.head_count_kv", &parse_error);
  config.n_ctx = RequiredU32(reader, p + "context_length", &parse_error);
  config.n_expert = RequiredU32(reader, p + "expert_count", &parse_error);
  config.n_expert_used = RequiredU32(reader, p + "expert_used_count", &parse_error);
  config.n_expert_shared =
      RequiredU32(reader, p + "expert_shared_count", &parse_error);
  config.n_ff_exp =
      RequiredU32(reader, p + "expert_feed_forward_length", &parse_error);
  config.n_dense_lead =
      RequiredU32(reader, p + "leading_dense_block_count", &parse_error);
  config.head_dim = RequiredU32(reader, p + "attention.key_length", &parse_error);
  config.rotary_dim = RequiredU32(reader, p + "rope.dimension_count", &parse_error);
  config.expert_gating_func =
      RequiredU32(reader, p + "expert_gating_func", &parse_error);
  if (const auto value = reader.GetMetadataFloat32(p + "rope.freq_base")) {
    config.rope_theta = *value;
  } else {
    Fail(error, "minicpm5_moe metadata is missing 'rope.freq_base'");
    return std::nullopt;
  }
  if (const auto value =
          reader.GetMetadataFloat32(p + "attention.layer_norm_rms_epsilon")) {
    config.rms_eps = *value;
  } else {
    Fail(error,
         "minicpm5_moe metadata is missing "
         "'attention.layer_norm_rms_epsilon'");
    return std::nullopt;
  }
  if (const auto value = reader.GetMetadataUint32(p + "expert_weights_norm")) {
    config.expert_weights_norm = *value != 0;
  }
  if (const auto value = reader.GetMetadataFloat32(p + "expert_weights_scale")) {
    config.expert_weights_scale = *value;
  }
  config.n_vocab = static_cast<std::uint32_t>(
      reader.GetMetadataStringArray("tokenizer.ggml.tokens").size());
  if (const auto value = reader.GetMetadataUint32("tokenizer.ggml.bos_token_id")) {
    config.bos_id = *value;
  }
  if (const auto value = reader.GetMetadataUint32("tokenizer.ggml.eos_token_id")) {
    config.eos_id = *value;
  }
  if (!parse_error.empty()) {
    Fail(error, parse_error);
    return std::nullopt;
  }

  const std::uint32_t value_length =
      reader.GetMetadataUint32(p + "attention.value_length").value_or(
          config.head_dim);
  const auto reject = [&](std::string message) -> std::optional<Config> {
    Fail(error, "unsupported minicpm5_moe shape: " + std::move(message));
    return std::nullopt;
  };
  if (config.n_layers != Config::kLayers) {
    return reject("block_count " + std::to_string(config.n_layers) + ", want " +
                  std::to_string(Config::kLayers));
  }
  if (config.n_embd != Config::kHidden || config.n_embd % 256 != 0) {
    return reject("embedding_length " + std::to_string(config.n_embd));
  }
  if (config.n_ff != Config::kIntermediate || config.n_ff % 256 != 0) {
    return reject("feed_forward_length " + std::to_string(config.n_ff));
  }
  if (config.n_head != Config::kNumHeads ||
      config.n_head_kv != Config::kNumKvHeads ||
      config.head_dim != Config::kHeadDim ||
      value_length != Config::kHeadDim ||
      config.rotary_dim != Config::kHeadDim) {
    return reject("attention heads or dimensions");
  }
  if (config.n_expert != Config::kExperts ||
      config.n_expert_used != Config::kExpertsUsed ||
      config.n_expert_shared != Config::kSharedExperts ||
      config.n_ff_exp != Config::kExpertIntermediate ||
      config.n_ff_exp % 256 != 0) {
    return reject("mixture-of-experts geometry");
  }
  if (config.n_dense_lead != Config::kDenseLead ||
      config.n_dense_lead >= config.n_layers) {
    return reject("leading_dense_block_count");
  }
  if (config.expert_gating_func != 2) {
    return reject("expert_gating_func " +
                  std::to_string(config.expert_gating_func));
  }
  if (config.n_vocab == 0) {
    return reject("empty vocabulary");
  }
  return config;
}

}  // namespace gufo::models::minicpm5