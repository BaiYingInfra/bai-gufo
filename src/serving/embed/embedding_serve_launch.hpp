#ifndef BAINOVA_SERVING_EMBED_EMBEDDING_SERVE_LAUNCH_HPP_
#define BAINOVA_SERVING_EMBED_EMBEDDING_SERVE_LAUNCH_HPP_

// `bainova serve` for the embedding modality: its configuration and launcher,
// run by `RunServer` (src/serving/launch/serve_launch.hpp).
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "src/serving/launch/serve_config.hpp"

namespace bainova::server {

/// `bainova serve embedding`.
struct EmbeddingServeConfig {
  std::filesystem::path model;
  std::vector<std::string> served_model_names;
  std::string default_prompt_name;
};

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the embedding
/// services into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchEmbeddingServer(ServeLaunchContext& context,
                                                 EmbeddingServeConfig& config);

}  // namespace bainova::server

#endif  // BAINOVA_SERVING_EMBED_EMBEDDING_SERVE_LAUNCH_HPP_
