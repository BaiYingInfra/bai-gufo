#ifndef BAINOVA_CLI_TRANSCRIBE_HPP_
#define BAINOVA_CLI_TRANSCRIBE_HPP_

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "bainova/ext/registry.hpp"

namespace bainova::cli {

/// `bainova transcribe` after its command line was read (src/cli/dispatch).
struct TranscribeRequest {
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::filesystem::path audio;
  std::string language;
  std::string context;
  std::string format = "text";
  std::size_t maximum_tokens = 256;
  std::size_t capacity = 1024;
  std::size_t repeat = 1;
  std::size_t warmup = 0;
  bool live = false;
  std::vector<std::string> positionals;
  /// The provider option tokens, as `ext::ParseOptions` reads them.
  std::vector<std::string> provider_options;
};

/// Validates and runs the transcription; returns the exit code.
[[nodiscard]] int RunTranscribe(const ext::Registry& registry,
                                TranscribeRequest arguments);

}  // namespace bainova::cli

#endif  // BAINOVA_CLI_TRANSCRIBE_HPP_
