#ifndef BAINOVA_CLI_DECIDE_HPP_
#define BAINOVA_CLI_DECIDE_HPP_

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "bainova/ext/registry.hpp"

namespace bainova::cli {

/// `bainova decide` after its command line was read (src/cli/dispatch).
struct DecideRequest {
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::filesystem::path request;
  std::size_t context = 8192;
  bool jsonl = false;
  /// The provider option tokens, as `ext::ParseOptions` reads them.
  std::vector<std::string> provider_options;
};

/// Validates and answers the request; returns the exit code.
int RunDecide(const ext::Registry& registry, const DecideRequest& request);

}  // namespace bainova::cli

#endif
