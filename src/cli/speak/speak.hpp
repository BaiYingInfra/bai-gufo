#ifndef BAINOVA_CLI_SPEAK_HPP_
#define BAINOVA_CLI_SPEAK_HPP_

#include <string>
#include <vector>

#include "bainova/ext/tts.hpp"

namespace bainova::cli {

/// `bainova speak` after its command line was read (src/cli/dispatch):
/// validates the options and runs the speech model's driver; returns the
/// exit code.
[[nodiscard]] int RunSpeak(ext::SpeakOptions o,
                           const std::vector<std::string>& positionals);

}  // namespace bainova::cli

#endif  // BAINOVA_CLI_SPEAK_HPP_
