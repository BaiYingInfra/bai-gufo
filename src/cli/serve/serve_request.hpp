#ifndef BAINOVA_CLI_SERVE_SERVE_REQUEST_HPP_
#define BAINOVA_CLI_SERVE_SERVE_REQUEST_HPP_

#include "bainova/cli.h"
#include "src/serving/launch/serve_launch.hpp"

// `bainova serve` after the Rust command line (src/cli/dispatch/src/serve)
// parsed it: the request becomes the src/serving/launch configuration.

namespace bainova::cli {

/// The `ServeConfig` of `request`. Values the command line left unset keep
/// the configuration's defaults; without `--host` and `--port`, nonempty
/// `HOST` and a whole-integer `PORT` apply; strings reach C++ in the native
/// encoding, as the arguments do.
server::ServeConfig ServeConfigOf(const BainovaCliServeRequest& request);

}  // namespace bainova::cli

#endif  // BAINOVA_CLI_SERVE_SERVE_REQUEST_HPP_
