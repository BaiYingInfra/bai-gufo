#pragma once

#include <string>

namespace bainova::cli {
// These inspect the generated registry without loading models or probing HIP.
std::string ExtensionDiagnostics(bool json);
}  // namespace bainova::cli
