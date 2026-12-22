#pragma once

#include <bainova/ext/detail/api_version.hpp>

namespace bainova::ext {
// Pre-1.0 compatibility is one minor series and an additive revision floor.
std::string_view RuntimeApiVersion();
}  // namespace bainova::ext
