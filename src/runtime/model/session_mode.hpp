#ifndef BAINOVA_CORE_SESSION_MODE_HPP_
#define BAINOVA_CORE_SESSION_MODE_HPP_

namespace bainova::core {

/// Per-session execution choice, independent of resident model capabilities.
enum class SessionMode { kAutoregressive, kSpeculative };

}  // namespace bainova::core

#endif  // BAINOVA_CORE_SESSION_MODE_HPP_
