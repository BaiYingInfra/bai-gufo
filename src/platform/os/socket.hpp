#ifndef BAINOVA_CORE_PLATFORM_SOCKET_HPP_
#define BAINOVA_CORE_PLATFORM_SOCKET_HPP_

/// Socket headers and the close-on-exec socket-type flag, so subsystem code
/// needs no per-OS includes. Include winsock2.h before windows.h on Windows,
/// with the macro guards that keep its min/max macros out of std:: calls.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

namespace bainova::platform {
// socket(2) on Windows has no close-on-exec type flag; created sockets stay
// inheritable.
inline constexpr int kSocketCloexec = 0;
}  // namespace bainova::platform
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

namespace bainova::platform {
inline constexpr int kSocketCloexec = SOCK_CLOEXEC;
}  // namespace bainova::platform
#endif

#endif  // BAINOVA_CORE_PLATFORM_SOCKET_HPP_
