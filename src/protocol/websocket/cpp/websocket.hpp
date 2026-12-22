#ifndef BAINOVA_PROTOCOL_WEBSOCKET_HPP_
#define BAINOVA_PROTOCOL_WEBSOCKET_HPP_

#include <cstdint>
#include <string>
#include <string_view>

struct BainovaWsSession;

namespace bainova::server {

// RFC 6455 handshake: a Sec-WebSocket-Key is 16 bytes in canonical base64.
[[nodiscard]] bool IsWebSocketKey(std::string_view key);

// The Sec-WebSocket-Accept value for a valid key. Throws std::runtime_error
// when the digest fails.
[[nodiscard]] std::string WebSocketAccept(std::string_view key);

// Thin C++ wrapper over the Rust `BainovaWsSession` driven by hyper's upgraded
// stream and `bainova-websocket`'s RFC 6455 frame reader.
class WebSocket {
public:
  explicit WebSocket(BainovaWsSession* session);
  ~WebSocket();
  WebSocket(const WebSocket&) = delete;
  WebSocket& operator=(const WebSocket&) = delete;
  bool Receive(std::string* text);
  bool SendText(std::string_view text);
  bool SendBinary(std::string_view bytes);
  void Close(std::uint16_t code = 1000);
  bool cancelled() const;

private:
  BainovaWsSession* session_;
};

}  // namespace bainova::server
#endif  // BAINOVA_PROTOCOL_WEBSOCKET_HPP_
