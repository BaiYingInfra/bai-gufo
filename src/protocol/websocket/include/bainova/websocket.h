#ifndef BAINOVA_WEBSOCKET_H_
#define BAINOVA_WEBSOCKET_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust WebSocket component (RFC 6455): the frame
   reader for the frames a client sends (section 5), which the Rust HTTP
   server reads its connections with, and the Sec-WebSocket-Accept key of the
   opening handshake (section 4.2.2), which
   src/protocol/websocket/cpp/websocket.cpp answers upgrades with. */
typedef struct BainovaWsReader BainovaWsReader;

typedef enum BainovaWsEventKind {
  /* The read callback failed before a whole frame arrived. */
  BAINOVA_WS_END = 0,
  /* A complete text message in UTF-8. */
  BAINOVA_WS_MESSAGE = 1,
  /* A ping, to answer with a pong carrying its payload. */
  BAINOVA_WS_PING = 2,
  /* The client's close frame, whose payload the reply echoes. */
  BAINOVA_WS_CLOSE = 3,
  /* A protocol violation, to answer with a close frame with `code`: 1002 for
     a malformed frame, 1007 for text or a close reason that is not UTF-8,
     1009 for more than max_message bytes, 1011 if the payload could not be
     allocated. */
  BAINOVA_WS_ERROR = 4,
  /* A caller bug (null pointer) or a reader bug. */
  BAINOVA_WS_INTERNAL = 5,
} BainovaWsEventKind;

typedef struct BainovaWsEvent {
  BainovaWsEventKind kind;
  uint16_t code;
  /* The text of a message, or the payload of a ping or close frame; valid
     until the next call with the same reader. */
  const uint8_t* data;
  size_t len;
} BainovaWsEvent;

/* Fills len bytes at data and returns nonzero, or returns 0 once the
   connection is over. */
typedef int (*BainovaWsReadFn)(void* context, uint8_t* data, size_t len);

/* A reader for messages of at most max_message bytes, or NULL if it could
   not be allocated. */
BainovaWsReader* bainova_ws_reader_new(size_t max_message);

void bainova_ws_reader_free(BainovaWsReader* reader);

/* Reads frames through read until the next event, which it stores in *event.
   Pongs are skipped and fragments joined. After an end, close, error or
   internal event, the connection is over. */
void bainova_ws_reader_next(BainovaWsReader* reader, BainovaWsReadFn read, void* context,
                         BainovaWsEvent* event);

/* The length of a Sec-WebSocket-Accept value (base64 of a SHA-1 digest). */
#define BAINOVA_WS_ACCEPT_LEN 28

typedef enum BainovaWsAcceptStatus {
  BAINOVA_WS_ACCEPT_OK = 0,
  /* A caller bug (null pointer with a nonzero length, out_len other than
     BAINOVA_WS_ACCEPT_LEN) or a bug in the derivation. */
  BAINOVA_WS_ACCEPT_INTERNAL = 1,
} BainovaWsAcceptStatus;

/* Writes the Sec-WebSocket-Accept value for the Sec-WebSocket-Key of
   key_len bytes (RFC 6455, section 4.2.2): base64 of SHA-1 of the key and
   the GUID. out holds out_len == BAINOVA_WS_ACCEPT_LEN bytes, which may be
   uninitialized; it is fully written on success. The key is not validated. */
BainovaWsAcceptStatus bainova_ws_accept_key(const uint8_t* key, size_t key_len,
                                      uint8_t* out, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif
