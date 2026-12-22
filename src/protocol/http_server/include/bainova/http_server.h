#ifndef BAINOVA_HTTP_SERVER_H_
#define BAINOVA_HTTP_SERVER_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BainovaHttpServer BainovaHttpServer;
typedef struct BainovaHttpResponder BainovaHttpResponder;
typedef struct BainovaHttpStream BainovaHttpStream;
typedef struct BainovaHttpCancel BainovaHttpCancel;
typedef struct BainovaWsSession BainovaWsSession;
typedef struct BainovaLoadingResponder BainovaLoadingResponder;

typedef struct BainovaHttpSliceView {
  const uint8_t* data;
  size_t len;
} BainovaHttpSliceView;

typedef struct BainovaHttpHeaderView {
  BainovaHttpSliceView name;
  BainovaHttpSliceView value;
} BainovaHttpHeaderView;

typedef struct BainovaHttpRequestView {
  BainovaHttpSliceView method;
  BainovaHttpSliceView path;
  BainovaHttpSliceView query;
  BainovaHttpSliceView body;
  const BainovaHttpHeaderView* headers;
  size_t headers_len;
  /* The socket peer, or for a loopback peer the client a local proxy named
     in X-Forwarded-For. */
  BainovaHttpSliceView client_addr;
  int http11;
  const BainovaHttpCancel* cancel; /* borrowed for the handler call */
  /* Nonzero when the transport refused the request before reading it whole:
     the HTTP status (400, 413, 431 or 500) to answer with. The body is then
     empty and the connection closes after the response. */
  int rejection;
} BainovaHttpRequestView;

typedef void (*BainovaHttpBytesSink)(void* context, const uint8_t* data,
                                  size_t len);

/* Called on a blocking thread for each incoming request.
   Must invoke one of bainova_http_respond_buffered,
   bainova_http_respond_stream_begin, or bainova_http_respond_websocket on responder
   before returning. */
typedef void (*BainovaHttpHandlerFn)(void* context,
                                  const BainovaHttpRequestView* request,
                                  BainovaHttpResponder* responder);

/* Returns nonzero when the device is lost. Polled periodically by the listener
   and after each request. May be NULL. */
typedef int (*BainovaHttpDeviceLostFn)(void* context);

/* Largest health reply a BainovaHttpLivenessFn can write. The transport sizes its
   buffer with this and the application refuses to answer rather than truncate,
   so the two numbers must move together: the Rust side mirrors it as
   LIVENESS_REPLY_MAX in src/protocol/http_server/src/connection.rs. Today's
   largest reply - the device-lost 503 with its CORS headers - needs well under
   a third of it. */
#define BAINOVA_HTTP_LIVENESS_REPLY_MAX 1024

/* Writes the whole health answer - status line, the application's shared
   response headers, Content-Length, Connection: close and body - into `buf`
   and returns its length. Called from the transport when the connection budget
   is spent, so no request slot exists: it reaches scheduler state only - an
   atomic load behind a short shared_ptr snapshot lock - and never a queue, a
   batch or a device call, which is what keeps it from taking work past the
   budget. Returns 0 having written nothing when no answer could be produced,
   and the transport then closes the connection unanswered. A NULL callback is
   the ordinary refusal instead, byte-identical: it is the absence of an
   application, not a failure to answer. */
typedef size_t (*BainovaHttpLivenessFn)(void* context, uint8_t* buf,
                                     size_t buf_len);

/* Called on the request's handler thread once a WebSocket upgrade completes,
   from within bainova_http_respond_websocket. */
typedef void (*BainovaWsHandlerFn)(void* context, BainovaWsSession* session);

typedef struct BainovaHttpServerConfig {
  const uint8_t* host;
  size_t host_len;
  int port;
  size_t max_request_body_bytes;
  size_t max_connections;
  uint64_t sse_heartbeat_interval_ms;
  int keep_alive;
  uint64_t keep_alive_idle_timeout_ms;
  size_t max_requests_per_connection;
  BainovaHttpHandlerFn handler;
  void* handler_context;
  BainovaHttpDeviceLostFn device_lost;
  void* device_lost_context;
  /* Answers a health poll that arrives with the connection budget spent.
     Appended last and mirrored field-for-field, in order, by the #[repr(C)]
     BainovaHttpServerConfig in src/protocol/http_server/src/lib.rs: the two
     declarations must change together. */
  BainovaHttpLivenessFn liveness;
  void* liveness_context;
} BainovaHttpServerConfig;

/* Returns 1 if host is a valid numeric IPv4 or IPv6 literal (with optional
   %<scope> on IPv6), 0 otherwise. */
int bainova_http_is_listen_address(const uint8_t* host, size_t host_len);

/* Binds and listens. Returns NULL on failure and passes an error message to
   error_sink (if non-NULL). */
BainovaHttpServer* bainova_http_server_start(const BainovaHttpServerConfig* config,
                                       BainovaHttpBytesSink error_sink,
                                       void* error_context);

/* Returns the bound port (useful when config->port == 0). */
int bainova_http_server_port(const BainovaHttpServer* server);

/* Blocks serving connections until bainova_http_server_stop is called.
   Returns 0 on normal shutdown, -1 on internal error. */
int bainova_http_server_run(BainovaHttpServer* server);

/* Signals the server to stop accepting and shuts down active connections.
   Safe to call from any thread. */
void bainova_http_server_stop(BainovaHttpServer* server);

/* Frees the server handle. Calls stop if not already stopped. */
void bainova_http_server_free(BainovaHttpServer* server);

/* Returns 1 if the client has disconnected or the request was cancelled. */
int bainova_http_cancel_is_cancelled(const BainovaHttpCancel* cancel);
/* Keep a cancellation flag beyond the handler call. Null is a no-op. */
const BainovaHttpCancel* bainova_http_cancel_retain(const BainovaHttpCancel* cancel);
void bainova_http_cancel_release(const BainovaHttpCancel* cancel);

/* Sends a buffered response. Returns 1 if delivered, 0 if disconnected. */
int bainova_http_respond_buffered(BainovaHttpResponder* responder, int status,
                               const BainovaHttpHeaderView* headers,
                               size_t headers_len, const uint8_t* body,
                               size_t body_len);

/* Begins a streaming response.
   If defer_headers is nonzero, headers are not sent until the first
   bainova_http_stream_write (so if the handler fails before writing, it may still
   call bainova_http_respond_buffered after calling bainova_http_stream_abort).
   on_heartbeat (if non-NULL) is called when an SSE heartbeat ping is sent. */
BainovaHttpStream* bainova_http_respond_stream_begin(
    BainovaHttpResponder* responder, int status, const BainovaHttpHeaderView* headers,
    size_t headers_len, int is_sse, int defer_headers,
    BainovaHttpBytesSink on_heartbeat, void* on_heartbeat_context);

/* Writes a chunk to the stream. Returns 1 on success, 0 if client is gone. */
int bainova_http_stream_write(BainovaHttpStream* stream, const uint8_t* data,
                           size_t len);

/* Finishes and frees the stream. If complete is 0 and headers were already
   sent, the stream terminates with an error (leaving chunked encoding
   unterminated). Returns 1 if the client remained connected, 0 otherwise. */
int bainova_http_stream_end(BainovaHttpStream* stream, int complete);

/* Aborts a deferred stream before headers were sent, freeing the stream handle
   so the caller can send a buffered error response on the same responder. */
void bainova_http_stream_abort_deferred(BainovaHttpStream* stream,
                                     BainovaHttpResponder* responder);

/* Upgrades the connection to a WebSocket (status 101), runs ws_handler on the
   calling thread once the upgrade completes and returns after the session has
   ended. Returns 1 if the session ran, 0 if the upgrade failed, in which case
   ws_handler is not called. */
int bainova_http_respond_websocket(BainovaHttpResponder* responder, int status,
                                const BainovaHttpHeaderView* headers,
                                size_t headers_len, BainovaWsHandlerFn ws_handler,
                                void* ws_context);

/* WebSocket session operations (valid inside BainovaWsHandlerFn). */
int bainova_ws_session_receive(BainovaWsSession* session, BainovaHttpBytesSink sink,
                            void* sink_context);
int bainova_ws_session_send_text(BainovaWsSession* session, const uint8_t* data,
                              size_t len);
int bainova_ws_session_send_binary(BainovaWsSession* session, const uint8_t* data,
                                size_t len);
void bainova_ws_session_close(BainovaWsSession* session, uint16_t code);
int bainova_ws_session_is_closed(const BainovaWsSession* session);

/* LoadingResponder: best-effort 503 responder while a model loads.
   Returns NULL if port <= 0 or the address cannot be bound. */
BainovaLoadingResponder* bainova_loading_responder_start(const uint8_t* host,
                                                   size_t host_len, int port);
void bainova_loading_responder_set_progress(BainovaLoadingResponder* responder,
                                         double progress,
                                         const uint8_t* message,
                                         size_t message_len);
void bainova_loading_responder_stop(BainovaLoadingResponder* responder);
void bainova_loading_responder_free(BainovaLoadingResponder* responder);

#ifdef __cplusplus
}
#endif

#endif  // BAINOVA_HTTP_SERVER_H_
