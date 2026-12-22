#ifndef BAINOVA_SPEECH_STREAM_H
#define BAINOVA_SPEECH_STREAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The /v1/audio/speech/stream protocol. The handle owns all protocol state
   and is single-threaded: one receive loop drives it. */
typedef struct BainovaSpeechStream BainovaSpeechStream;

typedef enum BainovaSpeechCall {
  BAINOVA_SPEECH_CALL_OK = 0,
  BAINOVA_SPEECH_CALL_FAILED = 1,
  BAINOVA_SPEECH_CALL_THREW = 2,
} BainovaSpeechCall;

typedef bool (*BainovaSpeechSinkFn)(void* ctx, const uint8_t* data, size_t len);
typedef void (*BainovaSpeechBytesFn)(void* ctx, const uint8_t* data, size_t len);

typedef struct BainovaSpeechStreamService {
  const uint8_t* model_id;
  size_t model_id_len;
  uint32_t sample_rate;
  /* The task_type values the checkpoint accepts. */
  bool task_base;
  bool task_voice_design;
  bool task_custom_voice;
} BainovaSpeechStreamService;

/* Stored by the session; context outlives it. Callbacks never re-enter it.
   FAILED: on_error gets the error to report. THREW: on_error gets what(). */
typedef struct BainovaSpeechStreamHost {
  void* context;
  BainovaSpeechSinkFn send_text;
  BainovaSpeechSinkFn send_binary;
  bool (*cancelled)(void* context);
  /* One info line, without the request id. */
  void (*log_info)(void* context, const uint8_t* line, size_t len);
  /* Validates one /v1/audio/speech body; FAILED with the validation body. */
  BainovaSpeechCall (*validate)(void* context, const uint8_t* body, size_t len,
                             BainovaSpeechBytesFn on_error, void* error_ctx);
  /* Runs one /v1/audio/speech body. Before the first on_audio call, sets
     *chunked: the response had a streaming body, whose chunks go to on_audio;
     otherwise the whole body goes to on_audio once. FAILED: the body of a
     non-200 response or the stream's error code. */
  BainovaSpeechCall (*synthesize)(void* context, const uint8_t* body, size_t len,
                               BainovaSpeechSinkFn on_audio, void* audio_ctx,
                               bool* chunked, BainovaSpeechBytesFn on_error,
                               void* error_ctx);
} BainovaSpeechStreamHost;

/* NULL on invalid input. */
BainovaSpeechStream* bainova_speech_stream_new(const BainovaSpeechStreamService* service,
                                         const BainovaSpeechStreamHost* host);
void bainova_speech_stream_free(BainovaSpeechStream* stream);
/* Returns 0 to keep reading, 1000 to end the session or 1011 to close it as
   failed (also on invalid input or a bug). */
uint16_t bainova_speech_stream_handle(BainovaSpeechStream* stream, const uint8_t* raw,
                                   size_t len);

#ifdef __cplusplus
}
#endif

#endif  // BAINOVA_SPEECH_STREAM_H
