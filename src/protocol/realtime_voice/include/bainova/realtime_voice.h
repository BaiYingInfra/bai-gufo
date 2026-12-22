#ifndef BAINOVA_REALTIME_VOICE_H
#define BAINOVA_REALTIME_VOICE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BainovaRealtimeVoice BainovaRealtimeVoice;

typedef enum BainovaRealtimeVoiceStatus {
  BAINOVA_REALTIME_VOICE_OK = 0,
  BAINOVA_REALTIME_VOICE_CLOSED = 1,
  BAINOVA_REALTIME_VOICE_INTERNAL = 2,
} BainovaRealtimeVoiceStatus;

typedef enum BainovaRealtimeVoiceDecision {
  BAINOVA_REALTIME_VOICE_QUEUE = 0,
  BAINOVA_REALTIME_VOICE_CANCEL = 1,
  BAINOVA_REALTIME_VOICE_VAD_AUDIO = 2,
  BAINOVA_REALTIME_VOICE_HANDLED = 3,
} BainovaRealtimeVoiceDecision;

typedef struct BainovaRealtimeVoiceBytes {
  const uint8_t* data;
  size_t len;
} BainovaRealtimeVoiceBytes;

typedef struct BainovaRealtimeVoiceSettings {
  BainovaRealtimeVoiceBytes instructions;
  bool audio_output;
  const BainovaRealtimeVoiceBytes* tools;
  size_t tools_len;
  size_t max_output_tokens;
  bool reasoning;
  BainovaRealtimeVoiceBytes voice;
  BainovaRealtimeVoiceBytes response_instructions;
  bool call_tools;
  bool out_of_band;
} BainovaRealtimeVoiceSettings;

typedef struct BainovaRealtimeVoiceVadSettings {
  double threshold;
  int32_t prefix_padding_ms;
  int32_t silence_duration_ms;
  bool create_response;
  bool interrupt_response;
} BainovaRealtimeVoiceVadSettings;

typedef struct BainovaRealtimeVoiceFunctionCall {
  BainovaRealtimeVoiceBytes name;
  BainovaRealtimeVoiceBytes arguments;
} BainovaRealtimeVoiceFunctionCall;

typedef struct BainovaRealtimeVoiceResponseOutcome {
  bool ok;
  bool cancelled;
  bool incomplete;
  int64_t input_tokens;
  int64_t output_tokens;
  const BainovaRealtimeVoiceFunctionCall* calls;
  size_t calls_len;
  BainovaRealtimeVoiceBytes failure;
} BainovaRealtimeVoiceResponseOutcome;

typedef bool (*BainovaRealtimeVoiceSendFn)(void* context, const uint8_t* data,
                                        size_t len);
typedef void (*BainovaRealtimeVoiceBytesFn)(void* context, const uint8_t* data,
                                         size_t len);
typedef void (*BainovaRealtimeVoiceErrorSetFn)(void* error_ctx,
                                            const uint8_t* data, size_t len);
typedef void (*BainovaRealtimeVoiceActiveResponseFn)(
    void* context, const BainovaRealtimeVoiceSettings* settings,
    const uint8_t* response_id, size_t response_id_len);

/* Host callbacks invoked by worker-thread entry points. Callbacks must not
 * re-enter the same BainovaRealtimeVoice handle. */
typedef struct BainovaRealtimeVoiceHost {
  void* context;
  BainovaRealtimeVoiceSendFn send_event;
  bool (*configure)(void* context, const BainovaRealtimeVoiceSettings* settings,
                    BainovaRealtimeVoiceErrorSetFn set_error, void* error_ctx);
  void (*on_vad_settings)(void* context, bool has_vad,
                          const BainovaRealtimeVoiceVadSettings* vad);
  /* `record`: keep the turn's audio for `transcribe_turn`. */
  bool (*append_audio)(void* context, const uint8_t* pcm, size_t len,
                       bool record, BainovaRealtimeVoiceErrorSetFn set_error,
                       void* error_ctx);
  bool (*commit_audio)(void* context, bool* committed,
                       BainovaRealtimeVoiceErrorSetFn set_error, void* error_ctx);
  bool (*clear_audio)(void* context, BainovaRealtimeVoiceErrorSetFn set_error,
                      void* error_ctx);
  bool (*truncate_reply)(void* context, size_t samples,
                         BainovaRealtimeVoiceErrorSetFn set_error,
                         void* error_ctx);
  bool (*add_user_text)(void* context, const uint8_t* text, size_t len,
                        BainovaRealtimeVoiceErrorSetFn set_error, void* error_ctx);
  bool (*add_tool_outputs)(void* context, const BainovaRealtimeVoiceBytes* outputs,
                           size_t count, BainovaRealtimeVoiceErrorSetFn set_error,
                           void* error_ctx);
  bool (*serves_model)(void* context, const uint8_t* name, size_t len);
  /* Transcribes the recorded audio of the user turn committed last;
     `language` is empty when the model detects it. The host calls
     `on_transcript` once with the whole transcript. */
  bool (*transcribe_turn)(void* context, BainovaRealtimeVoiceBytes language,
                          BainovaRealtimeVoiceBytes prompt,
                          BainovaRealtimeVoiceBytesFn on_transcript,
                          void* transcript_ctx,
                          BainovaRealtimeVoiceErrorSetFn set_error,
                          void* error_ctx);
  bool (*delete_user_turn)(void* context, BainovaRealtimeVoiceErrorSetFn set_error,
                           void* error_ctx);
  bool (*supports_response_options)(void* context);
} BainovaRealtimeVoiceHost;

BainovaRealtimeVoice* bainova_realtime_voice_new(const uint8_t* id, size_t id_len,
                                           const uint8_t* model,
                                           size_t model_len);
void bainova_realtime_voice_free(BainovaRealtimeVoice* session);

BainovaRealtimeVoiceStatus bainova_realtime_voice_session_unavailable(
    const uint8_t* message, size_t message_len,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_session_created(
    const BainovaRealtimeVoice* session, BainovaRealtimeVoiceSendFn send_event,
    void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_error(
    const BainovaRealtimeVoice* session, const uint8_t* message,
    size_t message_len, const uint8_t* client_event, size_t client_event_len,
    const uint8_t* code, size_t code_len, BainovaRealtimeVoiceSendFn send_event,
    void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_classify_client_event(
    const BainovaRealtimeVoice* session, const uint8_t* raw, size_t raw_len,
    bool vad_active, bool responding, BainovaRealtimeVoiceDecision* decision,
    BainovaRealtimeVoiceBytesFn on_pcm, void* pcm_ctx,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_vad_speech_started(
    const BainovaRealtimeVoice* session, int64_t audio_start_ms,
    BainovaRealtimeVoiceBytesFn on_item_id, void* item_ctx,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_vad_speech_stopped(
    const BainovaRealtimeVoice* session, const uint8_t* item_id,
    size_t item_id_len, int64_t audio_end_ms,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_handle_client_event(
    const BainovaRealtimeVoice* session, const uint8_t* raw, size_t raw_len,
    bool audio_open, const BainovaRealtimeVoiceHost* host, bool* start_response);

BainovaRealtimeVoiceStatus bainova_realtime_voice_handle_vad_audio(
    const BainovaRealtimeVoice* session, const uint8_t* pcm, size_t pcm_len,
    bool audio_open, const BainovaRealtimeVoiceHost* host);

BainovaRealtimeVoiceStatus bainova_realtime_voice_handle_vad_clear(
    const BainovaRealtimeVoice* session, const BainovaRealtimeVoiceHost* host);

BainovaRealtimeVoiceStatus bainova_realtime_voice_handle_vad_commit(
    const BainovaRealtimeVoice* session, const uint8_t* item_id,
    size_t item_id_len, bool respond, bool interrupt_active,
    const BainovaRealtimeVoiceHost* host, bool* start_response);

BainovaRealtimeVoiceStatus bainova_realtime_voice_response_start(
    const BainovaRealtimeVoice* session,
    BainovaRealtimeVoiceActiveResponseFn on_active, void* active_ctx,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_response_reasoning(
    const BainovaRealtimeVoice* session, const uint8_t* text, size_t text_len,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_response_text(
    const BainovaRealtimeVoice* session, const uint8_t* text, size_t text_len,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_response_audio(
    const BainovaRealtimeVoice* session, const uint8_t* pcm, size_t pcm_len,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

BainovaRealtimeVoiceStatus bainova_realtime_voice_response_finish(
    const BainovaRealtimeVoice* session,
    const BainovaRealtimeVoiceResponseOutcome* outcome,
    BainovaRealtimeVoiceSendFn send_event, void* send_ctx);

/* The /v1/realtime?intent=transcription protocol. The handle owns all
   protocol state, and the host's live streams and voice activity detectors
   that it opened, which it frees through the host. Single-threaded: one
   receive loop drives it. */
typedef struct BainovaRealtimeTranscription BainovaRealtimeTranscription;

typedef enum BainovaRealtimeCall {
  BAINOVA_REALTIME_CALL_OK = 0,
  BAINOVA_REALTIME_CALL_FAILED = 1,
  BAINOVA_REALTIME_CALL_THREW = 2,
} BainovaRealtimeCall;

/* One runner call: text goes to on_text, which returns false to stop the
   runner; then the transcript (OK) or the failure (FAILED, or what() for
   THREW) goes to on_result. */
typedef struct BainovaRealtimeRun {
  void* call;
  bool (*on_text)(void* call, const uint8_t* text, size_t len);
  void (*on_result)(void* call, const uint8_t* text, size_t len);
} BainovaRealtimeRun;

/* noise: a stopped turn with too little voiced audio. */
typedef struct BainovaRealtimeVadEvent {
  bool start;
  bool noise;
  uint64_t sample;
  size_t offset;
} BainovaRealtimeVadEvent;

/* Stored by the session; context outlives it. Callbacks never re-enter it.
   Audio is 24 kHz: PCM16 bytes or mono floats. */
typedef struct BainovaRealtimeTranscriptionHost {
  void* context;
  BainovaRealtimeVoiceSendFn send_text;
  bool (*cancelled)(void* context);
  bool (*serves_model)(void* context, const uint8_t* name, size_t len);
  /* One info line, without the request id. */
  void (*log_info)(void* context, const uint8_t* line, size_t len);
  /* Sets the chunks and the 16 kHz samples transcribed. */
  BainovaRealtimeCall (*transcribe)(void* context, const uint8_t* pcm16,
                                 size_t len, BainovaRealtimeVoiceBytes language,
                                 BainovaRealtimeVoiceBytes prompt, size_t* chunks,
                                 size_t* samples, const BainovaRealtimeRun* run);
  /* NULL with the failure to run->on_result. language may be empty. */
  void* (*live_open)(void* context, BainovaRealtimeVoiceBytes language,
                     const BainovaRealtimeRun* run);
  BainovaRealtimeCall (*live_push)(void* context, void* live, const float* samples,
                                size_t n, const BainovaRealtimeRun* run);
  BainovaRealtimeCall (*live_finish)(void* context, void* live,
                                  const BainovaRealtimeRun* run);
  void (*live_free)(void* context, void* live);
  /* NULL with the failure to run->on_result. */
  void* (*vad_open)(void* context, double threshold,
                    int32_t silence_duration_ms, const BainovaRealtimeRun* run);
  /* Events go to on_event; returns whether speech continues. */
  bool (*vad_push)(void* context, void* vad, const float* samples, size_t n,
                   void (*on_event)(void* events,
                                    const BainovaRealtimeVadEvent* event),
                   void* events);
  void (*vad_free)(void* context, void* vad);
} BainovaRealtimeTranscriptionHost;

/* NULL on invalid input. */
BainovaRealtimeTranscription* bainova_realtime_transcription_new(
    const uint8_t* id, size_t id_len, const uint8_t* model, size_t model_len,
    bool supports_live, const BainovaRealtimeTranscriptionHost* host);
void bainova_realtime_transcription_free(BainovaRealtimeTranscription* session);
/* Sends session.created. */
BainovaRealtimeVoiceStatus bainova_realtime_transcription_start(
    BainovaRealtimeTranscription* session);
/* Handles one client text message. CLOSED: a send failed or the socket was
   cancelled. INTERNAL: invalid input or a bug. */
BainovaRealtimeVoiceStatus bainova_realtime_transcription_handle(
    BainovaRealtimeTranscription* session, const uint8_t* raw, size_t len);

#ifdef __cplusplus
}
#endif

#endif  // BAINOVA_REALTIME_VOICE_H
