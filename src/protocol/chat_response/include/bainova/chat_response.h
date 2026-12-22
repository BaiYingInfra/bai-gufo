#ifndef BAINOVA_CHAT_RESPONSE_H
#define BAINOVA_CHAT_RESPONSE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BainovaChatStream BainovaChatStream;
typedef struct BainovaResponsesOutput BainovaResponsesOutput;
typedef struct BainovaAnthropicOutput BainovaAnthropicOutput;

typedef enum BainovaChatResponseStatus {
  BAINOVA_CHAT_RESPONSE_OK = 0,
  BAINOVA_CHAT_RESPONSE_CLOSED = 1,
  BAINOVA_CHAT_RESPONSE_INTERNAL = 2,
  /* The input is malformed; the reason went to the error writer. */
  BAINOVA_CHAT_RESPONSE_INVALID = 3,
} BainovaChatResponseStatus;

typedef enum BainovaChatFinishReason {
  BAINOVA_CHAT_FINISH_STOP = 0,
  BAINOVA_CHAT_FINISH_LENGTH = 1,
  BAINOVA_CHAT_FINISH_STOP_SEQUENCE = 2,
} BainovaChatFinishReason;

typedef struct BainovaChatBytes {
  const uint8_t* data;
  size_t len;
} BainovaChatBytes;

typedef struct BainovaChatToolCall {
  BainovaChatBytes id;
  BainovaChatBytes name;
  BainovaChatBytes arguments;
} BainovaChatToolCall;

typedef struct BainovaChatMetrics {
  size_t prompt_tokens;
  size_t completion_tokens;
  size_t cached_prompt_tokens;
  size_t reasoning_tokens;
  size_t draft_tokens;
  size_t draft_accepted_tokens;
  size_t draft_rounds;
  double prompt_tokens_per_second;
  double decode_ms;
  bool cache_hit;
  BainovaChatBytes cache_miss_reason;
  size_t cache_common_prefix_tokens;
  size_t cache_checkpoint_tokens;
  size_t cache_restore_bytes;
  size_t cache_snapshot_bytes;
  size_t cache_disk_queued_bytes;
  double cache_restore_ms;
  double cache_snapshot_ms;
  double cache_disk_enqueue_ms;
  bool cache_disk_hit;
  size_t prefill_tokens;
  size_t prefill_chunks;
  size_t active_decode_prefill_chunks;
  size_t max_prefill_chunk_tokens;
  size_t max_prefill_layer_groups;
  size_t prefill_yield_rounds;
  size_t queue_depth_at_submit;
  size_t client_queue_depth_at_submit;
  size_t resident_requests_at_admission;
  size_t requested_logical_concurrency;
  size_t physical_execution_width;
  double queue_ms;
  double shared_prefix_wait_ms;
  double prefill_ms;
  double ttft_ms;
  double mean_inter_token_ms;
  double max_inter_token_ms;
  BainovaChatBytes execution_plan;
  BainovaChatBytes component_cache_json;
  BainovaChatBytes timings_json;
} BainovaChatMetrics;

typedef struct BainovaChatNonStreamingInput {
  BainovaChatBytes id;
  int64_t created;
  BainovaChatBytes model;
  BainovaChatBytes reasoning;
  BainovaChatBytes text;
  const BainovaChatToolCall* calls;
  size_t calls_len;
  BainovaChatBytes logprobs_json;
  BainovaChatFinishReason finish_reason;
  bool cache_persist;
  const BainovaChatMetrics* metrics;
} BainovaChatNonStreamingInput;

typedef struct BainovaChatNamespaceEntry {
  BainovaChatBytes name;
  BainovaChatBytes ns;
} BainovaChatNamespaceEntry;

typedef struct BainovaResponsesConfig {
  BainovaChatBytes id;
  int64_t created_at;
  BainovaChatBytes model;
  bool parallel_tool_calls;
  BainovaChatBytes tool_choice;
  BainovaChatBytes forced_tool_name;
  const BainovaChatBytes* tool_definitions_json;
  size_t tool_definitions_len;
  const BainovaChatNamespaceEntry* namespaces;
  size_t namespaces_len;
  bool cache_persist;
  bool has_top_logprobs;
  uint32_t top_logprobs;
} BainovaResponsesConfig;

typedef struct BainovaChatToolDelta {
  size_t index;
  bool begin;
  BainovaChatBytes id;
  BainovaChatBytes name;
  BainovaChatBytes arguments;
  bool complete;
} BainovaChatToolDelta;

typedef bool (*BainovaChatWriteFn)(void* context, const uint8_t* data, size_t len);

/* One-shot JSON response encoders */

BainovaChatResponseStatus bainova_chat_error_response(BainovaChatBytes message,
                                                BainovaChatBytes error_type,
                                                BainovaChatBytes code,
                                                BainovaChatWriteFn write_fn,
                                                void* write_ctx);

BainovaChatResponseStatus bainova_chat_text_generation_error_response(
    BainovaChatBytes message, BainovaChatBytes code, bool has_required_bytes,
    size_t required_bytes, bool has_remaining_bytes, size_t remaining_bytes,
    BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_chat_input_tokens_response(size_t input_tokens,
                                                       BainovaChatWriteFn write_fn,
                                                       void* write_ctx);

BainovaChatResponseStatus bainova_chat_rendered_prompt_response(
    BainovaChatBytes prompt, BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_chat_non_streaming_response(
    const BainovaChatNonStreamingInput* input, BainovaChatWriteFn write_fn,
    void* write_ctx);

/* OpenAI Chat Completions SSE stream */

BainovaChatStream* bainova_chat_stream_new(BainovaChatBytes id, int64_t created,
                                     BainovaChatBytes model);
void bainova_chat_stream_free(BainovaChatStream* stream);

BainovaChatResponseStatus bainova_chat_stream_role(BainovaChatStream* stream,
                                             BainovaChatWriteFn write_fn,
                                             void* write_ctx);

BainovaChatResponseStatus bainova_chat_stream_text_delta(
    BainovaChatStream* stream, bool reasoning, BainovaChatBytes text,
    BainovaChatBytes logprobs_json, BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_chat_stream_empty_delta(BainovaChatStream* stream,
                                                    BainovaChatBytes logprobs_json,
                                                    BainovaChatWriteFn write_fn,
                                                    void* write_ctx);

BainovaChatResponseStatus bainova_chat_stream_tool_delta(
    BainovaChatStream* stream, const BainovaChatToolDelta* delta,
    BainovaChatBytes logprobs_json, BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_chat_stream_progress(
    BainovaChatStream* stream, BainovaChatBytes prompt_progress_json,
    BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_chat_stream_finish(
    BainovaChatStream* stream, BainovaChatFinishReason finish_reason,
    bool has_tool_calls, bool include_usage, bool cache_persist,
    const BainovaChatMetrics* metrics, BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_chat_stream_error(BainovaChatBytes message,
                                              BainovaChatBytes code,
                                              BainovaChatWriteFn write_fn,
                                              void* write_ctx);

/* OpenAI Responses API (/v1/responses) */

BainovaResponsesOutput* bainova_responses_output_new(
    const BainovaResponsesConfig* config, bool streaming);
void bainova_responses_output_free(BainovaResponsesOutput* output);

BainovaChatResponseStatus bainova_responses_output_begin(BainovaResponsesOutput* output,
                                                   BainovaChatWriteFn write_fn,
                                                   void* write_ctx);

BainovaChatResponseStatus bainova_responses_output_progress(
    BainovaResponsesOutput* output, BainovaChatBytes prompt_progress_json,
    BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_responses_output_append(
    BainovaResponsesOutput* output, BainovaChatBytes text, bool reasoning,
    BainovaChatBytes item_id, BainovaChatBytes logprobs_json,
    BainovaChatBytes stream_logprobs_json, BainovaChatWriteFn write_fn,
    void* write_ctx);

BainovaChatResponseStatus bainova_responses_output_tool(
    BainovaResponsesOutput* output, const BainovaChatToolDelta* delta,
    BainovaChatBytes fc_id, BainovaChatWriteFn write_fn, void* write_ctx);

BainovaChatResponseStatus bainova_responses_output_complete(
    BainovaResponsesOutput* output, BainovaChatFinishReason finish_reason,
    const BainovaChatMetrics* metrics, BainovaChatWriteFn write_fn, void* write_ctx,
    BainovaChatWriteFn body_fn, void* body_ctx);

BainovaChatResponseStatus bainova_responses_output_fail(BainovaResponsesOutput* output,
                                                  BainovaChatBytes message,
                                                  BainovaChatWriteFn write_fn,
                                                  void* write_ctx);

/* Anthropic Messages API (/v1/messages) */

BainovaAnthropicOutput* bainova_anthropic_output_new(BainovaChatBytes id,
                                               BainovaChatBytes model,
                                               bool streaming);
void bainova_anthropic_output_free(BainovaAnthropicOutput* output);

BainovaChatResponseStatus bainova_anthropic_output_begin(BainovaAnthropicOutput* output,
                                                   BainovaChatWriteFn write_fn,
                                                   void* write_ctx);

BainovaChatResponseStatus bainova_anthropic_output_append(BainovaAnthropicOutput* output,
                                                    BainovaChatBytes text,
                                                    bool reasoning,
                                                    BainovaChatWriteFn write_fn,
                                                    void* write_ctx);

/* BAINOVA_CHAT_RESPONSE_INVALID when a complete call's arguments are not JSON;
 * the parse error goes to error_fn. */
BainovaChatResponseStatus bainova_anthropic_output_tool(
    BainovaAnthropicOutput* output, const BainovaChatToolDelta* delta,
    BainovaChatWriteFn write_fn, void* write_ctx, BainovaChatWriteFn error_fn,
    void* error_ctx);

BainovaChatResponseStatus bainova_anthropic_output_complete(
    BainovaAnthropicOutput* output, BainovaChatFinishReason finish_reason,
    BainovaChatBytes stop_sequence, const BainovaChatMetrics* metrics,
    BainovaChatWriteFn write_fn, void* write_ctx, BainovaChatWriteFn body_fn,
    void* body_ctx);

BainovaChatResponseStatus bainova_anthropic_output_fail(BainovaAnthropicOutput* output,
                                                  BainovaChatBytes message,
                                                  BainovaChatWriteFn write_fn,
                                                  void* write_ctx);

#ifdef __cplusplus
}
#endif

#endif  // BAINOVA_CHAT_RESPONSE_H
