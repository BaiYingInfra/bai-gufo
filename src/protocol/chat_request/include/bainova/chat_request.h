#ifndef BAINOVA_CHAT_REQUEST_H_
#define BAINOVA_CHAT_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust chat request decoder. src/serving/text/
   chat_request.cpp builds ChatRequest from the events it emits and runs the
   C++ helpers the completions endpoints share when the decoder asks. */

typedef enum BainovaChatDecode {
  BAINOVA_CHAT_ACCEPTED = 0,
  /* The client sent a request the API rejects: the reject callback got it, or
     a host_field callback returned BAINOVA_CHAT_HOST_REJECTED. */
  BAINOVA_CHAT_REJECTED = 1,
  BAINOVA_CHAT_NO_MEMORY = 2,
  /* A callback failed; the caller rethrows what it recorded. */
  BAINOVA_CHAT_STOPPED = 3,
  /* A caller bug (null pointer, unknown API) or a decoder bug. */
  BAINOVA_CHAT_INTERNAL = 4,
} BainovaChatDecode;

typedef enum BainovaChatApi {
  /* Chat Completions (ParseRequest). */
  BAINOVA_CHAT_API_CHAT = 0,
  /* Responses (ReadOpenAiResponseChat). */
  BAINOVA_CHAT_API_RESPONSES = 1,
  /* Messages (ReadAnthropicChat). */
  BAINOVA_CHAT_API_MESSAGES = 2,
  /* ParseOpenAiResponseControls on the request in BainovaChatDefaults. */
  BAINOVA_CHAT_FRAGMENT_RESPONSE_CONTROLS = 3,
  /* ParseOpenAiResponseMessage: one Responses item into one message. */
  BAINOVA_CHAT_FRAGMENT_RESPONSE_ITEM = 4,
  /* ParseAnthropicToolControls on the request in BainovaChatDefaults. */
  BAINOVA_CHAT_FRAGMENT_ANTHROPIC_TOOLS = 5,
  BAINOVA_CHAT_FRAGMENT_LORA = 6,
} BainovaChatApi;

/* Values of an optional field: unset, false or true. */
#define BAINOVA_CHAT_UNSET (-1)

/* tokenization::ChatRole; src/serving/text/chat_request.cpp checks each. */
typedef enum BainovaChatRole {
  BAINOVA_CHAT_ROLE_SYSTEM = 0,
  BAINOVA_CHAT_ROLE_DEVELOPER = 1,
  BAINOVA_CHAT_ROLE_USER = 2,
  BAINOVA_CHAT_ROLE_ASSISTANT = 3,
  BAINOVA_CHAT_ROLE_TOOL = 4,
} BainovaChatRole;

/* ReasoningEffort. */
typedef enum BainovaChatEffort {
  BAINOVA_CHAT_EFFORT_MINIMAL = 0,
  BAINOVA_CHAT_EFFORT_LOW = 1,
  BAINOVA_CHAT_EFFORT_MEDIUM = 2,
  BAINOVA_CHAT_EFFORT_HIGH = 3,
  BAINOVA_CHAT_EFFORT_XHIGH = 4,
  BAINOVA_CHAT_EFFORT_MAX = 5,
} BainovaChatEffort;

/* ChatRequest::ToolChoice. */
typedef enum BainovaChatToolChoice {
  BAINOVA_CHAT_TOOL_CHOICE_AUTO = 0,
  BAINOVA_CHAT_TOOL_CHOICE_NONE = 1,
  BAINOVA_CHAT_TOOL_CHOICE_REQUIRED = 2,
} BainovaChatToolChoice;

/* ReasoningOptions; each field is BAINOVA_CHAT_UNSET when absent. effort is a
   BainovaChatEffort. budget_tokens counts only when has_budget is 1. */
typedef struct BainovaChatReasoning {
  int32_t enabled;
  int32_t effort;
  int32_t preserve_thinking;
  uint8_t has_budget;
  uint64_t budget_tokens;
} BainovaChatReasoning;

/* Bytes valid during the call that receives them. data is null only when len
   is 0. */
typedef struct BainovaChatBytes {
  const uint8_t* data;
  size_t len;
} BainovaChatBytes;

typedef struct BainovaChatDefaults {
  /* Chat: the name a request with a missing or empty "model" selects. */
  BainovaChatBytes model_id;
  /* Chat merges these server defaults after parsing; Responses and Messages
     start from them. The fragments start from the request's current values. */
  BainovaChatReasoning reasoning;
  /* The fragments: names of the request's current tools in order, and its
     BainovaChatToolChoice. The APIs pass none and BAINOVA_CHAT_TOOL_CHOICE_AUTO. */
  const BainovaChatBytes* tool_names;
  size_t tool_name_count;
  int32_t tool_choice;
  size_t lora_count;
} BainovaChatDefaults;

/* A rejection, valid during the reject callback only. status is 400 or 404;
   type is always invalid_request_error. */
typedef struct BainovaChatRejection {
  int32_t status;
  const uint8_t* code;
  size_t code_len;
  const uint8_t* message;
  size_t message_len;
} BainovaChatRejection;

/* One builder step. Steps marked [text] carry text/len, [int] integer,
   [index] index. A message, tool or tool call step adds one; the steps after
   it fill the newest. */
typedef enum BainovaChatOp {
  /* ParsedChatRequest and the endpoint handlers. */
  BAINOVA_CHAT_OP_MODEL = 0,         /* [text] */
  BAINOVA_CHAT_OP_MAX_TOKENS = 1,    /* [int] */
  BAINOVA_CHAT_OP_STREAM = 2,        /* [int] 0 or 1 */
  BAINOVA_CHAT_OP_INCLUDE_USAGE = 3, /* [int] */
  /* ChatRequest fields, each assigned. */
  BAINOVA_CHAT_OP_CACHE_PROMPT = 10,    /* [int] */
  BAINOVA_CHAT_OP_CACHE_PERSIST = 11,   /* [int] */
  BAINOVA_CHAT_OP_RETURN_PROGRESS = 12, /* [int] */
  BAINOVA_CHAT_OP_ADD_VISION_ID = 13,   /* [int] */
  /* The whole ReasoningOptions, in these four steps. */
  BAINOVA_CHAT_OP_REASONING_ENABLED = 14,   /* [int] or BAINOVA_CHAT_UNSET */
  BAINOVA_CHAT_OP_REASONING_EFFORT = 15,    /* [int] BainovaChatEffort or unset */
  BAINOVA_CHAT_OP_PRESERVE_THINKING = 16,   /* [int] or BAINOVA_CHAT_UNSET */
  BAINOVA_CHAT_OP_BUDGET_TOKENS = 17,       /* [int] or BAINOVA_CHAT_UNSET */
  BAINOVA_CHAT_OP_TOOL_CHOICE = 18,         /* [int] BainovaChatToolChoice */
  BAINOVA_CHAT_OP_FORCED_TOOL_NAME = 19,    /* [text] */
  BAINOVA_CHAT_OP_PARALLEL_TOOL_CALLS = 20, /* [int] */
  BAINOVA_CHAT_OP_CONSTRAINED_TOOLS = 21,   /* [int] */
  /* tool_namespaces[key] = value. */
  BAINOVA_CHAT_OP_NAMESPACE_KEY = 22,   /* [text] */
  BAINOVA_CHAT_OP_NAMESPACE_VALUE = 23, /* [text] */
  /* ChatRequest::cache_capture. */
  BAINOVA_CHAT_OP_CACHE_CAPTURE = 25, /* [int] */
  /* Appends a ChatTool after the request's current ones. */
  BAINOVA_CHAT_OP_TOOL = 30,             /* [text] name */
  BAINOVA_CHAT_OP_TOOL_DESCRIPTION = 31, /* [text] */
  BAINOVA_CHAT_OP_TOOL_PARAMETERS = 32,  /* [text] parameters_json */
  BAINOVA_CHAT_OP_TOOL_DEFINITION = 33,  /* [text] definition_json */
  /* Keeps only the tool at [index] of all tools, current ones first. */
  BAINOVA_CHAT_OP_SELECT_TOOL = 34,
  /* Appends a ChatMessage. */
  BAINOVA_CHAT_OP_MESSAGE = 40,      /* [int] BainovaChatRole */
  BAINOVA_CHAT_OP_CONTENT = 41,      /* [text] */
  BAINOVA_CHAT_OP_NAME = 42,         /* [text] */
  BAINOVA_CHAT_OP_THOUGHT = 43,      /* [text] */
  BAINOVA_CHAT_OP_TOOL_CALL_ID = 44, /* [text] */
  /* An image the read_image callback returned as [index], at content offset
     [int]; IMAGE_LOW has ImageDetail::kLow. */
  BAINOVA_CHAT_OP_IMAGE = 45,
  BAINOVA_CHAT_OP_IMAGE_LOW = 46,
  /* Appends a ToolCall to the newest message. */
  BAINOVA_CHAT_OP_CALL = 47,      /* [text] id */
  BAINOVA_CHAT_OP_CALL_NAME = 48, /* [text] */
  /* Appends a ToolArgument to the newest call. */
  BAINOVA_CHAT_OP_ARGUMENT = 49,       /* [text] name */
  BAINOVA_CHAT_OP_ARGUMENT_VALUE = 50, /* [text] value; [int] is_string */
  /* Appends a ChatMessage::Part to the newest message: a thought part when
     [index] is 1, else text, ending at [int] bytes of the thought or the
     content. */
  BAINOVA_CHAT_OP_PART = 51,
  BAINOVA_CHAT_OP_LORA = 52, /* [index] id, [int] float32 scale bits */
} BainovaChatOp;

typedef struct BainovaChatEvent {
  BainovaChatOp op;
  uint32_t index;
  int64_t integer;
  const uint8_t* text;
  size_t len;
} BainovaChatEvent;

/* The C++ helpers the decoder runs, each where its endpoint ran it. json is
   one JSON value (numbers spelled as parsed), or absent when len is 0. A body
   view is the request body with the values of "messages", "input", "tools",
   "system" and "instructions" replaced by null (the helpers read only their
   presence), or null when the body is not an object. */
typedef enum BainovaChatHostField {
  /* Chat: ParseResponseFormat(response_format) and its description. */
  BAINOVA_CHAT_FIELD_RESPONSE_FORMAT = 0,
  /* Chat: ParseStopSequences(stop, kOpenAi). */
  BAINOVA_CHAT_FIELD_STOP = 1,
  /* Chat: ParseSamplingConfig on the body view; argument is the thinking mode
     (BAINOVA_CHAT_UNSET, 0 or 1). */
  BAINOVA_CHAT_FIELD_SAMPLING = 2,
  /* Chat: ParseLogprobs on the body view. */
  BAINOVA_CHAT_FIELD_LOGPROBS = 3,
  /* Responses: ReadCompatibilityOptions, then ParseResponsesLogprobs, on the
     body view; argument is the thinking mode. */
  BAINOVA_CHAT_FIELD_RESPONSES_OPTIONS = 4,
  /* Responses: ParseResponseFormat(text.format, responses) and its
     description. */
  BAINOVA_CHAT_FIELD_TEXT_FORMAT = 5,
  /* Messages: ReadCompatibilityOptions on the body view; argument is the
     thinking mode. */
  BAINOVA_CHAT_FIELD_MESSAGES_OPTIONS = 6,
  /* Messages: ParseStopSequences(stop_sequences, kAnthropic). */
  BAINOVA_CHAT_FIELD_STOP_SEQUENCES = 7,
} BainovaChatHostField;

/* host_field results; any other value is a failure the caller recorded. */
#define BAINOVA_CHAT_HOST_OK 0
/* The helper rejected the request; the caller kept its response. */
#define BAINOVA_CHAT_HOST_REJECTED 1

/* Receives the message of a failed helper, valid during the call only. */
typedef struct BainovaChatMessage {
  void* state;
  void (*set)(void* state, const uint8_t* data, size_t len);
} BainovaChatMessage;

/* Every callback is noexcept. read_image and compile_schema return 0, 1 after
   passing their failure's message to error (a 400 rejection), or another
   value on a failure the caller recorded. */
typedef struct BainovaChatHost {
  /* 1 when the process serves the model, 0 when not; other values fail. */
  int (*serves_model)(void* context, const uint8_t* name, size_t len);
  /* Reads an image URL within the request's budget; C++ keeps the bytes. */
  int (*read_image)(void* context, const uint8_t* url, size_t len,
                    uint32_t* image_id, const BainovaChatMessage* error);
  /* Compiles a strict tool's parameters schema (one JSON value). */
  int (*compile_schema)(void* context, const uint8_t* json, size_t len,
                        const BainovaChatMessage* error);
  int (*host_field)(void* context, BainovaChatHostField field, int32_t argument,
                    const uint8_t* json, size_t len);
  /* Called only after the whole body is accepted; nonzero stops. */
  int (*emit)(void* context, const BainovaChatEvent* event);
  void (*reject)(void* context, const BainovaChatRejection* rejection);
} BainovaChatHost;

/* Decodes body[0, len) as api reads it, in that endpoint's check order. On
   BAINOVA_CHAT_ACCEPTED emit got the request; otherwise it got nothing. */
BainovaChatDecode bainova_chat_decode(BainovaChatApi api, const uint8_t* body,
                                size_t len, const BainovaChatDefaults* defaults,
                                const BainovaChatHost* host, void* context);

#ifdef __cplusplus
}
#endif

#endif  // BAINOVA_CHAT_REQUEST_H_
