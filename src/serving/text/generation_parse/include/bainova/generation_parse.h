#ifndef BAINOVA_GENERATION_PARSE_H_
#define BAINOVA_GENERATION_PARSE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust generation parser: it splits generated text
   into reasoning, content and tool calls, streamed piece by piece or whole.
   It knows no marker of its own;
   src/serving/text/generation_parse/cpp/generation_parse.cpp passes every one
   in, and keeps the Qwen call scanner, the registered dialect scanners and the
   tool grammar behind the callbacks. */
typedef struct BainovaGeneration BainovaGeneration;

typedef struct BainovaGenerationBytes {
  const uint8_t* data;
  size_t len;
} BainovaGenerationBytes;

typedef struct BainovaGenerationTool {
  BainovaGenerationBytes name;
  BainovaGenerationBytes parameters_json;
} BainovaGenerationTool;

/* [begin, end) bytes of the text a dialect scanner read. */
typedef struct BainovaGenerationRange {
  size_t begin;
  size_t end;
} BainovaGenerationRange;

/* [begin, begin + size) bytes of the decoded response (TextSourceSpan). */
typedef struct BainovaGenerationSpan {
  size_t begin;
  size_t size;
} BainovaGenerationSpan;

/* tokenization::QwenToolCallParameter. */
typedef struct BainovaQwenParameter {
  BainovaGenerationBytes name;
  BainovaGenerationBytes value;
  uint8_t framed;
  size_t progress;
} BainovaQwenParameter;

/* tokenization::QwenToolCallScan; the call fields count when has_call is
   set, and unfinished when has_unfinished is. */
typedef struct BainovaQwenScan {
  uint8_t matched;
  uint8_t has_call;
  uint8_t native;
  uint8_t canonical_header;
  uint8_t complete;
  uint8_t has_unfinished;
  size_t progress;
  size_t end;
  BainovaGenerationBytes name;
  BainovaGenerationBytes json_payload;
  const BainovaQwenParameter* parameters;
  size_t parameter_count;
  BainovaQwenParameter unfinished;
} BainovaQwenScan;

/* ext::ScannedToolArgument. */
typedef struct BainovaScannedArgument {
  BainovaGenerationBytes name;
  BainovaGenerationBytes value;
  uint8_t is_string;
} BainovaScannedArgument;

/* ext::ScannedToolCall; unfinished counts when has_unfinished is set. */
typedef struct BainovaScannedCall {
  BainovaGenerationBytes name;
  const BainovaScannedArgument* arguments;
  size_t argument_count;
  uint8_t has_unfinished;
  uint8_t valid;
  uint8_t complete;
  BainovaScannedArgument unfinished;
} BainovaScannedCall;

typedef struct BainovaDialectScan {
  const BainovaScannedCall* calls;
  size_t call_count;
  const BainovaGenerationRange* spans;
  size_t span_count;
} BainovaDialectScan;

/* Each callback returns 0, or nonzero to stop the parse with
   BAINOVA_GENERATION_STOPPED. What it stores in its output stays valid until
   the next call of the same callback. */

/* ScanQwenToolCall of text[0, len). */
typedef int (*BainovaGenerationQwenScanFn)(void* context, const uint8_t* text,
                                        size_t len, BainovaQwenScan* scan);
/* The selected dialect's scan_tool_calls of text[0, len) with markers. */
typedef int (*BainovaGenerationDialectScanFn)(void* context, const uint8_t* text,
                                           size_t len,
                                           const BainovaGenerationBytes* markers,
                                           size_t marker_count, int partial,
                                           BainovaDialectScan* scan);
/* Sets *accepted when the non-strict grammar of tools[tool] accepts the
   arguments object arguments[0, len); clear when it does not, including when
   the schema does not compile. */
typedef int (*BainovaGenerationGrammarFn)(void* context, size_t tool,
                                       const uint8_t* arguments, size_t len,
                                       int* accepted);

typedef enum BainovaGenerationInitial {
  BAINOVA_GENERATION_INITIAL_AUTO = 0,
  BAINOVA_GENERATION_INITIAL_REASONING = 1,
  BAINOVA_GENERATION_INITIAL_CONTENT = 2,
  BAINOVA_GENERATION_INITIAL_CONTENT_AFTER_REASONING = 3,
} BainovaGenerationInitial;

typedef enum BainovaGenerationMode {
  /* Unconstrained output. */
  BAINOVA_GENERATION_MODE_PLAIN = 0,
  /* Output under a response format. */
  BAINOVA_GENERATION_MODE_STRUCTURED = 1,
  /* Output under the tool grammar, without a response format. */
  BAINOVA_GENERATION_MODE_TOOL_ONLY = 2,
} BainovaGenerationMode;

typedef enum BainovaGenerationToolChoice {
  BAINOVA_GENERATION_TOOL_CHOICE_AUTO = 0,
  BAINOVA_GENERATION_TOOL_CHOICE_NONE = 1,
  BAINOVA_GENERATION_TOOL_CHOICE_REQUIRED = 2,
} BainovaGenerationToolChoice;

/* Config flags. */
/* The host scans calls opened by qwen_open itself. */
#define BAINOVA_GENERATION_QWEN_CALLS 1u
/* A native grammar frames arguments early, so partial calls stream. */
#define BAINOVA_GENERATION_NATIVE 2u
/* dialect_scan reads the other markers' calls. */
#define BAINOVA_GENERATION_DIALECT 4u
/* Final content reports its source spans. */
#define BAINOVA_GENERATION_TRACK_SPANS 8u
/* Fed pieces are only buffered: tool deltas come from the final parse. */
#define BAINOVA_GENERATION_BUFFERED 16u
/* Unconstrained output may open further thoughts after content. */
#define BAINOVA_GENERATION_REASONING_REPEATS 32u

/* Every pointer is read during bainova_generation_new or bainova_generation_parse
   only; the callbacks and context stay in use until the handle is freed. */
typedef struct BainovaGenerationConfig {
  uint32_t initial;     /* BainovaGenerationInitial */
  uint32_t mode;        /* BainovaGenerationMode */
  uint32_t tool_choice; /* BainovaGenerationToolChoice */
  uint32_t flags;
  BainovaGenerationBytes reasoning_open;
  BainovaGenerationBytes reasoning_close;
  /* Whitespace after an explicit end of reasoning that is framing. */
  BainovaGenerationBytes reasoning_separator;
  BainovaGenerationBytes qwen_open;
  const BainovaGenerationBytes* markers;
  size_t marker_count;
  const BainovaGenerationBytes* reasoning_markers;
  size_t reasoning_marker_count;
  const BainovaGenerationBytes* closers;
  size_t closer_count;
  const BainovaGenerationBytes* envelope_heads;
  size_t envelope_head_count;
  const BainovaGenerationBytes* envelope_parameters;
  size_t envelope_parameter_count;
  const BainovaGenerationBytes* envelope_closers;
  size_t envelope_closer_count;
  const BainovaGenerationTool* tools;
  size_t tool_count;
  BainovaGenerationQwenScanFn qwen_scan;
  BainovaGenerationDialectScanFn dialect_scan;
  BainovaGenerationGrammarFn grammar_accepts;
  void* context;
} BainovaGenerationConfig;

typedef enum BainovaGenerationStatus {
  BAINOVA_GENERATION_COMPLETE = 0,
  /* tool_choice required was not met; a BAINOVA_GENERATION_UNSATISFIED event
     said how. */
  BAINOVA_GENERATION_TOOL_CHOICE_UNSATISFIED = 1,
  /* A streamed tool call did not complete as the final parse read it. */
  BAINOVA_GENERATION_UNSAFE_STREAM = 2,
  /* The event or a host callback returned nonzero. */
  BAINOVA_GENERATION_STOPPED = 3,
  BAINOVA_GENERATION_NO_MEMORY = 4,
  /* A caller bug (bad config, null pointer) or a parser bug. */
  BAINOVA_GENERATION_INTERNAL = 5,
} BainovaGenerationStatus;

typedef enum BainovaGenerationEventKind {
  /* Streamed text, with its source spans when known. */
  BAINOVA_GENERATION_REASONING_DELTA = 0,
  BAINOVA_GENERATION_CONTENT_DELTA = 1,
  /* The new argument suffix of call index; begin opens the call and carries
     name, complete closes it. */
  BAINOVA_GENERATION_TOOL_DELTA = 2,
  /* The final parse, after every delta: reasoning, content and its spans,
     each call with its arguments object, then the end with
     hide_tool_markup. */
  BAINOVA_GENERATION_FINAL_REASONING = 3,
  BAINOVA_GENERATION_FINAL_CONTENT = 4,
  BAINOVA_GENERATION_FINAL_CALL = 5,
  BAINOVA_GENERATION_FINAL_END = 6,
  /* Before BAINOVA_GENERATION_TOOL_CHOICE_UNSATISFIED: complete is set when a
     constrained turn did not complete a call, clear when none was
     produced. Its return value is ignored. */
  BAINOVA_GENERATION_UNSATISFIED = 7,
} BainovaGenerationEventKind;

typedef struct BainovaGenerationEvent {
  BainovaGenerationEventKind kind;
  size_t index;
  BainovaGenerationBytes text;
  BainovaGenerationBytes name;
  BainovaGenerationBytes arguments;
  const BainovaGenerationSpan* spans;
  size_t span_count;
  uint8_t begin;
  uint8_t complete;
  uint8_t hide_tool_markup;
} BainovaGenerationEvent;

/* Receives an event, valid during the call; returns 0 to continue. */
typedef int (*BainovaGenerationEventFn)(void* context,
                                     const BainovaGenerationEvent* event);

/* Makes a streaming handle in *handle, or stores NULL and fails. */
BainovaGenerationStatus bainova_generation_new(const BainovaGenerationConfig* config,
                                         BainovaGeneration** handle);

void bainova_generation_free(BainovaGeneration* handle);

/* Reads generated bytes, which may split UTF-8 scalars, and reports the
   deltas they release. After any status but COMPLETE the handle takes no
   more input. */
BainovaGenerationStatus bainova_generation_feed(BainovaGeneration* handle,
                                          const uint8_t* bytes, size_t len,
                                          BainovaGenerationEventFn event,
                                          void* context);

/* Ends the response: the final tool and text deltas, then the final events.
   enforce_required fails an unmet tool_choice required; interrupted (a stop
   before the model's own end) lets unfinished streamed calls lapse. */
BainovaGenerationStatus bainova_generation_finish(BainovaGeneration* handle,
                                            int enforce_required,
                                            int interrupted,
                                            BainovaGenerationEventFn event,
                                            void* context);

/* Parses a whole response and reports the final events. */
BainovaGenerationStatus bainova_generation_parse(const BainovaGenerationConfig* config,
                                           const uint8_t* bytes, size_t len,
                                           int enforce_required,
                                           BainovaGenerationEventFn event,
                                           void* context);

#ifdef __cplusplus
}
#endif

#endif /* BAINOVA_GENERATION_PARSE_H_ */
