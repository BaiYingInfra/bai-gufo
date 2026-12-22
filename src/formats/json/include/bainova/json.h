#ifndef BAINOVA_JSON_H_
#define BAINOVA_JSON_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust JSON parser. bainova::json::parse
   (src/formats/json/cpp/json.cpp) builds its values from the events it reports.
 */
typedef enum BainovaJsonParse {
  BAINOVA_JSON_COMPLETE = 0,
  /* The text is not JSON; the error sink got the reason. */
  BAINOVA_JSON_REJECTED = 1,
  BAINOVA_JSON_NO_MEMORY = 2,
  /* The event callback returned nonzero. */
  BAINOVA_JSON_STOPPED = 3,
  /* A caller bug (null pointer, missing callback) or a parser bug. */
  BAINOVA_JSON_INTERNAL = 4,
} BainovaJsonParse;

typedef enum BainovaJsonKind {
  BAINOVA_JSON_NULL = 0,
  BAINOVA_JSON_FALSE = 1,
  BAINOVA_JSON_TRUE = 2,
  /* number holds the value, text the token it was read from. */
  BAINOVA_JSON_NUMBER = 3,
  /* text holds the decoded UTF-8. */
  BAINOVA_JSON_STRING = 4,
  /* An object member's decoded key; its value follows. */
  BAINOVA_JSON_KEY = 5,
  BAINOVA_JSON_BEGIN_ARRAY = 6,
  BAINOVA_JSON_BEGIN_OBJECT = 7,
  /* Ends the innermost array or object. */
  BAINOVA_JSON_END = 8,
} BainovaJsonKind;

/* One event, valid during the callback only. text is null when len is 0. */
typedef struct BainovaJsonEvent {
  BainovaJsonKind kind;
  double number;
  const uint8_t* text;
  size_t len;
} BainovaJsonEvent;

/* Takes one event; returns nonzero to stop. */
typedef int (*BainovaJsonEventFn)(void* context, const BainovaJsonEvent* event);
/* Takes bytes valid during the call only. */
typedef void (*BainovaJsonBytesFn)(void* context, const uint8_t* data, size_t len);

/* Parses the JSON text in data[0, len) as bainova::json::parse accepts it and
   reports its values to event in document order: scalars as they are read,
   containers between a begin and an end event, each member's value after its
   key. On BAINOVA_JSON_REJECTED, error got the reason (without the
   "JSON parse error: " prefix) unless it is null. Events taken before a
   failure are void. */
BainovaJsonParse bainova_json_parse(const uint8_t* data, size_t len,
                              BainovaJsonEventFn event, BainovaJsonBytesFn error,
                              void* context);

/* bainova_json_dump writes numbers as parsed (json::Value::Numbers::kAsParsed)
   instead of canonically. */
#define BAINOVA_JSON_DUMP_AS_PARSED 1u
/* bainova_json_dump writes ", " and ": " as json::Value::tojson does, instead of
   "," and ":" as dump does. */
#define BAINOVA_JSON_DUMP_SPACED 2u

/* Parses data[0, len) as bainova_json_parse does into the Rust value tree and
   passes the text the Rust writer makes of it, in the style flags select, to
   out. On BAINOVA_JSON_REJECTED, error got the reason unless it is null. Unknown
   flags are BAINOVA_JSON_INTERNAL. json_write_test compares it with
   json::Value::dump; Bainova itself does not call it. */
BainovaJsonParse bainova_json_dump(const uint8_t* data, size_t len, uint32_t flags,
                             BainovaJsonBytesFn out, BainovaJsonBytesFn error,
                             void* context);

#ifdef __cplusplus
}
#endif

#endif
