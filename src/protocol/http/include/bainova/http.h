#ifndef BAINOVA_HTTP_H_
#define BAINOVA_HTTP_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust HTTP request parser: request heads as RFC 9112
   defines them (through httparse), body framing, query parameters, token
   lists in header fields and multipart/form-data bodies.
   src/serving/api/api_routes.cpp reads its requests with it. */
typedef enum BainovaHttpParse {
  BAINOVA_HTTP_COMPLETE = 0,
  /* No empty line has ended the head yet. */
  BAINOVA_HTTP_PARTIAL = 1,
  /* Not an origin-form HTTP/1.0 or HTTP/1.1 request head. */
  BAINOVA_HTTP_MALFORMED = 2,
  /* A caller bug (null pointer, a failing callback), memory exhausted, or a
     parser bug. */
  BAINOVA_HTTP_INTERNAL = 3,
  /* More than 100 header fields (lines after the request line). */
  BAINOVA_HTTP_TOO_MANY_FIELDS = 4,
} BainovaHttpParse;

/* Bytes inside the caller's buffer. */
typedef struct BainovaHttpSlice {
  const uint8_t* data;
  size_t len;
} BainovaHttpSlice;

typedef struct BainovaHttpHead {
  /* Bytes up to and including the empty line that ends the head. */
  size_t len;
  BainovaHttpSlice method;
  /* The target before its first "?", and after it. */
  BainovaHttpSlice path;
  BainovaHttpSlice query;
  int http11;
  /* 0 for a Transfer-Encoding field, or Content-Length values that are not
     decimal digits, overflow or disagree. */
  int framing_valid;
  /* From Content-Length, 0 without one. */
  uint64_t content_length;
  /* An "Expect: 100-continue" field. */
  int expect_continue;
} BainovaHttpHead;

/* Takes one header field, in order; returns nonzero to give up. */
typedef int (*BainovaHttpFieldFn)(void* context, const uint8_t* name,
                               size_t name_len, const uint8_t* value,
                               size_t value_len);
/* Takes bytes valid during the call only. */
typedef void (*BainovaHttpBytesFn)(void* context, const uint8_t* data, size_t len);

/* Parses the request head at the start of buffer. known_partial is a length
   of the same buffer that already parsed as BAINOVA_HTTP_PARTIAL (0 at first),
   so that only the new bytes are searched for the end of the head. On
   BAINOVA_HTTP_COMPLETE, *head describes it, its slices point into buffer, and
   field was called for each header field in order. */
BainovaHttpParse bainova_http_parse_head(const uint8_t* buffer, size_t len,
                                   size_t known_partial, BainovaHttpHead* head,
                                   BainovaHttpFieldFn field, void* context);

/* Finds the first "&"-separated parameter of query whose decoded name is key
   ("+" as space, "%XX" as a byte), hands its decoded value to sink (empty
   without "=") and returns 1; 0 if there is none (an empty query and the end
   after a final "&" hold none); -1 on a bug or when memory runs out. */
int bainova_http_query_param(const uint8_t* query, size_t query_len,
                          const uint8_t* key, size_t key_len,
                          BainovaHttpBytesFn sink, void* context);

/* 1 if the comma-separated value lists the lowercase token, ignoring ASCII
   case and the spaces and tabs around each item; 0 if not; -1 on a bug. */
int bainova_http_has_token(const uint8_t* value, size_t value_len,
                        const uint8_t* token, size_t token_len);

typedef enum BainovaMultipartParse {
  BAINOVA_MULTIPART_COMPLETE = 0,
  /* The Content-Type is not multipart/form-data. */
  BAINOVA_MULTIPART_NOT_FORM_DATA = 1,
  /* Its boundary is missing, not 1 to 70 RFC 2046 characters, or in malformed
     parameters. */
  BAINOVA_MULTIPART_BAD_BOUNDARY = 2,
  /* The body breaks RFC 7578; the error sink got the message. */
  BAINOVA_MULTIPART_MALFORMED = 3,
  /* More than max_fields fields. */
  BAINOVA_MULTIPART_TOO_MANY_FIELDS = 4,
  /* With unique_names, a repeated field name; the error sink got it. */
  BAINOVA_MULTIPART_DUPLICATE_FIELD = 5,
  /* The field callback returned nonzero. */
  BAINOVA_MULTIPART_STOPPED = 6,
  /* A caller bug (null pointer) or a parser bug. */
  BAINOVA_MULTIPART_INTERNAL = 7,
} BainovaMultipartParse;

/* One field of a form; its slices are valid during the callback only. */
typedef struct BainovaMultipartField {
  BainovaHttpSlice name;
  /* Its Content-Disposition has a filename (or filename*) parameter. */
  int has_filename;
  BainovaHttpSlice content;
} BainovaMultipartField;

/* Takes one field, in body order; returns nonzero to stop. */
typedef int (*BainovaMultipartFieldFn)(void* context,
                                    const BainovaMultipartField* field);

/* Reads a multipart/form-data body as RFC 7578 defines it (RFC 2046 framing
   from the first boundary at the body's start, with the epilogue ignored;
   RFC 9110 parameters), calling field for each field in order, each only
   after the checks that precede it. */
BainovaMultipartParse bainova_multipart_parse(const uint8_t* content_type,
                                        size_t content_type_len,
                                        const uint8_t* body, size_t body_len,
                                        size_t max_fields, int unique_names,
                                        BainovaMultipartFieldFn field,
                                        BainovaHttpBytesFn error, void* context);

#ifdef __cplusplus
}
#endif

#endif
