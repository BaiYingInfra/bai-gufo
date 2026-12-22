#ifndef BAINOVA_VIDEO_REQUEST_H_
#define BAINOVA_VIDEO_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust video request decoder. src/serving/api/
   video_api.cpp answers its model and duration calls, then runs the
   provider's preset, output-format and keyframe checks on what it accepts. */

typedef enum BainovaVideoDecode {
  BAINOVA_VIDEO_ACCEPTED = 0,
  /* The client sent a request the API rejects; reject was called once. */
  BAINOVA_VIDEO_REJECTED = 1,
  /* An allocation failed after the parse; the caller throws std::bad_alloc. */
  BAINOVA_VIDEO_NO_MEMORY = 2,
  /* A callback failed; the caller rethrows what it recorded. */
  BAINOVA_VIDEO_STOPPED = 3,
  /* The multipart parser could not reserve memory. */
  BAINOVA_VIDEO_MULTIPART_INTERNAL = 4,
  /* A caller bug (null pointer or callback) or a decoder bug. */
  BAINOVA_VIDEO_INTERNAL = 5,
} BainovaVideoDecode;

typedef enum BainovaVideoKeyframe {
  BAINOVA_VIDEO_KEYFRAME_NONE = 0,     /* member absent */
  BAINOVA_VIDEO_KEYFRAME_UPLOAD = 1,   /* file part; bytes are the upload */
  BAINOVA_VIDEO_KEYFRAME_DATA_URL = 2, /* string starting "data:"; bytes are it */
  BAINOVA_VIDEO_KEYFRAME_INVALID = 3,  /* any other value */
} BainovaVideoKeyframe;

/* A byte range; data may be null only when len is 0. */
typedef struct BainovaVideoText {
  const uint8_t* data;
  size_t len;
} BainovaVideoText;

/* What to decode; both ranges are valid during the call. */
typedef struct BainovaVideoRequest {
  BainovaVideoText content_type; /* request.header("content-type") */
  BainovaVideoText body;
} BainovaVideoRequest;

/* Borrowed; valid during accept only. */
typedef struct BainovaVideoAccepted {
  BainovaVideoText model; /* normalized */
  BainovaVideoText prompt, size, seconds, preset, output_format;
  BainovaVideoText first_frame, last_frame; /* UPLOAD and DATA_URL only */
  uint64_t seed;
  int32_t duration_frames; /* from duration_frames */
  int32_t frames;          /* bainova.frames, or -1 */
  int32_t selected_frame;  /* bainova.selected_frame, or -1 */
  uint8_t first_frame_source, last_frame_source; /* BainovaVideoKeyframe */
} BainovaVideoAccepted;

/* Every callback is noexcept and gets the decode's context. */
typedef struct BainovaVideoHost {
  /* 0 keeps the name, 1 maps it to "minimax-h3", anything else failed. */
  int (*normalize_model)(void* context, const uint8_t* name, size_t len);
  /* 0 and *frames; 1 and *error (valid until decode returns), which Rust
     rejects as 400 invalid_seconds; anything else failed. */
  int (*duration_frames)(void* context, const uint8_t* seconds, size_t len,
                         int32_t* frames, BainovaVideoText* error);
  /* After the whole body is accepted. 0 ok, anything else failed. */
  int (*accept)(void* context, const BainovaVideoAccepted* accepted);
  /* 400 or 415; C++ picks the reason phrase. */
  void (*reject)(void* context, int32_t status, const uint8_t* code,
                 size_t code_len, const uint8_t* message, size_t len);
} BainovaVideoHost;

/* Decodes request->body, reporting through host. */
BainovaVideoDecode bainova_video_decode(const BainovaVideoRequest* request,
                                  const BainovaVideoHost* host, void* context);

#ifdef __cplusplus
}
#endif

#endif /* BAINOVA_VIDEO_REQUEST_H_ */
