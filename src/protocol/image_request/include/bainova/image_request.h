#ifndef BAINOVA_IMAGE_REQUEST_H_
#define BAINOVA_IMAGE_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust image request decoder. src/serving/vision/
   image_service.cpp builds the ext::ImageRequest from what it reports, and
   answers its model and image calls, for the OpenAI and sdapi routes. */

typedef enum BainovaImageDecode {
  BAINOVA_IMAGE_ACCEPTED = 0,
  /* The client sent a request the API rejects; reject was called once. */
  BAINOVA_IMAGE_REJECTED = 1,
  /* An allocation failed after the parse; the caller throws std::bad_alloc. */
  BAINOVA_IMAGE_NO_MEMORY = 2,
  /* A callback failed; the caller rethrows what it recorded. */
  BAINOVA_IMAGE_STOPPED = 3,
  /* The multipart parser could not reserve memory. */
  BAINOVA_IMAGE_MULTIPART_INTERNAL = 4,
  /* A caller bug (null pointer or callback, api out of range) or a decoder
     bug. */
  BAINOVA_IMAGE_INTERNAL = 5,
} BainovaImageDecode;

typedef enum BainovaImageApi {
  BAINOVA_IMAGE_API_GENERATION = 0, /* /v1/images/generations, JSON */
  BAINOVA_IMAGE_API_EDIT = 1,       /* /v1/images/edits, multipart */
  BAINOVA_IMAGE_API_TXT2IMG = 2,    /* /sdapi/v1/txt2img */
  BAINOVA_IMAGE_API_IMG2IMG = 3,    /* /sdapi/v1/img2img */
} BainovaImageApi;

typedef enum BainovaImageSource {
  BAINOVA_IMAGE_UPLOAD = 0, /* raw form bytes; appended to the images */
  BAINOVA_IMAGE_INLINE = 1, /* base64 or data URL text; the init image */
} BainovaImageSource;

/* A byte range; data may be null only when len is 0. */
typedef struct BainovaImageText {
  const uint8_t* data;
  size_t len;
} BainovaImageText;

/* In: loras().files[i].first and, for sdapi, LoraListings()[i].path (paths
   may be null otherwise); valid during the call. */
typedef struct BainovaImageLoras {
  const BainovaImageText* names;
  const BainovaImageText* paths;
  size_t count;
} BainovaImageLoras;

/* What to decode; every range is valid during the call. */
typedef struct BainovaImageRequest {
  int32_t api;                /* BainovaImageApi */
  BainovaImageText content_type; /* read for BAINOVA_IMAGE_API_EDIT only */
  BainovaImageText body;
  BainovaImageLoras loras;
} BainovaImageRequest;

/* In: the ext::ImageRequest defaults. Out, on BAINOVA_IMAGE_ACCEPTED only.
   Flags are 0 or 1. */
typedef struct BainovaImageOptions {
  int32_t width;         /* in and out */
  int32_t height;        /* in and out */
  int32_t steps;         /* out; 0 selects the checkpoint default */
  uint64_t seed;         /* out unless random_seed */
  double strength;       /* in and out */
  double guidance_scale; /* out when has_guidance; the caller narrows it */
  size_t count;          /* out: n or batch_size */
  uint8_t has_guidance;
  uint8_t random_seed;      /* the caller draws the seed */
  uint8_t default_loras;    /* the caller applies loras().defaults */
  uint8_t init_from_upload; /* the first upload is the init image */
  uint8_t background;       /* ext::ImageBackground; the caller checks it */
} BainovaImageOptions;

/* An index into BainovaImageLoras and its scale; the caller narrows it. */
typedef struct BainovaImageLora {
  size_t index;
  double scale;
} BainovaImageLora;

/* Borrowed from the body; valid during accept only. */
typedef struct BainovaImageAccepted {
  BainovaImageText prompt;
  BainovaImageText negative_prompt;
  const BainovaImageLora* loras;
  size_t lora_count;
} BainovaImageAccepted;

/* Every callback is noexcept and gets the decode's context. */
typedef struct BainovaImageHost {
  /* OpenAI only, with a given model. 1 served, 0 not, else failed. */
  int (*serves_model)(void* context, const uint8_t* name, size_t len);
  /* Decodes one image (BainovaImageSource) and reports its size. 0 loaded (the
     caller keeps it, in call order); 1 inline text that is not base64;
     anything else failed. */
  int (*load_image)(void* context, int32_t source, const uint8_t* bytes,
                    size_t len, int32_t* width, int32_t* height);
  /* Only after the whole body is accepted. 0 ok, anything else failed. */
  int (*accept)(void* context, const BainovaImageAccepted* accepted);
  /* 400, or 404 for a model the service does not serve; the message may
     hold non-UTF-8 form field names. */
  void (*reject)(void* context, int32_t status, const uint8_t* message,
                 size_t len);
} BainovaImageHost;

/* Decodes request->body for request->api, reporting through host. */
BainovaImageDecode bainova_image_decode(const BainovaImageRequest* request,
                                  BainovaImageOptions* options,
                                  const BainovaImageHost* host, void* context);

#ifdef __cplusplus
}
#endif

#endif /* BAINOVA_IMAGE_REQUEST_H_ */
