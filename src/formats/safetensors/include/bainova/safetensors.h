#ifndef BAINOVA_SAFETENSORS_H_
#define BAINOVA_SAFETENSORS_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust safetensors header reader. A file is an
   8-byte little-endian header length, a JSON header of tensor entries and
   an optional "__metadata__" object of strings, then the payload the tensors
   tile. src/formats/safetensors/cpp/safetensors.cpp wraps it for the model
   loaders; the tensor data stays in the caller's file or mapping. */
typedef enum BainovaSafetensorsParse {
  BAINOVA_SAFETENSORS_COMPLETE = 0,
  /* The file breaks the format; the reject callback got the reason. */
  BAINOVA_SAFETENSORS_REJECTED = 1,
  BAINOVA_SAFETENSORS_NO_MEMORY = 2,
  /* A callback returned nonzero. */
  BAINOVA_SAFETENSORS_STOPPED = 3,
  /* A caller bug (null pointer, missing callback) or a parser bug. */
  BAINOVA_SAFETENSORS_INTERNAL = 4,
} BainovaSafetensorsParse;

/* Why a file is rejected: it breaks the format, or one of Bainova's limits
   (a header of at most 32 MiB with at least one tensor, at most 5
   dimensions, each at most 2^31 - 1). */
typedef enum BainovaSafetensorsReason {
  /* The file is shorter than the length prefix. */
  BAINOVA_SAFETENSORS_FILE = 1,
  /* The header length is 0, above 32 MiB or past the file. */
  BAINOVA_SAFETENSORS_LENGTH = 2,
  /* The header is not JSON. */
  BAINOVA_SAFETENSORS_JSON = 3,
  /* The header is not a JSON object. */
  BAINOVA_SAFETENSORS_NOT_OBJECT = 4,
  /* "__metadata__" is neither null nor an object of strings. */
  BAINOVA_SAFETENSORS_METADATA = 5,
  /* A tensor entry is not an object. */
  BAINOVA_SAFETENSORS_ENTRY = 6,
  /* The type is missing, not a string or not one the format names. */
  BAINOVA_SAFETENSORS_DTYPE = 7,
  /* "shape" or "data_offsets" is missing or not an array, the shape has
     more than 5 dimensions or the offsets are not two. */
  BAINOVA_SAFETENSORS_LAYOUT = 8,
  /* A dimension is not an integer from 0 to 2^31 - 1, the shape holds more
     bytes than the payload, or, without elements, its dimensions multiplied
     in order overflow 64 bits before the first 0. */
  BAINOVA_SAFETENSORS_DIMENSION = 9,
  /* An offset is not an integer, or the offsets do not span exactly the
     tensor's bytes within the payload. */
  BAINOVA_SAFETENSORS_EXTENT = 10,
  /* Two tensors share bytes, or a tensor without elements lies inside
     another's bytes. */
  BAINOVA_SAFETENSORS_OVERLAP = 11,
  /* Payload bytes before a tensor belong to none. */
  BAINOVA_SAFETENSORS_GAP = 12,
  /* Payload bytes after the last tensor belong to none. */
  BAINOVA_SAFETENSORS_TRAILING = 13,
  /* The header holds no tensor. */
  BAINOVA_SAFETENSORS_EMPTY = 14,
} BainovaSafetensorsReason;

/* The element types the format names (its spelling in the comments), as in
   safetensors 0.8. New types take the next values. */
typedef enum BainovaSafetensorsDtype {
  BAINOVA_SAFETENSORS_BOOL = 0,    /* BOOL, 8 bits */
  BAINOVA_SAFETENSORS_F4 = 1,      /* F4, 4 bits */
  BAINOVA_SAFETENSORS_F6_E2M3 = 2, /* F6_E2M3, 6 bits */
  BAINOVA_SAFETENSORS_F6_E3M2 = 3, /* F6_E3M2, 6 bits */
  BAINOVA_SAFETENSORS_U8 = 4,
  BAINOVA_SAFETENSORS_I8 = 5,
  BAINOVA_SAFETENSORS_F8_E5M2 = 6,
  BAINOVA_SAFETENSORS_F8_E4M3 = 7,
  BAINOVA_SAFETENSORS_F8_E8M0 = 8,
  BAINOVA_SAFETENSORS_I16 = 9,
  BAINOVA_SAFETENSORS_U16 = 10,
  BAINOVA_SAFETENSORS_F16 = 11,
  BAINOVA_SAFETENSORS_BF16 = 12,
  BAINOVA_SAFETENSORS_I32 = 13,
  BAINOVA_SAFETENSORS_U32 = 14,
  BAINOVA_SAFETENSORS_F32 = 15,
  BAINOVA_SAFETENSORS_C64 = 16, /* C64, 64 bits */
  BAINOVA_SAFETENSORS_F64 = 17,
  BAINOVA_SAFETENSORS_I64 = 18,
  BAINOVA_SAFETENSORS_U64 = 19,
  BAINOVA_SAFETENSORS_F8_E4M3FNUZ = 20, /* F8_E4M3FNUZ, 8 bits */
  BAINOVA_SAFETENSORS_F8_E5M2FNUZ = 21, /* F8_E5M2FNUZ, 8 bits */
} BainovaSafetensorsDtype;

/* Bytes valid during a callback only. */
typedef struct BainovaSafetensorsSlice {
  const uint8_t* data;
  size_t len;
} BainovaSafetensorsSlice;

/* The tensor or metadata key that fails (empty for the file or the header
   as a whole) and what is wrong, in words, to follow
   "invalid safetensors header: " and the name, or
   "invalid safetensors file: " for BAINOVA_SAFETENSORS_FILE. */
typedef struct BainovaSafetensorsRejection {
  BainovaSafetensorsReason reason;
  BainovaSafetensorsSlice name;
  BainovaSafetensorsSlice message;
} BainovaSafetensorsRejection;

typedef struct BainovaSafetensorsMetadata {
  BainovaSafetensorsSlice key;
  BainovaSafetensorsSlice value;
} BainovaSafetensorsMetadata;

/* One tensor: its shape holds rank dimensions, valid during the callback
   only; begin and end are offsets in the payload. A tensor without elements
   has begin == end between the others or at either end of the payload and
   takes no part in the tiling. */
typedef struct BainovaSafetensorsTensor {
  BainovaSafetensorsSlice name;
  BainovaSafetensorsDtype dtype;
  const uint64_t* shape;
  size_t rank;
  uint64_t begin;
  uint64_t end;
} BainovaSafetensorsTensor;

/* Takes the rejection. */
typedef void (*BainovaSafetensorsRejectFn)(
    void* context, const BainovaSafetensorsRejection* rejection);
/* Takes one metadata entry; returns nonzero to stop. */
typedef int (*BainovaSafetensorsMetadataFn)(void* context,
                                         const BainovaSafetensorsMetadata* entry);
/* Takes one tensor; returns nonzero to stop. */
typedef int (*BainovaSafetensorsTensorFn)(void* context,
                                       const BainovaSafetensorsTensor* tensor);

/* The spelling of the type whose value is dtype, such as "BF16"; empty for
   a value that names no type. The bytes live as long as the program. */
BainovaSafetensorsSlice bainova_safetensors_dtype_name(uint32_t dtype);
/* The size in bits of one element of the type whose value is dtype; 0 for a
   value that names no type. */
uint32_t bainova_safetensors_dtype_bits(uint32_t dtype);

/* Reads the header length from the first len bytes of a file of file_size
   bytes and checks it against the file. reject may be null. */
BainovaSafetensorsParse bainova_safetensors_header_length(
    const uint8_t* prefix, size_t len, uint64_t file_size,
    BainovaSafetensorsRejectFn reject, void* context, uint64_t* header_len);

/* Checks the header in header[0, len), which follows the length prefix of a
   file of file_size bytes, then passes its "__metadata__" entries to
   metadata and its tensors to tensor, both in header order. The payload
   starts 8 + len bytes into the file. On BAINOVA_SAFETENSORS_REJECTED, reject
   (which may be null) got the reason and no entry was passed. */
BainovaSafetensorsParse bainova_safetensors_parse_header(
    const uint8_t* header, size_t len, uint64_t file_size,
    BainovaSafetensorsMetadataFn metadata, BainovaSafetensorsTensorFn tensor,
    BainovaSafetensorsRejectFn reject, void* context);

#ifdef __cplusplus
}
#endif

#endif
