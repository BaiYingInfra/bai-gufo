#ifndef BAINOVA_GGUF_H_
#define BAINOVA_GGUF_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust GGUF header reader: the version, the typed
   metadata and the tensor index of GGUF versions 2 and 3, read without
   copying. src/formats/gguf/cpp/gguf_reader.cpp parses every file it opens
   with it; the tensor data stays in its mapping. */
typedef enum BainovaGgufParse {
  BAINOVA_GGUF_COMPLETE = 0,
  /* The file breaks the format or the limits; the error sink got the
     message unless the file is merely malformed or truncated. */
  BAINOVA_GGUF_REJECTED = 1,
  BAINOVA_GGUF_NO_MEMORY = 2,
  /* A callback returned nonzero. */
  BAINOVA_GGUF_STOPPED = 3,
  /* A caller bug (null pointer, missing callback) or a parser bug. */
  BAINOVA_GGUF_INTERNAL = 4,
} BainovaGgufParse;

/* Bytes inside the parsed buffer. */
typedef struct BainovaGgufSlice {
  const uint8_t* data;
  size_t len;
} BainovaGgufSlice;

/* The field of BainovaGgufMetadata that holds the value. Arrays widen integers
   and booleans to 64 bits and floats to double. */
typedef enum BainovaGgufKind {
  BAINOVA_GGUF_UNSIGNED = 0,
  BAINOVA_GGUF_SIGNED = 1,
  BAINOVA_GGUF_FLOAT = 2,
  /* unsigned_value is 0 or 1. */
  BAINOVA_GGUF_BOOL = 3,
  BAINOVA_GGUF_STRING = 4,
  BAINOVA_GGUF_STRINGS = 5,
  BAINOVA_GGUF_UNSIGNEDS = 6,
  BAINOVA_GGUF_SIGNEDS = 7,
  BAINOVA_GGUF_FLOATS = 8,
} BainovaGgufKind;

/* One metadata entry; its strings point into the parsed buffer. */
typedef struct BainovaGgufMetadata {
  BainovaGgufSlice key;
  /* The GGUF value type as the file records it (9 for an array). */
  uint32_t value_type;
  BainovaGgufKind kind;
  uint64_t unsigned_value;
  int64_t signed_value;
  double float_value;
  BainovaGgufSlice string;
  /* The items of an array, which came in blocks before the entry. */
  size_t count;
} BainovaGgufMetadata;

/* A block of array items: count items of the kind's field, valid during the
   callback only, from index first of the array's len items on. Strings
   point into the parsed buffer; an empty block's field may point nowhere. */
typedef struct BainovaGgufItems {
  BainovaGgufKind kind;
  const BainovaGgufSlice* strings;
  const uint64_t* unsigneds;
  const int64_t* signeds;
  const double* floats;
  size_t count;
  size_t first;
  size_t len;
} BainovaGgufItems;

/* One tensor. Its dimensions are valid during the callback only; its name
   points into the parsed buffer. */
typedef struct BainovaGgufTensor {
  BainovaGgufSlice name;
  const uint64_t* dimensions;
  size_t dimension_count;
  uint32_t ggml_type;
  /* 0 when tensor_bytes could not size it; size then spans the bytes the
     file reserves for it, up to the next tensor's offset or the data end. */
  int sized;
  /* The offset in the data section, as the file records it. */
  uint64_t offset;
  /* Where the data starts in the parsed buffer, and its bytes. */
  size_t start;
  size_t size;
} BainovaGgufTensor;

/* The caller's descriptor budget: the host memory its descriptors may take
   and what it charges per metadata entry, per tensor and per string of a
   string array. Numbers in arrays are charged 8 bytes, key, name and string
   bytes one each. */
typedef struct BainovaGgufLimits {
  size_t descriptor_budget;
  size_t metadata_entry_bytes;
  size_t tensor_entry_bytes;
  size_t string_item_bytes;
  /* Accept tensors tensor_bytes cannot size, unless they have no elements. */
  int allow_unsized_tensors;
} BainovaGgufLimits;

typedef struct BainovaGgufHeader {
  uint32_t version;
  /* The tensor data alignment: general.alignment, or 32. */
  uint64_t alignment;
  size_t descriptor_bytes;
} BainovaGgufHeader;

/* Returns the encoded bytes of a tensor of this storage type and shape
   (elements is 0 when a dimension is 0 or their product overflows), or 0
   when they cannot be sized. */
typedef size_t (*BainovaGgufTensorBytesFn)(void* context, uint32_t ggml_type,
                                        uint64_t elements,
                                        uint64_t first_dimension);
/* Takes the entry counts, each at most len; returns nonzero to stop. */
typedef int (*BainovaGgufCountsFn)(void* context, size_t metadata_count,
                                size_t tensor_count);
/* Takes a block of array items; returns nonzero to stop. */
typedef int (*BainovaGgufItemsFn)(void* context, const BainovaGgufItems* items);
/* Takes one metadata entry; returns nonzero to stop. */
typedef int (*BainovaGgufMetadataFn)(void* context, const BainovaGgufMetadata* entry);
/* Takes one tensor; returns nonzero to stop. */
typedef int (*BainovaGgufTensorFn)(void* context, const BainovaGgufTensor* tensor);
/* Takes bytes valid during the call only. */
typedef void (*BainovaGgufBytesFn)(void* context, const uint8_t* data, size_t len);

/* Parses the header of the GGUF file in data[0, len): counts takes the
   entry counts once they passed the limits, metadata each entry in file order
   once its checks pass, tensor each tensor once all tensors passed theirs.
   Before the entry of an array, items takes its items in blocks, in order;
   each array starts with a block at index 0, empty for an empty array.
   On BAINOVA_GGUF_COMPLETE, *header holds the version and alignment. Entries
   taken before a failure are void. error may be null; no message is then
   made. */
BainovaGgufParse bainova_gguf_parse_header(
    const uint8_t* data, size_t len, const BainovaGgufLimits* limits,
    BainovaGgufTensorBytesFn tensor_bytes, BainovaGgufCountsFn counts,
    BainovaGgufItemsFn items, BainovaGgufMetadataFn metadata, BainovaGgufTensorFn tensor,
    BainovaGgufBytesFn error, void* context, BainovaGgufHeader* header);

#ifdef __cplusplus
}
#endif

#endif
