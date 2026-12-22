#ifndef BAINOVA_CACHE_MANIFEST_H_
#define BAINOVA_CACHE_MANIFEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust disk manifest codec and checksum. The
   `NOVAMNF2` manifest of cache format versions 2 and 3 and CRC-64/ECMA-182;
   src/runtime/cache/disk.cpp encodes, decodes and checksums with it, while
   files, directories, recovery, durability and retention stay there. */
typedef enum BainovaCacheStatus {
  BAINOVA_CACHE_COMPLETE = 0,
  /* The manifest breaks the format, its limits or its geometry. */
  BAINOVA_CACHE_REJECTED = 1,
  BAINOVA_CACHE_NO_MEMORY = 2,
  /* A callback returned nonzero or no buffer. */
  BAINOVA_CACHE_STOPPED = 3,
  /* A caller bug (null pointer, missing callback) or a codec bug. */
  BAINOVA_CACHE_INTERNAL = 4,
} BainovaCacheStatus;

/* ComponentKind and the last CheckpointPurpose in src/runtime/cache, and the
   manifest limits of src/runtime/cache/cache_manifest/src/manifest.rs. */
enum {
  BAINOVA_CACHE_APPEND_ROWS = 0,
  BAINOVA_CACHE_PRIVATE_STATE = 1,
  BAINOVA_CACHE_WINDOW_ROWS = 2,
  BAINOVA_CACHE_MAX_PURPOSE = 3,
  BAINOVA_CACHE_FORMAT_VERSION = 2,
  BAINOVA_CACHE_WINDOW_FORMAT_VERSION = 3,
  /* Large / long-context checkpoints (e.g. 262K-token prompts with many
     row chunks across components) can exceed 65K references or 256 parts. */
  BAINOVA_CACHE_MAX_COMPONENTS = 1024,
  BAINOVA_CACHE_MAX_REFERENCES = 1U << 18,
  BAINOVA_CACHE_MAX_MANIFEST_BYTES = 16 * 1024 * 1024,
};

typedef struct BainovaCachePayload {
  uint8_t file[16];
  uint64_t bytes;
  uint64_t checksum;
} BainovaCachePayload;

/* A component's descriptor, position and references. window_rows is zero
   unless kind is BAINOVA_CACHE_WINDOW_ROWS. The has_ fields are 0 or 1. */
typedef struct BainovaCacheComponent {
  uint32_t id;
  uint32_t layout_version;
  uint8_t kind;
  uint64_t row_bytes;
  uint64_t rows_per_chunk;
  uint64_t state_bytes;
  uint64_t window_rows;
  uint32_t position_id;
  uint64_t valid_rows;
  const BainovaCachePayload* chunks;
  size_t chunk_count;
  int has_tail;
  BainovaCachePayload tail;
  int has_private_state;
  BainovaCachePayload private_state;
} BainovaCacheComponent;

typedef struct BainovaCacheManifest {
  uint64_t checkpoint;
  uint64_t lineage;
  uint8_t compatibility[32];
  uint8_t purpose;
  uint32_t rank;
  const uint8_t* input;
  size_t input_len;
  const uint32_t* tokens;
  size_t token_count;
  const BainovaCacheComponent* components;
  size_t component_count;
} BainovaCacheManifest;

/* What a decoded manifest holds: input bytes, tokens, components, their full
   chunks, and every payload reference, tails and private states included. */
typedef struct BainovaCacheManifestPlan {
  size_t input_bytes;
  size_t tokens;
  size_t components;
  size_t chunks;
  size_t references;
} BainovaCacheManifestPlan;

/* Each callback returns nonzero to stop. Its arguments, and the bytes and
   payloads they point to, are valid during the call only. */
typedef int (*BainovaCacheBeginFn)(void* context,
                                const BainovaCacheManifest* manifest);
typedef int (*BainovaCacheTokensFn)(void* context, const uint32_t* tokens,
                                 size_t count);
typedef int (*BainovaCacheComponentFn)(void* context,
                                    const BainovaCacheComponent* component);
typedef int (*BainovaCachePayloadsFn)(void* context,
                                   const BainovaCachePayload* payloads,
                                   size_t count);
/* Returns a writable buffer of len bytes, valid until the encoding returns,
   or null to stop. */
typedef uint8_t* (*BainovaCacheBufferFn)(void* context, size_t len);

/* Receives a decoded manifest. begin gets the fixed fields and the input,
   which points into the decoded bytes, with token_count and component_count
   but no tokens or components. tokens then gets the tokens in blocks, in
   order. For each component, component gets it with chunk_count but no
   chunks, which chunks then gets in blocks. Empty blocks are skipped. */
typedef struct BainovaCacheManifestSink {
  void* context;
  BainovaCacheBeginFn begin;
  BainovaCacheTokensFn tokens;
  BainovaCacheComponentFn component;
  BainovaCachePayloadsFn chunks;
} BainovaCacheManifestSink;

/* Writes to *checksum the CRC-64/ECMA-182 of data[0, len) after bytes whose
   CRC is seed (zero at the start): no reflection or final xor. */
BainovaCacheStatus bainova_cache_checksum(const uint8_t* data, size_t len,
                                    uint64_t seed, uint64_t* checksum);

/* Reads the counts of the manifest in data[0, len) into *plan, so the
   caller can reserve its storage; checks its length and structure but not
   its magic, version, checksum or geometry, which decoding does. */
BainovaCacheStatus bainova_cache_manifest_plan(const uint8_t* data, size_t len,
                                         BainovaCacheManifestPlan* plan);

/* Decodes and validates the manifest in data[0, len), then reports it to
   sink, which takes nothing from a rejected manifest. Entries taken before
   another failure are void. */
BainovaCacheStatus bainova_cache_manifest_decode(const uint8_t* data, size_t len,
                                           const BainovaCacheManifestSink* sink);

/* Validates and encodes manifest into the buffer that buffer returns for
   its exact encoded length. The buffer's contents are void unless the
   encoding completes. */
BainovaCacheStatus bainova_cache_manifest_encode(const BainovaCacheManifest* manifest,
                                           BainovaCacheBufferFn buffer,
                                           void* context);

/* Validates the geometry of manifest and writes its exact total encoded
   length, trailer included, to *encoded_bytes, without producing any
   bytes. A publisher that resolves payload checksums during a write
   rejects an invalid manifest here, reserves and budgets by the reported
   length, and then encodes the same fields exactly once;
   bainova_cache_manifest_encode performs the same checks. *encoded_bytes
   keeps its value unless the call completes. */
BainovaCacheStatus bainova_cache_manifest_validate(const BainovaCacheManifest* manifest,
                                             size_t* encoded_bytes);

#ifdef __cplusplus
}
#endif

#endif
