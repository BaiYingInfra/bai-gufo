#ifndef BAINOVA_CRYPTO_H_
#define BAINOVA_CRYPTO_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust SHA-256 (FIPS 180-4).
   src/platform/crypto/sha256.hpp wraps it for C++. Calls returning int return 0
   on success and 1 on failure. A state is used by one call at a time. */
typedef struct BainovaSha256 BainovaSha256;

/* Returns a new state, or NULL on failure. */
BainovaSha256* bainova_sha256_new(void);

/* Returns a copy of state, or NULL when state is NULL or on failure. A copy
   of a finished state is finished. */
BainovaSha256* bainova_sha256_clone(const BainovaSha256* state);

/* Hashes len bytes; bytes may be NULL only when len is 0. Fails when state is
   NULL or finished. */
int bainova_sha256_update(BainovaSha256* state, const uint8_t* bytes, size_t len);

/* Writes the 32-byte digest to out and finishes the state: later update,
   finish calls fail, and the state can still be cloned and freed. */
int bainova_sha256_finish(BainovaSha256* state, uint8_t* out);

/* Frees a state; NULL is ignored. */
void bainova_sha256_free(BainovaSha256* state);

#ifdef __cplusplus
}
#endif

#endif
