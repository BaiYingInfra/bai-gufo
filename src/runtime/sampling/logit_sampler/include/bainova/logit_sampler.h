#ifndef BAINOVA_LOGIT_SAMPLER_H_
#define BAINOVA_LOGIT_SAMPLER_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust token sampler core: penalties, temperature,
   top-k, top-p and min-p over logit rows, normalization, draws and raw log
   probabilities. src/runtime/sampling/sampling.cpp keeps the request state
   and maps every failure status to the exception the sampler throws.
   Pointers with a length may be NULL only when the length is 0. A logit
   row's indices are token IDs, so a row holds at most UINT32_MAX logits;
   a longer one fails with BAINOVA_SAMPLING_INTERNAL. */

/* The numeric controls of bainova::sampling::SamplingConfig. */
typedef struct BainovaSamplingConfig {
  float temperature;
  int32_t top_k;
  float top_p;
  float min_p;
  size_t min_keep;
  float repeat_penalty;
  float frequency_penalty;
  float presence_penalty;
} BainovaSamplingConfig;

/* Layout of bainova::sampling::TokenPenalty. Penalty arrays are sorted by
   token, with unique tokens. */
typedef struct BainovaSamplingPenalty {
  uint32_t token;
  uint32_t generated_count;
  uint32_t repeated;
} BainovaSamplingPenalty;

/* Layout of bainova::sampling::Probability. */
typedef struct BainovaSamplingProbability {
  uint32_t token;
  double value;
} BainovaSamplingProbability;

/* Layout of bainova::sampling::LogitCandidate. */
typedef struct BainovaSamplingCandidate {
  uint32_t token;
  float value;
} BainovaSamplingCandidate;

/* Layout of bainova::sampling::TokenLogprob. */
typedef struct BainovaSamplingLogprob {
  uint32_t token;
  double logprob;
} BainovaSamplingLogprob;

typedef enum BainovaSamplingStatus {
  BAINOVA_SAMPLING_OK = 0,
  BAINOVA_SAMPLING_NO_FINITE_LOGITS = 1,
  BAINOVA_SAMPLING_NON_FINITE_PENALTY = 2,
  BAINOVA_SAMPLING_SOFTMAX_FAILED = 3,
  BAINOVA_SAMPLING_EMPTY_DISTRIBUTION = 4,
  BAINOVA_SAMPLING_FILTERS_REMOVED_EVERY = 5,
  BAINOVA_SAMPLING_EMPTY_INPUT = 6,
  BAINOVA_SAMPLING_MALFORMED = 7,
  BAINOVA_SAMPLING_NO_PROBABILITY = 8,
  BAINOVA_SAMPLING_SPARSE_MALFORMED = 9,
  BAINOVA_SAMPLING_SPARSE_INVALID = 10,
  BAINOVA_SAMPLING_TARGET_NON_FINITE = 11,
  BAINOVA_SAMPLING_TARGET_NO_FINITE = 12,
  BAINOVA_SAMPLING_LOGPROB_SELECTION = 13,
  BAINOVA_SAMPLING_COMPACT_TOKEN = 14,
  BAINOVA_SAMPLING_OUT_OF_MEMORY = 15,
  /* A caller bug (null pointer, bad length) or a sampler bug. */
  BAINOVA_SAMPLING_INTERNAL = 16,
  /* A draw was needed but the RNG state was NULL. */
  BAINOVA_SAMPLING_MISSING_RNG = 17,
} BainovaSamplingStatus;

/* Appends len entries, readable only during the call, to the caller's
   entry vector behind context. Returns false when that fails; a C++
   callback records the exception for the caller to rethrow. The call then
   returns BAINOVA_SAMPLING_OUT_OF_MEMORY; entries appended before the failure
   remain in the vector, and the caller discards them. */
typedef bool (*BainovaSamplingAppendFn)(void* context,
                                     const BainovaSamplingProbability* entries,
                                     size_t len);

/* Where a call writes a distribution: appended to the caller's vector. */
typedef struct BainovaSamplingOutput {
  void* context;
  BainovaSamplingAppendFn append;
} BainovaSamplingOutput;

/* Whether the grammar admits token. Must not fail; a C++ callback records
   an exception for the caller to rethrow and returns false. */
typedef bool (*BainovaSamplingAllowsFn)(void* context, uint32_t token);

/* Builds the grammar's whole mask: sets *mask (one byte per token, valid for
   the rest of the call) and *mask_len. Returns false on failure; a C++
   callback records an exception for the caller to rethrow. */
typedef bool (*BainovaSamplingMaskFn)(void* context, const uint8_t** mask,
                                   size_t* mask_len);

/* The grammar's verdict per token: mask when not NULL (one byte per token,
   0 rejects; tokens past mask_len are rejected), otherwise allows. With
   lazy_limit nonzero and build_mask set, the query after lazy_limit calls to
   allows builds the whole mask, which answers from then on. */
typedef struct BainovaSamplingAllowed {
  const uint8_t* mask;
  size_t mask_len;
  void* context;
  BainovaSamplingAllowsFn allows;
  size_t lazy_limit;
  BainovaSamplingMaskFn build_mask;
} BainovaSamplingAllowed;

/* xorshift64*: advances *state (0 reseeds) and returns the next value; 0
   when state is NULL. */
uint64_t bainova_sampling_next_random(uint64_t* state);

/* A uniform double in [0, 1) from the next value; 0 when state is NULL. */
double bainova_sampling_uniform(uint64_t* state);

/* Writes the first token with the largest penalized logit. mask (NULL for
   none, else at least len bytes) removes tokens whose byte is 0. */
BainovaSamplingStatus bainova_sampling_greedy(const BainovaSamplingConfig* config,
                                        const float* logits, size_t len,
                                        const BainovaSamplingPenalty* penalties,
                                        size_t penalty_count,
                                        const uint8_t* mask, size_t mask_len,
                                        uint32_t* token);

/* Draws from the whole-row distribution (temperature and min-p only)
   without materializing it; the exps are shared with worker threads.
   rng_state may be NULL when no draw is needed (a single token keeps a
   non-zero probability); a draw then fails with BAINOVA_SAMPLING_MISSING_RNG. */
BainovaSamplingStatus bainova_sampling_sample_row(
    const BainovaSamplingConfig* config, const float* logits, size_t len,
    const BainovaSamplingPenalty* penalties, size_t penalty_count,
    uint64_t* rng_state, uint32_t* token);

/* Appends the whole-row softmax weights (temperature and min-p only) of
   every finite logit, in token order, and writes their sum to *total;
   normalize them with bainova_sampling_normalize_total. */
BainovaSamplingStatus bainova_sampling_linear_weights(
    const BainovaSamplingConfig* config, const float* logits, size_t len,
    const BainovaSamplingPenalty* penalties, size_t penalty_count,
    const BainovaSamplingOutput* out, double* total);

/* Writes the normalized distribution after top-k or top-p selection and the
   top-p and min-p filters, best first. */
BainovaSamplingStatus bainova_sampling_selected_distribution(
    const BainovaSamplingConfig* config, const float* logits, size_t len,
    const BainovaSamplingPenalty* penalties, size_t penalty_count,
    const BainovaSamplingOutput* out);

/* bainova_sampling_selected_distribution for top-k (top_k > 0) under a
   grammar, queried only for tokens that could enter the top-k. */
BainovaSamplingStatus bainova_sampling_constrained_top_k(
    const BainovaSamplingConfig* config, const float* logits, size_t len,
    const BainovaSamplingPenalty* penalties, size_t penalty_count,
    const BainovaSamplingAllowed* allowed, const BainovaSamplingOutput* out);

/* Writes the normalized top-k (top_k > 0) distribution of a complete
   candidate union with unique vocabulary IDs. */
BainovaSamplingStatus bainova_sampling_candidate_distribution(
    const BainovaSamplingConfig* config, const BainovaSamplingCandidate* candidates,
    size_t len, const BainovaSamplingPenalty* penalties, size_t penalty_count,
    const BainovaSamplingOutput* out);

/* The candidate distribution under a grammar: the first unpenalized_count
   (<= len) candidates are the largest raw logits (an ID of UINT32_MAX or a
   non-finite value marks fewer); every penalized token follows. Sets
   *proven and writes the distribution when they prove the full-row top-k;
   clears *proven otherwise. */
BainovaSamplingStatus bainova_sampling_constrained_candidate_distribution(
    const BainovaSamplingConfig* config, const BainovaSamplingCandidate* candidates,
    size_t len, size_t unpenalized_count, size_t vocabulary,
    const BainovaSamplingPenalty* penalties, size_t penalty_count,
    const BainovaSamplingAllowed* allowed, bool* proven,
    const BainovaSamplingOutput* out);

/* Writes the reference distribution's filtered softmax weights (penalties,
   top-k, top-p, min-p over every finite token), best first; normalize them
   with bainova_sampling_normalize. */
BainovaSamplingStatus bainova_sampling_build_distribution(
    const BainovaSamplingConfig* config, const float* logits, size_t len,
    const BainovaSamplingPenalty* penalties, size_t penalty_count,
    const BainovaSamplingOutput* out);

/* Validates caller weights (unique tokens, finite and nonnegative values, a
   positive finite sum), normalizes them, drops zeros and sorts the rest by
   probability, then token; *kept entries remain at the front. */
BainovaSamplingStatus bainova_sampling_normalize(BainovaSamplingProbability* entries,
                                           size_t len, size_t* kept);

/* Divides every value by total (positive and finite) and moves the non-zero
   entries to the front in order; *kept is their count. */
BainovaSamplingStatus bainova_sampling_normalize_total(
    BainovaSamplingProbability* entries, size_t len, double total, size_t* kept);

/* Draws a token from a normalized distribution. rng_state may be NULL when
   no draw is needed (one entry); a draw then fails. */
BainovaSamplingStatus bainova_sampling_sample(const BainovaSamplingProbability* entries,
                                        size_t len, uint64_t* rng_state,
                                        uint32_t* token);

/* Draws from max(p - q, 0), renormalized, where q sums the draft
   probabilities per token; from p when nothing remains. */
BainovaSamplingStatus bainova_sampling_sample_residual(
    const BainovaSamplingProbability* entries, size_t len,
    const uint32_t* candidate_ids, size_t candidate_count,
    const float* candidate_probabilities, size_t probability_count,
    uint64_t* rng_state, uint32_t* token);

/* Full-vocabulary log-softmax: the selected token to *selected_out and the
   min(count, len) best tokens to the front of top, which holds count
   (<= 20) initialized, writable entries; their number to *top_len. */
BainovaSamplingStatus bainova_sampling_logprobs(const float* logits, size_t len,
                                          uint32_t selected, size_t count,
                                          BainovaSamplingLogprob* selected_out,
                                          BainovaSamplingLogprob* top,
                                          size_t* top_len);

/* Sets the logits whose token's mask byte is 0 to -inf, in place. ids (len
   of them, or none for a full row) names each logit's token. On an error
   the contents of logits are unspecified. */
BainovaSamplingStatus bainova_sampling_mask_logits(float* logits, size_t len,
                                             const uint32_t* ids,
                                             size_t ids_len,
                                             const uint8_t* mask,
                                             size_t mask_len);

#ifdef __cplusplus
}
#endif

#endif
