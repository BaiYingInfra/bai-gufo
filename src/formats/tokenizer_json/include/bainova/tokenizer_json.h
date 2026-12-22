#ifndef BAINOVA_TOKENIZER_JSON_H
#define BAINOVA_TOKENIZER_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BainovaTokenizerJson BainovaTokenizerJson;

typedef enum BainovaTokenizerJsonStatus {
  BAINOVA_TOKENIZER_JSON_OK = 0,
  BAINOVA_TOKENIZER_JSON_INVALID = 1,
  BAINOVA_TOKENIZER_JSON_INTERNAL = 2,
} BainovaTokenizerJsonStatus;

typedef struct BainovaTokenizerJsonBytes {
  const uint8_t* data;
  size_t len;
} BainovaTokenizerJsonBytes;

typedef struct BainovaTokenizerJsonVocabEntry {
  BainovaTokenizerJsonBytes token;
  uint32_t id;
} BainovaTokenizerJsonVocabEntry;

typedef struct BainovaTokenizerJsonMergeEntry {
  BainovaTokenizerJsonBytes left;
  BainovaTokenizerJsonBytes right;
  bool was_string;
} BainovaTokenizerJsonMergeEntry;

typedef struct BainovaTokenizerJsonAddedToken {
  BainovaTokenizerJsonBytes content;
  uint32_t id;
  bool has_single_word;
  bool single_word;
  bool has_lstrip;
  bool lstrip;
  bool has_rstrip;
  bool rstrip;
  bool has_normalized;
  bool normalized;
  bool flags_valid;
} BainovaTokenizerJsonAddedToken;

typedef struct BainovaTokenizerJsonMeta {
  bool truncation_is_null;
  bool padding_is_null;

  bool has_model;
  bool has_vocab;
  bool has_merges;
  bool has_added_tokens;

  BainovaTokenizerJsonBytes model_type;
  bool has_dropout;
  bool dropout_is_null;
  BainovaTokenizerJsonBytes continuing_subword_prefix;
  BainovaTokenizerJsonBytes end_of_word_suffix;
  bool has_byte_fallback;
  bool byte_fallback;
  bool has_ignore_merges;
  bool ignore_merges;
  bool has_unk_token;
  bool unk_token_is_null;
  BainovaTokenizerJsonBytes unk_token;

  bool has_normalizer;
  BainovaTokenizerJsonBytes normalizer_type;
  BainovaTokenizerJsonBytes normalizer_pattern_string;
  BainovaTokenizerJsonBytes normalizer_content;

  bool has_pre_tokenizer;
  BainovaTokenizerJsonBytes pre_tokenizer_type;
  BainovaTokenizerJsonBytes pre_tokenizer_pattern_string;
  BainovaTokenizerJsonBytes pre_tokenizer_behavior;
  bool has_pre_tokenizer_invert;
  bool pre_tokenizer_invert;

  size_t pre_tokenizer_sub_count;
  BainovaTokenizerJsonBytes split_type;
  BainovaTokenizerJsonBytes split_behavior;
  bool has_split_invert;
  bool split_invert;
  BainovaTokenizerJsonBytes split_regex;
  BainovaTokenizerJsonBytes byte_level_type;
  bool has_add_prefix_space;
  bool add_prefix_space;
  bool has_use_regex;
  bool use_regex;

  bool has_post_processor;
  bool post_processor_valid;
  BainovaTokenizerJsonBytes post_processor_error;
} BainovaTokenizerJsonMeta;

typedef void (*BainovaTokenizerJsonErrorFn)(void* ctx, const uint8_t* data,
                                         size_t len);

BainovaTokenizerJsonStatus bainova_tokenizer_json_parse(
    const uint8_t* data, size_t len, uint32_t max_token_id,
    BainovaTokenizerJson** out, BainovaTokenizerJsonErrorFn on_error,
    void* error_ctx);

void bainova_tokenizer_json_free(BainovaTokenizerJson* handle);

BainovaTokenizerJsonStatus bainova_tokenizer_json_meta(
    const BainovaTokenizerJson* handle, BainovaTokenizerJsonMeta* out);

size_t bainova_tokenizer_json_vocab_len(const BainovaTokenizerJson* handle);
BainovaTokenizerJsonStatus bainova_tokenizer_json_vocab_at(
    const BainovaTokenizerJson* handle, size_t index,
    BainovaTokenizerJsonVocabEntry* out);

size_t bainova_tokenizer_json_merges_len(const BainovaTokenizerJson* handle);
BainovaTokenizerJsonStatus bainova_tokenizer_json_merge_at(
    const BainovaTokenizerJson* handle, size_t index,
    BainovaTokenizerJsonMergeEntry* out);

size_t bainova_tokenizer_json_added_len(const BainovaTokenizerJson* handle);
BainovaTokenizerJsonStatus bainova_tokenizer_json_added_at(
    const BainovaTokenizerJson* handle, size_t index,
    BainovaTokenizerJsonAddedToken* out);

BainovaTokenizerJsonStatus bainova_tokenizer_json_prefix_ids(
    const BainovaTokenizerJson* handle, const uint32_t** data, size_t* len);

BainovaTokenizerJsonStatus bainova_tokenizer_json_suffix_ids(
    const BainovaTokenizerJson* handle, const uint32_t** data, size_t* len);

#ifdef __cplusplus
}
#endif

#endif  // BAINOVA_TOKENIZER_JSON_H
