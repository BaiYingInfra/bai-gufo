#pragma once

#include <bainova/ext/rerank.hpp>
#include <memory>
#include <string>

namespace bainova::models::qwen3_reranker {

// Creates the runner (loads weights and tokenizer onto the GPU). Returns null
// with *error on failure.
std::unique_ptr<bainova::ext::RerankRunner> CreateRunner(
    const bainova::ext::RerankRunnerOptions& options, std::string* error);

}  // namespace bainova::models::qwen3_reranker
