#ifndef GUFO_MODELS_MINICPM5_MOE_CHAT_HPP_
#define GUFO_MODELS_MINICPM5_MOE_CHAT_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::ext {
struct ChatRequest;
}

namespace gufo::models::minicpm5 {

/// MiniCPM5's reasoning switch: the request's explicit `enable_thinking`,
/// defaulting to true as llama.cpp does for this template.
[[nodiscard]] bool ChatThinkingEnabled(const ext::ChatRequest& request);

/// Renders the conversation with MiniCPM5's ChatML template (no `--tools`
/// path yet) and tokenizes it, with the model's BOS token first.
[[nodiscard]] std::optional<std::vector<tokenization::TokenId>>
RenderAndTokenizeChat(const tokenization::QwenTokenizer& tokenizer,
                      const ext::ChatRequest& request,
                      std::string* error = nullptr);

/// The rendered prompt text, without the BOS token (which the tokenizer adds).
[[nodiscard]] std::optional<std::string> RenderChatText(
    const ext::ChatRequest& request, bool* thinking = nullptr,
    std::string* error = nullptr);

}  // namespace gufo::models::minicpm5

#endif  // GUFO_MODELS_MINICPM5_MOE_CHAT_HPP_