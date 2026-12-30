#include "src/models/minicpm5_moe/chat.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "gufo/ext/text.hpp"

namespace gufo::models::minicpm5 {
namespace {

using ext::ChatMessage;
using ext::ChatRequest;
using ext::ChatRole;

std::string StripNewlines(std::string_view text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end && text[begin] == '\n') {
    ++begin;
  }
  while (end > begin && text[end - 1] == '\n') {
    --end;
  }
  return std::string(text.substr(begin, end - begin));
}

std::string LstripNewlines(std::string_view text) {
  std::size_t begin = 0;
  while (begin < text.size() && text[begin] == '\n') {
    ++begin;
  }
  return std::string(text.substr(begin));
}

bool IsSystemRole(ChatRole role) {
  return role == ChatRole::kSystem || role == ChatRole::kDeveloper;
}

bool HasUnsupportedInput(const ChatRequest& request) {
  if (!request.tools.empty()) {
    return true;
  }
  return std::ranges::any_of(request.messages, [](const ChatMessage& message) {
    return !message.images.empty();
  });
}

std::string RoleName(ChatRole role) {
  switch (role) {
    case ChatRole::kSystem:
    case ChatRole::kDeveloper:
      return "system";
    case ChatRole::kUser:
      return "user";
    case ChatRole::kAssistant:
      return "assistant";
    case ChatRole::kTool:
      return "tool";
  }
  return "user";
}

}  // namespace

bool ChatThinkingEnabled(const ChatRequest& request) {
  if (request.reasoning.enabled.has_value()) {
    return *request.reasoning.enabled;
  }
  // The template's `enable_thinking is defined` branch behaves as enabled by
  // default in llama.cpp's chat path; an explicit reasoning effort also
  // opens the thought block.
  return request.reasoning.effort.has_value() || true;
}

std::optional<std::string> RenderChatText(const ChatRequest& request,
                                          bool* thinking,
                                          std::string* error) {
  if (HasUnsupportedInput(request)) {
    if (error != nullptr) {
      *error = "MiniCPM5 tools and image input are not supported by this build";
    }
    return std::nullopt;
  }
  if (request.messages.empty()) {
    if (error != nullptr) {
      *error = "MiniCPM5 chat request has no messages";
    }
    return std::nullopt;
  }

  const bool think = ChatThinkingEnabled(request);
  if (thinking != nullptr) {
    *thinking = think;
  }

  std::string output;
  output.reserve(1024);
  const auto& messages = request.messages;

  // A leading system turn is written once, before the conversation loop.
  if (IsSystemRole(messages.front().role)) {
    const std::string content =
        messages.front().content + messages.front().framing_suffix;
    if (!content.empty()) {
      output.append("<|im_start|>system\n").append(content).append("<|im_end|>\n");
    }
  }

  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto& message = messages[i];
    const bool first = i == 0;
    switch (message.role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        if (first) {
          break;  // already written above
        }
        output.append("<|im_start|>system\n")
            .append(message.content)
            .append(message.framing_suffix)
            .append("<|im_end|>\n");
        break;
      case ChatRole::kUser:
        output.append("<|im_start|>user\n")
            .append(message.content)
            .append(message.framing_suffix)
            .append("<|im_end|>\n");
        break;
      case ChatRole::kAssistant: {
        std::string content = message.content;
        std::string reasoning = message.thought;
        if (reasoning.empty()) {
          const auto close = content.find("</think>");
          if (close != std::string::npos) {
            const auto head = content.substr(0, close);
            const auto open = head.rfind("<think>");
            reasoning = head.substr(open == std::string::npos ? 0 : open + 7);
            reasoning = StripNewlines(reasoning);
            content = LstripNewlines(content.substr(close + 8));
          }
        }
        output.append("<|im_start|>assistant\n");
        if (!reasoning.empty()) {
          output.append("<think>\n")
              .append(StripNewlines(reasoning))
              .append("\n</think>\n\n")
              .append(LstripNewlines(content));
        } else if (content.find("<think>") == std::string::npos &&
                   content.find("</think>") == std::string::npos) {
          output.append("<think>\n\n</think>\n\n")
              .append(LstripNewlines(content));
        } else {
          output.append(content);
        }
        output.append("<|im_end|>\n");
        break;
      }
      case ChatRole::kTool: {
        const bool starts_group =
            first || messages[i - 1].role != ChatRole::kTool;
        const bool ends_group = i + 1 == messages.size() ||
                                messages[i + 1].role != ChatRole::kTool;
        if (starts_group) {
          output.append("<|im_start|>user");
        }
        output.append("\n<tool_response>\n")
            .append(message.content)
            .append("\n</tool_response>");
        if (ends_group) {
          output.append("<|im_end|>\n");
        }
        break;
      }
    }
  }

  output.append("<|im_start|>assistant\n");
  output.append(think ? "<think>\n" : "<think>\n\n</think>\n\n");
  (void)RoleName;
  return output;
}

std::optional<std::vector<tokenization::TokenId>> RenderAndTokenizeChat(
    const tokenization::QwenTokenizer& tokenizer, const ChatRequest& request,
    std::string* error) {
  const auto text = RenderChatText(request, nullptr, error);
  if (!text) {
    return std::nullopt;
  }
  tokenization::TokenizerOptions options;
  options.add_bos = true;
  options.add_eos = false;
  options.parse_special_tokens = true;
  try {
    return tokenizer.Encode(*text, options);
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error = exception.what();
    }
    return std::nullopt;
  }
}

}  // namespace gufo::models::minicpm5