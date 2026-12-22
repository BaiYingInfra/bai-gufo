#ifndef BAINOVA_MODELS_QWEN_IMAGE_21_TOKENIZER_HPP_
#define BAINOVA_MODELS_QWEN_IMAGE_21_TOKENIZER_HPP_

#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

#include "bainova/ext/families/qwen/text/tokenizer.hpp"

namespace bainova::models::qwen_image_21 {

class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path& root);
  std::vector<std::uint32_t> Encode(std::string_view input) const;

private:
  std::unique_ptr<tokenization::QwenTokenizer> bpe_;
  std::unordered_map<std::string, std::uint32_t> specials_;
  std::string pattern_;
};

}  // namespace bainova::models::qwen_image_21
#endif
