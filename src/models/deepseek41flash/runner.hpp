#ifndef BAINOVA_MODELS_DEEPSEEK_V41_FLASH_RUNNER_HPP_
#define BAINOVA_MODELS_DEEPSEEK_V41_FLASH_RUNNER_HPP_

#include <bainova/ext/text.hpp>
#include <memory>
#include <string>

namespace bainova::models::deepseek_v41_flash {

std::shared_ptr<ext::TextModelRunner> CreateDeepSeekTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace bainova::models::deepseek_v41_flash

#endif  // BAINOVA_MODELS_DEEPSEEK_V41_FLASH_RUNNER_HPP_
