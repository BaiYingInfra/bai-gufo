#ifndef GUFO_MODELS_MINICPM5_MOE_RUNNER_HPP_
#define GUFO_MODELS_MINICPM5_MOE_RUNNER_HPP_

#include <memory>
#include <string>

#include "gufo/ext/text.hpp"

namespace gufo::models::minicpm5 {

std::shared_ptr<gufo::ext::TextModelRunner> CreateMiniCpm5Runner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::minicpm5

#endif  // GUFO_MODELS_MINICPM5_MOE_RUNNER_HPP_