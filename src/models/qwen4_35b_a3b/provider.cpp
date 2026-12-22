#include <bainova/ext/generated/qwen4_35b_a3b_constants.hpp>
#include <bainova/ext/registry.hpp>
#include <bainova/ext/text.hpp>

#include "src/models/qwen4_35b_a3b/probe.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"

namespace bainova::models::qwen4_35b_a3b {
namespace {

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  return qwen4exp::CreateQwen4expTextRunner(Traits(), rocm::Ops(), options,
                                            error);
}

int RunBenchmark(const ext::TextBenchOptions& opt,
                 const std::shared_ptr<const core::GgufReader>& reader,
                 std::chrono::steady_clock::time_point model_load_start) {
  return qwen4exp::RunQwen4expBenchmark(Traits(), rocm::Ops(), opt, reader,
                                        model_load_start);
}

int RunPrompt(const ext::TextPromptOptions& opt, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point model_load_start) {
  return qwen4exp::RunQwen4expPrompt(Traits(), rocm::Ops(), opt, reader,
                                     model_load_start);
}

int RunChat(const ext::TextPromptOptions& opt, const core::GgufReader& reader,
            std::chrono::steady_clock::time_point model_load_start) {
  return qwen4exp::RunQwen4expChat(Traits(), rocm::Ops(), opt, reader,
                                   model_load_start);
}

}  // namespace
}  // namespace bainova::models::qwen4_35b_a3b
#endif

void qwen4_35b_a3b_provider_register(bainova::ext::Registry& registry) {
  registry.AddProvider(bainova::ext::generated::extension_qwen4_35b_a3b::
                           kProvider_qwen4_35b_a3b_q4);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "qwen4-35b-a3b-q4",
      .probe = &bainova::models::qwen4_35b_a3b::ProbeQwen4,
      .probe_gguf = &bainova::models::qwen4_35b_a3b::ProbeQwen4Gguf,
      .create = &bainova::models::qwen4_35b_a3b::CreateRunner,
      .bench_driver = &bainova::models::qwen4_35b_a3b::RunBenchmark,
      .prompt_driver = &bainova::models::qwen4_35b_a3b::RunPrompt,
      .chat_driver = &bainova::models::qwen4_35b_a3b::RunChat,
      .sampling_defaults = &bainova::models::qwen4_35b_a3b::Qwen4SamplingDefaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}},
  });
#endif
}
