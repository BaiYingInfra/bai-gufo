#include <bainova/ext/generated/qwen_constants.hpp>
#include <bainova/ext/registry.hpp>
#include <bainova/ext/text.hpp>

#include "src/models/qwen/probe.hpp"
#include "src/models/qwen/runner.hpp"

namespace bainova::models::qwen {

#if defined(ENGINE_ENABLE_HIP)
int RunQwenBenchmark(const ext::TextBenchOptions& opt,
                     const std::shared_ptr<const core::GgufReader>& reader,
                     std::chrono::steady_clock::time_point model_load_start);

int RunQwenPrompt(const ext::TextPromptOptions& opt,
                  const core::GgufReader& reader,
                  std::chrono::steady_clock::time_point model_load_start);

int RunQwenChat(const ext::TextPromptOptions& opt,
                const core::GgufReader& reader,
                std::chrono::steady_clock::time_point model_load_start);
#endif

}  // namespace bainova::models::qwen

void qwen_provider_register(bainova::ext::Registry& registry) {
  registry.AddProvider(
      bainova::ext::generated::extension_qwen::kProvider_qwen27_q4);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "qwen27-q4",
      .probe = &bainova::models::qwen::ProbeQwen,
      .probe_gguf = &bainova::models::qwen::ProbeQwenGguf,
      .create = &bainova::models::qwen::CreateQwenTextRunner,
      .bench_driver = &bainova::models::qwen::RunQwenBenchmark,
      .prompt_driver = &bainova::models::qwen::RunQwenPrompt,
      .chat_driver = &bainova::models::qwen::RunQwenChat,
      .sampling_defaults = &bainova::models::qwen::QwenSamplingDefaults,
      .speculative_defaults = {{.backend = "dflash2",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1,
                                .draft_policy = "adaptive",
                                .draft_policies = {"fixed", "adaptive"}}},
  });
#endif
}
