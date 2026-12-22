#include <chrono>
#include <bainova/ext/generated/deepseek41flash_constants.hpp>
#include <bainova/ext/registry.hpp>
#include <bainova/ext/text.hpp>
#include <memory>

#include "probe.hpp"
#include "runner.hpp"
#include "text_contract.hpp"

namespace bainova::models::deepseek_v41_flash {

int RunDeepSeekBenchmark(const ext::TextBenchOptions& options,
                         const std::shared_ptr<const core::GgufReader>& reader,
                         std::chrono::steady_clock::time_point load_start);

int RunDeepSeekPrompt(const ext::TextPromptOptions& options,
                      const core::GgufReader& reader,
                      std::chrono::steady_clock::time_point load_start);

int RunDeepSeekChat(const ext::TextPromptOptions& options,
                    const core::GgufReader& reader,
                    std::chrono::steady_clock::time_point load_start);

}  // namespace bainova::models::deepseek_v41_flash

void deepseek41flash_provider_register(bainova::ext::Registry& registry) {
  namespace ds41 = bainova::models::deepseek_v41_flash;
  registry.AddProvider(
      bainova::ext::generated::extension_deepseek41flash::kProvider_deepseek41);
  registry.AddTextProvider({
      .id = "deepseek41",
      .probe = &ds41::ProbeDeepSeek41,
      .probe_gguf = &ds41::ProbeDeepSeek41Gguf,
      .create = &ds41::CreateDeepSeekTextRunner,
      .bench_driver = &ds41::RunDeepSeekBenchmark,
      .prompt_driver = &ds41::RunDeepSeekPrompt,
      .chat_driver = &ds41::RunDeepSeekChat,
      .sampling_defaults = &ds41::ProbeSamplingDefaults,
      // MXFP8 Engram tables (type 43): the runtime's own GGUF parser sizes
      // and loads them.
      .accepts_unsized_tensors = true,
      .speculative_defaults = {{.backend = "dspark",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}},
  });
}
