#include <bainova/ext/registry.hpp>
#include <bainova/ext/text.hpp>

#include "src/models/qwen/probe.hpp"

#if !defined(ENGINE_ENABLE_HIP)
#include <chrono>
#include <iostream>

#include "src/models/qwen/generator.hpp"

namespace bainova::models::qwen {
int RunQwenPromptCpu(const ext::TextPromptOptions& opt,
                     const core::GgufReader& reader,
                     std::chrono::steady_clock::time_point model_load_start) {
  std::string err;
  auto generator = models::QwenGenerator::CreateFromGguf(reader, &err);
  if (!generator) {
    std::cerr << "Error creating Qwen generator: " << err << "\n";
    return 1;
  }
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    model_load_start)
          .count();
  std::cout << "[Model Load]: " << load_seconds << " s\n";

  auto prompt_tokens = generator->GetTokenizer().Encode(opt.prompt_text);
  models::GenerationOptions gen_opts;
  gen_opts.max_new_tokens = opt.max_tokens;
  gen_opts.sampling = opt.sampling;

  const auto start = std::chrono::steady_clock::now();
  auto generated = generator->Generate(
      prompt_tokens, gen_opts,
      [](tokenization::TokenId, std::string_view token_str) {
        std::cout << token_str << std::flush;
        return true;
      });
  const double sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  std::cout << "\n\nGenerated " << generated.size() << " tokens on CPU in "
            << sec << "s (" << (sec > 0 ? generated.size() / sec : 0)
            << " tok/s)\n";
  return 0;
}
}  // namespace bainova::models::qwen

void qwen_register(bainova::ext::Registry& registry) {
  registry.AddTextProvider({
      .id = "qwen27-q4",
      .probe = &bainova::models::qwen::ProbeQwen,
      .probe_gguf = &bainova::models::qwen::ProbeQwenGguf,
      .create = nullptr,
      .bench_driver = nullptr,
      .prompt_driver = &bainova::models::qwen::RunQwenPromptCpu,
      .chat_driver = nullptr,
      .sampling_defaults = &bainova::models::qwen::QwenSamplingDefaults,
  });
}
#else
namespace bainova::models::qwen {}  // namespace bainova::models::qwen

void qwen_register(bainova::ext::Registry&) {}
#endif
