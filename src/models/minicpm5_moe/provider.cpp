#include <gufo/ext/generated/minicpm5_moe_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/minicpm5_moe/probe.hpp"
#include "src/models/minicpm5_moe/runner.hpp"

void minicpm5_moe_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_minicpm5_moe::
                           kProvider_minicpm5_moe_q4);
  registry.AddTextProvider({
      .id = "minicpm5-moe-q4",
      .probe = &gufo::models::minicpm5::ProbeMinicpm5,
      .probe_gguf = &gufo::models::minicpm5::ProbeMinicpm5Gguf,
      .create = &gufo::models::minicpm5::CreateMiniCpm5Runner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = nullptr,
  });
}