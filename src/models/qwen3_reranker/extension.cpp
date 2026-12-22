// Host-side registration (no GPU code): a provider without a factory, so
// diagnostics and probes work on machines without a GPU. The GPU provider
// (provider.cpp) registers the factory.
#include <bainova/ext/registry.hpp>
#include <bainova/ext/rerank.hpp>

#include "src/models/qwen3_reranker/probe.hpp"

void qwen3_reranker_register(bainova::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddRerankProvider({
      .id = "qwen3-reranker",
      .probe =
          [](std::string_view root) {
            return bainova::models::qwen3_reranker::ProbeQwen3Reranker(root);
          },
      .resolve =
          [](std::string_view root, std::string* error) {
            return bainova::models::qwen3_reranker::ResolveQwen3Reranker(root,
                                                                      error);
          },
      .create_with_options = nullptr,
  });
#else
  (void)registry;
#endif
}
