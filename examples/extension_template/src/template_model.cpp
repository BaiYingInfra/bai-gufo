#include <bainova/ext/embeddings.hpp>
#include <bainova/ext/generated/template_model_constants.hpp>
#include <bainova/ext/registry.hpp>

namespace {

void RegisterTemplateProvider(bainova::ext::Registry& registry) {
  registry.AddProvider(
      bainova::ext::generated::extension_template_model::kProvider_template_model);
}

}  // namespace

void template_model_provider_register(bainova::ext::Registry& registry) {
  RegisterTemplateProvider(registry);
}

void template_model_register(bainova::ext::Registry& registry) {
  (void)registry;
}
