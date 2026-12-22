#include <bainova/ext/families/qwen/models/flash_next/weights.hpp>
#include <bainova/ext/families/qwen/text/chat_template.hpp>
#include <bainova/ext/registry.hpp>

#include "bainova/ext/generated/module_dependent_fixture_constants.hpp"

// Registers only when the dependency's and the family's code resolve from the
// loading executable: the module links neither library.
void module_dependent_fixture_provider_register(bainova::ext::Registry& registry) {
  namespace flash_next = bainova::models::qwen4exp;
  if (flash_next::ExpandedQ8_0Tensors(flash_next::LayerWeights{}) == 0 &&
      bainova::tokenization::GenerationPrompt(false).find("assistant") !=
          std::string_view::npos) {
    registry.AddProvider(
        bainova::ext::generated::extension_module_dependent_fixture::
            kProvider_module_dependent_fixture);
  }
}
