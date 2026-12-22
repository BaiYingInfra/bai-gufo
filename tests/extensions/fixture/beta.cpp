#include "bainova/ext/generated/beta_constants.hpp"

void beta_register(bainova::ext::Registry&) {}
void beta_provider_register(bainova::ext::Registry& registry) {
  registry.AddProvider(bainova::ext::generated::extension_beta::kProvider_beta);
}
