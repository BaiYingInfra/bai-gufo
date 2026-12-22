#include <bainova/ext/adapter.hpp>
#include <bainova/ext/cache.hpp>
#include <bainova/ext/host.hpp>
#include <bainova/ext/json.hpp>
#include <bainova/ext/options.hpp>
#include <bainova/ext/platform/fs.hpp>
#include <bainova/ext/platform/os_info.hpp>
#include <bainova/ext/registry.hpp>
#include <bainova/ext/version.hpp>

#include "bainova/ext/generated/alpha_constants.hpp"

extern int ExtensionTestBase();
// References a symbol in a dependency archive to exercise normal static links.
int CreateAlpha() {
  return ExtensionTestBase();
}
void alpha_cpu_register(bainova::ext::Registry& registry) {
  if (CreateAlpha() == 42) {
    registry.AddProvider(
        bainova::ext::generated::extension_alpha::kProvider_alpha);
  }
}
