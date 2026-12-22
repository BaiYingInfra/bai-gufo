#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <bainova/ext/crypto.hpp>
#include <bainova/ext/json.hpp>
#include <bainova/ext/registry.hpp>
#include <bainova/ext/safetensors.hpp>
#include <span>
#include <string_view>

#include "bainova/ext/generated/module_fixture_constants.hpp"

// Registers only when core services resolve from the loading executable: the
// module carries no copy of them.
void module_fixture_provider_register(bainova::ext::Registry& registry) {
  constexpr std::string_view kText = "bainova";
  const auto digest = bainova::crypto::Sha256Hex(std::span(
      reinterpret_cast<const std::uint8_t*>(kText.data()), kText.size()));
  constexpr std::string_view kHeader =
      R"({"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
  std::array<std::byte, 8 + kHeader.size() + 1> file{};
  file[0] = static_cast<std::byte>(kHeader.size());
  std::memcpy(file.data() + 8, kHeader.data(), kHeader.size());
  if (digest.starts_with("1b443830") &&
      bainova::json::parse(R"({"a":[1]})")["a"].size() == 1 &&
      bainova::safetensors::Parse(file).tensors.size() == 1) {
    registry.AddProvider(bainova::ext::generated::extension_module_fixture::
                             kProvider_module_fixture);
  }
}
