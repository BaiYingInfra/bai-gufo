#pragma once

// What the Rust `bainova extension` and `bainova model` commands
// (src/ext/extension_manager) ask of C++: the callbacks of
// include/bainova/extension_manager.h over the platform layer, the module
// checks of extension_modules.cpp, the built-in extension registry and the
// model sources. bainova-cli runs the commands with them.

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "bainova/extension_manager.h"

namespace bainova::ext::extension_host {
BainovaExtensionBytes Bytes(std::string_view text);
std::string_view Text(BainovaExtensionBytes bytes);
// Paths cross the interface as path::u8string().
std::filesystem::path PathOf(std::string_view bytes);
std::string PathBytes(const std::filesystem::path& path);

// Throws what a call that did not return OK reported: `message` for
// REJECTED, std::bad_alloc for NO_MEMORY.
void Check(BainovaExtensionStatus status, const std::string& message);

// This bainova as the command sees it.
class Config {
public:
  Config();
  Config(const Config&) = delete;
  Config& operator=(const Config&) = delete;
  const BainovaExtensionConfig* get() const { return &config_; }

private:
  std::string user_data_directory_;
  std::string user_cache_directory_;
  BainovaExtensionConfig config_{};
};

// The host callbacks. Holds the store lock until destroyed. A callback turns
// a std::exception into HOST_FAILED with its text; any other exception ends
// the process, as it ended the C++ commands.
class Host {
public:
  explicit Host(const Config& config);
  ~Host();
  Host(const Host&) = delete;
  Host& operator=(const Host&) = delete;
  const BainovaExtensionHost* get() const;

  // Defined in extension_host.cpp, where the callbacks reach it through the
  // context.
  struct State;

private:
  std::unique_ptr<State> state_;
};

// `bainova extension` manages the store without loading it: the built-in
// registries stop loading installed modules.
void DisableModules();
}  // namespace bainova::ext::extension_host
