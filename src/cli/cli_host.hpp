#ifndef BAINOVA_CLI_CLI_HOST_HPP_
#define BAINOVA_CLI_CLI_HOST_HPP_

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "bainova/cli.h"
#include "bainova/ext/registry.hpp"
#include "src/cli/bench/bench.hpp"
#include "src/cli/prompt/prompt.hpp"
#include "src/runtime/sampling/sampling.hpp"

// What the C++ side gives the Rust dispatcher (include/bainova/cli.h) beyond
// main.cpp: the registry, the provider options and float reading callbacks,
// and the conversions of its typed requests into the commands' options.

// The registry a command opens before reading its command line.
struct BainovaCliRegistry {
  bainova::ext::Registry registry;
};

namespace bainova::cli {

BainovaCliRegistry* OpenRegistry() noexcept;
void CloseRegistry(BainovaCliRegistry* registry) noexcept;
// The options providers declare for `command`, as its ProviderOptions finds
// them.
void ListProviderOptions(BainovaCliRegistry* registry, BainovaCliBytes command,
                         void* context, BainovaCliProviderOptionFn add) noexcept;
// `std::stof`, as the command lines read a float.
bool ParseFloat(BainovaCliBytes text, float* value) noexcept;
// `std::from_chars`, as `--lora-default` read its scale.
bool ParseFloatChars(BainovaCliBytes text, float* value) noexcept;

// Rust writes to the same streams after a callback returns.
void FlushOutput();

// Values cross as UTF-8 and reach the commands in the native encoding, as
// the arguments do.
std::string_view View(BainovaCliBytes bytes);
std::filesystem::path PathOf(BainovaCliBytes bytes);
std::string Native(BainovaCliBytes bytes);
std::vector<std::string> Strings(const BainovaCliBytes* items, std::size_t count);

// Each `Set` keeps `target` when the option was not set.
template<typename T>
void Set(const BainovaCliUnsigned& option, T* target) {
  if (option.set)
    *target = static_cast<T>(option.value);
}

template<typename T>
void Set(const BainovaCliSigned& option, T* target) {
  if (option.set)
    *target = static_cast<T>(option.value);
}

void Set(const BainovaCliFloat& option, float* target);
void Set(const BainovaCliString& option, std::string* target);
void Set(const BainovaCliString& option, std::filesystem::path* target);
// The sampling options set, and which ones the command line supplied.
ext::TextLoraOptions TextLoraOf(const BainovaCliLora& options);
void SetSampling(const BainovaCliSampling& options,
                 sampling::SamplingConfig* config,
                 sampling::SamplingOverrides* supplied);

[[nodiscard]] TextCommandLine TextCommandLineOf(
    const BainovaCliTextRequest& request);
[[nodiscard]] BenchCommandLine BenchCommandLineOf(
    const BainovaCliBenchRequest& request);

}  // namespace bainova::cli

#endif  // BAINOVA_CLI_CLI_HOST_HPP_
