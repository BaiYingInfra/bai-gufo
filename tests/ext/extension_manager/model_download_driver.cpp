// Runs the Hugging Face exports of the Rust extension manager
// (include/bainova/extension_manager.h) for
// tests/ext/extension_manager/http_client_golden.py and prints the result as
// one JSON line. The expected results were recorded from the curl
// implementation #1510 replaced, through this driver's C++ predecessor.
//
// model_download_driver get URL LIMIT
// model_download_driver fetch STORE CONNECTIONS CHUNK_BYTES
//                             (REPO REVISION PATH SIZE SHA256)...
// model_download_driver escape HEX
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "bainova/extension_manager.h"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/fs.hpp"

namespace {

std::string Quoted(std::string_view text) {
  std::string quoted = "\"";
  for (const char c : text)
    quoted += c == '"' || c == '\\' || c < ' ' ? '?' : c;
  return quoted + "\"";
}

BainovaExtensionBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string_view Text(BainovaExtensionBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

struct Answer {
  std::string text;
  std::string message;
};

void Append(void* context, const std::uint8_t* data, std::size_t len) noexcept {
  static_cast<Answer*>(context)->text.append(
      reinterpret_cast<const char*>(data), len);
}

void Message(void* context, const std::uint8_t* data,
             std::size_t len) noexcept {
  static_cast<Answer*>(context)->message.assign(
      reinterpret_cast<const char*>(data), len);
}

void Check(BainovaExtensionStatus status, const Answer& answer) {
  if (status == BAINOVA_EXTENSION_REJECTED)
    throw std::runtime_error(answer.message);
  if (status != BAINOVA_EXTENSION_OK)
    throw std::runtime_error("status " + std::to_string(status));
}

// The configuration the downloads read: the user cache directory.
struct Config {
  std::string cache = bainova::platform::UserCacheDirectory().string();
  BainovaExtensionConfig config{.user_cache_directory = Bytes(cache)};
};

// The callbacks a download calls, as src/ext/extension_host implements them.
struct Host {
  std::string message;
  BainovaExtensionHost table{};

  Host() {
    table.context = this;
    table.message = [](void* context, BainovaExtensionSink sink,
                       void* sink_context) noexcept {
      const auto& text = static_cast<Host*>(context)->message;
      sink(sink_context, reinterpret_cast<const std::uint8_t*>(text.data()),
           text.size());
    };
    table.write = [](void*, int stream, BainovaExtensionBytes text) noexcept {
      (stream == 1 ? std::cout : std::cerr) << Text(text);
      return BAINOVA_EXTENSION_HOST_OK;
    };
    table.available_space = [](void* context, BainovaExtensionBytes path,
                               std::uint64_t* bytes) noexcept {
      try {
        *bytes = std::filesystem::space(std::string(Text(path))).available;
        return BAINOVA_EXTENSION_HOST_OK;
      } catch (const std::exception& error) {
        static_cast<Host*>(context)->message = error.what();
        return BAINOVA_EXTENSION_HOST_FAILED;
      }
    };
    table.clone_file = [](void*, BainovaExtensionBytes from, BainovaExtensionBytes to,
                          std::uint8_t* cloned) noexcept {
      std::error_code ec;
      *cloned = bainova::platform::CloneFile(std::string(Text(from)),
                                          std::string(Text(to)), ec)
                    ? 1
                    : 0;
      return BAINOVA_EXTENSION_HOST_OK;
    };
  }
};

std::string Run(int argc, char** argv) {
  const std::string_view command = argv[1];
  const Config config;
  Answer answer;
  if (command == "get" && argc == 4) {
    const std::string url = argv[2];
    Check(bainova_model_hub_get(&config.config, Bytes(url), std::stoull(argv[3]),
                             Append, Message, &answer),
          answer);
    const auto* bytes =
        reinterpret_cast<const std::uint8_t*>(answer.text.data());
    return "\"body_sha256\":\"" +
           bainova::crypto::Sha256Hex(std::span(bytes, answer.text.size())) +
           "\",\"body_length\":" + std::to_string(answer.text.size());
  }
  if (command == "fetch" && argc >= 5 && (argc - 5) % 5 == 0) {
    std::vector<BainovaModelItem> items;
    for (int i = 5; i < argc; i += 5)
      items.push_back({Bytes(argv[i]), Bytes(argv[i + 1]), Bytes(argv[i + 2]),
                       Bytes(argv[i + 4]), std::stoull(argv[i + 3])});
    const std::filesystem::path store = argv[2];
    const std::string store_text = argv[2];
    const Host host;
    Check(bainova_model_fetch(items.data(), items.size(), Bytes(store_text),
                           static_cast<std::uint32_t>(std::stoul(argv[3])),
                           std::stoull(argv[4]), &config.config, &host.table,
                           Message, &answer),
          answer);
    std::string blobs;
    for (const auto& item : items) {
      const bool present = std::filesystem::is_regular_file(
          store / "blobs" / std::string(Text(item.sha256)));
      blobs +=
          std::string(blobs.empty() ? "" : ",") + (present ? "true" : "false");
    }
    return "\"blobs\":[" + blobs + "]";
  }
  if (command == "escape" && argc == 3) {
    std::string path;
    for (std::size_t i = 0; argv[2][i] != '\0' && argv[2][i + 1] != '\0';
         i += 2)
      path += static_cast<char>(
          std::stoi(std::string(argv[2] + i, 2), nullptr, 16));
    Check(bainova_model_hub_escape(Bytes(path), Append, &answer), answer);
    return "\"escaped\":" + Quoted(answer.text);
  }
  throw std::invalid_argument("usage");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: model_download_driver get|fetch|escape ...\n";
    return 2;
  }
  try {
    const auto result = Run(argc, argv);
    std::cout << "{\"ok\":true," << result << "}\n";
  } catch (const std::exception& error) {
    std::cout << "{\"ok\":false,\"error\":" << Quoted(error.what()) << "}\n";
  }
}
