#ifndef BAINOVA_CORE_CRYPTO_SHA256_HPP_
#define BAINOVA_CORE_CRYPTO_SHA256_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

// The Rust state behind Sha256Hasher; see
// src/platform/crypto/include/bainova/crypto.h.
struct BainovaSha256;

namespace bainova::crypto {

/// Incremental SHA-256 over a byte stream.
class Sha256Hasher {
public:
  Sha256Hasher();
  void Update(std::span<const std::uint8_t> bytes);
  /// Digest the current prefix without consuming the incremental state.
  [[nodiscard]] std::array<std::uint8_t, 32> Digest() const;
  [[nodiscard]] std::array<std::uint8_t, 32> Finish();
  /// Finishes the digest and renders it as 64 lowercase hex characters.
  [[nodiscard]] std::string FinishHex();

private:
  struct StateDeleter {
    void operator()(BainovaSha256* state) const noexcept;
  };
  std::unique_ptr<BainovaSha256, StateDeleter> state_;
};

[[nodiscard]] std::string Sha256Hex(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::string Sha256FileHex(const std::filesystem::path& path);

}  // namespace bainova::crypto

#endif  // BAINOVA_CORE_CRYPTO_SHA256_HPP_
