#ifndef GUFO_MODELS_MINICPM5_MOE_MODEL_HPP_
#define GUFO_MODELS_MINICPM5_MOE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/minicpm5_moe/config.hpp"

namespace gufo::models::minicpm5 {

/// One execution slot's device state: KV caches, position and the host copy of
/// the last token's logits.
class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&) = delete;
  Session& operator=(Session&&) = delete;

  [[nodiscard]] std::uint32_t position() const noexcept;
  void SetPosition(std::uint32_t position) noexcept;
  [[nodiscard]] bool has_logits() const noexcept;
  void ClearLogits() noexcept;
  [[nodiscard]] const std::vector<float>& logits() const noexcept;

private:
  friend class Engine;
  struct Impl;
  explicit Session(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// HIP execution of the MiniCPM5-15B-A2.5B decoder. Weights and shared
/// scratch live in the engine; each session owns its own f16 KV caches.
class Engine {
public:
  static std::unique_ptr<Engine> Create(const core::GgufReader& reader,
                                        const Config& config,
                                        std::uint32_t max_context,
                                        std::string* error);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  Engine(Engine&&) = delete;
  Engine& operator=(Engine&&) = delete;

  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] std::uint32_t max_context() const noexcept;
  [[nodiscard]] std::uint32_t max_batch() const noexcept;
  [[nodiscard]] std::size_t weights_bytes() const noexcept;
  [[nodiscard]] std::size_t kv_bytes_per_session() const noexcept;
  [[nodiscard]] std::size_t scratch_bytes() const noexcept;

  [[nodiscard]] std::unique_ptr<Session> CreateSession();

  /// Evaluates `tokens` starting at session.position, writing their KV rows in
  /// batches of at most max_batch(); when `compute_logits` is set, the final
  /// token's logits are left in the session.
  void Prefill(Session& session, std::span<const std::uint32_t> tokens,
               bool compute_logits);

  /// Evaluates one token at session.position, writes its KV row, computes its
  /// logits and advances the session position.
  void Decode(Session& session, std::uint32_t token);

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::minicpm5

#endif  // GUFO_MODELS_MINICPM5_MOE_MODEL_HPP_