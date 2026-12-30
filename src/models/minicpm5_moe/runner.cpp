#include "src/models/minicpm5_moe/runner.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gufo/ext/adapter.hpp>
#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/minicpm5_moe/chat.hpp"
#include "src/models/minicpm5_moe/config.hpp"
#include "src/models/minicpm5_moe/model.hpp"
#include "src/models/minicpm5_moe/probe.hpp"

namespace gufo::models::minicpm5 {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "minicpm5-moe-gfx1151-state-v1";
constexpr std::size_t kRetainedBytes = std::size_t{64} << 20;

constexpr cache::ComponentId kPositionComponent{1};
constexpr std::size_t kPositionBytes = sizeof(std::uint64_t);

class DoneSignal final : public cache::CompletionSignal {
public:
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

cache::Completion Done() {
  return cache::Completion(std::make_unique<DoneSignal>());
}

class MiniCpm5Slot final : public cache::Slot {
public:
  explicit MiniCpm5Slot(std::shared_ptr<Session> session)
      : session_(std::move(session)) {}

  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }
  [[nodiscard]] Session& session() const noexcept { return *session_; }
  [[nodiscard]] std::shared_ptr<Session> shared_session() const noexcept {
    return session_;
  }

  void Reset() noexcept {
    session_->SetPosition(0);
    session_->ClearLogits();
  }

  bool restoring{false};
  bool failed{false};
  std::uint64_t pending_position{0};
  std::uint8_t loaded_mask{0};

private:
  std::shared_ptr<Session> session_;
};

class MiniCpm5Adapter final : public cache::Adapter {
public:
  MiniCpm5Adapter(std::shared_ptr<Engine> engine, std::uint32_t max_context)
      : engine_(std::move(engine)), max_context_(max_context) {
    std::string identity = "gufo-minicpm5-moe-v1\ncontext_tokens=" +
                           std::to_string(max_context_) + "\ninstance=" +
                           std::to_string(reinterpret_cast<std::uintptr_t>(
                               engine_.get()));
    identity_.assign(identity.begin(), identity.end());
    descriptors_.push_back({
        .id = kPositionComponent,
        .layout_version = 1,
        .kind = cache::ComponentKind::kPrivateState,
        .row_bytes = 0,
        .rows_per_chunk = 0,
        .state_bytes = kPositionBytes,
        .window_rows = 0,
    });
  }

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram) const override {
    constexpr std::size_t page = 65536;
    constexpr std::size_t per_block = 1024;
    constexpr std::size_t header = 4096;
    const auto budget =
        ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
    if (budget <= header) {
      return {};
    }
    const auto blocks = (budget - header) / (page + per_block);
    if (blocks == 0) {
      return {};
    }
    return {{page, blocks, header + blocks * per_block}};
  }

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = false,
            .persistent_encoding = false,
            .shared_restore = false};
  }

  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return descriptors_;
  }

  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }

  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    return std::make_unique<MiniCpm5Slot>(engine_->CreateSession());
  }

  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    auto& concrete = AsSlot(slot);
    if (!concrete.IsValid()) {
      throw std::logic_error("cannot query an invalid minicpm5_moe slot");
    }
    return {{.id = kPositionComponent,
             .valid_rows = concrete.session().position()}};
  }

  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override {
    if (first > end || end > max_context_) {
      throw std::invalid_argument("invalid minicpm5_moe prefill plan");
    }
    std::vector<cache::Rows> plan;
    while (first < end) {
      first += std::min<cache::Rows>(end - first, engine_->max_batch());
      plan.push_back(first);
    }
    return plan;
  }

  void BeginRestore(cache::Slot& slot,
                    std::span<const cache::ComponentPosition> positions)
      override {
    auto& concrete = AsSlot(slot);
    if (positions.size() != 1 ||
        positions[0].id != kPositionComponent ||
        positions[0].valid_rows > max_context_) {
      throw std::invalid_argument(
          "minicpm5_moe has no continuation components to restore");
    }
    concrete.Reset();
    concrete.restoring = true;
    concrete.failed = false;
    concrete.pending_position = positions[0].valid_rows;
    concrete.loaded_mask = 0;
  }

  [[nodiscard]] cache::Completion CapturePrivate(
      const cache::Slot& slot, cache::ComponentId id,
      std::span<std::byte> bytes, cache::Stream&) override {
    auto& concrete = AsSlot(slot);
    if (!concrete.IsValid()) {
      throw std::logic_error("cannot read an invalid minicpm5_moe slot");
    }
    if (id != kPositionComponent || bytes.size() != kPositionBytes) {
      throw std::invalid_argument("incorrect minicpm5_moe private buffer");
    }
    const auto position =
        static_cast<std::uint64_t>(concrete.session().position());
    std::memcpy(bytes.data(), &position, kPositionBytes);
    return Done();
  }

  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, cache::Stream&) override {
    auto& concrete = AsSlot(slot);
    if (!concrete.IsValid()) {
      throw std::logic_error("cannot read an invalid minicpm5_moe slot");
    }
    if (id != kPositionComponent || offset > kPositionBytes ||
        bytes.size() > kPositionBytes - offset) {
      throw std::invalid_argument("invalid minicpm5_moe private piece");
    }
    const auto position =
        static_cast<std::uint64_t>(concrete.session().position());
    std::memcpy(bytes.data(),
                reinterpret_cast<const std::byte*>(&position) + offset,
                bytes.size());
    return Done();
  }

  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot&, cache::ComponentId, cache::Rows, cache::Rows,
      std::span<std::byte>, cache::Stream&) override {
    throw std::logic_error("minicpm5_moe has no row components");
  }

  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows,
      cache::Rows) const override {
    return {};
  }

  [[nodiscard]] cache::Completion CopyRowsIn(
      cache::Slot&, cache::ComponentId, cache::Rows, cache::Rows,
      std::span<const std::byte>, cache::Stream&) override {
    throw std::logic_error("minicpm5_moe has no row components");
  }

  [[nodiscard]] cache::Completion LoadPrivate(
      cache::Slot& slot, cache::ComponentId id,
      std::span<const std::byte> bytes, cache::Stream& stream) override {
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }

  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream&) override {
    auto& concrete = AsSlot(slot);
    if (!concrete.restoring || concrete.failed) {
      throw std::logic_error(
          "minicpm5_moe load requires an unfailed restore");
    }
    try {
      if (id != kPositionComponent || offset > kPositionBytes ||
          bytes.size() > kPositionBytes - offset) {
        throw std::invalid_argument("invalid minicpm5_moe private piece");
      }
      std::memcpy(reinterpret_cast<std::byte*>(&concrete.pending_position) +
                      offset,
                  bytes.data(), bytes.size());
      for (std::size_t i = 0; i < bytes.size(); ++i) {
        concrete.loaded_mask |= static_cast<std::uint8_t>(1U << (offset + i));
      }
      return Done();
    } catch (...) {
      concrete.failed = true;
      throw;
    }
  }

  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& concrete = AsSlot(slot);
    if (!concrete.restoring) {
      throw std::logic_error(
          "minicpm5_moe validation requires an active restore");
    }
    if (concrete.failed) {
      return false;
    }
    const bool ok = positions.size() == 1 &&
                    positions[0].id == kPositionComponent &&
                    positions[0].valid_rows == concrete.pending_position &&
                    concrete.pending_position <= max_context_ &&
                    concrete.loaded_mask == 0xFF;
    if (!ok) {
      concrete.failed = true;
      return false;
    }
    concrete.session().SetPosition(
        static_cast<std::uint32_t>(concrete.pending_position));
    concrete.session().ClearLogits();
    concrete.restoring = false;
    concrete.loaded_mask = 0;
    return true;
  }

  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    try {
      auto& concrete = AsSlot(slot);
      concrete.Reset();
      concrete.restoring = false;
      concrete.failed = false;
      concrete.loaded_mask = 0;
      return true;
    } catch (...) {
      return false;
    }
  }

private:
  MiniCpm5Slot& AsSlot(const cache::Slot& slot) const {
    const auto* concrete = dynamic_cast<const MiniCpm5Slot*>(&slot);
    if (concrete == nullptr) {
      throw std::invalid_argument("slot belongs to another minicpm5_moe adapter");
    }
    return *const_cast<MiniCpm5Slot*>(concrete);
  }

  std::shared_ptr<Engine> engine_;
  std::uint32_t max_context_{0};
  cache::Identity identity_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

class MiniCpm5State final : public TextRunnerState {
public:
  explicit MiniCpm5State(std::shared_ptr<Session> session)
      : session_(std::move(session)) {}

  void Invalidate() noexcept override {
    try {
      session_->SetPosition(0);
      session_->ClearLogits();
    } catch (...) {
    }
  }

  [[nodiscard]] Session& session() noexcept { return *session_; }
  [[nodiscard]] const Session& session() const noexcept { return *session_; }

private:
  std::shared_ptr<Session> session_;
};

MiniCpm5State& RequireState(TextRunnerState& state) {
  auto* concrete = dynamic_cast<MiniCpm5State*>(&state);
  if (concrete == nullptr) {
    throw std::logic_error("minicpm5_moe: unexpected runner state");
  }
  return *concrete;
}

const MiniCpm5State& RequireState(const TextRunnerState& state) {
  const auto* concrete = dynamic_cast<const MiniCpm5State*>(&state);
  if (concrete == nullptr) {
    throw std::logic_error("minicpm5_moe: unexpected runner state");
  }
  return *concrete;
}

class MiniCpm5TextRunner final : public HipTextModelRunner {
public:
  MiniCpm5TextRunner(std::shared_ptr<Engine> engine,
                     std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                     const Config& config, std::uint32_t max_context)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        config_(config),
        max_context_(max_context) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "minicpm5-moe-q4",
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = false,
                .incremental_prefill = true,
                .final_token_advance_required = true,
                .incremental_text_is_exact = false,
                .multi_token_decode = false,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 0,
                .prefix_reuse = false,
            },
        .sampling_defaults = std::nullopt,
        .sampling_preset = sampling::TextModelPreset::kUnspecified,
        .scheduling = {.pass_tokens = engine_->max_batch(),
                       .max_layer_groups = 1,
                       .max_yield_decode_width = 1},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {
        .resident_weights_bytes = engine_->weights_bytes(),
        .state_capacity_bytes = std::nullopt,
        .per_request_state_bytes = engine_->kv_bytes_per_session(),
        .temporary_scratch_bytes = engine_->scratch_bytes(),
        .retained_snapshot_capacity_bytes = kRetainedBytes,
        .retained_snapshot_ceiling_bytes = kRetainedBytes,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans()
      const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::string error;
    auto tokens = RenderAndTokenizeChat(*tokenizer_, request, &error);
    if (!tokens && !error.empty()) {
      throw std::invalid_argument(error);
    }
    return tokens;
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return ChatThinkingEnabled(request) ? ext::InitialOutputState::kReasoning
                                        : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    auto adapter = std::make_unique<MiniCpm5Adapter>(engine_, max_context_);
    return ::gufo::hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {.host_ceiling = [] { return std::size_t{64} << 20; },
         .warn = [](std::string_view) {},
         .info = [](std::string_view) {},
         .transfer_streams = 8,
         .transfer_leases = 0});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot& slot) const override {
    auto& concrete = dynamic_cast<MiniCpm5Slot&>(slot);
    return std::make_unique<MiniCpm5State>(concrete.shared_session());
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& session = RequireState(state).session();
    session.SetPosition(static_cast<std::uint32_t>(position));
    session.ClearLogits();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& session = RequireState(state).session();
    if (offset != session.position()) {
      throw std::logic_error(
          "minicpm5_moe prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("minicpm5_moe prefill has no remaining input");
    }
    if (max_input_tokens == 0) {
      return {.consumed_tokens = 0, .decode_ready = false};
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const bool reached_end = offset + consumed == prompt.size();
    engine_->Prefill(session, prompt.subspan(offset, consumed), reached_end);
    return {.consumed_tokens = consumed, .decode_ready = reached_end};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& session = RequireState(state).session();
    if (session.position() >= max_context_ || !session.has_logits()) {
      return TextDecodeSelection{.stop = true, .token = 0, .piece = {}, .logprobs = std::nullopt};
    }
    std::vector<float> logits = session.logits();
    const auto token = sampler.Sample(logits);
    const bool stop = state.stop_at_eos() && tokenizer_->IsStopToken(token);
    TextDecodeSelection selection;
    selection.stop = stop;
    selection.token = token;
    if (!stop) {
      selection.piece = tokenizer_->DecodeTokenCopy(token);
    }
    selection.logprobs = sampling::CollectLogprobs(
        session.logits(), token, sampler.config().logprobs);
    return selection;
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    engine_->Decode(RequireState(state).session(), token);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireState(state).session().position();
  }

  void PrepareCancellation(TextRunnerState&) const override {}

private:
  std::shared_ptr<Engine> engine_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  Config config_;
  std::uint32_t max_context_{0};
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateMiniCpm5Runner(
    const ext::TextRunnerOptions& options, std::string* error) {
  try {
    if (!options.reader) {
      throw std::runtime_error("minicpm5_moe requires a GGUF reader");
    }
    std::string parse_error;
    const auto config = ParseConfig(*options.reader, &parse_error);
    if (!config) {
      throw std::runtime_error(parse_error);
    }
    std::string tokenizer_error;
    auto tokenizer = tokenization::QwenTokenizer::CreateFromGguf(
        *options.reader, &tokenizer_error);
    if (!tokenizer) {
      throw std::runtime_error("tokenizer: " + tokenizer_error);
    }
    const std::uint32_t max_context =
        options.max_context == 0
            ? config->n_ctx
            : std::min(options.max_context, config->n_ctx);
    std::string engine_error;
    auto engine =
        Engine::Create(*options.reader, *config, max_context, &engine_error);
    if (!engine) {
      throw std::runtime_error(engine_error);
    }
    return std::make_shared<MiniCpm5TextRunner>(
        std::shared_ptr<Engine>(std::move(engine)), std::move(tokenizer),
        *config, max_context);
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error = exception.what();
    }
    return nullptr;
  }
}

}  // namespace gufo::models::minicpm5