#ifndef GUFO_SCHED_POLICY_HPP_
#define GUFO_SCHED_POLICY_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>

#include "src/runtime/sched/prefill_rate.hpp"
#include "src/runtime/sched/profile.hpp"

namespace gufo::sched {

/// The policy's prompt granularity. A prompt within it runs unsplit beside
/// decoders, a layered pass gets at most one group per unit of its tokens
/// (arXiv 2510.08055, section 4.4), and a long prompt alone stops after each
/// unit while a short peer or a capture waits. With an open session, the
/// measured cost of a unit bounds how much a multi-pass prompt may run
/// before admission and shortest-remaining selection run again.
inline constexpr std::size_t kPrefillUnitTokens = 512;

/// Longest a decoder should wait for one layer group of a prompt pass. The
/// group count follows from the measured pass time, up to the profile's
/// maximum and one group per unit of the pass's tokens. A pass within a unit
/// is split only by the time passes like it spent on a context as deep.
inline constexpr std::chrono::milliseconds kTargetDecoderWait{250};

/// Prompts prefill shortest remaining first, which minimises the mean time
/// to first token. A prompt that has waited while others prefilled this many
/// times its own remaining tokens goes before every shorter one, so a stream
/// of shorter prompts delays it by at most that much work.
inline constexpr std::size_t kPrefillAging = 2;

struct PolicyOptions {
  /// The runner's profile; every field must be at least one.
  TextSchedulingProfile profile{};
  /// The runner can stop a prompt between passes and resume it. Without it,
  /// every prompt runs whole, in one unsplit pass.
  bool incremental_prefill{false};
  /// Tests shrink it to keep prompts small.
  std::size_t unit_tokens{kPrefillUnitTokens};
};

struct PrefillingRequest {
  std::size_t remaining_tokens{0};
  /// Tokens already in its context: the depth its next pass attends over.
  std::size_t position{0};
  /// Prompt tokens other requests prefilled since it was admitted.
  std::size_t waited_tokens{0};
  /// Arrival order: a lower value arrived first and wins ties.
  std::uint64_t arrival{0};
};

struct DecodingRequest {
  /// Owed a step: it waited through a prefill unit since its last one.
  bool due{false};
  /// Has produced at least one token.
  bool started{false};
};

/// The first selection after a preview only verifies a token the client
/// already saw. After a full wait, allow one more selection, still within
/// the request's remaining budget. Ordinary turns keep their draft budget.
inline std::size_t DecodeBudget(std::size_t remaining, bool limited,
                                PrefillRate::Milliseconds preview_wait) {
  if (!limited || remaining <= 1)
    return remaining;
  return preview_wait >= kTargetDecoderWait ? 2 : 1;
}

/// The scheduler's resident requests at one work-unit decision, each queue
/// in its service order.
struct WorkQueues {
  std::span<const PrefillingRequest> prefilling{};
  std::span<const DecodingRequest> decoding{};
  /// A request holds a session while its prompt snapshot completes.
  bool capturing{false};
  /// Every resident request is being prepared for one batched multi-token
  /// decode plan.
  bool forming_batch{false};
  /// No prefill unit has run beside decoders since the last decode.
  bool after_decode{true};
  /// A free session would admit a request arriving during this unit.
  bool admission_open{false};
};

/// Prefill one request of `prefilling`.
struct PrefillWork {
  /// Index of that request in `WorkQueues::prefilling` (Policy::NextPrefill).
  std::size_t request{0};
  /// Decoders are runnable and wait for this unit.
  bool beside_decoders{false};
  /// A short prompt or a pending capture waits for this unit.
  bool peer_waiting{false};
  /// Prompt tokens this unit may consume; empty leaves the whole remaining
  /// prompt to the runner.
  std::optional<std::size_t> max_tokens;
  /// Layer groups the pass is split into, with a decode round between
  /// groups (BetweenGroups). One runs it unsplit.
  std::size_t layer_groups{1};
  /// Limit the greedy batch owed at the end of a busy layered pass.
  bool limit_greedy_decode{false};

  /// At an intermediate boundary share the wait budget between prefill
  /// and verification. A short group leaves room for a speculative step.
  [[nodiscard]] bool LimitBetweenGroups(
      PrefillRate::Milliseconds elapsed) const {
    return limit_greedy_decode && elapsed >= kTargetDecoderWait / 2;
  }
};

/// Decode one round from `decoding`.
struct DecodeWork {
  /// Requests the decode plan is chosen for.
  std::size_t candidates{0};
  /// Take only due requests, in queue order.
  bool due_only{false};
};

using Work = std::variant<PrefillWork, DecodeWork>;

/// Chooses the next work unit. It holds no request state: the serving
/// scheduler owns the queues and executes each decision.
class Policy {
public:
  /// Throws std::invalid_argument for an incomplete profile.
  explicit Policy(PolicyOptions options);

  [[nodiscard]] const PolicyOptions& options() const noexcept {
    return options_;
  }

  /// Requires at least one prefilling or decoding request. `rate` is the
  /// recent prefill rate of passes that ran alone.
  [[nodiscard]] Work Next(const WorkQueues& queues,
                          const PrefillRate& rate = {}) const;

  /// One decode step of the round between two layer groups of a pass, from
  /// the decoders that have not stepped in it yet: as many as the profile
  /// batches. The host repeats it until each has stepped once. Empty
  /// without decoders.
  [[nodiscard]] std::optional<DecodeWork> BetweenGroups(
      std::span<const DecodingRequest> decoding) const;

  /// The prompt that prefills next, as an index into `prefilling` (not
  /// empty): one a unit finishes, the shortest first; then any aged one
  /// (kPrefillAging), the earliest arrival first; then the shortest
  /// remaining prompt. Ties go to the earlier arrival. Only the order of
  /// units changes with it, never how a unit is sized.
  [[nodiscard]] std::size_t NextPrefill(
      std::span<const PrefillingRequest> prefilling) const;

private:
  [[nodiscard]] std::size_t PassBudget(const WorkQueues& queues,
                                       const PrefillingRequest& request,
                                       const PrefillRate& rate) const;
  [[nodiscard]] std::size_t LayerGroups(const PrefillRate& rate,
                                        const PrefillingRequest& request) const;
  [[nodiscard]] bool Short(const PrefillingRequest& request) const noexcept {
    return request.remaining_tokens <= options_.unit_tokens;
  }

  PolicyOptions options_;
};

}  // namespace gufo::sched

#endif  // GUFO_SCHED_POLICY_HPP_
