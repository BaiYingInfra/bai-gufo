#pragma once

#include <algorithm>
#include <deque>
#include <memory>
#include <string>

#include "src/runtime/sched/policy.hpp"
#include "src/serving/text/scheduled_text_request.hpp"

namespace gufo::server::detail {

struct PendingClient {
  std::string client_id;
  std::deque<std::shared_ptr<ScheduledRequest>> requests;
  enum class Turn { kReady, kReserved, kBypassed };
  Turn turn{Turn::kReady};
};

// Only a resumable multi-pass resident can make progress while leaving
// the last lease open. Snapshots and reserved followers already own theirs.
inline bool ReserveShortSlot(
    const std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
    const sched::PolicyOptions& options) {
  return options.incremental_prefill &&
         options.profile.pass_tokens > options.unit_tokens &&
         std::ranges::any_of(prefilling, [&](const auto& item) {
           const auto& request = item->runner_request;
           return request.prompt_tokens() - request.prefill_position() >
                  options.profile.pass_tokens;
         });
}

// Hold the last lease open for at most one chunk. A short client
// arriving during that chunk can still use it. Once bypassed, the
// original client has priority. Never reorder a client's own queue.
inline auto NextClient(std::deque<PendingClient>& clients, bool reserve_short,
                       const sched::PolicyOptions& options) {
  using Turn = PendingClient::Turn;
  auto& first = clients.front();
  if (!reserve_short || first.turn == Turn::kBypassed ||
      first.requests.front()->prompt.size() <= options.profile.pass_tokens)
    return clients.begin();
  const auto short_client =
      std::ranges::find_if(clients, [&](const auto& client) {
        return client.requests.front()->prompt.size() <= options.unit_tokens;
      });
  if (short_client != clients.end()) {
    first.turn = Turn::kBypassed;
    return short_client;
  }
  if (first.turn == Turn::kReserved)
    return clients.begin();
  first.turn = Turn::kReserved;
  return clients.end();
}

}  // namespace gufo::server::detail
