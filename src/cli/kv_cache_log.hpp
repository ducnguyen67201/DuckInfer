#ifndef DUCKINFER_CLI_KV_CACHE_LOG_HPP
#define DUCKINFER_CLI_KV_CACHE_LOG_HPP

#include "engine/execution/model_runner.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace duckinfer {

// Controls per-request KV reports. Startup memory and chat lifecycle messages still appear
// when these reports are off.
enum class KVCacheLogging : std::uint8_t {
    Off,
    Summary,
    Verbose
};

namespace cli {

// Report chat events and resolve batch slots to request IDs while the engine owns those slots.
void log_chat_event(const char * event, const std::string & request_id);
void log_decode_batch(
    std::span<const std::size_t>                         slots,
    const std::function<std::string_view(std::size_t)> & request_id
);

// Borrows the engine's runner to sample KV usage. All chats share one decode update timer.
class KVCacheLog {
  public:
    KVCacheLog(const ModelRunner * runner, KVCacheLogging level) : runner_(runner), level_(level) {}

    static void startup(
        const ModelRunner &              runner,
        const model::cpu::MemoryBudget & budget,
        KVCacheLogging                   level,
        std::size_t                      prefill_chunk_tokens
    );

    bool verbose() const { return level_ == KVCacheLogging::Verbose; }

    // The synchronous callback borrows the active request's ID and reuse statistic.
    ModelRunner::PrefillHandler
    prefill_handler(const std::string & request_id, std::optional<double> & hit_pct) const;

    // Report admission, prefill and decode. Take the final snapshot after releasing the lease.
    void progress(const std::string & request_id, std::string_view phase);
    void completed(const std::string & request_id, std::optional<double> hit_pct) const;

  private:
    using Clock = std::chrono::steady_clock;

    const ModelRunner *              runner_;
    KVCacheLogging                   level_;
    std::optional<Clock::time_point> next_update_;
    std::size_t                      last_leased_pages_ = 0;
};

}  // namespace cli
}  // namespace duckinfer

#endif  // DUCKINFER_CLI_KV_CACHE_LOG_HPP
