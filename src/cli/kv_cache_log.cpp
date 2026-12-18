#include "kv_cache_log.hpp"

#include "../terminal_color.hpp"
#include "engine/kv_cache/kv_block_manager.hpp"
#include "engine/kv_cache/prefix_cache.hpp"
#include "format_bytes.hpp"
#include "model/cpu/memory_budget.hpp"
#include "progress_bar.hpp"
#include "protocol/messages.hpp"

#include <uv.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>

namespace duckinfer::cli {
namespace {

using terminal_color::Palette;
using terminal_color::Style;

bool is_chat_request_id(std::string_view request_id) {
    if (!request_id.starts_with(protocol::CHAT_REQUEST_ID_PREFIX)) {
        return false;
    }
    request_id.remove_prefix(protocol::CHAT_REQUEST_ID_PREFIX.size());
    return !request_id.empty() &&
           request_id.find_first_not_of("0123456789") == std::string_view::npos;
}

std::string memory_size(std::optional<std::size_t> bytes) {
    return bytes ? format_bytes(static_cast<double>(*bytes)) : "n/a";
}

std::string engine_rss() {
    std::size_t bytes = 0;
    return uv_resident_set_memory(&bytes) == 0 ? memory_size(bytes) : "n/a";
}

std::string format_hit_pct(std::optional<double> hit_pct) {
    if (!hit_pct) {
        return "n/a";
    }
    std::array<char, 16> buffer{};
    std::snprintf(buffer.data(), buffer.size(), "%.1f", *hit_pct);
    return buffer.data();
}

struct CpuMemoryEvent {
    const model::cpu::MemoryBudget * startup              = nullptr;
    std::size_t                      prefill_chunk_tokens = 0;
    std::string_view                 request_id;
    std::string_view                 phase;
    std::optional<double>            hit_pct;
};

void log_cpu_memory(const KVBlockUsage & pool, CpuMemoryEvent event) {
    const auto rss          = engine_rss();
    const auto active       = memory_size(pool.leased_pages * pool.page_bytes);
    const auto allocated    = memory_size(pool.allocated_pages * pool.page_bytes);
    const auto capacity     = memory_size(pool.max_pages * pool.page_bytes);
    const auto prefix_bytes = pool.prefix_pages * pool.page_bytes;
    const auto idle_prefix  = memory_size(pool.cached_only_pages * pool.page_bytes);
    const auto prefix_size =
        pool.prefix_budget_bytes != 0 ?
            memory_size(prefix_bytes) + "/" + memory_size(pool.prefix_budget_bytes) :
            "disabled";
    const auto * plan        = event.startup;
    const auto   working_bar = ProgressBar::format_usage(pool.leased_pages, pool.max_pages);

    std::ostringstream line;
    line << "(Engine pid=" << uv_os_getpid() << ") INFO: ";
    if (terminal_color::is_terminal(stderr)) {
        const Palette palette(stderr);
        line << palette.apply(Style::Accent, "Engine RAM " + rss);
        if (plan != nullptr) {
            line << "  startup  " << memory_size(plan->available_bytes) << " available  "
                 << memory_size(plan->inference_bytes) << " budget";
        } else {
            line << "  " << event.request_id << ' '
                 << (event.phase.empty() ? "completed" : event.phase);
        }
        line << "\n  " << palette.apply(Style::Success, "Working KV   " + working_bar) << "  "
             << active << '/' << capacity << "  " << pool.leased_pages << '/' << pool.max_pages
             << " pages";
        if (plan != nullptr) {
            line << "  " << plan->binding << " limit";
            if (event.prefill_chunk_tokens == 0) {
                line << "  full prefill";
            } else {
                line << "  prefill up to " << event.prefill_chunk_tokens << " tokens per turn";
            }
        } else if (event.phase.empty()) {
            line << "  " << allocated << " allocated";
        } else {
            line << "  " << pool.credited_pages << " reserved";
        }
        line << "\n  ";
        if (pool.prefix_budget_bytes != 0) {
            const auto prefix_bar =
                ProgressBar::format_usage(prefix_bytes, pool.prefix_budget_bytes);
            line << palette.apply(Style::Secondary, "Prefix cache " + prefix_bar) << "  "
                 << prefix_size << " in pool  " << idle_prefix << " idle";
            if (event.hit_pct) {
                line << "  " << format_hit_pct(event.hit_pct) << "% prompt reused";
            }
        } else {
            line << palette.apply(Style::Secondary, "Prefix cache") << "  disabled";
        }
    } else {
        // Keep redirected records on one line with stable field names.
        if (plan != nullptr) {
            line << "CPU RAM startup engine_rss=" << rss
                 << " available=" << memory_size(plan->available_bytes)
                 << " inference_budget=" << memory_size(plan->inference_bytes)
                 << " working_kv=" << allocated << '/' << capacity
                 << " max_pages=" << pool.max_pages << " binding=" << plan->binding
                 << " prefill_chunk_tokens=" << event.prefill_chunk_tokens;
        } else if (event.phase.empty()) {
            line << "CPU RAM request_id=" << event.request_id << " engine_rss=" << rss
                 << " working_kv=" << allocated << '/' << capacity << " working_in_use=" << active;
        } else {
            line << "CPU KV request_id=" << event.request_id << " phase=" << event.phase
                 << " engine_rss=" << rss << " working_in_use=" << active
                 << " pages=" << pool.leased_pages << '/' << pool.max_pages << ' ' << working_bar
                 << " reserved_pages=" << pool.credited_pages;
        }
        if (pool.prefix_budget_bytes != 0) {
            line << " prefix_idle=" << idle_prefix;
        }
        line << " prefix_kv=" << prefix_size;
        if (plan == nullptr && event.phase.empty()) {
            line << " hit_pct=" << format_hit_pct(event.hit_pct);
        }
    }
    line << '\n';
    std::cerr << line.str();
}

void log_prefix_reuse(
    const std::string &   request_id,
    std::size_t           prompt_token_count,
    std::size_t           reused_tokens,
    std::optional<double> hit_pct
) {
    const auto pid = static_cast<int>(uv_os_getpid());
    if (!hit_pct) {
        std::fprintf(
            stderr,
            "(Engine pid=%d) INFO: KV prefix cache request_id=%s status=disabled prompt_tokens=%zu "
            "cached_prompt_tokens=0 hit_pct=n/a\n",
            pid,
            request_id.c_str(),
            prompt_token_count
        );
        return;
    }
    std::fprintf(
        stderr,
        "(Engine pid=%d) INFO: KV prefix cache request_id=%s status=%s prompt_tokens=%zu "
        "cached_prompt_tokens=%zu hit_pct=%.1f\n",
        pid,
        request_id.c_str(),
        reused_tokens > 0 ? "hit" : "miss",
        prompt_token_count,
        reused_tokens,
        *hit_pct
    );
}

void log_prefix_memory(
    const std::string &   request_id,
    const KVBlockUsage &  pool,
    std::optional<double> hit_pct
) {
    std::fprintf(
        stderr,
        "(Engine pid=%d) INFO: KV cache memory request_id=%s resident_blocks=%zu "
        "resident_bytes=%zu "
        "budget_bytes=%zu block_tokens=%zu hit_pct=%s\n",
        static_cast<int>(uv_os_getpid()),
        request_id.c_str(),
        pool.prefix_pages,
        pool.prefix_pages * pool.page_bytes,
        pool.prefix_budget_bytes,
        PrefixCache::BLOCK_TOKENS,
        format_hit_pct(hit_pct).c_str()
    );
}

}  // namespace

void log_chat_event(const char * event, const std::string & request_id) {
    if (is_chat_request_id(request_id)) {
        std::fprintf(
            stderr,
            "(Engine pid=%d) INFO: Chat %s request_id=%s\n",
            static_cast<int>(uv_os_getpid()),
            event,
            request_id.c_str()
        );
    }
}

void log_decode_batch(
    std::span<const std::size_t>                         slots,
    const std::function<std::string_view(std::size_t)> & request_id
) {
    std::string chats;
    for (const auto slot : slots) {
        const auto id = request_id(slot);
        if (!is_chat_request_id(id)) {
            continue;
        }
        if (!chats.empty()) {
            chats += ',';
        }
        chats += id;
    }
    if (!chats.empty()) {
        std::fprintf(
            stderr,
            "(Engine pid=%d) INFO: CPU decode batch size=%zu request_ids=%s\n",
            static_cast<int>(uv_os_getpid()),
            slots.size(),
            chats.c_str()
        );
    }
}

void KVCacheLog::startup(
    const ModelRunner &              runner,
    const model::cpu::MemoryBudget & budget,
    KVCacheLogging                   level,
    std::size_t                      prefill_chunk_tokens
) {
    log_cpu_memory(
        runner.kv_usage(),
        { .startup = &budget, .prefill_chunk_tokens = prefill_chunk_tokens }
    );
    if (level == KVCacheLogging::Verbose || !budget.complete) {
        std::cerr << budget.diagnostics << '\n';
    }
}

ModelRunner::PrefillHandler
KVCacheLog::prefill_handler(const std::string & request_id, std::optional<double> & hit_pct) const {
    if (level_ == KVCacheLogging::Off || !is_chat_request_id(request_id)) {
        return {};
    }
    return [this,
            &request_id,
            &hit_pct](std::size_t prompt_tokens, std::optional<std::size_t> reused_tokens) {
        if (reused_tokens) {
            hit_pct =
                100.0 * static_cast<double>(*reused_tokens) / static_cast<double>(prompt_tokens);
        }
        if (verbose()) {
            log_prefix_reuse(request_id, prompt_tokens, reused_tokens.value_or(0), hit_pct);
        }
    };
}

void KVCacheLog::progress(const std::string & request_id, std::string_view phase) {
    // Check the shared deadline before taking a snapshot of the pool on each decode step.
    const bool decode = phase == "decode";
    if (decode && (!next_update_ || Clock::now() < *next_update_)) {
        return;
    }
    if (level_ == KVCacheLogging::Off || !is_chat_request_id(request_id) || !runner_ ||
        !runner_->uses_cpu_decoder()) {
        return;
    }
    const auto pool = runner_->kv_usage();
    next_update_    = Clock::now() + std::chrono::seconds(2);
    if (decode && pool.leased_pages == last_leased_pages_) {
        return;
    }
    last_leased_pages_ = pool.leased_pages;
    log_cpu_memory(pool, { .request_id = request_id, .phase = phase });
}

void KVCacheLog::completed(const std::string & request_id, std::optional<double> hit_pct) const {
    if (level_ == KVCacheLogging::Off || !is_chat_request_id(request_id) || !runner_) {
        return;
    }
    try {
        const auto pool = runner_->kv_usage();
        if (runner_->uses_cpu_decoder()) {
            log_cpu_memory(pool, { .request_id = request_id, .hit_pct = hit_pct });
            if (!verbose()) {
                return;
            }
        }
        if (pool.prefix_budget_bytes != 0) {
            log_prefix_memory(request_id, pool, hit_pct);
        }
    } catch (const std::exception & error) {
        // A failure after the final reply must never trigger a second reply.
        std::fprintf(stderr, "WARNING: Failed to log KV memory: %s\n", error.what());
    }
}

}  // namespace duckinfer::cli
