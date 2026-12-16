#include "engine/kv_cache/kv_block_manager.hpp"

#include "engine/kv_cache/prefix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace duckinfer {
namespace {

std::atomic<std::uint64_t> next_epoch{ 1 };

}  // namespace

KVPageStore::KVPageStore(
    std::size_t      page_tokens,
    std::size_t      max_pages,
    std::size_t      page_bytes,
    std::string_view device
) :
    page_tokens_(page_tokens),
    max_pages_(max_pages),
    page_bytes_(page_bytes),
    device_(device) {
    if (page_tokens == 0 || max_pages == 0 || page_bytes == 0) {
        throw std::invalid_argument("Working KV dimensions and capacity must be positive");
    }
}

struct KVBlockTable {
    // Zero means a standalone request that pays on growth.
    std::size_t                credits         = 0;
    std::size_t                shared_pages    = 0;
    std::size_t                reserved_tokens = 0;
    std::optional<std::size_t> append_start;
    std::vector<KVBlockHandle> blocks;
    bool                       quarantined = false;
};

struct KVBlockState {
    struct Page {
        std::uint64_t generation = 0;
        std::size_t   readers    = 0;
        bool          indexed    = false;
    };

    KVBlockState(std::unique_ptr<KVPageStore> page_store, std::size_t prefix_bytes) :
        store(std::move(page_store)),
        prefix_budget_bytes(prefix_bytes),
        pages(store->max_pages()),
        free_ids(store->max_pages()) {
        if (prefix_bytes != 0 && store->page_tokens() != PrefixCache::BLOCK_TOKENS) {
            throw std::invalid_argument(
                "Prefix sharing requires one complete KV page per prefix block"
            );
        }
        // The free suffix starts at bound_pages. Rollback only writes into existing slots.
        std::iota(free_ids.begin(), free_ids.end(), std::size_t{ 0 });
    }

    std::size_t pages_for(std::size_t tokens) const noexcept {
        const auto width = store->page_tokens();
        return (tokens / width) + static_cast<std::size_t>(tokens % width != 0);
    }

    void require_healthy() const {
        if (poisoned || !store->healthy()) {
            throw std::runtime_error("Working KV unavailable after a failed device drain");
        }
    }

    void recycle(KVBlockHandle block) noexcept {
        assert(pages[block.id].readers == 0 && !pages[block.id].indexed);
        store->unbind(block);
        free_ids[--bound_pages] = block.id;
    }

    bool reclaim_idle_page() {
        const auto block = prefix.evict_leaf([this](KVBlockHandle handle) {
            return pages[handle.id].readers == 0;
        });
        if (!block) {
            return false;
        }
        pages[block->id].indexed = false;
        recycle(*block);
        return true;
    }

    KVBlockHandle bind_free_page() {
        const auto id   = free_ids[bound_pages];
        auto &     page = pages[id];
        assert(!page.indexed && page.readers == 0);
        if (page.generation == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("Working KV block generation exhausted");
        }
        const KVBlockHandle block{ id, ++page.generation, epoch };
        store->bind(block);
        page.readers = 1;
        ++bound_pages;
        ++leased_pages;
        return block;
    }

    KVBlockHandle acquire_page() {
        // Idle cache pages never consume admission credits.
        if (bound_pages == store->max_pages() && !reclaim_idle_page()) {
            throw std::logic_error("No reclaimable KV page for an admitted request");
        }
        try {
            return bind_free_page();
        } catch (const std::bad_alloc &) {
            // A new RAM page or CUDA slab can fail below the configured limit.
            // Retry once with the already allocated storage of an idle prefix.
            if (!reclaim_idle_page()) {
                throw;
            }
            return bind_free_page();
        }
    }

    void release_tail(KVBlockTable & table, std::size_t keep) noexcept {
        while (table.blocks.size() > keep) {
            const auto block = table.blocks.back();
            auto &     page  = pages[block.id];
            assert(page.readers > 0 && page.generation == block.generation);
            if (--page.readers == 0) {
                --leased_pages;
                if (!page.indexed) {
                    recycle(block);
                }
            }
            table.blocks.pop_back();
            if (table.credits == 0) {
                --credited_pages;
            }
        }
    }

    std::unique_ptr<KVPageStore> store;
    const std::uint64_t          epoch = next_epoch.fetch_add(1, std::memory_order_relaxed);
    const std::size_t            prefix_budget_bytes;
    PrefixCache                  prefix;
    std::vector<Page>            pages;
    std::vector<std::size_t>     free_ids;
    std::size_t                  bound_pages  = 0;
    std::size_t                  leased_pages = 0;
    std::unordered_map<const KVBlockLease *, KVBlockTable> tables;
    std::size_t                                            credited_pages = 0;
    bool                                                   poisoned       = false;
    std::mutex                                             mutex;
};

KVBlockManager::KVBlockManager(std::unique_ptr<KVPageStore> store, std::size_t prefix_bytes) {
    if (!store) {
        throw std::invalid_argument("Working KV requires a page store");
    }
    state_ = std::make_shared<KVBlockState>(std::move(store), prefix_bytes);
}

KVBlockManager::Admission KVBlockManager::reserve(std::size_t token_capacity) const {
    const auto count = state_->pages_for(token_capacity);
    const auto limit = state_->store->max_pages();
    if (count == 0 || count > limit) {
        return Reject{
            "Request needs " + std::to_string(count) + " " +
                std::string(state_->store->device_name()) +
                " working KV pages, but the pool holds " + std::to_string(limit),
        };
    }

    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    if (count > limit - state_->credited_pages) {
        return Wait{};
    }
    return Ready{ std::unique_ptr<KVBlockLease>(new KVBlockLease(state_, count)) };
}

std::unique_ptr<KVBlockLease> KVBlockManager::require(std::size_t token_capacity) const {
    auto result = reserve(token_capacity);
    if (auto * ready = std::get_if<Ready>(&result)) {
        return std::move(ready->lease);
    }
    if (const auto * rejected = std::get_if<Reject>(&result)) {
        throw std::invalid_argument(rejected->reason);
    }
    throw KVCapacityBusy("Other requests hold the required working KV pages");
}

std::unique_ptr<KVBlockLease> KVBlockManager::direct() const {
    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    return std::unique_ptr<KVBlockLease>(new KVBlockLease(state_, 0));
}

KVBlockUsage KVBlockManager::usage() const {
    const std::lock_guard lock(state_->mutex);
    const auto &          store = *state_->store;
    return {
        .page_bytes          = store.page_bytes(),
        .max_pages           = store.max_pages(),
        .allocated_pages     = store.allocated_pages(),
        .leased_pages        = state_->leased_pages,
        .credited_pages      = state_->credited_pages,
        .prefix_pages        = state_->prefix.size(),
        .cached_only_pages   = state_->bound_pages - state_->leased_pages,
        .prefix_budget_bytes = state_->prefix_budget_bytes,
    };
}

// Called under the manager lock. Register the table before charging any credits.
KVBlockLease::KVBlockLease(std::shared_ptr<KVBlockState> state, std::size_t credits) :
    state_(std::move(state)),
    table_(state_->tables.try_emplace(this).first->second) {
    table_.credits = credits;
    state_->credited_pages += credits;
}

KVBlockLease::~KVBlockLease() {
    assert(!table_.append_start && "A prepared append must finish before releasing its lease");
    const std::lock_guard lock(state_->mutex);
    if (!table_.quarantined) {
        state_->release_tail(table_, 0);
        state_->credited_pages -= table_.credits;
    }
    state_->tables.erase(this);
}

KVPageStore & KVBlockLease::store() const noexcept {
    return *state_->store;
}

std::span<const KVBlockHandle> KVBlockLease::block_table() const noexcept {
    return table_.blocks;
}

bool KVBlockLease::prefix_enabled() const noexcept {
    return state_->prefix_budget_bytes != 0;
}

std::size_t KVBlockLease::shared_tokens() const noexcept {
    return table_.shared_pages * store().page_tokens();
}

std::size_t KVBlockLease::attach_prefix(std::span<const std::uint32_t> prompt) {
    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    if (!table_.blocks.empty() || table_.credits == 0 ||
        state_->pages_for(prompt.size()) > table_.credits) {
        throw std::logic_error("A prefix requires a fresh request with sufficient page credits");
    }
    if (prompt.empty() || !prefix_enabled() || state_->prefix.size() == 0) {
        return 0;
    }
    constexpr auto BLOCK_TOKENS = PrefixCache::BLOCK_TOKENS;
    const auto     count        = (prompt.size() - 1) / BLOCK_TOKENS;
    // Allocate before taking references so a failed lookup leaves no partial attachment.
    try {
        table_.blocks.reserve(std::min(count, state_->prefix.size()));
    } catch (const std::bad_alloc &) {
        return 0;
    }
    PrefixCache::Entry * parent = nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        parent =
            state_->prefix.find(parent, prompt.subspan(i * BLOCK_TOKENS).first<BLOCK_TOKENS>());
        if (parent == nullptr) {
            break;
        }
        const auto block = parent->block;
        auto &     page  = state_->pages.at(block.id);
        if (!page.indexed || block.epoch != state_->epoch || page.generation != block.generation) {
            throw std::logic_error("Stale KV prefix handle");
        }
        table_.blocks.push_back(block);
        if (page.readers++ == 0) {
            ++state_->leased_pages;
        }
    }
    table_.shared_pages    = table_.blocks.size();
    table_.reserved_tokens = shared_tokens();
    return shared_tokens();
}

void KVBlockLease::publish_prefix(std::span<const std::uint32_t> prompt) {
    if (!prefix_enabled()) {
        return;
    }
    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    if (table_.append_start) {
        throw std::logic_error("Cannot publish KV before completing the current step");
    }
    if (table_.credits == 0 || prompt.size() > table_.reserved_tokens) {
        throw std::logic_error("Prefix exceeds the request's bound KV pages");
    }
    constexpr auto       BLOCK_TOKENS = PrefixCache::BLOCK_TOKENS;
    const auto           limit        = state_->prefix_budget_bytes / store().page_bytes();
    const auto           count        = std::min(prompt.size() / BLOCK_TOKENS, limit);
    PrefixCache::Entry * parent       = nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        const auto tokens = prompt.subspan(i * BLOCK_TOKENS).first<BLOCK_TOKENS>();
        const auto block  = table_.blocks[i];
        if (auto * entry = state_->prefix.find(parent, tokens)) {
            // A recomputed final block can already have a canonical page. Never
            // attach a child to a different physical chain than its reader holds.
            if (entry->block != block) {
                break;
            }
            parent = entry;
            continue;
        }
        auto & page = state_->pages[block.id];
        if (page.indexed) {
            throw std::logic_error("Cannot publish an immutable page under a different prefix");
        }
        try {
            if (state_->prefix.size() == limit && !state_->reclaim_idle_page()) {
                break;
            }
            parent = state_->prefix.insert(parent, tokens, block);
        } catch (const std::bad_alloc &) {
            // Keep any entries already indexed. The completed prefill is still valid.
            return;
        }
        page.indexed        = true;
        table_.shared_pages = i + 1;
    }
}

KVAppend::KVAppend(KVAppend && other) noexcept : lease_(std::exchange(other.lease_, nullptr)) {}

KVAppend & KVAppend::operator=(KVAppend && other) noexcept {
    if (this != &other) {
        rollback();
        lease_ = std::exchange(other.lease_, nullptr);
    }
    return *this;
}

KVAppend::~KVAppend() {
    rollback();
}

std::span<const KVBlockHandle> KVAppend::new_blocks() const noexcept {
    if (lease_ == nullptr || !lease_->table_.append_start) {
        return {};
    }
    const auto before = lease_->state_->pages_for(*lease_->table_.append_start);
    return lease_->block_table().subspan(before);
}

void KVAppend::commit() noexcept {
    if (lease_ != nullptr) {
        lease_->table_.append_start.reset();
        lease_ = nullptr;
    }
}

void KVAppend::rollback() noexcept {
    if (lease_ != nullptr && lease_->table_.append_start) {
        lease_->truncate(*lease_->table_.append_start);
        commit();
    }
}

KVAppend KVBlockLease::prepare_append(std::size_t position, std::size_t count) {
    if (table_.append_start || position != table_.reserved_tokens) {
        throw std::logic_error("KV step must start at the current request position");
    }
    if (count == 0 || count > std::numeric_limits<std::size_t>::max() - position) {
        throw std::length_error("Invalid KV step token count");
    }
    reserve(position + count);
    table_.append_start = position;
    return KVAppend(*this);
}

bool KVBlockLease::permits_append(std::size_t position, std::size_t count) const noexcept {
    if (!table_.append_start) {
        return position >= shared_tokens();
    }
    return position == *table_.append_start && count == table_.reserved_tokens - position;
}

void KVBlockLease::reserve(std::size_t total_tokens) {
    const auto            needed = state_->pages_for(total_tokens);
    auto &                blocks = table_.blocks;
    const auto            before = blocks.size();
    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    if (table_.append_start && total_tokens != table_.reserved_tokens) {
        throw std::length_error("Decoder reservation does not match the prepared KV extent");
    }
    if (needed <= before) {
        table_.reserved_tokens = std::max(total_tokens, table_.reserved_tokens);
        return;
    }
    if (table_.credits != 0) {
        if (needed > table_.credits) {
            throw std::length_error("Request exceeded its working KV page credits");
        }
    } else if (needed - before > store().max_pages() - state_->credited_pages) {
        throw std::length_error("Working KV page pool exhausted");
    }

    // Grow before binding. The vector cannot throw while publishing each new handle.
    if (blocks.capacity() < needed) {
        const auto limit = table_.credits != 0 ? table_.credits : store().max_pages();
        blocks.reserve(std::max(needed, before + std::min(before, limit - before)));
    }
    try {
        while (blocks.size() < needed) {
            blocks.push_back(state_->acquire_page());
            if (table_.credits == 0) {
                ++state_->credited_pages;
            }
        }
    } catch (...) {
        state_->release_tail(table_, before);
        throw;
    }
    table_.reserved_tokens = total_tokens;
}

std::size_t KVBlockLease::truncate(std::size_t committed_tokens) noexcept {
    const std::lock_guard lock(state_->mutex);
    if (!table_.quarantined) {
        const auto floor       = table_.append_start.value_or(shared_tokens());
        table_.reserved_tokens = std::clamp(committed_tokens, floor, table_.reserved_tokens);
        state_->release_tail(table_, state_->pages_for(table_.reserved_tokens));
    }
    return table_.reserved_tokens;
}

void KVBlockLease::poison() noexcept {
    const std::lock_guard lock(state_->mutex);
    state_->poisoned   = true;
    table_.quarantined = true;
}

}  // namespace duckinfer
