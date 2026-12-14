#include "model/cpu/paged_kv_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace duckinfer::model::cpu {
namespace {

std::size_t page_floats(std::size_t layers, std::size_t width, std::size_t tokens, std::size_t max_pages) {
    if (layers == 0 || width == 0 || tokens == 0 || max_pages == 0) {
        throw std::invalid_argument("CPU KV pool dimensions and capacity must be positive");
    }
    constexpr auto MAX_ROWS = std::numeric_limits<std::size_t>::max() / (2 * sizeof(float));
    if (tokens > MAX_ROWS / layers || width > MAX_ROWS / (layers * tokens)) {
        throw std::length_error("CPU KV page size exceeds the addressable range");
    }
    return 2 * layers * tokens * width;
}

}  // namespace

KVPagePool::KVPagePool(std::size_t layer_count, std::size_t row_width, std::size_t page_tokens, std::size_t max_pages) :
    layer_count_(layer_count),
    row_width_(row_width),
    page_tokens_(page_tokens),
    page_floats_(page_floats(layer_count, row_width, page_tokens, max_pages)),
    pages_(max_pages),
    free_pages_(max_pages) {}

std::size_t KVPagePool::pages_for(std::size_t tokens) const noexcept {
    return (tokens / page_tokens_) + static_cast<std::size_t>(tokens % page_tokens_ != 0);
}

std::size_t KVPagePool::admission_pages(std::size_t token_capacity) const {
    const auto count = pages_for(token_capacity);
    if (count == 0) {
        throw std::invalid_argument("CPU working KV requires a positive token capacity");
    }
    if (count > pages_.size()) {
        throw std::invalid_argument("Request needs " + std::to_string(count) +
                                    " CPU working KV pages, but the pool holds " + std::to_string(pages_.size()));
    }
    return count;
}

bool KVPagePool::can_reserve_tokens(std::size_t token_capacity) const {
    const auto            count = admission_pages(token_capacity);
    const std::lock_guard lock(mutex_);
    return count <= pages_.size() - credited_pages_;
}

std::size_t KVPagePool::reserve_credits(std::size_t token_capacity) {
    const auto            count = admission_pages(token_capacity);
    const std::lock_guard lock(mutex_);
    if (count > pages_.size() - credited_pages_) {
        throw KVCapacityBusy("Other requests hold the required CPU working KV pages");
    }
    credited_pages_ += count;
    return count;
}

std::size_t KVPagePool::credited_pages() const {
    const std::lock_guard lock(mutex_);
    return credited_pages_;
}

std::size_t KVPagePool::leased_pages() const {
    const std::lock_guard lock(mutex_);
    return allocated_pages_ - free_page_count_;
}

std::size_t KVPagePool::allocated_pages() const {
    const std::lock_guard lock(mutex_);
    return allocated_pages_;
}

void KVPagePool::acquire(std::span<KVPageId> ids, bool charge_credits) {
    const std::lock_guard lock(mutex_);
    if ((charge_credits && ids.size() > pages_.size() - credited_pages_) ||
        ids.size() > (pages_.size() - allocated_pages_) + free_page_count_) {
        throw std::length_error("CPU working KV page pool exhausted");
    }

    std::size_t acquired = 0;
    try {
        for (auto & id : ids) {
            if (free_page_count_ == 0) {
                pages_[allocated_pages_] = std::make_unique_for_overwrite<float[]>(page_floats_);
                id                       = allocated_pages_++;
            } else {
                id = free_pages_[--free_page_count_];
            }
            ++acquired;
        }
    } catch (...) {
        for (const auto id : ids.first(acquired)) {
            free_pages_[free_page_count_++] = id;
        }
        throw;
    }
    if (charge_credits) {
        credited_pages_ += ids.size();
    }
}

void KVPagePool::release(std::span<const KVPageId> ids, std::size_t credits) noexcept {
    const std::lock_guard lock(mutex_);
    for (const auto id : ids) {
        free_pages_[free_page_count_++] = id;
    }
    credited_pages_ -= credits;
}

std::span<float> KVPagePool::layer_storage(KVPageId id, std::size_t layer) {
    // Slots never move, and a live request is the only reader or writer of its pages.
    const auto layer_floats = 2 * page_tokens_ * row_width_;
    return { pages_[id].get() + (layer * layer_floats), layer_floats };
}

PagedKVCache::PagedKVCache(std::shared_ptr<KVPagePool> pool, std::optional<std::size_t> token_capacity) :
    pool_(std::move(pool)) {
    if (!pool_) {
        throw std::invalid_argument("CPU paged KV request requires a pool");
    }
    layer_token_counts_.resize(pool_->layer_count());
    if (token_capacity) {
        reserved_credits_ = pool_->reserve_credits(*token_capacity);
    }
}

PagedKVCache::~PagedKVCache() {
    pool_->release(block_table_, reserved_credits_.value_or(block_table_.size()));
}

void PagedKVCache::reserve(std::size_t total_token_count) {
    const auto current_pages = block_table_.size();
    const auto needed_pages  = pool_->pages_for(total_token_count);
    if (needed_pages > reserved_credits_.value_or(pool_->pages_.size())) {
        throw std::length_error("CPU working KV request exceeds its page limit");
    }
    if (needed_pages <= current_pages) {
        return;
    }
    block_table_.resize(needed_pages);
    try {
        pool_->acquire(std::span(block_table_).subspan(current_pages), !reserved_credits_);
    } catch (...) {
        block_table_.resize(current_pages);
        throw;
    }
}

void PagedKVCache::append(std::size_t            layer,
                          std::size_t            start_position,
                          std::span<const float> keys,
                          std::span<const float> values) {
    auto &     written     = layer_token_counts_.at(layer);
    const auto row_width   = pool_->row_width();
    const auto token_count = keys.size() / row_width;
    if (start_position != written || keys.empty() || keys.size() != values.size() || keys.size() % row_width != 0 ||
        token_count > std::numeric_limits<std::size_t>::max() - written ||
        pool_->pages_for(written + token_count) > block_table_.size()) {
        throw std::invalid_argument("CPU KV append must write complete rows into the reserved tail");
    }

    const auto page_tokens = pool_->page_tokens();
    const auto page_width  = page_tokens * row_width;
    auto       position    = start_position;
    while (!keys.empty()) {
        const auto page_offset = position % page_tokens;
        const auto count       = std::min(page_tokens - page_offset, keys.size() / row_width);
        const auto page        = pool_->layer_storage(block_table_[position / page_tokens], layer);
        const auto first       = page_offset * row_width;
        const auto size        = count * row_width;
        std::ranges::copy(keys.first(size), page.subspan(first, size).begin());
        std::ranges::copy(values.first(size), page.subspan(page_width + first, size).begin());
        keys   = keys.subspan(size);
        values = values.subspan(size);
        position += count;
    }
    written = position;
}

KVRows PagedKVCache::read(std::size_t layer, std::size_t start_position, std::size_t max_tokens) const {
    const auto written = token_count(layer);
    if (start_position >= written) {
        throw std::out_of_range("Cannot read CPU KV outside the written rows");
    }

    const auto page_tokens = pool_->page_tokens();
    const auto row_width   = pool_->row_width();
    const auto page_offset = start_position % page_tokens;
    const auto count       = std::min({ max_tokens, written - start_position, page_tokens - page_offset });
    const auto page        = pool_->layer_storage(block_table_[start_position / page_tokens], layer);
    const auto first       = page_offset * row_width;
    const auto size        = count * row_width;
    return { page.subspan(first, size), page.subspan((page_tokens * row_width) + first, size) };
}

std::size_t PagedKVCache::token_count(std::size_t layer) const {
    return layer_token_counts_.at(layer);
}

void PagedKVCache::truncate(std::size_t token_count) noexcept {
    for (auto & written : layer_token_counts_) {
        written = std::min(written, token_count);
    }
    const auto keep_pages = pool_->pages_for(token_count);
    if (keep_pages < block_table_.size()) {
        const auto returned = std::span(block_table_).subspan(keep_pages);
        pool_->release(returned, reserved_credits_ ? 0 : returned.size());
        block_table_.erase(block_table_.begin() + static_cast<std::ptrdiff_t>(keep_pages), block_table_.end());
    }
}

}  // namespace duckinfer::model::cpu
