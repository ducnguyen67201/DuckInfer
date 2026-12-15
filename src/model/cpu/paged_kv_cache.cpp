#include "model/cpu/paged_kv_cache.hpp"

#include "engine/kv_cache/kv_block_manager.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

namespace duckinfer::model::cpu {
namespace {

std::size_t cpu_page_bytes(std::size_t layers, std::size_t width, std::size_t tokens, std::size_t max_pages) {
    if (layers == 0 || width == 0 || tokens == 0 || max_pages == 0) {
        throw std::invalid_argument("CPU KV pool dimensions and capacity must be positive");
    }
    constexpr auto MAX_ROWS = std::numeric_limits<std::size_t>::max() / (2 * sizeof(float));
    if (tokens > MAX_ROWS / layers || width > MAX_ROWS / (layers * tokens)) {
        throw std::length_error("CPU KV page size exceeds the addressable range");
    }
    return 2 * layers * tokens * width * sizeof(float);
}

CpuPageStore & cpu_store(const std::unique_ptr<KVBlockLease> & blocks) {
    auto * store = blocks ? dynamic_cast<CpuPageStore *>(&blocks->store()) : nullptr;
    if (store == nullptr) {
        throw std::invalid_argument("CPU paged KV request requires a CPU block lease");
    }
    return *store;
}

}  // namespace

CpuPageStore::CpuPageStore(std::size_t layer_count,
                           std::size_t row_width,
                           std::size_t page_tokens,
                           std::size_t max_pages) :
    KVPageStore(page_tokens, max_pages, cpu_page_bytes(layer_count, row_width, page_tokens, max_pages), "CPU"),
    layer_count_(layer_count),
    row_width_(row_width),
    pages_(max_pages) {}

void CpuPageStore::bind(KVBlockHandle block) {
    auto & page = pages_.at(block.id);
    if (page.binding) {
        throw std::logic_error("CPU KV page is already bound");
    }
    if (!page.data) {
        page.data = std::make_unique_for_overwrite<float[]>(page_bytes() / sizeof(float));
        ++allocated_pages_;
    }
    page.binding = block;
}

void CpuPageStore::unbind(KVBlockHandle block) noexcept {
    if (block.id < pages_.size() && pages_[block.id].binding == block) {
        pages_[block.id].binding.reset();
    }
}

std::span<float> CpuPageStore::layer_storage(KVBlockHandle block, std::size_t layer) {
    const auto & page = pages_.at(block.id);
    if (page.binding != block) {
        throw std::logic_error("Stale CPU KV block handle");
    }
    const auto layer_floats = 2 * page_tokens() * row_width_;
    return { page.data.get() + (layer * layer_floats), layer_floats };
}

PagedKVCache::PagedKVCache(std::unique_ptr<KVBlockLease> blocks) :
    blocks_(std::move(blocks)),
    store_(cpu_store(blocks_)),
    layer_token_counts_(store_.layer_count(), blocks_->shared_tokens()) {}

void PagedKVCache::reserve(std::size_t total_token_count) {
    blocks_->reserve(total_token_count);
}

void PagedKVCache::append(std::size_t            layer,
                          std::size_t            start_position,
                          std::span<const float> keys,
                          std::span<const float> values) {
    auto &     written     = layer_token_counts_.at(layer);
    const auto row_width   = store_.row_width();
    const auto token_count = keys.size() / row_width;
    const auto page_tokens = store_.page_tokens();
    const auto table       = block_table();
    if (start_position < shared_tokens() || start_position != written || keys.empty() || keys.size() != values.size() ||
        keys.size() % row_width != 0 || token_count > std::numeric_limits<std::size_t>::max() - written ||
        (written + token_count - 1) / page_tokens >= table.size()) {
        throw std::invalid_argument("CPU KV append must write complete rows into the reserved tail");
    }

    const auto page_width = page_tokens * row_width;
    auto       position   = start_position;
    while (!keys.empty()) {
        const auto page_offset = position % page_tokens;
        const auto count       = std::min(page_tokens - page_offset, keys.size() / row_width);
        const auto page        = store_.layer_storage(table[position / page_tokens], layer);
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
    const auto written     = token_count(layer);
    const auto page_tokens = store_.page_tokens();
    const auto block_index = start_position / page_tokens;
    const auto table       = block_table();
    if (start_position >= written || block_index >= table.size()) {
        throw std::out_of_range("Cannot read CPU KV outside the written rows");
    }

    const auto row_width   = store_.row_width();
    const auto page_offset = start_position % page_tokens;
    const auto count       = std::min({ max_tokens, written - start_position, page_tokens - page_offset });
    const auto page        = store_.layer_storage(table[block_index], layer);
    const auto first       = page_offset * row_width;
    const auto size        = count * row_width;
    return { page.subspan(first, size), page.subspan((page_tokens * row_width) + first, size) };
}

std::size_t PagedKVCache::token_count(std::size_t layer) const {
    return layer_token_counts_.at(layer);
}

void PagedKVCache::truncate(std::size_t token_count) noexcept {
    token_count = std::max(token_count, shared_tokens());
    for (auto & written : layer_token_counts_) {
        written = std::min(written, token_count);
    }
    blocks_->truncate(token_count);
}

}  // namespace duckinfer::model::cpu
