#include "engine/kv_cache/kv_cache_manager.hpp"

#include "model/cacheable_decoder_request.hpp"

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <utility>

namespace duckinfer {
namespace {

std::size_t combine_hash(std::size_t seed, std::size_t value) {
    return seed ^ (value + 0x9e3779b9U + (seed << 6U) + (seed >> 2U));
}

}  // namespace

KVCacheManager::KVCacheManager(std::size_t max_resident_bytes) : max_resident_bytes_(max_resident_bytes) {}

std::size_t KVCacheManager::PrefixLease::token_count() const {
    return blocks_.size() * BLOCK_TOKENS;
}

std::span<const KVCacheManager::PinnedBlock> KVCacheManager::PrefixLease::blocks() const {
    return blocks_;
}

std::size_t KVCacheManager::PrefixHash::operator()(const PrefixKey & key) const noexcept {
    std::size_t seed = 0;
    if (key.parent) {
        seed = combine_hash(key.parent->block_id, std::hash<std::uint64_t>{}(key.parent->generation));
    }
    for (const auto token : key.tokens) {
        seed = combine_hash(seed, std::hash<std::uint32_t>{}(token));
    }
    return seed;
}

KVCacheManager::PrefixKey KVCacheManager::make_key(std::optional<BlockHandle>     parent,
                                                   std::span<const std::uint32_t> tokens) {
    assert(tokens.size() == BLOCK_TOKENS);
    PrefixKey key{ parent, {} };
    std::ranges::copy(tokens, key.tokens.begin());
    return key;
}

KVCacheManager::Slot * KVCacheManager::resolve(BlockHandle handle) {
    if (handle.block_id >= slots_.size()) {
        return nullptr;
    }
    auto & slot = slots_[handle.block_id];
    return slot.block && slot.generation == handle.generation ? &slot : nullptr;
}

std::optional<KVCacheManager::PinnedBlock> KVCacheManager::find(const PrefixKey & key) {
    const auto entry = prefix_index_.find(key);
    if (entry == prefix_index_.end()) {
        return std::nullopt;
    }
    auto * slot = resolve(entry->second);
    if (slot == nullptr) {
        return std::nullopt;
    }
    slot->last_use = ++use_clock_;
    return PinnedBlock{ entry->second, slot->block };
}

KVCacheManager::PrefixLease KVCacheManager::acquire_prefix(std::span<const std::uint32_t> prompt,
                                                           std::size_t                    max_reuse_tokens) {
    PrefixLease                lease;
    std::optional<BlockHandle> parent;
    const auto                 block_count = std::min(prompt.size(), max_reuse_tokens) / BLOCK_TOKENS;
    for (std::size_t index = 0; index < block_count; ++index) {
        const auto key   = make_key(parent, prompt.subspan(index * BLOCK_TOKENS, BLOCK_TOKENS));
        auto       block = find(key);
        if (!block) {
            break;
        }
        parent = block->handle;
        lease.blocks_.push_back(std::move(*block));
    }
    return lease;
}

void KVCacheManager::publish_prefill(std::span<const std::uint32_t> prompt, const CopyBlock & copy_block) {
    if (max_resident_bytes_ == 0) {
        return;
    }

    // Keep the current chain pinned while admitting its next block.
    PrefixLease                prefix;
    std::optional<BlockHandle> parent;
    const auto                 block_count = prompt.size() / BLOCK_TOKENS;
    for (std::size_t index = 0; index < block_count; ++index) {
        const auto position = index * BLOCK_TOKENS;
        const auto key      = make_key(parent, prompt.subspan(position, BLOCK_TOKENS));
        auto       block    = find(key);
        if (!block) {
            block = insert(key, copy_block(position));
        }
        if (!block) {
            break;
        }
        parent = block->handle;
        prefix.blocks_.push_back(std::move(*block));
    }
}

void KVCacheManager::log_memory(std::FILE *         output,
                                const std::string & request_id,
                                const DecodeToken & decode_token) const {
    std::fprintf(output,
                 "INFO: KV cache memory request_id=%s resident_blocks=%zu resident_bytes=%zu budget_bytes=%zu "
                 "block_tokens=%zu\n",
                 request_id.c_str(), prefix_index_.size(), resident_bytes_, max_resident_bytes_, BLOCK_TOKENS);
    for (std::size_t index = 0; index < slots_.size(); ++index) {
        const auto & slot = slots_[index];
        if (!slot.block) {
            continue;
        }
        if (const auto & parent = slot.key.parent) {
            std::fprintf(output,
                         "INFO: KV cache block request_id=%s handle=%zu:%" PRIu64 " parent=%zu:%" PRIu64
                         " tokens=%zu bytes=%zu\n",
                         request_id.c_str(), index, slot.generation, parent->block_id, parent->generation, BLOCK_TOKENS,
                         slot.bytes);
        } else {
            std::fprintf(output,
                         "INFO: KV cache block request_id=%s handle=%zu:%" PRIu64 " parent=none tokens=%zu bytes=%zu\n",
                         request_id.c_str(), index, slot.generation, BLOCK_TOKENS, slot.bytes);
        }

        const auto preview = slot.block->preview_first_layer();
        const auto handle  = std::to_string(index) + ':' + std::to_string(slot.generation);
        for (std::size_t offset = 0; offset < BLOCK_TOKENS; ++offset) {
            const auto                   token_id = slot.key.tokens[offset];
            const auto                   piece    = decode_token(token_id);
            const auto                   start    = offset * preview.components;
            const nlohmann::ordered_json row{
                { "request_id", request_id },
                { "handle", handle },
                { "offset", offset },
                { "token_id", token_id },
                { "piece", piece ? nlohmann::ordered_json(*piece) : nlohmann::ordered_json(nullptr) },
                { "layer", 0 },
                { "key", std::span(preview.keys).subspan(start, preview.components) },
                { "value", std::span(preview.values).subspan(start, preview.components) },
            };
            const auto line = row.dump(-1, ' ', true, nlohmann::json::error_handler_t::replace);
            std::fprintf(output, "INFO: KV cache token %s\n", line.c_str());
        }
    }
    std::fflush(output);
}

std::optional<KVCacheManager::PinnedBlock> KVCacheManager::insert(const PrefixKey &                          key,
                                                                  std::unique_ptr<const model::KVCacheBlock> block) {
    const auto bytes = block ? block->size_bytes() : 0;
    if (bytes == 0 || bytes > max_resident_bytes_) {
        return std::nullopt;
    }
    while (bytes > max_resident_bytes_ - resident_bytes_) {
        if (!evict_leaf()) {
            return std::nullopt;
        }
    }

    std::shared_ptr<const model::KVCacheBlock> payload(std::move(block));
    const auto                                 block_id = vacant_slot();
    auto &                                     slot     = slots_[block_id];
    const BlockHandle                          handle{ block_id, slot.generation + 1 };
    prefix_index_.emplace(key, handle);
    slot = Slot{
        .generation = handle.generation,
        .key        = key,
        .block      = std::move(payload),
        .bytes      = bytes,
        .last_use   = ++use_clock_,
    };
    if (key.parent) {
        auto * parent = resolve(*key.parent);
        assert(parent != nullptr);
        ++parent->children;
    }
    resident_bytes_ += bytes;
    return PinnedBlock{ handle, slot.block };
}

bool KVCacheManager::evict_leaf() {
    Slot * oldest = nullptr;
    for (auto & slot : slots_) {
        if (slot.block && slot.children == 0 && slot.block.use_count() == 1 &&
            (oldest == nullptr || slot.last_use < oldest->last_use)) {
            oldest = &slot;
        }
    }
    if (oldest == nullptr) {
        return false;
    }

    const auto & key = oldest->key;
    if (key.parent) {
        auto * parent = resolve(*key.parent);
        assert(parent != nullptr && parent->children > 0);
        --parent->children;
    }
    prefix_index_.erase(key);
    resident_bytes_ -= oldest->bytes;
    *oldest = Slot{ .generation = oldest->generation };
    return true;
}

std::size_t KVCacheManager::vacant_slot() {
    for (std::size_t index = 0; index < slots_.size(); ++index) {
        const auto & slot = slots_[index];
        if (!slot.block && slot.generation != std::numeric_limits<std::uint64_t>::max()) {
            return index;
        }
    }
    slots_.emplace_back();
    return slots_.size() - 1;
}

}  // namespace duckinfer
