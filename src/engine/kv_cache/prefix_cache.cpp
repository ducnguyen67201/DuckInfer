#include "engine/kv_cache/prefix_cache.hpp"

#include "engine/kv_cache/kv_block_manager.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>

namespace duckinfer {

std::size_t PrefixCache::Hash::operator()(const Key & key) const noexcept {
    auto seed = std::hash<Entry *>{}(key.parent);
    for (const auto token : key.tokens) {
        seed ^= std::hash<std::uint32_t>{}(token) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
    }
    return seed;
}

PrefixCache::Key PrefixCache::make_key(Entry * parent, Tokens tokens) {
    Key key{ parent, {} };
    std::ranges::copy(tokens, key.tokens.begin());
    return key;
}

PrefixCache::Entry * PrefixCache::find(Entry * parent, Tokens tokens) {
    const auto it = index_.find(make_key(parent, tokens));
    if (it == index_.end()) {
        return nullptr;
    }
    it->second.last_use = ++use_clock_;
    return &it->second;
}

PrefixCache::Entry * PrefixCache::insert(Entry * parent, Tokens tokens, KVBlockHandle block) {
    const auto [it, inserted] =
        index_.try_emplace(make_key(parent, tokens), Entry{ block, 0, ++use_clock_ });
    if (!inserted) {
        throw std::logic_error("Duplicate KV prefix entry");
    }
    if (parent != nullptr) {
        ++parent->children;
    }
    return &it->second;
}

std::optional<KVBlockHandle> PrefixCache::evict_leaf(const std::function<bool(KVBlockHandle)> & idle
) {
    auto oldest = index_.end();
    for (auto it = index_.begin(); it != index_.end(); ++it) {
        const auto & entry = it->second;
        if (entry.children == 0 && idle(entry.block) &&
            (oldest == index_.end() || entry.last_use < oldest->second.last_use)) {
            oldest = it;
        }
    }
    if (oldest == index_.end()) {
        return std::nullopt;
    }
    if (auto * parent = oldest->first.parent) {
        assert(parent->children > 0);
        --parent->children;
    }
    const auto block = oldest->second.block;
    index_.erase(oldest);
    return block;
}

}  // namespace duckinfer
