#include "weight_store.hpp"

#include "safetensors.hpp"
#include "safetensors_header.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::model {
namespace {

constexpr std::size_t READ_CHUNK_BYTES = 1U << 20U;
static_assert(std::in_range<std::streamsize>(READ_CHUNK_BYTES));

void check_cancelled(const std::stop_token & stop) {
    if (stop.stop_requested()) {
        throw std::runtime_error("Tensor read cancelled");
    }
}

}  // namespace

// Finish construction and charge the reservation before attempting a payload allocation.
// Every subsequent failure unwinds through this same owner.
struct WeightLease::Payload {
    Payload(std::shared_ptr<std::size_t> counter, std::size_t length) :
        live(std::move(counter)),
        size(length) {
        *live += size;
    }

    Payload(const Payload &)             = delete;
    Payload & operator=(const Payload &) = delete;

    ~Payload() {
        bytes.reset();
        *live -= size;
    }

    std::shared_ptr<std::size_t> live;
    std::size_t                  size;
    std::unique_ptr<std::byte[]> bytes;
    TensorView                   tensor{};
};

WeightLease::WeightLease(std::unique_ptr<Payload> payload) : payload_(std::move(payload)) {}

WeightLease::WeightLease(WeightLease &&) noexcept             = default;
WeightLease & WeightLease::operator=(WeightLease &&) noexcept = default;
WeightLease::~WeightLease()                                   = default;

const TensorView & WeightLease::view() const & {
    if (!payload_) {
        throw std::logic_error("Empty weight lease");
    }
    return payload_->tensor;
}

WeightStore WeightStore::open(
    const std::filesystem::path & component,
    std::size_t                   byte_limit,
    std::string_view              retain_shard_for
) {
    WeightStore store(byte_limit);
    store.index_ = detail::index_component(
        component,
        [&](const std::string & name, std::ifstream && file, std::size_t size) {
            store.shards_.emplace(name, Shard{ std::move(file), size });
        },
        retain_shard_for
    );
    return store;
}

WeightLease WeightStore::acquire(std::string_view name, const std::stop_token & stop) {
    check_cancelled(stop);
    if (shards_.empty()) {
        throw std::runtime_error("Weight store is closed");
    }
    const auto it = index_.tensors.find(name);
    if (it == index_.tensors.end()) {
        throw std::runtime_error("Unknown tensor '" + std::string(name) + "'");
    }
    const auto & entry  = it->second;
    const auto   length = entry.length;
    const auto   label  = entry.shard + ": tensor '" + it->first + "'";
    if (length > limit_ - live_bytes()) {
        throw std::runtime_error(
            label + " requires " + std::to_string(length) + " bytes, limit " +
            std::to_string(limit_) + " bytes, in use " + std::to_string(live_bytes()) + " bytes"
        );
    }
    if (length > std::numeric_limits<std::size_t>::max() - requested_) {
        throw std::runtime_error(label + ": unsupported read size");
    }

    const auto found = shards_.find(entry.shard);
    if (found == shards_.end()) {
        throw std::runtime_error(label + ": shard is outside the selected read");
    }
    auto &     shard        = found->second;
    auto &     file         = shard.file;
    const auto check_length = [&] {
        file.seekg(0, std::ios::end);
        if (!file || file.tellg() != static_cast<std::streamoff>(shard.size)) {
            throw std::runtime_error(label + ": shard length changed");
        }
    };
    file.clear();
    check_length();
    // Both offsets were validated against tellg() on this exact stream during indexing.
    if (!file.seekg(static_cast<std::streamoff>(entry.file_offset))) {
        throw std::runtime_error(label + ": seek failed");
    }

    auto payload = std::make_unique<WeightLease::Payload>(live_, length);
    peak_        = std::max(peak_, live_bytes());
    if (length != 0) {
        payload->bytes     = std::make_unique_for_overwrite<std::byte[]>(length);
        std::size_t offset = 0;
        while (offset < length) {
            check_cancelled(stop);
            const auto count = std::min(READ_CHUNK_BYTES, length - offset);
            requested_ += count;
            // std::istream::read predates std::byte and takes char*, so cast only the buffer pointer.
            auto * destination = reinterpret_cast<char *>(payload->bytes.get() + offset);
            if (!file.read(destination, static_cast<std::streamsize>(count))) {
                throw std::runtime_error(label + ": short read");
            }
            offset += count;
        }
        // A small read can succeed from a stream buffer even after the file was truncated.
        check_length();
    }
    check_cancelled(stop);
    payload->tensor = { it->first, entry.shape, entry.dtype, { payload->bytes.get(), length } };
    return WeightLease(std::move(payload));
}

}  // namespace duckinfer::model
