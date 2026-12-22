#ifndef DUCKINFER_MODEL_WEIGHT_STORE_HPP
#define DUCKINFER_MODEL_WEIGHT_STORE_HPP

#include "safetensors.hpp"
#include "tensor_index.hpp"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stop_token>
#include <string>
#include <string_view>

namespace duckinfer::model {

// A move-only lease owns the tensor bytes and their reservation, even if the store closes.
class WeightLease {
  public:
    WeightLease(WeightLease &&) noexcept;
    WeightLease & operator=(WeightLease &&) noexcept;
    WeightLease(const WeightLease &)             = delete;
    WeightLease & operator=(const WeightLease &) = delete;
    ~WeightLease();

    // The returned view borrows the payload until its owning lease is released.
    const TensorView & view() const &;
    const TensorView & view() const && = delete;

  private:
    friend class WeightStore;
    struct Payload;
    explicit WeightLease(std::unique_ptr<Payload> payload);
    std::unique_ptr<Payload> payload_;
};

// Synchronous access to one immutable component. Use the store and its leases on one thread.
// Only tensor payloads count against the limit. The index and OS file cache are separate.
class WeightStore {
  public:
    // For a single lookup, retain only its shard while still checking the entire index.
    static WeightStore open(
        const std::filesystem::path & component,
        std::size_t                   byte_limit,
        std::string_view              retain_shard_for = {}
    );

    WeightStore(WeightStore &&) noexcept             = default;
    WeightStore & operator=(WeightStore &&) noexcept = default;
    WeightStore(const WeightStore &)                 = delete;
    WeightStore & operator=(const WeightStore &)     = delete;

    const TensorIndex & index() const { return index_; }

    std::size_t live_bytes() const { return live_ ? *live_ : 0; }

    std::size_t peak_bytes() const { return peak_; }

    std::size_t payload_bytes_requested() const { return requested_; }

    // Check cancellation between bounded reads. Existing leases remain valid until released.
    WeightLease acquire(std::string_view name, const std::stop_token & stop = {});

    // Stop further reads and release file handles. Leases, metadata and counters survive.
    void close() noexcept { shards_.clear(); }

  private:
    explicit WeightStore(std::size_t byte_limit) : limit_(byte_limit) {}

    struct Shard {
        std::ifstream file;
        std::size_t   size;
    };

    TensorIndex                  index_;
    std::map<std::string, Shard> shards_;
    std::size_t                  limit_;
    std::shared_ptr<std::size_t> live_      = std::make_shared<std::size_t>(0);
    std::size_t                  peak_      = 0;
    std::size_t                  requested_ = 0;
};

}  // namespace duckinfer::model
#endif  // DUCKINFER_MODEL_WEIGHT_STORE_HPP
