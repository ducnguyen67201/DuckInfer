#ifndef DUCKINFER_MODEL_CACHEABLE_DECODER_REQUEST_HPP
#define DUCKINFER_MODEL_CACHEABLE_DECODER_REQUEST_HPP

#include "model/decoder_model.hpp"

#include <cstddef>
#include <memory>

namespace duckinfer::model {

// An immutable snapshot owned by its decoder backend.
class KVCacheBlock {
  public:
    virtual ~KVCacheBlock()                = default;
    virtual std::size_t size_bytes() const = 0;
};

class CacheableDecoderRequest : public DecoderRequest {
  public:
    // The snapshot must remain valid after the producing request is destroyed.
    virtual std::unique_ptr<const KVCacheBlock> copy_kv_block(std::size_t start_position,
                                                              std::size_t token_count) const = 0;
    // Retry a full prefill after a partial restore, keeping the original working KV reservation.
    virtual void                                discard_restored_prefix() noexcept           = 0;
    // Append a snapshot from the same decoder at the current request position.
    virtual void restore_kv_block(const KVCacheBlock & block, std::size_t token_count)       = 0;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_CACHEABLE_DECODER_REQUEST_HPP
