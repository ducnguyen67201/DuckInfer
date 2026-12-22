#ifndef DUCKINFER_MODEL_TENSOR_INDEX_HPP
#define DUCKINFER_MODEL_TENSOR_INDEX_HPP

#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace duckinfer::model {

// A tensor's validated byte range, relative to the start of its shard file.
struct IndexedTensor {
    std::string              shard;
    TensorDType              dtype;
    std::vector<std::size_t> shape;
    std::size_t              file_offset;
    std::size_t              length;
};

// Owns metadata only. Offsets are absolute within the named component-local shard.
struct TensorIndex {
    std::map<std::string, IndexedTensor, std::less<>> tensors;
    std::size_t                                       shard_count = 0;
    std::optional<std::uint64_t>                      declared_bytes;
    std::uint64_t                                     weight_bytes             = 0;
    std::size_t                                       metadata_bytes_requested = 0;
    std::size_t                                       payload_bytes_requested  = 0;
    // A standalone file has a validated header but no external weight map.
    bool                                              weight_map_checked       = false;
};

// Index one model or diffusion_pytorch_model SafeTensors file or its sharded index.
// Reject ambiguous layouts and validate every referenced header without reading payloads.
TensorIndex read_tensor_index(const std::filesystem::path & component_directory);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_TENSOR_INDEX_HPP
