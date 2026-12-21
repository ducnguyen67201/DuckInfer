#ifndef DUCKINFER_MODEL_SAFETENSORS_HEADER_HPP
#define DUCKINFER_MODEL_SAFETENSORS_HEADER_HPP

#include "safetensors.hpp"
#include "tensor_index.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model::detail {

// SafeTensors stores offsets relative to the payload. Both loaders validate them before use.
struct TensorRange {
    TensorView  tensor;
    std::size_t begin;
    std::size_t end;
};

struct Header {
    std::vector<TensorRange> ranges;
    std::size_t              payload_offset;
    std::size_t              payload_size;
};

// Count bytes requested through the reader, excluding filesystem read-ahead.
struct ReadCounts {
    std::size_t metadata = 0;
    std::size_t payload  = 0;
};

constexpr std::size_t MAX_DOCUMENT_BYTES     = 4U << 20U;
constexpr std::size_t MAX_COMPONENT_METADATA = 16U << 20U;
constexpr std::size_t MAX_NAME_BYTES         = 1024;

// These operations share a component-wide metadata budget and never request tensor values.
nlohmann::json read_weight_map_file(const std::filesystem::path & path, ReadCounts & counts);
Header
read_shard_header(std::ifstream & file, const std::filesystem::path & path, ReadCounts & counts);

// Hand off each validated stream to the store. Metadata-only callers close it immediately.
using KeepShard = std::function<void(const std::string &, std::ifstream &&, std::size_t)>;
TensorIndex index_component(
    const std::filesystem::path & directory,
    const KeepShard &             keep,
    std::string_view              retain_shard_for = {}
);

}  // namespace duckinfer::model::detail

#endif  // DUCKINFER_MODEL_SAFETENSORS_HEADER_HPP
