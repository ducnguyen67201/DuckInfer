#include "safetensors.hpp"

#include "safetensors_header.hpp"
#include "storage/filesystem.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckinfer::model {
namespace {

using Json = nlohmann::json;

constexpr std::size_t   HEADER_PREFIX_BYTES = 8;
constexpr std::uint64_t MAX_HEADER_BYTES    = 100'000'000;

using detail::TensorRange;

[[noreturn]] void fail(const std::filesystem::path & path, std::string_view reason) {
    throw std::runtime_error(
        "SafeTensors file '" + storage::path_to_utf8(path) + "': " + std::string(reason)
    );
}

[[noreturn]] void fail_tensor(
    const std::filesystem::path & path,
    std::string_view              tensor_name,
    std::string_view              reason
) {
    std::string message = "Tensor '";
    message.append(tensor_name).append("': ").append(reason);
    fail(path, message);
}

void read_exact(
    std::ifstream &               file,
    std::span<char>               buffer,
    const std::filesystem::path & path,
    std::string_view              part,
    std::size_t &                 requested
) {
    if (!std::in_range<std::streamsize>(buffer.size())) {
        fail(path, "Unsupported size for " + std::string(part));
    }
    requested += buffer.size();
    if (!buffer.empty() && !file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()))) {
        fail(path, "Could not read " + std::string(part));
    }
}

std::size_t read_header_size(
    std::ifstream &               file,
    std::size_t                   file_size,
    const std::filesystem::path & path,
    detail::ReadCounts &          counts
) {
    std::array<char, HEADER_PREFIX_BYTES> prefix{};
    read_exact(file, prefix, path, "the header length", counts.metadata);

    std::uint64_t header_size = 0;
    for (const auto byte : std::views::reverse(prefix)) {
        header_size = (header_size << 8U) | static_cast<unsigned char>(byte);
    }
    if (header_size == 0 || header_size > MAX_HEADER_BYTES ||
        header_size > file_size - HEADER_PREFIX_BYTES) {
        fail(path, "Invalid header length");
    }
    return static_cast<std::size_t>(header_size);
}

Json parse_header(std::string_view text, const std::filesystem::path & path, bool indexed) {
    std::size_t events = 0;
    if (text.empty() || text.front() != '{' || text.find('\0') != std::string_view::npos) {
        fail(path, "Expected a UTF-8 JSON object in the header");
    }

    std::vector<std::unordered_set<std::string>> object_keys;
    const auto check_keys = [&](int depth, Json::parse_event_t event, const Json & value) {
        if (indexed && ++events > 500'000) {
            fail(path, "Metadata event limit exceeded");
        }
        if (depth > 3) {
            fail(path, "Header contains unexpected nesting");
        }
        using Event = Json::parse_event_t;
        if (event == Event::object_start) {
            object_keys.emplace_back();
        } else if (event == Event::object_end) {
            object_keys.pop_back();
        } else if (event == Event::key) {
            const auto & key = value.get_ref<const std::string &>();
            if (indexed && key.size() > detail::MAX_NAME_BYTES) {
                fail(path, "Metadata key too long");
            }
            if (!object_keys.back().insert(key).second) {
                fail(path, "Duplicate header key '" + key + "'");
            }
        }
        return true;
    };
    auto header = Json::parse(text, check_keys, false);
    if (!header.is_object()) {
        fail(path, "Invalid JSON header");
    }
    return header;
}

std::size_t read_tensor_size(
    const Json &                  value,
    std::string_view              field,
    std::string_view              tensor_name,
    const std::filesystem::path & path
) {
    if (!value.is_number_unsigned() || !std::in_range<std::size_t>(value.get<std::uint64_t>())) {
        fail_tensor(path, tensor_name, "Expected a nonnegative integer for " + std::string(field));
    }
    return value.get<std::size_t>();
}

TensorDType read_dtype(
    std::string_view              dtype_name,
    std::string_view              tensor_name,
    const std::filesystem::path & path
) {
    constexpr std::array SUPPORTED_DTYPES{ TensorDType::BF16,
                                           TensorDType::FP16,
                                           TensorDType::FP32 };
    for (const auto dtype : SUPPORTED_DTYPES) {
        if (dtype_name == safetensors_dtype_name(dtype)) {
            return dtype;
        }
    }
    fail_tensor(path, tensor_name, "Unsupported dtype '" + std::string(dtype_name) + "'");
}

TensorRange
read_tensor(std::string_view name, const Json & entry, const std::filesystem::path & path) {
    if (!entry.is_object()) {
        fail_tensor(path, name, "Expected a JSON object");
    }

    const auto dtype_field = entry.find("dtype");
    const auto shape       = entry.find("shape");
    const auto offsets     = entry.find("data_offsets");
    if (dtype_field == entry.end() || !dtype_field->is_string() || shape == entry.end() ||
        !shape->is_array() || offsets == entry.end() || !offsets->is_array() ||
        offsets->size() != 2) {
        fail_tensor(path, name, "Invalid dtype, shape, or data offsets");
    }

    const auto dtype          = read_dtype(dtype_field->get_ref<const std::string &>(), name, path);
    auto       expected_bytes = tensor_element_size(dtype);

    std::vector<std::size_t> dimensions;
    dimensions.reserve(shape->size());
    bool empty = false;
    for (const auto & dimension : *shape) {
        const auto extent = read_tensor_size(dimension, "a shape dimension", name, path);
        if (extent != 0 && expected_bytes > std::numeric_limits<std::size_t>::max() / extent) {
            fail_tensor(path, name, "Shape byte count overflows");
        }
        expected_bytes *= extent == 0 ? 1 : extent;
        empty = empty || extent == 0;
        dimensions.push_back(extent);
    }

    const auto begin = read_tensor_size((*offsets)[0], "the start offset", name, path);
    const auto end   = read_tensor_size((*offsets)[1], "the end offset", name, path);
    if (end < begin || end - begin != (empty ? 0 : expected_bytes)) {
        fail_tensor(path, name, "Data offsets do not match the shape and dtype");
    }
    return TensorRange{
        .tensor = TensorView{ std::string(name), std::move(dimensions), dtype, {} },
        .begin  = begin,
        .end    = end,
    };
}

std::vector<TensorRange>
read_ranges(const Json & header, std::size_t data_size, const std::filesystem::path & path) {
    std::vector<TensorRange> ranges;
    ranges.reserve(header.size());
    for (const auto & [name, entry] : header.items()) {
        if (name == "__metadata__") {
            if (!entry.is_object() || !std::ranges::all_of(entry, [](const Json & value) {
                    return value.is_string();
                })) {
                fail(path, "Expected string values in __metadata__");
            }
            continue;
        }
        ranges.push_back(read_tensor(name, entry, path));
    }

    std::ranges::sort(ranges, [](const TensorRange & left, const TensorRange & right) {
        return left.begin == right.begin ? left.end < right.end : left.begin < right.begin;
    });
    std::size_t next_offset = 0;
    for (const auto & range : ranges) {
        if (range.begin != next_offset || range.end > data_size) {
            fail_tensor(path, range.tensor.name, "Invalid data range");
        }
        next_offset = range.end;
    }
    if (next_offset != data_size) {
        fail(path, "Tensor ranges do not cover the weight data");
    }
    return ranges;
}

float fp16_value(std::uint32_t bits) {
    const auto sign     = (bits & 0x8000U) << 16U;
    const auto exponent = (bits >> 10U) & 0x1fU;
    const auto fraction = bits & 0x3ffU;
    if (exponent == 0) {
        const auto value = std::ldexp(static_cast<float>(fraction), -24);
        return sign == 0U ? value : -value;
    }
    if (exponent == 0x1fU) {
        return std::bit_cast<float>(sign | 0x7f800000U | (fraction << 13U));
    }

    // The FP32 exponent bias is 127, and the FP16 bias is 15.
    return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) | (fraction << 13U));
}

}  // namespace

std::size_t tensor_element_size(TensorDType dtype) {
    switch (dtype) {
        case TensorDType::BF16:
        case TensorDType::FP16:
            return 2;
        case TensorDType::FP32:
            return 4;
    }
    throw std::logic_error("Unsupported tensor dtype");
}

std::string_view safetensors_dtype_name(TensorDType dtype) {
    switch (dtype) {
        case TensorDType::BF16:
            return "BF16";
        case TensorDType::FP16:
            return "F16";
        case TensorDType::FP32:
            return "F32";
    }
    throw std::logic_error("Unsupported tensor dtype");
}

float tensor_value(const TensorView & tensor, std::size_t index) {
    const auto element_size = tensor_element_size(tensor.dtype);
    if (index >= tensor.bytes.size() / element_size) {
        throw std::out_of_range(
            "Element index " + std::to_string(index) + " is out of range for tensor '" +
            tensor.name + "'"
        );
    }

    const auto    bytes = tensor.bytes.subspan(index * element_size, element_size);
    std::uint32_t bits  = 0;
    for (const auto byte : std::views::reverse(bytes)) {
        bits = (bits << 8U) | std::to_integer<std::uint32_t>(byte);
    }
    switch (tensor.dtype) {
        case TensorDType::BF16:
            // BF16 stores the upper 16 bits of the corresponding IEEE 754 float.
            return std::bit_cast<float>(bits << 16U);
        case TensorDType::FP16:
            return fp16_value(bits);
        case TensorDType::FP32:
            return std::bit_cast<float>(bits);
    }
    throw std::logic_error("Unsupported tensor dtype");
}

namespace {
detail::Header read_header(
    std::ifstream &               file,
    const std::filesystem::path & path,
    detail::ReadCounts &          counts,
    bool                          indexed
) {
    if (!file) {
        fail(path, "Could not open the file");
    }
    const auto file_end = static_cast<std::streamoff>(file.tellg());
    if (!std::in_range<std::size_t>(file_end) ||
        static_cast<std::size_t>(file_end) < HEADER_PREFIX_BYTES) {
        fail(path, "Invalid file length");
    }
    const auto file_size = static_cast<std::size_t>(file_end);
    file.seekg(0);

    if (indexed && counts.metadata > detail::MAX_COMPONENT_METADATA - HEADER_PREFIX_BYTES) {
        fail(path, "Shard metadata limit exceeded");
    }
    const auto header_size = read_header_size(file, file_size, path, counts);
    if (indexed && (header_size > detail::MAX_DOCUMENT_BYTES ||
                    counts.metadata > detail::MAX_COMPONENT_METADATA - header_size)) {
        fail(path, "Shard metadata limit exceeded");
    }
    const auto  data_size = file_size - HEADER_PREFIX_BYTES - header_size;
    std::string header_text(header_size, '\0');
    read_exact(file, std::span(header_text), path, "the JSON header", counts.metadata);
    auto ranges = read_ranges(parse_header(header_text, path, indexed), data_size, path);

    // Both lengths are bounded by file_size before subtraction.
    return { std::move(ranges), file_size - data_size, data_size };
}
}  // namespace

detail::Header detail::read_shard_header(
    std::ifstream &               file,
    const std::filesystem::path & path,
    ReadCounts &                  counts
) {
    return read_header(file, path, counts, true);
}

Json detail::read_weight_map_file(const std::filesystem::path & path, ReadCounts & counts) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto    length = static_cast<std::streamoff>(file.tellg());
    if (length <= 0 || length > static_cast<std::streamoff>(MAX_DOCUMENT_BYTES)) {
        fail(path, "Invalid index file size");
    }
    file.seekg(0);
    std::string text(static_cast<std::size_t>(length), '\0');
    read_exact(file, std::span(text), path, "weight index", counts.metadata);
    constexpr std::string_view WHITESPACE = " \t\r\n";
    const auto                 start      = text.find_first_not_of(WHITESPACE);
    if (start == std::string::npos) {
        fail(path, "Empty index");
    }
    return parse_header(std::string_view(text).substr(start), path, true);
}

SafetensorsFile::SafetensorsFile(const std::filesystem::path & path) {
    std::ifstream      file(path, std::ios::binary | std::ios::ate);
    detail::ReadCounts counts;
    auto               header    = read_header(file, path, counts, false);
    auto &             ranges    = header.ranges;
    const auto         data_size = header.payload_size;
    if (data_size > data_.max_size() || !std::in_range<std::streamsize>(data_size)) {
        fail(path, "Weight data is too large for the host buffer");
    }
    data_.resize(data_size);
    read_exact(
        file,
        std::span(reinterpret_cast<char *>(data_.data()), data_.size()),
        path,
        "the weight data",
        counts.payload
    );

    tensors_.reserve(ranges.size());
    const std::span<const std::byte> data = data_;
    for (auto & range : ranges) {
        range.tensor.bytes = data.subspan(range.begin, range.end - range.begin);
        tensors_.push_back(std::move(range.tensor));
    }
}

std::span<const TensorView> SafetensorsFile::tensors() const {
    return tensors_;
}

}  // namespace duckinfer::model
