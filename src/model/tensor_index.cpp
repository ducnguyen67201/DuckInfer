#include "tensor_index.hpp"

#include "safetensors_header.hpp"
#include "storage/filesystem.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::model {
namespace {

namespace fs                      = std::filesystem;
using Json                        = nlohmann::json;
constexpr std::size_t MAX_SHARDS  = 1024;
constexpr std::size_t MAX_TENSORS = 65536;
constexpr std::array  WEIGHT_FILES{ "model.safetensors.index.json",
                                   "diffusion_pytorch_model.safetensors.index.json",
                                   "diffusion_pytorch_model.safetensors",
                                   "model.safetensors" };

[[noreturn]] void reject(const fs::path & path, const std::string & message) {
    throw std::runtime_error(storage::path_to_utf8(path) + ": " + message);
}

void require_regular(const fs::path & path) {
    if (!fs::is_regular_file(fs::symlink_status(path))) {
        reject(path, "Expected a regular file without symlinks");
    }
}

fs::path component_weights(const fs::path & directory) {
    if (!fs::is_directory(fs::symlink_status(directory))) {
        reject(directory, "Expected component directory without symlinks");
    }
    fs::path selected;
    for (const auto * name : WEIGHT_FILES) {
        const auto path = directory / name;
        // Count even a dangling symlink. Never fall back to another layout on an unsafe file.
        if (!fs::exists(fs::symlink_status(path))) {
            continue;
        }
        if (!selected.empty()) {
            reject(
                directory,
                "Ambiguous component weights: " + selected.filename().string() + " and " + name
            );
        }
        selected = path;
    }
    if (selected.empty()) {
        std::string message = "Expected one of";
        for (const auto * name : WEIGHT_FILES) {
            message.append(" ").append(name);
        }
        reject(directory, message);
    }
    return selected;
}

bool valid_tensor_name(const std::string & name) {
    return !name.empty() && name != "__metadata__" &&
           name.find_first_of("\r\n\0", 0, 3) == std::string::npos;
}

bool valid_filename(const std::string & name) {
    // Accept only portable shard basenames. No drive prefixes, alternate streams or separators.
    return name.size() <= 255 && name.ends_with(".safetensors") && name.front() != '.' &&
           name.find_first_not_of(
               "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
           ) == std::string::npos;
}

std::optional<std::uint64_t> declared_size(const Json & index, const fs::path & path) {
    if (!index.contains("metadata")) {
        return {};
    }
    const auto & metadata = index.at("metadata");
    if (!metadata.is_object()) {
        reject(path, "Invalid metadata");
    }
    if (!metadata.contains("total_size")) {
        return {};
    }
    const auto & size = metadata.at("total_size");
    if (!size.is_number_unsigned()) {
        reject(path, "Invalid metadata.total_size");
    }
    return size.get<std::uint64_t>();
}

std::set<std::string> collect_shards(const Json & weights, const fs::path & path) {
    if (!weights.is_object() || weights.empty() || weights.size() > MAX_TENSORS) {
        reject(path, "Invalid weight_map or tensor count");
    }
    std::set<std::string> shards;
    for (const auto & [name, value] : weights.items()) {
        if (!valid_tensor_name(name) || !value.is_string()) {
            reject(path, "Invalid weight_map entry for " + name);
        }
        const auto & filename = value.get_ref<const std::string &>();
        if (!valid_filename(filename)) {
            reject(path, "Invalid shard filename for " + name + ": " + filename.substr(0, 255));
        }
        shards.insert(filename);
        if (shards.size() > MAX_SHARDS) {
            reject(path, "Too many shards");
        }
    }
    return shards;
}

void add_shard(
    TensorIndex &             result,
    const fs::path &          path,
    detail::ReadCounts &      counts,
    const detail::KeepShard & keep,
    const Json *              weights = nullptr
) {
    require_regular(path);
    const auto    filename = path.filename().string();
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto          header = detail::read_shard_header(file, path, counts);
    if (header.ranges.empty() || header.ranges.size() > MAX_TENSORS) {
        reject(path, "Invalid tensor count");
    }
    for (auto & range : header.ranges) {
        const auto & name = range.tensor.name;
        if (!valid_tensor_name(name)) {
            reject(path, "Invalid tensor name");
        }
        if (weights && (!weights->contains(name) || weights->at(name) != filename)) {
            reject(path, "Unexpected or misassigned tensor '" + name + "'");
        }
        // read_ranges established begin <= end <= file_size - payload_offset.
        IndexedTensor entry{ filename,
                             range.tensor.dtype,
                             std::move(range.tensor.shape),
                             header.payload_offset + range.begin,
                             range.end - range.begin };
        if (!result.tensors.emplace(name, std::move(entry)).second) {
            reject(path, "Duplicate tensor '" + name + "'");
        }
    }
    if (header.payload_size > std::numeric_limits<std::uint64_t>::max() - result.weight_bytes) {
        reject(path, "Weight byte count overflows");
    }
    result.weight_bytes += header.payload_size;
    ++result.shard_count;
    if (keep) {
        keep(filename, std::move(file), header.payload_offset + header.payload_size);
    }
}

void add_indexed_shards(
    TensorIndex &             result,
    const fs::path &          path,
    detail::ReadCounts &      counts,
    const detail::KeepShard & keep,
    std::string_view          retain_shard_for
) {
    require_regular(path);
    const auto directory = path.parent_path();
    const auto index     = detail::read_weight_map_file(path, counts);
    if (!index.contains("weight_map")) {
        reject(path, "Missing weight_map");
    }
    const auto & weights  = index.at("weight_map");
    const auto   shards   = collect_shards(weights, path);
    result.declared_bytes = declared_size(index, path);
    const auto selected   = weights.find(retain_shard_for);
    if (!retain_shard_for.empty() && selected == weights.end()) {
        reject(path, "Unknown tensor '" + std::string(retain_shard_for) + "'");
    }
    const detail::KeepShard discard;
    for (const auto & filename : shards) {
        const bool retain = selected == weights.end() || *selected == filename;
        add_shard(result, directory / filename, counts, retain ? keep : discard, &weights);
    }
    for (const auto & [name, value] : weights.items()) {
        if (!result.tensors.contains(name)) {
            reject(directory / value.get<std::string>(), "Missing tensor '" + name + "'");
        }
    }
    if (result.declared_bytes && *result.declared_bytes != result.weight_bytes) {
        reject(path, "metadata.total_size differs from weight bytes");
    }
}
}  // namespace

TensorIndex read_tensor_index(const fs::path & directory) {
    return detail::index_component(directory, {});
}

TensorIndex detail::index_component(
    const fs::path &  directory,
    const KeepShard & keep,
    std::string_view  retain_shard_for
) {
    const auto         path = component_weights(directory);
    detail::ReadCounts counts;
    TensorIndex        result;
    if (path.extension() == ".safetensors") {
        add_shard(result, path, counts, keep);
        if (!retain_shard_for.empty() && !result.tensors.contains(retain_shard_for)) {
            reject(path, "Unknown tensor '" + std::string(retain_shard_for) + "'");
        }
    } else {
        add_indexed_shards(result, path, counts, keep, retain_shard_for);
        result.weight_map_checked = true;
    }
    result.metadata_bytes_requested = counts.metadata;
    result.payload_bytes_requested  = counts.payload;
    return result;
}
}  // namespace duckinfer::model
