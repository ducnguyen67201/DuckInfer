#include "served_model.hpp"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer {

std::string ServedModel::encode() const {
    const nlohmann::json metadata = {
        { "version", 1 },
        { "model", public_id },
        { "family", family },
        { "snapshot", snapshot },
    };
    auto record = metadata.dump();
    if (record.size() > MAX_RECORD_BYTES) {
        throw std::runtime_error("Engine model identity exceeds the startup size limit");
    }
    return record;
}

ServedModel ServedModel::decode(std::string_view record, std::string_view expected_id) {
    if (record.size() > MAX_RECORD_BYTES || record.find('\0') != std::string_view::npos) {
        throw std::runtime_error("Invalid engine model identity");
    }
    const auto metadata = nlohmann::json::parse(record, nullptr, false);
    if (!metadata.is_object() || !metadata.contains("version") ||
        !metadata.at("version").is_number_unsigned() || metadata.at("version") != 1 ||
        !metadata.contains("model") || metadata.at("model") != expected_id ||
        !metadata.contains("family") || !metadata.at("family").is_string() ||
        !metadata.contains("snapshot") || !metadata.at("snapshot").is_string()) {
        throw std::runtime_error("Unexpected engine model identity");
    }
    auto         family   = metadata.at("family").get<std::string>();
    const auto & snapshot = metadata.at("snapshot").get_ref<const std::string &>();
    if (family.empty() || family.find('\0') != std::string::npos ||
        snapshot.find('\0') != std::string::npos) {
        throw std::runtime_error("Invalid engine model family or snapshot");
    }
    auto path = metadata.at("snapshot").get<std::filesystem::path>();
    if (!path.is_absolute()) {
        throw std::runtime_error("Invalid engine model family or snapshot");
    }
    return { std::string(expected_id), std::move(family), std::move(path) };
}

}  // namespace duckinfer
