#include "checkpoint_source.hpp"

#include "checkpoint_download_progress.hpp"
#include "model/checkpoint.hpp"
#include "model/hugging_face_checkpoint.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::cli {

std::unique_ptr<model::Checkpoint> load_checkpoint(const std::filesystem::path & source) {
    const auto        encoded_source = source.u8string();
    const std::string source_name(encoded_source.begin(), encoded_source.end());
    const bool        from_hub = model::is_hugging_face_model_id(source_name) && !std::filesystem::is_directory(source);
    if (!from_hub) {
        return std::make_unique<model::Checkpoint>(source);
    }

    CheckpointDownloadProgress progress;
    const auto                 download = [&progress](std::string_view url, const std::filesystem::path & destination,
                                      std::optional<std::uint64_t> max_bytes) {
        progress.download(url, destination, max_bytes);
    };
    auto snapshot = model::load_hugging_face_checkpoint(source_name, model::default_checkpoint_cache(), download);
    if (progress.downloaded_files()) {
        const auto encoded_path = snapshot.snapshot_path.u8string();
        std::cerr << "Checkpoint cached at " << std::string(encoded_path.begin(), encoded_path.end()) << '\n';
    }
    return std::move(snapshot.checkpoint);
}

}  // namespace duckinfer::cli
