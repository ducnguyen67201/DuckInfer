#include "checkpoint_source.hpp"

#include "../terminal_color.hpp"
#include "checkpoint_download_progress.hpp"
#include "model/checkpoint.hpp"
#include "model/checkpoint_cache.hpp"
#include "model/hugging_face_checkpoint.hpp"
#include "storage/filesystem.hpp"
#include "transport/https_download.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace duckinfer::cli {
namespace {

std::optional<std::string> hugging_face_model_id(const std::filesystem::path & source) {
    auto source_name = storage::path_to_utf8(source);
    if (!model::is_hugging_face_model_id(source_name) || std::filesystem::is_directory(source)) {
        return std::nullopt;
    }
    return source_name;
}

model::CheckpointDownload download_with_progress(CheckpointDownloadProgress & progress) {
    return [&progress](
               std::string_view              url,
               const std::filesystem::path & destination,
               std::optional<std::uint64_t>  max_bytes
           ) {
        progress.download(url, destination, max_bytes);
    };
}

model::OptionalDownloadStatus download_generation_config(
    std::string_view              url,
    const std::filesystem::path & destination,
    std::uint64_t                 max_bytes
) {
    const auto status = transport::download_optional_https(url, destination, max_bytes);
    if (status == transport::OptionalDownloadStatus::Downloaded) {
        return model::OptionalDownloadStatus::Downloaded;
    }
    if (status == transport::OptionalDownloadStatus::NotFound) {
        return model::OptionalDownloadStatus::NotFound;
    }
    return model::OptionalDownloadStatus::Unavailable;
}

model::CheckpointSnapshot load_checkpoint_source(
    const std::filesystem::path &             source,
    const model::CheckpointConfigCheck &      check,
    const model::OptionalCheckpointDownload & optional_download
) {
    const auto model_id = hugging_face_model_id(source);
    if (!model_id) {
        const auto mode      = optional_download ? model::GenerationDefaultsMode::Read :
                                                   model::GenerationDefaultsMode::Skip;
        const auto directory = std::filesystem::canonical(source);
        return { std::make_unique<model::Checkpoint>(directory, check, mode), directory };
    }

    CheckpointDownloadProgress progress;
    auto                       snapshot = model::load_hugging_face_checkpoint(
        *model_id,
        model::default_checkpoint_cache(),
        download_with_progress(progress),
        check,
        optional_download
    );
    if (progress.downloaded_files()) {
        const terminal_color::Palette palette(stderr);
        std::cerr << palette.apply(terminal_color::Style::Success, "Checkpoint cached at") << ' '
                  << storage::path_to_utf8(snapshot.snapshot_path) << '\n';
    }
    return snapshot;
}

}  // namespace

std::unique_ptr<model::Checkpoint>
load_checkpoint(const std::filesystem::path & source, const model::CheckpointConfigCheck & check) {
    return load_checkpoint_source(source, check, {}).checkpoint;
}

model::CheckpointSnapshot load_generation_checkpoint(
    const std::filesystem::path &        source,
    const model::CheckpointConfigCheck & check
) {
    return load_checkpoint_source(source, check, download_generation_config);
}

std::filesystem::path resolve_tokenizer_file(const std::filesystem::path & source) {
    const auto model_id = hugging_face_model_id(source);
    if (!model_id) {
        return source / "tokenizer.json";
    }

    CheckpointDownloadProgress progress;
    return model::load_hugging_face_tokenizer(
        *model_id,
        model::default_checkpoint_cache(),
        download_with_progress(progress)
    );
}

std::filesystem::path resolve_chat_tokenizer_snapshot(
    const std::filesystem::path & source,
    const std::filesystem::path & pinned_snapshot
) {
    const auto model_id = hugging_face_model_id(source);
    if (!model_id) {
        if (std::filesystem::canonical(source) != pinned_snapshot) {
            throw std::invalid_argument("Chat tokenizer and engine snapshots differ");
        }
        return pinned_snapshot;
    }

    CheckpointDownloadProgress progress;
    return model::load_hugging_face_chat_tokenizer_snapshot(
        *model_id,
        model::default_checkpoint_cache(),
        download_with_progress(progress),
        pinned_snapshot
    );
}

}  // namespace duckinfer::cli
