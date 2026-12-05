#include "checkpoint_source.hpp"

#include "checkpoint_download_progress.hpp"
#include "model/checkpoint.hpp"
#include "model/checkpoint_cache.hpp"
#include "model/hugging_face_checkpoint.hpp"
#include "storage/filesystem.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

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
    return [&progress](std::string_view url, const std::filesystem::path & destination,
                       std::optional<std::uint64_t> max_bytes) {
        progress.download(url, destination, max_bytes);
    };
}

}  // namespace

std::unique_ptr<model::Checkpoint> load_checkpoint(const std::filesystem::path &        source,
                                                   const model::CheckpointConfigCheck & check) {
    const auto model_id = hugging_face_model_id(source);
    if (!model_id) {
        return std::make_unique<model::Checkpoint>(source, check);
    }

    CheckpointDownloadProgress progress;
    auto snapshot = model::load_hugging_face_checkpoint(*model_id, model::default_checkpoint_cache(),
                                                        download_with_progress(progress), check);
    if (progress.downloaded_files()) {
        std::cerr << "Checkpoint cached at " << storage::path_to_utf8(snapshot.snapshot_path) << '\n';
    }
    return std::move(snapshot.checkpoint);
}

std::filesystem::path resolve_tokenizer_file(const std::filesystem::path & source) {
    const auto model_id = hugging_face_model_id(source);
    if (!model_id) {
        return source / "tokenizer.json";
    }

    CheckpointDownloadProgress progress;
    return model::load_hugging_face_tokenizer(*model_id, model::default_checkpoint_cache(),
                                              download_with_progress(progress));
}

std::filesystem::path resolve_chat_tokenizer_snapshot(const std::filesystem::path & source) {
    const auto model_id = hugging_face_model_id(source);
    if (!model_id) {
        return source;
    }

    CheckpointDownloadProgress progress;
    return model::load_hugging_face_chat_tokenizer_snapshot(*model_id, model::default_checkpoint_cache(),
                                                            download_with_progress(progress));
}

}  // namespace duckinfer::cli
