#include "engine/media/file_artifact_store.hpp"

#include "engine/media/media_id.hpp"
#include "storage/filesystem.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace duckinfer::media {
namespace {

namespace fs = std::filesystem;

fs::path media_root(const fs::path & cache_root) {
    if (cache_root.empty()) {
        throw std::invalid_argument("Missing media cache root");
    }
    fs::create_directories(cache_root);
    const auto root = fs::canonical(cache_root) / "media";
    fs::create_directory(root);
    if (!fs::is_directory(fs::symlink_status(root))) {
        throw std::runtime_error("Expected a media directory without links");
    }
    return root;
}

std::uintmax_t video_size(const fs::path & path) {
    if (!fs::is_regular_file(fs::symlink_status(path)) || fs::hard_link_count(path) != 1) {
        throw std::runtime_error("Expected a regular video file without links");
    }
    return fs::file_size(path);
}

// Phase 6C accepts a known, non-fragmented test clip. Check the top-level MP4 boxes
// and their lengths on the worker. Playback and codec verification belong to the fixture.
void verify_clip(const fs::path & path, Bytes bytes) {
    std::ifstream       input(path, std::ios::binary);
    std::array<char, 8> header{};
    bool                movie = false;
    bool                data  = false;
    for (Bytes offset = 0; offset < bytes;) {
        if (bytes - offset < header.size() || !input.read(header.data(), header.size())) {
            throw std::runtime_error("Truncated MP4 header");
        }
        std::uint32_t size = 0;
        for (int i = 0; i < 4; ++i) {
            size = (size << 8) | static_cast<unsigned char>(header[i]);
        }
        const std::string_view type(header.data() + 4, 4);
        if (size < header.size() || size > bytes - offset ||
            (offset == 0 && (type != "ftyp" || size < 16))) {
            throw std::runtime_error("Invalid MP4 box");
        }
        movie = movie || (type == "moov" && size > header.size());
        data  = data || (type == "mdat" && size > header.size());
        offset += size;
        input.seekg(static_cast<std::streamoff>(offset));
    }
    if (!movie || !data) {
        throw std::runtime_error("Missing MP4 movie or media data");
    }
}

void copy_clip(const fs::path & source, const fs::path & destination, Bytes bytes) {
    std::ifstream               input(source, std::ios::binary);
    std::ofstream               output(destination, std::ios::binary);
    std::array<char, 64 * 1024> buffer;
    for (auto remaining = bytes; remaining != 0;) {
        const auto count  = std::min(remaining, buffer.size());
        const auto length = static_cast<std::streamsize>(count);
        if (!input.read(buffer.data(), length) || !output.write(buffer.data(), length)) {
            throw std::runtime_error("Could not stage the complete video");
        }
        remaining -= count;
    }
    output.close();
    if (!output || input.peek() != std::ifstream::traits_type::eof() || input.bad() ||
        video_size(destination) != bytes) {
        throw std::runtime_error("Video size changed while staging");
    }
    verify_clip(destination, bytes);
}

}  // namespace

// A staged result can outlive the store while a completion queue drains. Its deleter
// keeps the session alive and releases the reservation only after removing the files.
struct FileArtifactStore::Session {
    struct Pending {
        Bytes              bytes;
        fs::file_time_type modified{};
        bool               abandoned = false;
    };

    struct Published {
        Bytes bytes;
        bool  expired = false;
    };

    // A transient sharing violation can prevent deletion. Only refund confirmed
    // removals and let the next worker retry before reserving space.
    bool remove_charged(const fs::path & path, Bytes bytes) {
        std::error_code error;
        fs::remove_all(path, error);
        if (error) {
            return false;
        }
        charged -= bytes;
        return true;
    }

    void retry_cleanup() {
        std::erase_if(pending, [&](const auto & entry) {
            return entry.second.abandoned && remove_charged(entry.first, entry.second.bytes);
        });
        std::erase_if(published, [&](const auto & entry) {
            return entry.second.expired &&
                   remove_charged(root.path() / entry.first, entry.second.bytes);
        });
    }

    Session(const fs::path & cache_root, Bytes per_file, Bytes total) :
        root(media_root(cache_root), "session-"),
        max_file(per_file),
        max_total(total) {
        fs::permissions(root.path(), fs::perms::owner_all, fs::perm_options::replace);
    }

    void rollback(const fs::path & path) {
        const std::lock_guard lock(mutex);
        const auto            entry = pending.find(path);
        if (entry == pending.end()) {
            return;
        }
        // StagingDirectory already tried to remove this output on destruction.
        std::error_code error;
        if (fs::exists(path, error) || error) {
            entry->second.abandoned = true;
            return;
        }
        charged -= entry->second.bytes;
        pending.erase(entry);
    }

    storage::StagingDirectory        root;
    Bytes                            max_file;
    Bytes                            max_total;
    std::mutex                       mutex;
    Bytes                            charged = 0;
    std::map<fs::path, Pending>      pending;
    std::map<std::string, Published> published;
};

FileArtifactStore::FileArtifactStore(
    const fs::path & cache_root,
    Bytes            max_file_bytes,
    Bytes            max_total_bytes
) {
    if (max_file_bytes == 0 || max_total_bytes == 0) {
        throw std::invalid_argument("Video disk limits must be positive");
    }
    session_ = std::make_shared<Session>(cache_root, max_file_bytes, max_total_bytes);
}

const fs::path & FileArtifactStore::session_root() const {
    return session_->root.path();
}

Bytes FileArtifactStore::charged_bytes() const {
    const std::lock_guard lock(session_->mutex);
    return session_->charged;
}

StagedOutput FileArtifactStore::stage(const fs::path & source) {
    const auto length = video_size(source);
    if (length == 0 || length > session_->max_file) {
        throw std::runtime_error("Video is empty or exceeds the file limit");
    }
    const auto       bytes = static_cast<Bytes>(length);
    // Finish retrying old paths before creating a directory that could reuse a name.
    std::unique_lock reservation(session_->mutex);
    session_->retry_cleanup();
    if (bytes > session_->max_total - session_->charged) {
        throw std::runtime_error("Video exceeds the remaining disk budget");
    }
    auto         directory = std::make_unique<storage::StagingDirectory>(session_root(), "stage-");
    const auto   path      = directory->path();
    StagedOutput output(nullptr, [session = session_, path](storage::StagingDirectory * staged) {
        const bool published = staged->path().empty();
        std::default_delete<storage::StagingDirectory>{}(staged);
        if (!published) {
            session->rollback(path);
        }
    });
    if (!session_->pending.emplace(path, Session::Pending{ bytes }).second) {
        throw std::runtime_error("Duplicate video staging directory");
    }
    session_->charged += bytes;
    output.reset(directory.release());
    // Never hold the engine's accounting lock across the file copy.
    reservation.unlock();
    const auto file = path / "video.mp4";
    copy_clip(source, file, bytes);
    const auto            modified = fs::last_write_time(file);
    const std::lock_guard lock(session_->mutex);
    session_->pending.at(path).modified = modified;
    return output;
}

Artifact FileArtifactStore::publish(storage::StagingDirectory & staged) {
    const auto &          path = staged.path();
    const auto            file = path / "video.mp4";
    const std::lock_guard lock(session_->mutex);
    const auto            entry = session_->pending.find(path);
    if (entry == session_->pending.end() || entry->second.abandoned ||
        !fs::is_directory(fs::symlink_status(path))) {
        throw std::runtime_error("Video does not belong to this session");
    }
    fs::directory_iterator files(path);
    if (files == fs::directory_iterator{} || files->path() != file) {
        throw std::runtime_error("Expected a staged video.mp4");
    }
    ++files;
    if (files != fs::directory_iterator{} || video_size(file) != entry->second.bytes ||
        fs::last_write_time(file) != entry->second.modified) {
        throw std::runtime_error("Staged video changed before publication");
    }
    // Prepare all bookkeeping before the same-filesystem rename. Publication transfers
    // the existing charge from the staging guard to the retained artifact.
    Artifact   result{ random_id(), "video/mp4", entry->second.bytes };
    const auto destination = session_root() / result.id;
    const auto [published, inserted] =
        session_->published.emplace(result.id, Session::Published{ result.bytes });
    if (!inserted) {
        throw std::runtime_error("Duplicate video artifact ID");
    }
    if (const auto error = staged.publish(destination)) {
        session_->published.erase(published);
        throw std::system_error(error, "Could not publish video");
    }
    session_->pending.erase(entry);
    return result;
}

void FileArtifactStore::discard(const std::string & id) noexcept {
    try {
        const std::lock_guard lock(session_->mutex);
        const auto            entry = session_->published.find(id);
        if (entry == session_->published.end()) {
            return;
        }
        entry->second.expired = true;
        if (session_->remove_charged(session_root() / id, entry->second.bytes)) {
            session_->published.erase(entry);
        }
    } catch (const std::exception &) {
        // Keep the bytes charged until the private session directory is cleaned up.
    }
}

}  // namespace duckinfer::media
