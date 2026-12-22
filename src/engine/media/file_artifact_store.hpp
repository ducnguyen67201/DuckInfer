#ifndef DUCKINFER_ENGINE_MEDIA_FILE_ARTIFACT_STORE_HPP
#define DUCKINFER_ENGINE_MEDIA_FILE_ARTIFACT_STORE_HPP

#include "engine/media/video_executor.hpp"

#include <filesystem>
#include <memory>
#include <string>

namespace duckinfer::media {

// One private session per engine. A worker stages a trusted local clip while the engine
// publishes accepted completions and discards results after the last reader closes.
class FileArtifactStore final : public ArtifactStore {
  public:
    FileArtifactStore(
        const std::filesystem::path & cache_root,
        Bytes                         max_file_bytes,
        Bytes                         max_total_bytes
    );
    FileArtifactStore(const FileArtifactStore &)             = delete;
    FileArtifactStore & operator=(const FileArtifactStore &) = delete;

    // Pass the root to the local gateway at startup. It never appears in HTTP or IPC replies.
    const std::filesystem::path & session_root() const;
    Bytes                         charged_bytes() const;

    // Copy and verify the fixture on the worker. A dropped result rolls back the disk charge.
    [[nodiscard]] StagedOutput stage(const std::filesystem::path & source);
    Artifact                   publish(storage::StagingDirectory & staged) override;
    void                       discard(const std::string & id) noexcept override;

  private:
    struct Session;
    std::shared_ptr<Session> session_;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_FILE_ARTIFACT_STORE_HPP
