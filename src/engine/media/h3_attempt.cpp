#include "engine/media/h3_attempt.hpp"

#include "engine/media/file_artifact_store.hpp"
#include "engine/media/h3_video_executor.hpp"
#include "engine/media/video_executor.hpp"
#include "model/minimax_h3/mp4_writer.hpp"
#include "model/minimax_h3/pipeline.hpp"
#include "model/minimax_h3/pipeline_stage.hpp"
#include "storage/filesystem.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <stop_token>

namespace duckinfer::media {

H3VideoExecutor::Start
h3_attempts(model::h3::H3Pipeline & pipeline, FileArtifactStore & files, std::uint64_t seed) {
    return [&pipeline, &files, seed](const VideoRequest & request) -> H3VideoExecutor::Advance {
        auto state = std::make_shared<model::h3::H3State>(request.prompt, seed);
        return [&pipeline, &files, state](std::stop_token stop) -> std::optional<StagedOutput> {
            if (state->stage() != model::h3::Stage::Ready) {
                pipeline.advance(*state, stop);
                return std::nullopt;
            }

            // No client can open the worker's scratch file. The manager publishes only a live result.
            storage::StagingDirectory scratch(files.session_root(), "encode-");
            const auto                path = scratch.path() / "clip.mp4";
            model::h3::Mp4Writer      writer(path);
            state->write(writer, stop);
            return files.stage(path);
        };
    };
}

}  // namespace duckinfer::media
