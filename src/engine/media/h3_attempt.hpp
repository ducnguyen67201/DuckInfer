#ifndef DUCKINFER_ENGINE_MEDIA_H3_ATTEMPT_HPP
#define DUCKINFER_ENGINE_MEDIA_H3_ATTEMPT_HPP

#include "engine/media/h3_video_executor.hpp"
#include "model/minimax_h3/pipeline.hpp"

#include <cstdint>

namespace duckinfer::media {

class FileArtifactStore;

// Bind one worker to a reusable pipeline and its engine's private file store. Both outlive the worker.
// The fixed seed makes paired prompt comparisons reproducible in the offline integration preset.
H3VideoExecutor::Start
h3_attempts(model::h3::H3Pipeline & pipeline, FileArtifactStore & files, std::uint64_t seed);

}  // namespace duckinfer::media
#endif
