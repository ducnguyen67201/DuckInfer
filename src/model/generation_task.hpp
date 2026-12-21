#ifndef DUCKINFER_MODEL_GENERATION_TASK_HPP
#define DUCKINFER_MODEL_GENERATION_TASK_HPP

#include <cstdint>
#include <optional>
#include <string_view>

namespace duckinfer::model {

// The gateway recognizes these task names. Each family declares which ones it can run.
enum class GenerationTask : std::uint8_t {
    Chat,
    GenerateImage,
    GenerateVideo,
    GenerateAudio,
};

constexpr std::optional<GenerationTask> parse_generation_task(std::string_view name) {
    if (name == "chat") {
        return GenerationTask::Chat;
    }
    if (name == "generate_image") {
        return GenerationTask::GenerateImage;
    }
    if (name == "generate_video") {
        return GenerationTask::GenerateVideo;
    }
    if (name == "generate_audio") {
        return GenerationTask::GenerateAudio;
    }
    return std::nullopt;
}

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_GENERATION_TASK_HPP
