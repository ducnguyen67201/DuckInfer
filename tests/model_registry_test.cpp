#include "model_registry.hpp"

#include "checkpoint_fixture.hpp"
#include "model/generation_task.hpp"
#include "model/qwen2/qwen2_config.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace {

void test_generation_tasks() {
    using duckinfer::model::GenerationTask;
    using duckinfer::model::parse_generation_task;
    using duckinfer::test::expect;

    expect(parse_generation_task("chat") == GenerationTask::Chat, "Expected a chat task");
    expect(
        parse_generation_task("generate_image") == GenerationTask::GenerateImage,
        "Expected an image task"
    );
    expect(
        parse_generation_task("generate_video") == GenerationTask::GenerateVideo,
        "Expected a video task"
    );
    expect(
        parse_generation_task("generate_audio") == GenerationTask::GenerateAudio,
        "Expected an audio task"
    );
    for (const std::string_view name : { "", "Chat", "chat ", "video", "unknown" }) {
        expect(!parse_generation_task(name), "Task names must match exactly");
    }

    const duckinfer::model::CheckpointHandler unconfigured{};
    expect(
        unconfigured.tasks.empty() && !unconfigured.supports(GenerationTask::Chat),
        "New checkpoint handlers must opt into serving"
    );
    for (const std::string_view family : { "qwen2", "llama" }) {
        const auto & handler = duckinfer::model::resolve_checkpoint_handler(family);
        expect(handler.supports(GenerationTask::Chat), "Expected chat support");
        expect(
            !handler.supports(GenerationTask::GenerateImage) &&
                !handler.supports(GenerationTask::GenerateVideo) &&
                !handler.supports(GenerationTask::GenerateAudio),
            "Text decoders must reject media tasks"
        );
    }
}

}  // namespace

int main() {
    using duckinfer::model::resolve_checkpoint_handler;
    namespace qwen2 = duckinfer::model::qwen2;

    try {
        test_generation_tasks();
        const auto & handler = resolve_checkpoint_handler("qwen2");
        const auto   config  = handler.read_config(duckinfer::test::qwen2_config());
        const auto * family  = std::get_if<qwen2::Qwen2Config>(&config);
        if (family == nullptr || family->vocab_size != 3 || family->num_hidden_layers != 1) {
            std::cerr << "qwen2 resolved to the wrong checkpoint handler\n";
            return EXIT_FAILURE;
        }
    } catch (const std::exception & error) {
        std::cerr << "Registry check failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    constexpr std::string_view UNKNOWN_MODEL = "unknown-test-model";
    try {
        static_cast<void>(resolve_checkpoint_handler(UNKNOWN_MODEL));
    } catch (const std::invalid_argument & error) {
        const std::string_view message(error.what());
        if (message.find("Unsupported model_type") == std::string_view::npos ||
            message.find(UNKNOWN_MODEL) == std::string_view::npos ||
            message.find("qwen2") == std::string_view::npos) {
            std::cerr << "Unexpected unsupported-model diagnostic: " << message << '\n';
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << "Unexpected exception for an unsupported model: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    std::cerr << "The registry accepted an unsupported model type\n";
    return EXIT_FAILURE;
}
