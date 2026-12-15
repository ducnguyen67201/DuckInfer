#include "model_registry.hpp"

#include "checkpoint_fixture.hpp"
#include "model/qwen2/qwen2_config.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <variant>

int main() {
    using duckinfer::model::resolve_checkpoint_handler;
    namespace qwen2 = duckinfer::model::qwen2;

    try {
        const auto & handler = resolve_checkpoint_handler("qwen2");
        const auto   config  = handler.read_config(duckinfer::test::qwen2_config());
        const auto * family  = std::get_if<qwen2::Qwen2Config>(&config);
        if (family == nullptr || family->vocab_size != 3 || family->num_hidden_layers != 1) {
            std::cerr << "qwen2 resolved to the wrong checkpoint handler\n";
            return EXIT_FAILURE;
        }
    } catch (const std::exception & error) {
        std::cerr << "qwen2 config resolution failed: " << error.what() << '\n';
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
