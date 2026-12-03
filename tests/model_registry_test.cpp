#include "model/model_registry.hpp"

#include "model/qwen2/qwen2_checkpoint.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main() {
    using duckinfer::model::resolve_checkpoint_handler;
    namespace qwen2 = duckinfer::model::qwen2;

    const auto & handler = resolve_checkpoint_handler("qwen2");
    if (handler.read_config != qwen2::read_config || handler.validate_weights != qwen2::validate_weights) {
        std::cerr << "qwen2 resolved to the wrong checkpoint handler\n";
        return EXIT_FAILURE;
    }

    constexpr std::string_view UNKNOWN_MODEL = "unknown-test-model";
    try {
        static_cast<void>(resolve_checkpoint_handler(UNKNOWN_MODEL));
    } catch (const std::invalid_argument & error) {
        const std::string_view message(error.what());
        if (message.find("Unsupported model_type") == std::string_view::npos ||
            message.find(UNKNOWN_MODEL) == std::string_view::npos || message.find("qwen2") == std::string_view::npos) {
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
