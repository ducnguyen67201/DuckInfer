#include "cli/arguments.hpp"
#include "cli/inspect_checkpoint.hpp"
#include "cli/models.hpp"
#include "cli/tokenize.hpp"
#include "engine/engine.hpp"
#include "engine/model_runner.hpp"
#include "gateway/gateway.hpp"
#include "server/engine_process.hpp"

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#ifdef DUCKINFER_HAS_METAL
#    include "backend/metal_backend.hpp"
#    include "cli/checkpoint_source.hpp"

#    include <memory>
#else
#    include <stdexcept>
#endif

namespace {

std::optional<duckinfer::ModelRunner> prepare_model(const std::optional<std::string> & model) {
    if (!model) {
        return std::nullopt;
    }
#ifdef DUCKINFER_HAS_METAL
    auto       backend    = std::make_unique<duckinfer::MetalBackend>();
    const auto checkpoint = duckinfer::cli::load_checkpoint(*model);
    return duckinfer::ModelRunner(std::move(backend), *checkpoint);
#else
    throw std::runtime_error("Serving with --model requires a build with the macOS Metal backend");
#endif
}

void run_engine(const duckinfer::cli::EngineArguments & command) {
    if (command.endpoint) {
        duckinfer::Engine engine(*command.endpoint);
        engine.run(command.print_submit);
    } else {
        duckinfer::Engine::run_supervised(prepare_model(command.model));
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const std::span args(argv, static_cast<std::size_t>(argc));
    if (args.size() <= 1) {
        std::cout << "DuckInfer\n";
        return EXIT_SUCCESS;
    }

    try {
        const std::string_view first_argument = args[1];
        if (first_argument == "--help" && args.size() == 2) {
            duckinfer::cli::print_usage(std::cout);
            return EXIT_SUCCESS;
        }
        if (first_argument == "inspect-checkpoint" && args.size() == 3) {
            duckinfer::cli::inspect_checkpoint(args[2], std::cout);
            return EXIT_SUCCESS;
        }
        if (first_argument == "tokenize") {
            const auto command = duckinfer::cli::parse_tokenize_arguments(args.subspan(2));
            if (command.has_value()) {
                duckinfer::cli::tokenize_text(command.value(), std::cout);
                return EXIT_SUCCESS;
            }
        }
        if (first_argument == "models" && duckinfer::cli::manage_models(args.subspan(2), std::cout)) {
            return EXIT_SUCCESS;
        }
        if (const auto command = duckinfer::cli::parse_serve_arguments(args.subspan(1))) {
            duckinfer::EngineProcess::initialize(argc, argv);
            const duckinfer::EngineProcess engine(command->model);
            const duckinfer::Gateway       gateway(engine.endpoint());
            gateway.serve(command->port);
            return EXIT_SUCCESS;
        }
        if (first_argument == "engine") {
            if (const auto command = duckinfer::cli::parse_engine_arguments(args.subspan(2))) {
                run_engine(*command);
                return EXIT_SUCCESS;
            }
        }
        if (first_argument == "gateway") {
            if (auto command = duckinfer::cli::parse_gateway_arguments(args.subspan(2))) {
                const duckinfer::Gateway gateway(std::move(command->engine_endpoint));
                const auto               reply = gateway.run(command->request, command->timeout);
                std::cout << command->request.request_id.value() << ' ' << reply << '\n';
                return EXIT_SUCCESS;
            }
        }

        duckinfer::cli::print_usage(std::cerr);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
    }
    return EXIT_FAILURE;
}
