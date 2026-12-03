#include "cli/arguments.hpp"
#include "cli/inspect_checkpoint.hpp"
#include "cli/models.hpp"
#include "engine/engine.hpp"
#include "gateway/gateway.hpp"
#include "server/engine_process.hpp"

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <string_view>
#include <utility>

namespace {

void run_engine(const duckinfer::cli::EngineArguments & command) {
    if (command.endpoint) {
        duckinfer::Engine engine(*command.endpoint);
        engine.run(command.print_submit);
    } else {
        duckinfer::Engine::run_supervised();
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
        const std::string_view mode = args[1];
        if (mode == "--help" && args.size() == 2) {
            duckinfer::cli::print_usage(std::cout);
            return EXIT_SUCCESS;
        }
        if (mode == "inspect-checkpoint" && args.size() == 3) {
            duckinfer::cli::inspect_checkpoint(args[2], std::cout);
            return EXIT_SUCCESS;
        }
        if (mode == "models" && duckinfer::cli::manage_models(args.subspan(2), std::cout)) {
            return EXIT_SUCCESS;
        }
        if (mode == "serve") {
            if (const auto command = duckinfer::cli::parse_serve_arguments(args.subspan(2))) {
                duckinfer::EngineProcess::initialize(argc, argv);
                const duckinfer::EngineProcess engine;
                const duckinfer::Gateway       gateway(engine.endpoint());
                gateway.serve(command->port);
                return EXIT_SUCCESS;
            }
        }
        if (mode == "engine") {
            if (const auto command = duckinfer::cli::parse_engine_arguments(args.subspan(2))) {
                run_engine(*command);
                return EXIT_SUCCESS;
            }
        }
        if (mode == "gateway") {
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
