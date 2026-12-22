#include "cli/arguments.hpp"
#include "cli/checkpoint_source.hpp"
#include "cli/generate_tokens.hpp"
#include "cli/inspect_checkpoint.hpp"
#include "cli/kv_cache_log.hpp"
#include "cli/models.hpp"
#include "cli/tokenize.hpp"
#include "engine/engine.hpp"
#include "engine/execution/model_runner.hpp"
#include "gateway/chat_completions_handler.hpp"
#include "gateway/gateway.hpp"
#include "model/device.hpp"
#include "model/family_config.hpp"
#include "model/generation_task.hpp"
#include "model/weight_format.hpp"
#include "model_registry.hpp"
#include "server/engine_process.hpp"
#include "server/served_model.hpp"
#include "terminal_color.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#ifdef DUCKINFER_HAS_METAL
#    include "backend/metal_backend.hpp"

#    include <memory>
#endif

namespace {

using duckinfer::terminal_color::Palette;
using duckinfer::terminal_color::Style;

std::optional<duckinfer::Engine::LoadedModel> prepare_model(
    const std::optional<std::string> & model,
    duckinfer::model::DeviceSpec       device,
    duckinfer::model::WeightFormat     format
) {
    device = duckinfer::cli::weight_device(device, format);
    duckinfer::require_decoder_device(device);
    if (!model) {
        return std::nullopt;
    }
    auto       selected_device = device;
    const auto check_config    = [&](const duckinfer::model::FamilyConfig & config) {
        selected_device = duckinfer::resolve_decoder_device(config, device, format);
    };
    const auto   snapshot   = duckinfer::cli::load_generation_checkpoint(*model, check_config);
    const auto & checkpoint = snapshot.checkpoint;
#ifdef DUCKINFER_HAS_METAL
    auto runner = [&] {
        if (format != duckinfer::model::WeightFormat::Fp32) {
            return duckinfer::ModelRunner(*checkpoint, selected_device, format);
        }
        auto backend = std::make_unique<duckinfer::MetalBackend>();
        return duckinfer::ModelRunner::for_generation(
            std::move(backend),
            *checkpoint,
            selected_device
        );
    }();
#else
    duckinfer::ModelRunner runner(*checkpoint, selected_device, format);
#endif
    const Palette diagnostics(stderr);
    std::cerr << diagnostics.apply(Style::Accent, "Inference device:") << ' '
              << duckinfer::model::format_device(selected_device);
    if (device.kind == duckinfer::model::DeviceKind::Auto) {
        std::cerr << " (auto)";
    }
    std::cerr << '\n';
    if (format != duckinfer::model::WeightFormat::Fp32) {
        std::cerr << "Weight quantization: " << duckinfer::model::weight_format_name(format)
                  << '\n';
    }
    return duckinfer::Engine::LoadedModel{
        std::move(runner),
        {
            *model,
            std::string(checkpoint->model_type()),
            std::filesystem::canonical(snapshot.snapshot_path),
        },
    };
}

void run_engine(const duckinfer::cli::EngineArguments & command) {
    if (command.endpoint) {
        duckinfer::Engine engine(*command.endpoint);
        engine.run(command.print_submit);
        return;
    }

    auto cache_logging = duckinfer::KVCacheLogging::Off;
    if (command.log_kv_cache) {
        cache_logging = command.verbose ? duckinfer::KVCacheLogging::Verbose :
                                          duckinfer::KVCacheLogging::Summary;
    }
    duckinfer::Engine::run_supervised(
        prepare_model(command.model, command.device, command.format),
        cache_logging,
        command.memory
    );
}

std::optional<duckinfer::ChatCompletionsHandler>
prepare_chat(const std::optional<duckinfer::ServedModel> & model, const Palette & diagnostics) {
    if (!model) {
        return std::nullopt;
    }
    const auto & family = duckinfer::model::resolve_checkpoint_handler(model->family);
    if (!family.supports(duckinfer::model::GenerationTask::Chat)) {
        throw std::invalid_argument("The loaded model family does not support chat");
    }

    try {
        const auto snapshot =
            duckinfer::cli::resolve_chat_tokenizer_snapshot(model->public_id, model->snapshot);
        return duckinfer::ChatCompletionsHandler(snapshot);
    } catch (const std::invalid_argument &) {
        // Refuse a mismatched binding even when chat could otherwise be disabled.
        throw;
    } catch (const std::exception & error) {
        std::cerr << diagnostics.apply(Style::Warning, "HTTP chat unavailable:") << ' '
                  << error.what() << '\n';
    }
    return std::nullopt;
}

}  // namespace

int main(int argc, char ** argv) {
    const Palette   output(stdout);
    const Palette   diagnostics(stderr);
    const std::span args(argv, static_cast<std::size_t>(argc));
    if (args.size() <= 1) {
        std::cout << output.apply(Style::Heading, "DuckInfer") << '\n';
        return EXIT_SUCCESS;
    }

    try {
        const std::string_view first_argument = args[1];
        if (first_argument == "--help" && args.size() == 2) {
            duckinfer::cli::print_usage(std::cout, output);
            return EXIT_SUCCESS;
        }
        if (first_argument == "inspect-checkpoint" && args.size() >= 3 &&
            std::string_view(args[2]) == "--metadata-only") {
            if (args.size() != 4 || !duckinfer::cli::is_option_value(args[3])) {
                duckinfer::cli::print_usage(std::cerr, diagnostics);
                return EXIT_FAILURE;
            }
            duckinfer::cli::inspect_pipeline_metadata(args[3], std::cout);
            return EXIT_SUCCESS;
        }
        if (first_argument == "inspect-checkpoint" && args.size() >= 3 &&
            std::string_view(args[2]) == "--component") {
            const auto command = duckinfer::cli::parse_component_arguments(args.subspan(3));
            if (!command) {
                duckinfer::cli::print_usage(std::cerr, diagnostics);
                return EXIT_FAILURE;
            }
            duckinfer::cli::inspect_pipeline_component(*command, std::cout);
            return EXIT_SUCCESS;
        }
        if (first_argument == "inspect-checkpoint" && args.size() == 3 &&
            duckinfer::cli::is_option_value(args[2])) {
            duckinfer::cli::inspect_checkpoint(args[2], std::cout);
            return EXIT_SUCCESS;
        }
        if (first_argument == "generate-tokens") {
            if (duckinfer::cli::generate_tokens(args.subspan(2), std::cout)) {
                return EXIT_SUCCESS;
            }
            duckinfer::cli::print_generate_tokens_usage(std::cerr, diagnostics);
            return EXIT_FAILURE;
        }
        if (first_argument == "tokenize") {
            const auto command = duckinfer::cli::parse_tokenize_arguments(args.subspan(2));
            if (command.has_value()) {
                duckinfer::cli::tokenize_text(command.value(), std::cout);
                return EXIT_SUCCESS;
            }
        }
        if (first_argument == "models" &&
            duckinfer::cli::manage_models(args.subspan(2), std::cout, output)) {
            return EXIT_SUCCESS;
        }
        if (const auto serve_options = duckinfer::cli::parse_serve_arguments(args.subspan(1))) {
            duckinfer::EngineProcess::initialize(argc, argv);
            const duckinfer::EngineProcess engine(
                serve_options->model,
                serve_options->device,
                serve_options->log_kv_cache,
                serve_options->verbose,
                serve_options->memory,
                serve_options->format
            );
            auto chat = prepare_chat(engine.served_model(), diagnostics);
            duckinfer::Gateway::serve(serve_options->port, engine, chat);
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

        duckinfer::cli::print_usage(std::cerr, diagnostics);
    } catch (const std::exception & error) {
        std::cerr << diagnostics.apply(Style::Error, error.what()) << '\n';
    }
    return EXIT_FAILURE;
}
