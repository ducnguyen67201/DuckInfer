#include "cli/arguments.hpp"
#include "model/device.hpp"

#include <array>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using duckinfer::cli::parse_engine_arguments;
using duckinfer::cli::parse_gateway_arguments;
using duckinfer::cli::parse_serve_arguments;
using duckinfer::cli::parse_tokenize_arguments;
using duckinfer::cli::TokenizeOutput;

constexpr auto MODEL_SOURCE = "checkpoints/Qwen with spaces";
constexpr auto IPC_ENDPOINT = "ipc:///tmp/duckinfer-test.sock";

void expect(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void expect_serve_error(std::initializer_list<const char *> arguments, std::string_view option) {
    try {
        static_cast<void>(parse_serve_arguments(arguments));
    } catch (const std::invalid_argument & error) {
        expect(
            std::string_view(error.what()).find(option) != std::string_view::npos,
            "Unexpected serve diagnostic: " + std::string(error.what())
        );
        return;
    }
    throw std::runtime_error("Expected a serve diagnostic for " + std::string(option));
}

void verify_serve_arguments() {
    const auto defaults = parse_serve_arguments(std::array{ "serve" });
    expect(
        defaults && defaults->port == 8080 && !defaults->model && defaults->log_kv_cache,
        "Unexpected serve defaults"
    );

    const auto alias = parse_serve_arguments(std::array{ "--serve" });
    expect(
        alias && !alias->model && alias->port == 8080 &&
            alias->format == duckinfer::model::WeightFormat::Fp32,
        "Unexpected --serve defaults"
    );
    for (const auto command : { "serve", "--serve" }) {
        const auto model = parse_serve_arguments(std::array{ command, "--model", MODEL_SOURCE });
        expect(
            model && model->model == MODEL_SOURCE &&
                model->format == duckinfer::model::WeightFormat::Fp32 &&
                model->device.kind == duckinfer::model::DeviceKind::Auto,
            "Serving a model should default to FP32 and automatic device selection"
        );
    }
    expect_serve_error({ "serve", "--serve" }, "serve");
    const auto ephemeral = parse_serve_arguments(std::array{ "serve", "--port", "0" });
    expect(ephemeral && ephemeral->port == 0, "Serve rejected the ephemeral port");

    constexpr std::array ORDERINGS{
        std::array{ "serve", "--model", MODEL_SOURCE, "--port", "65535" },
        std::array{ "serve", "--port", "65535", "--model", MODEL_SOURCE },
        std::array{ "--model", MODEL_SOURCE, "serve", "--port", "65535" },
        std::array{ "--port", "65535", "serve", "--model", MODEL_SOURCE },
        std::array{ "--model", MODEL_SOURCE, "--port", "65535", "serve" },
        std::array{ "--port", "65535", "--model", MODEL_SOURCE, "serve" },
    };
    for (const auto & arguments : ORDERINGS) {
        const auto parsed = parse_serve_arguments(arguments);
        expect(
            parsed && parsed->port == 65535 && parsed->model == MODEL_SOURCE,
            "Serve failed to preserve model or port across option orderings"
        );
    }

    expect(
        !parse_serve_arguments(std::array{ "gateway" }),
        "Serve parser accepted another command"
    );

    expect_serve_error({ "serve", "--quantization", "int8" }, "--model");
    expect_serve_error({ "serve", "--quantization", "q4_k_m" }, "--quantization");
    expect_serve_error(
        { "serve", "--model", MODEL_SOURCE, "--quantization", "int4", "--device", "cuda" },
        "--device"
    );
    expect_serve_error(
        { "serve", "--quantization", "int8", "--quantization", "int4" },
        "only once"
    );
    expect_serve_error({ "serve", "--port", "0", "--port", "1" }, "--port");
    expect_serve_error({ "serve", "--model", MODEL_SOURCE, "--model", "another" }, "--model");
    expect_serve_error({ "serve", "--port" }, "--port");
    expect_serve_error({ "serve", "--model", "--port", "8081" }, "--model");
    expect_serve_error({ "serve", "--unknown", "value" }, "--unknown");
    expect_serve_error({ "serve", "--port", "65536" }, "--port");
    expect_serve_error({ "serve", "--port", "8080x" }, "--port");
    expect_serve_error({ "--port", "8081" }, "serve");
    expect_serve_error({ "serve", "serve" }, "serve");
}

void verify_kv_cache_log_option() {
    constexpr std::array ORDERINGS{
        std::array{ "-L", "serve", "--model", MODEL_SOURCE },
        std::array{ "serve", "-L", "--model", MODEL_SOURCE },
        std::array{ "--log-kv-cache", "--model", MODEL_SOURCE, "serve" },
        std::array{ "serve", "--model", MODEL_SOURCE, "--log-kv-cache" },
    };
    for (const auto & arguments : ORDERINGS) {
        const auto parsed = parse_serve_arguments(arguments);
        expect(
            parsed && parsed->log_kv_cache && !parsed->verbose && parsed->model == MODEL_SOURCE,
            "Serve failed to enable KV cache summaries or preserve the model"
        );
    }

    const auto enabled = parse_serve_arguments(std::array{ "serve", "--log-kv-cache", "true" });
    expect(enabled && enabled->log_kv_cache, "Serve rejected an explicit true logging value");
    constexpr std::array QUIET_ORDERINGS{
        std::array{ "-L", "false", "serve", "--model", MODEL_SOURCE },
        std::array{ "serve", "--model", MODEL_SOURCE, "--log-kv-cache", "false" },
    };
    for (const auto & arguments : QUIET_ORDERINGS) {
        const auto parsed = parse_serve_arguments(arguments);
        expect(
            parsed && !parsed->log_kv_cache && parsed->model == MODEL_SOURCE,
            "Serve failed to disable KV cache logs or preserve the model"
        );
    }

    expect_serve_error({ "-L", "serve", "--log-kv-cache" }, "Specify --log-kv-cache only once");
    expect_serve_error(
        { "--log-kv-cache", "false", "serve", "-L" },
        "Specify --log-kv-cache only once"
    );
    expect_serve_error({ "serve", "-L", "-L" }, "Specify --log-kv-cache only once");
    expect_serve_error(
        { "serve", "--log-kv-cache", "--log-kv-cache" },
        "Specify --log-kv-cache only once"
    );
    expect_serve_error({ "serve", "--model", "-L" }, "--model expects");
    expect_serve_error({ "serve", "--port", "--log-kv-cache" }, "--port expects");
    expect_serve_error({ "serve", "--device", "-L" }, "--device expects");
    expect_serve_error({ "serve", "--log-kv-cache", "maybe" }, "Unknown serve option 'maybe'");
    expect_serve_error({ "-L" }, "Expected the serve command");
}

void verify_cpu_memory_options() {
    const auto defaults = parse_serve_arguments(std::array{ "serve" });
    expect(
        defaults && !defaults->memory.utilization_ppm && !defaults->memory.kv_bytes &&
            duckinfer::cli::format_memory_options(defaults->memory).empty(),
        "Omitted memory options must stay unset through engine launch"
    );
    const auto parsed = parse_serve_arguments(std::array{ "--memory-utilization",
                                                          "0.60",
                                                          "serve",
                                                          "--cpu-kv-cache-mib",
                                                          "123",
                                                          "--device",
                                                          "cpu" });
    expect(
        parsed && parsed->memory.utilization_ppm == 600'000 &&
            parsed->memory.kv_bytes == 123U * 1024 * 1024,
        "Serve lost the CPU fraction or working KV ceiling"
    );

    for (const auto * value : { ".60", "0.000001", "0.654321", "0.999999", "1", "1.000000" }) {
        const auto launch = parse_serve_arguments(
            std::array{ "serve", "--memory-utilization", value, "--cpu-kv-cache-mib", "123" }
        );
        if (!launch) {
            throw std::runtime_error("Expected valid CPU launch arguments");
        }
        const auto                options = duckinfer::cli::format_memory_options(launch->memory);
        std::vector<const char *> forwarded{ "--automatic" };
        for (const auto & arg : options) {
            forwarded.push_back(arg.c_str());
        }
        const auto engine = parse_engine_arguments(forwarded);
        expect(
            engine && engine->memory.utilization_ppm == launch->memory.utilization_ppm &&
                engine->memory.kv_bytes == launch->memory.kv_bytes,
            "CPU memory options lost precision when forwarded to the engine"
        );
    }

    constexpr std::array INVALID_FRACTIONS{
        "",          "0",     "0.000000", "-0.1", "+0.2", "1.000001", "2",    ".",
        "0.1234567", "0.1.2", "NaN",      "inf",  "1e-1", "0.5 ",     "0.7x",
    };
    for (const auto * invalid : INVALID_FRACTIONS) {
        expect_serve_error({ "serve", "--memory-utilization", invalid }, "--memory-utilization");
    }
    for (const auto * invalid :
         { "", "0", "-1", "1.5", "42MiB", "17592186044416", "18446744073709551616" }) {
        expect_serve_error({ "serve", "--cpu-kv-cache-mib", invalid }, "--cpu-kv-cache-mib");
    }
    for (const auto * option : { "--memory-utilization", "--cpu-kv-cache-mib" }) {
        expect_serve_error({ "serve", option }, option);
        expect_serve_error({ "serve", option, "--device", "cpu" }, option);
        expect_serve_error({ "serve", option, "1", option, "1" }, option);
        expect(
            !parse_engine_arguments(std::array{ IPC_ENDPOINT, option, "1" }),
            "Direct engine accepted memory options without a model"
        );
    }
}

void verify_tokenize_arguments() {
    const auto defaults = parse_tokenize_arguments(std::array{ MODEL_SOURCE, "sample word" });
    expect(
        defaults && defaults->source == MODEL_SOURCE && defaults->text == "sample word" &&
            defaults->output == TokenizeOutput::Json,
        "Unexpected tokenize defaults"
    );

    const auto decode =
        parse_tokenize_arguments(std::array{ MODEL_SOURCE, "sample word", "--decode" });
    expect(
        decode && decode->source == MODEL_SOURCE && decode->text == "sample word" &&
            decode->output == TokenizeOutput::DecodedText,
        "The decode flag did not select decoded text output"
    );

    const auto literal = parse_tokenize_arguments(std::array{ MODEL_SOURCE, "--decode" });
    expect(
        literal && literal->text == "--decode" && literal->output == TokenizeOutput::Json,
        "Tokenize treated literal text as an option"
    );

    expect(
        !parse_tokenize_arguments(std::array{ "--h3-prompt", "./MiniMax-H3", "Hello" }) &&
            !parse_tokenize_arguments(std::array{ "--h3-prompt", "./MiniMax-H3" }),
        "Tokenize accepted a model-specific flag as the source"
    );
    expect(!parse_tokenize_arguments(std::array{ MODEL_SOURCE }), "Tokenize accepted missing text");
    expect(
        !parse_tokenize_arguments(std::array{ MODEL_SOURCE, "sample word", "--unknown" }),
        "Tokenize accepted an unknown option"
    );
}

void verify_internal_commands() {
    const auto automatic =
        parse_engine_arguments(std::array{ "--automatic", "--model", MODEL_SOURCE });
    expect(
        automatic && !automatic->endpoint && !automatic->print_submit &&
            automatic->model == MODEL_SOURCE && !automatic->log_kv_cache,
        "Automatic engine settings changed"
    );

    const auto logging = parse_engine_arguments(
        std::array{ "--automatic", "--device", "cpu", "--model", MODEL_SOURCE, "--log-kv-cache" }
    );
    expect(
        logging && logging->log_kv_cache && logging->model == MODEL_SOURCE &&
            logging->device.kind == duckinfer::model::DeviceKind::Cpu,
        "Automatic engine did not accept the forwarded KV cache option"
    );
    expect(
        !parse_engine_arguments(std::array{ "--automatic", "--log-kv-cache", "--log-kv-cache" }),
        "Automatic engine accepted a duplicate KV cache option"
    );
    expect(
        !parse_engine_arguments(std::array{ "--automatic", "--model", "--log-kv-cache" }),
        "Automatic engine accepted a missing model value before the KV cache option"
    );
    expect(
        !parse_engine_arguments(std::array{ IPC_ENDPOINT, "--log-kv-cache" }),
        "The direct engine accepted an automatic-only option"
    );

    const auto engine = parse_engine_arguments(std::array{ IPC_ENDPOINT, "--print-submit" });
    expect(
        engine && engine->endpoint == IPC_ENDPOINT && engine->print_submit && !engine->model,
        "Direct engine settings changed"
    );

    const auto gateway = parse_gateway_arguments(std::array{ IPC_ENDPOINT, "request-1", "--help" });
    expect(
        gateway && gateway->engine_endpoint == IPC_ENDPOINT &&
            gateway->request.request_id.value() == "request-1" &&
            gateway->request.prompt == "--help" &&
            gateway->timeout == std::chrono::milliseconds{ 2'000 },
        "Gateway settings or literal prompt changed"
    );
}

}  // namespace

int main() {
    try {
        verify_serve_arguments();
        verify_kv_cache_log_option();
        verify_cpu_memory_options();
        verify_tokenize_arguments();
        verify_internal_commands();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
