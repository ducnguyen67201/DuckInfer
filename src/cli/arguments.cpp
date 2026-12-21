#include "arguments.hpp"

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/device.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace duckinfer::cli {
namespace {

using terminal_color::Palette;
using terminal_color::Style;

constexpr std::uint16_t    DEFAULT_WEBSOCKET_PORT  = 8080;
constexpr auto             DEFAULT_GATEWAY_TIMEOUT = std::chrono::milliseconds{ 2'000 };
constexpr std::string_view SERVE_COMMAND           = "serve";
constexpr std::string_view PORT_OPTION             = "--port";
constexpr std::string_view LOG_KV_CACHE_OPTION     = "--log-kv-cache";
constexpr std::string_view LOG_KV_CACHE_SHORT      = "-L";
constexpr std::string_view VERBOSE_OPTION          = "--verbose";
constexpr std::string_view VERBOSE_SHORT           = "-v";
constexpr std::string_view PRINT_SUBMIT_OPTION     = "--print-submit";
constexpr std::string_view UTILIZATION_OPTION      = "--memory-utilization";
constexpr std::string_view KV_MIB_OPTION           = "--cpu-kv-cache-mib";
constexpr std::size_t      BYTES_PER_MIB           = std::size_t{ 1024 } * 1024;
constexpr std::uint32_t    PPM_PER_UNIT            = 1'000'000;
constexpr std::size_t      FRACTION_DIGITS         = 6;
constexpr std::string_view DECODE_OPTION           = "--decode";
constexpr std::string_view DEVICE_LABEL            = "auto | cpu | cuda[:index] | metal[:index]";
constexpr std::string_view DEVICE_DESCRIPTION =
    "Auto chooses CPU for all modes except fp32. For fp32 it prefers supported CUDA, then CPU.";

constexpr bool is_verbose_option(std::string_view option) {
    return option == VERBOSE_OPTION || option == VERBOSE_SHORT;
}

std::uint32_t parse_utilization(std::string_view value) {
    constexpr auto ERROR_MESSAGE =
        "--memory-utilization expects a decimal greater than 0 and at most 1 with up to six "
        "decimal places";
    const auto dot   = value.find('.');
    const auto whole = value.substr(0, dot);
    const auto fraction =
        dot == std::string_view::npos ? std::string_view{} : value.substr(dot + 1);
    if ((!whole.empty() && whole != "0" && whole != "1") ||
        (dot != std::string_view::npos && fraction.empty()) || fraction.size() > FRACTION_DIGITS) {
        throw std::invalid_argument(ERROR_MESSAGE);
    }

    // Scale decimal digits directly so rounding cannot lose a page at an exact boundary.
    std::uint32_t ppm   = whole == "1" ? PPM_PER_UNIT : 0;
    auto          place = PPM_PER_UNIT;
    for (const char digit : fraction) {
        if (digit < '0' || digit > '9') {
            throw std::invalid_argument(ERROR_MESSAGE);
        }
        place /= 10;
        ppm += static_cast<std::uint32_t>(digit - '0') * place;
    }
    if (ppm == 0 || ppm > PPM_PER_UNIT) {
        throw std::invalid_argument(ERROR_MESSAGE);
    }
    return ppm;
}

std::size_t parse_mib(std::string_view option, std::string_view value) {
    std::size_t  mib         = 0;
    const auto * begin       = value.data();
    const auto * end         = begin + value.size();
    const auto [next, error] = std::from_chars(begin, end, mib);
    if (error != std::errc{} || next != end || mib == 0 ||
        mib > std::numeric_limits<std::size_t>::max() / BYTES_PER_MIB) {
        throw std::invalid_argument(
            std::string(option) + " expects a positive integer in MiB within the addressable range"
        );
    }
    return mib * BYTES_PER_MIB;
}

void print_generate_tokens_syntax(std::ostream & out, const Palette & palette) {
    out << "duckinfer " << palette.apply(Style::Accent, "generate-tokens") << ' '
        << palette.apply(Style::Accent, MODEL_OPTION)
        << " <directory | owner/model> <max-new-tokens> <token-id> [token-id ...] ["
        << palette.apply(Style::Accent, DEVICE_OPTION) << " <" << DEVICE_LABEL
        << ">] [--quantization <fp32 | fp16 | bf16 | int8 | w8a16 | w8a8 | int4 | w4a16 | w4a8 | "
           "fp8 | fp64>] [CPU memory options] [sampling options]";
}

void read_model(ServeArguments & arguments, std::string_view value) {
    arguments.model = value;
}

void read_device(ServeArguments & arguments, std::string_view value) {
    arguments.device = parse_device(value);
}

void read_port(ServeArguments & arguments, std::string_view value) {
    const auto *  begin      = value.data();
    const auto *  end        = begin + value.size();
    std::uint16_t port       = 0;
    const auto [next, error] = std::from_chars(begin, end, port);
    if (error != std::errc{} || next != end) {
        throw std::invalid_argument(
            std::string(PORT_OPTION) + " expects an integer from 0 to 65535"
        );
    }
    arguments.port = port;
}

struct ServeOption {
    std::string_view name;
    std::string_view value_label;
    std::string_view description;
    void (*read)(ServeArguments & arguments, std::string_view value);
};

constexpr std::array SERVE_OPTIONS{
    ServeOption{ MODEL_OPTION,
                 "directory | owner/model",
                 "Load a checkpoint from disk or Hugging Face.",
                 read_model },
    ServeOption{ PORT_OPTION,
                 "port",
                 "Set the WebSocket port. Use 0 to let the OS choose.",
                 read_port },
    ServeOption{ QUANTIZATION_OPTION,
                 "fp32 | fp16 | bf16 | int8 | w8a16 | w8a8 | int4 | w4a16 | w4a8 | fp8 | fp64",
                 "Projection weights and inputs. Default fp32. Other modes require Qwen2 CPU.",
                 [](ServeArguments & args, std::string_view value) {
                     args.format = parse_quantization(value);
                 } },
    ServeOption{ DEVICE_OPTION, DEVICE_LABEL, DEVICE_DESCRIPTION, read_device },
};

std::optional<EngineArguments> parse_automatic_engine_arguments(
    std::span<const char * const> arguments
) {
    EngineArguments result{ .endpoint     = std::nullopt,
                            .print_submit = false,
                            .model        = std::nullopt };
    bool            format_seen = false;
    bool            device_seen = false;
    while (!arguments.empty()) {
        if (consume_memory_option(arguments, result.memory)) {
            continue;
        }
        const std::string_view option = arguments.front();
        if (option == LOG_KV_CACHE_OPTION || is_verbose_option(option)) {
            bool & enabled = option == LOG_KV_CACHE_OPTION ? result.log_kv_cache : result.verbose;
            if (enabled) {
                return std::nullopt;
            }
            enabled   = true;
            arguments = arguments.subspan(1);
            continue;
        }
        if (arguments.size() < 2 || !is_option_value(arguments[1]) ||
            arguments[1] == VERBOSE_SHORT) {
            return std::nullopt;
        }

        if (option == MODEL_OPTION && !result.model) {
            result.model = arguments[1];
        } else if (option == QUANTIZATION_OPTION && !format_seen) {
            result.format = parse_quantization(arguments[1]);
            format_seen   = true;
        } else if (option == DEVICE_OPTION && !device_seen) {
            result.device = parse_device(arguments[1]);
            device_seen   = true;
        } else {
            return std::nullopt;
        }
        arguments = arguments.subspan(2);
    }
    return result;
}

std::chrono::milliseconds parse_timeout(std::string_view argument) {
    int          milliseconds = 0;
    const auto * begin        = argument.data();
    const auto * end          = begin + argument.size();
    const auto [next, error]  = std::from_chars(begin, end, milliseconds);
    if (error != std::errc{} || next != end || milliseconds <= 0) {
        throw std::invalid_argument("Timeout must be a positive integer in milliseconds");
    }
    return std::chrono::milliseconds{ milliseconds };
}

}  // namespace

bool consume_memory_option(
    std::span<const char * const> & arguments,
    model::cpu::MemoryOptions &     memory
) {
    const std::string_view option = arguments.empty() ? "" : arguments.front();
    if (option != UTILIZATION_OPTION && option != KV_MIB_OPTION) {
        return false;
    }
    if ((option == UTILIZATION_OPTION && memory.utilization_ppm) ||
        (option == KV_MIB_OPTION && memory.kv_bytes)) {
        throw std::invalid_argument("Specify " + std::string(option) + " only once");
    }
    if (arguments.size() < 2 || !is_option_value(arguments[1])) {
        throw std::invalid_argument(std::string(option) + " expects a value");
    }
    if (option == UTILIZATION_OPTION) {
        memory.utilization_ppm = parse_utilization(arguments[1]);
    } else {
        memory.kv_bytes = parse_mib(option, arguments[1]);
    }
    arguments = arguments.subspan(2);
    return true;
}

std::vector<std::string> format_memory_options(const model::cpu::MemoryOptions & memory) {
    std::vector<std::string> result;
    if (memory.utilization_ppm) {
        const auto ppm      = *memory.utilization_ppm;
        const auto fraction = std::to_string(ppm % PPM_PER_UNIT);
        result.emplace_back(UTILIZATION_OPTION);
        result.push_back(
            std::to_string(ppm / PPM_PER_UNIT) + "." +
            std::string(FRACTION_DIGITS - fraction.size(), '0') + fraction
        );
    }
    if (memory.kv_bytes) {
        result.emplace_back(KV_MIB_OPTION);
        result.push_back(std::to_string(*memory.kv_bytes / BYTES_PER_MIB));
    }
    return result;
}

void print_usage(std::ostream & out, const Palette & palette) {
    out << palette.apply(Style::Heading, "Usage:") << '\n'
        << "  duckinfer " << palette.apply(Style::Accent, "inspect-checkpoint")
        << " <directory | owner/model>\n"
        << "  duckinfer " << palette.apply(Style::Accent, "inspect-checkpoint")
        << " --metadata-only <local-directory>\n"
        << "  duckinfer " << palette.apply(Style::Accent, "inspect-checkpoint")
        << " --component text_encoder [--tensor <name> [--max-tensor-mib <MiB>]] "
           "<local-directory>\n"
        << "  ";
    print_generate_tokens_syntax(out, palette);
    out << "\n  duckinfer " << palette.apply(Style::Accent, "tokenize")
        << " <directory | owner/model> <text> [" << palette.apply(Style::Accent, DECODE_OPTION)
        << "]\n"
        << "  duckinfer " << palette.apply(Style::Accent, "models list") << '\n'
        << "  duckinfer " << palette.apply(Style::Accent, "models remove") << " <owner/model>\n"
        << "  duckinfer " << palette.apply(Style::Accent, SERVE_COMMAND);
    for (const auto & option : SERVE_OPTIONS) {
        out << " [" << palette.apply(Style::Accent, option.name) << " <" << option.value_label
            << ">]";
    }
    out << " [CPU memory options] [" << palette.apply(Style::Accent, LOG_KV_CACHE_SHORT)
        << " [true | false] | " << palette.apply(Style::Accent, LOG_KV_CACHE_OPTION)
        << " [true | false]] [" << palette.apply(Style::Accent, VERBOSE_SHORT) << " | "
        << palette.apply(Style::Accent, VERBOSE_OPTION) << "]\n  duckinfer "
        << palette.apply(Style::Accent, "engine") << " <ipc-endpoint> ["
        << palette.apply(Style::Accent, PRINT_SUBMIT_OPTION) << "]\n"
        << "  duckinfer " << palette.apply(Style::Accent, "gateway")
        << " <ipc-endpoint> <request-id> <prompt> [timeout-ms]\n\n"
        << palette.apply(Style::Heading, "Serve options") << '\n';
    for (const auto & option : SERVE_OPTIONS) {
        out << "  " << palette.apply(Style::Accent, option.name) << " <" << option.value_label
            << ">  " << option.description << '\n';
    }
    out << "  " << palette.apply(Style::Accent, LOG_KV_CACHE_SHORT) << ", "
        << palette.apply(Style::Accent, LOG_KV_CACHE_OPTION)
        << " [true | false]  Print KV cache summaries to stderr. Enabled by default.\n"
        << "  " << palette.apply(Style::Accent, VERBOSE_SHORT) << ", "
        << palette.apply(Style::Accent, VERBOSE_OPTION)
        << "  Include prefix cache hits and misses when KV cache logging is enabled.\n"
        << "\nThe default WebSocket port is " << DEFAULT_WEBSOCKET_PORT << ".\n"
        << "You can also use --serve. Place serve options before or after " << SERVE_COMMAND
        << ", in either order.\n"
        << '\n'
        << palette.apply(Style::Heading, "CPU memory options for serve and generate-tokens") << '\n'
        << "  " << palette.apply(Style::Accent, UTILIZATION_OPTION)
        << " <fraction>  Budget this share of available RAM after loading weights. Default 0.80.\n"
        << "      Supply a decimal greater than 0 and at most 1 with up to six decimal places.\n"
        << "  " << palette.apply(Style::Accent, KV_MIB_OPTION)
        << " <MiB>  Cap working KV on CPU. Supply a positive integer in MiB.\n"
        << "\nFor generate-tokens, you can also pass the model as the first positional "
           "argument.\n\n"
        << palette.apply(Style::Heading, "Sampling options for generate-tokens") << '\n'
        << "  " << palette.apply(Style::Accent, "--temperature")
        << " <real>  Scale the logits. Use 0 for greedy decoding.\n"
        << "  " << palette.apply(Style::Accent, "--top-k")
        << " <uint32>      Keep the k highest-scoring tokens. Use 0 to disable it.\n"
        << "  " << palette.apply(Style::Accent, "--min-p")
        << " <real>        Filter by probability relative to the most probable token.\n"
        << "  " << palette.apply(Style::Accent, "--top-p")
        << " <real>        Keep tokens up to a cumulative probability threshold.\n"
        << "  " << palette.apply(Style::Accent, "--repetition-penalty")
        << " <real>  Adjust scores of tokens already seen. Use 1 to disable it.\n"
        << "  " << palette.apply(Style::Accent, "--seed")
        << " <uint64>       Seed random sampling for repeatable generation.\n";
}

void print_generate_tokens_usage(std::ostream & out, const Palette & palette) {
    out << palette.apply(Style::Heading, "Usage:") << ' ';
    print_generate_tokens_syntax(out, palette);
    out << '\n';
}

model::WeightFormat parse_quantization(std::string_view value) {
    for (auto mode : model::PROJECTION_MODES) {
        if (value == mode.name) {
            return mode.format;
        }
    }
    if (value == "w32a32") {
        return model::WeightFormat::Fp32;
    }
    if (value == "w16a16") {
        return model::WeightFormat::Fp16;
    }
    if (value == "w8a32") {
        return model::WeightFormat::Int8;
    }
    if (value == "w4a32") {
        return model::WeightFormat::Int4;
    }
    throw std::invalid_argument("Unsupported --quantization mode. See --help for Qwen2 CPU modes.");
}

model::DeviceSpec weight_device(model::DeviceSpec device, model::WeightFormat format) {
    if (format != model::WeightFormat::Fp32) {
        if (device.kind != model::DeviceKind::Cpu && device.kind != model::DeviceKind::Auto) {
            throw std::invalid_argument("This --quantization mode requires --device cpu or auto");
        }
        device.kind = model::DeviceKind::Cpu;
    }
    return device;
}

model::DeviceSpec parse_device(std::string_view value) {
    if (value == "auto") {
        return { .kind = model::DeviceKind::Auto };
    }
    if (value == "cpu") {
        return { .kind = model::DeviceKind::Cpu };
    }

    const auto        separator   = value.find(':');
    const auto        device_name = value.substr(0, separator);
    model::DeviceSpec device;
    if (device_name == "cuda") {
        device.kind = model::DeviceKind::Cuda;
    } else if (device_name == "metal") {
        device.kind = model::DeviceKind::Metal;
    } else {
        throw std::invalid_argument(
            std::string(DEVICE_OPTION) + " expects <" + std::string(DEVICE_LABEL) + ">"
        );
    }

    if (separator == std::string_view::npos) {
        return device;
    }

    const auto    index_text = value.substr(separator + 1);
    const auto *  begin      = index_text.data();
    const auto *  end        = begin + index_text.size();
    std::uint32_t index      = 0;
    const auto [next, error] = std::from_chars(begin, end, index);
    if (error != std::errc{} || next != end) {
        throw std::invalid_argument(
            std::string(DEVICE_OPTION) + " expects an index from 0 to 4294967295"
        );
    }
    device.index = index;
    return device;
}

std::optional<ComponentArguments> parse_component_arguments(std::span<const char * const> arguments
) {
    if (arguments.size() < 2 || !is_option_value(arguments.front()) ||
        !is_option_value(arguments.back())) {
        return std::nullopt;
    }
    ComponentArguments result{ .source    = arguments.back(),
                               .component = arguments.front(),
                               .tensor    = std::nullopt };
    arguments       = arguments.subspan(1, arguments.size() - 2);
    bool seen_limit = false;
    while (!arguments.empty()) {
        if (arguments.size() < 2 || !is_option_value(arguments[1])) {
            return std::nullopt;
        }
        const std::string_view option = arguments[0];
        if (option == "--tensor" && !result.tensor) {
            result.tensor = arguments[1];
        } else if (option == "--max-tensor-mib" && !seen_limit) {
            result.max_tensor_bytes = parse_mib(option, arguments[1]);
            seen_limit              = true;
        } else {
            return std::nullopt;
        }
        arguments = arguments.subspan(2);
    }
    if (seen_limit && !result.tensor) {
        return std::nullopt;
    }
    return result;
}

std::optional<TokenizeArguments> parse_tokenize_arguments(std::span<const char * const> arguments) {
    if (arguments.size() != 2 && arguments.size() != 3) {
        return std::nullopt;
    }

    const bool decode_only = arguments.size() == 3;
    if (decode_only && std::string_view{ arguments.back() } != DECODE_OPTION) {
        return std::nullopt;
    }

    return TokenizeArguments{
        .source = arguments[0],
        .text   = arguments[1],
        .output = decode_only ? TokenizeOutput::DecodedText : TokenizeOutput::Json,
    };
}

std::optional<ServeArguments> parse_serve_arguments(std::span<const char * const> arguments) {
    if (arguments.empty()) {
        return std::nullopt;
    }
    const std::string_view first = arguments.front();
    if (first != SERVE_COMMAND && first != LOG_KV_CACHE_SHORT && first != VERBOSE_SHORT &&
        !first.starts_with("--")) {
        return std::nullopt;
    }

    ServeArguments result{ .port = DEFAULT_WEBSOCKET_PORT, .model = std::nullopt };
    std::array<bool, SERVE_OPTIONS.size()> seen_options{};
    bool                                   serve_seen        = false;
    bool                                   log_kv_cache_seen = false;
    while (!arguments.empty()) {
        if (consume_memory_option(arguments, result.memory)) {
            continue;
        }
        const std::string_view token = arguments.front();
        if (token == SERVE_COMMAND || token == "--serve") {
            if (serve_seen) {
                throw std::invalid_argument("Specify the serve command only once");
            }
            serve_seen = true;
            arguments  = arguments.subspan(1);
            continue;
        }
        if (token == LOG_KV_CACHE_OPTION || token == LOG_KV_CACHE_SHORT) {
            if (log_kv_cache_seen) {
                throw std::invalid_argument(
                    "Specify " + std::string(LOG_KV_CACHE_OPTION) + " only once"
                );
            }
            log_kv_cache_seen            = true;
            arguments                    = arguments.subspan(1);
            const std::string_view value = arguments.empty() ? "" : arguments.front();
            if (value == "true" || value == "false") {
                result.log_kv_cache = value == "true";
                arguments           = arguments.subspan(1);
            }
            continue;
        }
        if (is_verbose_option(token)) {
            if (result.verbose) {
                throw std::invalid_argument(
                    "Specify " + std::string(VERBOSE_OPTION) + " only once"
                );
            }
            result.verbose = true;
            arguments      = arguments.subspan(1);
            continue;
        }

        const decltype(SERVE_OPTIONS)::const_iterator option =
            std::ranges::find(SERVE_OPTIONS, token, &ServeOption::name);
        if (option == SERVE_OPTIONS.end()) {
            throw std::invalid_argument("Unknown serve option '" + std::string(token) + "'");
        }
        const auto index = static_cast<std::size_t>(option - SERVE_OPTIONS.begin());
        if (seen_options[index]) {
            throw std::invalid_argument("Specify " + std::string(option->name) + " only once");
        }

        if (arguments.size() < 2 || !is_option_value(arguments[1]) ||
            arguments[1] == LOG_KV_CACHE_SHORT || arguments[1] == VERBOSE_SHORT) {
            throw std::invalid_argument(
                std::string(option->name) + " expects <" + std::string(option->value_label) + ">"
            );
        }
        option->read(result, arguments[1]);
        seen_options[index] = true;
        arguments           = arguments.subspan(2);
    }
    if (!serve_seen) {
        throw std::invalid_argument("Expected the serve command with these options");
    }
    if (!result.model && result.format != model::WeightFormat::Fp32) {
        throw std::invalid_argument("This projection mode requires --model");
    }
    result.device = weight_device(result.device, result.format);
    return result;
}

std::optional<EngineArguments> parse_engine_arguments(std::span<const char * const> arguments) {
    if (arguments.empty()) {
        return std::nullopt;
    }

    const std::string_view endpoint = arguments.front();
    if (endpoint == "--automatic") {
        return parse_automatic_engine_arguments(arguments.subspan(1));
    }

    if (arguments.size() > 2 || !is_option_value(endpoint)) {
        return std::nullopt;
    }

    const bool print_submit = arguments.size() == 2;
    if (print_submit && std::string_view{ arguments[1] } != PRINT_SUBMIT_OPTION) {
        return std::nullopt;
    }
    return EngineArguments{ .endpoint     = arguments[0],
                            .print_submit = print_submit,
                            .model        = std::nullopt };
}

std::optional<GatewayArguments> parse_gateway_arguments(std::span<const char * const> arguments) {
    if (arguments.size() != 3 && arguments.size() != 4) {
        return std::nullopt;
    }

    auto timeout = DEFAULT_GATEWAY_TIMEOUT;
    if (arguments.size() == 4) {
        timeout = parse_timeout(arguments[3]);
    }

    return GatewayArguments{
        .engine_endpoint = arguments[0],
        .request = {
            .request_id = protocol::EngineRequestId{arguments[1]},
            .prompt = arguments[2],
        },
        .timeout = timeout,
    };
}

}  // namespace duckinfer::cli
