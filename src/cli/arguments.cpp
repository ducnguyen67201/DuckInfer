#include "arguments.hpp"

#include "../protocol/messages.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace duckinfer::cli {
namespace {

constexpr std::uint16_t DEFAULT_WEBSOCKET_PORT  = 8080;
constexpr auto          DEFAULT_GATEWAY_TIMEOUT = std::chrono::milliseconds{ 2'000 };

std::uint16_t parse_port(std::string_view value) {
    const auto *  begin      = value.data();
    const auto *  end        = begin + value.size();
    std::uint16_t port       = 0;
    const auto [next, error] = std::from_chars(begin, end, port);
    if (error != std::errc{} || next != end) {
        throw std::invalid_argument("WebSocket port must be between 0 and 65535");
    }
    return port;
}

bool is_option_value(std::string_view value) {
    return !value.empty() && !value.starts_with("--");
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

void print_usage(std::ostream & out) {
    out << "Usage:\n"
        << "  duckinfer inspect-checkpoint <directory | owner/model>\n"
        << "  duckinfer models list\n"
        << "  duckinfer models remove <owner/model>\n"
        << "  duckinfer serve [--model <directory | owner/model>] [--port <port>]\n"
        << "  duckinfer engine <ipc-endpoint> [--print-submit]\n"
        << "  duckinfer gateway <ipc-endpoint> <request-id> <prompt> [timeout-ms]\n"
        << "\nPlace --model and --port before or after serve, in either order.\n";
}

std::optional<ServeArguments> parse_serve_arguments(std::span<const char * const> arguments) {
    bool                         serve_seen = false;
    std::optional<std::string>   model;
    std::optional<std::uint16_t> port;
    while (!arguments.empty()) {
        const std::string_view option = arguments.front();
        if (option == "serve" && !serve_seen) {
            serve_seen = true;
            arguments  = arguments.subspan(1);
            continue;
        }
        if (arguments.size() < 2 || !is_option_value(arguments[1])) {
            return std::nullopt;
        }

        const std::string_view value = arguments[1];
        if (option == "--model" && !model) {
            model = std::string(value);
        } else if (option == "--port" && !port) {
            port = parse_port(value);
        } else {
            return std::nullopt;
        }
        arguments = arguments.subspan(2);
    }
    if (!serve_seen) {
        return std::nullopt;
    }
    return ServeArguments{ .port = port.value_or(DEFAULT_WEBSOCKET_PORT), .model = std::move(model) };
}

std::optional<EngineArguments> parse_engine_arguments(std::span<const char * const> arguments) {
    if (arguments.empty()) {
        return std::nullopt;
    }

    const std::string_view endpoint = arguments.front();
    if (endpoint == "--automatic") {
        if (arguments.size() == 1) {
            return EngineArguments{ .endpoint = std::nullopt, .print_submit = false, .model = std::nullopt };
        }
        if (arguments.size() != 3 || std::string_view{ arguments[1] } != "--model" || !is_option_value(arguments[2])) {
            return std::nullopt;
        }
        return EngineArguments{ .endpoint = std::nullopt, .print_submit = false, .model = arguments[2] };
    }

    if (arguments.size() > 2 || !is_option_value(endpoint)) {
        return std::nullopt;
    }

    const bool print_submit = arguments.size() == 2;
    if (print_submit && std::string_view{ arguments[1] } != "--print-submit") {
        return std::nullopt;
    }
    return EngineArguments{ .endpoint = arguments[0], .print_submit = print_submit, .model = std::nullopt };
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
