#include "arguments.hpp"

#include "../protocol/messages.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace duckinfer::cli {
namespace {

constexpr std::uint16_t DEFAULT_WEBSOCKET_PORT  = 8080;
constexpr auto          DEFAULT_GATEWAY_TIMEOUT = std::chrono::milliseconds{ 2'000 };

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
        << "  duckinfer serve [--port <port>]\n"
        << "  duckinfer engine <ipc-endpoint> [--print-submit]\n"
        << "  duckinfer gateway <ipc-endpoint> <request-id> <prompt> [timeout-ms]\n";
}

std::optional<ServeArguments> parse_serve_arguments(std::span<const char * const> arguments) {
    if (arguments.empty()) {
        return ServeArguments{ .port = DEFAULT_WEBSOCKET_PORT };
    }
    if (arguments.size() != 2 || std::string_view{ arguments[0] } != "--port") {
        return std::nullopt;
    }

    const std::string_view value = arguments[1];
    const auto *           begin = value.data();
    const auto *           end   = begin + value.size();
    std::uint16_t          port  = 0;
    const auto [next, error]     = std::from_chars(begin, end, port);
    if (error != std::errc{} || next != end) {
        throw std::invalid_argument("WebSocket port must be between 0 and 65535");
    }
    return ServeArguments{ .port = port };
}

std::optional<EngineArguments> parse_engine_arguments(std::span<const char * const> arguments) {
    if (arguments.size() != 1 && arguments.size() != 2) {
        return std::nullopt;
    }

    if (arguments.size() == 1 && std::string_view{ arguments[0] } == "--automatic") {
        return EngineArguments{ .endpoint = std::nullopt, .print_submit = false };
    }

    const bool print_submit = arguments.size() == 2;
    if (print_submit && std::string_view{ arguments[1] } != "--print-submit") {
        return std::nullopt;
    }
    return EngineArguments{ .endpoint = arguments[0], .print_submit = print_submit };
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
