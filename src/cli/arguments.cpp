#include "arguments.hpp"

#include "../protocol/messages.hpp"

#include <charconv>
#include <chrono>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace duckinfer::cli {
namespace {

constexpr auto default_gateway_timeout = std::chrono::milliseconds{ 2'000 };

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
        << "  duckinfer engine <ipc-endpoint> [--print-submit]\n"
        << "  duckinfer gateway <ipc-endpoint> <request-id> <prompt> [timeout-ms]\n";
}

std::optional<EngineArguments> parse_engine_arguments(std::span<const char * const> arguments) {
    if (arguments.size() != 1 && arguments.size() != 2) {
        return std::nullopt;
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

    auto timeout = default_gateway_timeout;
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
