#ifndef DUCKINFER_CLI_ARGUMENTS_HPP
#define DUCKINFER_CLI_ARGUMENTS_HPP

#include "../protocol/messages.hpp"

#include <chrono>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>

namespace duckinfer::cli {

struct EngineArguments {
    std::string endpoint;
    bool        print_submit;
};

struct GatewayArguments {
    std::string               engine_endpoint;
    protocol::Submit          request;
    std::chrono::milliseconds timeout;
};

void print_usage(std::ostream & out);

std::optional<EngineArguments> parse_engine_arguments(std::span<const char * const> arguments);

std::optional<GatewayArguments> parse_gateway_arguments(std::span<const char * const> arguments);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_ARGUMENTS_HPP
