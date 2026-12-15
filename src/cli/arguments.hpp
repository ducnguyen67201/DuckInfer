#ifndef DUCKINFER_CLI_ARGUMENTS_HPP
#define DUCKINFER_CLI_ARGUMENTS_HPP

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/device.hpp"

#include <chrono>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::cli {

inline constexpr std::string_view DEVICE_OPTION = "--device";
inline constexpr std::string_view MODEL_OPTION  = "--model";

constexpr bool is_option_value(std::string_view value) {
    return !value.empty() && !value.starts_with("--");
}

struct ServeArguments {
    std::uint16_t              port;
    std::optional<std::string> model;
    model::DeviceSpec          device{ .kind = model::DeviceKind::Auto };
    bool                       log_kv_cache = true;
    bool                       verbose      = false;
    model::cpu::MemoryOptions  memory{};
};

struct EngineArguments {
    std::optional<std::string> endpoint;
    bool                       print_submit;
    std::optional<std::string> model;
    model::DeviceSpec          device{ .kind = model::DeviceKind::Auto };
    bool                       log_kv_cache = false;
    bool                       verbose      = false;
    model::cpu::MemoryOptions  memory{};
};

struct GatewayArguments {
    std::string               engine_endpoint;
    protocol::Submit          request;
    std::chrono::milliseconds timeout;
};

enum class TokenizeOutput : std::uint8_t {
    Json,
    DecodedText
};

struct TokenizeArguments {
    std::string_view source;
    std::string_view text;
    TokenizeOutput   output;
};

void print_usage(std::ostream & out, const terminal_color::Palette & palette);
void print_generate_tokens_usage(std::ostream & out, const terminal_color::Palette & palette);

// Consume a CPU memory flag and its value, or leave unrelated arguments untouched.
bool consume_memory_option(
    std::span<const char * const> & arguments,
    model::cpu::MemoryOptions &     memory
);
std::vector<std::string> format_memory_options(const model::cpu::MemoryOptions & memory);

model::DeviceSpec                parse_device(std::string_view value);
std::optional<TokenizeArguments> parse_tokenize_arguments(std::span<const char * const> arguments);

// Returns nullopt for other commands and reports invalid serve options by name.
std::optional<ServeArguments> parse_serve_arguments(std::span<const char * const> arguments);

std::optional<EngineArguments> parse_engine_arguments(std::span<const char * const> arguments);

std::optional<GatewayArguments> parse_gateway_arguments(std::span<const char * const> arguments);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_ARGUMENTS_HPP
