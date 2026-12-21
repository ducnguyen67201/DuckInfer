#ifndef DUCKINFER_CLI_ARGUMENTS_HPP
#define DUCKINFER_CLI_ARGUMENTS_HPP

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/device.hpp"
#include "model/weight_format.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::cli {

// Shared flags and value checks for commands that load a model.
inline constexpr std::string_view QUANTIZATION_OPTION = "--quantization";
model::WeightFormat               parse_quantization(std::string_view value);
model::DeviceSpec weight_device(model::DeviceSpec device, model::WeightFormat format);
inline constexpr std::string_view DEVICE_OPTION = "--device";
inline constexpr std::string_view MODEL_OPTION  = "--model";

constexpr bool is_option_value(std::string_view value) {
    return !value.empty() && !value.starts_with("--");
}

// The serve command starts a gateway on this port and passes model settings to its engine.
struct ServeArguments {
    std::uint16_t              port;
    std::optional<std::string> model;
    model::DeviceSpec          device{ .kind = model::DeviceKind::Auto };
    bool                       log_kv_cache = true;
    bool                       verbose      = false;
    model::cpu::MemoryOptions  memory{};
    model::WeightFormat        format = model::WeightFormat::Fp32;
};

// An explicit endpoint selects standalone mode. A supervised engine announces its own endpoint.
struct EngineArguments {
    std::optional<std::string> endpoint;
    bool                       print_submit;
    std::optional<std::string> model;
    model::DeviceSpec          device{ .kind = model::DeviceKind::Auto };
    bool                       log_kv_cache = false;
    bool                       verbose      = false;
    model::cpu::MemoryOptions  memory{};
    model::WeightFormat        format = model::WeightFormat::Fp32;
};

// One gateway submission and the time allowed for the engine to reply.
struct GatewayArguments {
    std::string               engine_endpoint;
    protocol::Submit          request;
    std::chrono::milliseconds timeout;
};

// Tokenization can print the decoded text alone or include token IDs in a JSON response.
enum class TokenizeOutput : std::uint8_t {
    Json,
    DecodedText
};

// Component inspection reads headers only unless the caller names a tensor.
struct ComponentArguments {
    std::filesystem::path           source;
    std::string_view                component;
    std::optional<std::string_view> tensor;
    std::size_t                     max_tensor_bytes = 128U << 20U;
};

// Both views borrow the original command-line strings.
struct TokenizeArguments {
    std::string_view source;
    std::string_view text;
    TokenizeOutput   output;
};

// General help and the detailed syntax for generating from raw token IDs.
void print_usage(std::ostream & out, const terminal_color::Palette & palette);
void print_generate_tokens_usage(std::ostream & out, const terminal_color::Palette & palette);

// Consume a CPU memory flag and its value, or leave unrelated arguments untouched.
bool consume_memory_option(
    std::span<const char * const> & arguments,
    model::cpu::MemoryOptions &     memory
);
// Forward the selected memory limits when launching the engine process.
std::vector<std::string> format_memory_options(const model::cpu::MemoryOptions & memory);

// Convert command-line values into typed options before starting the requested command.
model::DeviceSpec                 parse_device(std::string_view value);
std::optional<ComponentArguments> parse_component_arguments(std::span<const char * const> arguments
);
std::optional<TokenizeArguments>  parse_tokenize_arguments(std::span<const char * const> arguments);

// Returns nullopt for other commands and reports invalid serve options by name.
std::optional<ServeArguments> parse_serve_arguments(std::span<const char * const> arguments);

std::optional<EngineArguments> parse_engine_arguments(std::span<const char * const> arguments);

std::optional<GatewayArguments> parse_gateway_arguments(std::span<const char * const> arguments);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_ARGUMENTS_HPP
