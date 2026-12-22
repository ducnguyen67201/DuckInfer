#include "generate_tokens.hpp"

#include "arguments.hpp"
#include "checkpoint_source.hpp"
#include "engine/execution/model_runner.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/device.hpp"
#include "model/family_config.hpp"
#include "sampling/sampling_config.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <ios>
#include <iostream>
#include <locale>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace duckinfer::cli {
namespace {

template <typename UInt> UInt read_unsigned(std::string_view text, const char * diagnostic) {
    UInt         value       = 0;
    const auto * begin       = text.data();
    const auto * end         = begin + text.size();
    const auto [next, error] = std::from_chars(begin, end, value);
    if (error != std::errc{} || next != end) {
        throw std::invalid_argument(diagnostic);
    }
    return value;
}

double read_real(std::string_view text, const char * diagnostic) {
    std::istringstream input{ std::string(text) };
    input.imbue(std::locale::classic());
    double value = 0;
    if (!(input >> std::noskipws >> value) || !input.eof() || !std::isfinite(value)) {
        throw std::invalid_argument(diagnostic);
    }
    return value;
}

struct GenerationOptions {
    model::WeightFormat       format = model::WeightFormat::Fp32;
    SamplingConfig            sampling;
    model::DeviceSpec         device{ .kind = model::DeviceKind::Auto };
    model::cpu::MemoryOptions memory{};
};

struct GenerationOption {
    std::string_view name;
    void (*apply)(GenerationOptions & options, std::string_view value);
};

constexpr std::array GENERATION_OPTIONS{
    GenerationOption{ QUANTIZATION_OPTION,
                      [](GenerationOptions & args, std::string_view value) {
                          args.format = parse_quantization(value);
                      } },
    GenerationOption{
        DEVICE_OPTION,
        [](GenerationOptions & options, std::string_view value) {
            options.device = parse_device(value);
        },
    },
    GenerationOption{
        "--temperature",
        [](GenerationOptions & options, std::string_view value) {
            options.sampling.temperature =
                read_real(value, "--temperature expects a finite number");
        },
    },
    GenerationOption{
        "--top-k",
        [](GenerationOptions & options, std::string_view value) {
            options.sampling.top_k = read_unsigned<std::uint32_t>(
                value,
                "--top-k expects an integer from 0 to 4294967295"
            );
        },
    },
    GenerationOption{
        "--min-p",
        [](GenerationOptions & options, std::string_view value) {
            options.sampling.min_p = read_real(value, "--min-p expects a finite number");
        },
    },
    GenerationOption{
        "--top-p",
        [](GenerationOptions & options, std::string_view value) {
            options.sampling.top_p = read_real(value, "--top-p expects a finite number");
        },
    },
    GenerationOption{
        "--repetition-penalty",
        [](GenerationOptions & options, std::string_view value) {
            options.sampling.repetition_penalty =
                read_real(value, "--repetition-penalty expects a finite positive number");
        },
    },
    GenerationOption{
        "--seed",
        [](GenerationOptions & options, std::string_view value) {
            options.sampling.seed =
                read_unsigned<std::uint64_t>(value, "--seed expects an unsigned 64-bit integer");
        },
    },
};

GenerationOptions parse_generation_options(std::span<const char * const> arguments) {
    GenerationOptions                           options{};
    std::array<bool, GENERATION_OPTIONS.size()> seen{};
    while (!arguments.empty()) {
        if (consume_memory_option(arguments, options.memory)) {
            continue;
        }
        const std::string_view                             name{ arguments.front() };
        const decltype(GENERATION_OPTIONS)::const_iterator option =
            std::ranges::find(GENERATION_OPTIONS, name, &GenerationOption::name);
        if (option == GENERATION_OPTIONS.end()) {
            throw std::invalid_argument(
                "Unknown generate-tokens option '" + std::string(name) + "'"
            );
        }
        const auto index = static_cast<std::size_t>(option - GENERATION_OPTIONS.begin());
        if (seen[index]) {
            throw std::invalid_argument("Specify " + std::string(name) + " only once");
        }
        if (arguments.size() < 2 || !is_option_value(arguments[1])) {
            throw std::invalid_argument(std::string(name) + " expects a value");
        }
        option->apply(options, arguments[1]);
        seen[index] = true;
        arguments   = arguments.subspan(2);
    }
    validate_sampling_config(options.sampling);
    return options;
}

}  // namespace

bool generate_tokens(std::span<const char * const> arguments, std::ostream & out) {
    if (!arguments.empty() && arguments.front() == MODEL_OPTION) {
        arguments = arguments.subspan(1);
        if (arguments.empty() || !is_option_value(arguments.front())) {
            throw std::invalid_argument("--model expects <directory | owner/model>");
        }
    }
    if (arguments.size() < 3 || std::string_view{ arguments.front() }.empty()) {
        return false;
    }
    if (std::ranges::any_of(arguments.subspan(1), [](std::string_view argument) {
            return argument == MODEL_OPTION;
        })) {
        throw std::invalid_argument(
            "Specify the model only once with --model or a positional argument"
        );
    }

    constexpr auto TOKEN_BUDGET_ERROR =
        "max-new-tokens must be a positive integer from 1 to 4294967295";
    const auto token_budget = read_unsigned<std::uint32_t>(arguments[1], TOKEN_BUDGET_ERROR);
    if (token_budget == 0) {
        throw std::invalid_argument(TOKEN_BUDGET_ERROR);
    }

    auto                       remaining = arguments.subspan(2);
    std::vector<std::uint32_t> prompt;
    prompt.reserve(remaining.size());
    while (!remaining.empty() && !std::string_view{ remaining.front() }.starts_with("--")) {
        prompt.push_back(read_unsigned<std::uint32_t>(
            remaining.front(),
            "token-id must be an integer from 0 to 4294967295"
        ));
        remaining = remaining.subspan(1);
    }
    if (prompt.empty()) {
        throw std::invalid_argument("generate-tokens needs at least one token ID before options");
    }
    auto options   = parse_generation_options(remaining);
    options.device = weight_device(options.device, options.format);

    require_decoder_device(options.device);
    auto       selected_device = options.device;
    const auto check_config    = [&](const model::FamilyConfig & config) {
        selected_device = resolve_decoder_device(config, options.device, options.format);
    };
    auto checkpoint =
        load_generation_checkpoint(std::filesystem::path{ arguments[0] }, check_config).checkpoint;
    ModelRunner runner(*checkpoint, selected_device, options.format);
    checkpoint.reset();
    if (const auto plan = runner.configure_kv_memory(options.memory, 0, false)) {
        std::cerr << plan->diagnostics << '\n';
    }
    const auto result = nlohmann::json::object({
        { "token_ids", runner.generate(prompt, token_budget, options.sampling) },
    });
    out << result.dump() << '\n';
    return true;
}

}  // namespace duckinfer::cli
