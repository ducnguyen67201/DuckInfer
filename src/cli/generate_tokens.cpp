#include "generate_tokens.hpp"

#include "arguments.hpp"
#include "checkpoint_source.hpp"
#include "engine/model_runner.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>
#include <span>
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

}  // namespace

void generate_tokens(std::span<const char * const> arguments, std::ostream & out) {
    if (!arguments.empty() && arguments.front() == MODEL_OPTION) {
        arguments = arguments.subspan(1);
        if (arguments.empty() || !is_option_value(arguments.front())) {
            throw std::invalid_argument("--model expects <directory | owner/model>");
        }
    }
    if (arguments.size() < 3 || std::string_view{ arguments.front() }.empty()) {
        throw std::invalid_argument(std::string("Usage: ") + GENERATE_TOKENS_USAGE);
    }
    if (std::ranges::any_of(arguments.subspan(1), [](std::string_view argument) { return argument == MODEL_OPTION; })) {
        throw std::invalid_argument("Specify the model only once with --model or a positional argument");
    }

    constexpr auto TOKEN_BUDGET_ERROR = "max-new-tokens must be a positive integer from 1 to 4294967295";
    const auto     token_budget       = read_unsigned<std::uint32_t>(arguments[1], TOKEN_BUDGET_ERROR);
    if (token_budget == 0) {
        throw std::invalid_argument(TOKEN_BUDGET_ERROR);
    }

    auto                       remaining = arguments.subspan(2);
    std::vector<std::uint32_t> prompt;
    prompt.reserve(remaining.size());
    while (!remaining.empty() && !std::string_view{ remaining.front() }.starts_with("--")) {
        prompt.push_back(
            read_unsigned<std::uint32_t>(remaining.front(), "token-id must be an integer from 0 to 4294967295"));
        remaining = remaining.subspan(1);
    }
    if (prompt.empty()) {
        throw std::invalid_argument("generate-tokens needs at least one token ID");
    }
    if (!remaining.empty()) {
        throw std::invalid_argument("Unknown generate-tokens option '" + std::string(remaining.front()) + "'");
    }

    auto checkpoint = load_generation_checkpoint(std::filesystem::path{ arguments[0] }, require_cpu_support);
    const ModelRunner runner(*checkpoint);
    checkpoint.reset();
    const auto result = nlohmann::json::object({
        { "token_ids", runner.generate(prompt, token_budget) },
    });
    out << result.dump() << '\n';
}

}  // namespace duckinfer::cli
