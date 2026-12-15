#ifndef DUCKINFER_BENCHMARK_STREAM_HPP
#define DUCKINFER_BENCHMARK_STREAM_HPP

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>

namespace duckinfer::benchmark {

struct StreamRequest {
    std::string_view          id;
    std::string_view          prompt;
    std::string_view          model;
    std::uint32_t             max_output_tokens;
    std::uint16_t             port;
    std::chrono::milliseconds timeout;
};

struct TokenUsage {
    std::uint64_t prompt_tokens;
    std::uint64_t output_tokens;
};

using TextSink = std::function<void(std::string_view)>;

std::optional<TokenUsage> stream_duckinfer(const StreamRequest & request, const TextSink & on_text);
std::optional<TokenUsage> stream_vllm(const StreamRequest & request, const TextSink & on_text);

}  // namespace duckinfer::benchmark

#endif  // DUCKINFER_BENCHMARK_STREAM_HPP
