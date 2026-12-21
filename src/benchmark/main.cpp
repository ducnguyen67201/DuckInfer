#include "storage/filesystem.hpp"
#include "stream.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <ratio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace duckinfer::benchmark {
namespace {

using Clock  = std::chrono::steady_clock;
using Json   = nlohmann::json;
using Stream = std::optional<TokenUsage> (*)(const StreamRequest &, const TextSink &);

constexpr std::string_view USAGE = "Usage: duckinfer-bench <duckinfer|vllm> <port> <workload.json>\n";

struct Target {
    std::string_view name;
    Stream           stream;
    bool             sends_output_cap;
};

struct Workload {
    std::string               model;
    std::string               revision;
    std::vector<std::string>  prompts;
    std::uint32_t             max_output_tokens;
    std::size_t               warmup_requests;
    std::chrono::milliseconds timeout;
};

struct RequestResult {
    std::string               id;
    std::string               error;
    std::vector<double>       text_chunk_times_ms;
    std::optional<TokenUsage> usage;
    double                    elapsed_ms = 0;
};

Target select_target(std::string_view name) {
    if (name == "duckinfer") {
        return { name, stream_duckinfer, false };
    }
    if (name == "vllm") {
        return { name, stream_vllm, true };
    }
    throw std::invalid_argument("Target must be duckinfer or vllm");
}

std::uint16_t read_port(std::string_view input) {
    std::uint16_t port       = 0;
    const auto *  begin      = input.data();
    const auto *  end        = begin + input.size();
    const auto [next, error] = std::from_chars(begin, end, port);
    if (error != std::errc{} || next != end || port == 0) {
        throw std::invalid_argument("Port must be an integer from 1 to 65535");
    }
    return port;
}

std::uint32_t read_count(const Json & settings, const char * field) {
    const auto & value = settings.at(field);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string(field) + " must be a non-negative 32-bit integer");
    }
    return value.get<std::uint32_t>();
}

Workload read_workload(const std::filesystem::path & path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not open workload '" + storage::path_to_utf8(path) + "'");
    }

    const auto settings = Json::parse(file);
    Workload   workload{
          .model             = settings.at("model").get<std::string>(),
          .revision          = settings.at("revision").get<std::string>(),
          .prompts           = settings.at("prompts").get<std::vector<std::string>>(),
          .max_output_tokens = read_count(settings, "max_output_tokens"),
          .warmup_requests   = read_count(settings, "warmup_requests"),
          .timeout           = std::chrono::milliseconds{ read_count(settings, "timeout_ms") },
    };

    if (workload.model.empty() || workload.revision.empty() || workload.prompts.empty()) {
        throw std::invalid_argument("Workload must include a model, revision, and at least one prompt");
    }
    if (workload.max_output_tokens == 0 || workload.timeout.count() == 0) {
        throw std::invalid_argument("max_output_tokens and timeout_ms must be positive");
    }
    return workload;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

RequestResult run_request(const Target &   target,
                          std::uint16_t    port,
                          const Workload & workload,
                          std::string      id,
                          std::string_view prompt) {
    RequestResult       result{ .id = std::move(id) };
    const StreamRequest request{
        .id                = result.id,
        .prompt            = prompt,
        .model             = workload.model,
        .max_output_tokens = workload.max_output_tokens,
        .port              = port,
        .timeout           = workload.timeout,
    };

    const auto start = Clock::now();
    try {
        result.usage = target.stream(request, [&](std::string_view text) {
            if (!text.empty()) {
                result.text_chunk_times_ms.push_back(elapsed_ms(start));
            }
        });
        if (result.text_chunk_times_ms.empty()) {
            result.error = "Stream finished without visible text";
        }
    } catch (const std::exception & error) {
        result.error = error.what();
    }
    result.elapsed_ms = elapsed_ms(start);
    return result;
}

Json latency_percentiles(std::vector<double> samples) {
    if (samples.empty()) {
        return nullptr;
    }
    std::ranges::sort(samples);
    const auto nearest_rank = [&](double fraction) {
        const auto rank = static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(samples.size())));
        return samples.at(rank - 1);
    };
    return Json{
        { "samples", samples.size()     },
        { "p50",     nearest_rank(0.5)  },
        { "p95",     nearest_rank(0.95) },
    };
}

Json summarize(std::span<const RequestResult> results, double duration_ms) {
    std::vector<double> first_text;
    std::vector<double> completion;
    std::vector<double> text_gaps;
    double              output_tokens         = 0;
    bool                has_all_output_counts = true;

    for (const auto & result : results) {
        if (!result.error.empty()) {
            continue;
        }
        const auto & times = result.text_chunk_times_ms;
        first_text.push_back(times.front());
        completion.push_back(result.elapsed_ms);
        for (std::size_t i = 1; i < times.size(); ++i) {
            text_gaps.push_back(times[i] - times[i - 1]);
        }
        if (const auto usage = result.usage) {
            output_tokens += static_cast<double>(usage->output_tokens);
        } else {
            has_all_output_counts = false;
        }
    }

    Json output_rate;
    if (has_all_output_counts && !completion.empty()) {
        const double seconds =
            std::chrono::duration<double>(std::chrono::duration<double, std::milli>(duration_ms)).count();
        output_rate = output_tokens / seconds;
    }
    return Json{
        { "successful_requests",                 completion.size()                          },
        { "failed_requests",                     results.size() - completion.size()         },
        { "measurement_duration_ms",             duration_ms                                },
        { "first_visible_text_ms",               latency_percentiles(std::move(first_text)) },
        { "end_to_end_ms",                       latency_percentiles(std::move(completion)) },
        { "text_chunk_gap_ms",                   latency_percentiles(std::move(text_gaps))  },
        { "successful_output_tokens_per_second", std::move(output_rate)                     },
    };
}

Json request_report(const RequestResult & result) {
    Json report{
        { "request_id",          result.id                                                 },
        { "error",               result.error.empty() ? Json(nullptr) : Json(result.error) },
        { "end_to_end_ms",       result.elapsed_ms                                         },
        { "text_chunk_times_ms", result.text_chunk_times_ms                                },
        { "prompt_tokens",       nullptr                                                   },
        { "output_tokens",       nullptr                                                   },
    };
    if (result.usage) {
        report["prompt_tokens"] = result.usage->prompt_tokens;
        report["output_tokens"] = result.usage->output_tokens;
    }
    return report;
}

int run_benchmark(const Target & target, std::uint16_t port, const std::filesystem::path & workload_path) {
    const auto workload = read_workload(workload_path);
    for (std::size_t i = 0; i < workload.warmup_requests; ++i) {
        const auto result = run_request(target, port, workload, "warmup-" + std::to_string(i + 1),
                                        workload.prompts[i % workload.prompts.size()]);
        if (!result.error.empty()) {
            throw std::runtime_error("Warmup failed: " + result.error);
        }
    }

    std::vector<RequestResult> results;
    results.reserve(workload.prompts.size());
    const auto start = Clock::now();
    for (std::size_t i = 0; i < workload.prompts.size(); ++i) {
        results.push_back(run_request(target, port, workload, "request-" + std::to_string(i + 1), workload.prompts[i]));
    }
    const auto duration_ms = elapsed_ms(start);

    Json requests = Json::array();
    for (const auto & result : results) {
        requests.push_back(request_report(result));
    }

    const auto summary = summarize(results, duration_ms);
    const Json report{
        { "target",                 target.name                                                                },
        { "port",                   port                                                                       },
        { "workload",               storage::path_to_utf8(std::filesystem::absolute(workload_path))            },
        { "model",                  workload.model                                                             },
        { "revision",               workload.revision                                                          },
        { "max_output_tokens_sent", target.sends_output_cap ? Json(workload.max_output_tokens) : Json(nullptr) },
        { "warmup_requests",        workload.warmup_requests                                                   },
        { "timeout_ms",             workload.timeout.count()                                                   },
        { "summary",                summary                                                                    },
        { "requests",               std::move(requests)                                                        },
    };
    std::cout << report.dump(2) << '\n';
    return summary.at("failed_requests") == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace
}  // namespace duckinfer::benchmark

int main(int argc, char ** argv) {
    using namespace duckinfer::benchmark;

    const std::span args(argv, static_cast<std::size_t>(argc));
    if (args.size() == 2 && std::string_view(args[1]) == "--help") {
        std::cout << USAGE;
        return EXIT_SUCCESS;
    }
    if (args.size() != 4) {
        std::cerr << USAGE;
        return EXIT_FAILURE;
    }
    try {
        return run_benchmark(select_target(args[1]), read_port(args[2]), std::filesystem::path(args[3]));
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
