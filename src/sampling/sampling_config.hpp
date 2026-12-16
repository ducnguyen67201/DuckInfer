#ifndef DUCKINFER_SAMPLING_SAMPLING_CONFIG_HPP
#define DUCKINFER_SAMPLING_SAMPLING_CONFIG_HPP

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace duckinfer {

// Options for choosing the next token. An absent field leaves room for a model default.
struct SamplingConfig {
    std::optional<double>        temperature        = std::nullopt;
    std::optional<std::uint32_t> top_k              = std::nullopt;
    std::optional<double>        min_p              = std::nullopt;
    std::optional<double>        top_p              = std::nullopt;
    std::optional<std::uint64_t> seed               = std::nullopt;
    std::optional<double>        repetition_penalty = std::nullopt;

    friend bool operator==(const SamplingConfig &, const SamplingConfig &) = default;
};

// If temperature is omitted, use 1.0 with an active filter and 0.0 for greedy selection otherwise.
inline double effective_temperature(const SamplingConfig & config) {
    const bool has_filter = config.top_k.value_or(0) != 0 || config.min_p.value_or(0.0) > 0.0 ||
                            config.top_p.value_or(1.0) < 1.0;
    return config.temperature.value_or(has_filter ? 1.0 : 0.0);
}

// Reject nonfinite and out-of-range values before the sampler uses them.
inline void validate_sampling_config(const SamplingConfig & config) {
    if (config.temperature && (!std::isfinite(*config.temperature) || *config.temperature < 0.0)) {
        throw std::invalid_argument("temperature must be a finite nonnegative number");
    }
    if (config.min_p &&
        (!std::isfinite(*config.min_p) || *config.min_p < 0.0 || *config.min_p > 1.0)) {
        throw std::invalid_argument("min_p must be a finite number in [0, 1]");
    }
    if (config.top_p &&
        (!std::isfinite(*config.top_p) || *config.top_p <= 0.0 || *config.top_p > 1.0)) {
        throw std::invalid_argument("top_p must be a finite number in (0, 1]");
    }
    if (config.repetition_penalty &&
        (!std::isfinite(*config.repetition_penalty) || *config.repetition_penalty <= 0.0)) {
        throw std::invalid_argument("repetition_penalty must be a finite positive number");
    }
}

// Apply overrides field by field. An explicit zero still overrides the model's value.
inline SamplingConfig merge_sampling_config(
    const SamplingConfig & model_defaults,
    const SamplingConfig & request_overrides
) {
    return {
        .temperature = request_overrides.temperature ? request_overrides.temperature :
                                                       model_defaults.temperature,
        .top_k       = request_overrides.top_k ? request_overrides.top_k : model_defaults.top_k,
        .min_p       = request_overrides.min_p ? request_overrides.min_p : model_defaults.min_p,
        .top_p       = request_overrides.top_p ? request_overrides.top_p : model_defaults.top_p,
        .seed        = request_overrides.seed ? request_overrides.seed : model_defaults.seed,
        .repetition_penalty = request_overrides.repetition_penalty ?
                                  request_overrides.repetition_penalty :
                                  model_defaults.repetition_penalty,
    };
}
}  // namespace duckinfer

#endif  // DUCKINFER_SAMPLING_SAMPLING_CONFIG_HPP
