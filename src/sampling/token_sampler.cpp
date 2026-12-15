#include "sampling/token_sampler.hpp"

#include "sampling/sampling_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace duckinfer {
namespace {

struct WeightedToken {
    std::uint32_t id;
    double        weight;
};

template <typename Score> std::uint32_t best_token(std::span<const Score> logits) {
    std::uint32_t best = 0;
    for (std::size_t token = 0; token < logits.size(); ++token) {
        if (!std::isfinite(logits[token])) {
            throw std::runtime_error("Decoder produced invalid logits");
        }
        if (logits[token] > logits[best]) {
            best = static_cast<std::uint32_t>(token);
        }
    }
    return best;
}

template <typename Tokens, typename RandomFraction>
std::uint32_t draw_token(const Tokens & tokens, RandomFraction random_fraction) {
    double        total           = 0.0;
    std::uint32_t last            = 0;
    std::size_t   positive_tokens = 0;
    for (const auto token : tokens) {
        if (token.weight > 0.0) {
            total += token.weight;
            last = token.id;
            ++positive_tokens;
        }
    }

    if (positive_tokens == 1) {
        return last;
    }

    auto target = random_fraction() * total;
    for (const auto token : tokens) {
        if (target < token.weight) {
            return token.id;
        }
        target -= token.weight;
    }
    return last;
}

void apply_top_p(std::vector<WeightedToken> & tokens, double top_p) {
    double total = 0.0;
    for (const auto & token : tokens) {
        total += token.weight;
    }

    const auto cutoff     = top_p * total;
    double     cumulative = 0.0;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        cumulative += tokens[index].weight;
        if (cumulative >= cutoff) {
            tokens.resize(index + 1);
            return;
        }
    }
}

template <typename Score>
std::vector<WeightedToken> rank_top_k(std::span<const Score> logits, std::size_t keep) {
    std::vector<WeightedToken> tokens(logits.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        tokens[index].id = static_cast<std::uint32_t>(index);
    }

    const auto higher_score = [logits](const WeightedToken & left, const WeightedToken & right) {
        if (logits[left.id] != logits[right.id]) {
            return logits[left.id] > logits[right.id];
        }
        return left.id < right.id;
    };
    if (keep < tokens.size()) {
        std::ranges::partial_sort(
            tokens,
            std::next(tokens.begin(), static_cast<std::ptrdiff_t>(keep)),
            higher_score
        );
        tokens.resize(keep);
    } else {
        std::ranges::sort(tokens, higher_score);
    }
    return tokens;
}

double temperature_weight(double score, double maximum, double temperature) {
    // Subtract before scaling so the maximum has weight 1 even at tiny temperatures.
    const auto difference = score - maximum;
    const auto scaled     = std::isfinite(difference) ? difference / temperature :
                                                        (score / temperature) - (maximum / temperature);
    return std::exp(scaled);
}

template <typename Weight, typename RandomFraction>
std::uint32_t draw_unranked_tokens(std::size_t count, Weight weight, RandomFraction draw) {
    const auto make_candidate = [weight](std::size_t index) {
        const auto id = static_cast<std::uint32_t>(index);
        return WeightedToken{ id, weight(id) };
    };
    const auto token_ids = std::views::iota(std::size_t{ 0 }, count);
    return draw_token(token_ids | std::views::transform(make_candidate), draw);
}

template <typename Score, typename RandomFraction>
std::uint32_t
sample_token(std::span<const Score> logits, const SamplingConfig & config, RandomFraction draw) {
    const auto best        = best_token(logits);
    const auto temperature = effective_temperature(config);
    const auto top_k       = config.top_k.value_or(0);
    if (temperature == 0.0 || top_k == 1 || logits.size() == 1) {
        return best;
    }

    const auto max_score          = static_cast<double>(logits[best]);
    const auto min_p              = config.min_p.value_or(0.0);
    const auto weight_after_min_p = [logits, max_score, temperature, min_p](std::uint32_t id) {
        const auto weight =
            temperature_weight(static_cast<double>(logits[id]), max_score, temperature);
        return weight >= min_p ? weight : 0.0;
    };

    const auto candidate_count =
        top_k == 0 ? logits.size() : std::min(logits.size(), static_cast<std::size_t>(top_k));
    const auto top_p = config.top_p.value_or(1.0);
    if (candidate_count == logits.size() && top_p == 1.0) {
        return draw_unranked_tokens(logits.size(), weight_after_min_p, draw);
    }

    auto candidates = rank_top_k(logits, candidate_count);
    for (auto & candidate : candidates) {
        candidate.weight = weight_after_min_p(candidate.id);
    }
    if (top_p < 1.0) {
        apply_top_p(candidates, top_p);
    }
    return draw_token(candidates, draw);
}

}  // namespace

TokenSampler::TokenSampler(SamplingConfig config, std::span<const std::uint32_t> prompt) :
    config_(config) {
    validate_sampling_config(config_);
    if (config_.repetition_penalty.value_or(1.0) != 1.0) {
        seen_tokens_.insert(prompt.begin(), prompt.end());
    }
}

std::uint32_t TokenSampler::select(std::span<const float> logits, std::size_t vocabulary_size) {
    if (logits.empty() || logits.size() != vocabulary_size ||
        !std::in_range<std::uint32_t>(logits.size() - 1)) {
        throw std::runtime_error("Decoder produced invalid logits");
    }
    const auto draw = [this] {
        return random_fraction();
    };
    const auto penalty = config_.repetition_penalty.value_or(1.0);
    if (penalty == 1.0) {
        return sample_token(logits, config_, draw);
    }

    adjusted_logits_.assign(logits.begin(), logits.end());
    for (const auto id : seen_tokens_) {
        if (id >= vocabulary_size) {
            throw std::out_of_range("Repetition history contains a token outside the vocabulary");
        }
        auto & score = adjusted_logits_[id];
        if (std::isfinite(score)) {
            const auto adjusted = score < 0.0 ? score * penalty : score / penalty;
            score               = std::clamp(
                adjusted,
                std::numeric_limits<double>::lowest(),
                std::numeric_limits<double>::max()
            );
        }
    }
    const auto token = sample_token(std::span<const double>(adjusted_logits_), config_, draw);
    seen_tokens_.insert(token);
    return token;
}

double TokenSampler::random_fraction() {
    if (!generator_.has_value()) {
        if (config_.seed.has_value()) {
            generator_.emplace(*config_.seed);
        } else {
            std::random_device entropy;
            std::seed_seq      seed{ entropy(), entropy(), entropy(), entropy() };
            generator_.emplace(seed);
        }
    }

    // Use the 53 high bits to produce a double in [0, 1).
    constexpr unsigned int DISCARDED_BITS = 11;
    constexpr double       FRACTION_SCALE = 0x1.0p-53;
    return static_cast<double>((*generator_)() >> DISCARDED_BITS) * FRACTION_SCALE;
}

}  // namespace duckinfer
