#include "sampling/token_sampler.hpp"

#include "sampling/sampling_config.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using duckinfer::SamplingConfig;
using duckinfer::TokenSampler;

void expect(bool condition, std::string_view diagnostic) {
    if (!condition) {
        throw std::runtime_error(std::string(diagnostic));
    }
}

template <std::size_t Size>
std::array<std::size_t, Size> inspect_draws(
    TokenSampler &                  sampler,
    const std::array<float, Size> & logits,
    std::size_t                     count = 256
) {
    std::array<std::size_t, Size> draws{};
    for (std::size_t index = 0; index < count; ++index) {
        ++draws.at(sampler.select(logits, logits.size()));
    }
    return draws;
}

void test_greedy_and_ties() {
    TokenSampler defaults;
    TokenSampler seeded_default(SamplingConfig{ .seed = 7 });
    TokenSampler sampler(
        SamplingConfig{ .temperature = 0.0, .top_k = 3, .min_p = 0.5, .top_p = 0.5, .seed = 7 }
    );
    constexpr std::array LOGITS{ -2.0F, 3.0F, 3.0F, 0.0F };
    expect(defaults.select(LOGITS, LOGITS.size()) == 1, "The default sampler should be greedy");
    expect(
        seeded_default.select(LOGITS, LOGITS.size()) == 1,
        "A seed alone should not enable sampling"
    );
    expect(
        sampler.select(LOGITS, LOGITS.size()) == 1,
        "Greedy sampling should take the first maximum"
    );
}

void test_top_k() {
    TokenSampler         sampler(SamplingConfig{ .top_k = 2, .seed = 7 });
    constexpr std::array LOGITS{ -1.0F, 3.0F, 3.0F, 3.0F };
    const auto           counts = inspect_draws(sampler, LOGITS);
    expect(
        counts[0] == 0 && counts[1] > 0 && counts[2] > 0 && counts[3] == 0,
        "Top-k should keep the best scores and break cutoff ties by token ID"
    );

    TokenSampler         oversized(SamplingConfig{ .temperature = 1.0, .top_k = 10, .seed = 7 });
    constexpr std::array EQUAL_LOGITS{ 0.0F, 0.0F, 0.0F };
    const auto           oversized_counts = inspect_draws(oversized, EQUAL_LOGITS);
    expect(
        oversized_counts[0] > 0 && oversized_counts[1] > 0 && oversized_counts[2] > 0,
        "Top-k beyond the vocabulary should keep all tokens"
    );
}

void test_min_p_and_temperature() {
    const SamplingConfig config{ .temperature = 1.0, .min_p = 0.5, .seed = 11 };
    TokenSampler         cool(config);
    constexpr std::array LOGITS{ 0.0F, -1.0F, -4.0F };
    const auto           cool_counts = inspect_draws(cool, LOGITS);
    expect(
        cool_counts[1] == 0 && cool_counts[2] == 0,
        "Min-p should prune after scaling by temperature"
    );

    auto warm_config        = config;
    warm_config.temperature = 2.0;
    TokenSampler warm(warm_config);
    const auto   warm_counts = inspect_draws(warm, LOGITS);
    expect(
        warm_counts[0] > 0 && warm_counts[1] > 0 && warm_counts[2] == 0,
        "Min-p should compare a token probability to the maximum probability"
    );
}

void test_top_p_and_filter_order() {
    TokenSampler         ties(SamplingConfig{ .temperature = 1.0, .top_p = 0.5, .seed = 9 });
    constexpr std::array EQUAL_LOGITS{ 0.0F, 0.0F, 0.0F, 0.0F };
    const auto           tied_counts = inspect_draws(ties, EQUAL_LOGITS);
    expect(
        tied_counts[0] > 0 && tied_counts[1] > 0 && tied_counts[2] == 0 && tied_counts[3] == 0,
        "Top-p should keep the smallest prefix reaching the cutoff in stable order"
    );

    TokenSampler combined(
        SamplingConfig{ .temperature = 1.0, .top_k = 3, .min_p = 0.5, .top_p = 0.55, .seed = 9 }
    );
    constexpr std::array LOGITS{ -0.36F, -1.0F, 0.0F, -0.72F };
    const auto           combined_counts = inspect_draws(combined, LOGITS);
    expect(
        combined_counts[0] == 0 && combined_counts[2] > 0 && combined_counts[3] == 0,
        "Top-p should normalize over tokens that survived top-k and min-p"
    );
}

void test_seed_and_categorical_draw() {
    constexpr SamplingConfig CONFIG{ .temperature = 1.0, .seed = 248 };
    TokenSampler             first(CONFIG);
    TokenSampler             second(CONFIG);
    constexpr std::array     LOGITS{ 1.0F, 0.0F };
    constexpr std::size_t    DRAW_COUNT = 2048;
    std::size_t              best_count = 0;
    for (std::size_t index = 0; index < DRAW_COUNT; ++index) {
        const auto token = first.select(LOGITS, LOGITS.size());
        expect(
            second.select(LOGITS, LOGITS.size()) == token,
            "Identical seeds should reproduce the token sequence"
        );
        if (token == 0) {
            ++best_count;
        }
    }
    const auto proportion = static_cast<double>(best_count) / static_cast<double>(DRAW_COUNT);
    expect(
        proportion > 0.65 && proportion < 0.81,
        "Categorical draws did not follow the weighted logits"
    );
}

void test_numeric_limits() {
    constexpr std::array LOGITS{ std::numeric_limits<float>::lowest(),
                                 0.0F,
                                 std::numeric_limits<float>::max() };
    TokenSampler sharp(SamplingConfig{ .temperature = std::numeric_limits<double>::denorm_min(),
                                       .seed        = 1 });
    expect(
        sharp.select(LOGITS, LOGITS.size()) == 2,
        "Tiny positive temperature should keep a finite best weight"
    );

    TokenSampler flat(SamplingConfig{ .temperature = std::numeric_limits<double>::max(), .seed = 1 }
    );
    const auto   flat_counts = inspect_draws(flat, LOGITS);
    expect(
        flat_counts[0] > 0 && flat_counts[1] > 0 && flat_counts[2] > 0,
        "Large positive temperature should not overflow or erase candidates"
    );

    TokenSampler narrow(SamplingConfig{ .temperature = 1.0,
                                        .top_p       = std::numeric_limits<double>::denorm_min(),
                                        .seed        = 1 });
    expect(narrow.select(LOGITS, LOGITS.size()) == 2, "Tiny top-p should keep at least one token");
}

void test_merge_and_repetition() {
    constexpr SamplingConfig MODEL{ .temperature        = 0.7,
                                    .top_k              = 20,
                                    .min_p              = 0.05,
                                    .top_p              = 0.8,
                                    .repetition_penalty = 2.0 };
    constexpr SamplingConfig REQUEST{ .temperature = 0.0, .top_k = 0, .min_p = 0.0, .top_p = 1.0 };
    const auto               settings = duckinfer::merge_sampling_config(MODEL, REQUEST);
    expect(
        settings.temperature == 0.0 && settings.top_k == 0 && settings.min_p == 0.0 &&
            settings.top_p == 1.0 && settings.repetition_penalty == 2.0,
        "An explicitly disabled filter must override an inherited setting"
    );

    constexpr std::array<std::uint32_t, 2> PROMPT{ 0, 0 };
    constexpr std::array                   LOGITS{ 4.0F, 3.0F, 1.0F };
    TokenSampler                           sampler(settings, PROMPT);
    expect(sampler.select(LOGITS, LOGITS.size()) == 1, "Penalty must account for prompt tokens");
    expect(sampler.select(LOGITS, LOGITS.size()) == 0, "Penalty must account for generated tokens");
}

void expect_invalid_logits(
    TokenSampler &         sampler,
    std::span<const float> logits,
    std::size_t            vocabulary_size
) {
    try {
        static_cast<void>(sampler.select(logits, vocabulary_size));
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("The sampler accepted invalid logits");
}

void test_invalid_logits() {
    TokenSampler         sampler(SamplingConfig{ .temperature = 1.0, .top_k = 1, .seed = 1 });
    constexpr std::array FINITE{ 0.0F };
    constexpr std::array HAS_NAN{ 1.0F, std::numeric_limits<float>::quiet_NaN() };
    constexpr std::array HAS_POS_INFINITY{ std::numeric_limits<float>::infinity() };
    constexpr std::array HAS_NEG_INFINITY{ -std::numeric_limits<float>::infinity() };
    expect_invalid_logits(sampler, {}, 0);
    expect_invalid_logits(sampler, FINITE, 2);
    expect_invalid_logits(sampler, HAS_NAN, HAS_NAN.size());
    expect_invalid_logits(sampler, HAS_POS_INFINITY, HAS_POS_INFINITY.size());
    expect_invalid_logits(sampler, HAS_NEG_INFINITY, HAS_NEG_INFINITY.size());
}

}  // namespace

int main() {
    try {
        test_greedy_and_ties();
        test_top_k();
        test_min_p_and_temperature();
        test_top_p_and_filter_order();
        test_seed_and_categorical_draw();
        test_numeric_limits();
        test_invalid_logits();
        test_merge_and_repetition();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
