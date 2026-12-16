#ifndef DUCKINFER_SAMPLING_TOKEN_SAMPLER_HPP
#define DUCKINFER_SAMPLING_TOKEN_SAMPLER_HPP

#include "sampling/sampling_config.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <unordered_set>
#include <vector>

namespace duckinfer {

// Each request has its own random generator and repetition history. When the penalty is
// enabled, history starts with the prompt and grows with each selected token.
class TokenSampler {
  public:
    explicit TokenSampler(SamplingConfig config = {}, std::span<const std::uint32_t> prompt = {});

    // Read one score per vocabulary entry and return the selected token ID.
    std::uint32_t select(std::span<const float> logits, std::size_t vocabulary_size);

  private:
    double random_fraction();

    SamplingConfig                    config_;
    std::optional<std::mt19937_64>    generator_;
    std::unordered_set<std::uint32_t> seen_tokens_;
    std::vector<double>               adjusted_logits_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_SAMPLING_TOKEN_SAMPLER_HPP
