#ifndef DUCKINFER_MODEL_CPU_NORMALIZATION_HPP
#define DUCKINFER_MODEL_CPU_NORMALIZATION_HPP

#include "model/safetensors.hpp"

#include <span>
#include <vector>

namespace duckinfer::model::cpu {

enum class NormKind { RmsNorm, LayerNorm };

struct NormConfig {
    NormKind kind;
    double   epsilon;
};

class Normalization {
  public:
    // Input contains one row per token, with the same width as the scale tensor.
    std::vector<float> apply(std::span<const float> input) const;

  private:
    using Kernel = std::vector<float> (*)(std::span<const float>, const Normalization &);

    Normalization(Kernel kernel, float epsilon, std::vector<float> scale, std::vector<float> bias);

    static std::vector<float> rms_norm(std::span<const float> input, const Normalization & norm);
    static std::vector<float> layer_norm(std::span<const float> input, const Normalization & norm);

    friend Normalization build_norm(NormConfig config, const TensorView & scale, const TensorView * bias);

    Kernel             kernel_;
    float              epsilon_;
    std::vector<float> scale_;
    std::vector<float> bias_;
};

Normalization build_norm(NormConfig config, const TensorView & scale, const TensorView * bias = nullptr);

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_NORMALIZATION_HPP
