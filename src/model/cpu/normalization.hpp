#ifndef DUCKINFER_MODEL_CPU_NORMALIZATION_HPP
#define DUCKINFER_MODEL_CPU_NORMALIZATION_HPP

#include "model/dense_decoder_config.hpp"

#include <span>
#include <vector>

namespace duckinfer::model::cpu {

using model::NormConfig;
using model::NormKind;

// Normalize each token independently using the scale and optional bias copied from the model.
class Normalization {
  public:
    // Input contains one row per token, with the same width as the scale tensor.
    std::vector<float> apply(std::span<const float> input) const;

  private:
    using Kernel = std::vector<float> (*)(std::span<const float>, const Normalization &);

    Normalization(Kernel kernel, float epsilon, std::vector<float> scale, std::vector<float> bias);

    static std::vector<float> rms_norm(std::span<const float> input, const Normalization & norm);
    static std::vector<float> layer_norm(std::span<const float> input, const Normalization & norm);

    friend Normalization
    build_norm(NormConfig config, const TensorView & scale, const TensorView * bias);

    Kernel             kernel_;
    float              epsilon_;
    std::vector<float> scale_;
    std::vector<float> bias_;
};

// Select the kernel once. RMSNorm rejects a bias and LayerNorm defaults to a zero bias.
Normalization
build_norm(NormConfig config, const TensorView & scale, const TensorView * bias = nullptr);

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_NORMALIZATION_HPP
