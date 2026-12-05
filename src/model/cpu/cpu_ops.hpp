#ifndef DUCKINFER_MODEL_CPU_OPS_HPP
#define DUCKINFER_MODEL_CPU_OPS_HPP

#include "model/safetensors.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

struct Projection {
    std::span<const float> weights;
    std::span<const float> bias;
};

std::size_t        matrix_size(std::size_t rows, std::size_t columns);
std::vector<float> read_floats(const TensorView & tensor);
float              dot_product(std::span<const float> a, std::span<const float> b);
std::vector<float> rms_norm(std::span<const float> input, std::span<const float> weights, float epsilon);
std::vector<float> project(std::span<const float> input, std::size_t input_width, const Projection & projection);

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_OPS_HPP
