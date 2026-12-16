#ifndef DUCKINFER_MODEL_CPU_OPS_HPP
#define DUCKINFER_MODEL_CPU_OPS_HPP

#include "model/safetensors.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

// Borrow a row of weights per output feature and, when present, one bias per feature.
struct Projection {
    std::span<const float> weights;
    std::span<const float> bias;
};

// Check the element count before allocating a matrix or converting tensor data to FP32.
std::size_t        matrix_size(std::size_t rows, std::size_t columns);
std::vector<float> read_floats(const TensorView & tensor);

// The caller supplies two vectors of equal length.
float dot_product(std::span<const float> a, std::span<const float> b);

// Multiply each token row by the transposed weights, then add the optional bias.
std::vector<float>
project(std::span<const float> input, std::size_t input_width, const Projection & projection);

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_OPS_HPP
