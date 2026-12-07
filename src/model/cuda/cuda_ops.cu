#include "model/cuda/cuda_ops.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace duckinfer::model::cuda::ops {
namespace {

constexpr unsigned WARP_THREADS        = 32;
constexpr unsigned BLOCK_THREADS       = 128;
constexpr unsigned WARPS_PER_BLOCK     = BLOCK_THREADS / WARP_THREADS;
constexpr unsigned ATTENTION_TILE_KEYS = 16;
constexpr unsigned SHARED_HEAD_WIDTH   = 256;

unsigned launch_blocks(std::size_t items, unsigned items_per_block = 1) {
    constexpr unsigned MAX_BLOCKS = 65535;
    const auto         blocks     = items / items_per_block + (items % items_per_block != 0);
    return static_cast<unsigned>(std::clamp(blocks, std::size_t{ 1 }, std::size_t{ MAX_BLOCKS }));
}

void check_launch(const char * operation) {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + operation + " launch failed: " + cudaGetErrorString(error));
    }
}

__device__ std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ std::size_t thread_stride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

__device__ float warp_sum(float value) {
    for (auto distance = WARP_THREADS / 2; distance > 0; distance /= 2) {
        value += __shfl_down_sync(0xffffffffU, value, distance);
    }
    return value;
}

__device__ float block_sum(float value, float * warp_totals) {
    const auto lane       = threadIdx.x % WARP_THREADS;
    const auto warp       = threadIdx.x / WARP_THREADS;
    const auto warp_total = warp_sum(value);
    if (lane == 0) {
        warp_totals[warp] = warp_total;
    }
    __syncthreads();

    if (warp == 0) {
        const auto total = warp_sum(lane < WARPS_PER_BLOCK ? warp_totals[lane] : 0.0F);
        if (lane == 0) {
            warp_totals[0] = total;
        }
    }
    __syncthreads();
    return warp_totals[0];
}

__global__ void embed_kernel(const std::uint32_t * ids,
                             const float *         weights,
                             float *               output,
                             std::size_t           elements,
                             std::size_t           width) {
    for (auto index = thread_index(); index < elements; index += thread_stride()) {
        const auto token = static_cast<std::size_t>(ids[index / width]);
        output[index]    = weights[token * width + index % width];
    }
}

__global__ void rms_norm_kernel(const float * input,
                                const float * weight,
                                float *       output,
                                std::size_t   rows,
                                std::size_t   width,
                                float         epsilon) {
    __shared__ float warp_totals[WARPS_PER_BLOCK];
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const auto offset  = row * width;
        float      squares = 0.0F;
        for (std::size_t feature = threadIdx.x; feature < width; feature += BLOCK_THREADS) {
            const auto value = input[offset + feature];
            squares += value * value;
        }
        const auto inverse_rms = rsqrtf(block_sum(squares, warp_totals) / static_cast<float>(width) + epsilon);
        for (std::size_t feature = threadIdx.x; feature < width; feature += BLOCK_THREADS) {
            output[offset + feature] = (input[offset + feature] * inverse_rms) * weight[feature];
        }
        __syncthreads();
    }
}

__global__ void add_bias_kernel(float * matrix, const float * bias, std::size_t elements, std::size_t width) {
    for (auto index = thread_index(); index < elements; index += thread_stride()) {
        matrix[index] += bias[index % width];
    }
}

__global__ void add_residual_kernel(float * target, const float * residual, std::size_t elements) {
    for (auto index = thread_index(); index < elements; index += thread_stride()) {
        target[index] += residual[index];
    }
}

__global__ void swiglu_kernel(float * gate, const float * up, std::size_t elements) {
    for (auto index = thread_index(); index < elements; index += thread_stride()) {
        const auto value = gate[index];
        gate[index]      = (value / (1.0F + expf(-value))) * up[index];
    }
}

__global__ void rope_kernel(float *     tensor,
                            std::size_t pair_count,
                            std::size_t heads,
                            std::size_t head_width,
                            std::size_t start_position,
                            float       theta) {
    const auto half_width = head_width / 2;
    for (auto index = thread_index(); index < pair_count; index += thread_stride()) {
        const auto head_index = index / half_width;
        const auto pair       = index % half_width;
        const auto position   = start_position + head_index / heads;
        const auto exponent   = static_cast<float>(pair * 2) / static_cast<float>(head_width);
        const auto frequency  = 1.0F / powf(theta, exponent);
        const auto angle      = static_cast<float>(position) * frequency;
        float      sine;
        float      cosine;
        sincosf(angle, &sine, &cosine);

        // Half-split RoPE pairs features across the two halves of each head.
        const auto first  = head_index * head_width + pair;
        const auto second = first + half_width;
        const auto left   = tensor[first];
        const auto right  = tensor[second];
        tensor[first]     = left * cosine - right * sine;
        tensor[second]    = right * cosine + left * sine;
    }
}

__device__ float attention_score(const float * query, const float * key, std::size_t head_width, unsigned lane) {
    float score = 0.0F;
    for (std::size_t feature = lane; feature < head_width; feature += WARP_THREADS) {
        score += query[feature] * key[feature];
    }
    return warp_sum(score);
}

__global__ void attention_kernel(const float * queries,
                                 const float * keys,
                                 const float * values,
                                 float *       output,
                                 std::size_t   query_count,
                                 std::size_t   query_heads,
                                 std::size_t   kv_heads,
                                 std::size_t   head_width,
                                 std::size_t   start_position) {
    __shared__ float tile_weights[ATTENTION_TILE_KEYS];
    __shared__ float shared_numerator[SHARED_HEAD_WIDTH];
    __shared__ float previous_scale;
    __shared__ float denominator;

    const auto lane                = threadIdx.x % WARP_THREADS;
    const auto warp                = threadIdx.x / WARP_THREADS;
    const auto kv_row_width        = kv_heads * head_width;
    const auto queries_per_kv_head = query_heads / kv_heads;
    const auto score_scale         = rsqrtf(static_cast<float>(head_width));

    for (std::size_t query_index = blockIdx.x; query_index < query_count; query_index += gridDim.x) {
        const auto   row          = query_index / query_heads;
        const auto   query_head   = query_index % query_heads;
        const auto   kv_offset    = (query_head / queries_per_kv_head) * head_width;
        const auto   visible_keys = start_position + row + 1;
        const auto * query        = queries + query_index * head_width;
        auto *       output_head  = output + query_index * head_width;
        auto *       numerator    = head_width <= SHARED_HEAD_WIDTH ? shared_numerator : output_head;
        for (std::size_t feature = threadIdx.x; feature < head_width; feature += BLOCK_THREADS) {
            numerator[feature] = 0.0F;
        }
        float maximum = -CUDART_INF_F;
        float total   = 0.0F;

        for (std::size_t first_key = 0; first_key < visible_keys;) {
            const auto remaining  = visible_keys - first_key;
            const auto tile_count = remaining < ATTENTION_TILE_KEYS ? remaining : ATTENTION_TILE_KEYS;
            for (std::size_t key_in_tile = warp; key_in_tile < tile_count; key_in_tile += WARPS_PER_BLOCK) {
                const auto key_offset = (first_key + key_in_tile) * kv_row_width + kv_offset;
                const auto score      = attention_score(query, keys + key_offset, head_width, lane);
                if (lane == 0) {
                    tile_weights[key_in_tile] = score * score_scale;
                }
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                auto next_maximum = maximum;
                for (std::size_t key = 0; key < tile_count; ++key) {
                    next_maximum = fmaxf(next_maximum, tile_weights[key]);
                }
                // When the maximum rises, rescale the previous softmax numerator and denominator.
                previous_scale = expf(maximum - next_maximum);
                total *= previous_scale;
                for (std::size_t key = 0; key < tile_count; ++key) {
                    const auto weight = expf(tile_weights[key] - next_maximum);
                    tile_weights[key] = weight;
                    total += weight;
                }
                maximum     = next_maximum;
                denominator = total;
            }
            __syncthreads();

            for (std::size_t feature = threadIdx.x; feature < head_width; feature += BLOCK_THREADS) {
                auto weighted_value = numerator[feature] * previous_scale;
                for (std::size_t key = 0; key < tile_count; ++key) {
                    const auto value_offset = (first_key + key) * kv_row_width + kv_offset;
                    weighted_value += tile_weights[key] * values[value_offset + feature];
                }
                numerator[feature] = weighted_value;
            }
            __syncthreads();
            first_key += tile_count;
        }

        for (std::size_t feature = threadIdx.x; feature < head_width; feature += BLOCK_THREADS) {
            output_head[feature] = numerator[feature] / denominator;
        }
    }
}

}  // namespace

void embed(cudaStream_t          stream,
           const std::uint32_t * ids,
           const float *         weights,
           float *               output,
           std::size_t           rows,
           std::size_t           width) {
    const auto elements = rows * width;
    embed_kernel<<<launch_blocks(elements, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(ids, weights, output, elements,
                                                                                       width);
    check_launch("embedding");
}

void rms_norm(cudaStream_t  stream,
              const float * input,
              const float * weight,
              float *       output,
              std::size_t   rows,
              std::size_t   width,
              float         epsilon) {
    rms_norm_kernel<<<launch_blocks(rows), BLOCK_THREADS, 0, stream>>>(input, weight, output, rows, width, epsilon);
    check_launch("RMS normalization");
}

void add_bias(cudaStream_t stream, float * matrix, const float * bias, std::size_t rows, std::size_t width) {
    const auto elements = rows * width;
    add_bias_kernel<<<launch_blocks(elements, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(matrix, bias, elements,
                                                                                          width);
    check_launch("projection bias");
}

void add_residual(cudaStream_t stream, float * target, const float * residual, std::size_t elements) {
    add_residual_kernel<<<launch_blocks(elements, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(target, residual,
                                                                                              elements);
    check_launch("residual addition");
}

void swiglu(cudaStream_t stream, float * gate, const float * up, std::size_t elements) {
    swiglu_kernel<<<launch_blocks(elements, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(gate, up, elements);
    check_launch("SwiGLU");
}

void rope(cudaStream_t stream,
          float *      tensor,
          std::size_t  rows,
          std::size_t  heads,
          std::size_t  head_width,
          std::size_t  position,
          float        theta) {
    const auto pair_count = rows * heads * (head_width / 2);
    rope_kernel<<<launch_blocks(pair_count, BLOCK_THREADS), BLOCK_THREADS, 0, stream>>>(tensor, pair_count, heads,
                                                                                        head_width, position, theta);
    check_launch("rotary position encoding");
}

void attention(cudaStream_t  stream,
               const float * queries,
               const float * keys,
               const float * values,
               float *       output,
               std::size_t   rows,
               std::size_t   query_heads,
               std::size_t   kv_heads,
               std::size_t   head_width,
               std::size_t   position) {
    const auto query_count = rows * query_heads;
    attention_kernel<<<launch_blocks(query_count), BLOCK_THREADS, 0, stream>>>(
        queries, keys, values, output, query_count, query_heads, kv_heads, head_width, position);
    check_launch("causal attention");
}

}  // namespace duckinfer::model::cuda::ops
