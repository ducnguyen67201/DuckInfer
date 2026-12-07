#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace duckinfer::model::cuda::ops {

// All buffers are device allocations. Matrix rows are contiguous and each launch uses the caller's stream.
void embed(cudaStream_t          stream,
           const std::uint32_t * ids,
           const float *         weights,
           float *               output,
           std::size_t           rows,
           std::size_t           width);
void rms_norm(cudaStream_t  stream,
              const float * input,
              const float * weight,
              float *       output,
              std::size_t   rows,
              std::size_t   width,
              float         epsilon);
void add_bias(cudaStream_t stream, float * matrix, const float * bias, std::size_t rows, std::size_t width);
void add_residual(cudaStream_t stream, float * target, const float * residual, std::size_t elements);
void swiglu(cudaStream_t stream, float * gate, const float * up, std::size_t elements);
void rope(cudaStream_t stream,
          float *      tensor,
          std::size_t  rows,
          std::size_t  heads,
          std::size_t  head_width,
          std::size_t  position,
          float        theta);

// The cache starts at position zero and includes the current rows. Each query sees up to its own position.
void attention(cudaStream_t  stream,
               const float * queries,
               const float * keys,
               const float * values,
               float *       output,
               std::size_t   rows,
               std::size_t   query_heads,
               std::size_t   kv_heads,
               std::size_t   head_width,
               std::size_t   position);

}  // namespace duckinfer::model::cuda::ops
