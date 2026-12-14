#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace duckinfer::model::cuda::ops {

inline constexpr std::size_t KV_PAGE_TOKENS = 16;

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

// The device table maps logical pages to bases. For each layer, a page holds 16 key rows followed by 16 value rows.
void cuda_scatter_kv(float * const * page_bases,
                     const float *   keys,
                     const float *   values,
                     std::size_t     layer,
                     std::size_t     first_position,
                     std::size_t     token_count,
                     std::size_t     kv_row_width,
                     cudaStream_t    stream);

// The table covers the prefix and the newly scattered rows. Each query sees up to its own position.
void cuda_attention_online_paged(float *         output,
                                 const float *   queries,
                                 float * const * page_bases,
                                 std::size_t     layer,
                                 std::size_t     rows,
                                 std::size_t     query_heads,
                                 std::size_t     kv_heads,
                                 std::size_t     head_width,
                                 std::size_t     position,
                                 cudaStream_t    stream);

}  // namespace duckinfer::model::cuda::ops
