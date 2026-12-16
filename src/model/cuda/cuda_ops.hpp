#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace duckinfer::model::cuda::ops {

// Divide a token position by this count to find the logical page. The remainder is its slot.
inline constexpr std::size_t KV_PAGE_TOKENS = 16;

// All kernels take device buffers with contiguous rows and run on the caller's stream.
// Keep buffers alive until the stream finishes using them.

// Embedding and normalization produce one output row per token.
void embed(
    cudaStream_t          stream,
    const std::uint32_t * ids,
    const float *         weights,
    float *               output,
    std::size_t           rows,
    std::size_t           width
);
void rms_norm(
    cudaStream_t  stream,
    const float * input,
    const float * weight,
    float *       output,
    std::size_t   rows,
    std::size_t   width,
    float         epsilon
);

// These operations update the matrix, residual target and SwiGLU gate in place.
void add_bias(
    cudaStream_t  stream,
    float *       matrix,
    const float * bias,
    std::size_t   rows,
    std::size_t   width
);
void add_residual(
    cudaStream_t  stream,
    float *       target,
    const float * residual,
    std::size_t   elements
);
void swiglu(cudaStream_t stream, float * gate, const float * up, std::size_t elements);

// Rotate each head in place, starting at the absolute position of the first token.
void rope(
    cudaStream_t stream,
    float *      tensor,
    std::size_t  rows,
    std::size_t  heads,
    std::size_t  head_width,
    std::size_t  position,
    float        theta
);

// Read contiguous keys and values from position zero through each query's own position.
void attention(
    cudaStream_t  stream,
    const float * queries,
    const float * keys,
    const float * values,
    float *       output,
    std::size_t   rows,
    std::size_t   query_heads,
    std::size_t   kv_heads,
    std::size_t   head_width,
    std::size_t   position
);

// Write new rows through the device table of page addresses.
// Within each page, each layer has 16 key rows followed by 16 value rows.
void cuda_scatter_kv(
    float * const * page_bases,
    const float *   keys,
    const float *   values,
    std::size_t     layer,
    std::size_t     first_position,
    std::size_t     token_count,
    std::size_t     kv_row_width,
    cudaStream_t    stream
);

// Each query reads the prefix and newly scattered rows up to its own position.
void cuda_attention_online_paged(
    float *         output,
    const float *   queries,
    float * const * page_bases,
    std::size_t     layer,
    std::size_t     rows,
    std::size_t     query_heads,
    std::size_t     kv_heads,
    std::size_t     head_width,
    std::size_t     position,
    cudaStream_t    stream
);

}  // namespace duckinfer::model::cuda::ops
