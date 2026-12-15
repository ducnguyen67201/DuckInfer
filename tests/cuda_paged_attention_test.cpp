#include "model/cuda/cuda_ops.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace ops = duckinfer::model::cuda::ops;

constexpr std::array<std::size_t, 6> VISIBLE_TOKENS{ 15, 16, 17, 31, 32, 33 };
constexpr std::array<std::size_t, 4> SCATTER_ENDS{ 15, 17, 31, 33 };
constexpr std::array<std::size_t, 3> PHYSICAL_PAGE_ORDER{ 2, 0, 1 };
constexpr auto                       TOKEN_COUNT = VISIBLE_TOKENS.back();
constexpr std::size_t                HEAD_WIDTH  = 64;
constexpr std::size_t                QUERY_HEADS = 4;
constexpr std::size_t                KV_HEADS    = 2;
constexpr std::size_t                LAYER_COUNT = 2;
constexpr std::size_t                TEST_LAYER  = 1;
constexpr auto                       KV_WIDTH    = KV_HEADS * HEAD_WIDTH;
constexpr auto                       QUERY_WIDTH = QUERY_HEADS * HEAD_WIDTH;
constexpr auto                       PAGE_SIDE   = ops::KV_PAGE_TOKENS * KV_WIDTH;
constexpr auto                       PAGE_SIZE   = LAYER_COUNT * 2 * PAGE_SIDE;
constexpr float                      UNWRITTEN   = -77.0F;
constexpr int                        SKIP_TEST   = 77;

void check(cudaError_t status, const char * operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct FreeDeviceMemory {
    void operator()(void * pointer) const noexcept { static_cast<void>(cudaFree(pointer)); }
};

struct DestroyStream {
    void operator()(cudaStream_t stream) const noexcept {
        static_cast<void>(cudaStreamDestroy(stream));
    }
};

template <typename T> auto device_buffer(std::size_t elements) {
    void * pointer = nullptr;
    check(cudaMalloc(&pointer, elements * sizeof(T)), "Allocate test buffer");
    return std::unique_ptr<T, FreeDeviceMemory>(static_cast<T *>(pointer));
}

template <typename T, std::size_t Count>
void upload(T * destination, const std::array<T, Count> & data, cudaStream_t stream) {
    check(
        cudaMemcpyAsync(
            destination,
            data.data(),
            Count * sizeof(T),
            cudaMemcpyHostToDevice,
            stream
        ),
        "Upload test buffer"
    );
}

template <std::size_t Width> auto make_rows(std::size_t seed) {
    std::array<float, TOKEN_COUNT * Width> rows{};
    for (std::size_t token = 0; token < TOKEN_COUNT; ++token) {
        for (std::size_t feature = 0; feature < Width; ++feature) {
            const auto centered =
                static_cast<int>(((token * (seed + 3)) + (feature * (seed + 1))) % 41) - 20;
            rows[(token * Width) + feature] = static_cast<float>(centered) / 16.0F;
        }
    }
    return rows;
}

void compare_attention(
    float *     paged,
    float *     contiguous,
    std::size_t rows,
    std::size_t visible_tokens
) {
    const auto         result_elements = rows * QUERY_WIDTH;
    std::vector<float> actual(result_elements);
    std::vector<float> expected(result_elements);
    check(
        cudaMemcpy(actual.data(), paged, result_elements * sizeof(float), cudaMemcpyDeviceToHost),
        "Read paged attention outputs"
    );
    check(
        cudaMemcpy(
            expected.data(),
            contiguous,
            result_elements * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "Read contiguous attention outputs"
    );
    for (std::size_t index = 0; index < result_elements; ++index) {
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index]) ||
            std::abs(actual[index] - expected[index]) > 1e-5F) {
            throw std::runtime_error(
                "Paged attention disagreed with contiguous attention at " +
                std::to_string(visible_tokens) + " visible tokens and output index " +
                std::to_string(index)
            );
        }
    }
}

void test_paged_attention() {
    const auto                                                keys    = make_rows<KV_WIDTH>(1);
    const auto                                                values  = make_rows<KV_WIDTH>(4);
    const auto                                                queries = make_rows<QUERY_WIDTH>(7);
    std::array<float, PHYSICAL_PAGE_ORDER.size() * PAGE_SIZE> initial_pages{};
    initial_pages.fill(UNWRITTEN);
    std::array<float *, PHYSICAL_PAGE_ORDER.size()> page_bases{};

    cudaStream_t raw_stream = nullptr;
    check(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking), "Create test stream");
    const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, DestroyStream> stream(raw_stream);
    const auto device_keys       = device_buffer<float>(keys.size());
    const auto device_values     = device_buffer<float>(values.size());
    const auto device_queries    = device_buffer<float>(queries.size());
    const auto device_pages      = device_buffer<float>(initial_pages.size());
    const auto device_bases      = device_buffer<float *>(page_bases.size());
    const auto paged_output      = device_buffer<float>(queries.size());
    const auto contiguous_output = device_buffer<float>(queries.size());
    for (std::size_t logical_page = 0; logical_page < page_bases.size(); ++logical_page) {
        page_bases[logical_page] =
            device_pages.get() + (PHYSICAL_PAGE_ORDER[logical_page] * PAGE_SIZE);
    }

    upload(device_keys.get(), keys, stream.get());
    upload(device_values.get(), values, stream.get());
    upload(device_queries.get(), queries, stream.get());
    upload(device_pages.get(), initial_pages, stream.get());
    upload(device_bases.get(), page_bases, stream.get());

    std::size_t first_position = 0;
    for (const auto end : SCATTER_ENDS) {
        const auto offset = first_position * KV_WIDTH;
        ops::cuda_scatter_kv(
            device_bases.get(),
            device_keys.get() + offset,
            device_values.get() + offset,
            TEST_LAYER,
            first_position,
            end - first_position,
            KV_WIDTH,
            stream.get()
        );
        const auto * query = device_queries.get() + (first_position * QUERY_WIDTH);
        for (const auto visible_tokens : VISIBLE_TOKENS) {
            if (visible_tokens <= first_position || visible_tokens > end) {
                continue;
            }
            const auto rows = visible_tokens - first_position;
            ops::cuda_attention_online_paged(
                paged_output.get(),
                query,
                device_bases.get(),
                TEST_LAYER,
                rows,
                QUERY_HEADS,
                KV_HEADS,
                HEAD_WIDTH,
                first_position,
                stream.get()
            );
            ops::attention(
                stream.get(),
                query,
                device_keys.get(),
                device_values.get(),
                contiguous_output.get(),
                rows,
                QUERY_HEADS,
                KV_HEADS,
                HEAD_WIDTH,
                first_position
            );
            check(cudaStreamSynchronize(stream.get()), "Run attention parity kernels");
            compare_attention(paged_output.get(), contiguous_output.get(), rows, visible_tokens);
        }
        first_position = end;
    }

    // Check physical storage as well, so a shared addressing error cannot hide behind attention parity.
    auto expected_pages = initial_pages;
    for (std::size_t token = 0; token < TOKEN_COUNT; ++token) {
        const auto physical_page = PHYSICAL_PAGE_ORDER[token / ops::KV_PAGE_TOKENS];
        const auto row           = token % ops::KV_PAGE_TOKENS;
        const auto offset =
            (physical_page * PAGE_SIZE) + (TEST_LAYER * 2 * PAGE_SIDE) + (row * KV_WIDTH);
        std::copy_n(keys.data() + (token * KV_WIDTH), KV_WIDTH, expected_pages.data() + offset);
        std::copy_n(
            values.data() + (token * KV_WIDTH),
            KV_WIDTH,
            expected_pages.data() + offset + PAGE_SIDE
        );
    }
    check(
        cudaMemcpy(
            initial_pages.data(),
            device_pages.get(),
            initial_pages.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "Read scattered physical pages"
    );
    if (!std::ranges::equal(initial_pages, expected_pages)) {
        throw std::runtime_error(
            "Scatter wrote incorrect rows or modified the untouched layer or tail"
        );
    }
}

}  // namespace

int main() {
    try {
        int        device_count = 0;
        const auto status       = cudaGetDeviceCount(&device_count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && device_count == 0)) {
            std::cout << "CUDA paged attention test requires an NVIDIA device\n";
            return SKIP_TEST;
        }
        check(status, "Enumerate CUDA devices");
        check(cudaSetDevice(0), "Select CUDA test device");
        test_paged_attention();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
