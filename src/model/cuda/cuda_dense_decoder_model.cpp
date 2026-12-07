#include "model/cuda/cuda_dense_decoder_model.hpp"

#include "model/cacheable_decoder_request.hpp"
#include "model/cpu/cpu_ops.hpp"
#include "model/cuda/cuda_ops.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/dense_layer.hpp"
#include "model/safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace duckinfer::model::cuda {
namespace {

void check_cuda(cudaError_t status, const char * action) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
}

void check_blas(cublasStatus_t status, const char * action) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(action) + ": " + cublasGetStatusString(status));
    }
}

class DeviceScope {
  public:
    explicit DeviceScope(int device) {
        check_cuda(cudaGetDevice(&previous_), "Query current CUDA device");
        changed_ = previous_ != device;
        if (changed_) {
            check_cuda(cudaSetDevice(device), "Select CUDA device");
        }
    }

    ~DeviceScope() {
        if (changed_) {
            static_cast<void>(cudaSetDevice(previous_));
        }
    }

    DeviceScope(const DeviceScope &)             = delete;
    DeviceScope & operator=(const DeviceScope &) = delete;

  private:
    int  previous_ = 0;
    bool changed_  = false;
};

template <typename Resource, auto Destroy> struct DeviceDeleter {
    int device = 0;

    void operator()(Resource resource) const noexcept {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess) {
            return;
        }
        if (previous != device && cudaSetDevice(device) != cudaSuccess) {
            return;
        }
        static_cast<void>(Destroy(resource));
        if (previous != device) {
            static_cast<void>(cudaSetDevice(previous));
        }
    }
};

template <typename Resource, auto Destroy>
using DeviceOwner = std::unique_ptr<std::remove_pointer_t<Resource>, DeviceDeleter<Resource, Destroy>>;

class DeviceAllocationError final : public std::bad_alloc {
  public:
    const char * what() const noexcept override { return "Allocate CUDA memory: out of memory"; }
};

template <typename T> class DeviceBuffer {
  public:
    void reserve(std::size_t elements) {
        if (elements <= capacity_) {
            return;
        }
        int device = 0;
        check_cuda(cudaGetDevice(&device), "Query CUDA allocation device");
        void *     allocation = nullptr;
        const auto status     = cudaMalloc(&allocation, bytes(elements));
        if (status == cudaErrorMemoryAllocation) {
            // Clear handled OOM before the next kernel's launch check.
            const auto last_error = cudaGetLastError();
            if (last_error != cudaErrorMemoryAllocation) {
                check_cuda(last_error, "Get CUDA allocation error");
            }
            throw DeviceAllocationError{};
        }
        check_cuda(status, "Allocate CUDA memory");
        data_     = DeviceOwner<T *, cudaFree>(static_cast<T *>(allocation), { device });
        capacity_ = elements;
    }

    void upload(std::span<const T> source) {
        reserve(source.size());
        check_cuda(cudaMemcpy(data(), source.data(), bytes(source.size()), cudaMemcpyHostToDevice),
                   "Upload CUDA weights");
    }

    static std::size_t bytes(std::size_t elements) { return cpu::matrix_size(elements, sizeof(T)); }

    T * data() { return data_.get(); }

    const T * data() const { return data_.get(); }

  private:
    DeviceOwner<T *, cudaFree> data_;
    std::size_t                capacity_ = 0;
};

DeviceBuffer<float> upload_weights(const TensorView & tensor) {
    DeviceBuffer<float> buffer;
    buffer.upload(cpu::read_floats(tensor));
    return buffer;
}

class Execution {
  public:
    explicit Execution(int device) {
        const DeviceScope select(device);
        cudaStream_t      stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Create CUDA request stream");
        stream_.reset(stream);
        stream_.get_deleter().device = device;

        cublasHandle_t handle = nullptr;
        check_blas(cublasCreate(&handle), "Create cuBLAS handle");
        blas_.reset(handle);
        blas_.get_deleter().device = device;
        check_blas(cublasSetStream(handle, stream), "Set cuBLAS request stream");
        check_blas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "Select full FP32 cuBLAS math");
    }

    cudaStream_t stream() const { return stream_.get(); }

    cublasHandle_t blas() const { return blas_.get(); }

  private:
    DeviceOwner<cudaStream_t, cudaStreamDestroy> stream_;
    DeviceOwner<cublasHandle_t, cublasDestroy>   blas_;
};

struct Projection {
    explicit Projection(const TensorView & weight, const TensorView * bias = nullptr) :
        weights(upload_weights(weight)),
        input_width(static_cast<int>(weight.shape[1])),
        output_width(static_cast<int>(weight.shape[0])) {
        if (bias) {
            biases = upload_weights(*bias);
        }
    }

    void apply(const Execution & execution, const float * input, std::size_t rows, float * output) const {
        // cuBLAS sees the row-major output as a column-major [output width, rows] matrix.
        constexpr float ALPHA = 1.0F;
        constexpr float BETA  = 0.0F;
        check_blas(
            cublasSgemm(execution.blas(), CUBLAS_OP_T, CUBLAS_OP_N, output_width, static_cast<int>(rows), input_width,
                        &ALPHA, weights.data(), input_width, input, input_width, &BETA, output, output_width),
            "Run CUDA projection");
        if (biases.data()) {
            ops::add_bias(execution.stream(), output, biases.data(), rows, static_cast<std::size_t>(output_width));
        }
    }

    DeviceBuffer<float> weights;
    DeviceBuffer<float> biases;
    int                 input_width;
    int                 output_width;
};

struct LayerWeights {
    explicit LayerWeights(const DenseLayerTensors & layer) :
        input_norm(upload_weights(layer.input_norm)),
        post_attention_norm(upload_weights(layer.post_attention_norm)),
        query(layer.query_weight, layer.query_bias),
        key(layer.key_weight, layer.key_bias),
        value(layer.value_weight, layer.value_bias),
        attention_output(layer.attention_output),
        gate(layer.mlp_gate),
        up(layer.mlp_up),
        down(layer.mlp_down) {}

    DeviceBuffer<float> input_norm;
    DeviceBuffer<float> post_attention_norm;
    Projection          query;
    Projection          key;
    Projection          value;
    Projection          attention_output;
    Projection          gate;
    Projection          up;
    Projection          down;
};

struct LayerCache {
    void reserve(cudaStream_t stream, std::size_t rows, std::size_t kv_width, std::size_t position) {
        if (rows <= capacity) {
            return;
        }
        DeviceBuffer<float> new_keys;
        DeviceBuffer<float> new_values;
        const auto          elements = cpu::matrix_size(rows, kv_width);
        new_keys.reserve(elements);
        new_values.reserve(elements);
        if (position != 0) {
            const auto bytes = DeviceBuffer<float>::bytes(cpu::matrix_size(position, kv_width));
            try {
                check_cuda(cudaMemcpyAsync(new_keys.data(), keys.data(), bytes, cudaMemcpyDeviceToDevice, stream),
                           "Grow CUDA key cache");
                check_cuda(cudaMemcpyAsync(new_values.data(), values.data(), bytes, cudaMemcpyDeviceToDevice, stream),
                           "Grow CUDA value cache");
                check_cuda(cudaStreamSynchronize(stream), "Finish growing CUDA KV cache");
            } catch (...) {
                static_cast<void>(cudaStreamSynchronize(stream));
                throw;
            }
        }
        keys     = std::move(new_keys);
        values   = std::move(new_values);
        capacity = rows;
    }

    DeviceBuffer<float> keys;
    DeviceBuffer<float> values;
    std::size_t         capacity = 0;
};

struct CudaKVLayout {
    int         device;
    std::size_t layer_count;
    std::size_t start_position;
    std::size_t token_count;
    std::size_t kv_width;

    friend bool operator==(const CudaKVLayout &, const CudaKVLayout &) = default;
};

class CudaKVCacheBlock final : public KVCacheBlock {
  public:
    explicit CudaKVCacheBlock(CudaKVLayout layout) :
        layout_(layout),
        values_per_side_(cpu::matrix_size(layout.token_count, layout.kv_width)),
        elements_(cpu::matrix_size(layout.layer_count, cpu::matrix_size(2, values_per_side_))) {
        values_.reserve(elements_);
    }

    std::size_t size_bytes() const override { return DeviceBuffer<float>::bytes(elements_); }

    KVCachePreview preview_first_layer() const override {
        const auto     components    = std::min(layout_.kv_width, KVCachePreview::MAX_COMPONENTS);
        const auto     preview_size  = cpu::matrix_size(layout_.token_count, components);
        const auto     block_pitch   = DeviceBuffer<float>::bytes(layout_.kv_width);
        const auto     preview_pitch = DeviceBuffer<float>::bytes(components);
        KVCachePreview preview{
            .components = components,
            .keys       = std::vector<float>(preview_size),
            .values     = std::vector<float>(preview_size),
        };

        const DeviceScope select(layout_.device);
        check_cuda(cudaMemcpy2D(preview.keys.data(), preview_pitch, keys(0), block_pitch, preview_pitch,
                                layout_.token_count, cudaMemcpyDeviceToHost),
                   "Read CUDA prefix key preview");
        check_cuda(cudaMemcpy2D(preview.values.data(), preview_pitch, values(0), block_pitch, preview_pitch,
                                layout_.token_count, cudaMemcpyDeviceToHost),
                   "Read CUDA prefix value preview");
        return preview;
    }

    const CudaKVLayout & layout() const { return layout_; }

    float * keys(std::size_t layer) { return values_.data() + layer_offset(layer); }

    const float * keys(std::size_t layer) const { return values_.data() + layer_offset(layer); }

    float * values(std::size_t layer) { return keys(layer) + values_per_side_; }

    const float * values(std::size_t layer) const { return keys(layer) + values_per_side_; }

    std::size_t bytes_per_side() const { return DeviceBuffer<float>::bytes(values_per_side_); }

  private:
    std::size_t layer_offset(std::size_t layer) const { return layer * 2 * values_per_side_; }

    CudaKVLayout        layout_;
    std::size_t         values_per_side_;
    std::size_t         elements_;
    DeviceBuffer<float> values_;
};

struct LayerOperations {
    const Execution &        execution;
    const DenseLayerConfig & config;
    const LayerWeights &     weights;
    LayerCache &             cache;
    std::size_t              rows;
    std::size_t              start_position;
    float *                  normalized;
    float *                  query;
    float *                  attended;
    float *                  gate;
    float *                  up;

    const float * normalize_attention_input(const float * input) const {
        return normalize(input, weights.input_norm.data());
    }

    const float * attention(const float * input) const {
        const auto stream     = execution.stream();
        const auto head_width = config.hidden_size / config.num_attention_heads;
        const auto kv_offset  = start_position * config.num_key_value_heads * head_width;
        const auto theta      = static_cast<float>(config.rope_theta);
        auto *     new_keys   = cache.keys.data() + kv_offset;
        auto *     new_values = cache.values.data() + kv_offset;

        weights.query.apply(execution, input, rows, query);
        weights.key.apply(execution, input, rows, new_keys);
        weights.value.apply(execution, input, rows, new_values);
        ops::rope(stream, query, rows, config.num_attention_heads, head_width, start_position, theta);
        ops::rope(stream, new_keys, rows, config.num_key_value_heads, head_width, start_position, theta);
        ops::attention(stream, query, cache.keys.data(), cache.values.data(), attended, rows,
                       config.num_attention_heads, config.num_key_value_heads, head_width, start_position);
        weights.attention_output.apply(execution, attended, rows, query);
        return query;
    }

    float * add_residual(float * input, const float * output) const {
        ops::add_residual(execution.stream(), input, output, rows * config.hidden_size);
        return input;
    }

    const float * normalize_mlp_input(const float * input) const {
        return normalize(input, weights.post_attention_norm.data());
    }

    const float * feed_forward(const float * input) const {
        weights.gate.apply(execution, input, rows, gate);
        weights.up.apply(execution, input, rows, up);
        ops::swiglu(execution.stream(), gate, up, rows * config.intermediate_size);
        weights.down.apply(execution, gate, rows, query);
        return query;
    }

  private:
    const float * normalize(const float * input, const float * norm_weights) const {
        const auto epsilon = static_cast<float>(config.normalization.epsilon);
        ops::rms_norm(execution.stream(), input, norm_weights, normalized, rows, config.hidden_size, epsilon);
        return normalized;
    }
};

}  // namespace

int require_device(DeviceSpec device) {
    const std::string unavailable = "Device '" + format_device(device) + "' is unavailable for inference";
    const auto        index       = device.index.value_or(0);
    if (!std::in_range<int>(index)) {
        throw std::runtime_error(unavailable + ": CUDA device index is out of range");
    }
    int        count  = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        throw std::runtime_error(unavailable + ": " + cudaGetErrorString(status));
    }
    if (static_cast<int>(index) >= count) {
        throw std::runtime_error(unavailable + ": no visible CUDA device at that index");
    }
    return static_cast<int>(index);
}

void require_cuda_support(const DenseDecoderConfig & config) {
    require_dense_support(config, "CUDA dense decoder");
    if (config.layer.normalization.kind != NormKind::RmsNorm) {
        throw std::invalid_argument("CUDA dense decoder requires RMSNorm");
    }
    const auto & layer = config.layer;
    const auto   largest_dimension =
        std::max({ layer.hidden_size, layer.intermediate_size, layer.max_position_embeddings, config.vocab_size });
    if (!std::in_range<int>(largest_dimension)) {
        throw std::invalid_argument("CUDA dense decoder matrix dimensions exceed the cuBLAS integer range");
    }
}

struct CudaDenseDecoderModel::Weights {
    Weights(const DenseDecoderConfig & settings, const DenseModelTensors & tensors, int ordinal) :
        device(ordinal),
        config(settings),
        embedding(tensors.token_embedding),
        output_norm(upload_weights(tensors.output_norm)) {
        if (!config.tie_word_embeddings) {
            output_head.emplace(tensors.output_head);
        }
        layers.reserve(tensors.layers.size());
        for (const auto & layer : tensors.layers) {
            layers.emplace_back(layer);
        }
        check_cuda(cudaStreamSynchronize(nullptr), "Finish uploading CUDA weights");
    }

    int                       device;
    DenseDecoderConfig        config;
    Projection                embedding;
    DeviceBuffer<float>       output_norm;
    std::optional<Projection> output_head;
    std::vector<LayerWeights> layers;
};

class CudaDenseDecoderModel::Request final : public CacheableDecoderRequest {
  public:
    explicit Request(std::shared_ptr<const Weights> weights) :
        weights_(std::move(weights)),
        execution_(weights_->device),
        caches_(weights_->layers.size()) {}

    std::vector<float> forward(std::span<const std::uint32_t> token_ids) override {
        const auto & config       = weights_->config;
        const auto & layer_config = config.layer;
        const auto   rows         = token_ids.size();
        const auto   width        = layer_config.hidden_size;
        if (token_ids.empty() || rows > layer_config.max_position_embeddings - position_) {
            throw std::invalid_argument("Decoder request must append a nonempty sequence within the context length");
        }
        if (std::ranges::any_of(token_ids, [&config](std::uint32_t id) {
                return id >= config.vocab_size;
            })) {
            throw std::out_of_range("Decoder request token ID is outside the model vocabulary");
        }

        const DeviceScope select(weights_->device);
        const auto        stream          = execution_.stream();
        const auto        hidden_elements = cpu::matrix_size(rows, width);
        const auto        mlp_elements    = cpu::matrix_size(rows, layer_config.intermediate_size);
        const auto        kv_width        = kv_row_width();
        const auto        cache_rows = std::min(std::bit_ceil(position_ + rows), layer_config.max_position_embeddings);
        for (auto & cache : caches_) {
            cache.reserve(stream, cache_rows, kv_width, position_);
        }
        ids_.reserve(rows);
        hidden_.reserve(hidden_elements);
        normalized_.reserve(hidden_elements);
        query_.reserve(hidden_elements);
        attended_.reserve(hidden_elements);
        gate_.reserve(mlp_elements);
        up_.reserve(mlp_elements);
        logits_.reserve(config.vocab_size);

        std::vector<float> logits(config.vocab_size);
        auto *             hidden = hidden_.data();
        try {
            check_cuda(
                cudaMemcpyAsync(ids_.data(), token_ids.data(), token_ids.size_bytes(), cudaMemcpyHostToDevice, stream),
                "Upload CUDA input token IDs");
            ops::embed(stream, ids_.data(), weights_->embedding.weights.data(), hidden, rows, width);
            for (std::size_t layer = 0; layer < caches_.size(); ++layer) {
                hidden = forward_layer(hidden, weights_->layers[layer], caches_[layer], rows);
            }
            const auto epsilon = static_cast<float>(layer_config.normalization.epsilon);
            ops::rms_norm(stream, hidden + (rows - 1) * width, weights_->output_norm.data(), normalized_.data(), 1,
                          width, epsilon);
            const auto & output = weights_->output_head ? *weights_->output_head : weights_->embedding;
            output.apply(execution_, normalized_.data(), 1, logits_.data());
            check_cuda(cudaMemcpyAsync(logits.data(), logits_.data(), DeviceBuffer<float>::bytes(logits.size()),
                                       cudaMemcpyDeviceToHost, stream),
                       "Read CUDA logits");
            check_cuda(cudaStreamSynchronize(stream), "Finish CUDA forward pass");
        } catch (...) {
            // Drain copies and kernels before the host buffers go out of scope.
            static_cast<void>(cudaStreamSynchronize(stream));
            throw;
        }
        position_ += rows;
        return logits;
    }

    std::unique_ptr<const KVCacheBlock> copy_kv_block(std::size_t start_position,
                                                      std::size_t token_count) const override {
        if (token_count == 0 || start_position > position_ || token_count > position_ - start_position) {
            throw std::invalid_argument("Cannot copy KV outside the computed token range");
        }

        const DeviceScope  select(weights_->device);
        auto * const       stream   = execution_.stream();
        const auto         kv_width = kv_row_width();
        const auto         start    = cpu::matrix_size(start_position, kv_width);
        const CudaKVLayout layout{
            .device         = weights_->device,
            .layer_count    = caches_.size(),
            .start_position = start_position,
            .token_count    = token_count,
            .kv_width       = kv_width,
        };
        auto       block = std::make_unique<CudaKVCacheBlock>(layout);
        const auto bytes = block->bytes_per_side();
        try {
            for (std::size_t layer = 0; layer < caches_.size(); ++layer) {
                const auto & cache = caches_[layer];
                check_cuda(cudaMemcpyAsync(block->keys(layer), cache.keys.data() + start, bytes,
                                           cudaMemcpyDeviceToDevice, stream),
                           "Copy CUDA prefix keys");
                check_cuda(cudaMemcpyAsync(block->values(layer), cache.values.data() + start, bytes,
                                           cudaMemcpyDeviceToDevice, stream),
                           "Copy CUDA prefix values");
            }
            check_cuda(cudaStreamSynchronize(stream), "Finish copying CUDA prefix block");
        } catch (...) {
            static_cast<void>(cudaStreamSynchronize(stream));
            throw;
        }
        return block;
    }

    void restore_kv_block(const KVCacheBlock & block, std::size_t token_count) override {
        const auto context_length = weights_->config.layer.max_position_embeddings;
        if (token_count == 0 || token_count > context_length - position_) {
            throw std::invalid_argument("Restored KV exceeds the model context limit");
        }
        const auto         kv_width = kv_row_width();
        const auto *       snapshot = dynamic_cast<const CudaKVCacheBlock *>(&block);
        const CudaKVLayout layout{
            .device         = weights_->device,
            .layer_count    = caches_.size(),
            .start_position = position_,
            .token_count    = token_count,
            .kv_width       = kv_width,
        };
        if (snapshot == nullptr || snapshot->layout() != layout) {
            throw std::invalid_argument("KV block does not match the CUDA device or decoder layout");
        }

        const DeviceScope select(weights_->device);
        auto * const      stream     = execution_.stream();
        const auto        start      = cpu::matrix_size(position_, kv_width);
        const auto        cache_rows = std::min(std::bit_ceil(position_ + token_count), context_length);
        for (auto & cache : caches_) {
            cache.reserve(stream, cache_rows, kv_width, position_);
        }

        const auto bytes = snapshot->bytes_per_side();
        try {
            for (std::size_t layer = 0; layer < caches_.size(); ++layer) {
                auto & cache = caches_[layer];
                check_cuda(cudaMemcpyAsync(cache.keys.data() + start, snapshot->keys(layer), bytes,
                                           cudaMemcpyDeviceToDevice, stream),
                           "Restore CUDA prefix keys");
                check_cuda(cudaMemcpyAsync(cache.values.data() + start, snapshot->values(layer), bytes,
                                           cudaMemcpyDeviceToDevice, stream),
                           "Restore CUDA prefix values");
            }
            check_cuda(cudaStreamSynchronize(stream), "Finish restoring CUDA prefix block");
        } catch (...) {
            static_cast<void>(cudaStreamSynchronize(stream));
            throw;
        }
        position_ += token_count;
    }

  private:
    std::size_t kv_row_width() const {
        const auto & config = weights_->config.layer;
        return (config.hidden_size / config.num_attention_heads) * config.num_key_value_heads;
    }

    float * forward_layer(float * input, const LayerWeights & layer, LayerCache & cache, std::size_t rows) {
        const LayerOperations operations{
            .execution      = execution_,
            .config         = weights_->config.layer,
            .weights        = layer,
            .cache          = cache,
            .rows           = rows,
            .start_position = position_,
            .normalized     = normalized_.data(),
            .query          = query_.data(),
            .attended       = attended_.data(),
            .gate           = gate_.data(),
            .up             = up_.data(),
        };
        return forward_dense_layer(input, operations);
    }

    std::shared_ptr<const Weights> weights_;
    Execution                      execution_;
    std::vector<LayerCache>        caches_;
    DeviceBuffer<std::uint32_t>    ids_;
    DeviceBuffer<float>            hidden_;
    DeviceBuffer<float>            normalized_;
    DeviceBuffer<float>            query_;
    DeviceBuffer<float>            attended_;
    DeviceBuffer<float>            gate_;
    DeviceBuffer<float>            up_;
    DeviceBuffer<float>            logits_;
    std::size_t                    position_ = 0;
};

CudaDenseDecoderModel::CudaDenseDecoderModel(const DenseDecoderConfig & config,
                                             const DenseModelTensors &  tensors,
                                             int                        device) {
    require_cuda_support(config);
    if (tensors.layers.size() != config.num_hidden_layers) {
        throw std::invalid_argument("CUDA dense decoder layer tensor count must match its configuration");
    }
    const DeviceScope select(device);
    weights_ = std::make_shared<Weights>(config, tensors, device);
}

DecoderLimits CudaDenseDecoderModel::limits() const {
    const auto & config = weights_->config;
    return { config.vocab_size, config.layer.max_position_embeddings, config.eos_token_ids };
}

std::unique_ptr<DecoderRequest> CudaDenseDecoderModel::start_request() const {
    return std::make_unique<Request>(weights_);
}

}  // namespace duckinfer::model::cuda
