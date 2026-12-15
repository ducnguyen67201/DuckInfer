#include "model/cuda/cuda_dense_decoder_model.hpp"

#include "engine/kv_cache/kv_block_manager.hpp"
#include "model/cacheable_decoder_request.hpp"
#include "model/cpu/cpu_ops.hpp"
#include "model/cuda/cuda_ops.hpp"
#include "model/cuda/cuda_paged_kv_cache.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/dense_layer.hpp"
#include "model/safetensors.hpp"
#include "protocol/messages.hpp"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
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

    void abandon() noexcept { static_cast<void>(data_.release()); }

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

static_assert(CudaPageStore::PAGE_TOKENS == ops::KV_PAGE_TOKENS);

std::size_t kv_row_width(const DenseLayerConfig & config) {
    return (config.hidden_size / config.num_attention_heads) * config.num_key_value_heads;
}

std::size_t kv_page_capacity(const DenseDecoderConfig & config, std::optional<std::size_t> budget_override) {
    constexpr std::size_t BYTES_PER_MIB      = 1024 * 1024;
    constexpr std::size_t DEFAULT_BUDGET_MIB = 2048;
    if (!budget_override) {
        if (const auto * setting = std::getenv("DUCKINFER_CUDA_KV_CACHE_MIB")) {
            const std::string_view text(setting);
            std::size_t            size_mib = 0;
            const auto [end, error]         = std::from_chars(text.data(), text.data() + text.size(), size_mib);
            if (error != std::errc{} || end != text.data() + text.size() || size_mib == 0 ||
                size_mib > std::numeric_limits<std::size_t>::max() / BYTES_PER_MIB) {
                throw std::invalid_argument("DUCKINFER_CUDA_KV_CACHE_MIB must be a positive budget in MiB");
            }
            budget_override = size_mib * BYTES_PER_MIB;
        }
    }

    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "Query free CUDA memory after loading weights");
    const auto budget_bytes = budget_override ? std::min(*budget_override, free_bytes) :
                                                std::min(DEFAULT_BUDGET_MIB * BYTES_PER_MIB, free_bytes / 2);
    const auto page_bytes   = CudaPageStore::bytes_per_page(config.num_hidden_layers, kv_row_width(config.layer));
    if (budget_bytes < page_bytes) {
        throw std::invalid_argument("CUDA working KV budget cannot fit one page");
    }
    const auto context           = config.layer.max_position_embeddings;
    const auto pages_per_request = 1 + ((context - 1) / CudaPageStore::PAGE_TOKENS);
    return std::min(budget_bytes / page_bytes, cpu::matrix_size(protocol::MAX_ACTIVE_GENERATIONS, pages_per_request));
}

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

    ~CudaKVCacheBlock() override {
        if (quarantined_.load(std::memory_order_relaxed)) {
            values_.abandon();
        }
    }

    std::size_t size_bytes() const override { return DeviceBuffer<float>::bytes(elements_); }

    const CudaKVLayout & layout() const { return layout_; }

    float * keys(std::size_t layer) { return values_.data() + layer_offset(layer); }

    const float * keys(std::size_t layer) const { return values_.data() + layer_offset(layer); }

    float * values(std::size_t layer) { return keys(layer) + values_per_side_; }

    const float * values(std::size_t layer) const { return keys(layer) + values_per_side_; }

    void quarantine() const noexcept { quarantined_.store(true, std::memory_order_relaxed); }

  private:
    std::size_t layer_offset(std::size_t layer) const { return layer * 2 * values_per_side_; }

    CudaKVLayout             layout_;
    std::size_t              values_per_side_;
    std::size_t              elements_;
    DeviceBuffer<float>      values_;
    mutable std::atomic_bool quarantined_ = false;
};

struct LayerOperations {
    const Execution &        execution;
    const DenseLayerConfig & config;
    const LayerWeights &     weights;
    float * const *          page_bases;
    std::size_t              layer;
    std::size_t              rows;
    std::size_t              start_position;
    float *                  normalized;
    float *                  query;
    float *                  new_keys;
    float *                  new_values;
    float *                  attended;
    float *                  gate;
    float *                  up;

    const float * normalize_attention_input(const float * input) const {
        return normalize(input, weights.input_norm.data());
    }

    const float * attention(const float * input) const {
        const auto stream     = execution.stream();
        const auto head_width = config.hidden_size / config.num_attention_heads;
        const auto theta      = static_cast<float>(config.rope_theta);

        weights.query.apply(execution, input, rows, query);
        weights.key.apply(execution, input, rows, new_keys);
        weights.value.apply(execution, input, rows, new_values);
        ops::rope(stream, query, rows, config.num_attention_heads, head_width, start_position, theta);
        ops::rope(stream, new_keys, rows, config.num_key_value_heads, head_width, start_position, theta);
        ops::cuda_scatter_kv(page_bases, new_keys, new_values, layer, start_position, rows, kv_row_width(config),
                             stream);
        ops::cuda_attention_online_paged(attended, query, page_bases, layer, rows, config.num_attention_heads,
                                         config.num_key_value_heads, head_width, start_position, stream);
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
    Request(std::shared_ptr<const Weights> weights, std::unique_ptr<KVBlockLease> blocks) :
        weights_(std::move(weights)),
        cache_(std::move(blocks), weights_->device, weights_->layers.size(), kv_row_width(weights_->config.layer)),
        execution_(weights_->device) {}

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

        require_healthy();
        const DeviceScope select(weights_->device);
        const auto        stream          = execution_.stream();
        const auto        hidden_elements = cpu::matrix_size(rows, width);
        const auto        mlp_elements    = cpu::matrix_size(rows, layer_config.intermediate_size);
        ids_.reserve(rows);
        hidden_.reserve(hidden_elements);
        normalized_.reserve(hidden_elements);
        query_.reserve(hidden_elements);
        attended_.reserve(hidden_elements);
        const auto kv_elements = cpu::matrix_size(rows, kv_row_width(layer_config));
        new_keys_.reserve(kv_elements);
        new_values_.reserve(kv_elements);
        gate_.reserve(mlp_elements);
        up_.reserve(mlp_elements);
        logits_.reserve(config.vocab_size);

        transfers_->ids.assign(token_ids.begin(), token_ids.end());
        transfers_->logits.resize(config.vocab_size);
        auto * hidden = hidden_.data();
        try {
            cache_.reserve(position_ + rows);
            cache_.upload(stream);
            check_cuda(cudaMemcpyAsync(ids_.data(), transfers_->ids.data(), token_ids.size_bytes(),
                                       cudaMemcpyHostToDevice, stream),
                       "Upload CUDA input token IDs");
            ops::embed(stream, ids_.data(), weights_->embedding.weights.data(), hidden, rows, width);
            for (std::size_t layer = 0; layer < weights_->layers.size(); ++layer) {
                hidden = forward_layer(hidden, layer, rows);
            }
            const auto epsilon = static_cast<float>(layer_config.normalization.epsilon);
            ops::rms_norm(stream, hidden + (rows - 1) * width, weights_->output_norm.data(), normalized_.data(), 1,
                          width, epsilon);
            const auto & output = weights_->output_head ? *weights_->output_head : weights_->embedding;
            output.apply(execution_, normalized_.data(), 1, logits_.data());
            check_cuda(cudaMemcpyAsync(transfers_->logits.data(), logits_.data(),
                                       DeviceBuffer<float>::bytes(config.vocab_size), cudaMemcpyDeviceToHost, stream),
                       "Read CUDA logits");
            check_cuda(cudaStreamSynchronize(stream), "Finish CUDA forward pass");
        } catch (...) {
            if (!fail_step()) {
                // Completion is uncertain. The failed decoder must not release memory a copy could still reference.
                static_cast<void>(transfers_.release());
            }
            throw;
        }
        position_ += rows;
        return std::move(transfers_->logits);
    }

    std::unique_ptr<const KVCacheBlock> copy_kv_block(std::size_t start_position,
                                                      std::size_t token_count) const override {
        if (token_count == 0 || start_position > position_ || token_count > position_ - start_position) {
            throw std::invalid_argument("Cannot copy KV outside the computed token range");
        }

        require_healthy();
        const DeviceScope  select(weights_->device);
        const CudaKVLayout layout{
            .device         = weights_->device,
            .layer_count    = weights_->layers.size(),
            .start_position = start_position,
            .token_count    = token_count,
            .kv_width       = kv_row_width(weights_->config.layer),
        };
        auto block = std::make_unique<CudaKVCacheBlock>(layout);
        try {
            for_prefix_rows(start_position, token_count, [&](auto layer, auto offset, auto rows) {
                copy_prefix_rows(block->keys(layer) + offset, block->values(layer) + offset, rows.keys, rows.values,
                                 rows.token_count * layout.kv_width);
            });
            check_cuda(cudaStreamSynchronize(execution_.stream()), "Finish copying CUDA prefix block");
        } catch (...) {
            if (!drain_failed_step()) {
                block->quarantine();
            }
            throw;
        }
        return block;
    }

    void discard_restored_prefix() noexcept override {
        cache_.rollback(0);
        position_ = 0;
    }

    void restore_kv_block(const KVCacheBlock & block, std::size_t token_count) override {
        const auto context_length = weights_->config.layer.max_position_embeddings;
        if (token_count == 0 || token_count > context_length - position_) {
            throw std::invalid_argument("Restored KV exceeds the model context limit");
        }
        const auto *       snapshot = dynamic_cast<const CudaKVCacheBlock *>(&block);
        const CudaKVLayout layout{
            .device         = weights_->device,
            .layer_count    = weights_->layers.size(),
            .start_position = position_,
            .token_count    = token_count,
            .kv_width       = kv_row_width(weights_->config.layer),
        };
        if (snapshot == nullptr || snapshot->layout() != layout) {
            throw std::invalid_argument("KV block does not match the CUDA device or decoder layout");
        }

        require_healthy();
        const DeviceScope select(weights_->device);
        try {
            cache_.reserve(position_ + token_count);
            for_prefix_rows(position_, token_count, [&](auto layer, auto offset, auto rows) {
                copy_prefix_rows(rows.keys, rows.values, snapshot->keys(layer) + offset,
                                 snapshot->values(layer) + offset, rows.token_count * layout.kv_width);
            });
            check_cuda(cudaStreamSynchronize(execution_.stream()), "Finish restoring CUDA prefix block");
        } catch (...) {
            if (!fail_step()) {
                snapshot->quarantine();
            }
            throw;
        }
        position_ += token_count;
    }

  private:
    struct ForwardTransfers {
        std::vector<std::uint32_t> ids;
        std::vector<float>         logits;
    };

    void require_healthy() const {
        if (!cache_.healthy()) {
            throw std::runtime_error("CUDA working KV pool is unavailable after a stream failure");
        }
    }

    bool drain_failed_step() const noexcept {
        if (cudaStreamSynchronize(execution_.stream()) == cudaSuccess) {
            return true;
        }
        cache_.poison();
        return false;
    }

    bool fail_step() noexcept {
        if (!drain_failed_step()) {
            return false;
        }
        cache_.rollback(position_);
        return true;
    }

    template <typename Copy> void for_prefix_rows(std::size_t start, std::size_t token_count, Copy copy) const {
        const auto width = kv_row_width(weights_->config.layer);
        for (std::size_t layer = 0; layer < weights_->layers.size(); ++layer) {
            for (std::size_t copied = 0; copied < token_count;) {
                const auto rows = cache_.rows(layer, start + copied, token_count - copied);
                copy(layer, copied * width, rows);
                copied += rows.token_count;
            }
        }
    }

    void copy_prefix_rows(float *       dest_keys,
                          float *       dest_values,
                          const float * src_keys,
                          const float * src_values,
                          std::size_t   elements) const {
        const auto bytes  = DeviceBuffer<float>::bytes(elements);
        const auto stream = execution_.stream();
        check_cuda(cudaMemcpyAsync(dest_keys, src_keys, bytes, cudaMemcpyDeviceToDevice, stream),
                   "Copy CUDA prefix keys");
        check_cuda(cudaMemcpyAsync(dest_values, src_values, bytes, cudaMemcpyDeviceToDevice, stream),
                   "Copy CUDA prefix values");
    }

    float * forward_layer(float * input, std::size_t layer, std::size_t rows) {
        const LayerOperations operations{
            .execution      = execution_,
            .config         = weights_->config.layer,
            .weights        = weights_->layers[layer],
            .page_bases     = cache_.device_page_bases(),
            .layer          = layer,
            .rows           = rows,
            .start_position = position_,
            .normalized     = normalized_.data(),
            .query          = query_.data(),
            .new_keys       = new_keys_.data(),
            .new_values     = new_values_.data(),
            .attended       = attended_.data(),
            .gate           = gate_.data(),
            .up             = up_.data(),
        };
        return forward_dense_layer(input, operations);
    }

    std::shared_ptr<const Weights>    weights_;
    mutable CudaPagedKVCache          cache_;
    Execution                         execution_;
    DeviceBuffer<std::uint32_t>       ids_;
    DeviceBuffer<float>               hidden_;
    DeviceBuffer<float>               normalized_;
    DeviceBuffer<float>               query_;
    DeviceBuffer<float>               attended_;
    DeviceBuffer<float>               new_keys_;
    DeviceBuffer<float>               new_values_;
    DeviceBuffer<float>               gate_;
    DeviceBuffer<float>               up_;
    DeviceBuffer<float>               logits_;
    std::unique_ptr<ForwardTransfers> transfers_ = std::make_unique<ForwardTransfers>();
    std::size_t                       position_  = 0;
};

CudaDenseDecoderModel::CudaDenseDecoderModel(const DenseDecoderConfig & config,
                                             const DenseModelTensors &  tensors,
                                             int                        device,
                                             std::optional<std::size_t> kv_budget_bytes) {
    require_cuda_support(config);
    if (tensors.layers.size() != config.num_hidden_layers) {
        throw std::invalid_argument("CUDA dense decoder layer tensor count must match its configuration");
    }
    const DeviceScope select(device);
    weights_   = std::make_shared<Weights>(config, tensors, device);
    max_pages_ = kv_page_capacity(config, kv_budget_bytes);
}

DecoderLimits CudaDenseDecoderModel::limits() const {
    const auto & config = weights_->config;
    return { config.vocab_size, config.layer.max_position_embeddings, config.eos_token_ids };
}

std::unique_ptr<KVPageStore> CudaDenseDecoderModel::make_page_store(std::optional<std::size_t> max_pages) const {
    if (max_pages) {
        throw std::invalid_argument("CPU working KV page limits cannot be applied to CUDA");
    }
    return std::make_unique<CudaPageStore>(weights_->device, weights_->layers.size(),
                                           kv_row_width(weights_->config.layer), max_pages_);
}

std::unique_ptr<DecoderRequest> CudaDenseDecoderModel::bind_request(std::unique_ptr<KVBlockLease> blocks) const {
    if (blocks && blocks->store().max_pages() > max_pages_) {
        throw std::invalid_argument("Working KV store exceeds the CUDA decoder budget");
    }
    return std::make_unique<Request>(weights_, std::move(blocks));
}

}  // namespace duckinfer::model::cuda
