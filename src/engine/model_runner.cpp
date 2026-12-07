#include "model_runner.hpp"

#include "backend/execution_backend.hpp"
#include "model/checkpoint.hpp"
#include "model/decoder_model.hpp"
#include "model/device.hpp"
#include "model/family_config.hpp"
#include "model/llama/llama_config.hpp"
#include "model/llama/llama_model.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/qwen2/qwen2_model.hpp"
#include "model/safetensors.hpp"
#include "sampling/sampling_config.hpp"
#include "sampling/token_sampler.hpp"

#ifdef DUCKINFER_HAS_CUDA
#    include "model/cuda/cuda_dense_decoder_model.hpp"
#    include "model/llama/llama_checkpoint.hpp"
#    include "model/qwen2/qwen2_checkpoint.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace duckinfer {
namespace {

void check_cpu_config(const model::qwen2::Qwen2Config & config) {
    model::qwen2::require_cpu_support(config);
}

void check_cpu_config(const model::llama::LlamaConfig & config) {
    model::llama::require_cpu_support(config);
}

std::unique_ptr<model::DecoderModel> build_cpu_decoder(const model::qwen2::Qwen2Config &  config,
                                                       std::span<const model::TensorView> tensors) {
    return std::make_unique<model::qwen2::Qwen2Model>(config, tensors);
}

std::unique_ptr<model::DecoderModel> build_cpu_decoder(const model::llama::LlamaConfig &  config,
                                                       std::span<const model::TensorView> tensors) {
    return std::make_unique<model::llama::LlamaModel>(config, tensors);
}

std::unique_ptr<model::DecoderModel> make_cpu_decoder(const model::Checkpoint & checkpoint) {
    const auto & family_config = checkpoint.family_config();
    const auto   tensors       = checkpoint.tensors();

    const auto build_from_config = [tensors](const auto & config) {
        return build_cpu_decoder(config, tensors);
    };

    // The active config type determines which build_cpu_decoder overload runs.
    return std::visit(build_from_config, family_config);
}

#ifdef DUCKINFER_HAS_CUDA
void require_cuda_model_support(const model::FamilyConfig & config) {
    const auto check_config = [](const auto & settings) {
        model::cuda::require_cuda_support(require_dense_config(settings, "CUDA"));
    };
    std::visit(check_config, config);
}

std::unique_ptr<model::DecoderModel> make_cuda_decoder(const model::Checkpoint & checkpoint, int ordinal) {
    const auto tensors           = checkpoint.tensors();
    const auto build_from_config = [tensors, ordinal](const auto & config) {
        // The family checks its architecture and binds its checkpoint tensor names.
        const auto dense_config  = require_dense_config(config, "CUDA");
        const auto dense_tensors = bind_model_tensors(config, tensors);
        return std::make_unique<model::cuda::CudaDenseDecoderModel>(dense_config, dense_tensors, ordinal);
    };
    return std::visit(build_from_config, checkpoint.family_config());
}

bool can_select_cuda(const model::FamilyConfig & config, model::DeviceSpec device) {
    try {
        require_cuda_model_support(config);
        static_cast<void>(model::cuda::require_device(device));
        return true;
    } catch (const std::invalid_argument &) {
        return false;
    } catch (const std::runtime_error &) {
        return false;
    }
}
#endif

std::unique_ptr<model::DecoderModel> make_decoder(const model::Checkpoint & checkpoint, model::DeviceSpec device) {
    if (device.kind == model::DeviceKind::Auto) {
        device = resolve_decoder_device(checkpoint.family_config(), device);
    }
#ifdef DUCKINFER_HAS_CUDA
    if (device.kind == model::DeviceKind::Cuda) {
        const auto ordinal = model::cuda::require_device(device);
        return make_cuda_decoder(checkpoint, ordinal);
    }
#endif
    require_decoder_device(device);
    return make_cpu_decoder(checkpoint);
}

}  // namespace

void require_decoder_device(model::DeviceSpec device) {
    if (device.kind == model::DeviceKind::Auto) {
        if (device.index) {
            throw std::invalid_argument("Automatic device selection does not take an index");
        }
        return;
    }
#ifdef DUCKINFER_HAS_CUDA
    if (device.kind == model::DeviceKind::Cuda) {
        static_cast<void>(model::cuda::require_device(device));
        return;
    }
#endif
    if (device.kind != model::DeviceKind::Cpu) {
        throw std::runtime_error("Device '" + model::format_device(device) + "' is unavailable for inference");
    }
    if (device.index) {
        throw std::invalid_argument("The CPU device does not take an index");
    }
}

void require_cpu_support(const model::FamilyConfig & config) {
    std::visit(
        [](const auto & settings) {
            check_cpu_config(settings);
        },
        config);
}

model::DeviceSpec resolve_decoder_device(const model::FamilyConfig & config, model::DeviceSpec requested) {
    require_decoder_device(requested);
#ifdef DUCKINFER_HAS_CUDA
    if (requested.kind == model::DeviceKind::Cuda) {
        require_cuda_model_support(config);
        return { .kind = model::DeviceKind::Cuda, .index = requested.index.value_or(0) };
    }
    constexpr model::DeviceSpec FIRST_CUDA_DEVICE{ .kind = model::DeviceKind::Cuda, .index = 0 };
    if (requested.kind == model::DeviceKind::Auto && can_select_cuda(config, FIRST_CUDA_DEVICE)) {
        return FIRST_CUDA_DEVICE;
    }
#endif
    require_cpu_support(config);
    return { .kind = model::DeviceKind::Cpu };
}

ModelRunner::ModelRunner(std::unique_ptr<ExecutionBackend> backend, const model::Checkpoint & checkpoint) :
    backend_(std::move(backend)),
    model_sampling_defaults_(checkpoint.generation_defaults()) {
    if (!backend_) {
        throw std::invalid_argument("A model runner needs an execution backend");
    }

    const auto tensors = checkpoint.tensors();
    const auto weights = std::ranges::find(tensors, EMBEDDING_WEIGHT_NAME, &model::TensorView::name);
    if (weights == tensors.end()) {
        throw std::invalid_argument("The checkpoint is missing its embedding weights");
    }
    embedding_weights_ = backend_->prepare_tensor(*weights);
}

ModelRunner::ModelRunner(const model::Checkpoint & checkpoint, model::DeviceSpec device) :
    decoder_(make_decoder(checkpoint, device)),
    model_sampling_defaults_(checkpoint.generation_defaults()) {}

ModelRunner ModelRunner::for_generation(std::unique_ptr<ExecutionBackend> embedding_backend,
                                        const model::Checkpoint &         checkpoint,
                                        model::DeviceSpec                 device) {
    auto        decoder = make_decoder(checkpoint, device);
    ModelRunner runner(std::move(embedding_backend), checkpoint);
    runner.decoder_ = std::move(decoder);
    return runner;
}

const model::DecoderModel & ModelRunner::decoder() const {
    if (!decoder_) {
        throw std::logic_error("This model runner has no CPU decoder");
    }
    return *decoder_;
}

std::unique_ptr<model::DecoderRequest> ModelRunner::start_request() const {
    return decoder().start_request();
}

std::vector<std::uint32_t> ModelRunner::generate(std::span<const std::uint32_t> prompt,
                                                 std::size_t                    max_new_tokens,
                                                 const SamplingConfig &         sampling,
                                                 const TokenHandler &           on_token) const {
    const auto limits = decoder().limits();
    if (prompt.empty() || max_new_tokens == 0) {
        throw std::invalid_argument("Generation needs a nonempty prompt and a positive token budget");
    }
    if (limits.vocabulary_size == 0 || limits.vocabulary_size - 1 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::logic_error("Decoder vocabulary does not fit in token IDs");
    }
    if (prompt.size() > limits.context_length || max_new_tokens > limits.context_length - prompt.size()) {
        throw std::invalid_argument("Prompt and token budget exceed the model context limit");
    }

    TokenSampler               sampler(merge_sampling_config(model_sampling_defaults_, sampling), prompt);
    const auto                 request = start_request();
    std::vector<std::uint32_t> generated;
    generated.reserve(max_new_tokens);

    const auto eos_ids = limits.eos_token_ids;
    while (generated.size() < max_new_tokens) {
        const auto input = generated.empty() ? prompt : std::span<const std::uint32_t>{ generated }.last(1);

        const auto logits   = request->forward(input);
        const auto token_id = sampler.select(logits, limits.vocabulary_size);
        generated.push_back(token_id);

        if (std::ranges::find(eos_ids, token_id) != eos_ids.end()) {
            break;
        }
        if (on_token && !on_token(token_id)) {
            break;
        }
    }
    return generated;
}

bool ModelRunner::is_eos_token(std::uint32_t token_id) const {
    const auto eos_token_ids = decoder().limits().eos_token_ids;
    return std::ranges::find(eos_token_ids, token_id) != eos_token_ids.end();
}

bool ModelRunner::has_embedding_weights() const {
    return static_cast<bool>(embedding_weights_);
}

const BackendTensor & ModelRunner::embedding_weights() const {
    if (!embedding_weights_) {
        throw std::logic_error("This model runner has no prepared embedding tensor");
    }
    return *embedding_weights_;
}

}  // namespace duckinfer
