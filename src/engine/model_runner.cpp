#include "model_runner.hpp"

#include "backend/execution_backend.hpp"
#include "engine/kv_cache/kv_block_manager.hpp"
#include "engine/kv_cache/prefix_cache.hpp"
#include "model/cacheable_decoder_request.hpp"
#include "model/checkpoint.hpp"
#include "model/cpu/available_memory.hpp"
#include "model/cpu/dense_decoder_model.hpp"
#include "model/cpu/memory_budget.hpp"
#include "model/cpu/memory_options.hpp"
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
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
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

std::vector<float> prefill_with_cache(model::CacheableDecoderRequest & request,
                                      std::span<const std::uint32_t>   prompt,
                                      std::size_t                      reused_tokens,
                                      PrefixCache &                    prefix_cache) {
    auto logits = request.forward(prompt.subspan(reused_tokens));
    try {
        prefix_cache.publish_prefill(prompt, [&request](std::size_t position) {
            return request.copy_kv_block(position, PrefixCache::BLOCK_TOKENS);
        });
    } catch (const std::bad_alloc &) {
        // A successful prefill can still be used if retaining a copy fails.
        return logits;
    }
    return logits;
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

std::optional<model::cpu::MemoryBudget> ModelRunner::configure_cpu_memory(const model::cpu::MemoryOptions & options,
                                                                          std::size_t prefix_bytes,
                                                                          bool        serving) {
    auto * cpu = dynamic_cast<model::cpu::DenseDecoderModel *>(decoder_.get());
    if (cpu == nullptr) {
        if (options.utilization_ppm || options.kv_bytes) {
            std::cerr << "CPU memory options ignored for the selected non-CPU decoder\n";
        }
        return std::nullopt;
    }
    const auto & decoder  = cpu->decoder();
    const auto   snapshot = model::cpu::available_memory();
    const auto   costs    = model::cpu::estimate_memory_costs(decoder.config(), prefix_bytes, serving);
    auto         plan     = model::cpu::plan_memory(snapshot, options, costs);
    working_blocks(plan.max_pages);
    return plan;
}

const KVBlockManager & ModelRunner::working_blocks(std::optional<std::size_t> max_pages) const {
    const std::lock_guard lock(working_kv_->mutex);
    auto &                manager = working_kv_->manager;
    if (!manager) {
        manager.emplace(decoder().make_page_store(max_pages));
    } else if (max_pages) {
        throw std::logic_error("CPU working KV pool has already been configured");
    }
    return *manager;
}

std::optional<KVBlockUsage> ModelRunner::cpu_kv_usage() const {
    if (dynamic_cast<model::cpu::DenseDecoderModel *>(decoder_.get()) == nullptr) {
        return std::nullopt;
    }
    const std::lock_guard lock(working_kv_->mutex);
    return working_kv_->manager ? working_kv_->manager->usage() : KVBlockUsage{};
}

const model::DecoderModel & ModelRunner::decoder() const {
    if (!decoder_) {
        throw std::logic_error("This model runner has no CPU decoder");
    }
    return *decoder_;
}

std::unique_ptr<model::DecoderRequest> ModelRunner::start_request() const {
    return decoder().bind_request(working_blocks().direct());
}

ModelRunner::Generation::Generation(std::unique_ptr<model::DecoderRequest> request,
                                    TokenSampler                           sampler,
                                    model::DecoderLimits                   limits,
                                    std::size_t                            max_new_tokens) :
    request_(std::move(request)),
    sampler_(std::move(sampler)),
    limits_(limits),
    max_new_tokens_(max_new_tokens) {
    tokens_.reserve(max_new_tokens_);
}

ModelRunner::GenerationStep ModelRunner::Generation::advance() {
    if (finished_) {
        throw std::logic_error("Generation has already finished");
    }
    const auto logits =
        tokens_.empty() ? std::move(prefill_logits_) : request_->forward(std::span{ &tokens_.back(), 1 });
    return sample_step(logits);
}

ModelRunner::GenerationStep ModelRunner::Generation::sample_step(std::span<const float> logits) {
    const auto token_id = sampler_.select(logits, limits_.vocabulary_size);
    tokens_.push_back(token_id);

    const bool reached_eos = std::ranges::find(limits_.eos_token_ids, token_id) != limits_.eos_token_ids.end();
    finished_              = reached_eos || tokens_.size() == max_new_tokens_;
    return { token_id, reached_eos, finished_ };
}

std::vector<std::uint32_t> ModelRunner::Generation::take_tokens() && {
    return std::move(tokens_);
}

model::DecoderLimits ModelRunner::generation_limits(std::size_t prompt_tokens, std::size_t max_new_tokens) const {
    const auto limits = decoder().limits();
    if (prompt_tokens == 0 || max_new_tokens == 0) {
        throw std::invalid_argument("Generation needs a nonempty prompt and a positive token budget");
    }
    if (limits.vocabulary_size == 0 || limits.vocabulary_size - 1 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::logic_error("Decoder vocabulary does not fit in token IDs");
    }
    if (prompt_tokens > limits.context_length || max_new_tokens > limits.context_length - prompt_tokens) {
        throw std::invalid_argument("Prompt and token budget exceed the model context limit");
    }
    return limits;
}

ModelRunner::Generation ModelRunner::start_generation(std::span<const std::uint32_t> prompt,
                                                      std::size_t                    max_new_tokens,
                                                      const SamplingConfig &         sampling,
                                                      const PrefillHandler &         on_prefill) const {
    PrefixCache disabled(0);
    auto        generation = try_start_generation(prompt, max_new_tokens, disabled, sampling, on_prefill);
    if (!generation) {
        throw KVCapacityBusy("Other requests hold the required working KV pages");
    }
    return std::move(*generation);
}

std::optional<ModelRunner::Generation> ModelRunner::try_start_generation(std::span<const std::uint32_t> prompt,
                                                                         std::size_t                    max_new_tokens,
                                                                         PrefixCache &                  prefix_cache,
                                                                         const SamplingConfig &         sampling,
                                                                         const PrefillHandler & on_prefill) const {
    const auto limits    = generation_limits(prompt.size(), max_new_tokens);
    auto       admission = working_blocks().reserve(prompt.size() + max_new_tokens);
    if (std::holds_alternative<KVBlockManager::Wait>(admission)) {
        return std::nullopt;
    }
    if (const auto * rejected = std::get_if<KVBlockManager::Reject>(&admission)) {
        throw std::invalid_argument(rejected->reason);
    }
    auto blocks = std::move(std::get<KVBlockManager::Ready>(admission).lease);

    TokenSampler sampler(merge_sampling_config(model_sampling_defaults_, sampling), prompt);
    Generation   generation(decoder().bind_request(std::move(blocks)), std::move(sampler), limits, max_new_tokens);
    auto &       request = generation.request_;

    auto * cache_request =
        prefix_cache.enabled() ? dynamic_cast<model::CacheableDecoderRequest *>(request.get()) : nullptr;
    std::optional<std::size_t> reused_tokens;
    if (cache_request != nullptr) {
        reused_tokens = 0;
        try {
            const auto prefix = prefix_cache.acquire_prefix(prompt, prompt.size() - 1);
            for (const auto & pinned : prefix.blocks()) {
                cache_request->restore_kv_block(*pinned.block, PrefixCache::BLOCK_TOKENS);
            }
            reused_tokens = prefix.token_count();
        } catch (const std::bad_alloc &) {
            // Retry full prefill without relinquishing this request's admission credits.
            cache_request->discard_restored_prefix();
            cache_request = nullptr;
        }
    }
    if (on_prefill) {
        on_prefill(prompt.size(), reused_tokens);
    }

    generation.prefill_logits_ =
        cache_request != nullptr ? prefill_with_cache(*cache_request, prompt, reused_tokens.value_or(0), prefix_cache) :
                                   request->forward(prompt);
    return generation;
}

bool ModelRunner::supports_decode_batch() const noexcept {
    return decoder_ && decoder_->supports_decode_batch();
}

std::vector<ModelRunner::DecodeBatchResult> ModelRunner::advance_decode_batch(
    std::span<Generation * const> generations) const {
    if (generations.empty()) {
        return {};
    }

    std::vector<model::DecodeBatchRow> rows;
    rows.reserve(generations.size());
    for (const auto * generation : generations) {
        if (generation == nullptr || !generation->request_ || generation->finished_ || generation->tokens_.empty()) {
            throw std::logic_error("A generation in the batch is not ready for decode");
        }
        rows.push_back({ *generation->request_, generation->tokens_.back() });
    }

    const auto                     vocabulary_size = decoder().limits().vocabulary_size;
    std::vector<DecodeBatchResult> results;
    results.reserve(generations.size());
    const auto logits = decoder().forward_decode_batch(rows);
    if (!logits) {
        throw std::logic_error("The decoder does not support batched decode");
    }
    if (vocabulary_size == 0 || logits->size() / vocabulary_size != rows.size() ||
        logits->size() % vocabulary_size != 0) {
        throw std::runtime_error("Decoder produced invalid batched logits");
    }

    const auto logits_rows = std::span<const float>(*logits);
    for (std::size_t row = 0; row < generations.size(); ++row) {
        auto &     generation = *generations[row];
        const auto row_logits = logits_rows.subspan(row * vocabulary_size, vocabulary_size);
        try {
            results.emplace_back(generation.sample_step(row_logits));
        } catch (const std::exception &) {
            generation.finished_ = true;
            results.emplace_back(std::current_exception());
        }
    }
    return results;
}

std::vector<std::uint32_t> ModelRunner::generate(std::span<const std::uint32_t> prompt,
                                                 std::size_t                    max_new_tokens,
                                                 const SamplingConfig &         sampling,
                                                 const TokenHandler &           on_token,
                                                 const PrefillHandler &         on_prefill) const {
    auto generation = start_generation(prompt, max_new_tokens, sampling, on_prefill);
    for (;;) {
        const auto step = generation.advance();
        if (step.reached_eos || (on_token && !on_token(step.token_id)) || step.finished) {
            return std::move(generation).take_tokens();
        }
    }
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
