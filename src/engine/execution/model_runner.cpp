#include "model_runner.hpp"

#include "backend/execution_backend.hpp"
#include "engine/execution/step.hpp"
#include "engine/kv_cache/kv_block_manager.hpp"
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

std::unique_ptr<model::DecoderModel> build_cpu_decoder(
    const model::qwen2::Qwen2Config &  config,
    std::span<const model::TensorView> tensors,
    model::WeightFormat                format
) {
    return std::make_unique<model::qwen2::Qwen2Model>(config, tensors, format);
}

std::unique_ptr<model::DecoderModel> build_cpu_decoder(
    const model::llama::LlamaConfig &  config,
    std::span<const model::TensorView> tensors,
    model::WeightFormat
) {
    return std::make_unique<model::llama::LlamaModel>(config, tensors);
}

std::unique_ptr<model::DecoderModel>
make_cpu_decoder(const model::Checkpoint & checkpoint, model::WeightFormat format) {
    const auto & family_config = checkpoint.family_config();
    const auto   tensors       = checkpoint.tensors();

    const auto build_from_config = [tensors, format](const auto & config) {
        return build_cpu_decoder(config, tensors, format);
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

std::unique_ptr<model::DecoderModel>
make_cuda_decoder(const model::Checkpoint & checkpoint, int ordinal) {
    const auto tensors           = checkpoint.tensors();
    const auto build_from_config = [tensors, ordinal](const auto & config) {
        // The family checks its architecture and binds its checkpoint tensor names.
        const auto dense_config  = require_dense_config(config, "CUDA");
        const auto dense_tensors = bind_model_tensors(config, tensors);
        return std::make_unique<model::cuda::CudaDenseDecoderModel>(
            dense_config,
            dense_tensors,
            ordinal
        );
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

std::unique_ptr<model::DecoderModel> make_decoder(
    const model::Checkpoint & checkpoint,
    model::DeviceSpec         device,
    model::WeightFormat       format
) {
    if (device.kind == model::DeviceKind::Auto || format != model::WeightFormat::Fp32) {
        device = resolve_decoder_device(checkpoint.family_config(), device, format);
    }
#ifdef DUCKINFER_HAS_CUDA
    if (device.kind == model::DeviceKind::Cuda) {
        const auto ordinal = model::cuda::require_device(device);
        return make_cuda_decoder(checkpoint, ordinal);
    }
#endif
    require_decoder_device(device);
    return make_cpu_decoder(checkpoint, format);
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
        throw std::runtime_error(
            "Device '" + model::format_device(device) + "' is unavailable for inference"
        );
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
        config
    );
}

model::DeviceSpec resolve_decoder_device(
    const model::FamilyConfig & config,
    model::DeviceSpec           requested,
    model::WeightFormat         format
) {
    if (format != model::WeightFormat::Fp32) {
        if (!std::holds_alternative<model::qwen2::Qwen2Config>(config)) {
            throw std::invalid_argument("This projection mode requires Qwen2");
        }
        if (requested.kind != model::DeviceKind::Auto && requested.kind != model::DeviceKind::Cpu) {
            throw std::invalid_argument("This projection mode requires CPU");
        }
        requested.kind = model::DeviceKind::Cpu;
    }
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

ModelRunner::ModelRunner(
    std::unique_ptr<ExecutionBackend> backend,
    const model::Checkpoint &         checkpoint
) :
    backend_(std::move(backend)),
    model_sampling_defaults_(checkpoint.generation_defaults()) {
    if (!backend_) {
        throw std::invalid_argument("A model runner needs an execution backend");
    }

    const auto tensors = checkpoint.tensors();
    const auto weights =
        std::ranges::find(tensors, EMBEDDING_WEIGHT_NAME, &model::TensorView::name);
    if (weights == tensors.end()) {
        throw std::invalid_argument("The checkpoint is missing its embedding weights");
    }
    embedding_weights_ = backend_->prepare_tensor(*weights);
}

ModelRunner::ModelRunner(
    const model::Checkpoint & checkpoint,
    model::DeviceSpec         device,
    model::WeightFormat       format
) :
    decoder_(make_decoder(checkpoint, device, format)),
    model_sampling_defaults_(checkpoint.generation_defaults()) {}

ModelRunner ModelRunner::for_generation(
    std::unique_ptr<ExecutionBackend> embedding_backend,
    const model::Checkpoint &         checkpoint,
    model::DeviceSpec                 device
) {
    auto        decoder = make_decoder(checkpoint, device, model::WeightFormat::Fp32);
    ModelRunner runner(std::move(embedding_backend), checkpoint);
    runner.decoder_ = std::move(decoder);
    return runner;
}

std::optional<model::cpu::MemoryBudget> ModelRunner::configure_kv_memory(
    const model::cpu::MemoryOptions & options,
    std::size_t                       prefix_bytes,
    bool                              serving
) {
    auto * cpu = dynamic_cast<model::cpu::DenseDecoderModel *>(decoder_.get());
    if (cpu == nullptr) {
        if (options.utilization_ppm || options.kv_bytes) {
            std::cerr << "CPU memory options ignored for the selected non-CPU decoder\n";
        }
        if (decoder_) {
            working_blocks(std::nullopt, prefix_bytes);
        }
        return std::nullopt;
    }
    const auto & decoder  = cpu->decoder();
    const auto   snapshot = model::cpu::available_memory();
    const auto   costs = model::cpu::estimate_memory_costs(decoder.config(), prefix_bytes, serving);
    auto         plan  = model::cpu::plan_memory(snapshot, options, costs);
    working_blocks(plan.max_pages, prefix_bytes);
    return plan;
}

const KVBlockManager &
ModelRunner::working_blocks(std::optional<std::size_t> max_pages, std::size_t prefix_bytes) const {
    const std::lock_guard lock(working_kv_->mutex);
    auto &                manager = working_kv_->manager;
    if (!manager) {
        manager.emplace(decoder().make_page_store(max_pages), prefix_bytes);
    } else if (max_pages || prefix_bytes != 0) {
        throw std::logic_error("Working KV pool has already been configured");
    }
    return *manager;
}

bool ModelRunner::uses_cpu_decoder() const noexcept {
    return dynamic_cast<model::cpu::DenseDecoderModel *>(decoder_.get()) != nullptr;
}

KVBlockUsage ModelRunner::kv_usage() const {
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

ModelRunner::Generation::Generation(
    std::unique_ptr<model::DecoderRequest> request,
    KVBlockLease &                         lease,
    TokenSampler                           sampler,
    model::DecoderLimits                   limits,
    std::size_t                            max_new_tokens
) :
    request_(std::move(request)),
    lease_(&lease),
    position_(lease.shared_tokens()),
    sampler_(std::move(sampler)),
    limits_(limits),
    max_new_tokens_(max_new_tokens) {
    tokens_.reserve(max_new_tokens_);
}

GenerationStep ModelRunner::Generation::advance() {
    if (finished_ || pending_ || (tokens_.empty() && prefill_logits_.empty())) {
        throw std::logic_error("Generation is not ready for standalone sampling");
    }
    if (tokens_.empty()) {
        auto logits = std::move(prefill_logits_);
        return record(select(logits));
    }
    auto logits = request_->forward(std::span{ &tokens_.back(), 1 });
    ++position_;
    return record(select(logits));
}

GenerationStep ModelRunner::Generation::select(std::span<const float> logits) {
    const auto token_id = sampler_.select(logits, limits_.vocabulary_size);
    const bool reached_eos =
        std::ranges::find(limits_.eos_token_ids, token_id) != limits_.eos_token_ids.end();
    return { token_id, reached_eos, reached_eos || tokens_.size() + 1 == max_new_tokens_ };
}

GenerationStep ModelRunner::Generation::record(GenerationStep step) {
    tokens_.push_back(step.token_id);
    finished_ = step.finished;
    return step;
}

std::optional<GenerationStep> ModelRunner::Generation::commit(const StepRowResult & row) {
    if (!pending_ || pending_->request != row.request || row.position != position_ ||
        row.computed != pending_->input_count) {
        throw std::logic_error("Generation received an unexpected step result");
    }
    const bool prefill = tokens_.empty();
    const bool partial = prefill && row.computed < prompt_.size() - position_;
    if (partial != std::holds_alternative<PrefillProgress>(row.outcome)) {
        throw std::logic_error("Step outcome does not match prompt progress");
    }
    const auto * step = std::get_if<GenerationStep>(&row.outcome);
    if (!partial && step == nullptr) {
        throw std::logic_error("Cannot commit a failed step");
    }
    if (prefill && !partial) {
        // Forward, including any device work, completed before this row was accepted.
        lease_->publish_prefix(prompt_);
        std::vector<std::uint32_t>().swap(prompt_);
    }
    position_ += row.computed;
    pending_.reset();
    if (partial) {
        return std::nullopt;
    }
    return record(*step);
}

std::vector<std::uint32_t> ModelRunner::Generation::take_tokens() && {
    return std::move(tokens_);
}

model::DecoderLimits
ModelRunner::generation_limits(std::size_t prompt_tokens, std::size_t max_new_tokens) const {
    const auto limits = decoder().limits();
    if (prompt_tokens == 0 || max_new_tokens == 0) {
        throw std::invalid_argument("Generation needs a nonempty prompt and a positive token budget"
        );
    }
    if (limits.vocabulary_size == 0 ||
        limits.vocabulary_size - 1 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::logic_error("Decoder vocabulary does not fit in token IDs");
    }
    if (prompt_tokens > limits.context_length ||
        max_new_tokens > limits.context_length - prompt_tokens) {
        throw std::invalid_argument("Prompt and token budget exceed the model context limit");
    }
    return limits;
}

ModelRunner::Generation ModelRunner::start_generation(
    std::span<const std::uint32_t> prompt,
    std::size_t                    max_new_tokens,
    const SamplingConfig &         sampling,
    const PrefillHandler &         on_prefill
) const {
    auto generation = try_start_generation(prompt, max_new_tokens, sampling, on_prefill);
    if (!generation) {
        throw KVCapacityBusy("Other requests hold the required working KV pages");
    }
    return std::move(*generation);
}

std::optional<ModelRunner::Generation> ModelRunner::try_start_generation(
    std::span<const std::uint32_t> prompt,
    std::size_t                    max_new_tokens,
    const SamplingConfig &         sampling,
    const PrefillHandler &         on_prefill
) const {
    auto generation = try_bind_generation(prompt, max_new_tokens, sampling, on_prefill);
    if (generation) {
        generation->prefill_logits_ =
            generation->request_->forward(prompt.subspan(generation->position_));
        generation->position_ = prompt.size();
        generation->lease_->publish_prefix(prompt);
    }
    return generation;
}

std::optional<ModelRunner::Generation> ModelRunner::try_prepare_generation(
    std::vector<std::uint32_t> & prompt,
    std::size_t                  max_new_tokens,
    const SamplingConfig &       sampling,
    const PrefillHandler &       on_prefill
) const {
    auto generation = try_bind_generation(prompt, max_new_tokens, sampling, on_prefill);
    if (generation) {
        generation->prompt_.swap(prompt);
    }
    return generation;
}

std::optional<ModelRunner::Generation> ModelRunner::try_bind_generation(
    std::span<const std::uint32_t> prompt,
    std::size_t                    max_new_tokens,
    const SamplingConfig &         sampling,
    const PrefillHandler &         on_prefill
) const {
    const auto limits    = generation_limits(prompt.size(), max_new_tokens);
    auto       admission = working_blocks().reserve(prompt.size() + max_new_tokens);
    if (std::holds_alternative<KVBlockManager::Wait>(admission)) {
        return std::nullopt;
    }
    if (const auto * rejected = std::get_if<KVBlockManager::Reject>(&admission)) {
        throw std::invalid_argument(rejected->reason);
    }
    auto blocks = std::move(std::get<KVBlockManager::Ready>(admission).lease);

    // The decoder request keeps the lease alive through every turn.
    auto &                     lease = *blocks;
    std::optional<std::size_t> reused_tokens;
    if (lease.prefix_enabled()) {
        reused_tokens = lease.attach_prefix(prompt);
    }
    TokenSampler sampler(merge_sampling_config(model_sampling_defaults_, sampling), prompt);
    Generation   generation(
        decoder().bind_request(std::move(blocks)),
        lease,
        std::move(sampler),
        limits,
        max_new_tokens
    );
    if (on_prefill) {
        on_prefill(prompt.size(), reused_tokens);
    }

    return generation;
}

bool ModelRunner::supports_decode_batch() const noexcept {
    return decoder_ && decoder_->supports_decode_batch();
}

StepRow ModelRunner::LocalExecutor::prepare(
    RequestKey   request,
    Generation & generation,
    std::size_t  prefill_chunk_tokens
) {
    const std::span<const std::uint32_t> prompt = generation.prompt_;
    if (executed_ || !generation.request_ || generation.finished_ || generation.pending_ ||
        !generation.prefill_logits_.empty()) {
        throw std::logic_error("Generation is not ready for a step");
    }
    const bool prefill = generation.tokens_.empty();
    if (prefill && generation.position_ >= prompt.size()) {
        throw std::logic_error("Prefill needs at least one uncached token");
    }
    if (!bindings_.empty() &&
        (prefill || bindings_.front().row.operation != StepOperation::Decode ||
         !runner_.supports_decode_batch())) {
        throw std::logic_error("Only CPU decode rows can share a step");
    }
    for (const auto & binding : bindings_) {
        if (binding.row.request.slot == request.slot || &binding.generation == &generation) {
            throw std::logic_error("Duplicate request in step");
        }
    }
    auto                           operation = StepOperation::Decode;
    std::span<const std::uint32_t> input;
    if (prefill) {
        input     = prompt.subspan(generation.position_);
        operation = StepOperation::Prefill;
        if (prefill_chunk_tokens != 0 && input.size() > prefill_chunk_tokens) {
            input     = input.first(prefill_chunk_tokens);
            operation = StepOperation::PrefillChunk;
        }
    } else {
        input = std::span(generation.tokens_).last(1);
    }
    auto    append = generation.lease_->prepare_append(generation.position_, input.size());
    StepRow row{ request, operation, generation.position_, input, append.new_blocks() };
    bindings_.push_back({ row, generation, std::move(append) });
    return row;
}

StepResult ModelRunner::LocalExecutor::execute(const StepPlan & plan) {
    if (executed_ || plan.id != id_ || plan.rows.empty() || plan.rows.size() != bindings_.size()) {
        throw std::logic_error("Unexpected or repeated step plan");
    }
    executed_ = true;
    std::vector<model::DecodeBatchRow> batch;
    if (plan.rows.size() > 1) {
        batch.reserve(plan.rows.size());
    }
    for (std::size_t i = 0; i < bindings_.size(); ++i) {
        const auto & row      = plan.rows[i];
        const auto & expected = bindings_[i].row;
        if (row.request != expected.request || row.operation != expected.operation ||
            row.position != expected.position || row.input.data() != expected.input.data() ||
            row.input.size() != expected.input.size() ||
            row.new_blocks.data() != expected.new_blocks.data() ||
            row.new_blocks.size() != expected.new_blocks.size()) {
            throw std::logic_error("Step row differs from its prepared KV view");
        }
        if (plan.rows.size() > 1) {
            batch.push_back({ *bindings_[i].generation.request_, row.input.front() });
        }
    }

    StepResult result{ plan.id, {} };
    result.rows.reserve(plan.rows.size());
    const auto                        vocabulary = runner_.decoder().limits().vocabulary_size;
    std::optional<std::vector<float>> logits;
    if (batch.empty()) {
        logits = bindings_.front().generation.request_->forward(plan.rows.front().input);
    } else {
        logits = runner_.decoder().forward_decode_batch(batch);
    }
    if (!logits || vocabulary == 0 || logits->size() / vocabulary != bindings_.size() ||
        logits->size() % vocabulary != 0) {
        throw std::runtime_error("Decoder produced invalid step logits");
    }

    // The entire forward succeeded. Each sampler can now succeed or fail independently.
    for (std::size_t i = 0; i < bindings_.size(); ++i) {
        auto & binding = bindings_[i];
        binding.append.commit();
        const auto & row        = plan.rows[i];
        auto &       generation = binding.generation;
        generation.pending_     = Generation::PendingStep{ row.request, row.input.size() };
        StepRowResult completed{ row.request, row.position, row.input.size(), PrefillProgress{} };
        // A partial prompt has no output token. Leave sampling history and RNG untouched.
        if (row.operation == StepOperation::PrefillChunk) {
            result.rows.push_back(completed);
            continue;
        }
        try {
            completed.outcome =
                generation.select(std::span(*logits).subspan(i * vocabulary, vocabulary));
        } catch (const std::exception &) {
            generation.finished_ = true;
            completed.outcome    = std::current_exception();
        }
        result.rows.push_back(std::move(completed));
    }
    return result;
}

std::vector<std::uint32_t> ModelRunner::generate(
    std::span<const std::uint32_t> prompt,
    std::size_t                    max_new_tokens,
    const SamplingConfig &         sampling,
    const TokenHandler &           on_token,
    const PrefillHandler &         on_prefill
) const {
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
