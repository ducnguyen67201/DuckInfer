#ifndef DUCKINFER_ENGINE_EXECUTION_MODEL_RUNNER_HPP
#define DUCKINFER_ENGINE_EXECUTION_MODEL_RUNNER_HPP

#include "backend/execution_backend.hpp"
#include "engine/execution/step.hpp"
#include "engine/kv_cache/kv_block_manager.hpp"
#include "model/checkpoint.hpp"
#include "model/cpu/memory_budget.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/decoder_model.hpp"
#include "model/device.hpp"
#include "model/weight_format.hpp"
#include "sampling/sampling_config.hpp"
#include "sampling/token_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace duckinfer {

// Check decoder support before loading weights. Auto tries CUDA device 0, then CPU.
void              require_cpu_support(const model::FamilyConfig & config);
void              require_decoder_device(model::DeviceSpec device);
model::DeviceSpec resolve_decoder_device(
    const model::FamilyConfig & config,
    model::DeviceSpec           requested,
    model::WeightFormat         format = model::WeightFormat::Fp32
);

// Shares one loaded model and KV pool across requests. Each generation owns its sampling state.
class ModelRunner {
  public:
    // Called for each selected non-EOS token. Return false to end generation.
    using TokenHandler = std::function<bool(std::uint32_t)>;

    // Called before prefill with the prompt length and reused token count.
    // Zero reused tokens means a miss, nullopt means caching is disabled.
    using PrefillHandler = std::function<void(std::size_t, std::optional<std::size_t>)>;

    class LocalExecutor;

    // Tracks one request from prefill to its last token. The runner must outlive it.
    class Generation {
      public:
        // Standalone generation samples from prefill logits, then decodes one token per call.
        GenerationStep advance();

        // Commit one accepted row. A partial prompt advances the cursor and returns no token.
        std::optional<GenerationStep> commit(const StepRowResult & row);

        // Move the generated token IDs out when the caller is done with this generation.
        std::vector<std::uint32_t> take_tokens() &&;

      private:
        friend class ModelRunner;
        friend class LocalExecutor;

        struct PendingStep {
            RequestKey  request;
            std::size_t input_count;
        };

        Generation(
            std::unique_ptr<model::DecoderRequest> request,
            KVBlockLease &                         lease,
            TokenSampler                           sampler,
            model::DecoderLimits                   limits,
            std::size_t                            max_new_tokens
        );
        GenerationStep select(std::span<const float> logits);
        GenerationStep record(GenerationStep step);

        std::unique_ptr<model::DecoderRequest> request_;
        // request_ owns this lease. The address survives moves of the generation.
        KVBlockLease *                         lease_;
        std::size_t                            position_;
        std::optional<PendingStep>             pending_;
        TokenSampler                           sampler_;
        model::DecoderLimits                   limits_;
        std::size_t                            max_new_tokens_;
        std::vector<std::uint32_t>             prompt_;
        std::vector<float>                     prefill_logits_;
        std::vector<std::uint32_t>             tokens_;
        bool                                   finished_ = false;
    };

    // Executes one synchronous turn for the engine. The executor holds tentative KV pages
    // while the plan borrows their handles. Abandoning preparation rolls back new bindings.
    class LocalExecutor {
      public:
        LocalExecutor(const ModelRunner & runner, StepId id) : runner_(runner), id_(id) {}

        // Borrow this turn's input and prepare only its KV rows. Zero allows the full suffix.
        StepRow
        prepare(RequestKey request, Generation & generation, std::size_t prefill_chunk_tokens = 0);

        // Run the plan once and report prompt progress, a sampled token or a row error.
        StepResult execute(const StepPlan & plan);

      private:
        // Keep the append guard alive while the row borrows newly bound page handles.
        struct Binding {
            StepRow      row;
            Generation & generation;
            KVAppend     append;
        };

        const ModelRunner &  runner_;
        StepId               id_;
        std::vector<Binding> bindings_;
        bool                 executed_ = false;
    };

    // The backend overload prepares the embedding tensor. The device overload loads a decoder.
    ModelRunner(std::unique_ptr<ExecutionBackend> backend, const model::Checkpoint & checkpoint);
    explicit ModelRunner(
        const model::Checkpoint & checkpoint,
        model::DeviceSpec         device = {},
        model::WeightFormat       format = model::WeightFormat::Fp32
    );

    // Prepare both the embedding tensor and a decoder for generation.
    static ModelRunner for_generation(
        std::unique_ptr<ExecutionBackend> embedding_backend,
        const model::Checkpoint &         checkpoint,
        model::DeviceSpec                 device = {}
    );

    // Size the pool once after releasing the temporary checkpoint. Only CPU returns a RAM budget.
    std::optional<model::cpu::MemoryBudget> configure_kv_memory(
        const model::cpu::MemoryOptions & options,
        std::size_t                       prefix_bytes,
        bool                              serving
    );
    KVBlockUsage kv_usage() const;
    bool         uses_cpu_decoder() const noexcept;

    // Direct decoder access charges KV pages as the request grows.
    std::unique_ptr<model::DecoderRequest> start_request() const;

    // Reserve capacity and run prefill. A busy pool raises KVCapacityBusy.
    Generation start_generation(
        std::span<const std::uint32_t> prompt,
        std::size_t                    max_new_tokens,
        const SamplingConfig &         sampling   = {},
        const PrefillHandler &         on_prefill = {}
    ) const;

    bool supports_decode_batch() const noexcept;

    // Run the sampling loop and report each non-EOS token to the optional callback.
    std::vector<std::uint32_t> generate(
        std::span<const std::uint32_t> prompt,
        std::size_t                    max_new_tokens,
        const SamplingConfig &         sampling   = {},
        const TokenHandler &           on_token   = {},
        const PrefillHandler &         on_prefill = {}
    ) const;
    bool is_eos_token(std::uint32_t token_id) const;

    // The engine defers prefill to the next plan. On admission the generation takes the prompt.
    // If credits are busy, nullopt leaves the prompt with the caller for retry.
    std::optional<Generation> try_prepare_generation(
        std::vector<std::uint32_t> & prompt,
        std::size_t                  max_new_tokens,
        const SamplingConfig &       sampling   = {},
        const PrefillHandler &       on_prefill = {}
    ) const;

    // Run prefill on admission. A busy pool returns nullopt so the caller can retry.
    // A request that exceeds the entire pool throws std::invalid_argument.
    std::optional<Generation> try_start_generation(
        std::span<const std::uint32_t> prompt,
        std::size_t                    max_new_tokens,
        const SamplingConfig &         sampling   = {},
        const PrefillHandler &         on_prefill = {}
    ) const;

    // A prepared embedding tensor belongs to this runner. Check availability before borrowing it.
    bool                              has_embedding_weights() const;
    const BackendTensor &             embedding_weights() const;
    static constexpr std::string_view EMBEDDING_WEIGHT_NAME = "model.embed_tokens.weight";

  private:
    // CPU launch sets the page limit after loading weights. Direct callers use the backend default.
    struct WorkingKV {
        std::mutex                    mutex;
        std::optional<KVBlockManager> manager;
    };

    std::optional<Generation> try_bind_generation(
        std::span<const std::uint32_t> prompt,
        std::size_t                    max_new_tokens,
        const SamplingConfig &         sampling,
        const PrefillHandler &         on_prefill
    ) const;

    const KVBlockManager & working_blocks(
        std::optional<std::size_t> max_pages    = std::nullopt,
        std::size_t                prefix_bytes = 0
    ) const;
    const model::DecoderModel & decoder() const;
    model::DecoderLimits generation_limits(std::size_t prompt_tokens, std::size_t max_new_tokens)
        const;

    std::unique_ptr<ExecutionBackend>    backend_;
    std::unique_ptr<BackendTensor>       embedding_weights_;
    std::unique_ptr<model::DecoderModel> decoder_;
    SamplingConfig                       model_sampling_defaults_;
    std::unique_ptr<WorkingKV>           working_kv_ = std::make_unique<WorkingKV>();
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_EXECUTION_MODEL_RUNNER_HPP
