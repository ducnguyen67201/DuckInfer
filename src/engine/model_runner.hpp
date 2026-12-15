#ifndef DUCKINFER_ENGINE_MODEL_RUNNER_HPP
#define DUCKINFER_ENGINE_MODEL_RUNNER_HPP

#include "backend/execution_backend.hpp"
#include "engine/kv_cache/kv_block_manager.hpp"
#include "model/checkpoint.hpp"
#include "model/cpu/memory_budget.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/decoder_model.hpp"
#include "model/device.hpp"
#include "sampling/sampling_config.hpp"
#include "sampling/token_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace duckinfer {

class PrefixCache;

void              require_cpu_support(const model::FamilyConfig & config);
void              require_decoder_device(model::DeviceSpec device);
model::DeviceSpec resolve_decoder_device(const model::FamilyConfig & config, model::DeviceSpec requested);

class ModelRunner {
  public:
    // Called for each selected non-EOS token. Return false to end generation.
    using TokenHandler   = std::function<bool(std::uint32_t)>;
    // Called before prefill. The reused count is absent when caching is disabled.
    using PrefillHandler = std::function<void(std::size_t, std::optional<std::size_t>)>;

    struct GenerationStep {
        std::uint32_t token_id;
        bool          reached_eos;
        bool          finished;
    };

    using DecodeBatchResult = std::variant<GenerationStep, std::exception_ptr>;

    class Generation {
      public:
        // Selects one token. The first step uses prefill logits.
        GenerationStep             advance();
        std::vector<std::uint32_t> take_tokens() &&;

      private:
        friend class ModelRunner;

        Generation(std::unique_ptr<model::DecoderRequest> request,
                   TokenSampler                           sampler,
                   model::DecoderLimits                   limits,
                   std::size_t                            max_new_tokens);
        GenerationStep sample_step(std::span<const float> logits);

        std::unique_ptr<model::DecoderRequest> request_;
        TokenSampler                           sampler_;
        model::DecoderLimits                   limits_;
        std::size_t                            max_new_tokens_;
        std::vector<float>                     prefill_logits_;
        std::vector<std::uint32_t>             tokens_;
        bool                                   finished_ = false;
    };

    ModelRunner(std::unique_ptr<ExecutionBackend> backend, const model::Checkpoint & checkpoint);
    explicit ModelRunner(const model::Checkpoint & checkpoint, model::DeviceSpec device = {});

    static ModelRunner for_generation(std::unique_ptr<ExecutionBackend> embedding_backend,
                                      const model::Checkpoint &         checkpoint,
                                      model::DeviceSpec                 device = {});

    // Called once by launch paths after the temporary checkpoint has been released.
    std::optional<model::cpu::MemoryBudget> configure_cpu_memory(const model::cpu::MemoryOptions & options,
                                                                 std::size_t                       prefix_bytes,
                                                                 bool                              serving);
    std::optional<KVBlockUsage>             cpu_kv_usage() const;

    std::unique_ptr<model::DecoderRequest> start_request() const;
    // Standalone generation skips prefix reuse. The runner must outlive the generation.
    Generation                             start_generation(std::span<const std::uint32_t> prompt,
                                                            std::size_t                    max_new_tokens,
                                                            const SamplingConfig &         sampling   = {},
                                                            const PrefillHandler &         on_prefill = {}) const;
    bool                                   supports_decode_batch() const noexcept;
    // Advances unfinished generations that have each sampled their first token.
    // A sampling error ends its row while the other generations continue.
    std::vector<DecodeBatchResult>         advance_decode_batch(std::span<Generation * const> generations) const;
    std::vector<std::uint32_t>             generate(std::span<const std::uint32_t> prompt,
                                                    std::size_t                    max_new_tokens,
                                                    const SamplingConfig &         sampling   = {},
                                                    const TokenHandler &           on_token   = {},
                                                    const PrefillHandler &         on_prefill = {}) const;
    bool                                   is_eos_token(std::uint32_t token_id) const;

    // Borrow the engine's cache during prefill only. An empty result leaves a waiting
    // request untouched. Impossible budgets are invalid arguments.
    std::optional<Generation> try_start_generation(std::span<const std::uint32_t> prompt,
                                                   std::size_t                    max_new_tokens,
                                                   PrefixCache &                  prefix_cache,
                                                   const SamplingConfig &         sampling   = {},
                                                   const PrefillHandler &         on_prefill = {}) const;

    bool                              has_embedding_weights() const;
    const BackendTensor &             embedding_weights() const;
    static constexpr std::string_view EMBEDDING_WEIGHT_NAME = "model.embed_tokens.weight";

  private:
    // CPU launch sets the page limit after loading weights. Direct callers use the backend default.
    struct WorkingKV {
        std::mutex                    mutex;
        std::optional<KVBlockManager> manager;
    };

    const KVBlockManager &      working_blocks(std::optional<std::size_t> max_pages = std::nullopt) const;
    const model::DecoderModel & decoder() const;
    model::DecoderLimits        generation_limits(std::size_t prompt_tokens, std::size_t max_new_tokens) const;

    std::unique_ptr<ExecutionBackend>    backend_;
    std::unique_ptr<BackendTensor>       embedding_weights_;
    std::unique_ptr<model::DecoderModel> decoder_;
    SamplingConfig                       model_sampling_defaults_;
    std::unique_ptr<WorkingKV>           working_kv_ = std::make_unique<WorkingKV>();
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_MODEL_RUNNER_HPP
