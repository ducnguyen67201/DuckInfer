#ifndef DUCKINFER_ENGINE_MODEL_RUNNER_HPP
#define DUCKINFER_ENGINE_MODEL_RUNNER_HPP

#include "backend/execution_backend.hpp"
#include "model/checkpoint.hpp"
#include "model/decoder_model.hpp"
#include "model/device.hpp"
#include "sampling/sampling_config.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace duckinfer {

class KVCacheManager;

void              require_cpu_support(const model::FamilyConfig & config);
void              require_decoder_device(model::DeviceSpec device);
model::DeviceSpec resolve_decoder_device(const model::FamilyConfig & config, model::DeviceSpec requested);

class ModelRunner {
  public:
    // Called for each selected non-EOS token. Return false to end generation.
    using TokenHandler   = std::function<bool(std::uint32_t)>;
    // Called before prefill. The reused count is absent when caching is disabled.
    using PrefillHandler = std::function<void(std::size_t, std::optional<std::size_t>)>;

    ModelRunner(std::unique_ptr<ExecutionBackend> backend, const model::Checkpoint & checkpoint);
    explicit ModelRunner(const model::Checkpoint & checkpoint, model::DeviceSpec device = {});

    static ModelRunner for_generation(std::unique_ptr<ExecutionBackend> embedding_backend,
                                      const model::Checkpoint &         checkpoint,
                                      model::DeviceSpec                 device = {});

    std::unique_ptr<model::DecoderRequest> start_request() const;
    std::vector<std::uint32_t>             generate(std::span<const std::uint32_t> prompt,
                                                    std::size_t                    max_new_tokens,
                                                    const SamplingConfig &         sampling   = {},
                                                    const TokenHandler &           on_token   = {},
                                                    const PrefillHandler &         on_prefill = {},
                                                    KVCacheManager *               kv_cache   = nullptr) const;
    bool                                   is_eos_token(std::uint32_t token_id) const;

    bool                              has_embedding_weights() const;
    const BackendTensor &             embedding_weights() const;
    static constexpr std::string_view EMBEDDING_WEIGHT_NAME = "model.embed_tokens.weight";

  private:
    const model::DecoderModel & decoder() const;

    std::unique_ptr<ExecutionBackend>    backend_;
    std::unique_ptr<BackendTensor>       embedding_weights_;
    std::unique_ptr<model::DecoderModel> decoder_;
    SamplingConfig                       model_sampling_defaults_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_MODEL_RUNNER_HPP
