#ifndef DUCKINFER_ENGINE_MODEL_RUNNER_HPP
#define DUCKINFER_ENGINE_MODEL_RUNNER_HPP

#include "backend/execution_backend.hpp"
#include "model/checkpoint.hpp"
#include "model/decoder_model.hpp"
#include "sampling/sampling_config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace duckinfer {

void require_cpu_support(const model::FamilyConfig & config);

class ModelRunner {
  public:
    ModelRunner(std::unique_ptr<ExecutionBackend> backend, const model::Checkpoint & checkpoint);
    explicit ModelRunner(const model::Checkpoint & checkpoint);

    static ModelRunner for_cpu_generation(std::unique_ptr<ExecutionBackend> embedding_backend,
                                          const model::Checkpoint &         checkpoint);

    std::unique_ptr<model::DecoderRequest> start_request() const;
    std::vector<std::uint32_t>             generate(std::span<const std::uint32_t> prompt,
                                                    std::size_t                    max_new_tokens,
                                                    const SamplingConfig &         sampling = {}) const;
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
