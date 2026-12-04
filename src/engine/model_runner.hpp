#ifndef DUCKINFER_ENGINE_MODEL_RUNNER_HPP
#define DUCKINFER_ENGINE_MODEL_RUNNER_HPP

#include "backend/execution_backend.hpp"

#include <memory>
#include <string_view>

namespace duckinfer::model {
class Checkpoint;
}

namespace duckinfer {

class ModelRunner {
  public:
    ModelRunner(std::unique_ptr<ExecutionBackend> backend, const model::Checkpoint & checkpoint);

    const BackendTensor &             embedding_weights() const;
    static constexpr std::string_view EMBEDDING_WEIGHT_NAME = "model.embed_tokens.weight";

  private:
    std::unique_ptr<ExecutionBackend> backend_;
    std::unique_ptr<BackendTensor>    embedding_weights_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_MODEL_RUNNER_HPP
