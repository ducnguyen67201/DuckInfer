#include "model_runner.hpp"

#include "backend/execution_backend.hpp"
#include "model/checkpoint.hpp"
#include "model/safetensors.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>

namespace duckinfer {

ModelRunner::ModelRunner(std::unique_ptr<ExecutionBackend> backend, const model::Checkpoint & checkpoint) :
    backend_(std::move(backend)) {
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

const BackendTensor & ModelRunner::embedding_weights() const {
    return *embedding_weights_;
}

}  // namespace duckinfer
