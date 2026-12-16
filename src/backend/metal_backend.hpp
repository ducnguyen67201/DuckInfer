#ifndef DUCKINFER_BACKEND_METAL_BACKEND_HPP
#define DUCKINFER_BACKEND_METAL_BACKEND_HPP

#include "execution_backend.hpp"

namespace duckinfer {

// Stores tensors in shared Metal buffers on the system's default device.
class MetalBackend final : public ExecutionBackend {
  public:
    MetalBackend();
    ~MetalBackend() override;

    // The returned tensor owns its buffer independently of the host tensor.
    std::unique_ptr<BackendTensor> prepare_tensor(const model::TensorView & tensor) const override;

    // Wait for the GPU copy and return the tensor bytes without alignment padding.
    std::vector<std::byte> read_back(const BackendTensor & tensor) const override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_BACKEND_METAL_BACKEND_HPP
