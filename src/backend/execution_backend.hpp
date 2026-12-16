#ifndef DUCKINFER_BACKEND_EXECUTION_BACKEND_HPP
#define DUCKINFER_BACKEND_EXECUTION_BACKEND_HPP

#include "model/safetensors.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace duckinfer {

// A prepared tensor keeps a copy of its shape, type and logical byte count.
// The concrete backend supplies the storage, which may include alignment padding.
class BackendTensor {
  public:
    virtual ~BackendTensor() = default;

    BackendTensor(const BackendTensor &)             = delete;
    BackendTensor & operator=(const BackendTensor &) = delete;

    std::span<const std::size_t> shape() const { return shape_; }

    model::TensorDType dtype() const { return dtype_; }

    std::size_t byte_size() const { return byte_size_; }

  protected:
    explicit BackendTensor(const model::TensorView & source) :
        shape_(source.shape),
        dtype_(source.dtype),
        byte_size_(source.bytes.size()) {}

  private:
    std::vector<std::size_t> shape_;
    model::TensorDType       dtype_;
    std::size_t              byte_size_;
};

// Transfer checkpoint tensors to backend storage and copy their logical bytes back to the host.
class ExecutionBackend {
  public:
    virtual ~ExecutionBackend() = default;

    virtual std::unique_ptr<BackendTensor> prepare_tensor(const model::TensorView & tensor
    ) const                                                                              = 0;
    virtual std::vector<std::byte>         read_back(const BackendTensor & tensor) const = 0;
};

}  // namespace duckinfer

#endif  // DUCKINFER_BACKEND_EXECUTION_BACKEND_HPP
