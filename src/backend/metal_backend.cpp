#include "metal_backend.hpp"

#include "execution_backend.hpp"
#include "model/safetensors.hpp"

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <algorithm>
#include <cstddef>
#include <Foundation/NSAutoreleasePool.hpp>
#include <Foundation/NSObject.hpp>
#include <memory>
#include <Metal/MTLBlitCommandEncoder.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLCommandQueue.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/MTLResource.hpp>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace duckinfer {
namespace {

constexpr std::size_t BLIT_BYTE_ALIGNMENT = 4;

struct ReleaseMetalObject {
    void operator()(NS::Object * object) const { object->release(); }
};

template <typename T> using MetalPtr = std::unique_ptr<T, ReleaseMetalObject>;

MetalPtr<NS::AutoreleasePool> make_autorelease_pool() {
    return MetalPtr<NS::AutoreleasePool>(NS::AutoreleasePool::alloc()->init());
}

class MetalTensor final : public BackendTensor {
  public:
    MetalTensor(const model::TensorView & source, MetalPtr<MTL::Buffer> buffer) :
        BackendTensor(source),
        buffer_(std::move(buffer)) {}

    const MTL::Buffer & buffer() const { return *buffer_; }

  private:
    MetalPtr<MTL::Buffer> buffer_;
};

std::size_t aligned_buffer_size(std::size_t tensor_bytes, std::size_t max_buffer_bytes) {
    if (tensor_bytes == 0) {
        throw std::invalid_argument("Cannot prepare an empty Metal tensor");
    }

    const auto remainder = tensor_bytes % BLIT_BYTE_ALIGNMENT;
    const auto padding   = remainder == 0 ? 0 : BLIT_BYTE_ALIGNMENT - remainder;
    if (tensor_bytes > max_buffer_bytes || padding > max_buffer_bytes - tensor_bytes) {
        throw std::invalid_argument("Tensor exceeds the Metal buffer size limit");
    }
    return tensor_bytes + padding;
}

MetalPtr<MTL::Buffer> allocate_shared_buffer(MTL::Device & device, std::size_t byte_size) {
    MetalPtr<MTL::Buffer> buffer(device.newBuffer(byte_size, MTL::ResourceStorageModeShared));
    if (!buffer) {
        throw std::runtime_error("Could not allocate a shared Metal buffer");
    }
    return buffer;
}

void copy_buffer_on_gpu(
    MTL::CommandQueue & queue,
    const MTL::Buffer & source,
    const MTL::Buffer & destination
) {
    auto * commands = queue.commandBuffer();
    if (commands == nullptr) {
        throw std::runtime_error("Could not create a Metal readback command buffer");
    }

    auto * blit = commands->blitCommandEncoder();
    if (blit == nullptr) {
        throw std::runtime_error("Could not create a Metal blit encoder");
    }

    blit->copyFromBuffer(&source, 0, &destination, 0, source.length());
    blit->endEncoding();
    commands->commit();
    commands->waitUntilCompleted();
    if (commands->status() != MTL::CommandBufferStatusCompleted) {
        throw std::runtime_error("Metal tensor readback failed");
    }
}

}  // namespace

struct MetalBackend::Impl {
    Impl() {
        const auto pool = make_autorelease_pool();
        device_.reset(MTL::CreateSystemDefaultDevice());
        if (!device_) {
            throw std::runtime_error("No Metal device is available");
        }

        command_queue_.reset(device_->newCommandQueue());
        if (!command_queue_) {
            throw std::runtime_error("Could not create the Metal command queue");
        }
    }

    MTL::Device & device() const { return *device_; }

    MTL::CommandQueue & command_queue() const { return *command_queue_; }

  private:
    MetalPtr<MTL::Device>       device_;
    MetalPtr<MTL::CommandQueue> command_queue_;
};

MetalBackend::MetalBackend() : impl_(std::make_unique<Impl>()) {}

MetalBackend::~MetalBackend() = default;

std::unique_ptr<BackendTensor> MetalBackend::prepare_tensor(const model::TensorView & tensor
) const {
    auto &     device    = impl_->device();
    const auto byte_size = aligned_buffer_size(tensor.bytes.size(), device.maxBufferLength());
    const auto pool      = make_autorelease_pool();
    auto       buffer    = allocate_shared_buffer(device, byte_size);

    const auto buffer_bytes = std::span(static_cast<std::byte *>(buffer->contents()), byte_size);
    std::ranges::copy(tensor.bytes, buffer_bytes.begin());
    std::ranges::fill(buffer_bytes.subspan(tensor.bytes.size()), std::byte{});
    return std::make_unique<MetalTensor>(tensor, std::move(buffer));
}

std::vector<std::byte> MetalBackend::read_back(const BackendTensor & tensor) const {
    auto &       device       = impl_->device();
    const auto * metal_tensor = dynamic_cast<const MetalTensor *>(&tensor);
    if (metal_tensor == nullptr || metal_tensor->buffer().device() != &device) {
        throw std::invalid_argument("Tensor does not belong to this Metal device");
    }

    const auto   pool     = make_autorelease_pool();
    const auto & source   = metal_tensor->buffer();
    const auto   readback = allocate_shared_buffer(device, source.length());
    copy_buffer_on_gpu(impl_->command_queue(), source, *readback);

    const auto bytes =
        std::span(static_cast<const std::byte *>(readback->contents()), tensor.byte_size());
    return { bytes.begin(), bytes.end() };
}

}  // namespace duckinfer
