#ifndef DUCKINFER_MODEL_SAFETENSORS_HPP
#define DUCKINFER_MODEL_SAFETENSORS_HPP

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model {

enum class TensorDType : std::uint8_t {
    BF16,
    FP16,
    FP32,
};

struct TensorView {
    std::string                name;
    std::vector<std::size_t>   shape;
    TensorDType                dtype;
    std::span<const std::byte> bytes;
};

std::size_t      tensor_element_size(TensorDType dtype);
std::string_view safetensors_dtype_name(TensorDType dtype);
float            tensor_value(const TensorView & tensor, std::size_t index);

class SafetensorsFile {
  public:
    explicit SafetensorsFile(const std::filesystem::path & path);

    SafetensorsFile(const SafetensorsFile &)             = delete;
    SafetensorsFile & operator=(const SafetensorsFile &) = delete;

    // Tensor views borrow their bytes from this file object.
    std::span<const TensorView> tensors() const;

  private:
    std::vector<std::byte>  data_;
    std::vector<TensorView> tensors_;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_SAFETENSORS_HPP
