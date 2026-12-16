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

// Floating-point formats the SafeTensors reader can decode from checkpoint bytes.
enum class TensorDType : std::uint8_t {
    BF16,
    FP16,
    FP32,
};

// Each view owns its name and shape and borrows a slice of the file's weight buffer.
struct TensorView {
    std::string                name;
    std::vector<std::size_t>   shape;
    TensorDType                dtype;
    std::span<const std::byte> bytes;
};

// Map a data type to its byte width and its spelling in the file header.
std::size_t      tensor_element_size(TensorDType dtype);
std::string_view safetensors_dtype_name(TensorDType dtype);

// Read one element by flat index and convert it to FP32.
float tensor_value(const TensorView & tensor, std::size_t index);

// Validate tensor ranges and load the weight data into one host buffer.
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
