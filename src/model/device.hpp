#ifndef DUCKINFER_MODEL_DEVICE_HPP
#define DUCKINFER_MODEL_DEVICE_HPP

#include <cstdint>
#include <optional>
#include <string>

namespace duckinfer::model {

// Device choices the CLI accepts. The model runner checks backend support before inference.
enum class DeviceKind : std::uint8_t {
    Cpu,
    Cuda,
    Metal,
    Auto
};

// An optional zero-based index identifies a particular accelerator.
struct DeviceSpec {
    DeviceKind                   kind  = DeviceKind::Cpu;
    std::optional<std::uint32_t> index = std::nullopt;
};

// Preserve an explicit index when rendering a device name such as cuda:0.
inline std::string format_device(DeviceSpec device) {
    std::string name = "unknown";
    switch (device.kind) {
        case DeviceKind::Auto:
            name = "auto";
            break;
        case DeviceKind::Cpu:
            name = "cpu";
            break;
        case DeviceKind::Cuda:
            name = "cuda";
            break;
        case DeviceKind::Metal:
            name = "metal";
            break;
    }
    if (device.index) {
        name += ':';
        name += std::to_string(*device.index);
    }
    return name;
}

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_DEVICE_HPP
