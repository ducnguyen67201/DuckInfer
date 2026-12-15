#ifndef DUCKINFER_MODEL_CPU_MEMORY_OPTIONS_HPP
#define DUCKINFER_MODEL_CPU_MEMORY_OPTIONS_HPP

#include <cstddef>
#include <cstdint>
#include <optional>

namespace duckinfer::model::cpu {

// Fixed-point parts per million preserve decimal CLI values through the engine launch.
struct MemoryOptions {
    std::optional<std::uint32_t> utilization_ppm;
    std::optional<std::size_t>   kv_bytes;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_MEMORY_OPTIONS_HPP
