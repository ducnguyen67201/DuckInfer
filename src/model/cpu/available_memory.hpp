#ifndef DUCKINFER_MODEL_CPU_AVAILABLE_MEMORY_HPP
#define DUCKINFER_MODEL_CPU_AVAILABLE_MEMORY_HPP

#include <cstddef>
#include <functional>
#include <optional>
#include <string>

namespace duckinfer::model::cpu {

struct MemorySnapshot {
    // Incomplete readings still constrain the manual fallback. Zero means exhausted.
    std::optional<std::size_t> available_bytes;
    bool                       complete = true;
    std::string                details;
};

MemorySnapshot available_memory();

namespace memory_detail {

using ReadFile = std::function<std::optional<std::string>(const std::string &)>;

MemorySnapshot linux_memory(const ReadFile &           read_file,
                            std::optional<std::size_t> address_limit,
                            std::optional<std::size_t> data_limit = std::nullopt);

struct MacPages {
    std::size_t free;
    std::size_t inactive;
    std::size_t file_backed;
    std::size_t speculative;
};

std::optional<std::size_t> mac_available_bytes(MacPages pages, std::size_t page_size);

}  // namespace memory_detail
}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_AVAILABLE_MEMORY_HPP
