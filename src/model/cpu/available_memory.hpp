#ifndef DUCKINFER_MODEL_CPU_AVAILABLE_MEMORY_HPP
#define DUCKINFER_MODEL_CPU_AVAILABLE_MEMORY_HPP

#include <cstddef>
#include <functional>
#include <optional>
#include <string>

namespace duckinfer::model::cpu {

// The smallest available byte count across visible host and process limits.
struct MemorySnapshot {
    // Incomplete readings still constrain the manual fallback. Zero means exhausted.
    std::optional<std::size_t> available_bytes;
    bool                       complete = true;
    std::string                details;
};

// The CPU planner samples memory after loading weights so their cost is already reflected.
MemorySnapshot available_memory();

namespace memory_detail {

// Read Linux host, process and cgroup limits through a callback so tests can supply fixture files.
using ReadFile = std::function<std::optional<std::string>(const std::string &)>;

MemorySnapshot linux_memory(
    const ReadFile &           read_file,
    std::optional<std::size_t> address_limit,
    std::optional<std::size_t> data_limit = std::nullopt
);

// macOS reports overlapping page counts. Free pages already include speculative pages.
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
