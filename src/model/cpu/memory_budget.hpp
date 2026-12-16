#ifndef DUCKINFER_MODEL_CPU_MEMORY_BUDGET_HPP
#define DUCKINFER_MODEL_CPU_MEMORY_BUDGET_HPP

#include "model/cpu/available_memory.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/dense_decoder_config.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace duckinfer::model::cpu {

// Estimate future CPU memory growth. The OS measurement already accounts for live weights.
struct MemoryCosts {
    std::size_t page_bytes;
    std::size_t context_pages;
    // Retained pages share the working pool. Only the index needs extra RAM.
    std::size_t prefix_cap_bytes;
    std::size_t fixed_runtime;
    std::size_t metadata_per_page = 0;
    std::size_t scratch_per_row   = 0;
    std::size_t max_prompt_rows   = 0;
    std::size_t batch_rows        = 0;
};

// The startup plan caps the number of KV pages the pool can allocate on demand.
// The binding field names the limit that set the cap (RAM, manual setting or context length).
struct MemoryBudget {
    std::size_t                max_pages;
    std::size_t                runtime_bytes;
    std::size_t                working_bytes;
    std::string                diagnostics;
    std::optional<std::size_t> available_bytes;
    std::optional<std::size_t> inference_bytes;
    std::string_view           binding;
    bool                       complete;
};

// Serving also needs space for concurrent requests and the gateway tokenizer.
MemoryCosts
estimate_memory_costs(const DenseDecoderConfig & config, std::size_t prefix_bytes, bool serving);

// Find the largest whole page count that leaves room for runtime buffers and metadata.
// An incomplete snapshot requires a manual KV byte limit.
MemoryBudget plan_memory(
    const MemorySnapshot & snapshot,
    const MemoryOptions &  options,
    const MemoryCosts &    costs
);

}  // namespace duckinfer::model::cpu

#endif
