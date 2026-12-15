#include "model/cpu/memory_budget.hpp"

#include "engine/kv_cache/kv_block_manager.hpp"
#include "model/cpu/available_memory.hpp"
#include "model/cpu/dense_decoder.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/cpu/paged_kv_cache.hpp"
#include "model/dense_decoder_config.hpp"
#include "protocol/messages.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace duckinfer::model::cpu {
namespace {

constexpr std::size_t   MIB                 = std::size_t{ 1024 } * 1024;
constexpr std::size_t   PAGE_TOKENS         = DenseDecoder::WORKING_KV_PAGE_TOKENS;
constexpr std::size_t   MAX_BYTES           = std::numeric_limits<std::size_t>::max();
constexpr std::uint32_t SCALE               = 1'000'000;
constexpr std::uint32_t DEFAULT_UTILIZATION = 800'000;

std::size_t product(std::size_t a, std::size_t b) {
    if (b != 0 && a > MAX_BYTES / b) {
        throw std::overflow_error("CPU memory estimate exceeds addressable size");
    }
    return a * b;
}

std::size_t sum(std::size_t a, std::size_t b) {
    if (a > MAX_BYTES - b) {
        throw std::overflow_error("CPU memory estimate exceeds addressable size");
    }
    return a + b;
}

std::size_t remaining(std::size_t budget, std::size_t cost) {
    return budget > cost ? budget - cost : 0;
}

std::size_t fraction(std::size_t available, std::uint32_t ppm) {
    // Divide first, then scale only the remainder in 64 bits. Never round a page up.
    const auto remainder = static_cast<std::uint64_t>(available % SCALE) * ppm / SCALE;
    return ((available / SCALE) * ppm) + static_cast<std::size_t>(remainder);
}

std::size_t prefix_index_bytes(const MemoryCosts & costs, std::size_t pages) {
    constexpr std::size_t ENTRY_BYTES = 256;
    const auto            entries     = std::min(pages, costs.prefix_cap_bytes / costs.page_bytes);
    return product(entries, ENTRY_BYTES);
}

std::size_t runtime_bytes(const MemoryCosts & costs, std::size_t pages) {
    // A smaller pool also bounds the largest prompt that could be admitted.
    const auto prompt =
        pages > costs.max_prompt_rows / PAGE_TOKENS ? costs.max_prompt_rows : pages * PAGE_TOKENS;
    const auto scratch = product(std::max(prompt, costs.batch_rows), costs.scratch_per_row);
    const auto metadata =
        sum(product(pages, costs.metadata_per_page), prefix_index_bytes(costs, pages));
    return sum(costs.fixed_runtime, sum(scratch, metadata));
}

}  // namespace

MemoryCosts
estimate_memory_costs(const DenseDecoderConfig & config, std::size_t prefix_bytes, bool serving) {
    const auto & layer = config.layer;
    if (layer.num_attention_heads == 0 || layer.num_key_value_heads == 0 ||
        config.num_hidden_layers == 0 || layer.hidden_size == 0 ||
        layer.hidden_size % layer.num_attention_heads != 0 || layer.max_position_embeddings == 0) {
        throw std::invalid_argument("Invalid CPU memory planning dimensions");
    }
    const auto width    = layer.hidden_size;
    const auto kv_width = product(width / layer.num_attention_heads, layer.num_key_value_heads);
    const auto page_bytes =
        product(product(2 * PAGE_TOKENS * sizeof(float), kv_width), config.num_hidden_layers);
    const auto slots = serving ? protocol::MAX_ACTIVE_GENERATIONS : 1;

    // forward_dense_layer retains the residuals and normalized inputs through the MLP.
    // At the peak, either Q/K/V and the attention projection or both MLP projections are live.
    const auto attention = sum(product(5, width), product(2, kv_width));
    const auto mlp       = sum(product(5, width), product(2, layer.intermediate_size));
    const auto scratch   = product(std::max(mlp, attention), sizeof(float));

    // Estimate concurrent logits, per-request sampler state, and one ranked vocabulary.
    constexpr auto        LOGITS_PER_SLOT    = (2 * sizeof(float)) + sizeof(double);
    constexpr std::size_t RANKED_TOKEN_BYTES = 16;
    const auto            vocab_bytes =
        product(config.vocab_size, (slots * LOGITS_PER_SLOT) + RANKED_TOKEN_BYTES);
    // Allow for backend/allocator workspaces and a gateway tokenizer loaded after engine startup.
    auto fixed = sum(vocab_bytes, 16 * MIB);
    if (serving) {
        fixed = sum(fixed, sum(32 * MIB, product(config.vocab_size, 256)));
    }
    // Include spare block table capacity, page references, token IDs and repetition tracking.
    constexpr auto BLOCK_METADATA =
        sizeof(std::size_t) + sizeof(std::uint64_t) + (2 * sizeof(KVBlockHandle));
    constexpr auto REFERENCE_METADATA = (3 * sizeof(std::size_t)) + sizeof(std::uint64_t);
    constexpr auto METADATA           = CpuPageStore::metadata_per_page() + BLOCK_METADATA +
                              REFERENCE_METADATA + (PAGE_TOKENS * 48);
    return {
        .page_bytes        = page_bytes,
        .context_pages     = DenseDecoder::context_page_capacity(layer.max_position_embeddings),
        .prefix_cap_bytes  = prefix_bytes,
        .fixed_runtime     = fixed,
        .metadata_per_page = METADATA,
        .scratch_per_row   = scratch,
        .max_prompt_rows   = layer.max_position_embeddings,
        .batch_rows        = slots,
    };
}

MemoryBudget plan_memory(
    const MemorySnapshot & snapshot,
    const MemoryOptions &  options,
    const MemoryCosts &    costs
) {
    const auto ppm = options.utilization_ppm.value_or(DEFAULT_UTILIZATION);
    if (ppm == 0 || ppm > SCALE || options.kv_bytes == 0 || costs.page_bytes == 0 ||
        costs.context_pages == 0) {
        throw std::invalid_argument("Invalid CPU memory budget or page dimensions");
    }
    std::ostringstream log;
    log << "CPU memory " << snapshot.details << " utilization=" << static_cast<double>(ppm) / SCALE;
    if (!snapshot.complete || !snapshot.available_bytes) {
        if (!options.kv_bytes) {
            throw std::runtime_error(
                log.str() +
                " | incomplete memory reading. Set --cpu-kv-cache-mib to a safe working KV limit"
            );
        }
        log << " warning=incomplete_reading (manual KV limit, full headroom cannot be verified)";
    }

    // With only a manual limit there is no host figure to which a fraction can apply.
    const auto available = snapshot.available_bytes;
    const auto budget    = available ? fraction(*available, ppm) : MAX_BYTES;
    if (available) {
        log << " available=" << *available << "B headroom=" << *available - budget
            << "B inference=" << budget << "B";
    } else {
        log << " available=unknown headroom=unknown inference=unknown";
    }
    if (options.kv_bytes) {
        log << " manual_cap=" << *options.kv_bytes << "B";
    }
    const auto allowance = [&](std::size_t runtime) {
        return std::min(remaining(budget, runtime), options.kv_bytes.value_or(MAX_BYTES));
    };

    // Feasibility is monotone: larger pools never reduce metadata or prefill scratch.
    std::size_t low = 0;
    auto high = std::min(costs.context_pages, allowance(costs.fixed_runtime) / costs.page_bytes);
    while (low < high) {
        const auto pages = low + ((high - low) / 2) + 1;
        if (pages <= allowance(runtime_bytes(costs, pages)) / costs.page_bytes) {
            low = pages;
        } else {
            high = pages - 1;
        }
    }

    const auto estimated_pages = std::max<std::size_t>(low, 1);
    const auto runtime         = runtime_bytes(costs, estimated_pages);
    const auto payload         = product(low, costs.page_bytes);
    const auto working         = low == costs.context_pages ? payload : allowance(runtime);
    log << " runtime_estimate=" << runtime
        << "B prefix_growth=0B prefix_cap=" << costs.prefix_cap_bytes
        << "B prefix_index_estimate=" << prefix_index_bytes(costs, estimated_pages)
        << "B working_budget=" << working << "B page=" << costs.page_bytes
        << "B context_pages=" << costs.context_pages << " max_pages=" << low
        << " working_limit=" << payload << "B allocated_pages=0";
    if (low == 0) {
        log << " | Cannot fit one CPU working KV page. Need " << costs.page_bytes
            << "B after costs, have " << working << "B. ";
        if (options.kv_bytes && *options.kv_bytes < costs.page_bytes) {
            log << "Increase --cpu-kv-cache-mib or choose a smaller model.";
        } else {
            log << "Free RAM or choose a smaller model.";
        }
        throw std::runtime_error(log.str());
    }
    const char * binding = "memory";
    if (low == costs.context_pages) {
        binding = "context";
    } else if (options.kv_bytes && *options.kv_bytes / costs.page_bytes == low &&
               remaining(budget, runtime_bytes(costs, low + 1)) / costs.page_bytes > low) {
        // The next page must also fit the extra scratch space it would unlock.
        binding = "manual";
    }
    log << " binding=" << binding << " unused=" << working - payload << "B";
    return {
        .max_pages       = low,
        .runtime_bytes   = runtime,
        .working_bytes   = working,
        .diagnostics     = log.str(),
        .available_bytes = available,
        .inference_bytes = available ? std::optional{ budget } : std::nullopt,
        .binding         = binding,
        .complete        = snapshot.complete && available.has_value(),
    };
}

}  // namespace duckinfer::model::cpu
