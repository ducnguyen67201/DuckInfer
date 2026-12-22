#ifndef DUCKINFER_ENGINE_EXECUTION_STEP_HPP
#define DUCKINFER_ENGINE_EXECUTION_STEP_HPP

#include "engine/kv_cache/kv_block_manager.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <variant>
#include <vector>

namespace duckinfer {

// Match a result to one turn. The epoch identifies the scheduler and the sequence counts its steps.
struct StepId {
    std::uint64_t epoch;
    std::uint64_t sequence;

    friend bool operator==(const StepId &, const StepId &) = default;
};

// A slot can serve many chats over time. Its generation distinguishes consecutive occupants.
struct RequestKey {
    std::size_t   slot;
    std::uint64_t generation;

    friend bool operator==(const RequestKey &, const RequestKey &) = default;
};

// PrefillChunk leaves prompt input for a later turn. Prefill consumes the last slice,
// including a short prompt. Decode feeds back one generated token.
enum class StepOperation : std::uint8_t {
    PrefillChunk,
    Prefill,
    Decode,
};

// Work for one request starting at position. Both spans borrow data for this synchronous step.
// new_blocks contains only the handles added to the request's block table this turn.
struct StepRow {
    RequestKey                     request;
    StepOperation                  operation;
    std::size_t                    position;
    std::span<const std::uint32_t> input;
    std::span<const KVBlockHandle> new_blocks;
};

// GenerationManager builds one plan per turn. The local executor processes rows in this order.
struct StepPlan {
    StepId               id;
    std::vector<StepRow> rows;
};

// One sampled token. Either an end-of-sequence token or the output limit finishes generation.
struct GenerationStep {
    std::uint32_t token_id;
    bool          reached_eos;
    bool          finished;
};

// An intermediate slice writes KV without sampling. Its input count lives in computed.
struct PrefillProgress {};

using StepOutcome = std::variant<PrefillProgress, GenerationStep, std::exception_ptr>;

// On success, advance the request by the number of input tokens processed, even when a
// whole prompt produces just one sampled token.
struct StepRowResult {
    RequestKey  request;
    std::size_t position;
    std::size_t computed;
    StepOutcome outcome;
};

// The worker returns the plan ID and one result per row for the scheduler to validate.
struct StepResult {
    StepId                     id;
    std::vector<StepRowResult> rows;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_EXECUTION_STEP_HPP
