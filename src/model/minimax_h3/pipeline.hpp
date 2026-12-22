#ifndef DUCKINFER_MODEL_MINIMAX_H3_PIPELINE_HPP
#define DUCKINFER_MODEL_MINIMAX_H3_PIPELINE_HPP

#include "model/minimax_h3/decoders.hpp"
#include "model/minimax_h3/diffusion.hpp"
#include "model/minimax_h3/pipeline_stage.hpp"
#include "model/minimax_h3/transformer.hpp"
#include "model/minimax_h3/types.hpp"
#include "tokenizer/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>

namespace duckinfer::model::h3 {

class Mp4Writer;

// The engine selects one trusted local preset. No request supplies paths or memory limits.
struct Preset {
    Geometry    geometry;
    std::size_t grid_points;
    std::size_t max_tokens;
    std::size_t weight_bytes;
};

// The two streams share a cursor. Commit only after both per-stream updates are valid.
struct DenoisingState {
    Latents     current;
    std::size_t iteration = 0;

    void apply(
        const AVPrediction &         prediction,
        const H3DiffusionScheduler & video,
        const H3DiffusionScheduler & audio,
        std::stop_token              stop
    );
};

// The worker retains one state across pauses. Drop the entire attempt on failure or cancellation.
class H3State {
  public:
    H3State(std::string prompt, std::uint64_t seed);
    H3State(const H3State &)             = delete;
    H3State & operator=(const H3State &) = delete;

    Stage stage() const noexcept { return stage_.current(); }

    std::size_t iteration() const noexcept { return diffusion_.iteration; }

    // Borrow both streams for numerical comparison before advancing to the next stage.
    const Latents & latents() const & { return diffusion_.current; }

    const Latents & latents() const && = delete;

    // Flush both decoded tracks once. Only the engine can publish the resulting private file.
    void write(Mp4Writer & writer, std::stop_token stop);

  private:
    friend class H3Pipeline;

    PipelineStage                stage_;
    std::string                  prompt_;
    std::uint64_t                seed_;
    PromptTokens                 tokens_;
    PromptFeatures               features_;
    Layout                       layout_;
    DenoisingState               diffusion_;
    std::optional<H3Transformer> transformer_;
    VideoFrames                  frames_;
    AudioSamples                 samples_;
};

// One CPU worker uses this pipeline serially. The miniature preset fits one model pass per turn.
class H3Pipeline {
  public:
    H3Pipeline(std::filesystem::path root, Preset preset);

    // Execute one stage or one paired diffusion iteration. Stop at Ready for the writer.
    void advance(H3State & state, std::stop_token stop = {});

  private:
    void denoise(H3State & state, std::stop_token stop);

    std::filesystem::path root_;
    Preset                preset_;
    Tokenizer             tokenizer_;
    H3DiffusionScheduler  video_;
    H3DiffusionScheduler  audio_;
};

}  // namespace duckinfer::model::h3
#endif
