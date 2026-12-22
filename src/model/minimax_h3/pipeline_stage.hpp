#ifndef DUCKINFER_MODEL_MINIMAX_H3_PIPELINE_STAGE_HPP
#define DUCKINFER_MODEL_MINIMAX_H3_PIPELINE_STAGE_HPP

#include <cstdint>
#include <stdexcept>

namespace duckinfer::model::h3 {

// These are computation boundaries inside one attempt. The engine owns the job lifecycle.
enum class Stage : std::uint8_t {
    Tokenize,
    Encode,
    Initialize,
    Denoise,
    DecodeVideo,
    DecodeAudio,
    Ready,
    Written,
    Failed,
};

class PipelineStage {
  public:
    Stage current() const noexcept { return current_; }

    static constexpr bool can_transition(Stage from, Stage to) noexcept {
        if (to == Stage::Failed) {
            return from != Stage::Written && from != Stage::Failed;
        }
        switch (from) {
            case Stage::Tokenize:
                return to == Stage::Encode;
            case Stage::Encode:
                return to == Stage::Initialize;
            case Stage::Initialize:
                return to == Stage::Denoise;
            case Stage::Denoise:
                return to == Stage::DecodeVideo;
            case Stage::DecodeVideo:
                return to == Stage::DecodeAudio;
            case Stage::DecodeAudio:
                return to == Stage::Ready;
            case Stage::Ready:
                return to == Stage::Written;
            case Stage::Written:
            case Stage::Failed:
                return false;
        }
        return false;
    }

    void transition(Stage next) {
        if (!can_transition(current_, next)) {
            throw std::logic_error("Invalid H3 pipeline stage transition");
        }
        current_ = next;
    }

  private:
    Stage current_ = Stage::Tokenize;
};

}  // namespace duckinfer::model::h3
#endif
