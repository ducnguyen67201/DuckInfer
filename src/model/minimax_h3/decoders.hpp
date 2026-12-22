#ifndef DUCKINFER_MODEL_MINIMAX_H3_DECODERS_HPP
#define DUCKINFER_MODEL_MINIMAX_H3_DECODERS_HPP

#include "model/minimax_h3/types.hpp"
#include "model/weight_store.hpp"

#include <cstddef>
#include <filesystem>
#include <stop_token>
#include <vector>

namespace duckinfer::model::h3 {

// Both tracks start at zero. RGB is frame-major [time, y, x, channel] in [0, 1].
struct VideoFrames {
    static constexpr std::size_t FPS    = 24;
    std::size_t                  width  = 0;
    std::size_t                  height = 0;
    std::vector<float>           rgb;
};

// Interleaved left, right pairs in [-1, 1].
struct AudioSamples {
    static constexpr std::size_t SAMPLE_RATE = 32000;
    std::vector<float>           pcm;
};

class H3VideoDecoder {
  public:
    H3VideoDecoder(
        const std::filesystem::path & component_directory,
        std::size_t                   weight_byte_limit
    );
    VideoFrames decode(const Rows & latents, Geometry geometry, std::stop_token stop);

  private:
    WeightStore        weights_;
    std::vector<float> mean_;
    std::vector<float> stddev_;
    float              epsilon_;
};

class H3AudioDecoder {
  public:
    H3AudioDecoder(
        const std::filesystem::path & component_directory,
        std::size_t                   weight_byte_limit
    );
    AudioSamples decode(const Rows & latents, Geometry geometry, std::stop_token stop);

  private:
    WeightStore              weights_;
    std::vector<float>       mean_;
    std::vector<float>       stddev_;
    std::vector<std::size_t> rates_;
    std::vector<std::size_t> kernels_;
    std::size_t              width_;
};

}  // namespace duckinfer::model::h3

#endif
