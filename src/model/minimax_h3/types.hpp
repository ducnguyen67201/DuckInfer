#ifndef DUCKINFER_MODEL_MINIMAX_H3_TYPES_HPP
#define DUCKINFER_MODEL_MINIMAX_H3_TYPES_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace duckinfer::model::h3 {

// One unpadded text-only prompt. Qwen modality IDs and H3's packed token tags differ.
struct PromptTokens {
    std::vector<std::uint32_t> ids;
    std::vector<std::uint8_t>  mask;
    std::vector<std::uint8_t>  modality;
};

// Owned, row-major FP32. Row count depends on the prompt or clip, never on stride padding.
struct Rows {
    std::size_t        count = 0;
    std::size_t        width = 0;
    std::vector<float> values;
};

using PromptFeatures = Rows;

// Video rows are patches [frame, patch_y, patch_x]. Audio rows are [channel, time].
struct Latents {
    Rows video;
    Rows audio;
};

struct AVPrediction {
    Rows video;
    Rows audio;
};

// Unpatched video dimensions in latent space. Each channel of stereo has audio_steps rows.
struct Geometry {
    std::size_t frames;
    std::size_t height;
    std::size_t width;
    std::size_t video_channels;
    std::size_t audio_steps;
    std::size_t audio_channels;
};

// Packed t2va sequence in text, audio, video order. Coordinates retain FP64 precision for RoPE.
struct Layout {
    std::vector<std::uint8_t>          tags;
    std::vector<std::array<double, 3>> positions;
};

struct Times {
    float video;
    float audio;
};

}  // namespace duckinfer::model::h3
#endif
