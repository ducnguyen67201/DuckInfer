#ifndef DUCKINFER_MODEL_MINIMAX_H3_TRANSFORMER_HPP
#define DUCKINFER_MODEL_MINIMAX_H3_TRANSFORMER_HPP

#include "model/minimax_h3/types.hpp"
#include "model/weight_store.hpp"

#include <cstddef>
#include <filesystem>
#include <stop_token>

namespace duckinfer::model::h3 {

class H3Transformer {
  public:
    H3Transformer(const std::filesystem::path & component_directory, std::size_t weight_byte_limit);

    // Both velocities describe the same unmodified latent pair at the supplied schedule times.
    AVPrediction predict(
        const PromptFeatures & text,
        const Latents &        latents,
        const Layout &         layout,
        Times                  times,
        std::stop_token        stop
    );

  private:
    struct Config {
        std::size_t hidden;
        std::size_t head_width;
        std::size_t attention_width;
        std::size_t layers;
        std::size_t refiner_layers;
        std::size_t ffn;
        std::size_t video;
        std::size_t audio;
        std::size_t text;
        std::size_t frequencies;
        std::size_t time_hidden;
        std::size_t time_width;
        std::size_t rope_frequencies;
        float       theta;
        float       norm_eps;
        float       qk_eps;
        float       final_eps;
    };
    struct Forward;

    static Config read_config(const std::filesystem::path & directory);

    Config      config_;
    WeightStore weights_;
};

}  // namespace duckinfer::model::h3
#endif  // DUCKINFER_MODEL_MINIMAX_H3_TRANSFORMER_HPP
