#ifndef DUCKINFER_MODEL_MINIMAX_H3_DIFFUSION_HPP
#define DUCKINFER_MODEL_MINIMAX_H3_DIFFUSION_HPP

#include "model/minimax_h3/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace duckinfer::model::h3 {

Latents init_latents(Geometry geometry, std::uint64_t seed);
Layout  make_layout(Geometry geometry, std::size_t text_tokens);

// The grid includes the clean endpoint. Only steps() entries require a model prediction.
class H3DiffusionScheduler {
  public:
    H3DiffusionScheduler(float shift, std::size_t grid_points);

    std::size_t steps() const;
    float       timestep(std::size_t i) const;
    Rows        step(const Rows & current, const Rows & prediction, std::size_t i) const;

  private:
    std::vector<float> sigmas_;
};

}  // namespace duckinfer::model::h3
#endif
