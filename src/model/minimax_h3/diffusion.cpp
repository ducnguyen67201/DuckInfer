#include "model/minimax_h3/diffusion.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>

namespace duckinfer::model::h3 {
namespace {

std::size_t checked_product(std::size_t left, std::size_t right) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error("H3 diffusion dimensions overflow");
    }
    return left * right;
}

struct LatentShape {
    std::size_t video_rows;
    std::size_t video_width;
    std::size_t audio_rows;
};

LatentShape latent_shape(Geometry geometry) {
    if (geometry.frames == 0 || geometry.height == 0 || geometry.width == 0 ||
        geometry.video_channels == 0 || geometry.audio_steps == 0 || geometry.audio_channels == 0) {
        throw std::invalid_argument("H3 latent dimensions must be positive");
    }
    if (geometry.height % 2 != 0 || geometry.width % 2 != 0) {
        throw std::invalid_argument("H3 video requires complete 2 by 2 latent patches");
    }

    const auto area        = checked_product(geometry.height, geometry.width);
    const auto video_rows  = checked_product(geometry.frames, area / 4);
    const auto video_width = checked_product(geometry.video_channels, 4);
    const auto audio_rows  = checked_product(geometry.audio_steps, 2);
    const auto limit       = std::vector<float>{}.max_size();
    if (video_rows > limit / video_width || audio_rows > limit / geometry.audio_channels) {
        throw std::length_error("H3 latent storage exceeds the addressable range");
    }
    return { video_rows, video_width, audio_rows };
}

// Box-Muller with open-interval uniforms keeps the draw order independent of the standard library.
void draw_pair(std::mt19937_64 & generator, std::vector<float> & values, std::size_t offset) {
    const auto uniform = [&generator] {
        return (static_cast<double>(generator() >> 12) + 0.5) * 0x1p-52;
    };
    const double radius = std::sqrt(-2.0 * std::log(uniform()));
    const double angle  = 2.0 * std::numbers::pi * uniform();
    values[offset]      = static_cast<float>(radius * std::cos(angle));
    values[offset + 1]  = static_cast<float>(radius * std::sin(angle));
}

std::vector<double> spatial_grid(std::size_t extent, double sqrt_area) {
    const double        ratio   = static_cast<double>(extent) / sqrt_area;
    const double        left    = (1.0 - ratio) / 2.0;
    const double        spacing = ((left + ratio) - left) / static_cast<double>(extent / 2);
    std::vector<double> grid(extent / 2);
    for (std::size_t i = 0; i < grid.size(); ++i) {
        const double offset = static_cast<double>(i) * spacing;
        grid[i]             = (left + offset) * 32.0;
    }
    return grid;
}

}  // namespace

Latents init_latents(Geometry geometry, std::uint64_t seed) {
    const auto shape = latent_shape(geometry);
    Latents    latents{ { shape.video_rows, shape.video_width, {} },
                        { shape.audio_rows, geometry.audio_channels, {} } };
    auto & [video, audio] = latents;
    video.values.resize(video.count * video.width);
    audio.values.resize(audio.count * audio.width);

    // Draw in [channel, frame, y, x] order directly into [frame, patch_y, patch_x, channel, dy, dx].
    std::mt19937_64 generator(seed);
    const auto      patches_per_row = geometry.width / 2;
    for (std::size_t channel = 0; channel < geometry.video_channels; ++channel) {
        for (std::size_t frame = 0; frame < geometry.frames; ++frame) {
            for (std::size_t y = 0; y < geometry.height; ++y) {
                const auto patch_y = frame * (geometry.height / 2) + y / 2;
                const auto offset  = channel * 4 + (y % 2) * 2;
                for (std::size_t x = 0; x < patches_per_row; ++x) {
                    const auto row = patch_y * patches_per_row + x;
                    draw_pair(generator, video.values, row * video.width + offset);
                }
            }
        }
    }
    for (std::size_t i = 0; i < audio.values.size(); i += 2) {
        draw_pair(generator, audio.values, i);
    }
    return latents;
}

Layout make_layout(Geometry geometry, std::size_t text_tokens) {
    const auto shape = latent_shape(geometry);
    if (text_tokens == 0) {
        throw std::invalid_argument("H3 layout requires text tokens");
    }
    Layout     layout;
    const auto limit = layout.positions.max_size();
    if (text_tokens > limit || shape.audio_rows > limit - text_tokens ||
        shape.video_rows > limit - text_tokens - shape.audio_rows) {
        throw std::length_error("H3 packed sequence exceeds the addressable range");
    }
    const auto total = text_tokens + shape.audio_rows + shape.video_rows;
    layout.tags.reserve(total);
    layout.positions.reserve(total);
    layout.tags.insert(layout.tags.end(), text_tokens, 1);
    layout.tags.insert(layout.tags.end(), shape.audio_rows, 2);
    layout.tags.insert(layout.tags.end(), shape.video_rows, 0);
    for (std::size_t token = 0; token < text_tokens; ++token) {
        layout.positions.push_back({ static_cast<double>(token), 0.0, 0.0 });
    }

    const double origin    = static_cast<double>(text_tokens);
    const double sqrt_area = std::sqrt(static_cast<double>(geometry.height * geometry.width));
    const auto   heights   = spatial_grid(geometry.height, sqrt_area);
    const auto   widths    = spatial_grid(geometry.width, sqrt_area);
    for (double x : { widths.front(), widths.back() }) {
        for (std::size_t t = 0; t < geometry.audio_steps; ++t) {
            layout.positions.push_back({ origin + static_cast<double>(t), 0.0, x });
        }
    }

    double elapsed = 0.0;
    for (std::size_t frame = 0; frame < geometry.frames; ++frame) {
        for (double y : heights) {
            for (double x : widths) {
                layout.positions.push_back({ origin + elapsed, y, x });
            }
        }
        elapsed += (5.0 / 3.0) * (frame % 5 == 0 ? 1.0 : 4.0);
    }
    return layout;
}

H3DiffusionScheduler::H3DiffusionScheduler(float shift, std::size_t grid_points) {
    if (!std::isfinite(shift) || shift <= 0.0F || grid_points < 2) {
        throw std::invalid_argument("H3 requires a positive finite shift and at least two points");
    }
    sigmas_.reserve(grid_points);
    const float spacing = 1.0F / static_cast<float>(grid_points - 1);
    for (std::size_t i = 0; i < grid_points; ++i) {
        // CPU linspace counts from the nearer endpoint in FP32.
        const float base   = i < grid_points / 2 ? 1.0F - spacing * static_cast<float>(i) :
                                                   spacing * static_cast<float>(grid_points - 1 - i);
        const float scaled = (shift - 1.0F) * base;
        const float sigma  = shift * base / (1.0F + scaled);
        if (!std::isfinite(sigma)) {
            throw std::invalid_argument("H3 shift produced a nonfinite sigma");
        }
        if (sigmas_.empty() || sigma != sigmas_.back()) {
            sigmas_.push_back(sigma);
        }
    }
}

std::size_t H3DiffusionScheduler::steps() const {
    return sigmas_.empty() ? 0 : sigmas_.size() - 1;
}

float H3DiffusionScheduler::timestep(std::size_t i) const {
    if (i >= steps()) {
        throw std::out_of_range("H3 diffusion step outside the schedule");
    }
    return 1.0F - sigmas_[i];
}

Rows H3DiffusionScheduler::step(const Rows & current, const Rows & prediction, std::size_t i)
    const {
    // The clean estimate uses the model's rounded time, while the blend uses the original grid.
    const float sigma_from_time = 1.0F - timestep(i);
    const float ratio           = sigmas_[i + 1] / sigmas_[i];
    if (current.count == 0 || current.width == 0 ||
        checked_product(current.count, current.width) != current.values.size() ||
        prediction.count != current.count || prediction.width != current.width ||
        prediction.values.size() != current.values.size()) {
        throw std::invalid_argument(
            "H3 diffusion needs matching nonempty latent and prediction rows"
        );
    }

    Rows next{ current.count, current.width, {} };
    next.values.reserve(current.values.size());
    for (std::size_t j = 0; j < current.values.size(); ++j) {
        const float displacement = sigma_from_time * prediction.values[j];
        const float clean        = current.values[j] + displacement;
        const float sample       = ratio * current.values[j];
        const float denoised     = (1.0F - ratio) * clean;
        const float value        = sample + denoised;
        if (!std::isfinite(value)) {
            throw std::domain_error("Nonfinite H3 diffusion update");
        }
        next.values.push_back(value);
    }
    return next;
}

}  // namespace duckinfer::model::h3
