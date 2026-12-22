#include "model/minimax_h3/diffusion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using duckinfer::model::h3::Geometry;
using duckinfer::model::h3::H3DiffusionScheduler;
using duckinfer::model::h3::init_latents;
using duckinfer::model::h3::make_layout;
using duckinfer::model::h3::Rows;

constexpr Geometry MINIATURE{ 7, 2, 2, 24, 37, 32 };

void expect(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

template <typename Exception> void expect_rejected(auto operation, const char * message) {
    try {
        operation();
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error(message);
}

void expect_close(
    std::string_view stage,
    const auto &     actual,
    const auto &     expected,
    double           tolerance
) {
    expect(actual.size() == expected.size(), std::string(stage) + " size mismatch");
    std::size_t first   = actual.size();
    double      maximum = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        if (!std::isfinite(error)) {
            throw std::runtime_error(std::string(stage) + " nonfinite at " + std::to_string(i));
        }
        if (error > tolerance && first == actual.size()) {
            first = i;
        }
        maximum = std::max(maximum, error);
    }
    if (first != actual.size()) {
        std::ostringstream message;
        message << stage << " first mismatch at " << first << ", maximum error " << maximum;
        throw std::runtime_error(message.str());
    }
}

void test_saved_noise() {
    // Independently generated MT19937-64 / Box-Muller draws, packed by Diffusers 64e6f041.
    // The first 32 draws are [1, 2, 2, 2, 4] video, followed by stereo in [4, 2] row order.
    constexpr std::array VIDEO{ -0.481217712F, -0.57453686F,  0.374554276F,  0.251354188F,
                                -0.714412391F, 0.237517849F,  0.450963736F,  0.615141571F,
                                0.494583845F,  0.570121527F,  -0.734456062F, 0.754214823F,
                                2.27356648F,   0.976990581F,  1.05774128F,   0.768971026F,
                                -1.24180949F,  1.02375913F,   -0.565311372F, -0.66053313F,
                                1.63427925F,   1.09827578F,   0.515247643F,  0.499423295F,
                                -2.93078232F,  -0.439787149F, 0.581665158F,  -0.206533223F,
                                -1.06280303F,  0.373627901F,  -0.342870742F, 0.686103106F };
    constexpr std::array AUDIO{ 0.253375471F,  -0.71314913F, 2.23875308F, -1.12123573F,
                                -0.665043771F, 0.387414455F, 1.54542518F, 0.188333362F };
    constexpr Geometry   GEOMETRY{ 2, 2, 4, 2, 2, 2 };
    const auto           noise = init_latents(GEOMETRY, 42);
    expect(noise.video.count == 4 && noise.video.width == 8, "Video patch shape");
    expect(noise.audio.count == 4 && noise.audio.width == 2, "Stereo row shape");
    expect_close("Packed video noise", noise.video.values, VIDEO, 2e-7);
    expect_close("Packed audio noise", noise.audio.values, AUDIO, 2e-7);
    // The same two patch rows can also belong to a single frame.
    const auto square = init_latents({ 1, 4, 4, 2, 2, 2 }, 42);
    expect_close("Second patch row", square.video.values, VIDEO, 2e-7);
    const auto replay = init_latents(GEOMETRY, 42);
    expect(
        replay.video.values == noise.video.values && replay.audio.values == noise.audio.values,
        "Noise changed on replay"
    );
    const auto other = init_latents(GEOMETRY, 42 + (1ULL << 32));
    expect(
        other.video.values != noise.video.values && other.audio.values != noise.audio.values,
        "High seed bits ignored"
    );

    const auto [video, audio] = init_latents(MINIATURE, 0);
    expect(video.count == 7 && video.width == 96 && video.values.size() == 672, "Miniature video");
    expect(
        audio.count == 74 && audio.width == 32 && audio.values.size() == 2368,
        "Miniature audio"
    );
}

void test_packed_layout() {
    // build_packed_sequence, unpadded text and a rectangular 4 by 6 latent canvas.
    constexpr std::array X{ -3.5959179422654266, 9.468027352578194, 22.531972647421814 };
    constexpr std::array Y{ 2.9360547051563817, 16.0 };
    constexpr std::array TIME{ 3.0,  4.666666666666667,  11.333333333333334,
                               18.0, 24.666666666666668, 31.333333333333336,
                               33.0 };
    const auto           layout = make_layout({ 7, 4, 6, 24, 2, 32 }, 3);
    expect(layout.tags.size() == 49 && layout.positions.size() == 49, "Packed sequence size");
    std::size_t row       = 0;
    const auto  check_row = [&](std::uint8_t tag, std::array<double, 3> position) {
        const auto stage = "Packed row " + std::to_string(row);
        expect(layout.tags.at(row) == tag, stage + " wrong modality");
        expect_close(stage, layout.positions.at(row), position, 1e-13);
        ++row;
    };
    check_row(1, { 0.0, 0.0, 0.0 });
    check_row(1, { 1.0, 0.0, 0.0 });
    check_row(1, { 2.0, 0.0, 0.0 });
    check_row(2, { 3.0, 0.0, X.front() });
    check_row(2, { 4.0, 0.0, X.front() });
    check_row(2, { 3.0, 0.0, X.back() });
    check_row(2, { 4.0, 0.0, X.back() });
    for (double t : TIME) {
        for (double y : Y) {
            for (double x : X) {
                check_row(0, { t, y, x });
            }
        }
    }
}

void test_paired_schedules() {
    // MiniMaxH3Scheduler.set_timesteps(6) and .step with fixed, distinct velocities.
    constexpr std::array VIDEO_TIMES{ 0.0F, 0.0204081535F, 0.0526316166F, 0.111111104F, 0.25F };
    constexpr std::array AUDIO_TIMES{ 0.0F,
                                      0.0769230127F,
                                      0.181818187F,
                                      0.333333313F,
                                      0.571428537F };
    constexpr std::array VIDEO{
        std::array{ 1.23469388F, -0.497448981F, -0.959183693F, 0.112244904F },
        std::array{ 1.21052635F, -0.493421048F, -0.894736767F, 0.0921052396F },
        std::array{ 1.16666675F, -0.486111104F, -0.777777791F, 0.0555555522F },
        std::array{ 1.06250012F, -0.46875F, -0.5F, -0.0312500037F },
        std::array{ 0.500000119F, -0.375F, 1.0F, -0.5F }
    };
    constexpr std::array AUDIO{ std::array{ -1.21153855F, 0.0288462341F },
                                std::array{ -1.159091F, -0.102272749F },
                                std::array{ -1.08333349F, -0.291666627F },
                                std::array{ -0.964285851F, -0.589285672F },
                                std::array{ -0.750000119F, -1.125F } };

    const H3DiffusionScheduler video(12.0F, 6);
    const H3DiffusionScheduler audio(3.0F, 6);
    expect(video.steps() == VIDEO.size() && audio.steps() == AUDIO.size(), "Wrong step count");
    const Rows video_prediction{ 2, 2, { -0.75F, 0.125F, 2.0F, -0.625F } };
    const Rows audio_prediction{ 2, 1, { 0.5F, -1.25F } };
    Rows       frames{ 2, 2, { 1.25F, -0.5F, -1.0F, 0.125F } };
    Rows       sound{ 2, 1, { -1.25F, 0.125F } };
    for (std::size_t i = 0; i < video.steps(); ++i) {
        const auto stage = " step " + std::to_string(i);
        expect_close(
            "Times" + stage,
            std::array{ video.timestep(i), audio.timestep(i) },
            std::array{ VIDEO_TIMES[i], AUDIO_TIMES[i] },
            1e-7
        );
        frames = video.step(frames, video_prediction, i);
        sound  = audio.step(sound, audio_prediction, i);
        expect(frames.count == 2 && frames.width == 2, "Video shape changed");
        expect(sound.count == 2 && sound.width == 1, "Audio shape changed");
        expect_close("Video" + stage, frames.values, VIDEO[i], 5e-7);
        expect_close("Audio" + stage, sound.values, AUDIO[i], 5e-7);
    }
}

void test_endpoints() {
    const H3DiffusionScheduler compressed(0x1p28F, 5);
    expect(compressed.steps() == 1 && compressed.timestep(0) == 0.0F, "Repeated FP32 sigmas");
    const Rows                 current{ 1, 1, { 0.0F } };
    const Rows                 prediction{ 1, 1, { 1.0F } };
    const H3DiffusionScheduler audio(3.0F, 10);
    // The grid sigma at index 8 is 0.272727281, one ULP above the time round trip.
    const auto                 last = audio.step(current, prediction, 8);
    expect(last.values.at(0) == 0.272727251F, "Final estimate must recover sigma from time");
    expect(audio.step(current, prediction, 8).values == last.values, "Replay changed the result");
    expect_rejected<std::out_of_range>(
        [&] {
            audio.timestep(9);
        },
        "Terminal model evaluation"
    );
    expect_rejected<std::out_of_range>(
        [&] {
            audio.step(current, prediction, 9);
        },
        "Extra update"
    );
}

void test_invalid_inputs() {
    constexpr auto MAX_SIZE = std::numeric_limits<std::size_t>::max();
    constexpr auto INF      = std::numeric_limits<float>::infinity();
    expect_rejected<std::invalid_argument>(
        [] {
            init_latents({ 1, 3, 2, 1, 1, 1 }, 0);
        },
        "Odd height"
    );
    expect_rejected<std::invalid_argument>(
        [] {
            make_layout({ 1, 2, 2, 1, 0, 1 }, 1);
        },
        "Empty audio"
    );
    expect_rejected<std::invalid_argument>(
        [] {
            make_layout(MINIATURE, 0);
        },
        "Empty text"
    );
    expect_rejected<std::length_error>(
        [] {
            make_layout(MINIATURE, MAX_SIZE);
        },
        "Sequence overflow"
    );
    expect_rejected<std::length_error>(
        [] {
            init_latents({ MAX_SIZE, 2, 4, 1, 1, 1 }, 0);
        },
        "Patch overflow"
    );
    expect_rejected<std::invalid_argument>(
        [] {
            H3DiffusionScheduler(0.0F, 2);
        },
        "Zero shift"
    );
    expect_rejected<std::invalid_argument>(
        [] {
            H3DiffusionScheduler(INF, 2);
        },
        "Infinite shift"
    );
    expect_rejected<std::invalid_argument>(
        [] {
            H3DiffusionScheduler(3.0F, 1);
        },
        "Short grid"
    );

    const H3DiffusionScheduler scheduler(3.0F, 2);
    const Rows                 current{ 1, 2, { 1.0F, -1.0F } };
    expect_rejected<std::invalid_argument>(
        [&] {
            scheduler.step(current, { 2, 1, { 1.0F, 2.0F } }, 0);
        },
        "Transposed prediction"
    );
    expect_rejected<std::invalid_argument>(
        [&] {
            scheduler.step(current, { 1, 2, { 1.0F } }, 0);
        },
        "Truncated prediction"
    );
    expect_rejected<std::domain_error>(
        [&] {
            scheduler.step(current, { 1, 2, { 1.0F, INF } }, 0);
        },
        "Nonfinite prediction"
    );
    const Rows large{ 1, 1, { std::numeric_limits<float>::max() } };
    expect_rejected<std::domain_error>(
        [&] {
            scheduler.step(large, large, 0);
        },
        "Output overflow"
    );
    expect(current.values[0] == 1.0F && current.values[1] == -1.0F, "Partial update on failure");
}

}  // namespace

int main() {
    try {
        test_saved_noise();
        test_packed_layout();
        test_paired_schedules();
        test_endpoints();
        test_invalid_inputs();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
