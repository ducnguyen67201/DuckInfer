#include "model/minimax_h3/pipeline.hpp"

#include "model/minimax_h3/decoders.hpp"
#include "model/minimax_h3/diffusion.hpp"
#include "model/minimax_h3/mp4_writer.hpp"
#include "model/minimax_h3/pipeline_stage.hpp"
#include "model/minimax_h3/transformer.hpp"
#include "model/minimax_h3/types.hpp"
#include "model/qwen3_vl/text_encoder.hpp"
#include "tokenizer/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>

namespace duckinfer::model::h3 {
namespace {

void check_stop(std::stop_token stop) {
    if (stop.stop_requested()) {
        throw std::runtime_error("H3 attempt stopped");
    }
}

}  // namespace

H3State::H3State(std::string prompt, std::uint64_t seed) :
    prompt_(std::move(prompt)),
    seed_(seed) {}

void H3State::write(Mp4Writer & writer, std::stop_token stop) {
    if (stage() != Stage::Ready) {
        throw std::logic_error("H3 output unavailable");
    }
    try {
        check_stop(stop);
        writer.write(frames_, samples_);
        check_stop(stop);
        writer.finish(stop);
        check_stop(stop);
        frames_  = {};
        samples_ = {};
        stage_.transition(Stage::Written);
    } catch (...) {
        stage_.transition(Stage::Failed);
        throw;
    }
}

H3Pipeline::H3Pipeline(std::filesystem::path root, Preset preset) :
    root_(std::move(root)),
    preset_(preset),
    tokenizer_(
        std::filesystem::exists(std::filesystem::symlink_status(root_ / "model_index.json")) ?
            Tokenizer::from_pipeline(root_) :
            Tokenizer(root_ / "tokenizer" / "tokenizer.json")
    ),
    video_(12.0F, preset.grid_points),
    audio_(3.0F, preset.grid_points) {
    if (!preset.max_tokens || !preset.weight_bytes || video_.steps() == 0 ||
        video_.steps() != audio_.steps()) {
        throw std::invalid_argument("Invalid H3 preset or mismatched schedules");
    }
}

void DenoisingState::apply(
    const AVPrediction &         prediction,
    const H3DiffusionScheduler & video,
    const H3DiffusionScheduler & audio,
    std::stop_token              stop
) {
    check_stop(stop);
    Latents next{ video.step(current.video, prediction.video, iteration),
                  audio.step(current.audio, prediction.audio, iteration) };
    check_stop(stop);
    current = std::move(next);
    ++iteration;
}

void H3Pipeline::denoise(H3State & state, std::stop_token stop) {
    if (!state.transformer_) {
        throw std::logic_error("Missing transformer during denoising");
    }
    const auto  i = state.iteration();
    const Times times{ video_.timestep(i), audio_.timestep(i) };
    const auto  prediction =
        state.transformer_
            ->predict(state.features_, state.diffusion_.current, state.layout_, times, stop);
    state.diffusion_.apply(prediction, video_, audio_, stop);
    if (state.iteration() == video_.steps()) {
        state.transformer_.reset();
        state.features_ = {};
        state.layout_   = {};
        state.stage_.transition(Stage::DecodeVideo);
    }
}

void H3Pipeline::advance(H3State & state, std::stop_token stop) {
    if (state.stage() == Stage::Ready || state.stage() == Stage::Written ||
        state.stage() == Stage::Failed) {
        throw std::logic_error("H3 attempt has no pending model work");
    }
    try {
        check_stop(stop);
        switch (state.stage()) {
            case Stage::Tokenize:
                {
                    auto ids = tokenizer_.encode(state.prompt_);
                    if (ids.empty() || ids.size() > preset_.max_tokens) {
                        throw std::invalid_argument("Invalid H3 prompt length");
                    }
                    state.tokens_.mask.assign(ids.size(), 1);
                    state.tokens_.modality.assign(ids.size(), 0);
                    state.tokens_.ids = std::move(ids);
                    state.prompt_.clear();
                    state.stage_.transition(Stage::Encode);
                    break;
                }
            case Stage::Encode:
                state.features_ = Qwen3VLTextEncoder(root_ / "text_encoder", preset_.weight_bytes)
                                      .encode(state.tokens_, stop);
                state.tokens_ = {};
                state.stage_.transition(Stage::Initialize);
                break;
            case Stage::Initialize:
                state.diffusion_.current = init_latents(preset_.geometry, state.seed_);
                state.layout_            = make_layout(preset_.geometry, state.features_.count);
                // Keep the validated index and open shards across iterations, releasing each layer's leases.
                state.transformer_.emplace(root_ / "transformer", preset_.weight_bytes);
                state.stage_.transition(Stage::Denoise);
                break;
            case Stage::Denoise:
                denoise(state, stop);
                break;
            case Stage::DecodeVideo:
                state.frames_ = H3VideoDecoder(root_ / "vae", preset_.weight_bytes)
                                    .decode(state.diffusion_.current.video, preset_.geometry, stop);
                state.diffusion_.current.video = {};
                state.stage_.transition(Stage::DecodeAudio);
                break;
            case Stage::DecodeAudio:
                state.samples_ =
                    H3AudioDecoder(root_ / "audio_vae", preset_.weight_bytes)
                        .decode(state.diffusion_.current.audio, preset_.geometry, stop);
                state.diffusion_.current.audio = {};
                state.stage_.transition(Stage::Ready);
                break;
            case Stage::Ready:
            case Stage::Written:
            case Stage::Failed:
                throw std::logic_error("Unexpected terminal H3 stage");
        }
    } catch (...) {
        state.stage_.transition(Stage::Failed);
        throw;
    }
}

}  // namespace duckinfer::model::h3
