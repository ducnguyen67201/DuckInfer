#include "checkpoint_fixture.hpp"
#include "engine/media/file_artifact_store.hpp"
#include "engine/media/h3_attempt.hpp"
#include "h3/pipeline_fixture.hpp"
#include "model/minimax_h3/mp4_writer.hpp"
#include "model/minimax_h3/pipeline.hpp"
#include "storage/filesystem.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stop_token>
#include <string>
#include <string_view>

namespace {

using namespace duckinfer::model::h3;
using duckinfer::test::expect;
using h3_fixture::PRESET;
using h3_fixture::SEED;

template <typename Operation> void expect_failure(Operation operation, std::string_view message) {
    try {
        operation();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

void run_to_ready(H3Pipeline & pipeline, H3State & state) {
    constexpr std::array STAGES{ Stage::Encode,      Stage::Initialize, Stage::Denoise,
                                 Stage::Denoise,     Stage::Denoise,    Stage::DecodeVideo,
                                 Stage::DecodeAudio, Stage::Ready };
    std::size_t          iterations = 0;
    for (const Stage next : STAGES) {
        if (state.stage() == Stage::Denoise) {
            ++iterations;
        }
        pipeline.advance(state);
        expect(
            state.stage() == next && state.iteration() == iterations,
            "Repeated or skipped an H3 update"
        );
    }
    expect_failure(
        [&] {
            pipeline.advance(state);
        },
        "Advanced after both tracks were ready"
    );
    expect(state.stage() == Stage::Ready, "Duplicate advance changed ready output");
}

void check_conditioning(H3Pipeline & pipeline) {
    H3State rain("rain", SEED);
    H3State sun("sun", SEED);
    for (int i = 0; i < 3; ++i) {
        pipeline.advance(rain);
        pipeline.advance(sun);
    }
    const auto same_video = [&] {
        return rain.latents().video.values == sun.latents().video.values;
    };
    const auto same_audio = [&] {
        return rain.latents().audio.values == sun.latents().audio.values;
    };
    expect(same_video() && same_audio(), "The same seed produced different initial noise");
    pipeline.advance(rain);
    pipeline.advance(sun);
    expect(!same_video() && !same_audio(), "The prompt did not affect both predicted streams");
}

void check_paired_update() {
    const H3DiffusionScheduler video(12, 4);
    const H3DiffusionScheduler audio(3, 4);
    DenoisingState             state{ Latents{ { 1, 1, { 1.F } }, { 1, 1, { 2.F } } } };
    AVPrediction               prediction{ { 1, 1, { 3.F } }, { 1, 1, {} } };
    expect_failure(
        [&] {
            state.apply(prediction, video, audio, {});
        },
        "Accepted truncated audio output"
    );
    expect(
        state.iteration == 0 && state.current.video.values.front() == 1.F &&
            state.current.audio.values.front() == 2.F,
        "Partial audio failure advanced one stream"
    );
    prediction.audio.values = { 4.F };
    state.apply(prediction, video, audio, {});
    expect(
        state.iteration == 1 && state.current.video.values.front() > 1.F &&
            state.current.audio.values.front() > 2.F,
        "Failed to advance both streams together"
    );
}

void check_failure_paths(H3Pipeline & pipeline, const std::filesystem::path & root) {
    PipelineStage stage;
    expect_failure(
        [&] {
            stage.transition(Stage::Denoise);
        },
        "Skipped conditioning"
    );
    expect(stage.current() == Stage::Tokenize, "Illegal change committed");
    H3State cancelled("rain", SEED);
    pipeline.advance(cancelled);
    pipeline.advance(cancelled);
    pipeline.advance(cancelled);
    std::stop_source stop;
    stop.request_stop();
    expect_failure(
        [&] {
            pipeline.advance(cancelled, stop.get_token());
        },
        "Ignored cancellation"
    );
    expect(
        cancelled.stage() == Stage::Failed && cancelled.iteration() == 0,
        "Cancelled update committed"
    );
    expect_failure(
        [&] {
            pipeline.advance(cancelled);
        },
        "Restarted cancelled state"
    );

    H3State invalid("", SEED);
    expect_failure(
        [&] {
            pipeline.advance(invalid);
        },
        "Accepted empty prompt"
    );
    auto short_preset       = PRESET;
    short_preset.max_tokens = 1;
    H3Pipeline short_prompt(root, short_preset);
    H3State    long_text("rain sun", SEED);
    expect_failure(
        [&] {
            short_prompt.advance(long_text);
        },
        "Ignored the prompt token limit"
    );
    auto limited         = PRESET;
    limited.weight_bytes = 1;
    H3Pipeline bounded(root, limited);
    H3State    oversized("sun", SEED);
    bounded.advance(oversized);
    expect_failure(
        [&] {
            bounded.advance(oversized);
        },
        "Exceeded the weight budget"
    );
    expect(oversized.stage() == Stage::Failed, "Failed attempt can still progress");
}

// Inspect the file the two miniature decoders actually produced, including codec padding.
void inspect_clip(const std::filesystem::path & path) {
    const auto report = path.parent_path() / "tracks.json";
    using duckinfer::storage::path_to_utf8;
    constexpr auto FIELDS =
        "stream=codec_type,duration,width,height,channels,sample_rate:frame=media_type,best_"
        "effort_timestamp_time";
    detail::run_media_tool(
        detail::MediaTool::FFprobe,
        { "-v",
          "error",
          "-show_frames",
          "-show_streams",
          "-show_entries",
          FIELDS,
          "-of",
          "json",
          "-o",
          path_to_utf8(report),
          path_to_utf8(path) }
    );
    std::ifstream stream(report);
    const auto    info   = nlohmann::json::parse(stream);
    const auto &  tracks = info.at("streams");
    expect(tracks.size() == 2, "Expected two output tracks");
    const auto & video = tracks[0].at("codec_type") == "video" ? tracks[0] : tracks[1];
    const auto & audio = tracks[0].at("codec_type") == "audio" ? tracks[0] : tracks[1];
    expect(
        video.at("width") == 32 && video.at("height") == 32 && audio.at("channels") == 2 &&
            audio.at("sample_rate") == "32000",
        "Unexpected output format"
    );
    const auto duration = [](const auto & track) {
        return std::stod(track.at("duration").template get<std::string>());
    };
    expect(
        std::abs(duration(video) - duration(audio)) <= 1.0 / VideoFrames::FPS,
        "The decoded tracks end more than one frame apart"
    );
    std::size_t count      = 0;
    double      video_time = -1, audio_time = -1;
    for (const auto & frame : info.at("frames")) {
        const bool   picture  = frame.at("media_type") == "video";
        auto &       previous = picture ? video_time : audio_time;
        const double pts = std::stod(frame.at("best_effort_timestamp_time").get<std::string>());
        expect(pts >= 0 && pts > previous, "Non-increasing decoded presentation time");
        previous = pts;
        if (picture) {
            ++count;
        }
    }
    expect(count == 22 && audio_time > 0, "Incomplete decoded tracks");
    std::cout << "Miniature MP4 " << count << " frames, video " << duration(video) << " s, stereo "
              << duration(audio) << " s, " << std::filesystem::file_size(path) << " bytes\n";
}

void check_staging(H3Pipeline & pipeline, const std::filesystem::path & root) {
    duckinfer::media::FileArtifactStore files(root, 32, 32);
    auto advance = duckinfer::media::h3_attempts(pipeline, files, SEED)({ "sun" });
    for (int i = 0; i < 8; ++i) {
        expect(!advance({}), "Published intermediate model data");
    }
    expect_failure(
        [&] {
            advance({});
        },
        "File limit ignored"
    );
    expect(
        files.charged_bytes() == 0 && std::filesystem::is_empty(files.session_root()),
        "Rejected output leaked scratch or a disk reservation"
    );
}

}  // namespace

int main() {
    try {
        duckinfer::test::TemporaryDirectory tmp;
        const auto &                        root = tmp.path();
        h3_fixture::write_pipeline(root);
        H3Pipeline pipeline(root, PRESET);
        check_paired_update();
        check_conditioning(pipeline);
        check_failure_paths(pipeline, root);
        H3State state("rain", SEED);
        run_to_ready(pipeline, state);
        const auto path = root / "rain.mp4";
        Mp4Writer  writer(path);
        state.write(writer, {});
        expect(
            state.stage() == Stage::Written && std::filesystem::file_size(path) > 32,
            "Missing encoded output"
        );
        inspect_clip(path);
        expect_failure(
            [&] {
                state.write(writer, {});
            },
            "Wrote an attempt twice"
        );
        check_staging(pipeline, root);
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
