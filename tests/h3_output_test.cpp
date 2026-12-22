#include "checkpoint_fixture.hpp"
#include "h3/output_fixture.hpp"
#include "model/minimax_h3/decoders.hpp"
#include "model/minimax_h3/mp4_writer.hpp"
#include "storage/filesystem.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace duckinfer::model::h3;
using duckinfer::storage::path_to_utf8;
using duckinfer::test::expect;
using duckinfer::test::Json;
using duckinfer::test::TemporaryDirectory;
constexpr Geometry    GEOMETRY{ 7, 2, 2, 24, 37, 32 };
constexpr std::size_t LIMIT = 1024 * 1024;

template <typename Operation> void expect_error(Operation operation) {
    try {
        operation();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("Expected H3 output rejection");
}

Rows latents(std::size_t count, std::size_t width) {
    Rows rows{ count, width, {} };
    for (std::size_t i = 0; i < count * width; ++i) {
        rows.values.push_back(static_cast<float>(static_cast<int>((i * 7 + 3) % 31) - 15) / 16.F);
    }
    return rows;
}

void compare(
    const std::string &    name,
    std::span<const float> actual,
    std::span<const float> expected,
    float                  tolerance
) {
    expect(actual.size() == expected.size(), name + " size mismatch");
    auto  first = actual.size();
    float peak  = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto error = std::abs(actual[i] - expected[i]);
        if (!std::isfinite(error)) {
            throw std::runtime_error(name + " nonfinite at " + std::to_string(i));
        }
        if (error > tolerance && first == actual.size()) {
            first = i;
        }
        peak = std::max(peak, error);
    }
    if (first != actual.size()) {
        throw std::runtime_error(
            name + " mismatch at " + std::to_string(first) + ", maximum absolute error " +
            std::to_string(peak)
        );
    }
}

void test_video(const fs::path & dir) {
    // FP32 PyTorch reference, after LayerNorm and per-colour F.linear without
    // pixel bias. Scaled dot product attention includes both suffix tokens.
    constexpr std::array<float, 84> TRIPLES{
        0.820873082F, 0.839043617F, 0.029117532F,  0.790563643F, 0.780747712F, -0.132411793F,
        0.521075487F, 0.409372866F, 0.331428319F,  0.680999637F, 0.593863010F, 0.103121243F,
        0.680141389F, 0.591350973F, 0.102237880F,  0.812432408F, 0.740689039F, -0.016777003F,
        0.866233647F, 0.890100479F, -0.254064441F, 0.680965364F, 0.660386920F, 0.133799374F,
        0.680354774F, 0.659894466F, 0.134193271F,  0.787439942F, 0.741360724F, 0.033782523F,
        0.690662563F, 0.625970066F, 0.181303710F,  0.765072763F, 0.740867376F, 0.119111285F,
        0.766292572F, 0.744003177F, 0.118076429F,  0.806640804F, 0.776642978F, 0.087907128F,
        0.748446465F, 0.679221034F, 0.232201815F,  0.682297826F, 0.595556736F, 0.104151189F,
        0.681721389F, 0.593887150F, 0.103499644F,  0.634907603F, 0.548082352F, -0.137478352F,
        0.627638817F, 0.581375957F, -0.213655964F, 0.601110995F, 0.540491760F, 0.195983350F,
        0.600181043F, 0.538470328F, 0.196043909F,  0.788461626F, 0.742085636F, 0.033756673F,
        0.934153855F, 0.925100565F, 0.045188971F,  0.872994483F, 0.864490688F, -0.177674249F,
        0.872939885F, 0.864399970F, -0.177659288F, 0.718333244F, 0.680406511F, 0.070551731F,
        0.747623086F, 0.677582145F, 0.232729480F,  0.565441668F, 0.445287406F, 0.161764383F,
    };
    H3VideoDecoder decoder(dir, LIMIT);
    auto           rows   = latents(7, 96);
    const auto     frames = decoder.decode(rows, GEOMETRY, {});
    expect(frames.width == 32 && frames.height == 32, "H3 video tile size");
    constexpr std::array MEAN{ 0.485F, 0.456F, 0.406F };
    constexpr std::array SCALE{ 0.229F, 0.224F, 0.225F };
    std::vector<float>   expected;
    for (int frame = 0; frame < 22; ++frame) {
        const int t = frame + (frame < 17 ? 3 : 6);
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                const auto voxel = (t / 4) * 4 + (y / 16) * 2 + x / 16;
                for (int c = 0; c < 3; ++c) {
                    const auto offset = 1024 * c + 256 * (t % 4) + 16 * (y % 16) + x % 16;
                    const auto value  = TRIPLES[3 * voxel + c] + h3_fixture::output::sample(offset);
                    expected.push_back(std::clamp(MEAN[c] + SCALE[c] * value, 0.F, 1.F));
                }
            }
        }
    }
    compare("video RGB", frames.rgb, expected, 1e-5F);
    expect_error([&] {
        H3VideoDecoder(dir, 128).decode(rows, GEOMETRY, {});
    });
    std::stop_source stop;
    stop.request_stop();
    expect_error([&] {
        decoder.decode(rows, GEOMETRY, stop.get_token());
    });
    rows.values.back() = std::numeric_limits<float>::infinity();
    expect_error([&] {
        decoder.decode(rows, GEOMETRY, {});
    });
    rows.values.pop_back();
    expect_error([&] {
        decoder.decode(rows, GEOMETRY, {});
    });
    auto config                  = Json::parse(std::ifstream(dir / "config.json"));
    config["decoder_num_layers"] = 36;
    duckinfer::test::write_file(dir / "config.json", config.dump());
    expect_error([&] {
        H3VideoDecoder unsupported(dir, LIMIT);
    });
}

void test_audio(const fs::path & dir) {
    // Independently computed with PyTorch conv1d, conv_transpose1d, replicate
    // padding and SnakeBeta. A 16-sample hop keeps all four stages in the small case.
    constexpr std::array<float, 64> SHORT_PCM{
        0.224036232F,  0.034170911F,  0.031016380F,  0.073959813F,  0.006887272F,  0.046869069F,
        0.267940670F,  -0.217210114F, -0.977568567F, -0.094829664F, -0.074792407F, 0.285799563F,
        0.939725220F,  0.048471332F,  -0.579681993F, -0.084194116F, -0.002457187F, -0.351174891F,
        -0.273850739F, 0.036109693F,  -0.583624125F, -0.082998008F, 0.572611272F,  0.356518716F,
        -0.680209994F, -0.534678519F, -0.129142642F, -0.173376411F, 0.068887427F,  0.258890808F,
        -0.104061306F, -0.035187632F, 0.234349027F,  0.117636725F,  0.309903949F,  0.030734938F,
        -0.603966296F, -0.316398978F, -0.517673731F, -0.371652335F, 0.900898099F,  0.590381920F,
        0.192103803F,  0.237386137F,  -0.399881631F, -0.539860189F, -0.249179900F, -0.098631412F,
        -0.616213560F, -0.136012048F, -0.138159484F, -0.061742086F, 0.315157235F,  0.078319013F,
        -0.347411960F, -0.222664982F, -0.068127245F, -0.378904134F, -0.026282638F, 0.123708472F,
        -0.068077005F, 0.361926675F,  0.110068507F,  -0.105644040F,
    };
    const auto reduced = dir.parent_path() / "audio-short";
    h3_fixture::output::write_audio(reduced, { 2, 2, 2, 2 }, { 4, 4, 4, 4 });
    auto geometry        = GEOMETRY;
    geometry.audio_steps = 2;
    const auto mini      = H3AudioDecoder(reduced, LIMIT).decode(latents(4, 32), geometry, {});
    compare("short stereo PCM", mini.pcm, SHORT_PCM, 5e-5F);

    constexpr std::array<float, 12> FULL_PCM{
        0.030475745F,  -0.029220751F, -0.023185218F, 0.049205422F, -0.160410732F, 0.054090068F,
        -0.127165556F, -0.002499545F, -0.158365339F, 0.013659826F, 0.006465733F,  -0.007664369F,
    };
    H3AudioDecoder decoder(dir, LIMIT);
    auto           rows    = latents(74, 32);
    const auto     samples = decoder.decode(rows, GEOMETRY, {});
    expect(samples.pcm.size() == 2 * 29600, "H3 stereo hop length");
    for (float value : samples.pcm) {
        expect(std::isfinite(value) && std::abs(value) <= 1.F, "Invalid H3 PCM value");
    }
    std::vector<float> selected;
    for (auto i : { 0, 1, 79, 823, 15677, 29599 }) {
        selected.push_back(samples.pcm[2 * i]);
        selected.push_back(samples.pcm[2 * i + 1]);
    }
    compare("800-hop PCM", selected, FULL_PCM, 5e-5F);
    std::stop_source stop;
    stop.request_stop();
    expect_error([&] {
        decoder.decode(rows, GEOMETRY, stop.get_token());
    });
    expect_error([&] {
        decoder.decode(rows, geometry, {});
    });
    rows.values[0] = std::numeric_limits<float>::quiet_NaN();
    expect_error([&] {
        decoder.decode(rows, GEOMETRY, {});
    });
    auto config                       = Json::parse(std::ifstream(dir / "config.json"));
    config["decoder_kernel_sizes"][0] = 4;
    duckinfer::test::write_file(dir / "config.json", config.dump());
    expect_error([&] {
        H3AudioDecoder invalid(dir, LIMIT);
    });
}

template <typename T> std::vector<T> read_raw(const fs::path & path) {
    const auto bytes = fs::file_size(path);
    expect(bytes != 0 && bytes % sizeof(T) == 0, "Incomplete raw track");
    std::vector<T> result(bytes / sizeof(T));
    std::ifstream  input(path, std::ios::binary);
    input.read(reinterpret_cast<char *>(result.data()), static_cast<std::streamsize>(bytes));
    expect(static_cast<bool>(input), "Cannot read decoded track");
    return result;
}

void check_timing(const fs::path & clip) {
    const auto     path   = path_to_utf8(clip);
    const auto     report = clip.parent_path() / "probe.json";
    const auto     gray   = clip.parent_path() / "gray.raw";
    const auto     stereo = clip.parent_path() / "stereo.raw";
    constexpr auto FIELDS =
        "frame=media_type,best_effort_timestamp_time,nb_samples:stream=codec_type,sample_rate,"
        "channels,r_frame_rate";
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
          path }
    );
    const auto   probe   = Json::parse(std::ifstream(report));
    const auto & streams = probe.at("streams");
    expect(
        streams.size() == 2 && streams[0].at("codec_type") == "video" &&
            streams[0].at("r_frame_rate") == "24/1" && streams[1].at("codec_type") == "audio" &&
            streams[1].at("sample_rate") == "32000" && streams[1].at("channels") == 2,
        "Incorrect MP4 streams"
    );

    std::vector<double> video_pts;
    std::vector<double> audio_pts;
    for (const auto & frame : probe.at("frames")) {
        const double pts = std::stod(frame.at("best_effort_timestamp_time").get<std::string>());
        if (frame.at("media_type") == "video") {
            expect(video_pts.empty() || video_pts.back() < pts, "Video PTS did not advance");
            video_pts.push_back(pts);
        } else {
            expect(audio_pts.empty() || audio_pts.back() < pts, "Audio PTS did not advance");
            const auto count = frame.at("nb_samples").get<std::size_t>();
            for (std::size_t i = 0; i < count; ++i) {
                audio_pts.push_back(pts + static_cast<double>(i) / 32000);
            }
        }
    }

    const auto format = std::endian::native == std::endian::little ? "f32le" : "f32be";
    detail::run_media_tool(
        detail::MediaTool::FFmpeg,
        { "-nostdin",
          "-v",
          "error",
          "-n",
          "-i",
          path,
          "-map",
          "0:v:0",
          "-f",
          "rawvideo",
          "-pix_fmt",
          "gray",
          path_to_utf8(gray),
          "-map",
          "0:a:0",
          "-f",
          format,
          path_to_utf8(stereo) }
    );
    const auto pixels = read_raw<std::uint8_t>(gray);
    const auto pcm    = read_raw<float>(stereo);
    expect(
        video_pts.size() == 22 && pixels.size() == 22 * 32 * 32 &&
            pcm.size() == audio_pts.size() * 2,
        "Decoded timestamps and samples disagree"
    );
    const auto flash = std::ranges::max_element(pixels);
    const auto click = std::ranges::max_element(pcm, {}, [](float v) {
        return std::abs(v);
    });
    expect(*flash > 220 && std::abs(*click) > 0.1F, "Missing flash or click");
    const auto       video_time = video_pts.at((flash - pixels.begin()) / (32 * 32));
    const auto       audio_time = audio_pts.at((click - pcm.begin()) / 2);
    constexpr double FRAME      = 1.0 / 24;
    expect(
        std::abs(video_time - 9 * FRAME) < 1e-5 && std::abs(video_time - audio_time) <= FRAME,
        "Flash and click out of sync"
    );
    expect(
        std::abs(video_pts.back() + FRAME - audio_pts.back() - 1.0 / 32000) <= FRAME,
        "Decoded track ends differ by more than one frame"
    );
}

void test_mux(const fs::path & root) {
    const auto   clip = root / "flash $ (click) ' test.mp4";
    VideoFrames  frames{ 32, 32, std::vector<float>(22 * 32 * 32 * 3) };
    AudioSamples samples{ std::vector<float>(29600 * 2) };
    std::fill_n(frames.rgb.begin() + 9 * 32 * 32 * 3, 32 * 32 * 3, 1.F);
    samples.pcm[2 * 12000] = samples.pcm[2 * 12000 + 1] = 0.95F;
    Mp4Writer writer(clip);
    expect_error([&] {
        writer.finish();
    });
    expect_error([&] {
        writer.write(frames, AudioSamples{ { 0.F, 0.F } });
    });
    frames.rgb.front() = std::numeric_limits<float>::quiet_NaN();
    expect_error([&] {
        writer.write(frames, samples);
    });
    frames.rgb.front() = 0;
    writer.write(frames, samples);
    expect(!fs::exists(clip), "Exposed unfinished file");
    expect_error([&] {
        writer.write(frames, samples);
    });
    writer.finish();
    expect_error([&] {
        writer.finish();
    });
    expect_error([&] {
        Mp4Writer duplicate(clip);
    });
    expect(fs::hard_link_count(clip) == 1, "Scratch link survived finish");
    check_timing(clip);

    const auto cancelled = root / "cancelled.mp4";
    Mp4Writer  interrupted(cancelled);
    interrupted.write(frames, samples);
    std::stop_source stop;
    stop.request_stop();
    expect_error([&] {
        interrupted.finish(stop.get_token());
    });
    expect(!fs::exists(cancelled), "Cancelled encoder left output");

    const auto occupied = root / "occupied.mp4";
    Mp4Writer  collision(occupied);
    collision.write(frames, samples);
    duckinfer::test::write_file(occupied, "preserve");
    expect_error([&] {
        collision.finish();
    });
    expect(fs::file_size(occupied) == 8, "Replaced a competing destination");
    for (const auto & entry : fs::directory_iterator(root)) {
        expect(!entry.path().filename().string().starts_with("h3-mux-"), "Leaked MP4 scratch");
    }
}

}  // namespace

int main() {
    try {
        TemporaryDirectory temp;
        const auto &       root = temp.path();
        h3_fixture::write_decoders(root / "vae", root / "audio_vae");
        test_video(root / "vae");
        test_audio(root / "audio_vae");
#ifdef DUCKINFER_TEST_H3_MP4
        test_mux(root);
#endif
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
