#include "model/minimax_h3/mp4_writer.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/minimax_h3/decoders.hpp"
#include "storage/filesystem.hpp"

#include <uv.h>

#include <bit>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace duckinfer::model::h3 {
namespace fs = std::filesystem;

void detail::run_media_tool(
    MediaTool                tool,
    std::vector<std::string> arguments,
    std::stop_token          stop
) {
    if (stop.stop_requested()) {
        throw std::runtime_error("H3 media operation stopped");
    }
    // Use the same executables CMake found, even if the worker inherits a different PATH.
#if defined(DUCKINFER_FFMPEG) && defined(DUCKINFER_FFPROBE)
    std::string program = tool == MediaTool::FFmpeg ? DUCKINFER_FFMPEG : DUCKINFER_FFPROBE;
#else
    std::string program = tool == MediaTool::FFmpeg ? "ffmpeg" : "ffprobe";
#endif
    std::vector<char *> argv{ program.data() };
    for (auto & arg : arguments) {
        if (arg.find('\0') != std::string::npos) {
            throw std::invalid_argument("Invalid media argument");
        }
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    bool         success = false;
    uv_process_t process{};
    process.data = &success;
    uv_process_options_t options{};
    options.file    = program.c_str();
    options.args    = argv.data();
    options.exit_cb = [](uv_process_t * child, std::int64_t code, int signal) {
        *static_cast<bool *>(child->data) = code == 0 && signal == 0;
    };
    uv_loop_t loop{};
    if (uv_loop_init(&loop) != 0) {
        throw std::runtime_error("Cannot initialize H3 media process loop");
    }

    // The engine can cancel from another thread. Only the owning event loop touches the child.
    struct Child {
        uv_process_t &  process;
        std::stop_token stop;
        std::uint64_t   expires;
    };

    Child      child{ process, stop, uv_now(&loop) + 10000 };
    uv_timer_t deadline{};
    if (uv_timer_init(&loop, &deadline) == 0) {
        deadline.data        = &child;
        const auto terminate = [](uv_timer_t * timer) {
            const auto & instance = *static_cast<Child *>(timer->data);
            if (instance.stop.stop_requested() || uv_now(timer->loop) >= instance.expires) {
                uv_timer_stop(timer);
                uv_process_kill(&instance.process, SIGKILL);
            }
        };
        // A missing or wedged codec must not indefinitely block the single worker.
        uv_unref(reinterpret_cast<uv_handle_t *>(&deadline));
        if (uv_timer_start(&deadline, terminate, 25, 25) == 0 &&
            uv_spawn(&loop, &process, &options) == 0) {
            uv_run(&loop, UV_RUN_DEFAULT);
        }
    }
    uv_walk(
        &loop,
        [](uv_handle_t * handle, void *) {
            if (!uv_is_closing(handle)) {
                uv_close(handle, nullptr);
            }
        },
        nullptr
    );
    uv_run(&loop, UV_RUN_DEFAULT);
    if (uv_loop_close(&loop) != 0 || !success || stop.stop_requested()) {
        throw std::runtime_error("H3 media process failed: " + program);
    }
}

namespace {

void write_raw(const fs::path & path, const void * data, std::size_t bytes) {
    if (!std::in_range<std::streamsize>(bytes)) {
        throw std::length_error("H3 track is too large");
    }
    std::ofstream stream(path, std::ios::binary);
    stream.write(static_cast<const char *>(data), static_cast<std::streamsize>(bytes));
    stream.close();
    if (!stream) {
        throw std::runtime_error("Cannot write private H3 track");
    }
}

void validate_tracks(const VideoFrames & frames, const AudioSamples & samples) {
    if (!frames.width || !frames.height || frames.width % 2 || frames.height % 2 ||
        frames.rgb.empty() || samples.pcm.empty() || samples.pcm.size() % 2) {
        throw std::invalid_argument("Expected even-sized H3 video and stereo audio");
    }
    const auto stride   = cpu::matrix_size(cpu::matrix_size(frames.width, frames.height), 3);
    const auto duration = static_cast<double>(frames.rgb.size() / stride) / VideoFrames::FPS;
    const auto audio    = static_cast<double>(samples.pcm.size() / 2) / AudioSamples::SAMPLE_RATE;
    if (frames.rgb.size() % stride || std::abs(duration - audio) > 1.0 / VideoFrames::FPS) {
        throw std::invalid_argument("Incomplete or mismatched H3 tracks");
    }
    for (const auto sample : samples.pcm) {
        if (!std::isfinite(sample) || std::abs(sample) > 1.F) {
            throw std::invalid_argument("Invalid H3 audio sample");
        }
    }
}

}  // namespace

Mp4Writer::Mp4Writer(const fs::path & output) {
    if (output.filename().empty() ||
        storage::path_to_utf8(output).find('\0') != std::string::npos) {
        throw std::invalid_argument("Expected a private H3 output filename");
    }
    output_ = fs::absolute(output);
    if (fs::exists(fs::symlink_status(output_))) {
        throw std::invalid_argument("H3 output already exists");
    }
}

void Mp4Writer::write(const VideoFrames & frames, const AudioSamples & samples) {
    if (scratch_ || output_.empty()) {
        throw std::logic_error("H3 tracks already written");
    }
    validate_tracks(frames, samples);
    std::vector<std::uint8_t> rgb;
    rgb.reserve(frames.rgb.size());
    for (const float value : frames.rgb) {
        if (!std::isfinite(value) || value < 0.F || value > 1.F) {
            throw std::invalid_argument("Invalid H3 pixel");
        }
        rgb.push_back(static_cast<std::uint8_t>(std::lround(value * 255.F)));
    }

    auto scratch = std::make_unique<storage::StagingDirectory>(output_.parent_path(), "h3-mux-");
    fs::permissions(scratch->path(), fs::perms::owner_all);
    write_raw(scratch->path() / "video.rgb", rgb.data(), rgb.size());
    write_raw(
        scratch->path() / "audio.pcm",
        samples.pcm.data(),
        samples.pcm.size() * sizeof(float)
    );
    dimensions_ = std::to_string(frames.width) + "x" + std::to_string(frames.height);
    scratch_    = std::move(scratch);
}

void Mp4Writer::finish(std::stop_token stop) {
    if (!scratch_) {
        throw std::logic_error("No pending H3 tracks");
    }
    const auto scratch = std::move(scratch_);
    const auto output  = std::exchange(output_, fs::path{});
    const auto encoded = scratch->path() / "encoded.mp4";
    const auto format  = std::endian::native == std::endian::little ? "f32le" : "f32be";
    detail::run_media_tool(
        detail::MediaTool::FFmpeg,
        { "-nostdin",
          "-v",
          "error",
          "-n",
          "-xerror",
          "-f",
          "rawvideo",
          "-pixel_format",
          "rgb24",
          "-video_size",
          dimensions_,
          "-framerate",
          std::to_string(VideoFrames::FPS),
          "-i",
          storage::path_to_utf8(scratch->path() / "video.rgb"),
          "-f",
          format,
          "-ar",
          std::to_string(AudioSamples::SAMPLE_RATE),
          "-ac",
          "2",
          "-i",
          storage::path_to_utf8(scratch->path() / "audio.pcm"),
          "-c:v",
          "mpeg4",
          "-q:v",
          "2",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-b:a",
          "128k",
          "-movflags",
          "+faststart",
          storage::path_to_utf8(encoded) },
        stop
    );
    if (!fs::is_regular_file(fs::symlink_status(encoded)) || fs::file_size(encoded) == 0) {
        throw std::runtime_error("Missing encoded H3 output");
    }
    fs::permissions(encoded, fs::perms::owner_read | fs::perms::owner_write);
    // Atomically refuse a competing destination. Scratch destruction removes the original link.
    fs::create_hard_link(encoded, output);
}

}  // namespace duckinfer::model::h3
