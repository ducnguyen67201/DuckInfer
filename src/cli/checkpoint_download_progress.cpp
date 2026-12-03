#include "checkpoint_download_progress.hpp"

#include "transport/https_download.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#ifdef _WIN32
#    include <io.h>

#    include <cstdio>
#else
#    include <unistd.h>
#endif

namespace duckinfer::cli {
namespace {

using Clock = std::chrono::steady_clock;

bool stderr_is_terminal() {
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(STDERR_FILENO) != 0;
#endif
}

std::string format_bytes(double bytes) {
    constexpr std::array<std::string_view, 5> UNITS = { "B", "KiB", "MiB", "GiB", "TiB" };
    std::size_t                               unit  = 0;
    while (bytes >= 1024.0 && unit + 1 < UNITS.size()) {
        bytes /= 1024.0;
        ++unit;
    }

    std::ostringstream output;
    output << std::fixed << std::setprecision(unit == 0 ? 0 : 1) << bytes << ' ' << UNITS[unit];
    return output.str();
}

std::string format_progress(std::string_view                    label,
                            const transport::DownloadProgress & progress,
                            double                              seconds,
                            bool                                complete) {
    std::ostringstream output;
    output << label;
    const double received    = static_cast<double>(progress.bytes_received);
    const bool   total_known = progress.total_bytes && *progress.total_bytes > 0 &&
                             progress.bytes_received <= *progress.total_bytes &&
                             (!complete || progress.bytes_received == *progress.total_bytes);
    if (total_known) {
        constexpr std::size_t BAR_WIDTH = 16;
        const double          fraction  = received / static_cast<double>(*progress.total_bytes);
        const int             percent   = complete ? 100 : std::min(99, static_cast<int>(fraction * 100.0));
        const auto            filled    = BAR_WIDTH * static_cast<std::size_t>(percent) / 100;
        output << ' ' << std::setw(3) << percent << "% [" << std::string(filled, '=')
               << std::string(BAR_WIDTH - filled, ' ') << ']';
    }
    output << ' ' << format_bytes(received);
    if (total_known) {
        output << " / " << format_bytes(static_cast<double>(*progress.total_bytes));
    }
    if (seconds > 0.0 && progress.bytes_received > 0) {
        output << " at " << format_bytes(received / seconds) << "/s";
    }
    if (complete) {
        output << " (complete)";
    }
    return output.str();
}

}  // namespace

void CheckpointDownloadProgress::download(std::string_view              url,
                                          const std::filesystem::path & destination,
                                          std::optional<std::uint64_t>  max_bytes) {
    const auto       filename = destination.filename();
    std::string_view label;
    if (filename == "config.json") {
        label = "[1/2] config.json";
    } else if (filename == "model.safetensors") {
        label = "[2/2] model.safetensors";
    } else {
        transport::download_https(url, destination, max_bytes);
        return;
    }

    const bool  terminal   = stderr_is_terminal();
    const auto  interval   = terminal ? std::chrono::milliseconds(250) : std::chrono::seconds(5);
    std::size_t line_width = 0;
    const auto  print_line = [&](std::string line, bool complete) {
        if (terminal) {
            const auto width = line.size();
            if (width < line_width) {
                line.append(line_width - width, ' ');
            }
            line_width = width;
            line.insert(line.begin(), '\r');
        }
        if (!terminal || complete) {
            line.push_back('\n');
        }
        std::cerr << line;
    };

    print_line(std::string(label) + " downloading...", false);
    const auto                  started     = Clock::now();
    auto                        last_update = started;
    transport::DownloadProgress latest{};
    try {
        transport::download_https(url, destination, max_bytes, [&](const transport::DownloadProgress & progress) {
            latest         = progress;
            const auto now = Clock::now();
            if (progress.bytes_received > 0 && now - last_update >= interval) {
                print_line(
                    format_progress(label, progress, std::chrono::duration<double>(now - started).count(), false),
                    false);
                last_update = now;
            }
        });
        latest.bytes_received = std::filesystem::file_size(destination);
    } catch (...) {
        if (terminal) {
            std::cerr << '\n';
        }
        throw;
    }

    print_line(format_progress(label, latest, std::chrono::duration<double>(Clock::now() - started).count(), true),
               true);
    downloaded_files_ = true;
}

bool CheckpointDownloadProgress::downloaded_files() const {
    return downloaded_files_;
}

}  // namespace duckinfer::cli
