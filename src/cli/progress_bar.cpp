#include "progress_bar.hpp"

#include "../terminal_color.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#ifdef _WIN32
#    include <io.h>
#else
#    include <unistd.h>
#endif

namespace duckinfer::cli {
namespace {

bool stderr_is_terminal() {
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(STDERR_FILENO) != 0;
#endif
}

}  // namespace

ProgressBar::ProgressBar(std::string label, std::string_view start_suffix) :
    label_(std::move(label)),
    started_(Clock::now()),
    last_update_(started_),
    terminal_(stderr_is_terminal()),
    palette_(stderr) {
    write_line(std::string(start_suffix), false);
}

ProgressBar::~ProgressBar() {
    if (terminal_ && !finished_) {
        std::cerr << '\n';
    }
}

bool ProgressBar::update_due() const {
    const auto interval = terminal_ ? std::chrono::milliseconds(250) : std::chrono::seconds(5);
    return Clock::now() - last_update_ >= interval;
}

double ProgressBar::elapsed_seconds() const {
    return std::chrono::duration<double>(Clock::now() - started_).count();
}

void ProgressBar::update(const ProgressUpdate & progress) {
    write_line(format_detail(progress, false), false);
    last_update_ = Clock::now();
}

void ProgressBar::finish(const ProgressUpdate & progress) {
    write_line(format_detail(progress, true), true);
    finished_ = true;
}

std::string ProgressBar::format_detail(const ProgressUpdate & progress, bool complete) {
    std::ostringstream output;
    if (progress.fraction) {
        constexpr std::size_t BAR_WIDTH = 16;
        const int  percent = complete ? 100 : static_cast<int>(std::clamp(*progress.fraction * 100.0, 0.0, 99.0));
        const auto filled  = BAR_WIDTH * static_cast<std::size_t>(percent) / 100;
        output << ' ' << std::setw(3) << percent << "% [" << std::string(filled, '=')
               << std::string(BAR_WIDTH - filled, ' ') << ']';
    }
    output << ' ' << progress.detail;
    if (complete) {
        output << " (complete)";
    }
    return output.str();
}

void ProgressBar::write_line(std::string detail, bool complete) {
    if (terminal_) {
        const auto width = label_.size() + detail.size();
        if (width < line_width_) {
            detail.append(line_width_ - width, ' ');
        }
        line_width_ = width;
    }
    if (!terminal_ || complete) {
        detail.push_back('\n');
    }
    std::ostringstream line;
    line << (terminal_ ? "\r" : "") << palette_.apply(terminal_color::Style::Accent, label_) << detail;
    std::cerr << line.str();
}

}  // namespace duckinfer::cli
