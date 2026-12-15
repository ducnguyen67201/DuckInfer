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

namespace duckinfer::cli {
namespace {

std::string format_bar(int percent, bool in_use = false) {
    constexpr std::size_t BAR_WIDTH = 16;
    const auto            filled    = BAR_WIDTH * static_cast<std::size_t>(percent) / 100;
    std::string           bar(BAR_WIDTH, ' ');
    std::fill_n(bar.begin(), filled, '=');
    if (in_use && filled == 0) {
        bar.front() = '>';
    }
    std::ostringstream output;
    output << std::setw(3) << (in_use && percent == 0 ? "<1" : std::to_string(percent)) << "% ["
           << bar << ']';
    return output.str();
}

}  // namespace

ProgressBar::ProgressBar(std::string label, std::string_view start_suffix) :
    label_(std::move(label)),
    started_(Clock::now()),
    last_update_(started_),
    terminal_(terminal_color::is_terminal(stderr)),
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

std::string ProgressBar::format_usage(std::size_t used, std::size_t capacity) {
    if (capacity == 0) {
        return "n/a";
    }
    const auto percent = static_cast<int>(
        100.0 * static_cast<double>(std::min(used, capacity)) / static_cast<double>(capacity)
    );
    return format_bar(percent, used > 0);
}

std::string ProgressBar::format_detail(const ProgressUpdate & progress, bool complete) {
    std::ostringstream output;
    if (progress.fraction) {
        const int percent =
            complete ? 100 : static_cast<int>(std::clamp(*progress.fraction * 100.0, 0.0, 99.0));
        output << ' ' << format_bar(percent);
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
    line << (terminal_ ? "\r" : "") << palette_.apply(terminal_color::Style::Accent, label_)
         << detail;
    std::cerr << line.str();
}

}  // namespace duckinfer::cli
