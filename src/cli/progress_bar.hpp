#ifndef DUCKINFER_CLI_PROGRESS_BAR_HPP
#define DUCKINFER_CLI_PROGRESS_BAR_HPP

#include "../terminal_color.hpp"

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace duckinfer::cli {

struct ProgressUpdate {
    std::string           detail;
    std::optional<double> fraction;
};

class ProgressBar {
  public:
    ProgressBar(std::string label, std::string_view start_suffix);
    ProgressBar(const ProgressBar &)             = delete;
    ProgressBar & operator=(const ProgressBar &) = delete;
    ~ProgressBar();

    bool   update_due() const;
    double elapsed_seconds() const;
    void   update(const ProgressUpdate & progress);
    void   finish(const ProgressUpdate & progress);

    // A single snapshot for shared logs. It never moves the terminal cursor.
    static std::string format_usage(std::size_t used, std::size_t capacity);

  private:
    using Clock = std::chrono::steady_clock;

    static std::string format_detail(const ProgressUpdate & progress, bool complete);
    void               write_line(std::string detail, bool complete);

    std::string             label_;
    Clock::time_point       started_;
    Clock::time_point       last_update_;
    bool                    terminal_;
    terminal_color::Palette palette_;
    bool                    finished_   = false;
    std::size_t             line_width_ = 0;
};

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_PROGRESS_BAR_HPP
