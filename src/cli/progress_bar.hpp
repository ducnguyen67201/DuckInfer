#ifndef DUCKINFER_CLI_PROGRESS_BAR_HPP
#define DUCKINFER_CLI_PROGRESS_BAR_HPP

#include "../terminal_color.hpp"

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace duckinfer::cli {

// One status update. Omit the fraction when the total amount of work is unknown.
struct ProgressUpdate {
    std::string           detail;
    std::optional<double> fraction;
};

// Tracks one operation on stderr. A terminal redraws one line, while redirected output
// keeps each update on a separate line.
class ProgressBar {
  public:
    ProgressBar(std::string label, std::string_view start_suffix);
    ProgressBar(const ProgressBar &)             = delete;
    ProgressBar & operator=(const ProgressBar &) = delete;
    ~ProgressBar();

    // Check update_due() before formatting an intermediate update. Always finish on success.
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
