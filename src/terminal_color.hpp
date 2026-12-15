#ifndef DUCKINFER_TERMINAL_COLOR_HPP
#define DUCKINFER_TERMINAL_COLOR_HPP

#include <cstdint>
#include <cstdio>
#include <iosfwd>
#include <string_view>

namespace duckinfer::terminal_color {

enum class Style : std::uint8_t {
    Plain,
    Heading,
    Accent,
    Secondary,
    Success,
    Warning,
    Error
};

bool is_terminal(std::FILE * stream);

struct StyledText {
    std::string_view text;
    std::string_view sequence;
};

class Palette {
  public:
    explicit Palette(std::FILE * stream);

    // The returned text borrows its input and is intended for immediate streaming.
    StyledText apply(Style style, std::string_view text) const;

  private:
    bool enabled_;
};

std::ostream & operator<<(std::ostream & out, StyledText text);

}  // namespace duckinfer::terminal_color

#endif  // DUCKINFER_TERMINAL_COLOR_HPP
