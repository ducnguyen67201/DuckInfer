#include "terminal_color.hpp"

#include <cstdio>
#include <cstdlib>
#include <ostream>
#include <string_view>

#ifdef _WIN32
#    include <io.h>
#    include <windows.h>
#else
#    include <stdio.h>
#    include <unistd.h>
#endif

namespace duckinfer::terminal_color {

bool is_terminal(std::FILE * stream) {
#ifdef _WIN32
    return _isatty(_fileno(stream)) != 0;
#else
    return isatty(fileno(stream)) != 0;
#endif
}

namespace {

bool supports_color(std::FILE * stream) {
    const auto * no_color = std::getenv("NO_COLOR");
    const auto * terminal = std::getenv("TERM");
    if ((no_color != nullptr && *no_color != '\0') ||
        (terminal != nullptr && std::string_view(terminal) == "dumb")) {
        return false;
    }

#ifdef _WIN32
    const auto descriptor = _fileno(stream);
    if (descriptor < 0) {
        return false;
    }
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(descriptor));
    DWORD      mode   = 0;
    return GetConsoleMode(handle, &mode) != 0 && (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
#else
    return is_terminal(stream);
#endif
}

std::string_view style_sequence(Style style) {
    switch (style) {
        case Style::Plain:
            return {};
        case Style::Heading:
            return "\x1b[1m";
        case Style::Accent:
            return "\x1b[36m";
        case Style::Secondary:
            return "\x1b[35m";
        case Style::Success:
            return "\x1b[32m";
        case Style::Warning:
            return "\x1b[33m";
        case Style::Error:
            return "\x1b[31m";
    }
    return {};
}

}  // namespace

Palette::Palette(std::FILE * stream) : enabled_(supports_color(stream)) {}

StyledText Palette::apply(Style style, std::string_view text) const {
    return { text, enabled_ ? style_sequence(style) : std::string_view{} };
}

std::ostream & operator<<(std::ostream & out, StyledText text) {
    if (text.sequence.empty() || text.text.empty()) {
        return out << text.text;
    }
    return out << text.sequence << text.text << "\x1b[0m";
}

}  // namespace duckinfer::terminal_color
