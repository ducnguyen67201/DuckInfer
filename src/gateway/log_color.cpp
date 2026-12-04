#include "log_color.hpp"

#include <cstdio>
#include <cstdlib>
#include <string_view>

#ifdef _WIN32
#    include <io.h>
#    include <windows.h>
#else
#    include <stdio.h>
#    include <unistd.h>
#endif

namespace duckinfer::log_color {

bool enabled(std::FILE * stream) {
    const auto * no_color = std::getenv("NO_COLOR");
    const auto * terminal = std::getenv("TERM");
    if ((no_color != nullptr && *no_color != '\0') || (terminal != nullptr && std::string_view(terminal) == "dumb")) {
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
    return isatty(fileno(stream)) != 0;
#endif
}

}  // namespace duckinfer::log_color
