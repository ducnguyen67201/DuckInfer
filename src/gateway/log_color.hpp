#ifndef DUCKINFER_GATEWAY_LOG_COLOR_HPP
#define DUCKINFER_GATEWAY_LOG_COLOR_HPP

#include <cstdio>
#include <string_view>

namespace duckinfer::log_color {

inline constexpr std::string_view GREEN  = "\x1b[32m";
inline constexpr std::string_view YELLOW = "\x1b[33m";
inline constexpr std::string_view RED    = "\x1b[31m";
inline constexpr std::string_view CYAN   = "\x1b[36m";
inline constexpr std::string_view RESET  = "\x1b[0m";

bool enabled(std::FILE * stream);

}  // namespace duckinfer::log_color

#endif  // DUCKINFER_GATEWAY_LOG_COLOR_HPP
