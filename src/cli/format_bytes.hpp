#ifndef DUCKINFER_CLI_FORMAT_BYTES_HPP
#define DUCKINFER_CLI_FORMAT_BYTES_HPP

#include <array>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace duckinfer::cli {

// Display byte counts in binary units from B through TiB for progress and memory reports.
inline constexpr unsigned BYTES_PER_KIB = 1024;

inline std::string format_bytes(double bytes) {
    constexpr std::array<std::string_view, 5> UNITS = { "B", "KiB", "MiB", "GiB", "TiB" };
    std::size_t                               unit  = 0;
    while (bytes >= BYTES_PER_KIB && unit + 1 < UNITS.size()) {
        bytes /= BYTES_PER_KIB;
        ++unit;
    }

    std::ostringstream output;
    output << std::fixed << std::setprecision(unit == 0 ? 0 : 1) << bytes << ' ' << UNITS[unit];
    return output.str();
}

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_FORMAT_BYTES_HPP
